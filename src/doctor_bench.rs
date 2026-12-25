//! Introspection and benchmark subcommands of the saragossa binary.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{
    cli_error, encode_prompt_ids, generate_benchmark_prompt, load_decoder_with_runtime, CliResult,
    RuntimeKind,
};
use saragossa::runtime_flags::{diagnostic_settings, DiagnosticSettings, MetalSettings};
use saragossa::{GenerationOptions, ModelAssets, ModelConfig};

mod health;
mod models;
use health::{Check, MachineInfo, Status};
use models::{ModelRole, ModelScope, ModelTarget};

const MEASURED_CEILING_DATE: &str = "measured 2026-06-28";
const DEFAULT_STT_MS: f64 = 127.0;
const DEFAULT_TTS_TTFA_MS: f64 = 4310.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Markdown,
    Json,
}

impl OutputFormat {
    fn parse(value: &str) -> CliResult<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "md" | "markdown" => Ok(Self::Markdown),
            "json" => Ok(Self::Json),
            other => Err(cli_error(format!(
                "unknown format: {other} - expected md or json"
            ))),
        }
    }
}

#[derive(Debug)]
struct DoctorArgs {
    model_dirs: Vec<PathBuf>,
    model_roots: Vec<PathBuf>,
    format: OutputFormat,
}

#[derive(Debug)]
struct BenchArgs {
    model_dir: PathBuf,
    backend: RuntimeKind,
    format: OutputFormat,
    repeats: usize,
    warmups: usize,
    pp_tokens: Vec<usize>,
    decode_tokens: usize,
    raw: bool,
    prompt: Option<String>,
    stt_ms: f64,
    tts_ttfa_ms: f64,
}

#[derive(Debug)]
struct ModelSummary {
    path: PathBuf,
    name: String,
    scope: ModelScope,
    role: ModelRole,
    model_type: String,
    arch: String,
    quant: String,
    layers: Option<usize>,
    full_layers: Option<usize>,
    linear_layers: Option<usize>,
    context: Option<usize>,
    head_dim: Option<usize>,
    kv_heads: Option<usize>,
    weight_bytes: u64,
    kv_bytes_at_context: Option<u64>,
    tensor_count: usize,
    shard_count: usize,
    mtp_present: bool,
    mtp_tensors: usize,
    advice: Vec<String>,
    warnings: Vec<String>,
    validation_errors: Vec<String>,
}

struct DoctorReport {
    models: Vec<ModelSummary>,
    checks: Vec<Check>,
    memory: Option<u64>,
    settings: saragossa::Result<DiagnosticSettings>,
}

// A bad cache limit must not hide the independent Metal checks.
fn metal_settings(settings: &saragossa::Result<DiagnosticSettings>) -> Option<MetalSettings> {
    settings
        .as_ref()
        .map_or_else(|_| MetalSettings::current(), |s| s.metal)
}

impl DoctorReport {
    fn is_healthy(&self) -> bool {
        self.checks.iter().all(|check| check.status != Status::Fail)
    }

    fn outcome(&self) -> CliResult<()> {
        if self.is_healthy() {
            Ok(())
        } else {
            Err(cli_error(
                "doctor found failed checks; see the report for remedies",
            ))
        }
    }

    fn add_model(&mut self, target: &ModelTarget) {
        let path = &target.path;
        let result = load_model_summary(path, target.scope);
        match result {
            Ok(model) => {
                if !model.validation_errors.is_empty() {
                    self.checks
                        .push(model_failure(path, &model.validation_errors.join("; ")));
                } else if model.scope == ModelScope::Named && model.role.is_supported() {
                    self.checks.push(Check::new(
                        Status::Pass,
                        format!("model {}", model.name),
                        "Local config and artifacts checked; inference not tested",
                    ));
                }
                for warning in &model.warnings {
                    self.checks.push(Check::new(
                        Status::Warn,
                        format!("model {}", model.name),
                        warning,
                    ));
                }
                self.models.push(model);
            }
            Err(error) => self.checks.push(Check::new(
                target.scope.problem_status(),
                format!("model {}", models::model_name(path)),
                error.to_string(),
            )),
        }
    }

    fn check_memory_fit(&mut self) {
        let Some(memory) = self.memory.filter(|bytes| *bytes > 0) else {
            return;
        };
        let mut aggregate = 0_u64;
        let mut aggregate_weights = 0_u64;
        let models = self
            .models
            .iter()
            .filter(|model| model.scope == ModelScope::Named && model.role.is_supported())
            .collect::<Vec<_>>();
        for model in &models {
            let bytes = model
                .weight_bytes
                .saturating_add(model.kv_bytes_at_context.unwrap_or(0));
            aggregate = aggregate.saturating_add(bytes);
            aggregate_weights = aggregate_weights.saturating_add(model.weight_bytes);
            if model.weight_bytes >= memory {
                self.checks.push(Check::new(
                    Status::Fail,
                    format!("memory fit {}", model.path.display()),
                    "Weights reach or exceed RAM; use a smaller model.",
                ));
            } else if bytes >= memory {
                self.checks.push(Check::new(Status::Warn, format!("memory fit {}", model.path.display()), "Weights plus KV at the declared maximum context reach or exceed RAM; runtime usage depends on prompt and generation length."));
            }
        }
        if models.len() > 1 && aggregate >= memory {
            if aggregate_weights >= memory {
                self.checks.push(Check::new(
                    Status::Fail,
                    "aggregate memory fit",
                    "Named model weights reach or exceed RAM; reduce simultaneously loaded models.",
                ));
            } else {
                self.checks.push(Check::new(Status::Warn, "aggregate memory fit", "Named models plus KV at the declared maximum contexts reach or exceed RAM; runtime usage depends on prompt and generation length."));
            }
        }
    }
}

fn model_failure(path: &Path, error: &str) -> Check {
    Check::new(
        Status::Fail,
        format!("model {}", path.display()),
        format!("{error}; complete the model's config, tokenizer and weight artifacts, or select a complete model with --model-dir."),
    )
}

#[derive(Debug)]
struct BenchResult {
    model: String,
    quant: String,
    backend: String,
    pp: Vec<BenchRow>,
    tg: BenchRow,
    ttft_ms: Stats,
    tpot_ms: Stats,
    voice: VoiceChain,
}

#[derive(Debug)]
struct BenchRow {
    test: String,
    tokens: usize,
    samples: Vec<f64>,
    stats: Stats,
}

#[derive(Clone, Copy, Debug, Default)]
struct Stats {
    mean: f64,
    stddev: f64,
    median: f64,
}

#[derive(Debug)]
struct VoiceChain {
    stt_ms: f64,
    llm_ttft_ms: f64,
    decode_tpot_ms: f64,
    tts_ttfa_ms: f64,
    e2e_first_audio_ms: f64,
}

/// Runs `saragossa doctor`.
pub(crate) fn run_doctor(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let Some(args) = DoctorArgs::parse(args)? else {
        return Ok(());
    };
    let machine = MachineInfo::collect();
    let mut report = DoctorReport {
        models: Vec::new(),
        checks: machine.checks(),
        memory: machine.memory,
        settings: diagnostic_settings(),
    };
    report.checks.extend(health::runtime_checks(
        &report.settings,
        machine.os.as_deref(),
    ));
    let model_dirs = resolve_model_dirs(
        &args,
        machine.cache_dir.as_ref().ok().map(PathBuf::as_path),
        &mut report.checks,
    );
    for target in model_dirs {
        report.add_model(&target);
    }
    report.check_memory_fit();
    match args.format {
        OutputFormat::Markdown => print_doctor_markdown(&report),
        OutputFormat::Json => println!("{}", doctor_json(&report)),
    }
    report.outcome()
}

/// Runs `saragossa bench`.
pub(crate) fn run_bench(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let Some(args) = BenchArgs::parse(args)? else {
        return Ok(());
    };
    saragossa::runtime_flags::validate_prefix_cache_limits()?;
    if let Some(preset) = saragossa::runtime_preset_for_model_dir(&args.model_dir) {
        if args.format == OutputFormat::Markdown {
            eprintln!(
                "bench preset model={} sampling_top_k={} sampling_top_p={:.2}",
                args.model_dir.display(),
                preset.sampling_top_k,
                preset.sampling_top_p
            );
        }
    }
    let assets = ModelAssets::load_local(&args.model_dir)?;
    let model = load_model_summary(&args.model_dir, ModelScope::Named)?;
    let decoder = load_decoder_with_runtime(&assets, args.backend)?;
    let result = run_bench_loaded(&assets, &decoder, &model, &args)?;
    match args.format {
        OutputFormat::Markdown => print_bench_markdown(&result),
        OutputFormat::Json => print_bench_json(&result)?,
    }
    Ok(())
}

impl DoctorArgs {
    fn parse(args: impl IntoIterator<Item = String>) -> CliResult<Option<Self>> {
        let mut model_dirs = Vec::new();
        let mut model_roots = Vec::new();
        let mut format = OutputFormat::Markdown;
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print_doctor_help();
                    return Ok(None);
                }
                "--model-dir" => model_dirs.push(next_value(&mut iter, "--model-dir")?.into()),
                "--model-root" => model_roots.push(next_value(&mut iter, "--model-root")?.into()),
                "--json" => format = OutputFormat::Json,
                "--format" => format = OutputFormat::parse(&next_value(&mut iter, "--format")?)?,
                other => return Err(cli_error(format!("unknown doctor argument: {other}"))),
            }
        }
        Ok(Some(Self {
            model_dirs,
            model_roots,
            format,
        }))
    }
}

impl BenchArgs {
    fn parse(args: impl IntoIterator<Item = String>) -> CliResult<Option<Self>> {
        let mut model_dir = None;
        let mut backend = RuntimeKind::default_backend();
        let mut format = OutputFormat::Markdown;
        let mut repeats = 3_usize;
        let mut warmups = 1_usize;
        let mut pp_tokens = Vec::new();
        let mut decode_tokens = 128_usize;
        let mut raw = false;
        let mut prompt = None;
        let mut stt_ms = DEFAULT_STT_MS;
        let mut tts_ttfa_ms = DEFAULT_TTS_TTFA_MS;
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print_bench_help();
                    return Ok(None);
                }
                "--model-dir" => model_dir = Some(next_value(&mut iter, "--model-dir")?.into()),
                "--backend" | "--runtime" => {
                    backend = RuntimeKind::parse(&next_value(&mut iter, "--backend")?)?;
                }
                "--format" => format = OutputFormat::parse(&next_value(&mut iter, "--format")?)?,
                "--repeats" => repeats = next_value(&mut iter, "--repeats")?.parse()?,
                "--warmups" => warmups = next_value(&mut iter, "--warmups")?.parse()?,
                "--pp-tokens" => pp_tokens.push(next_value(&mut iter, "--pp-tokens")?.parse()?),
                "--decode-tokens" | "--max-tokens" => {
                    decode_tokens = next_value(&mut iter, "--decode-tokens")?.parse()?;
                }
                "--prompt" => prompt = Some(next_value(&mut iter, "--prompt")?),
                "--prompt-file" => {
                    let path = next_value(&mut iter, "--prompt-file")?;
                    prompt = Some(std::fs::read_to_string(&path).map_err(|source| {
                        cli_error(format!("reading --prompt-file {path}: {source}"))
                    })?);
                }
                "--raw" => raw = true,
                "--stt-ms" => stt_ms = next_value(&mut iter, "--stt-ms")?.parse()?,
                "--tts-ttfa-ms" => {
                    tts_ttfa_ms = next_value(&mut iter, "--tts-ttfa-ms")?.parse()?;
                }
                other => return Err(cli_error(format!("unknown bench argument: {other}"))),
            }
        }
        let model_dir = model_dir.ok_or_else(|| cli_error("bench requiert --model-dir <dir>"))?;
        if repeats == 0 {
            return Err(cli_error("--repeats must be > 0"));
        }
        if decode_tokens == 0 {
            return Err(cli_error("--decode-tokens must be > 0"));
        }
        if pp_tokens.is_empty() {
            pp_tokens = vec![264, 8192, 32768];
        }
        Ok(Some(Self {
            model_dir,
            backend,
            format,
            repeats,
            warmups,
            pp_tokens,
            decode_tokens,
            raw,
            prompt,
            stt_ms,
            tts_ttfa_ms,
        }))
    }
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &'static str) -> CliResult<String> {
    iter.next()
        .ok_or_else(|| cli_error(format!("missing value for {flag}")))
}

fn resolve_model_dirs(
    args: &DoctorArgs,
    cache_dir: Option<&Path>,
    checks: &mut Vec<Check>,
) -> Vec<ModelTarget> {
    let mut dirs = BTreeMap::new();
    for dir in &args.model_dirs {
        dirs.insert(dir.clone(), ModelScope::Named);
    }
    let mut roots = args.model_roots.clone();
    if roots.is_empty() && args.model_dirs.is_empty() {
        if let Some(cache_dir) = cache_dir {
            for path in models::cached_snapshots(cache_dir, checks) {
                dirs.entry(path).or_insert(ModelScope::Inventory);
            }
        }
        if let Some(value) = saragossa::runtime_flags::env_var_exact("SARAGOSSA_MODEL_ROOTS") {
            roots.extend(
                value
                    .split(':')
                    .filter(|part| !part.trim().is_empty())
                    .map(PathBuf::from),
            );
        }
        let cwd_models = PathBuf::from("models");
        if cwd_models.is_dir() {
            roots.push(cwd_models);
        }
    }
    for root in roots {
        let found = (|| -> CliResult<Vec<PathBuf>> {
            let mut found = Vec::new();
            for entry in std::fs::read_dir(&root).map_err(|source| {
                cli_error(format!("reading model-root {}: {source}", root.display()))
            })? {
                let path = entry
                    .map_err(|source| {
                        cli_error(format!(
                            "reading model-root entry {}: {source}",
                            root.display()
                        ))
                    })?
                    .path();
                if path.join("config.json").is_file() {
                    found.push(path);
                }
            }
            Ok(found)
        })();
        match found {
            Ok(found) => {
                for path in found {
                    dirs.entry(path).or_insert(ModelScope::Inventory);
                }
            }
            Err(error) => checks.push(Check::new(
                Status::Warn,
                "model discovery",
                format!("{error}; pass an existing readable directory to --model-root."),
            )),
        }
    }
    dirs.into_iter()
        .map(|(path, scope)| ModelTarget { path, scope })
        .collect()
}

fn load_model_summary(path: &Path, scope: ModelScope) -> CliResult<ModelSummary> {
    let config_path = path.join("config.json");
    let mut issues = Vec::new();
    let raw = match read_json(&config_path) {
        Ok(raw) => raw,
        Err(error) => {
            issues.push(error.to_string());
            Value::Null
        }
    };
    let name = models::model_name(path);
    let role = ModelRole::detect(&name, &raw);
    let mut warnings = Vec::new();
    if role == ModelRole::Unsupported {
        warnings.push("unsupported model role or family; validation skipped".to_string());
    } else if !role.is_supported() {
        warnings.push(format!(
            "unsupported: no {} validator available in this build",
            role.label()
        ));
    }
    issues.extend(models::missing_artifacts(path, role));
    let (normalized, assets) = if scope == ModelScope::Named && role.is_supported() {
        models::validate_model(path, role, &raw, &mut issues)
    } else {
        (None, None)
    };
    let config = assets
        .as_ref()
        .map(|assets| assets.config.clone())
        .or(normalized);
    let model_type = config
        .as_ref()
        .map(|config| config.model_type.clone())
        .or_else(|| json_string(&raw, &["model_type"]))
        .unwrap_or_else(|| "unknown".to_string());
    let weight_bytes = match safetensor_bytes(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            issues.push(error.to_string());
            0
        }
    };
    let shard_count = list_safetensors(path)?.len();
    let tensor_count = match &assets {
        // An embedded head is already in the trunk catalog.
        Some(assets) if assets.mtp.embedded => assets.catalog.tensor_count(),
        Some(assets) => assets.catalog.tensor_count() + assets.mtp.tensor_count,
        None if scope == ModelScope::Named && role.is_supported() => {
            match count_safetensor_keys(path) {
                Ok(count) => count,
                Err(error) => {
                    issues.push(format!("safetensors catalog: {error}"));
                    0
                }
            }
        }
        None => 0,
    };
    let mtp_present = assets
        .as_ref()
        .is_some_and(|assets| assets.mtp.is_available());
    let mtp_tensors = assets.as_ref().map_or(0, |assets| assets.mtp.tensor_count);
    let mut advice = Vec::new();
    if let Some(command) = quantize_advice(path, role.label(), config.as_ref(), weight_bytes) {
        advice.push(command);
    }
    #[cfg(feature = "devtools")]
    // Same criterion as automatic activation: dense BF16 only.
    if let Some(config) = config.as_ref().filter(|config| {
        mtp_present && config.quantization.is_none() && !config.is_moe() && raw_is_bf16(&raw)
    }) {
        advice.extend(drafter_advice(path, &name, config));
    }
    let context = config_context(&raw);
    let (layers, full_layers, linear_layers, head_dim, kv_heads, arch, kv_bytes_at_context) =
        match &config {
            Some(config) => {
                let full = count_full_layers(config);
                let linear = config.num_hidden_layers.saturating_sub(full);
                let arch = describe_arch(config, full, linear);
                let kv = context.map(|context| estimate_kv_bytes(config, context, full));
                (
                    Some(config.num_hidden_layers),
                    Some(full),
                    Some(linear),
                    Some(config.head_dim()),
                    Some(config.num_key_value_heads),
                    arch,
                    kv,
                )
            }
            None => {
                let arch = match role {
                    ModelRole::Qwen4 => "Qwen4 Flash-Next MoE",
                    _ => "unknown",
                };
                (None, None, None, None, None, arch.to_string(), None)
            }
        };
    let quant = config
        .as_ref()
        .map(describe_quant)
        .unwrap_or_else(|| describe_quant_raw(&raw));
    let validation_errors =
        if scope == ModelScope::Inventory || (!role.is_supported() && !raw.is_null()) {
            warnings.extend(issues);
            Vec::new()
        } else {
            issues
        };
    Ok(ModelSummary {
        path: path.to_path_buf(),
        name,
        scope,
        role,
        model_type,
        arch,
        quant,
        layers,
        full_layers,
        linear_layers,
        context,
        head_dim,
        kv_heads,
        weight_bytes,
        kv_bytes_at_context,
        tensor_count,
        shard_count,
        mtp_present,
        mtp_tensors,
        advice,
        warnings,
        validation_errors,
    })
}

/// A dense (non-quantized) LLM above 4 GB gains throughput by moving to
/// 4 bits: returns the exact conversion command.
fn quantize_advice(
    path: &Path,
    role: &str,
    config: Option<&ModelConfig>,
    weight_bytes: u64,
) -> Option<String> {
    let dense = config.is_some_and(|config| config.quantization.is_none());
    if !dense || !role.starts_with("LLM") || weight_bytes < 4 * 1024 * 1024 * 1024 {
        return None;
    }
    // NOTE: this `mlx_lm convert` advice will be replaced by `saragossa convert`
    // (feat/convert-natif work item).
    Some(format!(
        "unquantized model ({}): a 4-bit one decodes faster and fits in memory: \
         python3 -m mlx_lm convert --hf-path {} --mlx-path {}-4bit -q --q-bits 4 --q-group-size 64",
        format_bytes(weight_bytes),
        path.display(),
        path.display()
    ))
}

/// DFlash drafter not found for a model that has an MTP head.
#[cfg(feature = "devtools")]
fn drafter_advice(path: &Path, name: &str, config: &ModelConfig) -> Option<String> {
    let env = saragossa::runtime_flags::env_var_os(saragossa::devtools::DFLASH_DRAFT_DIR_ENV);
    let cache = crate::hf_resolve::hf_cache_dir_from_env().ok();
    let found =
        saragossa::devtools::resolve_dflash_draft(path, config, env.as_deref(), cache.as_deref());
    if found.dir.is_some() || env.is_some() {
        return None;
    }
    Some(format!(
        "no DFlash drafter: speculative decoding can gain 30 to 90 % on code: \
         place a DFlash 2 drafter for {name} in {}/{} (hidden_size, num_target_layers and \
         vocab_size identical to the model)",
        path.display(),
        saragossa::devtools::DFLASH_SIBLING_DIR
    ))
}

fn read_json(path: &Path) -> CliResult<Value> {
    let file = std::fs::File::open(path)
        .map_err(|source| cli_error(format!("reading {}: {source}", path.display())))?;
    serde_json::from_reader(file)
        .map_err(|source| cli_error(format!("json {}: {source}", path.display())))
}

fn list_safetensors(path: &Path) -> CliResult<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(path)
        .map_err(|source| cli_error(format!("reading {}: {source}", path.display())))?
    {
        let entry = entry
            .map_err(|source| cli_error(format!("reading entry {}: {source}", path.display())))?;
        let item = entry.path();
        if item.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            files.push(item);
        }
    }
    files.sort();
    Ok(files)
}

fn safetensor_bytes(path: &Path) -> CliResult<u64> {
    let mut total = 0_u64;
    for file in list_safetensors(path)? {
        total = total.saturating_add(
            std::fs::metadata(&file)
                .map_err(|source| cli_error(format!("metadata {}: {source}", file.display())))?
                .len(),
        );
    }
    Ok(total)
}

fn count_safetensor_keys(path: &Path) -> CliResult<usize> {
    let mut total = 0_usize;
    for file in list_safetensors(path)? {
        total = total.saturating_add(saragossa::catalog::read_safetensors_keys(file)?.len());
    }
    Ok(total)
}

fn describe_arch(config: &ModelConfig, full_layers: usize, linear_layers: usize) -> String {
    let attention = if config.is_hybrid() {
        format!("hybride {linear_layers} linear / {full_layers} full")
    } else {
        format!("{full_layers} full")
    };
    if config.is_moe() {
        let experts = config.num_experts.unwrap_or(0);
        let active = config
            .num_experts_per_tok
            .or(config.top_k_experts)
            .unwrap_or(0);
        format!("MoE {experts} experts top-{active}; {attention}")
    } else {
        format!("dense FFN; {attention}")
    }
}

fn describe_quant(config: &ModelConfig) -> String {
    match &config.quantization {
        Some(quant) => {
            let bits = quant
                .bits
                .map(|bits| bits.to_string())
                .unwrap_or_else(|| "?".to_string());
            let group = quant
                .group_size
                .map(|group| group.to_string())
                .unwrap_or_else(|| "?".to_string());
            let method = quant
                .quant_method
                .as_deref()
                .or(quant.fmt.as_deref())
                .or_else(|| quant.extra.get("mode").and_then(Value::as_str))
                .unwrap_or("affine");
            format!("{bits}-bit g{group} {method}")
        }
        None => "dense".to_string(),
    }
}

fn describe_quant_raw(raw: &Value) -> String {
    let quant = raw
        .get("quantization_config")
        .or_else(|| raw.get("quantization"))
        .or_else(|| {
            raw.get("text_config")
                .and_then(|v| v.get("quantization_config"))
        })
        .or_else(|| raw.get("text_config").and_then(|v| v.get("quantization")));
    if let Some(quant) = quant {
        let bits = quant
            .get("bits")
            .and_then(Value::as_u64)
            .map(|bits| bits.to_string())
            .unwrap_or_else(|| "?".to_string());
        let group = quant
            .get("group_size")
            .and_then(Value::as_u64)
            .map(|group| group.to_string())
            .unwrap_or_else(|| "?".to_string());
        return format!("{bits}-bit g{group}");
    }
    json_string(raw, &["torch_dtype"]).unwrap_or_else(|| "dense/unknown".to_string())
}

fn count_full_layers(config: &ModelConfig) -> usize {
    (0..config.num_hidden_layers)
        .filter(|layer| config.is_full_attention_layer(*layer))
        .count()
}

fn estimate_kv_bytes(config: &ModelConfig, context: usize, full_layers: usize) -> u64 {
    let per_token = config
        .num_key_value_heads
        .saturating_mul(config.head_dim())
        .saturating_mul(2)
        .saturating_mul(2);
    (full_layers as u64)
        .saturating_mul(context as u64)
        .saturating_mul(per_token as u64)
}

fn config_context(raw: &Value) -> Option<usize> {
    for path in [
        &["max_position_embeddings"][..],
        &["max_sequence_length"][..],
        &["seq_length"][..],
        &["text_config", "max_position_embeddings"][..],
        &["text_config", "max_sequence_length"][..],
        &["text_config", "seq_length"][..],
    ] {
        if let Some(value) = json_usize(raw, path) {
            return Some(value);
        }
    }
    None
}

#[cfg(feature = "devtools")]
/// Weights declared in bfloat16 (`torch_dtype` or `dtype`, root or `text_config`):
/// F16 and F32 are not the `dense_bf16_mlp` case that enables DFlash alone.
fn raw_is_bf16(raw: &Value) -> bool {
    ["torch_dtype", "dtype"].into_iter().any(|key| {
        json_string(raw, &[key]).or_else(|| json_string(raw, &["text_config", key]))
            == Some("bfloat16".to_string())
    })
}

fn json_string(raw: &Value, path: &[&str]) -> Option<String> {
    let mut cursor = raw;
    for key in path {
        cursor = cursor.get(*key)?;
    }
    cursor.as_str().map(ToString::to_string)
}

fn json_usize(raw: &Value, path: &[&str]) -> Option<usize> {
    let mut cursor = raw;
    for key in path {
        cursor = cursor.get(*key)?;
    }
    cursor
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
}

fn host_memory_bytes() -> Option<u64> {
    command_stdout("sysctl", &["-n", "hw.memsize"]).and_then(|text| text.trim().parse().ok())
}

fn macos_version() -> Option<String> {
    command_stdout("sw_vers", &["-productVersion"]).map(|text| text.trim().to_string())
}

fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).to_string())
}

fn run_bench_loaded(
    assets: &ModelAssets,
    decoder: &saragossa::CausalDecoder,
    model: &ModelSummary,
    args: &BenchArgs,
) -> CliResult<BenchResult> {
    let mut pp = Vec::new();
    for target in &args.pp_tokens {
        let prompt = generate_benchmark_prompt(assets, *target, args.raw)?;
        let prompt_ids = encode_prompt_ids(assets, &prompt, args.raw)?;
        let mut samples = Vec::with_capacity(args.repeats);
        for run in 0..args.warmups + args.repeats {
            let started = Instant::now();
            let _ = decoder.prefill_cache_uncached(&prompt_ids)?;
            let elapsed = started.elapsed();
            if run >= args.warmups {
                samples.push(rate(prompt_ids.len(), elapsed));
            }
        }
        pp.push(BenchRow {
            test: format!("pp{target}"),
            tokens: prompt_ids.len(),
            stats: stats(&samples),
            samples,
        });
    }

    let base_prompt = args.prompt.clone().unwrap_or_else(default_voice_prompt);
    let options = GenerationOptions {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 0,
        stop_token_ids: Vec::new(),
        stop_sequences: Vec::new(),
        token_constraint: None,
    };
    let mut tg_samples = Vec::with_capacity(args.repeats);
    let mut ttft_samples = Vec::with_capacity(args.repeats);
    let mut tpot_samples = Vec::with_capacity(args.repeats);
    let mut prompt_len = 0_usize;
    for run in 0..args.warmups + args.repeats {
        let prompt = format!("{base_prompt}\n\n[bench-repeat:{run}]");
        let prompt_ids = encode_prompt_ids(assets, &prompt, args.raw)?;
        prompt_len = prompt_ids.len();
        let output = decoder.generate_greedy_timed_with_options(
            &prompt_ids,
            args.decode_tokens,
            &options,
        )?;
        if run >= args.warmups {
            let decode_tok_s = rate(output.timings.decode_tokens, output.timings.decode);
            let tpot = millis_per_token(output.timings.decode, output.timings.decode_tokens);
            tg_samples.push(decode_tok_s);
            ttft_samples.push(output.timings.prefill.as_secs_f64() * 1_000.0);
            tpot_samples.push(tpot);
        }
    }
    let ttft_stats = stats(&ttft_samples);
    let tpot_stats = stats(&tpot_samples);
    let voice = VoiceChain {
        stt_ms: args.stt_ms,
        llm_ttft_ms: ttft_stats.median,
        decode_tpot_ms: tpot_stats.median,
        tts_ttfa_ms: args.tts_ttfa_ms,
        e2e_first_audio_ms: args.stt_ms + ttft_stats.median + tpot_stats.median + args.tts_ttfa_ms,
    };
    Ok(BenchResult {
        model: model.name.clone(),
        quant: model.quant.clone(),
        backend: backend_name(args.backend).to_string(),
        pp,
        tg: BenchRow {
            test: "tg".to_string(),
            tokens: prompt_len,
            stats: stats(&tg_samples),
            samples: tg_samples,
        },
        ttft_ms: ttft_stats,
        tpot_ms: tpot_stats,
        voice,
    })
}

fn default_voice_prompt() -> String {
    "Tu es Reti, assistant vocal local. Reponds en une phrase courte et utile: donne le prochain geste concret pour reduire la latence voix.".to_string()
}

fn rate(tokens: usize, elapsed: Duration) -> f64 {
    let seconds = elapsed.as_secs_f64();
    if seconds > 0.0 {
        tokens as f64 / seconds
    } else {
        0.0
    }
}

fn millis_per_token(elapsed: Duration, tokens: usize) -> f64 {
    if tokens > 0 {
        elapsed.as_secs_f64() * 1_000.0 / tokens as f64
    } else {
        0.0
    }
}

fn stats(samples: &[f64]) -> Stats {
    if samples.is_empty() {
        return Stats::default();
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let variance = if samples.len() > 1 {
        samples
            .iter()
            .map(|sample| {
                let diff = *sample - mean;
                diff * diff
            })
            .sum::<f64>()
            / (samples.len() - 1) as f64
    } else {
        0.0
    };
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    Stats {
        mean,
        stddev: variance.sqrt(),
        median,
    }
}

fn print_doctor_markdown(report: &DoctorReport) {
    let models = &report.models;
    let memory = report.memory;
    println!("# saragossa doctor");
    println!();
    println!("## MODELS");
    println!(
        "Inventory entries are informational; only --model-dir selects models for validation."
    );
    if models.is_empty() {
        println!("No model summaries available. Use --model-dir DIR to validate local assets.");
    }
    println!(
        "| name | scope | role | arch | quant | layers | context | head_dim | MTP | tensors | weights |"
    );
    println!("| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |");
    for model in models {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            model.name,
            model.scope.label(),
            model.role.label(),
            model.arch,
            model.quant,
            opt_usize(model.layers),
            opt_usize(model.context),
            opt_usize(model.head_dim),
            if model.scope == ModelScope::Inventory {
                "n/a"
            } else if model.mtp_present {
                "yes"
            } else {
                "no"
            },
            if model.scope == ModelScope::Inventory {
                "n/a".to_string()
            } else {
                model.tensor_count.to_string()
            },
            format_bytes(model.weight_bytes)
        );
    }
    println!();
    println!("## LOAD / RESIDENT");
    println!("Process saragossa: one-shot CLI, no resident daemon; live GPU % unavailable without a server.");
    println!(
        "| model | weight footprint | KV max context | resident decode | prefix-cache | GPU % |"
    );
    println!("| --- | ---: | ---: | --- | --- | --- |");
    let metal = metal_settings(&report.settings);
    let prefix_cache = report
        .settings
        .as_ref()
        .map_or("invalid", |s| flag_text(s.prefix_cache));
    for model in models {
        println!(
            "| {} | {} | {} | {} | {} | n/a |",
            model.name,
            format_bytes(model.weight_bytes),
            model
                .kv_bytes_at_context
                .map(format_bytes)
                .unwrap_or_else(|| "n/a".to_string()),
            resident_status(model, metal),
            prefix_cache,
        );
    }
    println!();
    println!("## ADVICE");
    let mut any = false;
    for model in models {
        for line in &model.advice {
            any = true;
            println!("- **{}** - {line}", model.name);
        }
    }
    if !any {
        println!("- No advice available from the inspected metadata.");
    }
    println!();
    println!("## HEALTH");
    for check in &report.checks {
        println!("- {} **{}** - {}", check.symbol(), check.name, check.detail);
    }
    println!();
    println!("### FIT-CHECK");
    print_fit_check(models, memory);
    println!();
    println!("## MEASURED CEILINGS / REMAINDER");
    println!(
        "| surface | measured ceiling | honest remainder |\n| --- | --- | --- |\n| resident 35B decode | 151 t/s ({MEASURED_CEILING_DATE}), ~510 GB/s wall reached | MTP/spec fusion closed unless new evidence |\n| voice prefill | ~209 ms = 127 ms fixed + 0.31 ms/token ({MEASURED_CEILING_DATE}) | residency/warmup before 4-bit |\n| voice budget | <500 ms end of speech -> first token/audio | STT/TTS dominate depending on path |\n| 4-bit NA voice | measured slower with quality drift ({MEASURED_CEILING_DATE}) | not a default lever |\n| chunked linear-attn | measured dead end: recurrent already equivalent to oMLX | do not reactivate without new evidence |"
    );
    println!();
    println!("## WHY RETI / WHY NOT");
    println!("| Use saragossa for | Not for |");
    println!("| --- | --- |");
    println!("| local real-time French voice | multi-GPU |");
    println!("| Apple Silicon / Metal / NA tensor cores | CUDA or non-Apple |");
    println!("| resident pure-Rust decode, zero Python | massive batch serving like vLLM/TGI |");
    println!("| fast single-stream A3B MoE | unported models / unknown configs |");
    println!("| integrated STT + LLM + TTS chain | aggregate multi-tenant throughput |");
    println!("| byte-identical reproducibility when the path requires it | experimental quants without an oracle |");
}

fn doctor_json(report: &DoctorReport) -> Value {
    json!({
        "ok": report.is_healthy(),
        "models": report.models.iter().map(model_json).collect::<Vec<_>>(),
        "health": report.checks.iter().map(Check::json).collect::<Vec<_>>(),
        "fit_check": fit_check_json(&report.models, report.memory),
        "measured_ceilings": {
            "date": MEASURED_CEILING_DATE,
            "decode_35b_tok_s": 151.0,
            "decode_bandwidth_gb_s": 510.0,
            "voice_prefill_ms": 209.0,
            "voice_prefill_fixed_ms": 127.0,
            "voice_prefill_ms_per_token": 0.31
        }
    })
}

fn model_json(model: &ModelSummary) -> Value {
    json!({
        "name": model.name,
        "path": model.path.to_string_lossy(),
        "scope": model.scope.label(),
        "role": model.role.label(),
        "model_type": model.model_type,
        "arch": model.arch,
        "quant": model.quant,
        "layers": model.layers,
        "full_layers": model.full_layers,
        "linear_layers": model.linear_layers,
        "context": model.context,
        "head_dim": model.head_dim,
        "kv_heads": model.kv_heads,
        "weight_bytes": model.weight_bytes,
        "kv_bytes_at_context": model.kv_bytes_at_context,
        "tensor_count": (model.scope == ModelScope::Named).then_some(model.tensor_count),
        "shard_count": model.shard_count,
        "mtp_present": (model.scope == ModelScope::Named).then_some(model.mtp_present),
        "mtp_tensors": (model.scope == ModelScope::Named).then_some(model.mtp_tensors),
        "advice": model.advice,
        "warnings": model.warnings,
        "validation_errors": model.validation_errors
    })
}

fn resident_status(model: &ModelSummary, metal: Option<MetalSettings>) -> String {
    let Some(metal) = metal else {
        return "unavailable (no Metal backend)".to_string();
    };
    let full = metal.resident_full;
    let linear = metal.resident_linear;
    if model.linear_layers.unwrap_or(0) > 0 && !linear {
        format!("partial: full={}, linear=off", flag_text(full))
    } else {
        flag_text(full).to_string()
    }
}

fn print_fit_check(models: &[ModelSummary], memory: Option<u64>) {
    let models = models
        .iter()
        .filter(|model| model.scope == ModelScope::Named && model.role.is_supported())
        .collect::<Vec<_>>();
    if models.is_empty() {
        println!("No named models to check; cached inventory is not loaded simultaneously.");
        return;
    }
    let Some(memory) = memory else {
        println!("⚠ unified memory unknown (sysctl hw.memsize unavailable).");
        return;
    };
    println!("Unified memory detected: {}.", format_bytes(memory));
    println!("| model | weights + context KV | memory share | verdict |");
    println!("| --- | ---: | ---: | --- |");
    let mut aggregate = 0_u64;
    for model in &models {
        let total = model
            .weight_bytes
            .saturating_add(model.kv_bytes_at_context.unwrap_or(0));
        aggregate = aggregate.saturating_add(total);
        println!(
            "| {} | {} | {:.1}% | {} |",
            model.name,
            format_bytes(total),
            100.0 * total as f64 / memory as f64,
            fit_verdict(total, memory)
        );
    }
    if models.len() > 1 {
        println!(
            "| all named models | {} | {:.1}% | {} |",
            format_bytes(aggregate),
            100.0 * aggregate as f64 / memory as f64,
            fit_verdict(aggregate, memory)
        );
    }
}

fn fit_check_json(models: &[ModelSummary], memory: Option<u64>) -> Value {
    let rows = models
        .iter()
        .filter(|model| model.scope == ModelScope::Named && model.role.is_supported())
        .map(|model| {
            let total = model
                .weight_bytes
                .saturating_add(model.kv_bytes_at_context.unwrap_or(0));
            json!({
                "model": model.name,
                "bytes": total,
                "memory_fraction": memory.map(|memory| total as f64 / memory as f64),
                "verdict": memory.map(|memory| fit_verdict(total, memory))
            })
        })
        .collect::<Vec<_>>();
    json!({"unified_memory_bytes": memory, "rows": rows})
}

fn fit_verdict(bytes: u64, memory: u64) -> &'static str {
    let ratio = bytes as f64 / memory as f64;
    if ratio >= 1.0 {
        "✗ swap/OOM risk"
    } else if ratio >= 0.85 {
        "⚠ low margin, swap possible"
    } else {
        "✓ fits in memory"
    }
}

fn print_bench_markdown(result: &BenchResult) {
    println!("# saragossa bench");
    println!();
    println!(
        "model={} quant={} backend={}",
        result.model, result.quant, result.backend
    );
    println!();
    println!("## Throughput");
    println!("| model | quant | backend | test | tokens | t/s ± stddev | samples |");
    println!("| --- | --- | --- | --- | ---: | ---: | --- |");
    for row in &result.pp {
        print_bench_row(result, row);
    }
    print_bench_row(result, &result.tg);
    println!();
    println!("## Latency");
    println!("| metric | ms | stddev |");
    println!("| --- | ---: | ---: |");
    println!(
        "| TTFT | {:.1} | {:.1} |",
        result.ttft_ms.median, result.ttft_ms.stddev
    );
    println!(
        "| TPOT | {:.2} | {:.2} |",
        result.tpot_ms.median, result.tpot_ms.stddev
    );
    println!();
    println!("## Voice E2E chain");
    println!("| STT | prefill TTFT | decode TPOT | TTS TTFA | e2e first audio |");
    println!("| ---: | ---: | ---: | ---: | ---: |");
    println!(
        "| {:.1} ms | {:.1} ms | {:.2} ms | {:.1} ms | {:.1} ms |",
        result.voice.stt_ms,
        result.voice.llm_ttft_ms,
        result.voice.decode_tpot_ms,
        result.voice.tts_ttfa_ms,
        result.voice.e2e_first_audio_ms
    );
    println!();
    println!(
        "Note: STT and TTS TTFA are measured ceilings injectable via --stt-ms/--tts-ttfa-ms; LLM TTFT/TPOT are measured in this run."
    );
}

fn print_bench_row(result: &BenchResult, row: &BenchRow) {
    println!(
        "| {} | {} | {} | {} | {} | {:.2} ± {:.2} | {} |",
        result.model,
        result.quant,
        result.backend,
        row.test,
        row.tokens,
        row.stats.mean,
        row.stats.stddev,
        row.samples
            .iter()
            .map(|sample| format!("{sample:.2}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

fn print_bench_json(result: &BenchResult) -> CliResult<()> {
    let value = json!({
        "model": result.model,
        "quant": result.quant,
        "backend": result.backend,
        "pp": result.pp.iter().map(bench_row_json).collect::<Vec<_>>(),
        "tg": bench_row_json(&result.tg),
        "latency": {
            "ttft_ms": stats_json(result.ttft_ms),
            "tpot_ms": stats_json(result.tpot_ms)
        },
        "voice_chain": {
            "stt_ms": result.voice.stt_ms,
            "llm_ttft_ms": result.voice.llm_ttft_ms,
            "decode_tpot_ms": result.voice.decode_tpot_ms,
            "tts_ttfa_ms": result.voice.tts_ttfa_ms,
            "e2e_first_audio_ms": result.voice.e2e_first_audio_ms
        }
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&value)
            .map_err(|source| cli_error(format!("serialisation json bench: {source}")))?
    );
    Ok(())
}

fn bench_row_json(row: &BenchRow) -> Value {
    json!({
        "test": row.test,
        "tokens": row.tokens,
        "tok_s": stats_json(row.stats),
        "samples": row.samples
    })
}

fn stats_json(stats: Stats) -> Value {
    json!({
        "mean": stats.mean,
        "stddev": stats.stddev,
        "median": stats.median
    })
}

fn opt_usize(value: Option<usize>) -> String {
    value
        .map(|value| value.to_string())
        .unwrap_or_else(|| "n/a".to_string())
}

fn flag_text(value: bool) -> &'static str {
    if value {
        "on"
    } else {
        "off"
    }
}

fn backend_name(backend: RuntimeKind) -> &'static str {
    match backend {
        RuntimeKind::Cpu => "cpu",
        RuntimeKind::Metal => "metal",
    }
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.1} GiB", bytes as f64 / GIB)
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{bytes} B")
    }
}

fn print_doctor_help() {
    println!(
        "Usage: saragossa doctor [--model-dir DIR ...] [--model-root DIR ...] [--format md|json] [--json]\n\nChecks this machine without loading weights or running inference. With no model options, lists local models and HF snapshots as an informational inventory. --model-root adds inventory entries; --model-dir validates a named model using its detected role. Incomplete inventory entries and unsupported roles are warnings.\nExit status: 0 when no machine or named-model check fails, 2 on failed checks or invalid arguments. HF tokens are optional and never printed."
    );
}

fn print_bench_help() {
    println!(
        "Usage: saragossa bench --model-dir DIR [--backend metal|cpu] [--format md|json] [--repeats N] [--warmups N] [--pp-tokens N ...] [--decode-tokens N] [--prompt TEXT|--prompt-file PATH] [--raw] [--stt-ms MS] [--tts-ttfa-ms MS]"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report_fixture() -> DoctorReport {
        DoctorReport {
            models: Vec::new(),
            checks: vec![Check::new(Status::Pass, "machine", "available")],
            memory: Some(16 * 1024 * 1024 * 1024),
            settings: Ok(DiagnosticSettings {
                metal: None,
                prefix_cache: true,
                prefix_cache_capacity: 4,
            }),
        }
    }

    #[test]
    fn doctor_without_models_accepts_both_json_spellings() -> CliResult<()> {
        for flags in [vec![], vec!["--json"], vec!["--format", "json"]] {
            let args = DoctorArgs::parse(flags.iter().map(|flag| (*flag).to_string()))?
                .expect("invariant: command arguments");
            assert!(args.model_dirs.is_empty());
            assert!(args.model_roots.is_empty());
            assert_eq!(
                args.format,
                if flags.is_empty() {
                    OutputFormat::Markdown
                } else {
                    OutputFormat::Json
                }
            );
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_snapshots_serialize_with_both_json_options() -> CliResult<()> {
        use std::os::unix::ffi::OsStringExt;

        let temp = tempfile::tempdir()?;
        let snapshot = temp
            .path()
            .join("models--org--repo/snapshots")
            .join(std::ffi::OsString::from_vec(b"revision-\xff".to_vec()));
        // NOTE: APFS rejects non-UTF8 names (EILSEQ); the case only exists on
        // filesystems that store raw bytes, so the test is moot here.
        if let Err(error) = std::fs::create_dir_all(&snapshot) {
            if error.raw_os_error() == Some(92) {
                return Ok(());
            }
            return Err(error.into());
        }
        for flags in [vec!["--json"], vec!["--format", "json"]] {
            let args = DoctorArgs::parse(flags.into_iter().map(str::to_string))?
                .expect("invariant: valid JSON arguments");
            assert_eq!(args.format, OutputFormat::Json);
            let mut report = report_fixture();
            let targets = resolve_model_dirs(&args, Some(temp.path()), &mut report.checks);
            let target = targets
                .iter()
                .find(|target| target.path == snapshot)
                .expect("invariant: snapshot fixture discovered");
            assert_eq!(target.scope, ModelScope::Inventory);
            report.add_model(target);
            let value: Value = serde_json::from_str(&doctor_json(&report).to_string())?;
            assert_eq!(
                value["models"][0]["path"],
                snapshot.to_string_lossy().as_ref()
            );
            assert_eq!(value["ok"], true);
            assert!(report
                .checks
                .iter()
                .any(|check| check.status == Status::Warn));
            assert_eq!(
                crate::cli_exit_code(&report.outcome()),
                std::process::ExitCode::SUCCESS
            );
        }
        Ok(())
    }

    #[test]
    fn report_and_cli_exit_codes_agree_for_pass_warning_and_failure() -> CliResult<()> {
        let mut report = report_fixture();
        for status in [Status::Pass, Status::Warn, Status::Fail] {
            report.checks.push(Check::new(status, "probe", "detail"));
            let success = status != Status::Fail;
            let expected = if success {
                std::process::ExitCode::SUCCESS
            } else {
                std::process::ExitCode::from(2)
            };
            assert_eq!(crate::cli_exit_code(&report.outcome()), expected);
            let value: Value = serde_json::from_str(&doctor_json(&report).to_string())?;
            assert_eq!(value["ok"], success);
            assert_eq!(value["models"], json!([]));
            assert!(value["fit_check"].is_object());
            assert!(value["measured_ceilings"].is_object());
            assert_eq!(value["health"][0]["status"], "✓");
        }
        Ok(())
    }

    #[test]
    fn runtime_report_displays_linear_and_prefix_capacity_from_snapshot() {
        let mut metal = MetalSettings {
            qmm_na: true,
            resident_full: true,
            resident_linear: true,
            resident_prefill: true,
            gpu_sampler: true,
            lightbatch_qmm2: true,
            lightbatch_moe2: true,
        };
        for (linear, cap) in [(true, 4), (false, 0), (true, 19)] {
            metal.resident_linear = linear;
            let settings = DiagnosticSettings {
                metal: Some(metal),
                prefix_cache: true,
                prefix_cache_capacity: cap,
            };
            let checks = health::runtime_checks(&Ok(settings), Some("26.0"));
            assert!(checks
                .iter()
                .any(|check| check.name == "resident full decode"
                    && check
                        .detail
                        .contains(&format!("linear={}", flag_text(linear)))));
            assert!(checks.iter().any(|check| check.name == "prefix-cache"
                && check.detail.contains(&format!("cap={cap} "))));
            assert!(checks.iter().all(|check| check.status != Status::Fail));
        }
    }

    #[test]
    fn invalid_models_preserve_errors_and_do_not_stop_the_report() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let mut report = report_fixture();
        let missing = temp.path().join("missing");
        report.add_model(&ModelTarget {
            path: missing,
            scope: ModelScope::Named,
        });
        std::fs::write(temp.path().join("config.json"), b"not json")?;
        let target = ModelTarget {
            path: temp.path().to_path_buf(),
            scope: ModelScope::Named,
        };
        report.add_model(&target);
        std::fs::write(
            temp.path().join("config.json"),
            br#"{"model_type":"qwen3"}"#,
        )?;
        let summary = load_model_summary(temp.path(), ModelScope::Named)?;
        assert!(summary
            .validation_errors
            .iter()
            .any(|error| error.starts_with("LLM config:")));
        assert!(summary
            .validation_errors
            .iter()
            .any(|error| error.contains("tokenizer.json")));
        report.add_model(&target);
        assert_eq!(
            report
                .checks
                .iter()
                .filter(|check| check.status == Status::Fail)
                .count(),
            3
        );
        let value = doctor_json(&report);
        assert_eq!(value["ok"], false);
        assert!(value["models"][1]["validation_errors"]
            .as_array()
            .is_some_and(|errors| errors.len() >= 2));
        assert!(value.to_string().contains("config.json"));
        assert!(value.to_string().contains("tokenizer.json"));
        assert_eq!(
            crate::cli_exit_code(&report.outcome()),
            std::process::ExitCode::from(2)
        );
        Ok(())
    }

    #[test]
    fn model_roots_report_missing_paths_and_accept_empty_directories() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let mut report = report_fixture();
        let mut args = DoctorArgs {
            model_dirs: Vec::new(),
            model_roots: vec![temp.path().to_path_buf()],
            format: OutputFormat::Json,
        };
        assert!(resolve_model_dirs(&args, None, &mut report.checks).is_empty());
        assert!(report.outcome().is_ok());
        args.model_roots.push(temp.path().join("missing"));
        assert!(resolve_model_dirs(&args, None, &mut report.checks).is_empty());
        assert!(report.outcome().is_ok());
        assert!(report
            .checks
            .iter()
            .any(|check| check.status == Status::Warn));
        Ok(())
    }

    #[test]
    fn fit_failure_changes_exit_status() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        std::fs::write(
            temp.path().join("config.json"),
            br#"{"model_type":"qwen3"}"#,
        )?;
        let mut model = load_model_summary(temp.path(), ModelScope::Named)?;
        let mut report = report_fixture();
        model.weight_bytes = report.memory.expect("invariant: memory fixture");
        report.models.push(model);
        report.check_memory_fit();
        assert_eq!(
            crate::cli_exit_code(&report.outcome()),
            std::process::ExitCode::from(2)
        );
        Ok(())
    }

    #[test]
    fn maximum_context_memory_estimates_only_warn() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        std::fs::write(
            temp.path().join("config.json"),
            br#"{"model_type":"qwen3"}"#,
        )?;
        let gib = 1024 * 1024 * 1024;
        for kv_bytes in [8 * gib, 32 * gib] {
            let mut report = report_fixture();
            for _ in 0..2 {
                let mut model = load_model_summary(temp.path(), ModelScope::Named)?;
                model.weight_bytes = 2 * gib;
                model.context = Some(128 * 1024);
                model.kv_bytes_at_context = Some(kv_bytes);
                report.models.push(model);
            }
            report.check_memory_fit();
            let warnings = report
                .checks
                .iter()
                .filter(|check| check.status == Status::Warn)
                .collect::<Vec<_>>();
            assert_eq!(warnings.len(), if kv_bytes == 8 * gib { 1 } else { 3 });
            assert!(warnings
                .iter()
                .any(|check| check.name == "aggregate memory fit"));
            assert_eq!(doctor_json(&report)["ok"], true);
            assert_eq!(
                crate::cli_exit_code(&report.outcome()),
                std::process::ExitCode::SUCCESS
            );
        }
        Ok(())
    }

    #[test]
    fn mixed_cache_is_informational_even_when_incomplete_or_larger_than_ram() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let families = [
            "qwen3",
            "whisper",
            "qwen3_tts",
            "bert",
            "voxtral",
            "chatterbox",
        ];
        for family in families {
            let snapshot = temp
                .path()
                .join(format!("models--org--{family}/snapshots/123456789abcdef"));
            std::fs::create_dir_all(&snapshot)?;
            std::fs::write(
                snapshot.join("config.json"),
                json!({"model_type": family}).to_string(),
            )?;
            // Deliberately invalid headers: inventory must not run a weight validator.
            std::fs::write(snapshot.join("model.safetensors"), b"inventory only")?;
        }
        let partial = temp
            .path()
            .join("models--org--partial/snapshots/abcdef0123456789");
        std::fs::create_dir_all(&partial)?;
        let args = DoctorArgs::parse(Vec::<String>::new())?.expect("invariant: default args");
        let mut report = report_fixture();
        report.memory = Some(1);
        let targets = resolve_model_dirs(&args, Some(temp.path()), &mut report.checks);
        for target in targets
            .iter()
            .filter(|target| target.path.starts_with(temp.path()))
        {
            assert_eq!(target.scope, ModelScope::Inventory);
            report.add_model(target);
        }
        report.check_memory_fit();
        assert_eq!(report.models.len(), families.len() + 1);
        assert!(report
            .models
            .iter()
            .all(|model| model.validation_errors.is_empty()));
        assert!(report.models.iter().any(|model| model
            .warnings
            .iter()
            .any(|warning| warning.contains("tokenizer.json"))));
        assert!(report.models.iter().any(|model| model
            .warnings
            .iter()
            .any(|warning| warning.contains("unsupported"))));
        assert!(report
            .checks
            .iter()
            .all(|check| check.status != Status::Fail));
        let value = doctor_json(&report);
        assert_eq!(value["ok"], true);
        assert_eq!(value["fit_check"]["rows"], json!([]));
        assert!(report
            .models
            .iter()
            .any(|model| model.name == "org/whisper@12345678"));
        assert_eq!(
            crate::cli_exit_code(&report.outcome()),
            std::process::ExitCode::SUCCESS
        );
        // A genuine machine failure still controls the exit code with this cache.
        report
            .checks
            .push(Check::new(Status::Fail, "machine", "unavailable"));
        assert_eq!(
            crate::cli_exit_code(&report.outcome()),
            std::process::ExitCode::from(2)
        );
        Ok(())
    }

    #[test]
    fn naming_an_inventory_model_promotes_missing_artifacts_to_failure() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let model = temp.path().join("qwen");
        std::fs::create_dir(&model)?;
        std::fs::write(model.join("config.json"), br#"{"model_type":"qwen3"}"#)?;
        let mut args = DoctorArgs {
            model_dirs: Vec::new(),
            model_roots: vec![temp.path().to_path_buf()],
            format: OutputFormat::Json,
        };
        for scope in [ModelScope::Inventory, ModelScope::Named] {
            if scope == ModelScope::Named {
                args.model_dirs.push(model.clone());
            }
            let mut report = report_fixture();
            let targets = resolve_model_dirs(&args, None, &mut report.checks);
            assert_eq!(targets.len(), 1);
            assert_eq!(targets[0].scope, scope);
            report.add_model(&targets[0]);
            assert_eq!(report.is_healthy(), scope == ModelScope::Inventory);
            let summary = &report.models[0];
            let issues = if scope == ModelScope::Inventory {
                &summary.warnings
            } else {
                &summary.validation_errors
            };
            assert!(issues.iter().any(|issue| issue.contains("tokenizer.json")));
        }
        Ok(())
    }

    #[test]
    fn unsupported_named_models_warn_and_do_not_fail_memory_fit() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        for family in ["voxtral", "chatterbox", "future_model"] {
            std::fs::write(
                temp.path().join("config.json"),
                json!({"model_type": family}).to_string(),
            )?;
            std::fs::write(temp.path().join("model.safetensors"), b"not an LLM")?;
            let mut report = report_fixture();
            report.memory = Some(1);
            report.add_model(&ModelTarget {
                path: temp.path().to_path_buf(),
                scope: ModelScope::Named,
            });
            report.check_memory_fit();
            assert!(report.is_healthy());
            assert!(report
                .checks
                .iter()
                .any(|check| check.status == Status::Warn && check.detail.contains("unsupported")));
            assert_eq!(
                crate::cli_exit_code(&report.outcome()),
                std::process::ExitCode::SUCCESS
            );
        }
        Ok(())
    }

    #[test]
    fn aggregate_fit_counts_only_named_models() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        std::fs::write(
            temp.path().join("config.json"),
            br#"{"model_type":"qwen3"}"#,
        )?;
        let mut report = report_fixture();
        report.memory = Some(10);
        for scope in [ModelScope::Named, ModelScope::Inventory] {
            let mut model = load_model_summary(temp.path(), scope)?;
            model.weight_bytes = 6;
            report.models.push(model);
        }
        report.check_memory_fit();
        assert!(report.is_healthy());
        assert_eq!(
            doctor_json(&report)["fit_check"]["rows"]
                .as_array()
                .map(Vec::len),
            Some(1)
        );
        report.models[1].scope = ModelScope::Named;
        report.check_memory_fit();
        assert!(!report.is_healthy());
        assert!(report
            .checks
            .iter()
            .any(|check| check.name == "aggregate memory fit"));
        Ok(())
    }

    #[test]
    fn help_returns_before_loading_models() {
        for flag in ["--help", "-h"] {
            assert!(run_doctor([flag.to_owned()]).is_ok());
            assert!(run_bench([flag.to_owned()]).is_ok());
        }
    }

    #[cfg(feature = "devtools")]
    #[test]
    fn bf16_detection_rejects_f16_and_f32() {
        assert!(raw_is_bf16(&json!({"torch_dtype": "bfloat16"})));
        assert!(raw_is_bf16(&json!({"text_config": {"dtype": "bfloat16"}})));
        assert!(!raw_is_bf16(&json!({"torch_dtype": "float16"})));
        assert!(!raw_is_bf16(&json!({"dtype": "float32"})));
        assert!(!raw_is_bf16(&json!({})));
    }

    #[test]
    fn doctor_args_accept_repeated_model_dirs() {
        let args = DoctorArgs::parse([
            "--model-dir".to_string(),
            "models/a".to_string(),
            "--model-dir".to_string(),
            "models/b".to_string(),
            "--format".to_string(),
            "json".to_string(),
        ])
        .expect("invariant: valid doctor args")
        .expect("invariant: command doctor");

        assert_eq!(args.model_dirs.len(), 2);
        assert_eq!(args.format, OutputFormat::Json);
    }

    #[test]
    fn bench_args_default_long_pp_suite() {
        let args = BenchArgs::parse([
            "--model-dir".to_string(),
            "models/a".to_string(),
            "--repeats".to_string(),
            "2".to_string(),
        ])
        .expect("invariant: valid bench args")
        .expect("invariant: command bench");

        assert_eq!(args.pp_tokens, vec![264, 8192, 32768]);
        assert_eq!(args.repeats, 2);
        assert_eq!(args.decode_tokens, 128);
    }

    #[test]
    fn stats_reports_sample_stddev() {
        let got = stats(&[10.0, 12.0, 14.0]);

        assert!((got.mean - 12.0).abs() < f64::EPSILON);
        assert!((got.stddev - 2.0).abs() < f64::EPSILON);
        assert!((got.median - 12.0).abs() < f64::EPSILON);
    }
}
