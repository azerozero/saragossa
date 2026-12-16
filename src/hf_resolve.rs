//! Local resolution and Hugging Face cache for Saragossa commands.

use std::collections::HashSet;
use std::env;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use hf_hub::api::sync::{ApiBuilder, ApiError};
use hf_hub::{Cache, Repo, RepoType};

use crate::{cli_error, next_value, CliResult};

const REQUIRED_FILES: &[&str] = &["config.json", "tokenizer.json"];
const OPTIONAL_FILES: &[&str] = &[
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
];

/// A model already present in the HF cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CachedModel {
    /// Identifiant Hugging Face reconstruit.
    pub(super) id: String,
    /// Local snapshot usable by `ModelAssets::load_local`.
    pub(super) snapshot: PathBuf,
    /// Total size of the files the snapshot points to.
    pub(super) size_bytes: u64,
}

/// Errors from resolving or downloading a Hugging Face model.
#[derive(Debug)]
pub(super) enum HfResolveError {
    InvalidModelRef(String),
    PathNotFound(PathBuf),
    MissingPathHome,
    MissingHome,
    MissingRepoFile { repo: String, file: &'static str },
    MissingWeights(String),
    GatedModel { repo: String },
    Api { context: String, source: ApiError },
    Io { context: String, source: io::Error },
}

impl Display for HfResolveError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidModelRef(value) => write!(
                f,
                "invalid model: {value}; expected an existing local path or an HF org/repo id"
            ),
            Self::PathNotFound(path) => write!(f, "path not found: {}", path.display()),
            Self::MissingPathHome => f.write_str("cannot expand ~: HOME is unavailable"),
            Self::MissingHome => f.write_str(
                "Hugging Face cache not found: HF_HUB_CACHE/HF_HOME unset and HOME unavailable",
            ),
            Self::MissingRepoFile { repo, file } => {
                write!(f, "HF repo {repo}: required file missing: {file}")
            }
            Self::MissingWeights(repo) => {
                write!(f, "HF repo {repo}: no root *.safetensors shard found")
            }
            Self::GatedModel { repo } => write!(
                f,
                "gated or private model: accept the license at https://huggingface.co/{repo} then export HF_TOKEN"
            ),
            Self::Api { context, source } => write!(f, "{context}: {source}"),
            Self::Io { context, source } => write!(f, "{context}: {source}"),
        }
    }
}

impl Error for HfResolveError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Api { source, .. } => Some(source),
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Download options; local paths do not use revision or cache settings.
#[derive(Debug, Default)]
pub(super) struct ResolveOptions {
    pub(super) revision: Option<String>,
    pub(super) cache_dir: Option<PathBuf>,
}

/// Classification is offline; local paths are validated when resolved.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ModelReference {
    Local(PathBuf),
    HuggingFace(String),
}

impl ModelReference {
    pub(super) fn parse(value: &str) -> Result<Self, HfResolveError> {
        let home = env::var_os("HOME").filter(|home| !home.is_empty());
        Self::parse_with_home(value, home.as_deref().map(Path::new))
    }

    fn parse_with_home(value: &str, home: Option<&Path>) -> Result<Self, HfResolveError> {
        if value.is_empty() {
            return Err(HfResolveError::InvalidModelRef(value.to_string()));
        }
        let path = expand_home(value, home)?;
        if local_path_exists(&path)? || is_local_path(value) || !is_hf_model_id(value) {
            Ok(Self::Local(path))
        } else {
            Ok(Self::HuggingFace(value.to_string()))
        }
    }

    pub(super) fn resolve(&self, options: &ResolveOptions) -> Result<PathBuf, HfResolveError> {
        match self {
            Self::Local(path) => {
                if local_path_exists(path)? {
                    Ok(path.clone())
                } else {
                    Err(HfResolveError::PathNotFound(path.clone()))
                }
            }
            Self::HuggingFace(repo) => pull_hf_model(repo, options),
        }
    }
}

pub(super) fn expand_home(value: &str, home: Option<&Path>) -> Result<PathBuf, HfResolveError> {
    if value == "~" {
        Ok(home.ok_or(HfResolveError::MissingPathHome)?.to_path_buf())
    } else if let Some(relative) = value.strip_prefix("~/") {
        Ok(home
            .ok_or(HfResolveError::MissingPathHome)?
            .join(relative.trim_start_matches('/')))
    } else {
        Ok(PathBuf::from(value))
    }
}

fn is_local_path(value: &str) -> bool {
    value.starts_with("./")
        || value.starts_with("../")
        || value.starts_with('/')
        || value.starts_with('~')
}

fn local_path_exists(path: &Path) -> Result<bool, HfResolveError> {
    path.try_exists().map_err(|source| HfResolveError::Io {
        context: format!("checking local model {}", path.display()),
        source,
    })
}

/// Resolves a local model or downloads a missing HF repo.
pub(super) fn resolve_model(value: &str) -> Result<PathBuf, HfResolveError> {
    ModelReference::parse(value)?.resolve(&ResolveOptions::default())
}

/// Downloads without loading weights and reports the snapshot's logical size.
pub(super) fn pull_model(
    value: &str,
    options: &ResolveOptions,
) -> Result<CachedModel, HfResolveError> {
    let snapshot = ModelReference::parse(value)?.resolve(options)?;
    Ok(CachedModel {
        id: value.to_string(),
        size_bytes: dir_size_following_links(&snapshot)?,
        snapshot,
    })
}

/// Sous-commande `saragossa list`.
pub(super) fn run_list(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let mut cache_dir = None;
    let mut models_dir = PathBuf::from("models");
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_list_help();
                return Ok(());
            }
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_value(&mut iter, "--cache-dir")?)),
            "--models-dir" => models_dir = PathBuf::from(next_value(&mut iter, "--models-dir")?),
            other => return Err(cli_error(format!("unknown list argument: {other}"))),
        }
    }
    let cache_dir = match cache_dir {
        Some(path) => path,
        None => hf_cache_dir_from_env()?,
    };
    let models = discover_local_models(&cache_dir, &models_dir)?;
    if models.is_empty() {
        println!(
            "no model ready in {} or {}",
            cache_dir.display(),
            models_dir.display()
        );
        return Ok(());
    }
    println!("{:<48} {:<56} {:>12}", "MODEL", "PATH", "SIZE");
    for model in models {
        println!(
            "{:<48} {:<56} {:>12}",
            model.id,
            model.snapshot.display(),
            human_size(model.size_bytes)
        );
    }
    Ok(())
}

fn print_list_help() {
    println!(
        "Usage: saragossa list [--cache-dir DIR] [--models-dir DIR]\n\n\
         Lists Hugging Face cache snapshots and local models containing config.json."
    );
}

fn pull_hf_model(repo_id: &str, options: &ResolveOptions) -> Result<PathBuf, HfResolveError> {
    let cache_dir = match &options.cache_dir {
        Some(path) => path.clone(),
        None => hf_cache_dir_from_env()?,
    };
    let cache = Cache::new(cache_dir);
    let mut builder = ApiBuilder::from_cache(cache).with_progress(true);
    if let Ok(endpoint) = env::var("HF_ENDPOINT") {
        if !endpoint.trim().is_empty() {
            builder = builder.with_endpoint(endpoint);
        }
    }
    if let Some(token) = hf_token_from_env() {
        builder = builder.with_token(Some(token));
    }
    let api = builder.build().map_err(|source| HfResolveError::Api {
        context: "initializing Hugging Face API".to_string(),
        source,
    })?;
    let revision = options.revision.as_deref().unwrap_or("main");
    let repo = api.repo(Repo::with_revision(
        repo_id.to_string(),
        RepoType::Model,
        revision.to_string(),
    ));
    let info = repo
        .info()
        .map_err(|source| map_hf_error(repo_id, "reading HF repo metadata", source))?;
    let sibling_names = info
        .siblings
        .iter()
        .map(|sibling| sibling.rfilename.clone())
        .collect::<Vec<_>>();
    let files = files_to_download(repo_id, &sibling_names)?;
    let mut snapshot = None;
    for file in files {
        eprintln!("saragossa pull {repo_id} --revision {revision}: {file}");
        let path = repo
            .get(&file)
            .map_err(|source| map_hf_error(repo_id, format!("downloading {file}"), source))?;
        if snapshot.is_none() {
            snapshot = path.parent().map(Path::to_path_buf);
        }
    }
    snapshot.ok_or_else(|| HfResolveError::MissingWeights(repo_id.to_string()))
}

fn map_hf_error(repo_id: &str, context: impl Into<String>, source: ApiError) -> HfResolveError {
    if is_hf_auth_error(&source) {
        HfResolveError::GatedModel {
            repo: repo_id.to_string(),
        }
    } else {
        HfResolveError::Api {
            context: context.into(),
            source,
        }
    }
}

fn is_hf_auth_error(error: &ApiError) -> bool {
    let rendered = error.to_string();
    rendered.contains("http status: 401") || rendered.contains("http status: 403")
}

fn hf_token_from_env() -> Option<String> {
    env_token("HF_TOKEN").or_else(|| env_token("HUGGING_FACE_HUB_TOKEN"))
}

/// Checks the resolver's credential sources without returning a secret.
pub(super) fn hf_token_present(cache_dir: Option<&Path>) -> bool {
    hf_token_from_env().is_some()
        || cache_dir.is_some_and(|path| Cache::new(path.to_path_buf()).token().is_some())
}

fn env_token(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Tells whether the reference looks like a Hugging Face `org/repo` id.
pub(super) fn is_hf_model_id(value: &str) -> bool {
    if value.contains("://") || value.contains('\\') || is_local_path(value) {
        return false;
    }
    let parts = value.split('/').collect::<Vec<_>>();
    if parts.len() != 2 {
        return false;
    }
    parts.iter().all(|part| {
        !part.is_empty()
            && *part != "."
            && *part != ".."
            && !part.starts_with('.')
            && !part.ends_with('.')
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    })
}

fn files_to_download(repo_id: &str, siblings: &[String]) -> Result<Vec<String>, HfResolveError> {
    let names = siblings.iter().map(String::as_str).collect::<HashSet<_>>();
    let mut selected = Vec::new();
    for required in REQUIRED_FILES {
        if !names.contains(required) {
            return Err(HfResolveError::MissingRepoFile {
                repo: repo_id.to_string(),
                file: required,
            });
        }
        selected.push((*required).to_string());
    }
    for optional in OPTIONAL_FILES {
        if names.contains(optional) {
            selected.push((*optional).to_string());
        }
    }
    let mut weights = siblings
        .iter()
        .filter(|name| is_root_safetensor(name))
        .cloned()
        .collect::<Vec<_>>();
    if weights.is_empty() {
        return Err(HfResolveError::MissingWeights(repo_id.to_string()));
    }
    weights.sort();
    selected.extend(weights);
    selected.sort();
    selected.dedup();
    Ok(selected)
}

fn is_root_safetensor(name: &str) -> bool {
    !name.contains('/') && name.ends_with(".safetensors")
}

/// Returns the HF cache directory configured by the environment.
///
/// # Errors
///
/// Returns an error if no home directory can be resolved.
pub(super) fn hf_cache_dir_from_env() -> Result<PathBuf, HfResolveError> {
    crate::hf_cache::hf_cache_dir_from_env().ok_or(HfResolveError::MissingHome)
}

/// Lists local HF snapshots that carry a `config.json`, with their size.
///
/// # Errors
///
/// Returns an error if the cache is unreadable.
pub(super) fn list_cached_models(cache_dir: &Path) -> Result<Vec<CachedModel>, HfResolveError> {
    if !cache_dir.exists() {
        return Ok(Vec::new());
    }
    let mut models = Vec::new();
    for repo_entry in read_dir(cache_dir, "reading Hugging Face cache")? {
        let repo_entry = repo_entry.map_err(|source| HfResolveError::Io {
            context: format!("reading entry {}", cache_dir.display()),
            source,
        })?;
        let repo_name = repo_entry.file_name();
        let Some(repo_name) = repo_name.to_str() else {
            continue;
        };
        let Some(id) = repo_id_from_cache_folder(repo_name) else {
            continue;
        };
        let snapshots_dir = repo_entry.path().join("snapshots");
        if !snapshots_dir.is_dir() {
            continue;
        }
        for snapshot_entry in read_dir(&snapshots_dir, "reading Hugging Face snapshots")? {
            let snapshot_entry = snapshot_entry.map_err(|source| HfResolveError::Io {
                context: format!("reading entry {}", snapshots_dir.display()),
                source,
            })?;
            let snapshot = snapshot_entry.path();
            if !snapshot.join("config.json").exists() {
                continue;
            }
            let size_bytes = dir_size_following_links(&snapshot)?;
            models.push(CachedModel {
                id: id.clone(),
                snapshot,
                size_bytes,
            });
        }
    }
    models.sort_by(|left, right| {
        left.id
            .cmp(&right.id)
            .then_with(|| left.snapshot.cmp(&right.snapshot))
    });
    Ok(models)
}

/// Lists the ready models of the HF cache and of a local directory.
///
/// # Errors
///
/// Returns an error if any existing directory is unreadable.
pub(super) fn discover_local_models(
    cache_dir: &Path,
    models_dir: &Path,
) -> Result<Vec<CachedModel>, HfResolveError> {
    let mut models = list_cached_models(cache_dir)?;
    models.extend(list_models_directory(models_dir)?);
    models.sort_by(|left, right| {
        left.id
            .cmp(&right.id)
            .then_with(|| left.snapshot.cmp(&right.snapshot))
    });
    models.dedup_by(|left, right| left.snapshot == right.snapshot);
    Ok(models)
}

fn list_models_directory(models_dir: &Path) -> Result<Vec<CachedModel>, HfResolveError> {
    if !models_dir.exists() {
        return Ok(Vec::new());
    }
    let mut models = Vec::new();
    for entry in read_dir(models_dir, "reading models directory")? {
        let entry = entry.map_err(|source| HfResolveError::Io {
            context: format!("reading entry {}", models_dir.display()),
            source,
        })?;
        let path = entry.path();
        if !path.join("config.json").is_file() {
            continue;
        }
        let Some(id) = path
            .file_name()
            .and_then(|name| name.to_str())
            .map(ToString::to_string)
        else {
            continue;
        };
        models.push(CachedModel {
            id,
            size_bytes: dir_size_following_links(&path)?,
            snapshot: path,
        });
    }
    Ok(models)
}

fn read_dir(path: &Path, context: &'static str) -> Result<fs::ReadDir, HfResolveError> {
    fs::read_dir(path).map_err(|source| HfResolveError::Io {
        context: format!("{context}: {}", path.display()),
        source,
    })
}

/// Rebuilds the `org/repo` id from a `models--org--repo` cache directory.
pub(super) fn repo_id_from_cache_folder(name: &str) -> Option<String> {
    let encoded = name.strip_prefix("models--")?;
    if encoded.is_empty() {
        return None;
    }
    let (namespace, repo) = encoded
        .split_once("--")
        .map_or((encoded, None), |(namespace, repo)| (namespace, Some(repo)));
    if namespace.is_empty() || repo.is_some_and(str::is_empty) {
        return None;
    }
    Some(match repo {
        Some(repo) => format!("{namespace}/{repo}"),
        None => namespace.to_string(),
    })
}

fn dir_size_following_links(root: &Path) -> Result<u64, HfResolveError> {
    let mut total = 0_u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(path) = stack.pop() {
        for entry in read_dir(&path, "computing HF snapshot size")? {
            let entry = entry.map_err(|source| HfResolveError::Io {
                context: format!("reading entry {}", path.display()),
                source,
            })?;
            let entry_path = entry.path();
            let metadata = fs::metadata(&entry_path).map_err(|source| HfResolveError::Io {
                context: format!("stat {}", entry_path.display()),
                source,
            })?;
            if metadata.is_dir() {
                stack.push(entry_path);
            } else if metadata.is_file() {
                total = total.saturating_add(metadata.len());
            }
        }
    }
    Ok(total)
}

fn human_size(bytes: u64) -> String {
    const UNITS: &[&str] = &["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0_usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_hf_ids_without_accepting_paths() {
        assert!(is_hf_model_id("mlx-community/Qwen3-4B"));
        assert!(!is_hf_model_id("Qwen3-4B"));
        assert!(!is_hf_model_id("/models/Qwen3-4B"));
        assert!(!is_hf_model_id("org/repo/extra"));
        assert!(!is_hf_model_id("https://huggingface.co/org/repo"));
        assert!(!is_hf_model_id("./repo"));
        assert!(!is_hf_model_id("../repo"));
        assert!(!is_hf_model_id("~/repo"));
        assert!(!is_hf_model_id("~user/repo"));
    }

    #[test]
    fn classifies_remote_reference_without_network() -> CliResult<()> {
        assert_eq!(
            ModelReference::parse("saragossa-test-org/nonexistent-model")?,
            ModelReference::HuggingFace("saragossa-test-org/nonexistent-model".to_string())
        );
        Ok(())
    }

    #[test]
    fn existing_relative_path_wins_over_hf_id() -> CliResult<()> {
        let temp = tempfile::Builder::new()
            .prefix("model-reference-")
            .tempdir_in(".")?;
        let namespace = temp
            .path()
            .file_name()
            .ok_or_else(|| cli_error("test directory has no name"))?;
        let relative = PathBuf::from(namespace).join("repo");
        fs::create_dir(&relative)?;
        let value = relative
            .to_str()
            .ok_or_else(|| cli_error("test path is not UTF-8"))?;
        assert!(is_hf_model_id(value));
        assert_eq!(
            ModelReference::parse(value)?,
            ModelReference::Local(relative.clone())
        );
        assert_eq!(resolve_model(value)?, relative);
        Ok(())
    }

    #[test]
    fn missing_explicit_paths_never_resolve_as_hf_ids() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let absolute = temp.path().join("missing").to_string_lossy().into_owned();
        for value in [
            "./saragossa-test-missing/model",
            "../saragossa-test-missing/model",
            absolute.as_str(),
            "~/missing",
            "~saragossa-test-missing/model",
        ] {
            let reference = ModelReference::parse_with_home(value, Some(temp.path()))?;
            assert!(matches!(reference, ModelReference::Local(_)), "{value}");
            let result = reference.resolve(&ResolveOptions::default());
            assert!(
                matches!(result, Err(HfResolveError::PathNotFound(_))),
                "{value}"
            );
            assert!(result
                .expect_err("invariant: missing path")
                .to_string()
                .contains("path not found"));
        }
        Ok(())
    }

    #[test]
    fn expands_home_without_changing_the_environment() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let model = temp.path().join("model");
        fs::create_dir(&model)?;
        let reference = ModelReference::parse_with_home("~/model", Some(temp.path()))?;
        assert_eq!(reference.resolve(&ResolveOptions::default())?, model);
        assert_eq!(
            ModelReference::parse_with_home("~", Some(temp.path()))?,
            ModelReference::Local(temp.path().to_path_buf())
        );
        assert!(matches!(
            ModelReference::parse_with_home("~/model", None),
            Err(HfResolveError::MissingPathHome)
        ));
        Ok(())
    }

    #[test]
    fn redundant_separators_after_tilde_stay_under_home() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let model = temp.path().join("models/chat");
        fs::create_dir_all(&model)?;
        for value in ["~//models/chat", "~///models/chat"] {
            let reference = ModelReference::parse_with_home(value, Some(temp.path()))?;
            assert_eq!(reference, ModelReference::Local(model.clone()));
            assert_eq!(reference.resolve(&ResolveOptions::default())?, model);
        }
        Ok(())
    }

    #[test]
    fn pull_local_directory_reports_size_without_model_loading() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        // Deliberately not a loadable model: pulling only inspects files.
        fs::write(temp.path().join("config.json"), b"{}")?;
        fs::write(temp.path().join("model.safetensors"), b"weights")?;
        let value = temp
            .path()
            .to_str()
            .ok_or_else(|| cli_error("test path is not UTF-8"))?;
        let model = pull_model(value, &ResolveOptions::default())?;
        assert_eq!(model.snapshot, temp.path());
        assert_eq!(model.size_bytes, 9);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn pull_counts_snapshot_symlink_targets() -> CliResult<()> {
        let temp = tempfile::tempdir()?;
        let snapshot = temp.path().join("snapshot");
        fs::create_dir(&snapshot)?;
        fs::write(temp.path().join("blob"), b"weights")?;
        std::os::unix::fs::symlink("../blob", snapshot.join("model.safetensors"))?;
        let model = pull_model(
            snapshot
                .to_str()
                .ok_or_else(|| cli_error("test path is not UTF-8"))?,
            &ResolveOptions::default(),
        )?;
        assert_eq!(model.size_bytes, 7);
        Ok(())
    }

    #[test]
    fn resolve_model_prefers_existing_local_path() {
        let temp = tempfile::tempdir().expect("invariant: tempdir disponible");
        let resolved = resolve_model(
            temp.path()
                .to_str()
                .expect("invariant: temporary path is UTF-8"),
        )
        .expect("invariant: existing local path accepted");

        assert_eq!(resolved, temp.path());
    }

    #[test]
    fn reconstructs_repo_id_from_cache_folder() {
        assert_eq!(
            repo_id_from_cache_folder("models--mlx-community--Qwen3-4B").as_deref(),
            Some("mlx-community/Qwen3-4B")
        );
        assert_eq!(
            repo_id_from_cache_folder("models--gpt2").as_deref(),
            Some("gpt2")
        );
        assert_eq!(repo_id_from_cache_folder("datasets--org--repo"), None);
    }

    #[test]
    fn lists_models_from_fake_cache() {
        let temp = tempfile::tempdir().expect("invariant: tempdir disponible");
        let snapshot = temp
            .path()
            .join("models--org--repo")
            .join("snapshots")
            .join("abc123");
        fs::create_dir_all(&snapshot).expect("invariant: snapshot directory created");
        fs::write(snapshot.join("config.json"), b"{}").expect("invariant: test config written");
        fs::write(snapshot.join("tokenizer.json"), b"tok")
            .expect("invariant: test tokenizer written");
        fs::write(snapshot.join("model.safetensors"), vec![0_u8; 7])
            .expect("invariant: test shard written");

        let models = list_cached_models(temp.path()).expect("invariant: readable test cache");

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "org/repo");
        assert_eq!(models[0].size_bytes, 12);
    }

    #[test]
    fn discovers_cache_and_models_directory() {
        let temp = tempfile::tempdir().expect("invariant: tempdir disponible");
        let cache = temp.path().join("hub");
        let snapshot = cache
            .join("models--org--cached")
            .join("snapshots")
            .join("abc123");
        fs::create_dir_all(&snapshot).expect("invariant: snapshot created");
        fs::write(snapshot.join("config.json"), b"{}").expect("invariant: cache config written");

        let models_dir = temp.path().join("models");
        let local = models_dir.join("local-model");
        fs::create_dir_all(&local).expect("invariant: local model created");
        fs::write(local.join("config.json"), b"{}").expect("invariant: local config written");

        let models =
            discover_local_models(&cache, &models_dir).expect("invariant: readable sources");

        assert_eq!(
            models
                .iter()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            vec!["local-model", "org/cached"]
        );
        assert!(models.iter().any(|model| model.snapshot == local));
        assert!(models.iter().any(|model| model.snapshot == snapshot));
    }

    #[test]
    fn selects_required_optional_and_root_weights() {
        let siblings = vec![
            "config.json".to_string(),
            "tokenizer.json".to_string(),
            "tokenizer_config.json".to_string(),
            "model.safetensors.index.json".to_string(),
            "model-00002-of-00002.safetensors".to_string(),
            "model-00001-of-00002.safetensors".to_string(),
            "onnx/model.safetensors".to_string(),
        ];

        let files =
            files_to_download("org/repo", &siblings).expect("invariant: minimal files present");

        assert!(files.contains(&"config.json".to_string()));
        assert!(files.contains(&"tokenizer.json".to_string()));
        assert!(files.contains(&"tokenizer_config.json".to_string()));
        assert!(files.contains(&"model.safetensors.index.json".to_string()));
        assert!(files.contains(&"model-00001-of-00002.safetensors".to_string()));
        assert!(files.contains(&"model-00002-of-00002.safetensors".to_string()));
        assert!(!files.contains(&"onnx/model.safetensors".to_string()));
    }
}
