//! DFlash loop with a resident drafter: block proposal on GPU
//! (`decode_resident::dflash`), resident row verification with captures
//! (rollback by truncation, no replay), drafter context fed with the committed
//! target hidden states. Same acceptance as the CPU loop
//! `generate_greedy_dflash_batched_with_options` (oracle), per-turn cost bounded
//! by the verification.

use super::super::*;
use super::dflash_tree::DFlashTree;
use crate::decode_resident::dflash::DFlashResident;
use crate::decode_resident::GpuTensor;
use crate::metal_backend::{commit_and_wait, read_f32_buffer, read_u32_buffer, MetalExecutor};
use crate::DFlashDraft;

/// The loader validates the types and the number of layers before this decision.
pub(in crate::decoder) fn drafter_window(types: &[String], window: Option<usize>) -> Option<usize> {
    types
        .iter()
        .all(|kind| kind == "sliding_attention")
        .then_some(window)
        .flatten()
        .filter(|&window| window > 0)
}

/// Validates coverage before allocation and computes the physical reserve.
fn drafter_layout(
    prompt: usize,
    max_new: usize,
    block: usize,
    window: Option<usize>,
    captured_from: usize,
    captured_rows: usize,
    fixed_base: bool,
) -> Result<(usize, usize)> {
    let required_from = prompt.saturating_sub(window.unwrap_or(usize::MAX));
    let skip = required_from.max(captured_from);
    let covered = captured_from
        .checked_add(captured_rows)
        .is_some_and(|end| end >= prompt);
    if skip > required_from || !covered {
        return Err(InferError::Dimension(format!(
            "DFlash captures insufficient: origin={captured_from}, rows={captured_rows}, required suffix={required_from}..{prompt}"
        )));
    }
    let base = if fixed_base && window.is_some() {
        skip
    } else {
        0
    };
    // NOTE: the fixed base removes the prefix cost, but the residual memory
    // stays O(max_new). Add compaction only if a serve case with a very
    // large max_new requires it; no KV move in this version.
    let capacity = prompt
        .checked_sub(base)
        .and_then(|n| n.checked_add(max_new))
        .and_then(|n| n.checked_add(block))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| InferError::Shape("DFlash capacity overflows".to_string()))?;
    Ok((skip, capacity))
}

/// True if the three MLP projections (gate, up, down) keep their weights in
/// dense bf16: verification then re-reads all the bf16 weights and its cost
/// follows the bf16 row qmv (tree budget `DFLASH_TREE_BF16_DEFAULT_BUDGET`).
fn gated_mlp_dense_bf16(mlp: &crate::GatedMlp) -> bool {
    let (gate, up, down) = mlp.projections();
    [gate, up, down]
        .iter()
        .all(|projection| matches!(projection.weight(), crate::LinearWeight::DenseBf16(_)))
}

/// Shape of the drafts verified at each turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decoder) enum DFlashTreeMode {
    /// Greedy chain of the selector, verified through the historical path.
    Off,
    /// Same chain, verified through the tree plumbing (oracle: outputs
    /// identical to `Off`).
    #[cfg(test)]
    Chain,
    /// Best-first tree of `B` nodes (`SARAGOSSA_RUST_DFLASH_TREE=B`).
    BestFirst(usize),
}

impl DFlashTreeMode {
    /// Mode requested by the environment and whether it is explicit: without
    /// `SARAGOSSA_RUST_DFLASH_TREE`, the default tree falls back to the chain
    /// when the model does not support it, instead of failing. `greedy`: request
    /// at zero temperature (strict mode only lowers the default for greedy).
    fn from_env(greedy: bool, dense_bf16: bool) -> Result<(Self, bool)> {
        Self::from_flag(
            crate::runtime_flags::dflash_tree_budget(),
            crate::runtime_flags::dflash_tree_default_budget(greedy, dense_bf16),
        )
    }

    /// `None`: variable absent, tree of `default_budget` nodes;
    /// `Some(Err(value))`: invalid value, refused like any explicit
    /// out-of-scope request.
    fn from_flag(
        flag: Option<std::result::Result<usize, String>>,
        default_budget: usize,
    ) -> Result<(Self, bool)> {
        match flag {
            None => Ok((Self::BestFirst(default_budget), false)),
            Some(Ok(0)) => Ok((Self::Off, true)),
            Some(Ok(budget)) => Ok((Self::BestFirst(budget), true)),
            Some(Err(value)) => Err(InferError::Config(format!(
                "SARAGOSSA_RUST_DFLASH_TREE={value:?} invalid (integer B ≥ 0)"
            ))),
        }
    }

    /// At most this many verification rows, beyond the drafter block.
    fn budget(self) -> usize {
        match self {
            Self::Off => 0,
            #[cfg(test)]
            Self::Chain => 0,
            Self::BestFirst(budget) => budget,
        }
    }

    /// At most this many verification rows in a turn: `B + 1` for the
    /// best-first tree (even if the drafter block is longer: the tree has only
    /// `B` nodes), the whole block for the chain run through the tree plumbing.
    #[cfg_attr(
        not(test),
        expect(unused_variables, reason = "the block only counts for the test chain")
    )]
    fn verify_rows(self, draft_limit: usize) -> usize {
        match self {
            Self::Off => 0,
            #[cfg(test)]
            Self::Chain => draft_limit + 1,
            Self::BestFirst(budget) => budget + 1,
        }
    }
}

/// Reason for refusing tree verification (`None`: supported), based on the
/// model properties: sliding layers, V norm (outside the fused row path),
/// full-attn layers without a tree variant (quantized KV, sinks, fused row path
/// disabled), linear-state refusals (see
/// `linear_tree_journal_refusal`).
fn dflash_tree_refusal(
    sliding: bool,
    value_norm: bool,
    full_supported: impl IntoIterator<Item = bool>,
    linear_refusals: impl IntoIterator<Item = Option<String>>,
) -> Option<String> {
    if sliding {
        return Some("sliding window layers".to_string());
    }
    if value_norm {
        return Some("V norm outside the fused row path".to_string());
    }
    if full_supported.into_iter().any(|supported| !supported) {
        return Some("quantized KV, sinks or fused row path unavailable".to_string());
    }
    linear_refusals
        .into_iter()
        .flatten()
        .next()
        .map(|reason| format!("linear states: {reason}"))
}

/// Tree refusal: an error for an explicit request; the default tree
/// falls back to the chain with a diagnostic, so that a bench does not measure the
/// chain believing it measures the tree.
fn tree_fallback(
    tree_mode: &mut DFlashTreeMode,
    explicit: bool,
    refusal: InferError,
) -> Result<()> {
    if explicit {
        return Err(refusal);
    }
    eprintln!("saragossa: default DFlash tree unavailable, chain ({refusal})");
    *tree_mode = DFlashTreeMode::Off;
    Ok(())
}

/// Rows of target hidden states uploaded per command buffer (drafter context
/// prefill and append of committed rows).
const CONTEXT_UPLOAD_ROWS: usize = 64;

#[cfg(test)]
thread_local! {
    /// Context rows given to the drafter, recorded if `Some` (tests:
    /// the gathering of the tree path hiddens against the chain).
    pub(in crate::decoder) static DFLASH_APPENDED_CONTEXT: std::cell::RefCell<Option<Vec<f32>>> =
        const { std::cell::RefCell::new(None) };
}

struct DFlashResidentBuffers {
    /// bf16 skinny kernel for the drafter matmuls (−20 % on the block).
    skinny_bf16: bool,
    context_upload: GpuTensor,
    noise: GpuTensor,
    states: GpuTensor,
    index: GpuTensor,
    value: GpuTensor,
    projected: Option<GpuTensor>,
    block: usize,
    top_k: usize,
    rank: usize,
    context_cols: usize,
}

impl CausalDecoder {
    /// Generates in greedy with the resident DFlash drafter and resident
    /// row verification. Outputs identical to resident AR of the same KV
    /// precision (exact verifier); against the f32 CPU loop, the gap comes from the proposal
    /// matmuls and, above the greedy threshold, from the verifier's bf16 KV
    /// (`resident_kv_bf16`), which can break a near-tie differently.
    ///
    /// # Errors
    ///
    /// Returns an error if sampling (temperature > 0) is not allowed
    /// (`SARAGOSSA_RUST_DFLASH_SAMPLED=0` or parameters outside the GPU sampler), if the full resident decode
    /// is not available for this model, or if an encoding fails.
    pub fn generate_greedy_dflash_resident_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        draft: &DFlashDraft,
        max_draft_tokens: usize,
    ) -> Result<SpeculativeOutput> {
        self.generate_greedy_dflash_resident_streaming_with_options(
            prompt,
            max_new_tokens,
            options,
            draft,
            max_draft_tokens,
            |_| true,
        )
    }

    /// Like `generate_greedy_dflash_resident_with_options` but emits each
    /// token through `on_token` (which returns `false` to stop). Every pushed token
    /// is final (exact verifier), hence emitted right away: the sequence stays
    /// byte-identical to the non-streamed variant, the callback only
    /// observes or stops.
    ///
    /// # Errors
    ///
    /// Same errors as `generate_greedy_dflash_resident_with_options`.
    pub fn generate_greedy_dflash_resident_streaming_with_options(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        draft: &DFlashDraft,
        max_draft_tokens: usize,
        on_token: impl FnMut(usize) -> bool,
    ) -> Result<SpeculativeOutput> {
        self.generate_greedy_dflash_resident_tree(
            prompt,
            max_new_tokens,
            options,
            draft,
            max_draft_tokens,
            DFlashTreeMode::from_env(options.temperature <= f32::EPSILON, self.dense_bf16_mlp())?,
            on_token,
        )
    }

    /// True if a dense MLP of the target keeps its weights in bf16 (default tree
    /// budget, see `dflash_tree_default_budget`).
    pub(in crate::decoder) fn dense_bf16_mlp(&self) -> bool {
        self.layers.iter().any(|layer| {
            matches!(&layer.mlp, Some(crate::FeedForward::Dense(mlp)) if gated_mlp_dense_bf16(mlp))
        })
    }

    /// Resident DFlash loop, chain or tree verification (`tree`).
    #[expect(
        clippy::too_many_arguments,
        reason = "generation options, drafter, tree mode and streaming callback"
    )]
    pub(in crate::decoder) fn generate_greedy_dflash_resident_tree(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        draft: &DFlashDraft,
        max_draft_tokens: usize,
        (tree_mode, tree_explicit): (DFlashTreeMode, bool),
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<SpeculativeOutput> {
        // Default tree (non-explicit): any refusal reason brings it back to the
        // chain; an explicit request stays refused with its error.
        let mut tree_mode = tree_mode;
        if let Some(reason) = dflash_sampling_refusal(options) {
            return Err(InferError::Config(format!(
                "resident DFlash decode: {reason}"
            )));
        }
        if max_draft_tokens == 0 {
            return Err(InferError::Config(
                "resident DFlash decode without a draft token".to_string(),
            ));
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension("empty prompt token".to_string()));
        }
        if options.token_constraint.is_some() {
            // The targets come from the GPU argmax, outside `mask_logits`/`accept_token`.
            return Err(InferError::Config(
                "resident DFlash decode without token constraint (greedy selector)".to_string(),
            ));
        }
        self.validate_dflash_draft(draft)?;
        if max_new_tokens == 0 {
            return Ok(SpeculativeOutput {
                tokens: Vec::new(),
                stats: SpeculativeStats::default(),
                loop_duration: Duration::default(),
            });
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Err(InferError::Config(
                "resident DFlash decode without a Metal executor".to_string(),
            ));
        };
        let draft_limit = max_draft_tokens
            .min(draft.info.block_size)
            .min(max_new_tokens);
        let block = draft_limit
            .checked_add(1)
            .ok_or_else(|| InferError::Shape("DFlash block overflows".to_string()))?;
        if let DFlashTreeMode::BestFirst(budget) = tree_mode {
            // DFlash 2 selector tree, at most `B + 1` rows in the linear
            // journal (16, verified layer by layer below).
            if draft.selector.is_none() || budget >= super::dflash_tree::DFLASH_TREE_MAX_ROWS {
                tree_fallback(
                    &mut tree_mode,
                    tree_explicit,
                    InferError::Config(format!(
                        "resident DFlash decode: tree B={budget} requires DFlash 2 (selector) and B < {}",
                        super::dflash_tree::DFLASH_TREE_MAX_ROWS
                    )),
                )?;
            }
        }
        // The tree trace describes the greedy chain: refuse before opening
        // (and truncating) the file rather than an inconsistent trace.
        if tree_mode != DFlashTreeMode::Off
            && crate::runtime_flags::dflash_tree_trace_path().is_some()
        {
            tree_fallback(
                &mut tree_mode,
                tree_explicit,
                InferError::Config(
                    "resident DFlash decode: SARAGOSSA_RUST_DFLASH_TREE and SARAGOSSA_RUST_DFLASH_TREE_TRACE are mutually exclusive".to_string(),
                ),
            )?;
        }
        // After the fallbacks that precede allocation: a folded chain reserves
        // the chain rows. The fallback on model support comes after
        // allocation (it reads the arena) and keeps the tree reserve.
        let tree_budget = tree_mode.budget();
        let layer_ids = draft.info.target_layer_ids.as_slice();
        let hidden = self.final_norm.len();
        let context_cols = layer_ids
            .len()
            .checked_mul(hidden)
            .ok_or_else(|| InferError::Shape("DFlash context overflows".to_string()))?;

        // All layers windowed: only the last `window` positions of the
        // prompt are expected, the earlier ones are never read (nor kept
        // in the prefix cache).
        let window = drafter_window(&draft.info.layer_types, draft.info.sliding_window);
        let fixed_base = window.is_some() && crate::runtime_flags::dflash_drafter_base();
        let keep_rows = window.unwrap_or(usize::MAX);
        // Decode reserve requested from the prefill: without it, growth
        // bounded to the model context can leave the K/V too short to be
        // adopted, hence a full copy near the window.
        let decode_reserve = max_new_tokens + draft_limit.max(tree_budget) + 1;
        let (mut cache, final_state, target_hidden, captured_from) =
            crate::metal_backend::with_prefill_kv_reserve(decode_reserve, || {
                self.prefill_cache_state_with_layer_capture_cached(
                    prompt,
                    layer_ids,
                    keep_rows,
                    Some(draft),
                )
            })?;
        let (captured_rows, captured_cols) = target_hidden.as_matrix()?;
        if captured_cols != context_cols {
            return Err(InferError::Dimension(
                "DFlash captures: invalid width".to_string(),
            ));
        }
        let (skip, capacity) = drafter_layout(
            prompt.len(),
            max_new_tokens,
            block,
            window,
            captured_from,
            captured_rows,
            fixed_base,
        )?;
        // Same KV rule as the MTP verification (`resident_kv_bf16`): bf16 above the
        // greedy threshold, where KV reading dominates row verification. The
        // drafter keeps its own dense KV; the reference CPU loop stays f32.
        let kv_bf16 = Self::resident_kv_bf16(options.temperature > f32::EPSILON, cache.position);
        if self.config.metal_unsupported_reason().is_some()
            || !self.supports_resident_full_decode()
            || !self.setup_resident_full_decode(&mut cache, decode_reserve, 0, kv_bf16)?
        {
            return Err(InferError::Config(
                "resident DFlash decode: full resident decode unavailable".to_string(),
            ));
        }
        // Rollback by truncation requires batched verification (captures); the
        // sequential fallback (`SARAGOSSA_RUST_PREFILL_MOE_ROWS=0`, or full-attn
        // MoE layers without `SARAGOSSA_RUST_MOE_VERIFY_ROWS=1`) provides none.
        if !cache
            .resident
            .as_ref()
            .is_some_and(|arena| self.resident_layer_batch_supported(arena))
        {
            return Err(InferError::Config(
                "resident DFlash decode: batched resident verification unavailable (row layers required)"
                    .to_string(),
            ));
        }
        if tree_mode != DFlashTreeMode::Off {
            if let Err(error) =
                self.check_dflash_tree_supported(&cache, tree_mode.verify_rows(draft_limit))
            {
                tree_fallback(&mut tree_mode, tree_explicit, error)?;
            }
        }
        let top_k = draft.selector.as_ref().map_or(1, |selector| selector.top_k);
        let rank = draft.selector.as_ref().map_or(0, |selector| selector.rank);
        let (mut drafter, buffers) = {
            let arena = cache.resident.as_mut().ok_or_else(|| {
                InferError::Config("resident DFlash decode: arena missing".to_string())
            })?;
            let drafter = DFlashResident::new(&arena.state, metal, draft, capacity)?;
            let state = &mut arena.state;
            let buffers = DFlashResidentBuffers {
                skinny_bf16: dflash_skinny_bf16(),
                context_upload: state
                    .persistent(CONTEXT_UPLOAD_ROWS * context_cols, GpuElement::F32)?,
                noise: state.persistent(block * hidden, GpuElement::F32)?,
                states: state.persistent(block * hidden, GpuElement::F32)?,
                index: state.persistent((block - 1) * top_k, GpuElement::U32)?,
                value: state.persistent((block - 1) * top_k, GpuElement::F32)?,
                projected: (rank > 0)
                    .then(|| state.persistent(block * rank, GpuElement::F32))
                    .transpose()?,
                block,
                top_k,
                rank,
                context_cols,
            };
            (drafter, buffers)
        };
        // The captures only cover `captured_from..prompt.len()`: the drafter
        // context starts there at the earliest.
        if fixed_base {
            drafter.rebase(skip)?;
        } else {
            drafter.skip_context(skip)?;
        }
        self.dflash_resident_append_context(
            &mut cache,
            metal,
            &mut drafter,
            &buffers,
            &target_hidden,
            skip - captured_from,
            prompt.len() - captured_from,
        )?;
        // The append waits for the Metal commands to finish: the drafter KV is enough
        // from now on, without keeping the prompt captures during decode.
        drop(target_hidden);

        let mut sampler = DeterministicSampler::new(options.seed);
        let mut pending = self.sample_token_from_state(&final_state, options, &mut sampler)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut stats = SpeculativeStats::default();
        stats.proposed_by_position.resize(draft_limit, 0);
        stats.accepted_by_position.resize(draft_limit, 0);
        let loop_started = Instant::now();
        // Per-segment profile of the turn (devtools): draft, verification, rollback,
        // context append.
        let profile = crate::runtime_flags::env_flag("SARAGOSSA_RUST_DFLASH_PROFILE", false);
        // Switch on observed acceptance: under `switch_min` tokens per turn on
        // average after `switch_warmup` turns, the loop hands control back (the rest of
        // the generation returns to the MTP loop, see the acceptance harness).
        // NOTE: the MTP fallback restarts with an empty output and would miss a stop
        // sequence straddling the switch: no switch with sequences.
        // At T > 0 the MTP fallback would restart from the seed and replay the random draws
        // already consumed: no switch either.
        let switch_min = if options.stop_sequences.is_empty() && options.temperature <= f32::EPSILON
        {
            crate::runtime_flags::dflash_switch_min()
        } else {
            0.0
        };
        let switch_warmup = crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_SWITCH_WARMUP")
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(6)
            .max(1);
        let mut segments = [std::time::Duration::ZERO; 5];
        let mut tours = 0usize;
        let mut tree_trace = match crate::runtime_flags::dflash_tree_trace_path() {
            Some(path) if draft.selector.is_some() => Some((
                std::io::BufWriter::new(std::fs::File::create(&path).map_err(|source| {
                    InferError::Io {
                        path: path.clone(),
                        source,
                    }
                })?),
                path,
            )),
            _ => None,
        };

        while generated.len() < max_new_tokens {
            let primary = pending;
            if options.stop_token_ids.contains(&primary) {
                break;
            }
            if switch_min > 0.0
                && tours >= switch_warmup
                && (generated.len() as f64) < switch_min * tours as f64
            {
                stats.dflash_switched_at = Some(generated.len());
                break;
            }
            if !commit_token(&mut generated, primary, options, &mut on_token)
                || generated.len() >= max_new_tokens
            {
                break;
            }

            tours += 1;
            if tree_mode != DFlashTreeMode::Off {
                let tour = self.dflash_resident_tree_tour(
                    &mut cache,
                    metal,
                    &mut drafter,
                    &buffers,
                    draft,
                    primary,
                    draft_limit,
                    (tree_mode, max_new_tokens),
                    options,
                    &mut DFlashTourState {
                        generated: &mut generated,
                        stats: &mut stats,
                        pending: &mut pending,
                        segments: &mut segments,
                        on_token: &mut on_token,
                    },
                )?;
                if tour == TourEnd::Stop || generated.len() >= max_new_tokens {
                    break;
                }
                continue;
            }
            let mut segment_started = Instant::now();
            let (drafts, lattice) = self.dflash_resident_drafts(
                &mut cache,
                metal,
                &mut drafter,
                &buffers,
                draft,
                primary,
                draft_limit,
                tree_trace.is_some(),
            )?;
            if let (Some((writer, path)), Some(mut lattice)) = (tree_trace.as_mut(), lattice) {
                lattice["anchor_index"] = (generated.len() - 1).into();
                lattice["drafts"] = drafts.clone().into();
                write_trace_line(writer, path, &lattice)?;
            }
            segments[0] += segment_started.elapsed();
            segment_started = Instant::now();
            // Verification block = anchor + all drafts: the last row
            // provides the next token when everything is accepted, without a sequential
            // bonus step (one full forward, ~33 ms, per fully accepted turn).
            let mut verify_tokens = Vec::with_capacity(drafts.len() + 1);
            verify_tokens.push(primary);
            verify_tokens.extend(drafts.iter().copied());
            let output = self
                .next_final_states_resident_verify(
                    &mut cache,
                    &verify_tokens,
                    dflash_verify_head(options, generated.len()),
                    true,
                    Some(layer_ids),
                    None,
                )?
                .ok_or_else(|| {
                    InferError::Config(
                        "resident DFlash decode: resident verification unavailable".to_string(),
                    )
                })?;
            segments[1] += segment_started.elapsed();
            let targets = output.tokens.ok_or_else(|| {
                InferError::Config("resident DFlash decode: resident argmax missing".to_string())
            })?;
            let committed_hidden = output.target_hidden.ok_or_else(|| {
                InferError::Config("resident DFlash decode: target capture missing".to_string())
            })?;
            let mut accepted_all = true;
            let mut stopped = false;
            let mut committed_len = 0usize;
            for (position, draft_token) in drafts.iter().copied().enumerate() {
                let target = *targets.get(position).ok_or_else(|| {
                    InferError::Dimension(format!(
                        "resident DFlash decode: {} targets for position {position}",
                        targets.len()
                    ))
                })?;
                stats.verifications += 1;
                stats.proposed += 1;
                if let Some(slot) = stats.proposed_by_position.get_mut(position) {
                    *slot += 1;
                }
                committed_len = position + 1;
                if draft_token == target {
                    stats.accepted += 1;
                    if let Some(slot) = stats.accepted_by_position.get_mut(position) {
                        *slot += 1;
                    }
                    if options.stop_token_ids.contains(&draft_token) {
                        // Accepted stop token: excluded from the output as in AR and
                        // MTP; the next turn stops on this `pending`.
                        pending = draft_token;
                        accepted_all = false;
                        break;
                    }
                    if !commit_token(&mut generated, draft_token, options, &mut on_token) {
                        stopped = true;
                        accepted_all = false;
                        break;
                    }
                    if generated.len() >= max_new_tokens {
                        accepted_all = false;
                        break;
                    }
                } else {
                    stats.rejected += 1;
                    pending = target;
                    accepted_all = false;
                    break;
                }
            }
            if stopped {
                break;
            }
            if accepted_all {
                pending = *targets.get(drafts.len()).ok_or_else(|| {
                    InferError::Dimension(format!(
                        "resident DFlash decode: {} targets for the next token",
                        targets.len()
                    ))
                })?;
                committed_len = verify_tokens.len();
            }
            if committed_len < verify_tokens.len() {
                stats.rollbacks += 1;
                let captures = output.captures.as_ref().ok_or_else(|| {
                    InferError::Config(
                        "resident DFlash decode: linear captures missing for the rollback"
                            .to_string(),
                    )
                })?;
                segment_started = Instant::now();
                self.restore_mtp_resident_progress(&mut cache, captures, committed_len)?;
                segments[2] += segment_started.elapsed();
            }
            segment_started = Instant::now();
            self.dflash_resident_append_context(
                &mut cache,
                metal,
                &mut drafter,
                &buffers,
                &committed_hidden,
                0,
                committed_len,
            )?;
            segments[3] += segment_started.elapsed();
            if generated.len() >= max_new_tokens {
                break;
            }
        }
        if let Some((mut writer, path)) = tree_trace {
            write_trace_line(
                &mut writer,
                &path,
                &serde_json::json!({ "prompt_len": prompt.len(), "generated": generated }),
            )?;
            std::io::Write::flush(&mut writer).map_err(|source| InferError::Io { path, source })?;
        }
        if profile && tours > 0 {
            let per_tour = |d: std::time::Duration| d.as_secs_f64() * 1e3 / tours as f64;
            // Tree: CPU construction counted separately (included in draft).
            let tree = if tree_mode == DFlashTreeMode::Off {
                String::new()
            } else {
                format!(" tree_build={:.2}", per_tour(segments[4]))
            };
            eprintln!(
                "dflash_profile tours={tours} ms/tour draft={:.1} verify={:.1} rollback={:.1} append={:.1} total={:.1}{tree}",
                per_tour(segments[0]),
                per_tour(segments[1]),
                per_tour(segments[2]),
                per_tour(segments[3]),
                loop_started.elapsed().as_secs_f64() * 1e3 / tours as f64,
            );
        }

        stats.dflash_tours = Some(tours);
        Ok(SpeculativeOutput {
            tokens: generated,
            stats,
            loop_duration: loop_started.elapsed(),
        })
    }

    /// One drafter turn: anchor embeddings + masks, resident block, top-k and
    /// projection, selector walk on CPU. Returns `draft_limit` tokens and,
    /// if `lattice` (tree diagnostic), the candidates and the score lattice.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident cache, executor, drafter, persistent buffers and draft"
    )]
    fn dflash_resident_drafts(
        &self,
        cache: &mut CausalDecoderCache,
        metal: &MetalExecutor,
        drafter: &mut DFlashResident,
        buffers: &DFlashResidentBuffers,
        draft: &DFlashDraft,
        primary: usize,
        draft_limit: usize,
        lattice: bool,
    ) -> Result<(Vec<usize>, Option<serde_json::Value>)> {
        let tokens = self.dflash_resident_block(cache, metal, drafter, buffers, draft, primary)?;
        let block = buffers.block;
        let count = (block - 1) * buffers.top_k;
        let mut trace = None;
        let drafts = match (draft.selector.as_ref(), buffers.projected.as_ref()) {
            (Some(selector), Some(projected)) => {
                let values = read_f32_buffer(buffers.value.buffer(), count)?;
                let candidates = (0..block - 1)
                    .map(|row| {
                        (0..buffers.top_k)
                            .map(|k| {
                                (
                                    tokens[row * buffers.top_k + k],
                                    values[row * buffers.top_k + k],
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let projection = read_f32_buffer(projected.buffer(), block * buffers.rank)?;
                let projection = &projection[buffers.rank..];
                let drafts = selector.select_projected(projection, &candidates, primary)?;
                if lattice {
                    let scores = selector.transition_scores(projection, &candidates, primary)?;
                    let tokens: Vec<Vec<usize>> = candidates
                        .iter()
                        .map(|row| row.iter().map(|&(token, _)| token).collect())
                        .collect();
                    trace = Some(serde_json::json!({ "candidates": tokens, "scores": scores }));
                }
                drafts
            }
            // DFlash 1: argmax per position (top-1).
            _ => tokens.iter().step_by(buffers.top_k).copied().collect(),
        };
        Ok((drafts.into_iter().take(draft_limit).collect(), trace))
    }

    /// Drafter block on GPU (anchor embeddings + masks, resident block, top-k
    /// and projection); returns the `top_k` candidate tokens of each position, the
    /// values and the projection staying in `buffers`.
    fn dflash_resident_block(
        &self,
        cache: &mut CausalDecoderCache,
        metal: &MetalExecutor,
        drafter: &mut DFlashResident,
        buffers: &DFlashResidentBuffers,
        draft: &DFlashDraft,
        primary: usize,
    ) -> Result<Vec<usize>> {
        let block = buffers.block;
        let mut noise_tokens = Vec::with_capacity(block);
        noise_tokens.push(primary);
        noise_tokens.resize(block, draft.info.mask_token_id);
        let noise = self.embed_scaled(&noise_tokens)?;
        let arena = cache.resident.as_mut().ok_or_else(|| {
            InferError::Config("resident DFlash decode: arena missing".to_string())
        })?;
        arena.state.upload(&buffers.noise, noise.data())?;
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let _skinny_guard =
            crate::metal_backend::install_qmm_skinny_bf16_scope(buffers.skinny_bf16);
        let encoder = new_resident_compute_encoder(command_buffer);
        let mut owned = Vec::new();
        drafter.encode_block(
            &arena.state,
            metal,
            encoder,
            &mut owned,
            buffers.noise.buffer(),
            block,
            buffers.states.buffer(),
        )?;
        drafter.encode_block_candidates(
            &arena.state,
            metal,
            encoder,
            &mut owned,
            buffers.states.buffer(),
            block,
            &arena.lm_head,
            buffers.top_k,
            buffers.index.buffer(),
            buffers.value.buffer(),
            buffers.projected.as_ref().map(|tensor| &**tensor.buffer()),
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;

        let count = (block - 1) * buffers.top_k;
        let indices = read_u32_buffer(buffers.index.buffer(), count)?;
        indices
            .iter()
            .map(|index| {
                usize::try_from(*index).map_err(|_| {
                    InferError::Metal(format!("resident drafter: index too large {index}"))
                })
            })
            .collect::<Result<Vec<_>>>()
    }

    /// Best-first tree of the turn: drafter block then CPU construction on the
    /// selector lattice, one score row per expanded node (the
    /// greedy chain walk is not computed). Returns the tree and the duration
    /// of its construction.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident cache, executor, drafter, buffers, draft and tree shape"
    )]
    fn dflash_resident_tree(
        &self,
        cache: &mut CausalDecoderCache,
        metal: &MetalExecutor,
        drafter: &mut DFlashResident,
        buffers: &DFlashResidentBuffers,
        draft: &DFlashDraft,
        primary: usize,
        budget: usize,
        max_depth: usize,
    ) -> Result<(DFlashTree, std::time::Duration)> {
        let tokens = self.dflash_resident_block(cache, metal, drafter, buffers, draft, primary)?;
        let started = Instant::now();
        let (Some(selector), Some(projected)) =
            (draft.selector.as_ref(), buffers.projected.as_ref())
        else {
            return Err(InferError::Config(
                "resident DFlash decode: tree without DFlash 2 selector".to_string(),
            ));
        };
        let positions = buffers.block - 1;
        let top_k = buffers.top_k;
        let values = read_f32_buffer(buffers.value.buffer(), positions * top_k)?;
        let candidates = (0..positions)
            .map(|row| {
                (0..top_k)
                    .map(|k| (tokens[row * top_k + k], values[row * top_k + k]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let candidate_tokens = candidates
            .iter()
            .map(|row| row.iter().map(|&(token, _)| token).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let projection = read_f32_buffer(projected.buffer(), buffers.block * buffers.rank)?;
        // Row 0 of the projection: the anchor, without candidates (like the chain).
        let projection = &projection[buffers.rank..];
        let rank = buffers.rank;
        let tree = DFlashTree::best_first(
            primary,
            &candidate_tokens,
            budget,
            max_depth,
            |position, previous| {
                selector.edge_scores_from(
                    &projection[position * rank..(position + 1) * rank],
                    previous,
                    &candidates[position],
                )
            },
        )?;
        Ok((tree, started.elapsed()))
    }

    /// One tree turn: drafts, verification of the tree rows, acceptance
    /// walk from the root, rollback along the accepted path
    /// (always: verification leaves the input linear states intact)
    /// and append to the drafter of the path rows' hiddens.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident cache, executor, drafter, buffers, draft, shape and turn state"
    )]
    fn dflash_resident_tree_tour(
        &self,
        cache: &mut CausalDecoderCache,
        metal: &MetalExecutor,
        drafter: &mut DFlashResident,
        buffers: &DFlashResidentBuffers,
        draft: &DFlashDraft,
        primary: usize,
        draft_limit: usize,
        (mode, max_new_tokens): (DFlashTreeMode, usize),
        options: &GenerationOptions,
        state: &mut DFlashTourState<'_, impl FnMut(usize) -> bool>,
    ) -> Result<TourEnd> {
        let mut segment_started = Instant::now();
        let tree = match mode {
            DFlashTreeMode::BestFirst(budget) => {
                // No node beyond the tokens still allowed.
                let max_depth = draft_limit.min(max_new_tokens - state.generated.len());
                let (tree, build) = self.dflash_resident_tree(
                    cache, metal, drafter, buffers, draft, primary, budget, max_depth,
                )?;
                state.segments[4] += build;
                tree
            }
            #[cfg(test)]
            DFlashTreeMode::Chain => {
                let (drafts, _) = self.dflash_resident_drafts(
                    cache,
                    metal,
                    drafter,
                    buffers,
                    draft,
                    primary,
                    draft_limit,
                    false,
                )?;
                DFlashTree::chain(primary, &drafts)?
            }
            DFlashTreeMode::Off => {
                return Err(InferError::Config(
                    "resident DFlash decode: tree turn without a tree".to_string(),
                ));
            }
        };
        state.segments[0] += segment_started.elapsed();
        segment_started = Instant::now();
        let verify_tree = std::rc::Rc::new(crate::metal_backend::VerifyTree::new(
            tree.parents(),
            tree.depths(),
            tree.masks(),
        )?);
        let output = self
            .next_final_states_resident_verify(
                cache,
                tree.tokens(),
                dflash_verify_head(options, state.generated.len()),
                true,
                Some(draft.info.target_layer_ids.as_slice()),
                Some(verify_tree),
            )?
            .ok_or_else(|| {
                InferError::Config(
                    "resident DFlash decode: tree verification unavailable".to_string(),
                )
            })?;
        state.segments[1] += segment_started.elapsed();
        let targets = output.tokens.as_ref().ok_or_else(|| {
            InferError::Config("resident DFlash decode: resident argmax missing".to_string())
        })?;
        let hidden = output.target_hidden.as_ref().ok_or_else(|| {
            InferError::Config("resident DFlash decode: target capture missing".to_string())
        })?;
        let captures = output.captures.as_ref().ok_or_else(|| {
            InferError::Config(
                "resident DFlash decode: linear captures missing for the rollback".to_string(),
            )
        })?;
        if targets.len() != tree.len() {
            return Err(InferError::Dimension(format!(
                "resident DFlash decode: {} targets for {} tree rows",
                targets.len(),
                tree.len()
            )));
        }
        let Some(path) = walk_tree_tour(&tree, targets, max_new_tokens, options, state) else {
            return Ok(TourEnd::Stop);
        };
        if path.len() < tree.len() {
            state.stats.rollbacks += 1;
        }
        segment_started = Instant::now();
        self.restore_tree_resident_progress(cache, captures, &path)?;
        state.segments[2] += segment_started.elapsed();
        segment_started = Instant::now();
        // Drafter context: hiddens of the committed rows (anchor included,
        // without the `pending`), in path order.
        let (_, cols) = hidden.as_matrix()?;
        let mut gathered = Vec::with_capacity(path.len() * cols);
        for &row in &path {
            gathered.extend_from_slice(hidden.row_slice(row)?);
        }
        let gathered = Tensor::from_vec(vec![path.len(), cols], gathered)?;
        self.dflash_resident_append_context(
            cache,
            metal,
            drafter,
            buffers,
            &gathered,
            0,
            path.len(),
        )?;
        state.segments[3] += segment_started.elapsed();
        Ok(TourEnd::Continue)
    }

    /// Rollback of a tree turn along `path` (accepted rows, root
    /// included): full-attn KV compacted at the end of the prefix, linear states
    /// replayed from their input state, position = base + `path.len()`.
    ///
    /// # Errors
    ///
    /// Returns an error if the path is empty or invalid, or if the
    /// GPU restore fails.
    fn restore_tree_resident_progress(
        &self,
        cache: &mut CausalDecoderCache,
        captures: &ResidentVerifyCaptures,
        path: &[usize],
    ) -> Result<()> {
        cache.position = captures
            .base_position
            .checked_add(path.len())
            .ok_or_else(|| InferError::Dimension("tree rollback position overflows".to_string()))?;
        for layer in &mut cache.layers {
            if let Some(full) = layer.full.as_mut() {
                full.compact_tree_rows(captures.base_position, path)?;
            }
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(());
        };
        let layers = cache
            .layers
            .iter()
            .zip(captures.linear.iter())
            .filter_map(|(layer, captures)| {
                Some((layer.linear.metal_state()?, captures.as_deref()?))
            })
            .collect::<Vec<_>>();
        metal.restore_linear_attn_tree(&layers, path)
    }

    /// Refusal before the loop of configurations without a tree variant: sliding
    /// layers, quantized KV or sinks, fused row path disabled,
    /// linear states outside the tree journal for `rows` rows.
    fn check_dflash_tree_supported(&self, cache: &CausalDecoderCache, rows: usize) -> Result<()> {
        let sliding = (0..self.layers.len())
            .any(|index| self.plan.layers[index].resident.sliding_window.is_some());
        let full = cache.layers.iter().filter_map(|layer| layer.full.as_ref());
        let refusal = dflash_tree_refusal(
            sliding,
            self.config.attention_value_norm,
            full.clone().map(|full| full.verify_tree_supported()),
            cache.layers.iter().filter_map(|layer| {
                layer
                    .linear
                    .metal_state()
                    .map(|state| crate::metal_backend::linear_tree_journal_refusal(state, rows))
            }),
        );
        if let Some(reason) = refusal {
            return Err(InferError::Config(format!(
                "resident DFlash decode: tree verification unsupported ({reason})"
            )));
        }
        // Compilation of the tree kernels here, outside the encoder and outside turn 1.
        let mut head_dims = full.map(|full| full.head_dim()).collect::<Vec<_>>();
        head_dims.sort_unstable();
        head_dims.dedup();
        cache
            .resident
            .as_ref()
            .ok_or_else(|| InferError::Config("resident DFlash decode: arena missing".to_string()))?
            .state
            .warm_verify_tree_kernels(&head_dims)
    }

    /// Projects the rows `start..end` of `hidden` (`[rows, context_cols]`) into
    /// the drafter context, in slices of [`CONTEXT_UPLOAD_ROWS`].
    #[expect(
        clippy::too_many_arguments,
        reason = "resident cache, executor, drafter, buffers and row range"
    )]
    fn dflash_resident_append_context(
        &self,
        cache: &mut CausalDecoderCache,
        metal: &MetalExecutor,
        drafter: &mut DFlashResident,
        buffers: &DFlashResidentBuffers,
        hidden: &Tensor,
        start: usize,
        end: usize,
    ) -> Result<()> {
        let (rows, cols) = hidden.as_matrix()?;
        if cols != buffers.context_cols || end > rows || start > end {
            return Err(InferError::Dimension(format!(
                "resident drafter: context {:?}, rows {start}..{end}, expected [*, {}]",
                hidden.shape(),
                buffers.context_cols
            )));
        }
        #[cfg(test)]
        DFLASH_APPENDED_CONTEXT.with(|slot| {
            if let Some(rows) = slot.borrow_mut().as_mut() {
                rows.extend_from_slice(&hidden.data()[start * cols..end * cols]);
            }
        });
        let arena = cache.resident.as_mut().ok_or_else(|| {
            InferError::Config("resident DFlash decode: arena missing".to_string())
        })?;
        let mut row = start;
        while row < end {
            let chunk = (end - row).min(CONTEXT_UPLOAD_ROWS);
            arena.state.upload(
                &buffers.context_upload,
                &hidden.data()[row * cols..(row + chunk) * cols],
            )?;
            let command_buffer = arena.state.queue().new_command_buffer();
            let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
                .then(crate::metal_backend::install_dispatch_barrier_scope);
            let _namespace_guard =
                crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
            let _skinny_guard =
                crate::metal_backend::install_qmm_skinny_bf16_scope(buffers.skinny_bf16);
            let encoder = new_resident_compute_encoder(command_buffer);
            let mut owned = Vec::new();
            drafter.encode_context_append(
                &arena.state,
                metal,
                encoder,
                &mut owned,
                buffers.context_upload.buffer(),
                chunk,
            )?;
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;
            row += chunk;
        }
        Ok(())
    }
}

/// End of a tree turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TourEnd {
    Continue,
    /// Stop: streaming callback, stop sequence or output limit.
    Stop,
}

/// State of the generation that a tree turn modifies.
struct DFlashTourState<'a, F> {
    generated: &'a mut Vec<usize>,
    stats: &'a mut SpeculativeStats,
    pending: &'a mut usize,
    segments: &'a mut [std::time::Duration; 5],
    on_token: &'a mut F,
}

/// Reason for refusing DFlash sampling (`None`: greedy, or
/// sampling allowed): the opt-in flag and parameters that the AR
/// GPU sampler can draw (otherwise AR reads the logits back and draws on the CPU, and
/// identity with AR at a fixed seed would be lost).
pub(in crate::decoder) fn dflash_sampling_refusal(
    options: &GenerationOptions,
) -> Option<&'static str> {
    if options.temperature <= f32::EPSILON {
        return None;
    }
    if !crate::runtime_flags::dflash_sampled_enabled() {
        return Some("sampling (temperature > 0) disabled by SARAGOSSA_RUST_DFLASH_SAMPLED=0");
    }
    if !super::resident_sampling_on_device(options) {
        return Some(
            "sampling outside the GPU sampler (top_k between 1 and 32, or top_k = 0 and top_p = 1)",
        );
    }
    None
}

/// Verification head of a turn whose anchor is the token at index
/// `generated - 1`: argmax in greedy; when sampled, the row at
/// depth `d` produces the token at index `generated + d` and draws with the random
/// value of that index, the one AR with the same seed would use (one draw per
/// token, the first consumed at prefill).
fn dflash_verify_head(
    options: &GenerationOptions,
    generated: usize,
) -> crate::decoder::ResidentVerifyHead {
    if options.temperature <= f32::EPSILON {
        return crate::decoder::ResidentVerifyHead::Argmax;
    }
    crate::decoder::ResidentVerifyHead::Sample {
        temperature: options.temperature,
        top_p: options.top_p,
        top_k: options.top_k,
        seed: options.seed,
        first_draw: generated,
    }
}

/// Acceptance walk of a tree turn over the targets of each row
/// (argmax in greedy, draw when sampled): descent to the child whose
/// token equals the target of the current node, stop on a leaf (bonus), a rejection
/// or an accepted stop token, which become `pending`. Returns the committed path
/// (root included), or `None` if the generation stops within the turn
/// (callback, stop sequence, output limit).
fn walk_tree_tour(
    tree: &DFlashTree,
    targets: &[usize],
    max_new_tokens: usize,
    options: &GenerationOptions,
    state: &mut DFlashTourState<'_, impl FnMut(usize) -> bool>,
) -> Option<Vec<usize>> {
    // Walk: same acceptance as the chain, node by node; the
    // per-position statistics count the depths traversed.
    let mut path = vec![0usize];
    let mut node = 0usize;
    loop {
        let target = targets[node];
        let depth = tree.depths()[node];
        if !tree.parents()[node + 1..].contains(&node) {
            // Leaf: its target becomes the next token (bonus).
            *state.pending = target;
            break;
        }
        state.stats.verifications += 1;
        state.stats.proposed += 1;
        if let Some(slot) = state.stats.proposed_by_position.get_mut(depth) {
            *slot += 1;
        }
        let Some(child) = tree.child(node, target) else {
            state.stats.rejected += 1;
            *state.pending = target;
            break;
        };
        state.stats.accepted += 1;
        if let Some(slot) = state.stats.accepted_by_position.get_mut(depth) {
            *slot += 1;
        }
        if options.stop_token_ids.contains(&target) {
            // Accepted stop token: excluded from the output as in the chain; the
            // next turn stops on this `pending`.
            *state.pending = target;
            break;
        }
        // NOTE: stop (callback, stop sequence or output limit): exit
        // without rollback or append. The cache is local to the generation and
        // destroyed with it; its states (uncompacted KV, input linear
        // states) are not read again.
        if !commit_token(state.generated, target, options, state.on_token) {
            return None;
        }
        if state.generated.len() >= max_new_tokens {
            return None;
        }
        path.push(child);
        node = child;
    }
    Some(path)
}

/// Pushes a final token, emits it, then says whether generation continues:
/// `false` if the callback stops or if a stop sequence just ended
/// (included in the output, as in AR). The output limit stays with
/// the caller; stop tokens, excluded, are tested before.
fn commit_token(
    generated: &mut Vec<usize>,
    token: usize,
    options: &GenerationOptions,
    on_token: &mut impl FnMut(usize) -> bool,
) -> bool {
    generated.push(token);
    on_token(token)
        && !crate::decoder::generation::generated_matches_stop_sequence(
            generated,
            &options.stop_sequences,
        )
}

/// One JSONL line of the tree trace (`SARAGOSSA_RUST_DFLASH_TREE_TRACE`).
fn write_trace_line(
    writer: &mut impl std::io::Write,
    path: &std::path::Path,
    value: &serde_json::Value,
) -> Result<()> {
    serde_json::to_writer(&mut *writer, value)
        .map_err(std::io::Error::from)
        .and_then(|()| writer.write_all(b"\n"))
        .map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })
}

/// DFlash skinny bf16 GEMM, default on; frozen at first use like the other
/// kernel kill switches (docs/design/configuration.md).
fn dflash_skinny_bf16() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_RUST_DFLASH_SKINNY_BF16", true))
}

#[cfg(test)]
#[path = "dflash_sampled_tests.rs"]
mod sampled_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafter_base_layout_cpu() -> Result<()> {
        let (window, max_new, block) = (64, 128, 9);
        for prompt in [3usize, 63, 64, 65, 4096] {
            let skip = prompt.saturating_sub(window);
            for captured_from in [0, skip] {
                assert_eq!(
                    drafter_layout(
                        prompt,
                        max_new,
                        block,
                        Some(window),
                        captured_from,
                        prompt - captured_from,
                        true
                    )?,
                    (skip, prompt - skip + max_new + block + 1)
                );
                assert_eq!(
                    drafter_layout(
                        prompt,
                        max_new,
                        block,
                        Some(window),
                        captured_from,
                        prompt - captured_from,
                        false
                    )?,
                    (skip, prompt + max_new + block + 1)
                );
            }
            assert_eq!(
                drafter_layout(prompt, max_new, block, None, 0, prompt, true)?,
                (0, prompt + max_new + block + 1)
            );
        }
        Ok(())
    }

    #[test]
    fn drafter_base_refusals_cpu() {
        for (prompt, from, rows) in [(100, 37, 63), (100, 36, 63), (100, 101, 0), (3, 1, 2)] {
            for enabled in [false, true] {
                assert!(matches!(
                    drafter_layout(prompt, 8, 4, Some(64), from, rows, enabled),
                    Err(InferError::Dimension(_))
                ));
            }
        }
        assert!(matches!(
            drafter_layout(100, 8, 4, None, 1, 99, true),
            Err(InferError::Dimension(_))
        ));
        assert!(matches!(
            drafter_layout(100, 8, 4, Some(64), 36, usize::MAX, true),
            Err(InferError::Dimension(_))
        ));
        for (prompt, max_new, block) in [
            (usize::MAX, usize::MAX, 0),
            (1, usize::MAX, 1),
            (1, 0, usize::MAX),
            (1, 0, usize::MAX - 1),
        ] {
            assert!(matches!(
                drafter_layout(prompt, max_new, block, Some(64), 0, prompt, true),
                Err(InferError::Shape(_))
            ));
        }
    }

    #[test]
    fn drafter_base_eligibility_cpu() {
        let sliding = vec!["sliding_attention".to_string(); 2];
        assert_eq!(drafter_window(&sliding, Some(64)), Some(64));
        let mixed = vec![
            "sliding_attention".to_string(),
            "full_attention".to_string(),
        ];
        assert_eq!(drafter_window(&mixed, Some(64)), None);
    }

    #[test]
    fn verify_rows_follow_the_tree_budget() {
        // Long block (16 drafts) and B = 8: 9 rows, not 17.
        assert_eq!(DFlashTreeMode::BestFirst(8).verify_rows(16), 9);
        assert_eq!(DFlashTreeMode::BestFirst(15).verify_rows(8), 16);
        assert_eq!(DFlashTreeMode::Chain.verify_rows(16), 17);
        assert_eq!(DFlashTreeMode::Off.verify_rows(8), 0);
    }

    /// Variable absent = tree of the default budget, non-explicit; 0, B and an
    /// invalid value are explicit and override the default; a refusal
    /// only folds the default. Independent of the environment.
    fn quantized_linear() -> crate::Linear {
        let scales =
            Tensor::from_vec(vec![1, 1], vec![0.5]).expect("invariant: valid quantized scales");
        let biases =
            Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: valid quantized biases");
        let weight =
            crate::AffineQuantizedTensor::new(&[1, 1], vec![0x7654_3210], scales, biases, 8, 4)
                .expect("invariant: valid quantized weight");
        crate::Linear::new_quantized(weight, None).expect("invariant: valid quantized projection")
    }

    fn bf16_linear(device: &metal::DeviceRef) -> crate::Linear {
        let buffer = device.new_buffer(2 * 8, metal::MTLResourceOptions::StorageModeShared);
        let weight = crate::DenseBf16Tensor::new(&[1, 8], buffer)
            .expect("invariant: valid dense bf16 weight");
        crate::Linear::from_weight(crate::LinearWeight::DenseBf16(weight), None)
            .expect("invariant: valid bf16 projection")
    }

    /// Automatic selection without `SARAGOSSA_RUST_DFLASH_TREE` (non-strict):
    /// quantized or f32 MLP → B = 3, literal values.
    #[test]
    fn tree_default_budget_follows_quantized_mlp() {
        let dense = || {
            crate::Linear::new(
                Tensor::from_vec(vec![1, 8], vec![0.25; 8]).expect("invariant"),
                None,
            )
            .expect("invariant: valid f32 projection")
        };
        for mlp in [
            crate::GatedMlp::new(quantized_linear(), quantized_linear(), quantized_linear()),
            crate::GatedMlp::new(dense(), dense(), dense()),
        ] {
            assert!(!gated_mlp_dense_bf16(&mlp));
            let budget =
                crate::runtime_flags::select_dflash_tree_default_budget(true, false, false);
            assert_eq!(budget, 3);
            assert_eq!(
                DFlashTreeMode::from_flag(None, budget).ok(),
                Some((DFlashTreeMode::BestFirst(3), false))
            );
            assert_eq!(
                DFlashTreeMode::from_flag(Some(Ok(8)), budget).ok(),
                Some((DFlashTreeMode::BestFirst(8), true))
            );
        }
    }

    /// Dense bf16 MLP on its three projections → B = 4; one quantized
    /// projection is enough to stay at B = 3. Synthetic weights.
    #[test]
    #[ignore = "requires a Metal device; synthetic weights only"]
    fn tree_default_budget_follows_bf16_mlp_synthetic() {
        let device = metal::Device::system_default().expect("invariant: Metal device required");
        let bf16 = crate::GatedMlp::new(
            bf16_linear(&device),
            bf16_linear(&device),
            bf16_linear(&device),
        );
        assert!(gated_mlp_dense_bf16(&bf16));
        let budget = crate::runtime_flags::select_dflash_tree_default_budget(true, false, true);
        assert_eq!(budget, 4);
        assert_eq!(
            DFlashTreeMode::from_flag(None, budget).ok(),
            Some((DFlashTreeMode::BestFirst(4), false))
        );
        let mixed = crate::GatedMlp::new(
            bf16_linear(&device),
            quantized_linear(),
            bf16_linear(&device),
        );
        assert!(!gated_mlp_dense_bf16(&mixed));
    }

    #[test]
    fn tree_default_falls_back_and_explicit_refuses() {
        assert_eq!(
            DFlashTreeMode::from_flag(None, 8).ok(),
            Some((DFlashTreeMode::BestFirst(8), false))
        );
        assert_eq!(
            DFlashTreeMode::from_flag(None, 3).ok(),
            Some((DFlashTreeMode::BestFirst(3), false))
        );
        assert_eq!(
            DFlashTreeMode::from_flag(Some(Ok(8)), 3).ok(),
            Some((DFlashTreeMode::BestFirst(8), true))
        );
        assert_eq!(
            DFlashTreeMode::from_flag(Some(Ok(0)), 8).ok(),
            Some((DFlashTreeMode::Off, true))
        );
        assert_eq!(
            DFlashTreeMode::from_flag(Some(Ok(12)), 8).ok(),
            Some((DFlashTreeMode::BestFirst(12), true))
        );
        assert!(DFlashTreeMode::from_flag(Some(Err("huit".to_string())), 8).is_err());
        let refusal = || InferError::Config("refus".to_string());
        let mut mode = DFlashTreeMode::BestFirst(8);
        assert!(tree_fallback(&mut mode, false, refusal()).is_ok());
        assert_eq!(mode, DFlashTreeMode::Off);
        let mut mode = DFlashTreeMode::BestFirst(8);
        assert!(tree_fallback(&mut mode, true, refusal()).is_err());
        assert_eq!(mode, DFlashTreeMode::BestFirst(8));
    }

    #[test]
    fn commit_token_stops_after_emitting_a_stop_sequence() {
        let options = GenerationOptions {
            stop_sequences: vec![Vec::new(), vec![3, 4]],
            ..GenerationOptions::default()
        };
        let mut generated = Vec::new();
        let mut seen = Vec::new();
        let mut on_token = |token| {
            seen.push(token);
            true
        };
        let continues: Vec<bool> = [1, 3, 4]
            .into_iter()
            .map(|token| commit_token(&mut generated, token, &options, &mut on_token))
            .collect();
        assert_eq!(continues, [true, true, false]);
        assert_eq!(generated, [1, 3, 4]);
        assert_eq!(seen, [1, 3, 4]);
        let mut cancelled = Vec::new();
        assert!(!commit_token(
            &mut cancelled,
            1,
            &GenerationOptions::default(),
            &mut |_| false
        ));
        assert_eq!(cancelled, [1]);
    }

    #[test]
    fn tree_refusals_name_their_cause() {
        assert_eq!(
            dflash_tree_refusal(false, false, [true], [None, None]),
            None
        );
        let sliding = dflash_tree_refusal(true, false, [true], [None]);
        assert!(sliding.is_some_and(|r| r.contains("sliding")));
        let value_norm = dflash_tree_refusal(false, true, [true], [None]);
        assert!(value_norm.is_some_and(|r| r.contains("V norm")));
        let quantized = dflash_tree_refusal(false, false, [true, false], [None]);
        assert!(quantized.is_some_and(|r| r.contains("quantized KV")));
        let linear = dflash_tree_refusal(
            false,
            false,
            [true],
            [None, Some("SSM bf16 state".to_string())],
        );
        assert!(linear.is_some_and(|r| r.contains("SSM bf16")));
    }

    /// Linear-level refusals at the shape level: bf16 SSM, dims, rows beyond
    /// the journal (message "B ≤ 15"), journal larger than the state.
    #[test]
    fn linear_tree_refusals() {
        use crate::metal_backend::{linear_tree_refusal, LinearTreeShape};
        let shape = LinearTreeShape {
            ssm_bf16: false,
            conv_kernel_dim: 4,
            key_head_dim: 128,
            value_head_dim: 128,
            num_value_heads: 48,
            ssm_len: 48 * 128 * 128,
        };
        assert_eq!(linear_tree_refusal(shape, 9, true), None);
        assert_eq!(linear_tree_refusal(shape, 16, true), None);
        assert!(linear_tree_refusal(shape, 17, true).is_some_and(|r| r.contains("B ≤ 15")));
        assert!(linear_tree_refusal(shape, 1, true).is_some());
        let bf16 = LinearTreeShape {
            ssm_bf16: true,
            ..shape
        };
        assert!(linear_tree_refusal(bf16, 9, true).is_some_and(|r| r.contains("bf16")));
        let k2 = LinearTreeShape {
            conv_kernel_dim: 2,
            ..shape
        };
        assert!(linear_tree_refusal(k2, 9, true).is_some());
        assert!(linear_tree_refusal(shape, 9, false).is_some());
        let small = LinearTreeShape {
            ssm_len: 1024,
            ..shape
        };
        assert!(linear_tree_refusal(small, 9, true).is_some_and(|r| r.contains("journal")));
    }

    #[test]
    fn tree_budget_flag_parses_integers_only() {
        use crate::runtime_flags::parse_dflash_tree_budget;
        assert_eq!(parse_dflash_tree_budget(" 8 "), Some(8));
        assert_eq!(parse_dflash_tree_budget("0"), Some(0));
        assert_eq!(parse_dflash_tree_budget("huit"), None);
        assert_eq!(parse_dflash_tree_budget("-1"), None);
    }
}
