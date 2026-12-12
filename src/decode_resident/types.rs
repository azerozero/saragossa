//! Weight and profiling types of the resident decode.

use super::*;

/// Weights of ONE full-attn MoE layer (resident decode 1c): Metal handles
/// resolved at generation setup, with no cache lookup on the per-token path.
#[derive(Clone, Copy)]
pub(crate) struct FullAttnLayerWeights<'a> {
    /// Table resolved at setup to avoid any lock during encoding.
    pub rope_frequencies: &'a BufferRef,
    pub input_norm: &'a Buffer,
    pub qkv_proj: Option<&'a MetalLinearWeightBuffers>,
    pub q_proj: &'a MetalLinearWeightBuffers,
    pub k_proj: &'a MetalLinearWeightBuffers,
    pub v_proj: &'a MetalLinearWeightBuffers,
    pub o_proj: &'a MetalLinearWeightBuffers,
    pub q_norm: &'a Buffer,
    pub k_norm: &'a Buffer,
    pub post_norm: &'a Buffer,
    pub pre_feedforward_norm: Option<&'a Buffer>,
    pub post_feedforward_norm: Option<&'a Buffer>,
    pub layer_scalar: Option<f32>,
    pub moe: &'a MetalMoeSharedWeights,
    pub top_k: usize,
}

/// Weights of ONE resident routed-only full-attn MoE layer.
#[derive(Clone, Copy)]
pub(crate) struct FullAttnRoutedLayerWeights<'a> {
    /// Table resolved at setup to avoid any lock during encoding.
    pub rope_frequencies: &'a BufferRef,
    pub input_norm: &'a Buffer,
    /// The resident routed-only path is built only when the concatenated QKV
    /// is available. Otherwise setup rejects the resident decode before
    /// instantiating this type, which makes the 3-matmul fallback unreachable here.
    pub qkv_proj: &'a MetalLinearWeightBuffers,
    pub o_proj: &'a MetalLinearWeightBuffers,
    pub q_norm: &'a Buffer,
    pub k_norm: &'a Buffer,
    pub post_norm: &'a Buffer,
    pub pre_feedforward_norm: Option<&'a Buffer>,
    pub post_feedforward_norm: Option<&'a Buffer>,
    pub layer_scalar: Option<f32>,
    pub moe: &'a MetalMoeRoutedWeights,
    pub top_k: usize,
}

/// Weights of ONE dense full-attn layer (resident decode 1c). Kept separate
/// from the MoE path so the MoE preconditions and weights stay unchanged.
#[derive(Clone, Copy)]
pub(crate) struct FullAttnDenseLayerWeights<'a> {
    /// Table resolved at setup to avoid any lock during encoding.
    pub rope_frequencies: &'a BufferRef,
    pub input_norm: &'a Buffer,
    pub qkv_proj: Option<&'a MetalLinearWeightBuffers>,
    /// Uses `qkv_proj` (if present) outside the output gate: K=V layout
    /// without a separate `v_proj`, or flint's separate q/k/v (sinks).
    pub qkv_proj_without_gate: bool,
    pub value_norm: bool,
    pub q_proj: &'a MetalLinearWeightBuffers,
    pub k_proj: &'a MetalLinearWeightBuffers,
    pub v_proj: &'a MetalLinearWeightBuffers,
    pub o_proj: &'a MetalLinearWeightBuffers,
    /// `None` without QK-norm (Llama, Mistral): RoPE only.
    pub q_norm: Option<&'a BufferRef>,
    pub k_norm: Option<&'a BufferRef>,
    pub post_norm: &'a Buffer,
    pub pre_feedforward_norm: Option<&'a Buffer>,
    pub post_feedforward_norm: Option<&'a Buffer>,
    pub layer_scalar: Option<f32>,
    pub gate_proj: &'a MetalLinearWeightBuffers,
    pub up_proj: &'a MetalLinearWeightBuffers,
    pub down_proj: &'a MetalLinearWeightBuffers,
    pub tail_score: &'a Buffer,
    pub parallel_moe: Option<GemmaParallelMoeTailWeights<'a>>,
    /// Flint sigmoid-routed MoE `(weights, top_k)`: `gate/up/down` then carry
    /// the shared expert without a gate, summed with a score of 1.0.
    pub sigmoid_moe: Option<(&'a MetalMoeRoutedWeights, usize)>,
}

/// Dimensions and RoPE parameters of ONE resident-decode full-attn layer.
#[derive(Clone, Copy)]
pub(crate) struct FullAttnLayerDims {
    pub hidden: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub attn_scalar: f32,
    pub rope_dims: usize,
    pub rope_frequency_dim: usize,
    pub position: usize,
    /// First KV row included in the softmax (`0` = full context).
    pub window_start: usize,
    pub eps: f32,
    pub theta: f32,
    pub attn_output_gate: bool,
}

/// Weights of ONE linear-attn MoE layer (resident decode 1c): Metal handles
/// resolved at generation setup, with no cache lookup on the per-token path.
#[derive(Clone, Copy)]
pub(crate) struct LinearAttnLayerWeights<'a> {
    pub input_norm: &'a Buffer,
    pub linear: &'a MetalLinearAttnResidentDenseWeights,
    pub post_norm: &'a Buffer,
    pub moe: &'a MetalMoeSharedWeights,
    pub top_k: usize,
}

/// Weights of ONE dense linear-attn layer (resident decode 1c). Kept separate
/// from the MoE path.
#[derive(Clone, Copy)]
pub(crate) struct LinearAttnDenseLayerWeights<'a> {
    pub input_norm: &'a Buffer,
    pub linear: &'a MetalLinearAttnResidentDenseWeights,
    pub post_norm: &'a Buffer,
    pub gate_proj: &'a MetalLinearWeightBuffers,
    pub up_proj: &'a MetalLinearWeightBuffers,
    pub down_proj: &'a MetalLinearWeightBuffers,
    pub tail_score: &'a Buffer,
}

/// Extra weights of the Gemma 4 dense FFN tail.
#[derive(Clone, Copy)]
pub(crate) struct GemmaDenseTailWeights<'a> {
    pub pre_feedforward_norm: &'a Buffer,
    pub post_feedforward_norm: &'a Buffer,
    pub layer_scalar: Option<f32>,
}

/// Extra weights of the Gemma 4 routed MoE tail.
#[derive(Clone, Copy)]
pub(crate) struct GemmaMoeTailWeights<'a> {
    pub pre_feedforward_norm: &'a Buffer,
    pub post_feedforward_norm: &'a Buffer,
    pub layer_scalar: Option<f32>,
    pub moe: &'a MetalMoeRoutedWeights,
    pub top_k: usize,
}

/// Weights of the Gemma 4 parallel dense + MoE tail.
#[derive(Clone, Copy)]
pub(crate) struct GemmaParallelMoeTailWeights<'a> {
    pub dense_gate_proj: &'a MetalLinearWeightBuffers,
    pub dense_up_proj: &'a MetalLinearWeightBuffers,
    pub dense_down_proj: &'a MetalLinearWeightBuffers,
    pub pre_feedforward_norm: &'a Buffer,
    pub post_feedforward_norm_1: &'a Buffer,
    pub moe: &'a MetalMoeRoutedWeights,
    pub top_k: usize,
    pub router_norm: Option<(&'a BufferRef, f32)>,
    pub per_expert_scale: Option<&'a BufferRef>,
    pub pre_feedforward_norm_2: &'a Buffer,
    pub post_feedforward_norm_2: &'a Buffer,
    pub post_feedforward_norm: &'a Buffer,
    pub layer_scalar: Option<f32>,
    pub dense_inter_dim: usize,
}

/// CPU accumulation of per-section times of the resident decode (STEP 0 slice 3,
/// fallback `SARAGOSSA_RUST_GPU_COUNTERS`). On Apple Silicon (AGX), programmatic
/// GPU counter sampling (`sampleCountersInBuffer`) is **refused by the
/// device**, so the forward is split into one command buffer per section, timed
/// on the CPU (bounded `commit_and_wait`). Each layer = 1 CB (full-attn or
/// linear-attn, MoE included), lm_head = 1 CB. The commit/wait overhead per
/// section is UNIFORM per layer, so it cancels in the full vs linear difference
/// and the report favors the **%** figures. MoE isolation comes from a separate
/// microbench.
#[derive(Debug, Default, Clone, Copy)]
struct SectionAccum {
    full_layer_ns: u128,
    full_layer_count: u64,
    linear_layer_ns: u128,
    linear_layer_count: u64,
    lmhead_ns: u128,
    tokens: u64,
}

/// Per-section (CPU) timer of the segmented resident decode.
///
/// Never alters the numerical result: segmentation only changes how the work
/// is split into command buffers (same kernels, same order, persistent GPU
/// state unchanged between CBs).
#[derive(Debug, Default)]
pub(crate) struct GpuSectionTimer {
    accum: RefCell<SectionAccum>,
    mtp_cycles: RefCell<[(u128, u64); 2]>,
    mtp_flush: RefCell<(u128, u64)>,
    mtp_d2: RefCell<MtpD2Segments>,
}

/// CPU submit/wait time of the segments of ONE fused D2 cycle (ns), or their sum
/// over several cycles: deferred append, MTP head (two drafts), full and linear
/// verification layers, tail (final norm, lm_head, copies).
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct MtpD2Segments {
    pub(crate) append_ns: u128,
    pub(crate) head_ns: u128,
    pub(crate) verify_full_ns: u128,
    pub(crate) verify_full_layers: u64,
    pub(crate) verify_linear_ns: u128,
    pub(crate) verify_linear_layers: u64,
    pub(crate) tail_ns: u128,
    pub(crate) cycles: u64,
}

impl MtpD2Segments {
    fn total_ns(&self) -> u128 {
        self.append_ns + self.head_ns + self.verify_full_ns + self.verify_linear_ns + self.tail_ns
    }
}

impl GpuSectionTimer {
    /// Builds the timer if `SARAGOSSA_RUST_GPU_COUNTERS` is set, otherwise `None`
    /// (decode stays the unchanged single-command-buffer resident path).
    pub(crate) fn try_new() -> Option<Self> {
        crate::runtime_flags::gpu_counters_enabled().then_some(())?;
        eprintln!("gpu sections: active (AR and MTP D2 cycle segmented, CPU timing)");
        Some(Self::default())
    }

    /// Records the time of ONE layer (full or linear, MoE included).
    pub(crate) fn record_layer(&self, is_full: bool, elapsed_ns: u128) {
        let mut accum = self.accum.borrow_mut();
        if is_full {
            accum.full_layer_ns += elapsed_ns;
            accum.full_layer_count += 1;
        } else {
            accum.linear_layer_ns += elapsed_ns;
            accum.linear_layer_count += 1;
        }
    }

    /// Records the time of the lm_head section (final_norm + lm_head + argmax) and
    /// closes the token.
    pub(crate) fn record_lmhead(&self, elapsed_ns: u128) {
        let mut accum = self.accum.borrow_mut();
        accum.lmhead_ns += elapsed_ns;
        accum.tokens += 1;
    }

    /// CPU submit/wait measurement of the fused cycle, without segmenting its kernels.
    pub(crate) fn record_mtp_cycle(&self, depth: usize, elapsed_ns: u128) {
        if let Some((total, count)) = self.mtp_cycles.borrow_mut().get_mut(match depth {
            1 => 0,
            2 => 1,
            _ => return,
        }) {
            *total += elapsed_ns;
            *count += 1;
        }
    }

    /// Segments of a fused D2 cycle. The total also feeds the cycle counter.
    pub(crate) fn record_mtp_d2_segments(&self, segments: MtpD2Segments) {
        {
            let mut accum = self.mtp_d2.borrow_mut();
            accum.append_ns += segments.append_ns;
            accum.head_ns += segments.head_ns;
            accum.verify_full_ns += segments.verify_full_ns;
            accum.verify_full_layers += segments.verify_full_layers;
            accum.verify_linear_ns += segments.verify_linear_ns;
            accum.verify_linear_layers += segments.verify_linear_layers;
            accum.tail_ns += segments.tail_ns;
            accum.cycles += segments.cycles;
        }
        self.record_mtp_cycle(2, segments.total_ns());
    }

    /// Extra cost of the history flush before a path change.
    pub(crate) fn record_mtp_flush(&self, elapsed_ns: u128) {
        let mut accum = self.mtp_flush.borrow_mut();
        accum.0 += elapsed_ns;
        accum.1 += 1;
    }

    /// Formats the per-section ranking (ms/token + %), or `None` if nothing was
    /// accumulated. Gives per-layer averages for full vs linear and the lm_head total.
    pub(crate) fn report(&self) -> Option<String> {
        let accum = *self.accum.borrow();
        let mut mtp = self
            .mtp_cycles
            .borrow()
            .iter()
            .enumerate()
            .filter(|(_, (_, count))| *count > 0)
            .map(|(index, (total, count))| {
                format!(
                    "MTP fused D{} (n={count}, CPU submit/wait, not segmented): {:.3} ms/cycle",
                    index + 1,
                    *total as f64 / 1.0e6 / *count as f64
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        let (total, count) = *self.mtp_flush.borrow();
        if count > 0 {
            if !mtp.is_empty() {
                mtp.push_str(" | ");
            }
            mtp.push_str(&format!(
                "MTP history flush (n={count}, CPU submit/wait, extra to the cycles): {:.3} ms/flush",
                total as f64 / 1.0e6 / count as f64
            ));
        }
        let d2 = *self.mtp_d2.borrow();
        if d2.cycles > 0 {
            let cycles = d2.cycles as f64;
            let ms = |ns: u128| ns as f64 / 1.0e6 / cycles;
            let per_layer = |ns: u128, layers: u64| {
                if layers > 0 {
                    ns as f64 / 1.0e6 / layers as f64
                } else {
                    0.0
                }
            };
            mtp.push_str(&format!(
                " | MTP D2 segments/cycle (n={}): append {:.3} ms | head {:.3} ms | \
                 verify full-attn {:.3} ms ({:.3} ms/layer ×{}) | \
                 verify linear-attn {:.3} ms ({:.3} ms/layer ×{}) | tail {:.3} ms",
                d2.cycles,
                ms(d2.append_ns),
                ms(d2.head_ns),
                ms(d2.verify_full_ns),
                per_layer(d2.verify_full_ns, d2.verify_full_layers),
                d2.verify_full_layers / d2.cycles,
                ms(d2.verify_linear_ns),
                per_layer(d2.verify_linear_ns, d2.verify_linear_layers),
                d2.verify_linear_layers / d2.cycles,
                ms(d2.tail_ns),
            ));
        }
        if accum.tokens == 0 {
            return (!mtp.is_empty()).then_some(mtp);
        }
        let tokens = accum.tokens as f64;
        let ms = |ns: u128| ns as f64 / 1.0e6 / tokens;
        let full_total = ms(accum.full_layer_ns);
        let linear_total = ms(accum.linear_layer_ns);
        let lmhead = ms(accum.lmhead_ns);
        let sum = full_total + linear_total + lmhead;
        let pct = |part: f64| if sum > 0.0 { part / sum * 100.0 } else { 0.0 };
        let full_per = if accum.full_layer_count > 0 {
            accum.full_layer_ns as f64 / 1.0e6 / accum.full_layer_count as f64
        } else {
            0.0
        };
        let linear_per = if accum.linear_layer_count > 0 {
            accum.linear_layer_ns as f64 / 1.0e6 / accum.linear_layer_count as f64
        } else {
            0.0
        };
        Some(format!(
            "gpu sections/token (n={tok}, CPU segmented): \
             full-attn layers {full_total:.3} ms ({full_p:.1}%, {full_per:.3} ms/layer ×{nf}) | \
             linear-attn layers {linear_total:.3} ms ({linear_p:.1}%, {linear_per:.3} ms/layer ×{nl}) | \
             lm_head {lmhead:.3} ms ({lmhead_p:.1}%) | Σ {sum:.3} ms/token{mtp_suffix}",
            mtp_suffix = if mtp.is_empty() {
                String::new()
            } else {
                format!(" | {mtp}")
            },
            tok = accum.tokens,
            nf = accum.full_layer_count / accum.tokens,
            nl = accum.linear_layer_count / accum.tokens,
            full_p = pct(full_total),
            linear_p = pct(linear_total),
            lmhead_p = pct(lmhead),
        ))
    }
}

#[cfg(test)]
mod timer_tests {
    use super::GpuSectionTimer;

    #[test]
    fn fused_cycles_are_reported_without_segmented_tokens() {
        let timer = GpuSectionTimer::default();
        assert!(timer.report().is_none());
        timer.record_mtp_cycle(0, 99);
        assert!(timer.report().is_none());
        timer.record_mtp_cycle(1, 2_000_000);
        timer.record_mtp_cycle(1, 4_000_000);
        timer.record_mtp_cycle(2, 5_000_000);
        let report = timer.report().expect("invariant: cycles recorded");
        assert!(report.contains("D1 (n=2"));
        assert!(report.contains("3.000 ms/cycle"));
        assert!(report.contains("D2 (n=1"));
        assert!(!report.contains("ms/token"));
        timer.record_layer(true, 1_000_000);
        timer.record_lmhead(1_000_000);
        let mixed = timer.report().expect("invariant: token recorded");
        assert!(mixed.contains("sections/token (n=1"));
        assert!(mixed.contains(&report));
        timer.record_mtp_flush(7_000_000);
        let flushed = timer.report().expect("invariant: flush recorded");
        assert!(flushed.contains("7.000 ms/flush"));
        assert!(flushed.contains(&mixed));
        timer.record_mtp_d2_segments(super::MtpD2Segments {
            append_ns: 1_000_000,
            head_ns: 2_000_000,
            verify_full_ns: 4_000_000,
            verify_full_layers: 2,
            verify_linear_ns: 3_000_000,
            verify_linear_layers: 3,
            tail_ns: 1_000_000,
            cycles: 1,
        });
        let segmented = timer.report().expect("invariant: segments recorded");
        assert!(
            segmented.contains("D2 (n=2"),
            "the segment total counts one D2 cycle"
        );
        assert!(segmented.contains("8.000 ms/cycle"), "(5 + 11) / 2");
        assert!(segmented.contains("head 2.000 ms"));
        assert!(segmented.contains("verify full-attn 4.000 ms (2.000 ms/layer ×2)"));
        assert!(segmented.contains("verify linear-attn 3.000 ms (1.000 ms/layer ×3)"));
    }
}
