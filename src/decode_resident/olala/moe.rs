//! Olala block end on Metal: mixer geodesic, MoE, geodesic of the
//! MLP (`OlalaReference::finish_layer`).
//!
//! MoE: f32 σ router (`moe_gate` as a sequential product, like the reference,
//! so that the top-k selection on a small margin matches the CPU one), expert
//! bias for the selection only, renormalization of the unbiased σ
//! `× moe_routed_scaling_factor`; latent `down_proj`, relu² experts without gate,
//! sum weighted in ascending expert order, `up_proj`; shared
//! expert relu²; shared + routed sum in the geodesic. The probabilities stay
//! f32 (input dtype of the reference). The order of the f32 operations is that
//! of `src/olala_ref/moe.rs` and `forward.rs`, except the `down_proj`,
//! `up_proj` and shared expert matmuls (GPU reduction). `exp`, `sqrt`, `sin`, `cos`
//! and the divisions of the geodesic and the router are correctly rounded,
//! like the CPU libm, so that the input and the router σ are those of the
//! reference bit for bit on the exact paths. Xp uses compensated
//! single-row geodesic and gate dots and SIMD expert products. They leave multi-row
//! prefill and Mamba alone. The older `reductions` bundle also changes both.
//! The independent grouped bf16 prefill path keeps the router and final
//! weighted sum intact. Only its two expert products use NAX. Fused decode
//! reduces weighted slices in a fixed tree over selection ranks.

mod decode;

use std::sync::Arc;

use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions};

#[cfg(test)]
use super::pipelines;
use super::{
    bind, dispatch, exact_bf16, quant, set_value, upload, weights, KernelLever, OlalaFast, Pass,
    Projections, TiledPrecision,
};
use crate::metal_backend::ops::moe::{
    Combination, ExpertDispatch, ExpertPolicy, ExpertShape, Product, SlotMap,
};
#[cfg(test)]
use crate::metal_backend::read_f32_buffer;
use crate::metal_backend::{
    compile_library, pipeline, MetalExecutor, MetalLinearWeightBuffers, ScratchLease, ScratchPool,
    MOE_COOP_TILE_M,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaAffine, OlalaConfig};
use crate::{InferError, Result};

pub(super) const SOURCE: &str = concat!(
    include_str!("../../metal_backend/moe_shared/compensated.metal"),
    "\n\n",
    include_str!("moe.metal")
);

/// The monolithic router and the two logits grids have distinct bindings
/// or thread counts. Both SIMD variants feed the exact same top-k kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Router {
    Exact,
    Sequential,
    Tree,
    Compensated,
}

/// Select by the current pass, never by the session's maximum chunk size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowPlan {
    geodesic: &'static str,
    router: Router,
    simd_experts: bool,
}

impl RowPlan {
    fn new(fast: OlalaFast, rows: usize) -> Self {
        let prefill_tree = rows > 1 && fast.reductions;
        Self {
            geodesic: if rows == 1 && fast.geodesic {
                "olala_geodesic_compensated"
            } else if prefill_tree {
                "olala_geodesic_fast"
            } else if fast.reorg {
                "olala_geodesic_reorg"
            } else {
                "olala_geodesic"
            },
            router: if rows == 1 && fast.router {
                Router::Compensated
            } else if prefill_tree {
                Router::Tree
            } else if fast.reorg {
                Router::Sequential
            } else {
                Router::Exact
            },
            simd_experts: (rows == 1 && fast.experts) || prefill_tree,
        }
    }
}

/// Pipelines of the block end; experts `[f32, bf16]`.
struct RowKernels {
    plan: RowPlan,
    geodesic: ComputePipelineState,
    router: ComputePipelineState,
    expert_in: [ComputePipelineState; 2],
    expert_out: [ComputePipelineState; 2],
}

struct Kernels {
    decode: RowKernels,
    fused: Option<decode::Kernels>,
    prefill: RowKernels,
    /// Top-k selection of the fast router.
    router_select: ComputePipelineState,
    /// Expert grouping and grouped experts of the fast prefill.
    group: ComputePipelineState,
    expert_in_grouped: [ComputePipelineState; 2],
    expert_out_grouped: [ComputePipelineState; 2],
    combine: ComputePipelineState,
    /// Exact reorganized expert output by `(t, j, c)`.
    expert_out_parts: [ComputePipelineState; 2],
    /// Exact grouped experts of the reorganized prefill.
    expert_in_seq: [ComputePipelineState; 2],
    expert_out_seq: [ComputePipelineState; 2],
    relu2: ComputePipelineState,
    embed: ComputePipelineState,
    /// Affine experts (`quant.rs`) for u4 then u8, compiled only for a
    /// quantized session.
    quant: Option<[QuantKernels; 2]>,
}

impl Kernels {
    fn new(executor: &MetalExecutor, fast: OlalaFast, quantized: bool) -> Result<Self> {
        let quant = quant_kernels(executor, quantized && fast.weights, fast)?;
        let library = compile_library(executor.device(), SOURCE, false, "Olala MoE")?;
        let load = |name: &str| pipeline(&library, executor.device(), name);
        let pair = |name: &str| -> Result<_> {
            Ok([
                load(&format!("olala_expert_{name}_f32"))?,
                load(&format!("olala_expert_{name}_bf16"))?,
            ])
        };
        let router = |kind| {
            load(match kind {
                Router::Exact => "olala_router",
                Router::Sequential => "olala_router_logits_seq",
                Router::Tree => "olala_router_logits_fast",
                Router::Compensated => "olala_router_logits_compensated",
            })
        };
        // Keep both plans resident, sharing every unchanged pipeline.
        let row_kernels = |plan: RowPlan, reuse: Option<&RowKernels>| -> Result<RowKernels> {
            let geodesic = match reuse {
                Some(k) if k.plan.geodesic == plan.geodesic => k.geodesic.clone(),
                _ => load(plan.geodesic)?,
            };
            let router = match reuse {
                Some(k) if k.plan.router == plan.router => k.router.clone(),
                _ => router(plan.router)?,
            };
            let (expert_in, expert_out) = match reuse {
                Some(k) if k.plan.simd_experts == plan.simd_experts => {
                    (k.expert_in.clone(), k.expert_out.clone())
                }
                _ if plan.simd_experts => (pair("in_fast")?, pair("out_fast")?),
                _ => (pair("in")?, pair("out")?),
            };
            Ok(RowKernels {
                plan,
                geodesic,
                router,
                expert_in,
                expert_out,
            })
        };
        let decode = row_kernels(RowPlan::new(fast, 1), None)?;
        let prefill = row_kernels(RowPlan::new(fast, 2), Some(&decode))?;
        Ok(Self {
            decode,
            fused: if fast.moe_decode && quant.is_none() {
                fast.optional_kernel(KernelLever::MoeDecode, decode::Kernels::new(executor))?
            } else {
                None
            },
            prefill,
            relu2: load("olala_relu2")?,
            embed: load("olala_embed")?,
            router_select: load("olala_router_select_fast")?,
            group: load("olala_moe_group")?,
            expert_in_grouped: pair("in_grouped")?,
            expert_out_grouped: pair("out_grouped")?,
            combine: load("olala_expert_combine")?,
            expert_out_parts: pair("out_parts")?,
            expert_in_seq: pair("in_seq")?,
            expert_out_seq: pair("out_seq")?,
            quant,
        })
    }

    fn for_rows(&self, rows: usize) -> &RowKernels {
        if rows == 1 {
            &self.decode
        } else {
            &self.prefill
        }
    }
}

/// Exact-order affine expert kernels: decode in, decode out parts, prefill
/// grouped in and out.
struct QuantKernels {
    expert_in: ComputePipelineState,
    expert_out_parts: ComputePipelineState,
    expert_in_seq: ComputePipelineState,
    expert_out_seq: ComputePipelineState,
}

/// Stacked weights of the routed experts, bf16 when the checkpoint is so
/// exactly (lossless read), f32 otherwise; affine codes when quantized
/// (`w_in`/`w_out` then hold the packed codes).
struct Experts {
    w_in: Buffer,
    w_out: Buffer,
    bf16: bool,
    affine: Option<AffineScales>,
}

/// Widths, bf16 scales and biases of the affine expert stacks.
struct AffineScales {
    in_bits: usize,
    out_bits: usize,
    in_scales: Buffer,
    in_biases: Buffer,
    out_scales: Buffer,
    out_biases: Buffer,
}

/// Resident block end of a layer.
struct Layer {
    gate: Buffer,
    expert_bias: Buffer,
    down: MetalLinearWeightBuffers,
    up: MetalLinearWeightBuffers,
    fc_1: MetalLinearWeightBuffers,
    fc_2: MetalLinearWeightBuffers,
    experts: Experts,
    /// `(scale, bias)` of the geodesics of the mixer and the MLP.
    geo: [(f32, f32); 2],
}

/// One tail, including all of its optional profiling steps.
pub(super) struct Scratch {
    mid: ScratchLease,
    latent: ScratchLease,
    ids: ScratchLease,
    /// `[k]` weights then the router margin.
    weights: ScratchLease,
    /// Slot-major f32, or compact expert-major bf16 (fast) / f32 (precise).
    h: ScratchLease,
    routed_latent: ScratchLease,
    routed: ScratchLease,
    shared_h: ScratchLease,
    shared: ScratchLease,
    /// `[E]` logits then `[E]` router σ, for the diagnosis of flips.
    trace: ScratchLease,
    /// `[E + 1]` bounds of each expert in `slots`.
    offsets: ScratchLease,
    /// Tile count followed by (expert, begin, end) triples for NAX.
    tile_plan: Option<ScratchLease>,
    /// `[rows·k]` pairs `t·k + j` sorted by expert.
    slots: ScratchLease,
    /// `[rows·k, latent]` output products of each pair.
    partial: ScratchLease,
}

impl Scratch {
    fn group_index(&self, path: ExpertDispatch) -> &Buffer {
        if path == ExpertDispatch::GroupedNax {
            self.tile_plan
                .as_ref()
                .expect("invariant: grouped NAX reserves its tile plan before pipeline selection")
        } else {
            &self.offsets
        }
    }
}

/// Dimensions of the MoE.
#[derive(Clone, Copy)]
struct Dims {
    hidden: usize,
    experts: usize,
    top_k: usize,
    latent: usize,
    inter: usize,
    shared_inter: usize,
}

/// Geodesics and MoE of Olala on Metal.
pub(super) struct OlalaMoeMetal {
    executor: Arc<MetalExecutor>,
    kernels: Kernels,
    dims: Dims,
    scale: f32,
    layers: Vec<Layer>,
    plan_words: Option<usize>,
    /// Maximum rows per pass.
    rows: usize,
    fast: OlalaFast,
    projections: super::ProjectionMode,
    /// Measurement: only step `k` of [`Self::encode`] is encoded (geodesic,
    /// router, down, expert input and output, up, shared expert,
    /// final geodesic, from 0 to 7, or the four fused stages).
    #[cfg(test)]
    pub(super) only: std::cell::Cell<Option<u32>>,
    /// Replay the former default for the digest and segment profile.
    #[cfg(test)]
    pub(super) force_grouped_prefill: bool,
    /// Record completed encodes separately for gather and scatter.
    #[cfg(test)]
    encoded_products: std::cell::Cell<[Option<ExpertDispatch>; 2]>,
    /// Count both NAX products to catch silent fallbacks in the KL probe.
    #[cfg(test)]
    pub(super) grouped_products: std::cell::Cell<usize>,
    #[cfg(test)]
    pub(super) grouped_precise: std::cell::Cell<usize>,
    /// Count full bf16 passes separately from short prefixes and tails.
    #[cfg(test)]
    pub(super) direct_256: std::cell::Cell<usize>,
    #[cfg(test)]
    pub(super) grouped_seq_1024: std::cell::Cell<usize>,
    /// Full fused tails encoded, excluding isolated stage replays.
    #[cfg(test)]
    pub(super) fused_tails: std::cell::Cell<usize>,
    #[cfg(test)]
    route_capture: Option<RouteCapture>,
}

/// Per layer, all IDs followed by all weights and margins, in token order
/// independent of the chunk boundaries. Only allocated by diagnostic tests.
#[cfg(test)]
struct RouteCapture {
    bits: Buffer,
    tokens: usize,
    position: std::cell::Cell<usize>,
}

fn experts_buffers(executor: &MetalExecutor, w_in: &[f32], w_out: &[f32]) -> Experts {
    match (exact_bf16(w_in), exact_bf16(w_out)) {
        (Some(a), Some(b)) => Experts {
            w_in: upload(executor, &a),
            w_out: upload(executor, &b),
            bf16: true,
            affine: None,
        },
        _ => Experts {
            w_in: upload(executor, w_in),
            w_out: upload(executor, w_out),
            bf16: false,
            affine: None,
        },
    }
}

fn affine_experts(executor: &MetalExecutor, w_in: &OlalaAffine, w_out: &OlalaAffine) -> Experts {
    Experts {
        w_in: upload(executor, &w_in.packed),
        w_out: upload(executor, &w_out.packed),
        bf16: false,
        affine: Some(AffineScales {
            in_bits: w_in.bits,
            out_bits: w_out.bits,
            in_scales: upload(executor, &w_in.scales),
            in_biases: upload(executor, &w_in.biases),
            out_scales: upload(executor, &w_out.scales),
            out_biases: upload(executor, &w_out.biases),
        }),
    }
}

impl Dims {
    fn new(c: &OlalaConfig) -> Result<Self> {
        if c.hidden > 2048 || c.experts > 1024 || c.top_k == 0 || c.top_k > 64 {
            return Err(InferError::Config(format!(
                "olala Metal: hidden {}, experts {}, top_k {} unsupported",
                c.hidden, c.experts, c.top_k
            )));
        }
        Ok(Self {
            hidden: c.hidden,
            experts: c.experts,
            top_k: c.top_k,
            latent: c.routed_dim,
            inter: c.routed_inter,
            shared_inter: c.shared_inter,
        })
    }

    fn expert_shape(self, rows: usize) -> Result<ExpertShape> {
        ExpertShape::new(rows, [self.experts, self.top_k, self.latent, self.inter])
    }

    fn expert_policy(self, rows: usize, bf16: bool, fast: OlalaFast) -> ExpertPolicy {
        ExpertPolicy {
            bf16,
            nax: fast.grouped_experts.is_some(),
            simd: RowPlan::new(fast, rows).simd_experts,
            reorganize: fast.reorg,
        }
    }

    fn moe(self, rows: usize) -> [u32; 4] {
        [
            self.latent as u32,
            self.inter as u32,
            self.top_k as u32,
            rows as u32,
        ]
    }

    /// Sequential tiles and NAX take `[K, N, top_k, 0]`. The slot and
    /// grouped SIMD kernels always take `[latent, inter, top_k, rows]`,
    /// including on the way back from inter to latent.
    fn product_dims(self, path: ExpertDispatch, rows: usize, gather: bool) -> [u32; 4] {
        match path {
            ExpertDispatch::GroupedSeq | ExpertDispatch::GroupedNax => {
                let mut dims = self.moe(0);
                if !gather {
                    dims.swap(0, 1);
                }
                dims
            }
            _ => self.moe(rows),
        }
    }

    /// Each active expert contributes at most 15 unused lanes in its
    /// last tile. No expert can contribute more tiles than live slots.
    fn max_tiles(self, rows: usize) -> usize {
        let slots = rows * self.top_k;
        slots.min((slots + self.experts * (MOE_COOP_TILE_M - 1)) / MOE_COOP_TILE_M)
    }

    /// The grouping kernel can emit a tile plan even without NAX products.
    /// Reserve its requested layout before selecting the executable variant.
    fn grouped_plan(
        self,
        rows: usize,
        requested: Option<TiledPrecision>,
        available: impl FnOnce(TiledPrecision) -> bool,
    ) -> (Option<usize>, Option<TiledPrecision>) {
        let words = requested.map(|_| 1 + 3 * self.max_tiles(rows));
        (words, requested.filter(|&p| available(p)))
    }

    fn expert_dispatch(self, rows: usize, bf16: bool, fast: OlalaFast) -> ExpertDispatch {
        // The two products swap N and K. Both must cover whole 32-column
        // tiles, which also satisfies the 16-wide K step. The kernel uses
        // 32-bit activation indices and 64-bit stacked weight offsets.
        if fast.grouped_experts.is_some()
            && rows > 1
            && bf16
            && [self.latent, self.inter].into_iter().all(|n| {
                n > 0 && n.is_multiple_of(32) && n <= u32::MAX as usize / (rows * self.top_k)
            })
        {
            return ExpertDispatch::GroupedNax;
        }
        if RowPlan::new(fast, rows).simd_experts {
            return if rows > 1 && self.latent <= 512 && self.inter <= 1024 {
                ExpertDispatch::GroupedSimd
            } else {
                ExpertDispatch::Direct
            };
        }
        if !fast.reorg {
            return ExpertDispatch::Direct;
        }
        if rows == 1 {
            // Decode needs the parallelism of one output product per rank.
            return ExpertDispatch::Parts;
        }
        // olala_expert_grouped_seq stages 128 x 32 weights and pays two
        // barriers per K tile for up to eight slots. Below one full tile
        // per expert on average, skip grouping, staging and the separate
        // combine for bf16. With six slots per row and 256 experts, E
        // averages six slots per expert at 256 rows (Direct) and 24 at
        // 1024 (GroupedSeq). The 1024-row E cost is unmeasured because
        // Xp is the bf16 default and selects GroupedNax above.
        // This is a shape estimate, with no router readback. Both paths
        // accumulate in increasing K, then in ascending expert order.
        const SLOTS_PER_TILE: usize = 8;
        if bf16 && rows * self.top_k < SLOTS_PER_TILE * self.experts {
            ExpertDispatch::Direct
        } else {
            ExpertDispatch::GroupedSeq
        }
    }
}

/// Affine expert kernels for `bits`, `None` without quantization. They
/// mirror the exact-order kernels picked by the reorganized default, so a
/// quantized session needs `reorg` without SIMD expert products.
fn quant_kernels(
    executor: &MetalExecutor,
    quantized: bool,
    fast: OlalaFast,
) -> Result<Option<[QuantKernels; 2]>> {
    if !quantized {
        return Ok(None);
    }
    if !fast.affine_kernels() {
        return Err(InferError::Config(
            "olala: packed experts require `reorg` without `reductions` or `experts`".into(),
        ));
    }
    let grouped = crate::runtime_flags::shared_ops().expert_compile;
    #[cfg(test)]
    if grouped {
        crate::metal_backend::ops::shadow::visit("expert_compile");
    }
    let [in4, parts4, gather4, scatter4, in8, parts8, gather8, scatter8] =
        crate::metal_backend::compile_batches(
            [
                "olala_expert_in_q4",
                "olala_expert_out_parts_q4",
                "olala_expert_in_seq_q4",
                "olala_expert_out_seq_q4",
                "olala_expert_in_q8",
                "olala_expert_out_parts_q8",
                "olala_expert_in_seq_q8",
                "olala_expert_out_seq_q8",
            ],
            &[4, 4],
            grouped,
            |names| super::compile_kernels(executor.device(), quant::SOURCE, names, false),
        )?;
    let kernels = |expert_in, expert_out_parts, expert_in_seq, expert_out_seq| QuantKernels {
        expert_in,
        expert_out_parts,
        expert_in_seq,
        expert_out_seq,
    };
    Ok(Some([
        kernels(in4, parts4, gather4, scatter4),
        kernels(in8, parts8, gather8, scatter8),
    ]))
}

#[cfg(test)]
pub(super) fn packed_pipelines(executor: &MetalExecutor) -> Result<[[ComputePipelineState; 4]; 2]> {
    Ok(quant_kernels(executor, true, OlalaFast::BASELINE)?
        .ok_or_else(|| InferError::Metal("packed pipelines missing".into()))?
        .map(|q| {
            [
                q.expert_in,
                q.expert_out_parts,
                q.expert_in_seq,
                q.expert_out_seq,
            ]
        }))
}

impl OlalaMoeMetal {
    /// Loads the geodesics and MoE of all layers of `reference`,
    /// intermediates sized for `rows` tokens per pass.
    ///
    /// # Errors
    ///
    /// Returns an error on a config, read or Metal compilation failure.
    pub(super) fn new(
        executor: Arc<MetalExecutor>,
        reference: &OlalaReference,
        rows: usize,
        fast: OlalaFast,
    ) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let dims = Dims::new(c)?;
        dims.expert_shape(rows)?;
        let kernels = Kernels::new(&executor, fast, ckpt.quant_bits().is_some())?;
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for index in 0..c.layer_kinds.len() {
            let l = format!("model.layers.{index}.");
            let m = format!("{l}mlp.");
            let mat = |n: &str| ckpt.matrix(&format!("{m}{n}.weight"));
            let s = |n: &str| ckpt.scalar(&format!("{l}{n}"));
            let dense = |rows: usize, cols: usize, n: &str| {
                let name = format!("{m}{n}.weight");
                weights(
                    &executor,
                    rows,
                    cols,
                    mat(n)?.data(),
                    fast.weights,
                    ckpt.affine(&name)?.as_deref(),
                )
            };
            let (in_name, out_name) = (
                format!("{m}experts.experts.weight"),
                format!("{m}experts.output_experts.weight"),
            );
            let affine = match (
                &kernels.quant,
                ckpt.affine(&in_name)?,
                ckpt.affine(&out_name)?,
            ) {
                (Some(_), Some(a), Some(b)) => Some((a, b)),
                _ => None,
            };
            let experts = match affine {
                Some((a, b)) => affine_experts(&executor, &a, &b),
                None => {
                    experts_buffers(&executor, &ckpt.floats(&in_name)?, &ckpt.floats(&out_name)?)
                }
            };
            layers.push(Layer {
                gate: upload(&executor, mat("moe_gate")?.data()),
                expert_bias: upload(&executor, &ckpt.floats(&format!("{m}expert_bias"))?),
                down: dense(dims.latent, dims.hidden, "down_proj")?,
                up: dense(dims.hidden, dims.latent, "up_proj")?,
                fc_1: dense(dims.shared_inter, dims.hidden, "shared_experts.fc_1")?,
                fc_2: dense(dims.hidden, dims.shared_inter, "shared_experts.fc_2")?,
                experts,
                geo: [
                    (s("geodesic_mixer.scale")?, s("geodesic_mixer.bias")?),
                    (s("geodesic_mlp.scale")?, s("geodesic_mlp.bias")?),
                ],
            });
        }
        Ok(Self::from_layers(
            executor,
            kernels,
            dims,
            c.routed_scale,
            layers,
            rows,
            fast,
        ))
    }

    fn from_layers(
        executor: Arc<MetalExecutor>,
        kernels: Kernels,
        dims: Dims,
        scale: f32,
        layers: Vec<Layer>,
        rows: usize,
        mut fast: OlalaFast,
    ) -> Self {
        let (plan_words, grouped) = dims.grouped_plan(rows, fast.grouped_experts, |p| {
            executor.grouped_relu2_pipelines(p).is_some()
        });
        // A missing grouped pipeline must not turn a single-lever run into
        // the exact projection profile.
        let projections = fast.projection_mode();
        fast.grouped_experts = grouped;
        Self {
            executor,
            kernels,
            dims,
            scale,
            layers,
            plan_words,
            rows,
            fast,
            projections,
            #[cfg(test)]
            only: std::cell::Cell::new(None),
            #[cfg(test)]
            force_grouped_prefill: false,
            #[cfg(test)]
            encoded_products: std::cell::Cell::new([None; 2]),
            #[cfg(test)]
            grouped_products: std::cell::Cell::new(0),
            #[cfg(test)]
            grouped_precise: std::cell::Cell::new(0),
            #[cfg(test)]
            direct_256: std::cell::Cell::new(0),
            #[cfg(test)]
            grouped_seq_1024: std::cell::Cell::new(0),
            #[cfg(test)]
            fused_tails: std::cell::Cell::new(0),
            #[cfg(test)]
            route_capture: None,
        }
    }

    pub(super) fn scratch(&self, pool: &mut ScratchPool) -> Result<Scratch> {
        let d = self.dims;
        let mut lease = |label, rows, width| {
            pool.lease::<u32>(
                self.executor.device(),
                label,
                MTLResourceOptions::StorageModeShared,
                [rows, width],
            )
        };
        let [routed_rows, shared_rows] = d.activation_rows(self.rows, self.kernels.fused.is_some());
        let h = lease("moe.h", routed_rows, d.top_k * d.inter)?;
        let shared_h = lease("moe.shared_h", shared_rows, d.shared_inter)?;
        let mut buffer = |label, width| lease(label, self.rows, width);
        Ok(Scratch {
            mid: buffer("moe.mid", d.hidden)?,
            latent: buffer("moe.latent", d.latent)?,
            ids: buffer("moe.ids", d.top_k)?,
            weights: buffer("moe.weights", d.top_k + 1)?,
            h,
            routed_latent: buffer("moe.routed_latent", d.latent)?,
            routed: buffer("moe.routed", d.hidden)?,
            shared_h,
            shared: buffer("moe.shared", d.hidden)?,
            trace: buffer("moe.trace", 2 * d.experts)?,
            slots: buffer("moe.slots", d.top_k)?,
            partial: buffer("moe.partial", d.top_k * d.latent)?,
            offsets: pool.lease::<u32>(
                self.executor.device(),
                "moe.offsets",
                MTLResourceOptions::StorageModeShared,
                [1, d.experts + 1],
            )?,
            tile_plan: self
                .plan_words
                .map(|words| {
                    pool.lease::<u32>(
                        self.executor.device(),
                        "moe.tile_plan",
                        MTLResourceOptions::StorageModeShared,
                        [1, words],
                    )
                })
                .transpose()?,
        })
    }

    #[cfg(test)]
    pub(super) fn capture_routes(&mut self, tokens: usize) {
        let words = self.layers.len() * tokens * (2 * self.dims.top_k + 1);
        self.route_capture = Some(RouteCapture {
            bits: upload(&self.executor, &vec![0.0_f32; words]),
            tokens,
            position: std::cell::Cell::new(0),
        });
    }

    #[cfg(test)]
    pub(super) fn take_routes(&mut self) -> Result<Vec<u32>> {
        let capture = self
            .route_capture
            .take()
            .expect("invariant: capture active");
        assert_eq!(capture.position.get(), capture.tokens);
        crate::metal_backend::read_u32_buffer(&capture.bits, capture.bits.length() as usize / 4)
    }

    #[cfg(test)]
    fn record_routes(
        &self,
        scratch: &Scratch,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        rows: usize,
        capture: &RouteCapture,
    ) -> Result<()> {
        let k = self.dims.top_k;
        let pos = capture.position.get();
        assert!(pos + rows <= capture.tokens);
        let base = layer * capture.tokens * (2 * k + 1);
        // Copy raw halves so even small integer IDs never pass through f32.
        for (src, offset, width) in [
            (&scratch.ids, base, k),
            (&scratch.weights, base + capture.tokens * k, k + 1),
        ] {
            self.executor.encode_copy_u16_with_offsets(
                encoder,
                src,
                0,
                &capture.bits,
                ((offset + pos * width) * 4) as u64,
                rows * width * 2,
            )?;
        }
        if layer + 1 == self.layers.len() {
            capture.position.set(pos + rows);
        }
        Ok(())
    }

    /// Chosen experts (ascending indices) and router margin of the last
    /// encoded block, to be read after the command buffer has run.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer is unreadable.
    #[cfg(test)]
    pub(super) fn route(&self, scratch: &Scratch) -> Result<(Vec<usize>, f32)> {
        let k = self.dims.top_k;
        // The u32 indices read back as f32 keep their bits.
        let ids = read_f32_buffer(&scratch.ids, k)?;
        let weights = read_f32_buffer(&scratch.weights, k + 1)?;
        Ok((
            ids.iter().map(|v| v.to_bits() as usize).collect(),
            weights[k],
        ))
    }

    /// Router input (output of the first geodesic), logits and σ of the
    /// last encoded block, to diagnose a routing flip.
    #[cfg(test)]
    pub(super) fn router_trace(&self, scratch: &Scratch) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let e = self.dims.experts;
        let mut trace = read_f32_buffer(&scratch.trace, 2 * e)?;
        let sigma = trace.split_off(e);
        Ok((
            read_f32_buffer(&scratch.mid, self.dims.hidden)?,
            trace,
            sigma,
        ))
    }

    /// Encodes the normalized embeddings of tokens `ids` (at most
    /// [`super::MAX_ROWS`], passed as `set_bytes`) from `table` (bf16
    /// `[vocab, hidden]`) into `out` `[ids.len(), hidden]`.
    pub(super) fn encode_embed(
        &self,
        encoder: &ComputeCommandEncoderRef,
        table: &Buffer,
        ids: &[u32],
        out: &Buffer,
    ) {
        encoder.set_compute_pipeline_state(&self.kernels.embed);
        bind(encoder, &[table, out]);
        encoder.set_bytes(2, std::mem::size_of_val(ids) as u64, ids.as_ptr().cast());
        set_value(encoder, 3, &(self.dims.hidden as u32));
        dispatch(encoder, (ids.len(), 1), 256);
    }

    fn encode_geodesic(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: [&Buffer; 4],
        add: bool,
        (scale, bias): (f32, f32),
        layer: usize,
        rows: usize,
    ) {
        encoder.set_compute_pipeline_state(&self.kernels.for_rows(rows).geodesic);
        bind(encoder, &buffers);
        set_value(encoder, 4, &[self.dims.hidden as u32, u32::from(add)]);
        set_value(
            encoder,
            5,
            &[scale, bias, (layer + 1) as f32, std::f32::consts::FRAC_PI_4],
        );
        dispatch(encoder, (rows, 1), 256);
    }

    /// Encodes the end of block `layer` over `rows` tokens: input `x` and output
    /// `y` of the mixer (`[rows, hidden]` f32) → output residual `out`.
    /// The optional NAX projections leave routing and routed expert dispatch
    /// under their own levers.
    ///
    /// # Errors
    ///
    /// Returns an error if `layer` does not exist, if `rows` exceeds the
    /// capacity or on a matmul encoding failure.
    pub(super) fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        [x, y, out]: [&Buffer; 3],
        s: &Scratch,
        pass: Pass,
    ) -> Result<()> {
        let rows = pass.rows();
        let d = self.dims;
        let linear = Projections::new(&self.executor, rows, self.rows, self.projections)?;
        let w = self
            .layers
            .get(layer)
            .ok_or_else(|| InferError::Config(format!("olala Metal: layer {layer} missing")))?;
        if let Some(plan) = self.fused_plan(pass, w) {
            #[cfg(test)]
            super::witness_paths::record("moe.fused", rows, d.inter, d.latent);
            return self.encode_fused(encoder, layer, plan, [x, y, out], s);
        }
        if self.step(0) {
            self.encode_geodesic(encoder, [x, y, y, &s.mid], false, w.geo[0], layer, rows);
        }
        if self.step(1) {
            self.encode_router(s, encoder, w, rows);
            #[cfg(test)]
            crate::metal_backend::ops::shadow::save(
                &self.executor,
                encoder,
                &[
                    ("MoE.ids", &s.ids, rows * d.top_k),
                    ("MoE.weights", &s.weights, rows * (d.top_k + 1)),
                ],
            )?;
            #[cfg(test)]
            if let Some(capture) = &self.route_capture {
                self.record_routes(s, encoder, layer, rows, capture)?;
            }
        }
        if self.step(2) {
            linear.encode(encoder, &s.mid, d.hidden, &w.down, &s.latent)?;
        }
        self.encode_experts(s, encoder, &w.experts, rows)?;
        if self.step(5) {
            linear.encode(encoder, &s.routed_latent, d.latent, &w.up, &s.routed)?;
        }
        if self.step(6) {
            self.encode_shared(encoder, &linear, s, w)?;
        }
        if self.step(7) {
            self.encode_geodesic(
                encoder,
                [&s.mid, &s.shared, &s.routed, out],
                true,
                w.geo[1],
                layer,
                rows,
            );
        }
        Ok(())
    }

    fn encode_shared(
        &self,
        encoder: &ComputeCommandEncoderRef,
        linear: &Projections<'_>,
        s: &Scratch,
        w: &Layer,
    ) -> Result<()> {
        let d = self.dims;
        let len = linear.rows * d.shared_inter;
        linear.encode(encoder, &s.mid, d.hidden, &w.fc_1, &s.shared_h)?;
        encoder.set_compute_pipeline_state(&self.kernels.relu2);
        bind(encoder, &[&s.shared_h]);
        set_value(encoder, 1, &(len as u32));
        dispatch(encoder, (len.div_ceil(256), 1), 256);
        linear.encode(encoder, &s.shared_h, d.shared_inter, &w.fc_2, &s.shared)
    }

    /// Router: chosen experts `ids`, weights and margin `weights`, logits and σ
    /// in `trace` (fast, exact reorganized or exact).
    fn encode_router(
        &self,
        s: &Scratch,
        encoder: &ComputeCommandEncoderRef,
        w: &Layer,
        rows: usize,
    ) {
        let d = self.dims;
        let dims = [d.hidden as u32, d.experts as u32, d.top_k as u32];
        let kernels = self.kernels.for_rows(rows);
        encoder.set_compute_pipeline_state(&kernels.router);
        if kernels.plan.router == Router::Exact {
            bind(
                encoder,
                &[&s.mid, &w.gate, &w.expert_bias, &s.ids, &s.weights],
            );
            set_value(encoder, 5, &dims);
            set_value(encoder, 6, &self.scale);
            encoder.set_buffer(7, Some(&s.trace), 0);
            dispatch(encoder, (rows, 1), 256);
            return;
        }
        bind(encoder, &[&s.mid, &w.gate, &s.trace]);
        set_value(encoder, 3, &dims);
        if kernels.plan.router == Router::Sequential {
            dispatch(encoder, (rows, d.experts.div_ceil(64)), 64);
        } else {
            dispatch(encoder, (rows, d.experts.div_ceil(8)), 256);
        }
        encoder.set_compute_pipeline_state(&self.kernels.router_select);
        bind(encoder, &[&s.trace, &w.expert_bias, &s.ids, &s.weights]);
        set_value(encoder, 4, &dims);
        set_value(encoder, 5, &self.scale);
        dispatch(encoder, (rows, 1), 32);
    }

    fn encode_experts(
        &self,
        s: &Scratch,
        encoder: &ComputeCommandEncoderRef,
        w: &Experts,
        rows: usize,
    ) -> Result<()> {
        let d = self.dims;
        let shape = d.expert_shape(rows)?;
        let path = if crate::runtime_flags::shared_ops().moe_plan {
            let path = shape.select(d.expert_policy(rows, w.bf16, self.fast));
            if path == ExpertDispatch::GroupedNax
                && self
                    .plan_words
                    .is_none_or(|words| words < 1 + 3 * shape.max_tiles())
            {
                return Err(InferError::Shape(
                    "expert tile plan exceeds capacity".into(),
                ));
            }
            path
        } else {
            d.expert_dispatch(rows, w.bf16, self.fast)
        };
        #[cfg(test)]
        let path = if self.force_grouped_prefill && rows > 1 {
            ExpertDispatch::GroupedSeq
        } else {
            path
        };
        // NOTE: Both encoders target the same uint bounds. Reject invalid
        // flattened ranges before grouping or writing either product.
        shape.validate_dispatch(path)?;
        #[cfg(test)]
        super::witness_paths::record(
            &format!("moe.{path:?}.{:?}", self.kernels.for_rows(rows).plan),
            rows,
            d.inter,
            d.latent,
        );
        if self.step(3) {
            if path.grouped() {
                self.encode_group(s, encoder, rows, path);
            }
            self.encode_product(s, encoder, w, rows, path, true)?;
            #[cfg(test)]
            if path != ExpertDispatch::GroupedNax {
                // NOTE: Only the slot-major paths expose a dense H prefix.
                crate::metal_backend::ops::shadow::save(
                    &self.executor,
                    encoder,
                    &[("MoE.h", &s.h, rows * d.top_k * d.inter)],
                )?;
            }
        }
        if !self.step(4) {
            return Ok(());
        }
        if path != ExpertDispatch::Direct {
            self.encode_product(s, encoder, w, rows, path, false)?;
            #[cfg(test)]
            crate::metal_backend::ops::shadow::save(
                &self.executor,
                encoder,
                &[("MoE.partial", &s.partial, rows * d.top_k * d.latent)],
            )?;
        }
        #[cfg(test)]
        if w.bf16 {
            if rows == 256 && path == ExpertDispatch::Direct {
                self.direct_256.set(self.direct_256.get() + 1);
            }
            if rows == 1024 && path == ExpertDispatch::GroupedSeq {
                self.grouped_seq_1024.set(self.grouped_seq_1024.get() + 1);
            }
        }
        self.encode_sum(s, encoder, w, rows, path)?;
        #[cfg(test)]
        crate::metal_backend::ops::shadow::save(
            &self.executor,
            encoder,
            &[("MoE.sum", &s.routed_latent, rows * d.latent)],
        )?;
        Ok(())
    }

    fn encode_sum(
        &self,
        s: &Scratch,
        encoder: &ComputeCommandEncoderRef,
        w: &Experts,
        rows: usize,
        path: ExpertDispatch,
    ) -> Result<()> {
        let d = self.dims;
        let shared = crate::runtime_flags::shared_ops().moe_combine;
        if path == ExpertDispatch::Direct {
            let kernels = self.kernels.for_rows(rows);
            let pipeline = &kernels.expert_out[usize::from(w.bf16)];
            if shared {
                return d.expert_shape(rows)?.combine(
                    encoder,
                    pipeline,
                    [&s.h, &s.weights, &s.routed_latent],
                    Combination::Folded {
                        weights: &w.w_out,
                        ids: &s.ids,
                        simd: kernels.plan.simd_experts,
                    },
                );
            }
            let per_group = if kernels.plan.simd_experts { 8 } else { 256 };
            encoder.set_compute_pipeline_state(pipeline);
            bind(
                encoder,
                &[&s.h, &w.w_out, &s.ids, &s.weights, &s.routed_latent],
            );
            set_value(encoder, 5, &d.moe(rows));
            dispatch(encoder, ((rows * d.latent).div_ceil(per_group), 1), 256);
        } else if shared {
            return d.expert_shape(rows)?.combine(
                encoder,
                &self.kernels.combine,
                [&s.partial, &s.weights, &s.routed_latent],
                Combination::Ordered,
            );
        } else {
            encoder.set_compute_pipeline_state(&self.kernels.combine);
            bind(encoder, &[&s.partial, &s.weights, &s.routed_latent]);
            set_value(encoder, 3, &d.moe(rows));
            dispatch(encoder, ((rows * d.latent).div_ceil(256), 1), 256);
        }
        Ok(())
    }

    /// The two products swap K and N. The first gathers `[rows, latent]`
    /// into `[rows·top_k, inter]`, the second restores slot order in f32
    /// `[rows·top_k, latent]`. NAX keeps H in compact expert-major order.
    fn encode_product(
        &self,
        s: &Scratch,
        encoder: &ComputeCommandEncoderRef,
        w: &Experts,
        rows: usize,
        path: ExpertDispatch,
        gather: bool,
    ) -> Result<()> {
        self.dispatch_product(s, encoder, w, rows, path, gather)?;
        #[cfg(test)]
        {
            let mut products = self.encoded_products.get();
            products[usize::from(!gather)] = Some(path);
            self.encoded_products.set(products);
            if path == ExpertDispatch::GroupedNax {
                self.grouped_products.set(self.grouped_products.get() + 1);
                if self.fast.grouped_experts == Some(TiledPrecision::Precise) {
                    self.grouped_precise.set(self.grouped_precise.get() + 1);
                }
            }
            if let (Some(_), Some(a)) = (&self.kernels.quant, &w.affine) {
                let (stage, bits, n, k) = if gather {
                    ("gather", a.in_bits, self.dims.inter, self.dims.latent)
                } else {
                    ("scatter", a.out_bits, self.dims.latent, self.dims.inter)
                };
                super::witness_paths::record(&format!("u{bits}.{stage}.{path:?}"), rows, n, k);
            }
        }
        Ok(())
    }

    fn dispatch_product(
        &self,
        s: &Scratch,
        encoder: &ComputeCommandEncoderRef,
        w: &Experts,
        rows: usize,
        path: ExpertDispatch,
        gather: bool,
    ) -> Result<()> {
        use ExpertDispatch::{Direct, GroupedNax, GroupedSeq, GroupedSimd, Parts};

        let d = self.dims;
        let kernels = &self.kernels;
        let variant = usize::from(w.bf16);
        let (x, weight, y, n) = if gather {
            (&s.latent, &w.w_in, &s.h, d.inter)
        } else {
            (&s.h, &w.w_out, &s.partial, d.latent)
        };
        // Packed experts use the same activation layout and grid as the
        // sequential dense kernels. Only their trailing bindings differ.
        let affine = kernels
            .quant
            .as_ref()
            .zip(w.affine.as_ref())
            .map(|(qs, a)| {
                let (bits, scales, biases) = if gather {
                    (a.in_bits, &a.in_scales, &a.in_biases)
                } else {
                    (a.out_bits, &a.out_scales, &a.out_biases)
                };
                (&qs[usize::from(bits == 8)], scales, biases)
            });
        // Only Parts and GroupedSeq have kernels that unpack affine codes
        // and consume the trailing scale and bias buffers.
        debug_assert!(affine.is_none() || matches!(path, Parts | GroupedSeq));
        let pipeline = match path {
            GroupedNax => {
                let precision = self
                    .fast
                    .grouped_experts
                    .expect("invariant: grouped NAX dispatch has a precision");
                let [relu2, scatter] = self.executor.grouped_relu2_pipelines(precision).expect(
                    "invariant: from_layers disables grouped experts without both pipelines",
                );
                if gather {
                    relu2
                } else {
                    scatter
                }
            }
            GroupedSeq => match (affine, gather) {
                (Some((q, ..)), true) => &q.expert_in_seq,
                (Some((q, ..)), false) => &q.expert_out_seq,
                (None, true) => &kernels.expert_in_seq[variant],
                (None, false) => &kernels.expert_out_seq[variant],
            },
            GroupedSimd => {
                if gather {
                    &kernels.expert_in_grouped[variant]
                } else {
                    &kernels.expert_out_grouped[variant]
                }
            }
            Direct | Parts => {
                let row = kernels.for_rows(rows);
                match (affine, gather) {
                    (Some((q, ..)), true) => &q.expert_in,
                    (Some((q, ..)), false) => &q.expert_out_parts,
                    (None, true) => &row.expert_in[variant],
                    (None, false) => &kernels.expert_out_parts[variant],
                }
            }
        };
        if crate::runtime_flags::shared_ops().moe_products {
            let slots = if path.grouped() {
                SlotMap::Grouped {
                    index: s.group_index(path),
                    slots: &s.slots,
                }
            } else {
                SlotMap::Ids(&s.ids)
            };
            let product = Product {
                path,
                gather,
                slots,
                simd: kernels.for_rows(rows).plan.simd_experts,
                affine: affine.map(|(_, scales, biases)| [scales.as_ref(), biases.as_ref()]),
            };
            return d
                .expert_shape(rows)?
                .product(encoder, pipeline, [x, weight, y], product);
        }
        let (groups, threads) = match path {
            GroupedNax => ((n / 32, d.max_tiles(rows)), 32),
            GroupedSeq => ((d.experts, n.div_ceil(128)), 128),
            GroupedSimd => ((d.experts, n.div_ceil(8)), 256),
            Direct | Parts => {
                let per_group = if gather && kernels.for_rows(rows).plan.simd_experts {
                    8
                } else {
                    256
                };
                (((rows * d.top_k * n).div_ceil(per_group), 1), 256)
            }
        };
        encoder.set_compute_pipeline_state(pipeline);
        let at = if path.grouped() {
            bind(encoder, &[x, weight, s.group_index(path), &s.slots, y]);
            5
        } else {
            bind(encoder, &[x, weight, &s.ids, y]);
            4
        };
        set_value(encoder, at, &d.product_dims(path, rows, gather));
        if let Some((_, scales, biases)) = affine {
            encoder.set_buffer(at + 1, Some(scales), 0);
            encoder.set_buffer(at + 2, Some(biases), 0);
        }
        dispatch(encoder, groups, threads);
        Ok(())
    }

    /// (row, rank) pairs grouped by expert with offsets or a tile plan.
    fn encode_group(
        &self,
        s: &Scratch,
        encoder: &ComputeCommandEncoderRef,
        rows: usize,
        path: ExpertDispatch,
    ) {
        let d = self.dims;
        encoder.set_compute_pipeline_state(&self.kernels.group);
        bind(encoder, &[&s.ids, s.group_index(path), &s.slots]);
        let bm = if path == ExpertDispatch::GroupedNax {
            MOE_COOP_TILE_M
        } else {
            0
        };
        set_value(
            encoder,
            3,
            &[d.experts as u32, (rows * d.top_k) as u32, bm as u32, 0],
        );
        dispatch(encoder, (1, 1), 256);
    }

    /// True if step `k` of [`Self::encode`] is encoded: always, except
    /// in per-step measurement (`only` field of the tests).
    fn step(&self, k: u32) -> bool {
        #[cfg(test)]
        if let Some(only) = self.only.get() {
            return only == k;
        }
        let _ = k;
        true
    }
}

#[cfg(test)]
mod tests;
