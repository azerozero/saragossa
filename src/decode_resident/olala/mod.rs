//! Decode Metal des couches V d'Olala (attention TPA différentielle).
//!
//! Un token par command buffer et par couche : une projection fusionnée
//! (`c_q`, `W_A`/`W_B` de K et V, `shift_proj`, `lambda_proj`, `gate_proj`),
//! normes et token shift, attention à softcap sur un anneau KV bf16 de `W + 1`
//! lignes (fenêtre glissante `[pos − W, pos]`, sans borne de longueur), combinaison
//! différentielle et gate, puis `mixer_proj`. Chaque kernel transcrit l'ordre
//! des opérations f32 de la référence CPU (`src/olala_ref/attention.rs`) :
//! sommes séquentielles, contraction FMA coupée, arrondis bf16 de `q`/`k`/`v`
//! et de la sortie d'attention aux mêmes endroits.
//!
//! Les couches M (Mamba-3 MIMO) passent par [`mamba::OlalaMambaMetal`], les
//! géodésiques et le MoE par [`moe::OlalaMoeMetal`] ;
//! [`block::OlalaBlocksMetal`] enchaîne mélangeur et fin de bloc sur GPU sans
//! relecture intermédiaire ; [`session::OlalaSession`] y ajoute embeddings,
//! lm_head et sampling dans le même command buffer.

mod block;
mod mamba;
mod moe;
mod session;
#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod tests;

pub(crate) use session::{OlalaSampling, OlalaSession, OlalaStateMode};

#[cfg(test)]
use block::OlalaBlocksMetal;
#[cfg(test)]
use mamba::OlalaMambaMetal;

use metal::{
    Buffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions,
    MTLSize,
};

use super::kernels::compile_kernels;
use crate::metal_backend::{
    commit_and_wait, post_dispatch_barrier, read_f32_buffer, EncoderEndGuard, MetalExecutor,
    MetalLinearWeightBuffers,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::{OlalaConfig, OlalaLayerKind};
use crate::{InferError, Result, Tensor};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Arrondi au plus proche pair vers bf16 (`bf16_round` de la référence).
static inline float bf16r(float v) {
    uint b = as_type<uint>(v);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(b);
}

// q : un threadgroup de `d` threads par tête. Norme RMS à gain `1 + w`
// (somme séquentielle), échelle `scaler[h]·ln(min(pos+1, W))`, arrondi bf16.
kernel void olala_q_prep(
    device const float* proj [[buffer(0)]],
    device const float* gain [[buffer(1)]],
    device const float* scaler [[buffer(2)]],
    device float* q [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant float2& eps_log_pos [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint h [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    threadgroup float inv;
    if (tid == 0u) {
        float ss = 0.0f;
        for (uint c = 0u; c < d; ++c) {
            const float v = proj[h * d + c];
            ss += v * v;
        }
        inv = 1.0f / sqrt(ss / float(d) + eps_log_pos.x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = h * d + tid;
    const float s = scaler[h] * eps_log_pos.y;
    q[i] = bf16r(((proj[i] * inv) * (1.0f + gain[tid])) * s);
}

// K (tg.y = 0) et V (tg.y = 1) d'une tête KV `tg.x`, `d` threads :
// `(A·B)/R`, token shift `α·brut_{t-1} + (1-α)·brut_t` (absent à la position
// 0), brut courant rangé dans `prev`, norme RMS `1 + w` de K, arrondi bf16
// écrit dans la ligne `slot` de l'anneau KV.
kernel void olala_kv_prep(
    device const float* proj [[buffer(0)]],
    device const float* k_norm [[buffer(1)]],
    device float* prev [[buffer(2)]],
    device bfloat* keys [[buffer(3)]],
    device bfloat* values [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& tpa [[buffer(6)]],
    constant uint2& shift [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint& slot [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint kv = dims.x;
    const uint rank = dims.y;
    const uint d = dims.z;
    const uint j = tg.x;
    const bool is_v = tg.y == 1u;
    const uint a_off = is_v ? tpa.z : tpa.x;
    const uint b_off = is_v ? tpa.w : tpa.y;
    float raw = 0.0f;
    for (uint r = 0u; r < rank; ++r) {
        raw += proj[a_off + j * rank + r] * proj[b_off + r * d + tid];
    }
    raw /= float(rank);
    const uint cell = (is_v ? kv * d : 0u) + j * d + tid;
    float value = raw;
    if (dims.w != 0u) {
        const float al = 1.0f / (1.0f + exp(-proj[(is_v ? shift.y : shift.x) + j]));
        value = al * prev[cell] + (1.0f - al) * raw;
    }
    prev[cell] = raw;
    const ulong row_off = ulong(slot) * kv * d + j * d + tid;
    if (is_v) {
        values[row_off] = bfloat(bf16r(value));
        return;
    }
    threadgroup float row[1024];
    threadgroup float inv;
    row[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ss = 0.0f;
        for (uint c = 0u; c < d; ++c) {
            ss += row[c] * row[c];
        }
        inv = 1.0f / sqrt(ss / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    keys[row_off] = bfloat(bf16r((value * inv) * (1.0f + k_norm[tid])));
}

// Attention decode à softcap, 256 threads par tête q : scores des `count`
// positions logiques `first..first+count` (ligne `pos % cap` de l'anneau,
// produit séquentiel), `cap·tanh(s·scale/cap)`, softmax séquentiel (thread 0),
// sortie `Σ (e/Σe)·v` dans l'ordre des positions, comme la référence.
kernel void olala_attention_softcap_bf16(
    device const float* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint2& ring [[buffer(6)]],
    constant float2& scale_cap [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint q_head [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint d = dims.z;
    const uint count = dims.w;
    const uint first = ring.x;
    const uint cap = ring.y;
    const uint kv_head = q_head / (q_heads / kv_heads);
    const uint kv_dim = kv_heads * d;
    const ulong base = ulong(q_head) * cap;
    for (uint i = tid; i < count; i += 256u) {
        const ulong row = ulong((first + i) % cap) * kv_dim + kv_head * d;
        float dot = 0.0f;
        for (uint c = 0u; c < d; ++c) {
            dot += q[q_head * d + c] * float(keys[row + c]);
        }
        scores[base + i] = tanh(dot * scale_cap.x / scale_cap.y) * scale_cap.y;
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup float total;
    if (tid == 0u) {
        float max_score = -INFINITY;
        for (uint i = 0u; i < count; ++i) {
            max_score = max(max_score, scores[base + i]);
        }
        float sum = 0.0f;
        for (uint i = 0u; i < count; ++i) {
            const float e = exp(scores[base + i] - max_score);
            scores[base + i] = e;
            sum += e;
        }
        total = sum;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint c = tid; c < d; c += 256u) {
        float acc = 0.0f;
        for (uint i = 0u; i < count; ++i) {
            const ulong row = ulong((first + i) % cap) * kv_dim + kv_head * d;
            acc += scores[base + i] / total * float(values[row + c]);
        }
        out[q_head * d + c] = acc;
    }
}

// Combinaison différentielle par groupe (`signal − σ(λ)·bruit`, sorties
// d'attention arrondies en bf16) puis gate `silu(g + biais)`.
kernel void olala_diff_gate(
    device const float* ctx [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant uint2& offsets [[buffer(4)]],
    constant float& gate_bias [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint group = dims.y;
    const uint d = dims.z;
    if (idx >= dims.w) {
        return;
    }
    const uint snr = group - 1u;
    const uint c = idx % d;
    const uint i = (idx / d) % snr;
    const uint g = idx / (d * snr);
    const float lam = 1.0f / (1.0f + exp(-proj[offsets.x + g]));
    const float sig = bf16r(ctx[(g * group + i) * d + c]);
    const float noise = bf16r(ctx[(g * group + snr) * d + c]);
    const float gv = proj[offsets.y + idx] + gate_bias;
    out[idx] = (sig - lam * noise) * (gv * (1.0f / (1.0f + exp(-gv))));
}
"#;

/// Pipelines des couches V.
struct Kernels {
    q_prep: ComputePipelineState,
    kv_prep: ComputePipelineState,
    attention: ComputePipelineState,
    diff_gate: ComputePipelineState,
}

/// Dimensions et décalages de la projection fusionnée `[rows, hidden]` :
/// `q | A_k | B_k | A_v | B_v | shift_k | shift_v | λ | gate`.
#[derive(Clone, Copy, Debug)]
struct Layout {
    hidden: usize,
    heads: usize,
    kv: usize,
    rank: usize,
    d: usize,
    a_k: usize,
    b_k: usize,
    a_v: usize,
    b_v: usize,
    shift_k: usize,
    shift_v: usize,
    lambda: usize,
    gate: usize,
    rows: usize,
}

impl Layout {
    fn new(c: &OlalaConfig) -> Result<Self> {
        let (heads, kv, rank, d) = (c.heads, c.noise_heads(), c.tpa_rank, c.head_dim);
        if kv == 0 || heads % kv != 0 || heads / kv < 2 || d == 0 || d > 256 || rank == 0 {
            return Err(InferError::Config(format!(
                "olala Metal : têtes {heads}/{kv}, head_dim {d}, rang {rank} non supportés"
            )));
        }
        let a_k = heads * d;
        let b_k = a_k + kv * rank;
        let a_v = b_k + rank * d;
        let b_v = a_v + kv * rank;
        let shift_k = b_v + rank * d;
        let shift_v = shift_k + kv;
        let lambda = shift_v + kv;
        let gate = lambda + kv;
        let rows = gate + kv * (heads / kv - 1) * d;
        if u32::try_from(rows.max(c.window)).is_err() {
            return Err(InferError::Config(
                "olala Metal : dimensions hors u32".into(),
            ));
        }
        Ok(Self {
            hidden: c.hidden,
            heads,
            kv,
            rank,
            d,
            a_k,
            b_k,
            a_v,
            b_v,
            shift_k,
            shift_v,
            lambda,
            gate,
            rows,
        })
    }

    fn group(self) -> usize {
        self.heads / self.kv
    }

    fn gated(self) -> usize {
        self.kv * (self.group() - 1) * self.d
    }
}

/// Couche V résidente : poids, anneau KV bf16 et K/V bruts du dernier token.
struct VLayer {
    proj: MetalLinearWeightBuffers,
    mixer_proj: MetalLinearWeightBuffers,
    q_norm: Buffer,
    k_norm: Buffer,
    scaler: Buffer,
    /// `[W + 1, kv·d]` bf16 : la position `p` occupe la ligne `p % (W + 1)`.
    keys: Buffer,
    values: Buffer,
    /// `[2, kv·d]` f32 : K puis V bruts (avant shift) du dernier token.
    prev: Buffer,
    /// Position absolue du prochain token.
    pos: usize,
}

/// Intermédiaires partagés par les couches.
struct Scratch {
    proj: Buffer,
    q: Buffer,
    scores: Buffer,
    ctx: Buffer,
    gated: Buffer,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    y: Buffer,
}

/// Couches V d'Olala sur Metal, pour le decode hybride.
pub(crate) struct OlalaAttnMetal {
    executor: MetalExecutor,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    queue: CommandQueue,
    kernels: Kernels,
    layout: Layout,
    window: usize,
    /// Lignes de l'anneau KV : `W + 1`.
    ring: usize,
    eps: f32,
    gate_bias: f32,
    softmax_scale: f32,
    softcap: f32,
    /// Une entrée par couche du modèle, `Some` pour les couches V.
    layers: Vec<Option<VLayer>>,
    scratch: Scratch,
}

fn f32_buffer(executor: &MetalExecutor, data: &[f32]) -> Buffer {
    executor.device().new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn dense(
    executor: &MetalExecutor,
    rows: usize,
    cols: usize,
    data: &[f32],
) -> Result<MetalLinearWeightBuffers> {
    if data.len() != rows * cols {
        return Err(InferError::Shape(format!(
            "olala Metal : poids [{rows}, {cols}] de {} valeurs",
            data.len()
        )));
    }
    Ok(MetalLinearWeightBuffers::Dense {
        rhs: f32_buffer(executor, data),
        rhs_bf16: None,
        out_dim: rows,
        in_dim: cols,
    })
}

fn set_value<T>(encoder: &ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        std::ptr::from_ref(value).cast(),
    );
}

fn dispatch(encoder: &ComputeCommandEncoderRef, groups: (usize, usize), threads: usize) {
    crate::metal_backend::profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(groups.0 as u64, groups.1 as u64, 1),
        MTLSize::new(threads as u64, 1, 1),
    );
    post_dispatch_barrier(encoder);
}

impl OlalaAttnMetal {
    /// Charge les couches V de `reference` sur GPU, anneau KV de `W + 1`
    /// lignes par couche.
    ///
    /// Les poids sont copiés en f32 (exacts, la fixture mêle f32 et bf16).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config, de lecture ou de compilation Metal.
    pub(crate) fn new(reference: &OlalaReference) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let layout = Layout::new(c)?;
        let ring = c.window + 1;
        let executor = MetalExecutor::new()?;
        let queue = executor.device().new_command_queue();
        let kv_bytes = (ring * layout.kv * layout.d * 2) as u64;
        let mut pipelines = compile_kernels(
            executor.device(),
            SOURCE,
            &[
                "olala_q_prep",
                "olala_kv_prep",
                "olala_attention_softcap_bf16",
                "olala_diff_gate",
            ],
            false,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| InferError::Metal("pipeline olala manquant".into()))
        };
        let kernels = Kernels {
            q_prep: next()?,
            kv_prep: next()?,
            attention: next()?,
            diff_gate: next()?,
        };
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for (index, kind) in c.layer_kinds.iter().enumerate() {
            if *kind != OlalaLayerKind::Attention {
                layers.push(None);
                continue;
            }
            let l = format!("model.layers.{index}.");
            let w = reference.attn_weights(&format!("{l}mixer."))?;
            let gate = ckpt.matrix(&format!("{l}gate_proj.weight"))?;
            let mut fused = Vec::with_capacity(layout.rows * layout.hidden);
            for part in [
                &w.c_q, &w.a_k, &w.b_k, &w.a_v, &w.b_v, &w.shift_k, &w.shift_v, &w.lambda, &gate,
            ] {
                fused.extend_from_slice(part.data());
            }
            let mixer = ckpt.matrix(&format!("{l}mixer_proj.weight"))?;
            layers.push(Some(VLayer {
                proj: dense(&executor, layout.rows, layout.hidden, &fused)?,
                mixer_proj: dense(&executor, layout.hidden, layout.gated(), mixer.data())?,
                q_norm: f32_buffer(&executor, &w.q_norm),
                k_norm: f32_buffer(&executor, &w.k_norm),
                scaler: f32_buffer(&executor, &w.scaler),
                keys: executor
                    .device()
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModePrivate),
                values: executor
                    .device()
                    .new_buffer(kv_bytes, MTLResourceOptions::StorageModePrivate),
                prev: f32_buffer(&executor, &vec![0.0; 2 * layout.kv * layout.d]),
                pos: 0,
            }));
        }
        let buffer = |len: usize| f32_buffer(&executor, &vec![0.0; len]);
        let scratch = Scratch {
            proj: buffer(layout.rows),
            q: buffer(layout.heads * layout.d),
            scores: buffer(layout.heads * ring),
            ctx: buffer(layout.heads * layout.d),
            gated: buffer(layout.gated()),
            y: buffer(layout.hidden),
        };
        Ok(Self {
            executor,
            queue,
            kernels,
            layout,
            window: c.window,
            ring,
            eps: c.norm_eps,
            gate_bias: c.gate_bias,
            softmax_scale: c.softmax_scale,
            softcap: c.softcap,
            layers,
            scratch,
        })
    }

    /// Mélangeur de la couche V `layer` sur `x` `[T, hidden]` (prefill joué
    /// token par token) → `[T, hidden]` après `mixer_proj`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche V, sur forme ou
    /// échec Metal.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    pub(crate) fn mixer(&mut self, layer: usize, x: &Tensor) -> Result<Tensor> {
        let (tokens, width) = x.as_matrix()?;
        if width != self.layout.hidden {
            return Err(InferError::Shape(format!("olala Metal : largeur {width}")));
        }
        let mut out = Vec::with_capacity(tokens * width);
        for row in x.data().chunks_exact(width) {
            out.extend(self.step(layer, row)?);
        }
        Tensor::from_vec(vec![tokens, width], out)
    }

    /// Repart de la position 0 : l'anneau est réécrit avant d'être lu et le
    /// token shift est absent à la position 0.
    pub(super) fn reset(&mut self) {
        self.layers.iter_mut().flatten().for_each(|l| l.pos = 0);
    }

    /// Vrai si `layer` est une couche V chargée.
    pub(crate) fn is_attention(&self, layer: usize) -> bool {
        matches!(self.layers.get(layer), Some(Some(_)))
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    fn step(&mut self, layer: usize, x: &[f32]) -> Result<Vec<f32>> {
        // ponytail: un buffer d'entrée par pas ; le bloc complet passe par
        // `OlalaBlocksMetal` sans relecture.
        let x_buf = f32_buffer(&self.executor, x);
        let command_buffer = self.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let y = self.scratch.y.clone();
        self.encode(encoder, layer, &x_buf, &y)?;
        guard.end();
        commit_and_wait(&command_buffer)?;
        read_f32_buffer(&y, self.layout.hidden)
    }

    /// Encode le mélangeur de la couche V `layer` sur `x` `[hidden]` → `y`
    /// `[hidden]` et avance la position d'un token.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche V ou sur encodage.
    pub(super) fn encode(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        x_buf: &Buffer,
        y: &Buffer,
    ) -> Result<()> {
        let lay = self.layout;
        let Self {
            executor,
            kernels,
            scratch,
            layers,
            ..
        } = self;
        let state = layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| InferError::Config(format!("olala Metal : couche {layer} non V")))?;
        let pos = state.pos;
        let log_pos = ((pos + 1).min(self.window) as f32).ln();
        executor.encode_matmul_weight_buffers(
            encoder,
            x_buf,
            1,
            lay.hidden,
            &state.proj,
            &scratch.proj,
            true,
        )?;
        post_dispatch_barrier(encoder);
        encoder.set_compute_pipeline_state(&kernels.q_prep);
        encoder.set_buffer(0, Some(&scratch.proj), 0);
        encoder.set_buffer(1, Some(&state.q_norm), 0);
        encoder.set_buffer(2, Some(&state.scaler), 0);
        encoder.set_buffer(3, Some(&scratch.q), 0);
        set_value(encoder, 4, &(lay.d as u32));
        set_value(encoder, 5, &[self.eps, log_pos]);
        dispatch(encoder, (lay.heads, 1), lay.d);
        encoder.set_compute_pipeline_state(&kernels.kv_prep);
        encoder.set_buffer(0, Some(&scratch.proj), 0);
        encoder.set_buffer(1, Some(&state.k_norm), 0);
        encoder.set_buffer(2, Some(&state.prev), 0);
        encoder.set_buffer(3, Some(&state.keys), 0);
        encoder.set_buffer(4, Some(&state.values), 0);
        set_value(
            encoder,
            5,
            &[
                lay.kv as u32,
                lay.rank as u32,
                lay.d as u32,
                u32::from(pos > 0),
            ],
        );
        set_value(
            encoder,
            6,
            &[
                lay.a_k as u32,
                lay.b_k as u32,
                lay.a_v as u32,
                lay.b_v as u32,
            ],
        );
        set_value(encoder, 7, &[lay.shift_k as u32, lay.shift_v as u32]);
        set_value(encoder, 8, &self.eps);
        set_value(encoder, 9, &((pos % self.ring) as u32));
        dispatch(encoder, (lay.kv, 2), lay.d);
        // Positions visibles `[pos − W, pos]`, au plus `W + 1` lignes.
        let first = pos.saturating_sub(self.window);
        let as_u32 = |v: usize, what: &str| {
            u32::try_from(v)
                .map_err(|_| InferError::Config(format!("olala Metal : {what} hors u32")))
        };
        encoder.set_compute_pipeline_state(&kernels.attention);
        encoder.set_buffer(0, Some(&scratch.q), 0);
        encoder.set_buffer(1, Some(&state.keys), 0);
        encoder.set_buffer(2, Some(&state.values), 0);
        encoder.set_buffer(3, Some(&scratch.scores), 0);
        encoder.set_buffer(4, Some(&scratch.ctx), 0);
        set_value(
            encoder,
            5,
            &[
                lay.heads as u32,
                lay.kv as u32,
                lay.d as u32,
                (pos + 1 - first) as u32,
            ],
        );
        // `first % ring` suffit : seule la ligne `(first + i) % ring` compte.
        set_value(
            encoder,
            6,
            &[as_u32(first % self.ring, "position")?, self.ring as u32],
        );
        set_value(encoder, 7, &[self.softmax_scale, self.softcap]);
        dispatch(encoder, (lay.heads, 1), 256);
        encoder.set_compute_pipeline_state(&kernels.diff_gate);
        encoder.set_buffer(0, Some(&scratch.ctx), 0);
        encoder.set_buffer(1, Some(&scratch.proj), 0);
        encoder.set_buffer(2, Some(&scratch.gated), 0);
        set_value(
            encoder,
            3,
            &[
                lay.kv as u32,
                lay.group() as u32,
                lay.d as u32,
                lay.gated() as u32,
            ],
        );
        set_value(encoder, 4, &[lay.lambda as u32, lay.gate as u32]);
        set_value(encoder, 5, &self.gate_bias);
        dispatch(encoder, (lay.gated().div_ceil(256), 1), 256);
        executor.encode_matmul_weight_buffers(
            encoder,
            &scratch.gated,
            1,
            lay.gated(),
            &state.mixer_proj,
            y,
            true,
        )?;
        post_dispatch_barrier(encoder);
        state.pos += 1;
        Ok(())
    }
}
