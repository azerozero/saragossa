//! Fin de bloc Olala sur Metal : géodésique du mélangeur, MoE, géodésique du
//! MLP (`OlalaReference::finish_layer`).
//!
//! MoE : routeur σ f32 (`moe_gate` en produit séquentiel, comme la référence,
//! pour que la sélection top-k sur marge faible soit celle du CPU), biais
//! d'experts pour la seule sélection, renormalisation des σ non biaisés
//! `× moe_routed_scaling_factor` ; latent `down_proj`, experts relu² sans gate,
//! somme pondérée dans l'ordre croissant des experts, `up_proj` ; expert
//! partagé relu² ; somme partagé + routé dans la géodésique. Les probas restent
//! f32 (dtype d'entrée de la référence). L'ordre des opérations f32 est celui
//! de `src/olala_ref/moe.rs` et `forward.rs`, sauf les matmuls `down_proj`,
//! `up_proj` et l'expert partagé (réduction GPU) et `exp`/`sqrt`/`sin`/`cos`
//! Metal.

use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions};

use super::{dense, dispatch, f32_buffer, set_value};
use crate::decode_resident::kernels::compile_kernels;
use crate::metal_backend::{
    post_dispatch_barrier, read_f32_buffer, MetalExecutor, MetalLinearWeightBuffers,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::OlalaConfig;
use crate::{InferError, Result};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Géodésique d'une ligne (`geodesic` de la référence), un threadgroup de 256
// threads : `g = ga (+ gb)`, sommes séquentielles par le thread 0, planchers
// 1e-12 (|x|²), 1e-8 (|g_⊥|) et 1e-6 (|x|).
kernel void olala_geodesic(
    device const float* x [[buffer(0)]],
    device const float* ga [[buffer(1)]],
    device const float* gb [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    constant float4& params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    #pragma METAL fp contract(off)
    const uint width = dims.x;
    const bool add = dims.y != 0u;
    threadgroup float grad[2048];
    threadgroup float proj;
    threadgroup float radius;
    threadgroup float4 coef;
    if (tid == 0u) {
        float norm_sq = 0.0f;
        float dotv = 0.0f;
        for (uint c = 0u; c < width; ++c) {
            const float g = add ? ga[c] + gb[c] : ga[c];
            norm_sq += x[c] * x[c];
            dotv += x[c] * g;
        }
        proj = dotv / max(norm_sq, 1.0e-12f);
        radius = max(sqrt(norm_sq), 1.0e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < width; c += 256u) {
        const float g = add ? ga[c] + gb[c] : ga[c];
        grad[c] = g - proj * x[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tsq = 0.0f;
        for (uint c = 0u; c < width; ++c) {
            tsq += grad[c] * grad[c];
        }
        const float tangent = max(sqrt(tsq), 1.0e-8f);
        const float clamp = params.w;
        float theta = min(tangent / radius, clamp);
        theta = min((theta * params.x + params.y) / params.z, clamp);
        coef = float4(cos(theta), sin(theta), tangent, radius);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < width; c += 256u) {
        out[c] = x[c] * coef.x + grad[c] / coef.z * coef.w * coef.y;
    }
}

// Routeur, un threadgroup de 256 threads : logit séquentiel par expert, σ,
// score biaisé ; le thread 0 prend les `k + 1` meilleurs scores biaisés
// (égalité : plus petit indice), somme les σ choisis dans cet ordre + 1e-20,
// poids `σ/somme·échelle`, puis range les `k` experts par indice croissant.
// `weights[k]` reçoit la marge `biaisé_k − biaisé_{k+1}`.
kernel void olala_router(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]],
    constant uint3& dims [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    #pragma METAL fp contract(off)
    const uint hidden = dims.x;
    const uint experts = dims.y;
    const uint top_k = dims.z;
    threadgroup float score[1024];
    threadgroup float biased[1024];
    for (uint e = tid; e < experts; e += 256u) {
        float acc = 0.0f;
        for (uint c = 0u; c < hidden; ++c) {
            acc += x[c] * gate[ulong(e) * hidden + c];
        }
        const float s = 1.0f / (1.0f + exp(-acc));
        score[e] = s;
        biased[e] = s + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) {
        return;
    }
    uint chosen[65];
    float value[65];
    const uint picks = min(top_k + 1u, experts);
    for (uint j = 0u; j < picks; ++j) {
        uint best = 0u;
        float best_value = -INFINITY;
        bool found = false;
        for (uint e = 0u; e < experts; ++e) {
            if (biased[e] == -INFINITY) {
                continue;
            }
            if (!found || biased[e] > best_value) {
                best = e;
                best_value = biased[e];
                found = true;
            }
        }
        chosen[j] = best;
        value[j] = best_value;
        biased[best] = -INFINITY;
    }
    weights[top_k] = picks > top_k ? value[top_k - 1u] - value[top_k] : INFINITY;
    float sum = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        sum += score[chosen[j]];
    }
    sum += 1.0e-20f;
    float w[64];
    for (uint j = 0u; j < top_k; ++j) {
        w[j] = score[chosen[j]] / sum * scale;
    }
    for (uint j = 1u; j < top_k; ++j) {
        uint ce = chosen[j];
        float cw = w[j];
        uint i = j;
        while (i > 0u && chosen[i - 1u] > ce) {
            chosen[i] = chosen[i - 1u];
            w[i] = w[i - 1u];
            --i;
        }
        chosen[i] = ce;
        w[i] = cw;
    }
    for (uint j = 0u; j < top_k; ++j) {
        ids[j] = chosen[j];
        weights[j] = w[j];
    }
}

// Entrée des experts choisis : `h[j, i] = relu²(latent · W_in[e_j, i])`,
// produit séquentiel, un thread par `(j, i)`.
template <typename T>
kernel void olala_expert_in(
    device const float* latent [[buffer(0)]],
    device const T* w_in [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* h [[buffer(3)]],
    constant uint3& dims [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint width = dims.x;
    const uint inter = dims.y;
    if (idx >= dims.z * inter) {
        return;
    }
    const uint j = idx / inter;
    const uint i = idx % inter;
    device const T* row = w_in + (ulong(ids[j]) * inter + i) * width;
    float acc = 0.0f;
    for (uint c = 0u; c < width; ++c) {
        acc += latent[c] * float(row[c]);
    }
    const float m = max(acc, 0.0f);
    h[idx] = m * m;
}

// Sortie des experts : `out[c] = Σ_j (h_j · W_out[e_j, c])·p_j`, experts par
// indice croissant, produits séquentiels, un thread par `c`.
template <typename T>
kernel void olala_expert_out(
    device const float* h [[buffer(0)]],
    device const T* w_out [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint3& dims [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint width = dims.x;
    const uint inter = dims.y;
    if (c >= width) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0u; j < dims.z; ++j) {
        device const T* row = w_out + (ulong(ids[j]) * width + c) * inter;
        float d = 0.0f;
        for (uint i = 0u; i < inter; ++i) {
            d += h[j * inter + i] * float(row[i]);
        }
        acc += d * weights[j];
    }
    out[c] = acc;
}

template [[host_name("olala_expert_in_f32")]] kernel void olala_expert_in<float>(
    device const float*, device const float*, device const uint*, device float*,
    constant uint3&, uint);
template [[host_name("olala_expert_in_bf16")]] kernel void olala_expert_in<bfloat>(
    device const float*, device const bfloat*, device const uint*, device float*,
    constant uint3&, uint);
template [[host_name("olala_expert_out_f32")]] kernel void olala_expert_out<float>(
    device const float*, device const float*, device const uint*, device const float*,
    device float*, constant uint3&, uint);
template [[host_name("olala_expert_out_bf16")]] kernel void olala_expert_out<bfloat>(
    device const float*, device const bfloat*, device const uint*, device const float*,
    device float*, constant uint3&, uint);

// relu² en place.
kernel void olala_relu2(
    device float* v [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    if (idx < n) {
        const float m = max(v[idx], 0.0f);
        v[idx] = m * m;
    }
}
"#;

/// Pipelines de la fin de bloc ; experts `[f32, bf16]`.
struct Kernels {
    geodesic: ComputePipelineState,
    router: ComputePipelineState,
    expert_in: [ComputePipelineState; 2],
    expert_out: [ComputePipelineState; 2],
    relu2: ComputePipelineState,
}

/// Poids empilés des experts routés, bf16 quand le checkpoint l'est
/// exactement (lecture sans perte), f32 sinon.
struct Experts {
    w_in: Buffer,
    w_out: Buffer,
    bf16: bool,
}

/// Fin de bloc résidente d'une couche.
struct Layer {
    gate: Buffer,
    expert_bias: Buffer,
    down: MetalLinearWeightBuffers,
    up: MetalLinearWeightBuffers,
    fc_1: MetalLinearWeightBuffers,
    fc_2: MetalLinearWeightBuffers,
    experts: Experts,
    /// `(scale, bias)` des géodésiques du mélangeur et du MLP.
    geo: [(f32, f32); 2],
}

/// Intermédiaires partagés par les couches.
struct Scratch {
    mid: Buffer,
    latent: Buffer,
    ids: Buffer,
    /// `[k]` poids puis la marge du routeur.
    weights: Buffer,
    h: Buffer,
    routed_latent: Buffer,
    routed: Buffer,
    shared_h: Buffer,
    shared: Buffer,
}

/// Dimensions du MoE.
#[derive(Clone, Copy)]
struct Dims {
    hidden: usize,
    experts: usize,
    top_k: usize,
    latent: usize,
    inter: usize,
    shared_inter: usize,
}

/// Géodésiques et MoE d'Olala sur Metal.
pub(super) struct OlalaMoeMetal {
    executor: MetalExecutor,
    kernels: Kernels,
    dims: Dims,
    scale: f32,
    layers: Vec<Layer>,
    scratch: Scratch,
}

/// Convertit en bf16 si chaque valeur l'est exactement.
fn exact_bf16(data: &[f32]) -> Option<Vec<u16>> {
    data.iter()
        .all(|v| v.to_bits() & 0xffff == 0)
        .then(|| data.iter().map(|v| (v.to_bits() >> 16) as u16).collect())
}

fn experts_buffers(executor: &MetalExecutor, w_in: &[f32], w_out: &[f32]) -> Experts {
    let raw = |data: &[u16]| {
        executor.device().new_buffer_with_data(
            data.as_ptr().cast(),
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    match (exact_bf16(w_in), exact_bf16(w_out)) {
        (Some(a), Some(b)) => Experts {
            w_in: raw(&a),
            w_out: raw(&b),
            bf16: true,
        },
        _ => Experts {
            w_in: f32_buffer(executor, w_in),
            w_out: f32_buffer(executor, w_out),
            bf16: false,
        },
    }
}

impl Dims {
    fn new(c: &OlalaConfig) -> Result<Self> {
        if c.hidden > 2048 || c.experts > 1024 || c.top_k == 0 || c.top_k > 64 {
            return Err(InferError::Config(format!(
                "olala Metal : hidden {}, experts {}, top_k {} non supportés",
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

    fn moe(self) -> [u32; 3] {
        [self.latent as u32, self.inter as u32, self.top_k as u32]
    }
}

impl OlalaMoeMetal {
    /// Charge les géodésiques et MoE de toutes les couches de `reference`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config, de lecture ou de compilation Metal.
    pub(super) fn new(reference: &OlalaReference) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let dims = Dims::new(c)?;
        let executor = MetalExecutor::new()?;
        let mut pipelines = compile_kernels(
            executor.device(),
            SOURCE,
            &[
                "olala_geodesic",
                "olala_router",
                "olala_expert_in_f32",
                "olala_expert_in_bf16",
                "olala_expert_out_f32",
                "olala_expert_out_bf16",
                "olala_relu2",
            ],
            false,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| InferError::Metal("pipeline olala MoE manquant".into()))
        };
        let kernels = Kernels {
            geodesic: next()?,
            router: next()?,
            expert_in: [next()?, next()?],
            expert_out: [next()?, next()?],
            relu2: next()?,
        };
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for index in 0..c.layer_kinds.len() {
            let l = format!("model.layers.{index}.");
            let m = format!("{l}mlp.");
            let mat = |n: &str| ckpt.matrix(&format!("{m}{n}.weight"));
            let s = |n: &str| ckpt.scalar(&format!("{l}{n}"));
            let w_in = ckpt.floats(&format!("{m}experts.experts.weight"))?;
            let w_out = ckpt.floats(&format!("{m}experts.output_experts.weight"))?;
            layers.push(Layer {
                gate: f32_buffer(&executor, mat("moe_gate")?.data()),
                expert_bias: f32_buffer(&executor, &ckpt.floats(&format!("{m}expert_bias"))?),
                down: dense(
                    &executor,
                    dims.latent,
                    dims.hidden,
                    mat("down_proj")?.data(),
                )?,
                up: dense(&executor, dims.hidden, dims.latent, mat("up_proj")?.data())?,
                fc_1: dense(
                    &executor,
                    dims.shared_inter,
                    dims.hidden,
                    mat("shared_experts.fc_1")?.data(),
                )?,
                fc_2: dense(
                    &executor,
                    dims.hidden,
                    dims.shared_inter,
                    mat("shared_experts.fc_2")?.data(),
                )?,
                experts: experts_buffers(&executor, &w_in, &w_out),
                geo: [
                    (s("geodesic_mixer.scale")?, s("geodesic_mixer.bias")?),
                    (s("geodesic_mlp.scale")?, s("geodesic_mlp.bias")?),
                ],
            });
        }
        let buffer = |len: usize| f32_buffer(&executor, &vec![0.0; len]);
        let scratch = Scratch {
            mid: buffer(dims.hidden),
            latent: buffer(dims.latent),
            ids: buffer(dims.top_k),
            weights: buffer(dims.top_k + 1),
            h: buffer(dims.top_k * dims.inter),
            routed_latent: buffer(dims.latent),
            routed: buffer(dims.hidden),
            shared_h: buffer(dims.shared_inter),
            shared: buffer(dims.hidden),
        };
        Ok(Self {
            executor,
            kernels,
            dims,
            scale: c.routed_scale,
            layers,
            scratch,
        })
    }

    /// Experts choisis (indices croissants) et marge du routeur du dernier
    /// bloc encodé, à lire après exécution du command buffer.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si un buffer est illisible.
    pub(super) fn route(&self) -> Result<(Vec<usize>, f32)> {
        let k = self.dims.top_k;
        // Les indices u32 relus comme f32 gardent leurs bits.
        let ids = read_f32_buffer(&self.scratch.ids, k)?;
        let weights = read_f32_buffer(&self.scratch.weights, k + 1)?;
        Ok((
            ids.iter().map(|v| v.to_bits() as usize).collect(),
            weights[k],
        ))
    }

    fn encode_geodesic(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: [&Buffer; 4],
        add: bool,
        (scale, bias): (f32, f32),
        layer: usize,
    ) {
        encoder.set_compute_pipeline_state(&self.kernels.geodesic);
        for (index, buffer) in buffers.iter().enumerate() {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        set_value(encoder, 4, &[self.dims.hidden as u32, u32::from(add)]);
        set_value(
            encoder,
            5,
            &[scale, bias, (layer + 1) as f32, std::f32::consts::FRAC_PI_4],
        );
        dispatch(encoder, (1, 1), 256);
    }

    /// Encode la fin du bloc `layer` : entrée `x` et sortie `y` du mélangeur
    /// (`[hidden]` f32) → résiduel de sortie `out`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'existe pas ou sur encodage d'un matmul.
    pub(super) fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        layer: usize,
        x: &Buffer,
        y: &Buffer,
        out: &Buffer,
    ) -> Result<()> {
        let d = self.dims;
        let s = &self.scratch;
        let w = self
            .layers
            .get(layer)
            .ok_or_else(|| InferError::Config(format!("olala Metal : couche {layer} absente")))?;
        self.encode_geodesic(encoder, [x, y, y, &s.mid], false, w.geo[0], layer);
        encoder.set_compute_pipeline_state(&self.kernels.router);
        for (index, buffer) in [&s.mid, &w.gate, &w.expert_bias, &s.ids, &s.weights]
            .iter()
            .enumerate()
        {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        set_value(
            encoder,
            5,
            &[d.hidden as u32, d.experts as u32, d.top_k as u32],
        );
        set_value(encoder, 6, &self.scale);
        dispatch(encoder, (1, 1), 256);
        let matmul =
            |input: &Buffer, in_dim: usize, weight: &MetalLinearWeightBuffers, output: &Buffer| {
                self.executor
                    .encode_matmul_weight_buffers(encoder, input, 1, in_dim, weight, output, true)
                    .map(|_| post_dispatch_barrier(encoder))
            };
        matmul(&s.mid, d.hidden, &w.down, &s.latent)?;
        let variant = usize::from(w.experts.bf16);
        encoder.set_compute_pipeline_state(&self.kernels.expert_in[variant]);
        for (index, buffer) in [&s.latent, &w.experts.w_in, &s.ids, &s.h]
            .iter()
            .enumerate()
        {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        set_value(encoder, 4, &d.moe());
        dispatch(encoder, ((d.top_k * d.inter).div_ceil(256), 1), 256);
        encoder.set_compute_pipeline_state(&self.kernels.expert_out[variant]);
        for (index, buffer) in [&s.h, &w.experts.w_out, &s.ids, &s.weights, &s.routed_latent]
            .iter()
            .enumerate()
        {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        set_value(encoder, 5, &d.moe());
        dispatch(encoder, (d.latent.div_ceil(256), 1), 256);
        matmul(&s.routed_latent, d.latent, &w.up, &s.routed)?;
        matmul(&s.mid, d.hidden, &w.fc_1, &s.shared_h)?;
        encoder.set_compute_pipeline_state(&self.kernels.relu2);
        encoder.set_buffer(0, Some(&s.shared_h), 0);
        set_value(encoder, 1, &(d.shared_inter as u32));
        dispatch(encoder, (d.shared_inter.div_ceil(256), 1), 256);
        matmul(&s.shared_h, d.shared_inter, &w.fc_2, &s.shared)?;
        self.encode_geodesic(
            encoder,
            [&s.mid, &s.shared, &s.routed, out],
            true,
            w.geo[1],
            layer,
        );
        Ok(())
    }
}
