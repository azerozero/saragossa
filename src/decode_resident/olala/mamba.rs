//! Decode Metal des couches M d'Olala (Mamba-3 MIMO).
//!
//! Un token par command buffer et par couche : projection fusionnée
//! (`in_proj` entrelacé par tête `[z, x, dt, A, trap]` puis `in_proj_dyn`
//! `[B, C, angles]`), normes RMS de B et C, préparation par tête (pas de temps,
//! angle cumulé non réduit, `q`/`k` biaisés et tournés), mise à jour de l'état
//! SSM f32 `[H, P, N]` et sortie MIMO, puis `mixer_proj`. L'ordre des
//! opérations f32 est celui de la référence CPU (`src/olala_ref/mamba.rs`) :
//! sommes séquentielles, contraction FMA coupée.
//!
//! Les états (angle, SSM, dernier `k` et dernier `x`) restent f32 exacts,
//! comme `OlalaCache::exact` ; le dernier `k`/`x` alterne entre deux buffers
//! selon la parité de la position. Le récurrent existant (gated delta, linear
//! attention) ne s'applique pas : mise à jour de rang `R` trapézoïdale avec le
//! terme du token précédent et rotation des paires.

use metal::{Buffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState};

use super::{dense, dispatch, f32_buffer, set_value};
use crate::decode_resident::kernels::compile_kernels;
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

// `ln(1 + eˣ)` à seuil 20 (`F.softplus`) ; `log1p` par la correction de
// Goldberg, absente de Metal, pour suivre `ln_1p` de la référence.
static inline float softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    const float e = exp(x);
    const float u = 1.0f + e;
    return u == 1.0f ? e : log(u) * (e / (u - 1.0f));
}

// Normes RMS (gain `1 + w`) des groupes `N` de B (tg < R) et C (tg ≥ R),
// somme séquentielle, `N` threads.
kernel void olala_m_bc_norm(
    device const float* proj [[buffer(0)]],
    device const float* b_norm [[buffer(1)]],
    device const float* c_norm [[buffer(2)]],
    device float* bc [[buffer(3)]],
    constant uint3& dims [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint g [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint n = dims.x;
    const uint rank = dims.y;
    const uint src = dims.z + g * n;
    threadgroup float inv;
    if (tid == 0u) {
        float ss = 0.0f;
        for (uint c = 0u; c < n; ++c) {
            ss += proj[src + c] * proj[src + c];
        }
        inv = 1.0f / sqrt(ss / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float w = g < rank ? b_norm[tid] : c_norm[tid];
    bc[g * n + tid] = (proj[src + tid] * inv) * (1.0f + w);
}

// Préparation d'une tête `h`, `N` threads : coefficients `(e^{A dt},
// (1-trap)·dt·e^{A dt}, trap·dt)`, angle `+= tanh(a)·dt·π`, `q = C + biais` et
// `k = B + biais` tournés par paires `(i, i + N/2)`, `x` brut copié.
kernel void olala_m_head(
    device const float* proj [[buffer(0)]],
    device const float* bc [[buffer(1)]],
    device const float* b_bias [[buffer(2)]],
    device const float* c_bias [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* angle [[buffer(5)]],
    device float* coef [[buffer(6)]],
    device float* q [[buffer(7)]],
    device float* k [[buffer(8)]],
    device float* x [[buffer(9)]],
    constant uint4& dims [[buffer(10)]],
    constant uint& dyn_off [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint h [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint p = dims.x;
    const uint n = dims.y;
    const uint rank = dims.z;
    const uint angles = dims.w;
    const uint head = h * (2u * p + 3u);
    threadgroup float dt;
    threadgroup float cs[512];
    threadgroup float sn[512];
    if (tid == 0u) {
        dt = softplus(proj[head + 2u * p] + dt_bias[h]);
        const float a = min(-softplus(proj[head + 2u * p + 1u]), -1.0e-4f);
        const float trap = 1.0f / (1.0f + exp(-proj[head + 2u * p + 2u]));
        const float decay = exp(a * dt);
        coef[h * 3u] = decay;
        coef[h * 3u + 1u] = (1.0f - trap) * dt * decay;
        coef[h * 3u + 2u] = trap * dt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < angles; i += n) {
        const float raw = proj[dyn_off + 2u * rank * n + i];
        const float value = angle[h * angles + i] + tanh(raw) * dt * M_PI_F;
        angle[h * angles + i] = value;
        cs[i] = cos(value);
        sn[i] = sin(value);
    }
    for (uint c = tid; c < p; c += n) {
        x[h * p + c] = proj[head + p + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_n = n / 2u;
    const uint i = tid % half_n;
    const bool low = tid < half_n;
    for (uint r = 0u; r < rank; ++r) {
        const uint bias = (h * rank + r) * n;
        const uint cb = rank * n + r * n;
        const uint bb = r * n;
        float qv = bc[cb + tid] + c_bias[bias + tid];
        float kv = bc[bb + tid] + b_bias[bias + tid];
        if (i < angles) {
            const uint lo = low ? tid : tid - half_n;
            const uint hi = lo + half_n;
            const float qa = bc[cb + lo] + c_bias[bias + lo];
            const float qb = bc[cb + hi] + c_bias[bias + hi];
            const float ka = bc[bb + lo] + b_bias[bias + lo];
            const float kb = bc[bb + hi] + b_bias[bias + hi];
            if (low) {
                qv = qa * cs[i] - qb * sn[i];
                kv = ka * cs[i] - kb * sn[i];
            } else {
                qv = qa * sn[i] + qb * cs[i];
                kv = ka * sn[i] + kb * cs[i];
            }
        }
        q[bias + tid] = qv;
        k[bias + tid] = kv;
    }
}

// État SSM d'une ligne `(h, pi)`, `N` threads : `s·e^{A dt} + Σ_r β·v'_r k'_r
// + Σ_r γ·v_r k_r` avec `v_r = x·mimo_x[h,r]` (terme précédent absent au
// premier token), puis sortie `Σ_r out[h,r,pi]·(s·q_r + D·v_r)·
// silu(z·mimo_z[h,r,pi])` par le thread 0, produits scalaires séquentiels.
kernel void olala_m_state(
    device const float* proj [[buffer(0)]],
    device const float* coef [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device const float* k [[buffer(3)]],
    device const float* x [[buffer(4)]],
    device const float* k_prev [[buffer(5)]],
    device const float* x_prev [[buffer(6)]],
    device const float* mimo_x [[buffer(7)]],
    device const float* mimo_z [[buffer(8)]],
    device const float* mimo_out [[buffer(9)]],
    device const float* d_skip [[buffer(10)]],
    device float* ssm [[buffer(11)]],
    device float* y [[buffer(12)]],
    constant uint4& dims [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    const uint p = dims.x;
    const uint n = dims.y;
    const uint rank = dims.z;
    const uint pi = tg.x;
    const uint h = tg.y;
    threadgroup float row[1024];
    const uint idx = (h * p + pi) * n + tid;
    float s = ssm[idx] * coef[h * 3u];
    if (dims.w != 0u) {
        for (uint r = 0u; r < rank; ++r) {
            const float vs = x_prev[h * p + pi] * mimo_x[(h * rank + r) * p + pi] * coef[h * 3u + 1u];
            s = s + vs * k_prev[(h * rank + r) * n + tid];
        }
    }
    for (uint r = 0u; r < rank; ++r) {
        const float vs = x[h * p + pi] * mimo_x[(h * rank + r) * p + pi] * coef[h * 3u + 2u];
        s = s + vs * k[(h * rank + r) * n + tid];
    }
    ssm[idx] = s;
    row[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) {
        return;
    }
    const float z = proj[h * (2u * p + 3u) + pi];
    float acc = 0.0f;
    for (uint r = 0u; r < rank; ++r) {
        float hq = 0.0f;
        for (uint j = 0u; j < n; ++j) {
            hq += row[j] * q[(h * rank + r) * n + j];
        }
        const uint base = (h * rank + r) * p + pi;
        const float o = hq + d_skip[h] * (x[h * p + pi] * mimo_x[base]);
        const float g = z * mimo_z[base];
        acc += mimo_out[base] * o * (g * (1.0f / (1.0f + exp(-g))));
    }
    y[h * p + pi] = acc;
}

// Arrondis du cache amont en fin d'appel (`round` de la référence) : dernier
// `k`/`x` en bf16 au plus proche pair et, après un prefill (`dims.w`), angle
// réduit `rem_euclid(2π)` ; `fmod` est exact.
kernel void olala_m_round(
    device float* k [[buffer(0)]],
    device float* x [[buffer(1)]],
    device float* angle [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float& tau [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma METAL fp contract(off)
    if (idx < dims.x) {
        uint b = as_type<uint>(k[idx]);
        k[idx] = as_type<float>((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
    }
    if (idx < dims.y) {
        uint b = as_type<uint>(x[idx]);
        x[idx] = as_type<float>((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
    }
    if (dims.w != 0u && idx < dims.z) {
        const float r = fmod(angle[idx], tau);
        angle[idx] = r < 0.0f ? r + tau : r;
    }
}
"#;

/// Pipelines des couches M.
struct Kernels {
    bc_norm: ComputePipelineState,
    head: ComputePipelineState,
    state: ComputePipelineState,
    round: ComputePipelineState,
}

/// Dimensions de la projection fusionnée `[in_proj ; in_proj_dyn]`.
#[derive(Clone, Copy, Debug)]
struct Layout {
    hidden: usize,
    heads: usize,
    p: usize,
    n: usize,
    rank: usize,
    angles: usize,
    /// Début de `in_proj_dyn` dans la projection.
    dyn_off: usize,
    rows: usize,
}

impl Layout {
    fn new(c: &OlalaConfig) -> Result<Self> {
        let (heads, p, n, rank, angles) = (
            c.mamba_heads(),
            c.mamba_headdim,
            c.mamba_state,
            c.mimo,
            c.mamba_angles(),
        );
        if n == 0 || n > 1024 || n % 2 != 0 || angles > n / 2 || p == 0 || rank == 0 {
            return Err(InferError::Config(format!(
                "olala Metal : Mamba P {p}, N {n}, R {rank}, angles {angles} non supportés"
            )));
        }
        let dyn_off = c.in_proj_width();
        let rows = dyn_off + c.in_proj_dyn_width();
        if u32::try_from(rows.max(heads * p * n)).is_err() {
            return Err(InferError::Config(
                "olala Metal : dimensions hors u32".into(),
            ));
        }
        Ok(Self {
            hidden: c.hidden,
            heads,
            p,
            n,
            rank,
            angles,
            dyn_off,
            rows,
        })
    }

    fn inner(self) -> usize {
        self.heads * self.p
    }

    fn dims(self, last: usize) -> [u32; 4] {
        [self.p as u32, self.n as u32, self.rank as u32, last as u32]
    }
}

/// Couche M résidente : poids et états f32.
struct MLayer {
    proj: MetalLinearWeightBuffers,
    mixer_proj: MetalLinearWeightBuffers,
    b_norm: Buffer,
    c_norm: Buffer,
    b_bias: Buffer,
    c_bias: Buffer,
    dt_bias: Buffer,
    d: Buffer,
    mimo_x: Buffer,
    mimo_z: Buffer,
    mimo_out: Buffer,
    /// `[H, angles]`, cumulé sans réduction.
    angle: Buffer,
    /// `[H, P, N]`.
    ssm: Buffer,
    /// `k` `[H, R, N]` et `x` `[H, P]`, indexés par la parité de la position.
    k: [Buffer; 2],
    x: [Buffer; 2],
    pos: usize,
}

/// Intermédiaires partagés par les couches.
struct Scratch {
    proj: Buffer,
    bc: Buffer,
    coef: Buffer,
    q: Buffer,
    inner: Buffer,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    y: Buffer,
}

/// Couches M d'Olala sur Metal, pour le decode hybride.
pub(crate) struct OlalaMambaMetal {
    executor: MetalExecutor,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    queue: CommandQueue,
    kernels: Kernels,
    layout: Layout,
    eps: f32,
    /// Une entrée par couche du modèle, `Some` pour les couches M.
    layers: Vec<Option<MLayer>>,
    scratch: Scratch,
}

fn bind(encoder: &ComputeCommandEncoderRef, buffers: &[&Buffer]) {
    for (index, buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
}

impl OlalaMambaMetal {
    /// Charge les couches M de `reference` sur GPU, poids copiés en f32.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config, de lecture ou de compilation Metal.
    pub(crate) fn new(reference: &OlalaReference) -> Result<Self> {
        let ckpt = reference.checkpoint();
        let c = &ckpt.config;
        let layout = Layout::new(c)?;
        let executor = MetalExecutor::new()?;
        let queue = executor.device().new_command_queue();
        let mut pipelines = compile_kernels(
            executor.device(),
            SOURCE,
            &[
                "olala_m_bc_norm",
                "olala_m_head",
                "olala_m_state",
                "olala_m_round",
            ],
            false,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| InferError::Metal("pipeline olala M manquant".into()))
        };
        let kernels = Kernels {
            bc_norm: next()?,
            head: next()?,
            state: next()?,
            round: next()?,
        };
        let buffer = |len: usize| f32_buffer(&executor, &vec![0.0; len]);
        let mut layers = Vec::with_capacity(c.layer_kinds.len());
        for (index, kind) in c.layer_kinds.iter().enumerate() {
            if *kind != OlalaLayerKind::Mamba {
                layers.push(None);
                continue;
            }
            let l = format!("model.layers.{index}.");
            let w = reference.mamba_weights(&format!("{l}mixer."))?;
            let mut fused = Vec::with_capacity(layout.rows * layout.hidden);
            fused.extend_from_slice(w.in_proj.data());
            fused.extend_from_slice(w.in_proj_dyn.data());
            let mixer = ckpt.matrix(&format!("{l}mixer_proj.weight"))?;
            let f = |v: &[f32]| f32_buffer(&executor, v);
            layers.push(Some(MLayer {
                proj: dense(&executor, layout.rows, layout.hidden, &fused)?,
                mixer_proj: dense(&executor, layout.hidden, layout.inner(), mixer.data())?,
                b_norm: f(&w.b_norm),
                c_norm: f(&w.c_norm),
                b_bias: f(&w.b_bias),
                c_bias: f(&w.c_bias),
                dt_bias: f(&w.dt_bias),
                d: f(&w.d),
                mimo_x: f(&w.mimo_x),
                mimo_z: f(&w.mimo_z),
                mimo_out: f(&w.mimo_out),
                angle: buffer(layout.heads * layout.angles),
                ssm: buffer(layout.inner() * layout.n),
                k: [0, 1].map(|_| buffer(layout.heads * layout.rank * layout.n)),
                x: [0, 1].map(|_| buffer(layout.inner())),
                pos: 0,
            }));
        }
        let scratch = Scratch {
            proj: buffer(layout.rows),
            bc: buffer(2 * layout.rank * layout.n),
            coef: buffer(3 * layout.heads),
            q: buffer(layout.heads * layout.rank * layout.n),
            inner: buffer(layout.inner()),
            y: buffer(layout.hidden),
        };
        Ok(Self {
            executor,
            queue,
            kernels,
            layout,
            eps: c.norm_eps,
            layers,
            scratch,
        })
    }

    /// Arrondit l'état de toutes les couches M comme le cache amont en fin
    /// d'appel : dernier `k`/`x` en bf16, angle réduit mod 2π si `prefill`.
    pub(super) fn encode_round(&self, encoder: &ComputeCommandEncoderRef, prefill: bool) {
        let lay = self.layout;
        let k_len = lay.heads * lay.rank * lay.n;
        let a_len = lay.heads * lay.angles;
        let total = k_len.max(lay.inner()).max(a_len);
        encoder.set_compute_pipeline_state(&self.kernels.round);
        for state in self.layers.iter().flatten().filter(|s| s.pos > 0) {
            let last = (state.pos + 1) % 2;
            bind(encoder, &[&state.k[last], &state.x[last], &state.angle]);
            set_value(
                encoder,
                3,
                &[
                    k_len as u32,
                    lay.inner() as u32,
                    a_len as u32,
                    u32::from(prefill),
                ],
            );
            set_value(encoder, 4, &std::f32::consts::TAU);
            dispatch(encoder, (total.div_ceil(256), 1), 256);
        }
    }

    /// États à remettre à zéro avant une nouvelle séquence (SSM et angle).
    pub(super) fn reset_buffers(&self) -> impl Iterator<Item = &Buffer> {
        self.layers
            .iter()
            .flatten()
            .flat_map(|l| [&l.ssm, &l.angle])
    }

    /// Repart de la position 0 (après remise à zéro de [`Self::reset_buffers`]).
    pub(super) fn reset(&mut self) {
        self.layers.iter_mut().flatten().for_each(|l| l.pos = 0);
    }

    /// Vrai si `layer` est une couche M chargée.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    pub(crate) fn is_mamba(&self, layer: usize) -> bool {
        matches!(self.layers.get(layer), Some(Some(_)))
    }

    /// Mélangeur de la couche M `layer` sur `x` `[T, hidden]` (prefill joué
    /// token par token) → `[T, hidden]` après `mixer_proj`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche M, sur forme ou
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

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    fn step(&mut self, layer: usize, x: &[f32]) -> Result<Vec<f32>> {
        // ponytail: un buffer d'entrée par pas, comme les couches V ; le bloc
        // complet passe par `OlalaBlocksMetal` sans relecture.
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

    /// Encode le mélangeur de la couche M `layer` sur `x` `[hidden]` → `y`
    /// `[hidden]` et avance l'état d'un token.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `layer` n'est pas une couche M ou sur encodage.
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
            eps,
            ..
        } = self;
        let state = layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| InferError::Config(format!("olala Metal : couche {layer} non M")))?;
        let (cur, prev) = (state.pos % 2, (state.pos + 1) % 2);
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
        encoder.set_compute_pipeline_state(&kernels.bc_norm);
        bind(
            encoder,
            &[&scratch.proj, &state.b_norm, &state.c_norm, &scratch.bc],
        );
        set_value(
            encoder,
            4,
            &[lay.n as u32, lay.rank as u32, lay.dyn_off as u32],
        );
        set_value(encoder, 5, eps);
        dispatch(encoder, (2 * lay.rank, 1), lay.n);
        encoder.set_compute_pipeline_state(&kernels.head);
        bind(
            encoder,
            &[
                &scratch.proj,
                &scratch.bc,
                &state.b_bias,
                &state.c_bias,
                &state.dt_bias,
                &state.angle,
                &scratch.coef,
                &scratch.q,
                &state.k[cur],
                &state.x[cur],
            ],
        );
        set_value(encoder, 10, &lay.dims(lay.angles));
        set_value(encoder, 11, &(lay.dyn_off as u32));
        dispatch(encoder, (lay.heads, 1), lay.n);
        encoder.set_compute_pipeline_state(&kernels.state);
        bind(
            encoder,
            &[
                &scratch.proj,
                &scratch.coef,
                &scratch.q,
                &state.k[cur],
                &state.x[cur],
                &state.k[prev],
                &state.x[prev],
                &state.mimo_x,
                &state.mimo_z,
                &state.mimo_out,
                &state.d,
                &state.ssm,
                &scratch.inner,
            ],
        );
        set_value(encoder, 13, &lay.dims(usize::from(state.pos > 0)));
        dispatch(encoder, (lay.p, lay.heads), lay.n);
        executor.encode_matmul_weight_buffers(
            encoder,
            &scratch.inner,
            1,
            lay.inner(),
            &state.mixer_proj,
            y,
            true,
        )?;
        post_dispatch_barrier(encoder);
        state.pos += 1;
        Ok(())
    }
}
