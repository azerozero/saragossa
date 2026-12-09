use super::utils::write_f32_at;
use super::*;
use crate::metal_backend::rope::create_rope_frequencies;
use crate::metal_backend::EncoderEndGuard;

// Kernels minimaux pour la chaîne synthétique : `scale` (out = in*s) et
// `add` (out = a+b). Suffisent à exercer ping-pong + scratch + accumulateur
// persistant dans UN seul command buffer (squelette de 1c).
const RESIDENT_TEST_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void resident_scale_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) { return; }
    output[i] = input[i] * scale;
}

kernel void resident_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) { return; }
    output[i] = a[i] + b[i];
}
"#;

/// Renvoie l'état résident, ou `None` proprement si aucun device Metal n'est
/// disponible (miroir des tests `metal_backend`, pour la CI sans GPU). Une
/// erreur de compilation des kernels FAIT échouer le test (pas de skip).
pub(super) fn try_state() -> Result<Option<DecodeResidentState>> {
    match Device::system_default() {
        Some(device) => Ok(Some(DecodeResidentState::new(device)?)),
        None => Ok(None),
    }
}

fn build_pipeline(device: &Device, name: &str) -> ComputePipelineState {
    let options = crate::metal_backend::compile_options(true);
    let library = device
        .new_library_with_source(RESIDENT_TEST_KERNELS, &options)
        .expect("invariant: kernels de test compilent");
    let function = library
        .get_function(name, None)
        .expect("invariant: fonction de test présente");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("invariant: pipeline de test valide")
}

fn set_f32(encoder: &metal::ComputeCommandEncoderRef, index: u64, value: f32) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<f32>() as u64,
        std::ptr::from_ref(&value).cast::<c_void>(),
    );
}

fn set_u32(encoder: &metal::ComputeCommandEncoderRef, index: u64, value: u32) {
    encoder.set_bytes(
        index,
        std::mem::size_of::<u32>() as u64,
        std::ptr::from_ref(&value).cast::<c_void>(),
    );
}

#[allow(
    unsafe_code,
    reason = "écriture d'un MTLBuffer partagé avant commit (test)"
)]
pub(super) fn seed_f32(tensor: &GpuTensor, data: &[f32]) {
    assert_eq!(tensor.len(), data.len(), "seed: longueur incohérente");
    let ptr = tensor.buffer().contents().cast::<f32>();
    assert!(!ptr.is_null(), "MTLBuffer partagé sans pointeur CPU");
    // SAFETY: buffer en StorageModeShared, dimensionné pour `data.len()` f32,
    // écrit avant tout commit ; copie de longueur exacte, sans chevauchement.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
    }
}

#[allow(
    unsafe_code,
    reason = "lecture d'un MTLBuffer partagé après wait_until_completed (test)"
)]
pub(super) fn read_f32(tensor: &GpuTensor) -> Vec<f32> {
    let ptr = tensor.buffer().contents().cast::<f32>();
    assert!(!ptr.is_null(), "MTLBuffer partagé sans pointeur CPU");
    let mut out = vec![0.0_f32; tensor.len()];
    // SAFETY: buffer en StorageModeShared dont le command buffer a terminé ;
    // copie de `len` f32 vers `out` (même longueur), sans chevauchement.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), tensor.len());
    }
    out
}

fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

pub(super) fn bf16_round_to_f32(value: f32) -> f32 {
    f32::from_bits(u32::from(f32_to_bf16_bits(value)) << 16)
}

/// Égalité de bits (zéros signés et NaN compris), longueurs vérifiées.
fn assert_bits_rows(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "longueurs");
    let bad = actual
        .iter()
        .zip(expected)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert!(bad.is_none(), "bits divergents à l'index {bad:?}");
}

#[test]
fn legacy_resident_maximum_edges_and_diagnostics() {
    use crate::oracle::assert_panics_with;
    assert_close_eps(&[], &[], 0.0);
    // f32::max ignore NaN ; la moyenne NaN n'était pas une condition d'échec.
    assert_close_eps(&[f32::NAN], &[0.0], 0.0);
    assert_close_eps(&[0.0], &[f32::NAN], 0.0);
    assert_close_eps(&[f32::INFINITY], &[f32::INFINITY], 0.0);
    assert_close_eps(&[f32::NEG_INFINITY], &[f32::NEG_INFINITY], 0.0);
    assert_close_eps(&[f32::INFINITY], &[0.0], f32::INFINITY);
    assert_panics_with("écart max 2e0 > 1e0 (mean NaN)", || {
        assert_close_eps(&[f32::NAN, 2.0], &[0.0, 0.0], 1.0);
    });
    assert_panics_with("écart max inf > 1e0 (mean inf)", || {
        assert_close_eps(&[f32::INFINITY], &[0.0], 1.0);
    });
    assert_panics_with("écart max 0e0 > NaN (mean 0e0)", || {
        assert_close_eps(&[], &[], f32::NAN);
    });
    assert_panics_with(
        "assertion `left == right` failed: longueurs différentes\n  left: 1\n right: 0",
        || assert_close_eps(&[f32::NAN], &[], 0.1),
    );
}

fn assert_close_eps(actual: &[f32], expected: &[f32], eps: f32) {
    assert_eq!(actual.len(), expected.len(), "longueurs différentes");
    let mut max_abs = 0.0_f32;
    let mut mean_abs = 0.0_f32;
    for (&actual, &expected) in actual.iter().zip(expected.iter()) {
        let delta = (actual - expected).abs();
        max_abs = max_abs.max(delta);
        mean_abs += delta;
    }
    mean_abs /= actual.len().max(1) as f32;
    assert!(
        max_abs <= eps,
        "écart max {max_abs:e} > {eps:e} (mean {mean_abs:e})"
    );
}

#[allow(
    unsafe_code,
    reason = "lecture d'un MTLBuffer partagé après wait_until_completed (test)"
)]
pub(super) fn read_bf16_as_f32(tensor: &GpuTensor) -> Vec<f32> {
    let ptr = tensor.buffer().contents().cast::<u16>();
    assert!(!ptr.is_null(), "MTLBuffer partagé sans pointeur CPU");
    let mut out = Vec::with_capacity(tensor.len());
    // SAFETY: buffer en StorageModeShared dont les écritures CPU/GPU ont fini
    // pour les tests ; lecture de `len` u16 dans les bornes du tenseur bf16.
    unsafe {
        for index in 0..tensor.len() {
            let bits = u32::from(ptr.add(index).read()) << 16;
            out.push(f32::from_bits(bits));
        }
    }
    out
}

fn dispatch(
    encoder: &metal::ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    len: usize,
) {
    let width = pipeline.thread_execution_width().max(1);
    encoder.dispatch_threads(MTLSize::new(len as u64, 1, 1), MTLSize::new(width, 1, 1));
}

// Chaîne synthétique de référence (oracle CPU) : pour chaque couche `s`,
//   next = current*s + current ;  acc += next ;  current = next.
fn cpu_oracle(input: &[f32], scales: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut current = input.to_vec();
    let mut acc = vec![0.0_f32; input.len()];
    for &scale in scales {
        let next: Vec<f32> = current.iter().map(|&x| x * scale + x).collect();
        for (slot, &value) in acc.iter_mut().zip(next.iter()) {
            *slot += value;
        }
        current = next;
    }
    (current, acc)
}

/// Dérisquage 1c : 3 « couches » résidentes (ping-pong + scratch + accumulateur
/// persistant) chaînées dans UN seul command buffer, un commit/wait, les bails
/// tenus vivants jusqu'au wait → résultat identique à l'oracle CPU.
#[test]
fn resident_three_layer_chain_matches_cpu() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let input = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
    let scales = [2.0_f32, 0.5, 3.0];
    let n = input.len();
    let (oracle_current, oracle_acc) = cpu_oracle(&input, &scales);

    let scale_pipeline = build_pipeline(state.device(), "resident_scale_f32");
    let add_pipeline = build_pipeline(state.device(), "resident_add_f32");

    // Ping-pong + accumulateur : buffers persistants distincts (jamais aliasés).
    let buf_a = state.persistent(n, GpuElement::F32)?;
    let buf_b = state.persistent(n, GpuElement::F32)?;
    let acc = state.persistent(n, GpuElement::F32)?;
    seed_f32(&buf_a, &input);
    seed_f32(&acc, &vec![0.0_f32; n]);

    let queue = state.device().new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    // Les bails sont conservés vivants jusqu'APRÈS le wait : discipline de
    // liveness du chemin résident (un scratch encodé ne doit pas être rendu
    // au pool tant que le GPU ne l'a pas consommé).
    let mut leases = Vec::new();
    let mut current = &buf_a;
    let mut other = &buf_b;
    for &scale in &scales {
        let tmp = state.scratch().lease(n, GpuElement::F32)?;
        // tmp = current * scale
        encoder.set_compute_pipeline_state(&scale_pipeline);
        encoder.set_buffer(0, Some(current.buffer()), 0);
        encoder.set_buffer(1, Some(tmp.tensor().buffer()), 0);
        set_f32(encoder, 2, scale);
        set_u32(encoder, 3, n as u32);
        dispatch(encoder, &scale_pipeline, n);
        // other = tmp + current  (résiduel → buffer ping-pong opposé)
        encoder.set_compute_pipeline_state(&add_pipeline);
        encoder.set_buffer(0, Some(tmp.tensor().buffer()), 0);
        encoder.set_buffer(1, Some(current.buffer()), 0);
        encoder.set_buffer(2, Some(other.buffer()), 0);
        set_u32(encoder, 3, n as u32);
        dispatch(encoder, &add_pipeline, n);
        // acc = acc + other  (accumulateur persistant, in-place a==out)
        encoder.set_compute_pipeline_state(&add_pipeline);
        encoder.set_buffer(0, Some(acc.buffer()), 0);
        encoder.set_buffer(1, Some(other.buffer()), 0);
        encoder.set_buffer(2, Some(acc.buffer()), 0);
        set_u32(encoder, 3, n as u32);
        dispatch(encoder, &add_pipeline, n);

        leases.push(tmp);
        std::mem::swap(&mut current, &mut other);
    }
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let gpu_current = read_f32(current);
    let gpu_acc = read_f32(&acc);
    drop(leases);

    for (idx, (gpu, cpu)) in gpu_current.iter().zip(oracle_current.iter()).enumerate() {
        assert!(
            (gpu - cpu).abs() <= 1.0e-5,
            "current[{idx}] gpu={gpu} cpu={cpu}"
        );
    }
    for (idx, (gpu, cpu)) in gpu_acc.iter().zip(oracle_acc.iter()).enumerate() {
        assert!(
            (gpu - cpu).abs() <= 1.0e-5,
            "acc[{idx}] gpu={gpu} cpu={cpu}"
        );
    }
    // 3 bails simultanément vivants → 3 slots physiques distincts (anti-aliasing).
    assert_eq!(state.scratch().slot_count(), 3);
    Ok(())
}

/// Réserve B : deux bails simultanément vivants pointent vers des buffers
/// PHYSIQUEMENT DISTINCTS ; un bail libéré rend son slot réutilisable.
#[test]
fn scratch_leases_never_alias_while_live() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let pool = state.scratch();

    let a = pool.lease(16, GpuElement::F32)?;
    let b = pool.lease(16, GpuElement::F32)?;
    assert_ne!(
        a.tensor().buffer().gpu_address(),
        b.tensor().buffer().gpu_address(),
        "deux bails vivants ne doivent jamais partager de buffer"
    );
    assert_eq!(pool.slot_count(), 2);

    // Libère `a` : son slot redevient réutilisable.
    drop(a);
    let c = pool.lease(16, GpuElement::F32)?;
    assert_eq!(
        pool.slot_count(),
        2,
        "un bail séquentiel réutilise le slot libéré (pas de nouvelle alloc)"
    );
    assert_ne!(
        b.tensor().buffer().gpu_address(),
        c.tensor().buffer().gpu_address(),
        "`c` ne doit pas aliaser `b` (toujours vivant)"
    );
    drop(b);
    drop(c);
    Ok(())
}

#[test]
fn pipeline_scratch_slots_are_physically_disjoint() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    state.prepare_pipeline_scratch(2);

    let base_address = state
        .scratch()
        .lease(16, GpuElement::F32)?
        .tensor()
        .buffer()
        .gpu_address();
    let slot_0_address = {
        let _guard = install_pipeline_scratch_slot(0);
        state
            .scratch()
            .lease(16, GpuElement::F32)?
            .tensor()
            .buffer()
            .gpu_address()
    };
    let slot_1_address = {
        let _guard = install_pipeline_scratch_slot(1);
        state
            .scratch()
            .lease(16, GpuElement::F32)?
            .tensor()
            .buffer()
            .gpu_address()
    };

    assert_ne!(base_address, slot_0_address);
    assert_ne!(base_address, slot_1_address);
    assert_ne!(slot_0_address, slot_1_address);
    Ok(())
}

/// Une taille (ou un type) différent n'est jamais servi par un slot existant.
#[test]
fn scratch_distinct_sizes_use_distinct_slots() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let pool = state.scratch();
    let small = pool.lease(8, GpuElement::F32)?;
    drop(small);
    // Même slot réutilisé pour la même taille/type.
    let small_again = pool.lease(8, GpuElement::F32)?;
    assert_eq!(pool.slot_count(), 1);
    // Taille différente → nouveau slot.
    let big = pool.lease(32, GpuElement::F32)?;
    assert_eq!(pool.slot_count(), 2);
    // Type différent à taille d'octets identique → nouveau slot.
    let typed = pool.lease(8, GpuElement::U32)?;
    assert_eq!(pool.slot_count(), 3);
    drop(small_again);
    drop(big);
    drop(typed);
    Ok(())
}

/// Les buffers persistants sont toujours des allocations distinctes.
#[test]
fn persistent_buffers_are_distinct() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let first = state.persistent(16, GpuElement::F32)?;
    let second = state.persistent(16, GpuElement::F32)?;
    assert_ne!(
        first.buffer().gpu_address(),
        second.buffer().gpu_address(),
        "deux buffers persistants ne doivent jamais partager d'allocation"
    );
    Ok(())
}

// --- 1b.1 : KV-cache full-attn résident (FullAttentionMetalState) ---

/// 1b.1 — seed (prefill) puis append (decode) : le buffer KV GPU est
/// bit-identique au `Vec<f32>` CPU append-only (l'oracle `LayerKvCache`), sur
/// les **dimensions réelles** Qwen3.6-35B-A3B full-attn (q=16, kv=2, hd=256).
/// Couvre la transition prefill → premier decode et les offsets non nuls.
#[test]
fn kv_seed_then_append_matches_cpu() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (16, 2, 256);
    let kv_dim = kv_heads * head_dim; // 512
    let capacity = 6;
    let mut kv = state.full_attention(capacity, q_heads, kv_heads, head_dim, false)?;
    assert_eq!(kv.kv_dim(), kv_dim);

    let mut cpu_keys: Vec<f32> = Vec::new();
    let mut cpu_values: Vec<f32> = Vec::new();

    // Seed prefill : 3 lignes.
    let seed_rows = 3;
    let mut seed_k = Vec::new();
    let mut seed_v = Vec::new();
    for r in 0..seed_rows {
        for c in 0..kv_dim {
            seed_k.push((r * kv_dim + c) as f32 * 0.001);
            seed_v.push((r * kv_dim + c) as f32 * -0.002 + 1.0);
        }
    }
    kv.seed(&seed_k, &seed_v, seed_rows)?;
    cpu_keys.extend_from_slice(&seed_k);
    cpu_values.extend_from_slice(&seed_v);
    assert_eq!(kv.len(), seed_rows);

    // Premiers decodes : append une ligne à la fois (offsets seed_rows·kv_dim, …).
    for r in seed_rows..(seed_rows + 2) {
        let k: Vec<f32> = (0..kv_dim)
            .map(|c| (r * kv_dim + c) as f32 * 0.003)
            .collect();
        let v: Vec<f32> = (0..kv_dim)
            .map(|c| (r * kv_dim + c) as f32 * 0.004 - 0.5)
            .collect();
        kv.append_row(&k, &v)?;
        cpu_keys.extend_from_slice(&k);
        cpu_values.extend_from_slice(&v);
    }
    assert_eq!(kv.len(), seed_rows + 2);

    // Relire les buffers résidents et comparer aux Vec CPU (lignes valides).
    let gpu_keys = read_f32(kv.keys());
    let gpu_values = read_f32(kv.values());
    let valid = kv.len() * kv_dim;
    assert_eq!(&gpu_keys[..valid], cpu_keys.as_slice());
    assert_eq!(&gpu_values[..valid], cpu_values.as_slice());
    Ok(())
}

/// C1B — seed prefill puis append decode en KV bf16 : les lignes valides sont
/// arrondies bf16 (RNE), la longueur logique reste en lignes et la taille mémoire
/// est divisée par deux.
#[test]
fn kv_bf16_seed_then_append_rounds_to_bf16() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (16, 2, 256);
    let kv_dim = kv_heads * head_dim;
    let capacity = 4;
    let mut kv = state.full_attention_bf16_for_test(capacity, q_heads, kv_heads, head_dim)?;
    assert_eq!(kv.keys().element(), GpuElement::Bf16);
    assert_eq!(kv.values().element(), GpuElement::Bf16);
    assert_eq!(kv.keys().byte_len(), capacity * kv_dim * 2);

    let seed_rows = 2;
    let seed_k: Vec<f32> = (0..seed_rows * kv_dim)
        .map(|i| (i as f32 - 333.0) * 0.0017)
        .collect();
    let seed_v: Vec<f32> = (0..seed_rows * kv_dim)
        .map(|i| (i as f32 + 17.0) * -0.0023)
        .collect();
    kv.seed(&seed_k, &seed_v, seed_rows)?;

    let row_k: Vec<f32> = (0..kv_dim).map(|i| 1.0 + i as f32 * 0.0009).collect();
    let row_v: Vec<f32> = (0..kv_dim).map(|i| -1.0 + i as f32 * 0.0011).collect();
    kv.append_row(&row_k, &row_v)?;
    assert_eq!(kv.len(), seed_rows + 1);

    let mut cpu_k = seed_k;
    cpu_k.extend_from_slice(&row_k);
    let mut cpu_v = seed_v;
    cpu_v.extend_from_slice(&row_v);
    let valid = kv.len() * kv_dim;
    let gpu_k = read_bf16_as_f32(kv.keys());
    let gpu_v = read_bf16_as_f32(kv.values());
    for (idx, (&gpu, &cpu)) in gpu_k[..valid].iter().zip(cpu_k.iter()).enumerate() {
        let expected = bf16_round_to_f32(cpu);
        assert_eq!(gpu, expected, "K bf16[{idx}] gpu={gpu} expected={expected}");
    }
    for (idx, (&gpu, &cpu)) in gpu_v[..valid].iter().zip(cpu_v.iter()).enumerate() {
        let expected = bf16_round_to_f32(cpu);
        assert_eq!(gpu, expected, "V bf16[{idx}] gpu={gpu} expected={expected}");
    }
    Ok(())
}

/// 1b.1 / R5 — l'append écrit au BON offset (les helpers 1a.5 n'écrivaient
/// qu'au début du buffer) : la 2e ligne ne clobbe pas la 1re.
#[test]
fn kv_append_writes_at_nonzero_offset() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (4, 2, 2); // jouet, kv_dim = 4
    let mut kv = state.full_attention(4, q_heads, kv_heads, head_dim, false)?;
    let row0_k = [1.0, 2.0, 3.0, 4.0];
    let row0_v = [5.0, 6.0, 7.0, 8.0];
    kv.append_row(&row0_k, &row0_v)?; // offset 0
    let row1_k = [10.0, 20.0, 30.0, 40.0];
    let row1_v = [50.0, 60.0, 70.0, 80.0];
    kv.append_row(&row1_k, &row1_v)?; // offset kv_dim = 4 (NON nul)

    let gpu_keys = read_f32(kv.keys());
    let gpu_values = read_f32(kv.values());
    assert_eq!(&gpu_keys[0..4], &row0_k);
    assert_eq!(&gpu_keys[4..8], &row1_k);
    assert_eq!(&gpu_values[0..4], &row0_v);
    assert_eq!(&gpu_values[4..8], &row1_v);
    Ok(())
}

/// 1b.1 / R5 — overflow : capacité == prefill_len, puis append → `InferError`
/// (pas de corruption silencieuse).
#[test]
fn kv_overflow_at_capacity_errors() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (4, 2, 2);
    let kv_dim = kv_heads * head_dim;
    let prefill_len = 3;
    let mut kv = state.full_attention(prefill_len, q_heads, kv_heads, head_dim, false)?;
    let seed: Vec<f32> = (0..prefill_len * kv_dim).map(|i| i as f32).collect();
    kv.seed(&seed, &seed, prefill_len)?;
    assert_eq!(kv.len(), kv.capacity());
    let row = vec![0.0_f32; kv_dim];
    assert!(
        kv.append_row(&row, &row).is_err(),
        "append au-delà de la capacité doit échouer"
    );
    Ok(())
}

/// 1b.1 / R4 — la GQA exige q_heads multiple de kv_heads.
#[test]
fn full_attention_state_rejects_non_multiple_gqa() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    assert!(
        state.full_attention(4, 3, 2, 8, false).is_err(),
        "q_heads=3 non multiple de kv_heads=2 doit être rejeté"
    );
    Ok(())
}

// --- 1b.2 : kernel d'attention decode single-query (attention_decode) ---

/// Données pseudo-aléatoires déterministes dans `[-0.1, 0.1]` (pas de crate
/// rand ; reproductible). Garde des produits scalaires modérés (softmax sain).
pub(super) fn pseudo(seed: usize) -> f32 {
    let x = (seed.wrapping_mul(2_654_435_761) ^ 0x9E37_79B9) % 1000;
    (x as f32 / 1000.0 - 0.5) * 0.2
}

fn gemma_tail_value(seed: usize, index: usize, scale: f32) -> f32 {
    let mixed = seed
        .wrapping_mul(1_103_515_245)
        .wrapping_add(index.wrapping_mul(12_345))
        ^ 0xA5A5_9669;
    (((mixed % 2001) as f32 / 1000.0) - 1.0) * scale
}

fn gemma_tail_weight(rows: usize, cols: usize, seed: usize, scale: f32) -> Result<crate::Tensor> {
    crate::Tensor::from_vec(
        vec![rows, cols],
        (0..rows * cols)
            .map(|idx| gemma_tail_value(seed, idx, scale))
            .collect(),
    )
}

fn gemma_tail_norm(hidden: usize, seed: usize) -> Result<crate::Tensor> {
    crate::Tensor::from_vec(
        vec![hidden],
        (0..hidden)
            .map(|idx| 0.75 + gemma_tail_value(seed, idx, 0.18).abs())
            .collect(),
    )
}

fn gemma_tail_affine_weight(
    rows: usize,
    cols: usize,
    seed: usize,
    scale: f32,
) -> Result<crate::AffineQuantizedTensor> {
    let bits = 8_usize;
    let values_per_word = 32 / bits;
    if !cols.is_multiple_of(values_per_word) {
        return Err(InferError::Dimension(format!(
            "fixture affine cols={cols} non multiple de {values_per_word}"
        )));
    }
    let packed_cols = cols / values_per_word;
    let group_size = cols;
    let groups = cols / group_size;
    let mut packed = Vec::with_capacity(rows * packed_cols);
    for row in 0..rows {
        for word in 0..packed_cols {
            let mut value = 0_u32;
            for lane in 0..values_per_word {
                let col = word * values_per_word + lane;
                let quant = ((seed + row * 17 + col * 31 + lane * 7) % 23 + 3) as u32;
                value |= quant << (lane * bits);
            }
            packed.push(value);
        }
    }
    let scales = crate::Tensor::from_vec(
        vec![rows, groups],
        (0..rows * groups)
            .map(|idx| bf16_round_to_f32(scale * (0.7 + ((seed + idx) % 5) as f32 * 0.05)))
            .collect(),
    )?;
    let biases = crate::Tensor::from_vec(
        vec![rows, groups],
        (0..rows * groups)
            .map(|idx| bf16_round_to_f32(gemma_tail_value(seed + 97, idx, scale * 3.0)))
            .collect(),
    )?;
    crate::AffineQuantizedTensor::new(
        &[rows, packed_cols],
        packed,
        scales,
        biases,
        group_size,
        bits,
    )
}

fn gemma_moe_experts(
    experts: usize,
    hidden: usize,
    inter: usize,
    seed: usize,
) -> Result<Vec<crate::GatedMlp>> {
    let mut out = Vec::with_capacity(experts);
    for expert in 0..experts {
        let gate = gemma_tail_affine_weight(inter, hidden, seed + expert * 101 + 1, 0.0035)?;
        let up = gemma_tail_affine_weight(inter, hidden, seed + expert * 101 + 17, 0.003)?;
        let down = gemma_tail_affine_weight(hidden, inter, seed + expert * 101 + 41, 0.0025)?;
        out.push(
            crate::GatedMlp::new(
                crate::Linear::new_quantized(gate, None)?,
                crate::Linear::new_quantized(up, None)?,
                crate::Linear::new_quantized(down, None)?,
            )
            .with_activation(crate::Activation::GeluTanh),
        );
    }
    Ok(out)
}

fn gemma_moe_router_weight(experts: usize, hidden: usize, seed: usize) -> Result<crate::Tensor> {
    crate::Tensor::from_vec(
        vec![experts, hidden],
        (0..experts * hidden)
            .map(|idx| {
                let expert = idx / hidden;
                let col = idx % hidden;
                let diagonal = if col == expert % hidden { 0.11 } else { 0.0 };
                gemma_tail_value(seed + expert * 13, col, 0.18) + diagonal - expert as f32 * 0.007
            })
            .collect(),
    )
}

#[derive(Clone, Copy)]
struct GemmaTailCase {
    rows: usize,
    hidden: usize,
    inter: usize,
    seed: usize,
    embed_scale: f32,
    layer_scalar: f32,
}

fn run_gemma_dense_tail_case(case: GemmaTailCase) -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let executor = MetalExecutor::new()?;
    let eps = 1.0e-6_f32;
    let hidden_data: Vec<f32> = (0..case.rows * case.hidden)
        .map(|idx| gemma_tail_value(case.seed, idx, 0.7) * case.embed_scale)
        .collect();
    let hidden = crate::Tensor::from_vec(vec![case.rows, case.hidden], hidden_data.clone())?;
    let pre_norm = gemma_tail_norm(case.hidden, case.seed + 11)?;
    let post_norm = gemma_tail_norm(case.hidden, case.seed + 23)?;
    let gate_weight = gemma_tail_weight(case.inter, case.hidden, case.seed + 31, 0.09)?;
    let up_weight = gemma_tail_weight(case.inter, case.hidden, case.seed + 43, 0.08)?;
    let down_weight = gemma_tail_weight(case.hidden, case.inter, case.seed + 59, 0.07)?;
    let mlp = crate::GatedMlp::new(
        crate::Linear::new(gate_weight.clone(), None)?,
        crate::Linear::new(up_weight.clone(), None)?,
        crate::Linear::new(down_weight.clone(), None)?,
    )
    .with_activation(crate::Activation::GeluTanh);

    let ffn_input = crate::rms_norm(&hidden, &pre_norm, eps)?;
    let ffn_out = mlp.forward_with_runtime(&ffn_input, crate::ForwardRuntime::metal(&executor))?;
    let ffn_normed = crate::rms_norm(&ffn_out, &post_norm, eps)?;
    let oracle = hidden
        .add(&ffn_normed)?
        .map(|value| value * case.layer_scalar);

    let hidden_buf = state.persistent(case.rows * case.hidden, GpuElement::F32)?;
    write_f32_at(&hidden_buf, 0, &hidden_data)?;
    let out_buf = state.persistent(case.rows * case.hidden, GpuElement::F32)?;
    let pre_norm_buf = executor.cached_buffer_from_f32(pre_norm.data(), "gemma_tail_pre_norm")?;
    let post_norm_buf =
        executor.cached_buffer_from_f32(post_norm.data(), "gemma_tail_post_norm")?;
    let gate_proj = executor.resolve_linear_weight_buffers(
        &crate::LinearWeight::Dense(gate_weight),
        "gemma_tail_gate",
    )?;
    let up_proj = executor
        .resolve_linear_weight_buffers(&crate::LinearWeight::Dense(up_weight), "gemma_tail_up")?;
    let down_proj = executor.resolve_linear_weight_buffers(
        &crate::LinearWeight::Dense(down_weight),
        "gemma_tail_down",
    )?;

    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let mut owned = Vec::new();
    state.encode_gemma_dense_tail(
        &executor,
        encoder,
        &mut owned,
        hidden_buf.buffer(),
        out_buf.buffer(),
        case.rows,
        case.hidden,
        eps,
        &gate_proj,
        &up_proj,
        &down_proj,
        GemmaDenseTailWeights {
            pre_feedforward_norm: &pre_norm_buf,
            post_feedforward_norm: &post_norm_buf,
            layer_scalar: Some(case.layer_scalar),
        },
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let gpu = read_f32(&out_buf);
    // Near-tie documenté : l'oracle per-op garde RMSNorm et gelu_tanh côté CPU,
    // alors que cette brique résidente les évalue dans Metal (réductions par
    // threadgroup + fast-math `tanh`). Les écarts attendus restent au niveau ULP.
    assert_close_eps(&gpu, oracle.data(), 2.0e-5);
    Ok(())
}

/// Phase 1 Gemma : le tail dense résident reproduit l'oracle per-op générique.
#[test]
fn gemma_dense_tail_resident_matches_per_op_oracle() -> Result<()> {
    for case in [
        GemmaTailCase {
            rows: 1,
            hidden: 4,
            inter: 6,
            seed: 3,
            embed_scale: 1.75,
            layer_scalar: 0.95,
        },
        GemmaTailCase {
            rows: 2,
            hidden: 8,
            inter: 10,
            seed: 17,
            embed_scale: 2.25,
            layer_scalar: 1.1,
        },
        GemmaTailCase {
            rows: 3,
            hidden: 16,
            inter: 12,
            seed: 29,
            embed_scale: 0.85,
            layer_scalar: 0.8,
        },
    ] {
        run_gemma_dense_tail_case(case)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct GemmaMoeTailCase {
    hidden: usize,
    inter: usize,
    experts: usize,
    top_k: usize,
    seed: usize,
    embed_scale: f32,
    layer_scalar: f32,
}

fn run_gemma_moe_tail_case(case: GemmaMoeTailCase) -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let executor = MetalExecutor::new()?;
    let eps = 1.0e-6_f32;
    let hidden_data: Vec<f32> = (0..case.hidden)
        .map(|idx| gemma_tail_value(case.seed, idx, 0.55) * case.embed_scale)
        .collect();
    let hidden = crate::Tensor::from_vec(vec![1, case.hidden], hidden_data.clone())?;
    let pre_norm = gemma_tail_norm(case.hidden, case.seed + 211)?;
    let post_norm = gemma_tail_norm(case.hidden, case.seed + 223)?;
    let router_weight = gemma_moe_router_weight(case.experts, case.hidden, case.seed + 239)?;
    let router = crate::Linear::new(router_weight, None)?;
    let experts = gemma_moe_experts(case.experts, case.hidden, case.inter, case.seed + 251)?;
    let moe = crate::MoeMlp::new(router.clone(), experts.clone(), None, None, case.top_k)?;

    let ffn_input = crate::rms_norm(&hidden, &pre_norm, eps)?;
    let moe_out = moe.forward_with_runtime(&ffn_input, crate::ForwardRuntime::cpu())?;
    let ffn_normed = crate::rms_norm(&moe_out, &post_norm, eps)?;
    let oracle = hidden
        .add(&ffn_normed)?
        .map(|value| value * case.layer_scalar);

    let hidden_buf = state.persistent(case.hidden, GpuElement::F32)?;
    write_f32_at(&hidden_buf, 0, &hidden_data)?;
    let out_buf = state.persistent(case.hidden, GpuElement::F32)?;
    let pre_norm_buf =
        executor.cached_buffer_from_f32(pre_norm.data(), "gemma_moe_tail_pre_norm")?;
    let post_norm_buf =
        executor.cached_buffer_from_f32(post_norm.data(), "gemma_moe_tail_post_norm")?;
    let moe_weights = executor.resolve_moe_routed_weights(&router, &experts)?;

    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let mut owned = Vec::new();
    state.encode_gemma_moe_tail(
        &executor,
        encoder,
        &mut owned,
        hidden_buf.buffer(),
        out_buf.buffer(),
        case.hidden,
        eps,
        GemmaMoeTailWeights {
            pre_feedforward_norm: &pre_norm_buf,
            post_feedforward_norm: &post_norm_buf,
            layer_scalar: Some(case.layer_scalar),
            moe: &moe_weights,
            top_k: case.top_k,
        },
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let gpu = read_f32(&out_buf);
    // Near-tie documenté : l'oracle per-op générique garde le routage MoE et
    // GeGLU en CPU f32 ; le résident évalue top-k softmax, GeGLU tanh et RMSNorm
    // dans Metal (fast-math + réductions threadgroup, scales/biases bf16).
    assert_close_eps(&gpu, oracle.data(), 5.0e-5);
    Ok(())
}

/// Phase 1b Gemma : le tail MoE routed résident reproduit l'oracle per-op.
#[test]
fn gemma_moe_tail_resident_matches_per_op_oracle() -> Result<()> {
    for case in [
        GemmaMoeTailCase {
            hidden: 4,
            inter: 4,
            experts: 3,
            top_k: 2,
            seed: 5,
            embed_scale: 1.6,
            layer_scalar: 0.92,
        },
        GemmaMoeTailCase {
            hidden: 8,
            inter: 4,
            experts: 4,
            top_k: 2,
            seed: 23,
            embed_scale: 2.05,
            layer_scalar: 1.08,
        },
        GemmaMoeTailCase {
            hidden: 8,
            inter: 8,
            experts: 5,
            top_k: 3,
            seed: 41,
            embed_scale: 0.9,
            layer_scalar: 0.83,
        },
    ] {
        run_gemma_moe_tail_case(case)?;
    }
    Ok(())
}

/// Le tail parallèle Gemma 4 du decode résident reproduit la référence CPU.
#[test]
fn gemma_parallel_tail_decode_resident_matches_cpu() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    const HIDDEN: usize = 4;
    const DENSE_INTER: usize = 6;
    const MOE_INTER: usize = 4;
    const EXPERTS: usize = 2;
    const TOP_K: usize = 1;
    const EPS: f32 = 1.0e-6;
    const LAYER_SCALE: f32 = 0.93;

    let executor = MetalExecutor::new()?;
    let hidden = crate::Tensor::row(vec![0.8, -0.4, 0.3, -0.2])?;
    let pre_ffn = gemma_tail_norm(HIDDEN, 311)?;
    let post_ffn_1 = gemma_tail_norm(HIDDEN, 313)?;
    let pre_ffn_2 = crate::Tensor::from_vec(vec![HIDDEN], vec![0.05, 4.0, 0.05, 0.05])?;
    let post_ffn_2 = gemma_tail_norm(HIDDEN, 317)?;
    let post_ffn = gemma_tail_norm(HIDDEN, 331)?;
    let router_norm = crate::Tensor::from_vec(vec![HIDDEN], vec![1.0; HIDDEN])?;
    let per_expert_scale = crate::Tensor::from_vec(vec![EXPERTS], vec![1.0, 1.0])?;
    let dense_gate_weight = gemma_tail_weight(DENSE_INTER, HIDDEN, 337, 0.09)?;
    let dense_up_weight = gemma_tail_weight(DENSE_INTER, HIDDEN, 347, 0.08)?;
    let dense_down_weight = gemma_tail_weight(HIDDEN, DENSE_INTER, 349, 0.07)?;
    let dense = crate::GatedMlp::new(
        crate::Linear::new(dense_gate_weight.clone(), None)?,
        crate::Linear::new(dense_up_weight.clone(), None)?,
        crate::Linear::new(dense_down_weight.clone(), None)?,
    )
    .with_activation(crate::Activation::GeluTanh);
    let router = crate::Linear::new(
        crate::Tensor::from_vec(
            vec![EXPERTS, HIDDEN],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        )?,
        None,
    )?;
    let experts = gemma_moe_experts(EXPERTS, HIDDEN, MOE_INTER, 353)?;
    let moe = crate::MoeMlp::new(router.clone(), experts.clone(), None, None, TOP_K)?
        .with_router_norm(router_norm.clone(), EPS)
        .with_per_expert_scale(per_expert_scale.clone());

    let dense_input = crate::rms_norm(&hidden, &pre_ffn, EPS)?;
    let dense_raw = dense.forward_with_runtime(&dense_input, crate::ForwardRuntime::cpu())?;
    let dense_out = crate::rms_norm(&dense_raw, &post_ffn_1, EPS)?;
    let moe_input = crate::rms_norm(&hidden, &pre_ffn_2, EPS)?;
    let moe_raw =
        moe.forward_with_router_source(&moe_input, &hidden, crate::ForwardRuntime::cpu())?;
    let moe_out = crate::rms_norm(&moe_raw, &post_ffn_2, EPS)?;
    let ffn_out = dense_out.add(&moe_out)?;
    let ffn_normed = crate::rms_norm(&ffn_out, &post_ffn, EPS)?;
    let oracle = hidden.add(&ffn_normed)?.map(|value| value * LAYER_SCALE);

    let hidden_buf = state.persistent(HIDDEN, GpuElement::F32)?;
    write_f32_at(&hidden_buf, 0, hidden.data())?;
    let out_buf = state.persistent(HIDDEN, GpuElement::F32)?;
    let pre_ffn_buf = executor.cached_buffer_from_f32(pre_ffn.data(), "decode_parallel_pre_ffn")?;
    let post_ffn_1_buf =
        executor.cached_buffer_from_f32(post_ffn_1.data(), "decode_parallel_post_ffn_1")?;
    let pre_ffn_2_buf =
        executor.cached_buffer_from_f32(pre_ffn_2.data(), "decode_parallel_pre_ffn_2")?;
    let post_ffn_2_buf =
        executor.cached_buffer_from_f32(post_ffn_2.data(), "decode_parallel_post_ffn_2")?;
    let post_ffn_buf =
        executor.cached_buffer_from_f32(post_ffn.data(), "decode_parallel_post_ffn")?;
    let router_norm_buf =
        executor.cached_buffer_from_f32(router_norm.data(), "decode_parallel_router_norm")?;
    let per_expert_scale_buf = executor
        .cached_buffer_from_f32(per_expert_scale.data(), "decode_parallel_per_expert_scale")?;
    let dense_gate_proj = executor.resolve_linear_weight_buffers(
        &crate::LinearWeight::Dense(dense_gate_weight),
        "decode_parallel_dense_gate",
    )?;
    let dense_up_proj = executor.resolve_linear_weight_buffers(
        &crate::LinearWeight::Dense(dense_up_weight),
        "decode_parallel_dense_up",
    )?;
    let dense_down_proj = executor.resolve_linear_weight_buffers(
        &crate::LinearWeight::Dense(dense_down_weight),
        "decode_parallel_dense_down",
    )?;
    let moe_weights = executor.resolve_moe_routed_weights(&router, &experts)?;

    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let mut owned = Vec::new();
    state.encode_gemma_parallel_moe_tail(
        &executor,
        encoder,
        &mut owned,
        hidden_buf.buffer(),
        out_buf.buffer(),
        1,
        HIDDEN,
        EPS,
        GemmaParallelMoeTailWeights {
            dense_gate_proj: &dense_gate_proj,
            dense_up_proj: &dense_up_proj,
            dense_down_proj: &dense_down_proj,
            pre_feedforward_norm: &pre_ffn_buf,
            post_feedforward_norm_1: &post_ffn_1_buf,
            moe: &moe_weights,
            top_k: TOP_K,
            router_norm: Some((&router_norm_buf, EPS)),
            per_expert_scale: Some(&per_expert_scale_buf),
            pre_feedforward_norm_2: &pre_ffn_2_buf,
            post_feedforward_norm_2: &post_ffn_2_buf,
            post_feedforward_norm: &post_ffn_buf,
            layer_scalar: Some(LAYER_SCALE),
            dense_inter_dim: DENSE_INTER,
        },
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    assert_close_eps(&read_f32(&out_buf), oracle.data(), 3.0e-5);
    Ok(())
}

/// Oracle CPU : réplique EXACTEMENT `cached_attention_one` (decoder.rs:2158) —
/// GQA `kv_head = q_head / (q_heads/kv_heads)`, scale `1/√head_dim`, softmax
/// causal sur `0..len`, somme pondérée des valeurs.
fn cpu_attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    len: usize,
) -> Vec<f32> {
    cpu_attention_windowed(q, keys, values, q_heads, kv_heads, head_dim, len, 0)
}

#[allow(
    clippy::too_many_arguments,
    reason = "oracle CPU de test: tenseurs, dimensions et fenêtre doivent rester explicites"
)]
fn cpu_attention_windowed(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    len: usize,
    window_start: usize,
) -> Vec<f32> {
    let kv_dim = kv_heads * head_dim;
    let group = q_heads / kv_heads;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; q_heads * head_dim];
    for qh in 0..q_heads {
        let kvh = qh / group;
        let qs = qh * head_dim;
        let ks = kvh * head_dim;
        let mut scores = vec![0.0_f32; len - window_start];
        for (offset, score) in scores.iter_mut().enumerate() {
            let r = window_start + offset;
            let kstart = r * kv_dim + ks;
            let mut dot = 0.0_f32;
            for c in 0..head_dim {
                dot += q[qs + c] * keys[kstart + c];
            }
            *score = dot * scale;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for score in scores.iter_mut() {
            *score = (*score - max).exp();
            sum += *score;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for score in scores.iter_mut() {
            *score *= inv;
        }
        for (offset, &prob) in scores.iter().enumerate() {
            let r = window_start + offset;
            let vstart = r * kv_dim + ks;
            for c in 0..head_dim {
                out[qs + c] += prob * values[vstart + c];
            }
        }
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "oracle CPU de test: tenseurs et paramètres RoPE doivent rester explicites"
)]
fn cpu_rms_norm_rope_heads_at(
    input: &[f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    rope_dims: usize,
    position: usize,
    eps: f32,
    theta: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_heads * head_dim];
    for head in 0..num_heads {
        let start = head * head_dim;
        let sumsq: f32 = (0..head_dim)
            .map(|c| input[start + c] * input[start + c])
            .sum();
        let inv_rms = 1.0 / ((sumsq / head_dim as f32) + eps).sqrt();
        let normed: Vec<f32> = (0..head_dim)
            .map(|c| input[start + c] * inv_rms * weight[c])
            .collect();
        out[start..start + head_dim].copy_from_slice(&crate::rope::reference_rotate_half(
            &normed, rope_dims, head_dim, theta, position,
        ));
    }
    out
}

fn run_gemma4_global_attention_decode_case(prefill_len: usize, seed: usize) -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (4_usize, 2_usize, 16_usize);
    let rope_dims = head_dim / 4;
    let kv_dim = kv_heads * head_dim;
    let (eps, theta) = (1.0e-6_f32, 1_000_000.0_f32);
    let q_norm: Vec<f32> = (0..head_dim)
        .map(|i| 0.7 + pseudo(seed + 11 * i).abs())
        .collect();
    let k_norm: Vec<f32> = (0..head_dim)
        .map(|i| 0.8 + pseudo(seed + 17 * i).abs())
        .collect();

    let mut prefill_keys = Vec::with_capacity(prefill_len * kv_dim);
    let mut prefill_values = Vec::with_capacity(prefill_len * kv_dim);
    for row in 0..prefill_len {
        let k_raw: Vec<f32> = (0..kv_dim).map(|i| pseudo(seed + row * 131 + i)).collect();
        let v_raw: Vec<f32> = (0..kv_dim)
            .map(|i| pseudo(seed + 10_000 + row * 137 + i))
            .collect();
        prefill_keys.extend(cpu_rms_norm_rope_heads_at(
            &k_raw, &k_norm, kv_heads, head_dim, rope_dims, row, eps, theta,
        ));
        prefill_values.extend(v_raw);
    }

    let position = prefill_len;
    let q_raw: Vec<f32> = (0..q_heads * head_dim)
        .map(|i| pseudo(seed + 20_000 + i))
        .collect();
    let k_raw: Vec<f32> = (0..kv_dim).map(|i| pseudo(seed + 30_000 + i)).collect();
    let v_raw: Vec<f32> = (0..kv_dim).map(|i| pseudo(seed + 40_000 + i)).collect();
    let q_cpu = cpu_rms_norm_rope_heads_at(
        &q_raw, &q_norm, q_heads, head_dim, rope_dims, position, eps, theta,
    );
    let k_cpu = cpu_rms_norm_rope_heads_at(
        &k_raw, &k_norm, kv_heads, head_dim, rope_dims, position, eps, theta,
    );
    let q_gpu = state.rms_norm_rope_decode(
        &q_raw, &q_norm, q_heads, head_dim, rope_dims, head_dim, position, eps, theta,
    )?;
    let k_gpu = state.rms_norm_rope_decode(
        &k_raw, &k_norm, kv_heads, head_dim, rope_dims, head_dim, position, eps, theta,
    )?;

    let mut kv = state.full_attention(prefill_len + 1, q_heads, kv_heads, head_dim, false)?;
    kv.seed(&prefill_keys, &prefill_values, prefill_len)?;
    kv.append_row(&k_gpu, &v_raw)?;
    let gpu = kv.attention_decode(&q_gpu)?;

    let mut keys = prefill_keys;
    keys.extend(k_cpu);
    let mut values = prefill_values;
    values.extend(v_raw);
    let cpu = cpu_attention(
        &q_cpu,
        &keys,
        &values,
        q_heads,
        kv_heads,
        head_dim,
        prefill_len + 1,
    );
    assert_eq!(gpu.len(), cpu.len());

    let mut max_abs = 0.0_f32;
    let mut mean_abs = 0.0_f32;
    for (g, c) in gpu.iter().zip(cpu.iter()) {
        let delta = (g - c).abs();
        max_abs = max_abs.max(delta);
        mean_abs += delta;
    }
    mean_abs /= gpu.len() as f32;
    // Le chemin résident utilise fast-math Metal et une réduction SDPA GPU dont
    // l'ordre diffère de l'oracle CPU. Les cas ci-dessous restent typiquement
    // sous 1e-6 ; 1e-4/1e-5 laisse de la marge cross-GPU sans couvrir une erreur
    // de position RoPE, de GQA ou de rope_dims (observée à >1e-2).
    assert!(
        max_abs <= 1.0e-4,
        "gemma4 global prefill={prefill_len} seed={seed}: max_abs={max_abs:e} > 1e-4"
    );
    assert!(
        mean_abs <= 1.0e-5,
        "gemma4 global prefill={prefill_len} seed={seed}: mean_abs={mean_abs:e} > 1e-5"
    );
    Ok(())
}

/// Phase 2a Gemma 4 : attention globale decode résidente avec `head_dim` réduit
/// et RoPE partiel 0.25, KV seedé depuis un préfill court.
#[test]
fn gemma4_global_attention_decode_resident_matches_per_op_oracle() -> Result<()> {
    for (prefill_len, seed) in [(1_usize, 3_usize), (4, 19), (9, 41)] {
        run_gemma4_global_attention_decode_case(prefill_len, seed)?;
    }
    Ok(())
}

fn run_gemma4_sliding_attention_decode_case(position: usize, seed: usize) -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim, window) = (4_usize, 2_usize, 256_usize, 4_usize);
    let len = position + 1;
    let window_start = len.saturating_sub(window);
    let kv_dim = kv_heads * head_dim;
    let (eps, theta) = (1.0e-6_f32, 10_000.0_f32);
    let q_norm: Vec<f32> = (0..head_dim)
        .map(|i| 0.75 + pseudo(seed + 7 * i).abs())
        .collect();
    let k_norm: Vec<f32> = (0..head_dim)
        .map(|i| 0.8 + pseudo(seed + 11 * i).abs())
        .collect();
    let q_raw: Vec<f32> = (0..q_heads * head_dim)
        .map(|i| pseudo(seed + 20_000 + i))
        .collect();
    let q = state.rms_norm_rope_decode(
        &q_raw, &q_norm, q_heads, head_dim, head_dim, head_dim, position, eps, theta,
    )?;

    let mut keys = Vec::with_capacity(len * kv_dim);
    let mut values = Vec::with_capacity(len * kv_dim);
    for row in 0..len {
        let k_raw: Vec<f32> = (0..kv_dim).map(|i| pseudo(seed + row * 521 + i)).collect();
        keys.extend(cpu_rms_norm_rope_heads_at(
            &k_raw, &k_norm, kv_heads, head_dim, head_dim, row, eps, theta,
        ));
        values.extend((0..kv_dim).map(|i| {
            let base = pseudo(seed + 50_000 + row * 523 + i);
            if row < window_start {
                base + 2.0
            } else {
                base
            }
        }));
    }

    let mut kv = state.full_attention(len, q_heads, kv_heads, head_dim, false)?;
    kv.seed(&keys, &values, len)?;
    let gpu = kv.attention_decode_windowed(&q, window_start)?;
    let oracle = cpu_attention_windowed(
        &q,
        &keys,
        &values,
        q_heads,
        kv_heads,
        head_dim,
        len,
        window_start,
    );
    let unwindowed = cpu_attention(&q, &keys, &values, q_heads, kv_heads, head_dim, len);
    let max_abs = gpu
        .iter()
        .zip(&oracle)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    let mean_abs = gpu
        .iter()
        .zip(&oracle)
        .map(|(actual, expected)| (actual - expected).abs())
        .sum::<f32>()
        / gpu.len() as f32;
    // La réduction Metal additionne les 256 composantes en arbre, tandis que
    // l'oracle les additionne en série. Cette différence f32 atteint ~1e-5 sur
    // les seeds ci-dessous ; 2e-4 (max) / 2e-5 (moyenne) couvre les near-ties
    // cross-GPU sans masquer l'inclusion d'une ancienne ligne (écart > 1e-2).
    assert!(
        max_abs <= 2.0e-4,
        "sliding position={position} seed={seed}: max_abs={max_abs:e}"
    );
    assert!(
        mean_abs <= 2.0e-5,
        "sliding position={position} seed={seed}: mean_abs={mean_abs:e}"
    );
    if window_start > 0 {
        let excluded_delta = oracle
            .iter()
            .zip(&unwindowed)
            .map(|(windowed, full)| (windowed - full).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            excluded_delta > 1.0e-2,
            "fixture non discriminante: delta={excluded_delta:e}"
        );
    }
    Ok(())
}

/// Phase 2b Gemma 4 : GQA, q/k norm, RoPE complet et KV plus long que la fenêtre.
#[test]
fn gemma4_sliding_attention_decode_resident_matches_windowed_oracle() -> Result<()> {
    for (position, seed) in [(1_usize, 5_usize), (4, 23), (8, 47)] {
        run_gemma4_sliding_attention_decode_case(position, seed)?;
    }
    Ok(())
}

/// `window_start=0` emprunte exactement le chemin historique flash/2-pass.
#[test]
fn attention_decode_window_start_zero_is_byte_exact() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    for seed in [13_usize, 37, 71] {
        let (q_heads, kv_heads, head_dim, len) = (4_usize, 2_usize, 256_usize, 7_usize);
        let kv_dim = kv_heads * head_dim;
        let keys: Vec<f32> = (0..len * kv_dim).map(|i| pseudo(seed + i)).collect();
        let values: Vec<f32> = (0..len * kv_dim)
            .map(|i| pseudo(seed + 10_000 + i))
            .collect();
        let q: Vec<f32> = (0..q_heads * head_dim)
            .map(|i| pseudo(seed + 20_000 + i))
            .collect();
        let mut kv = state.full_attention(len, q_heads, kv_heads, head_dim, false)?;
        kv.seed(&keys, &values, len)?;
        assert_eq!(
            kv.attention_decode(&q)?,
            kv.attention_decode_windowed(&q, 0)?
        );
    }
    Ok(())
}

/// Non-régression Qwen : head_dim/RoPE uniformes (`rope_dims=head_dim`) sur le
/// chemin full-attn résident. Avec une seule ligne KV, softmax vaut exactement 1,
/// donc le contexte doit être byte-identique à l'oracle.
#[test]
fn qwen_uniform_attention_decode_resident_is_byte_exact_single_key() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (4_usize, 2_usize, 16_usize);
    let rope_dims = head_dim;
    let kv_dim = kv_heads * head_dim;
    let (eps, theta, position) = (1.0e-6_f32, 10_000.0_f32, 7_usize);
    let q_norm = vec![1.0_f32; head_dim];
    let k_norm = vec![1.0_f32; head_dim];
    let q_raw: Vec<f32> = (0..q_heads * head_dim)
        .map(|i| pseudo(50_000 + i))
        .collect();
    let k_raw: Vec<f32> = (0..kv_dim).map(|i| pseudo(60_000 + i)).collect();
    let value: Vec<f32> = (0..kv_dim).map(|i| pseudo(70_000 + i)).collect();
    let q = state.rms_norm_rope_decode(
        &q_raw, &q_norm, q_heads, head_dim, rope_dims, head_dim, position, eps, theta,
    )?;
    let k = state.rms_norm_rope_decode(
        &k_raw, &k_norm, kv_heads, head_dim, rope_dims, head_dim, position, eps, theta,
    )?;

    let mut kv = state.full_attention(1, q_heads, kv_heads, head_dim, false)?;
    kv.append_row(&k, &value)?;
    let gpu = kv.attention_decode(&q)?;
    let cpu = cpu_attention(&q, &k, &value, q_heads, kv_heads, head_dim, 1);
    assert_eq!(gpu, cpu);
    Ok(())
}

/// Différentiel GPU vs CPU pour une longueur de KV donnée, sur les dimensions
/// RÉELLES Qwen3.6-35B-A3B full-attn (q=16, kv=2, hd=256). Tolérance numérique
/// (le kernel change l'ordre de réduction f32 du produit scalaire — réserve E).
fn run_attention_case(len: usize) -> Result<()> {
    run_attention_case_with_dims(len, 16, 2, 256)
}

fn run_attention_case_with_dims(
    len: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let kv_dim = kv_heads * head_dim;
    let mut kv = state.full_attention(len, q_heads, kv_heads, head_dim, false)?;
    let keys: Vec<f32> = (0..len * kv_dim).map(pseudo).collect();
    let values: Vec<f32> = (0..len * kv_dim).map(|i| pseudo(i + 7)).collect();
    kv.seed(&keys, &values, len)?;

    let q_dim = q_heads * head_dim;
    let q_data: Vec<f32> = (0..q_dim).map(|i| pseudo(i + 99)).collect();

    let gpu = kv.attention_decode(&q_data)?;
    let cpu = cpu_attention(&q_data, &keys, &values, q_heads, kv_heads, head_dim, len);
    assert_eq!(gpu.len(), cpu.len());

    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f32;
    for (g, c) in gpu.iter().zip(cpu.iter()) {
        let delta = (g - c).abs();
        max_abs = max_abs.max(delta);
        sum_abs += delta;
    }
    let mean_abs = sum_abs / gpu.len() as f32;
    // Résidus mesurés (Apple GPU, ce matériel) : len=1 → 0 (bit-exact) ;
    // len=64 → max 7.5e-9 ; len=257 → max 4.7e-9. Seuls l'ordre de réduction
    // f32 du produit scalaire diffère du CPU (réserve E). Bornes ci-dessous =
    // garde-fou de régression (≈4 ordres sous un vrai bug), robuste cross-GPU.
    assert!(max_abs <= 1.0e-4, "len={len}: max_abs={max_abs:e} > 1e-4");
    assert!(
        mean_abs <= 1.0e-5,
        "len={len}: mean_abs={mean_abs:e} > 1e-5"
    );
    Ok(())
}

/// Même différentiel que `run_attention_case`, mais avec KV résident bf16. L'oracle
/// CPU lit des K/V arrondis bf16, donc l'écart toléré couvre seulement l'ordre de
/// réduction GPU/CPU et le fast-math de l'exponentielle.
fn run_attention_case_bf16(len: usize) -> Result<()> {
    run_attention_case_bf16_with_dims(len, 16, 2, 256)
}

fn run_attention_case_bf16_with_dims(
    len: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let kv_dim = kv_heads * head_dim;
    let mut kv = state.full_attention_bf16_for_test(len, q_heads, kv_heads, head_dim)?;
    let keys: Vec<f32> = (0..len * kv_dim).map(pseudo).collect();
    let values: Vec<f32> = (0..len * kv_dim).map(|i| pseudo(i + 7)).collect();
    kv.seed(&keys, &values, len)?;

    let q_dim = q_heads * head_dim;
    let q_data: Vec<f32> = (0..q_dim).map(|i| pseudo(i + 99)).collect();

    let gpu = kv.attention_decode(&q_data)?;
    let keys_bf16: Vec<f32> = keys.iter().copied().map(bf16_round_to_f32).collect();
    let values_bf16: Vec<f32> = values.iter().copied().map(bf16_round_to_f32).collect();
    let cpu = cpu_attention(
        &q_data,
        &keys_bf16,
        &values_bf16,
        q_heads,
        kv_heads,
        head_dim,
        len,
    );
    assert_eq!(gpu.len(), cpu.len());

    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f32;
    for (g, c) in gpu.iter().zip(cpu.iter()) {
        let delta = (g - c).abs();
        max_abs = max_abs.max(delta);
        sum_abs += delta;
    }
    let mean_abs = sum_abs / gpu.len() as f32;
    assert!(
        max_abs <= 2.0e-3,
        "bf16 len={len}: max_abs={max_abs:e} > 2e-3"
    );
    assert!(
        mean_abs <= 2.0e-4,
        "bf16 len={len}: mean_abs={mean_abs:e} > 2e-4"
    );
    Ok(())
}

/// Microbench AUTONOME du kernel `attention_decode` (SDPA résident decode) aux
/// dimensions réelles 35B full-attn (q16/kv2/hd256) puis 27B (q24/kv4/hd256),
/// pour chaque format de KV, à plusieurs longueurs de KV,
/// SANS prefill (KV synthétique seedé) → itération en secondes, pas 34 min.
/// Mesure ms/appel et **GB/s effectif** (octets K+V UNIQUES lus une fois ;
/// le déficit GQA gonfle le trafic réel mais on veut la lecture unique).
/// Activé par `SARAGOSSA_RUST_BENCH_SDPA` ; `SARAGOSSA_RUST_FLASH_SDPA=0` = kernel naïf. Run :
/// `SARAGOSSA_RUST_BENCH_SDPA=1 cargo test --release -p saragossa attention_decode_bench -- --nocapture`
#[test]
fn attention_decode_bench() -> Result<()> {
    if crate::runtime_flags::env_var("SARAGOSSA_RUST_BENCH_SDPA").is_none() {
        return Ok(());
    }
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let iters: usize = crate::runtime_flags::env_var("SARAGOSSA_RUST_BENCH_SDPA_ITERS")
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let shapes = [
        (16usize, 2usize, 256usize, [1024usize, 4096, 16384, 32768]),
        (24, 4, 256, [32768, 65536, 131_072, 262_144]),
    ];
    for (q_heads, kv_heads, head_dim, lens) in shapes {
        let kv_dim = kv_heads * head_dim;
        let q_data: Vec<f32> = (0..q_heads * head_dim)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.01)
            .collect();
        for len in lens {
            let keys: Vec<f32> = (0..len * kv_dim)
                .map(|i| ((i % 101) as f32 - 50.0) * 0.01)
                .collect();
            let values: Vec<f32> = (0..len * kv_dim)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
                .collect();
            for format in [
                KvFormat::F32,
                KvFormat::Bf16,
                KvFormat::Q8,
                KvFormat::K8V4,
                KvFormat::Q4,
            ] {
                let mut kv = state
                    .full_attention_format_for_test(len, q_heads, kv_heads, head_dim, format)?;
                kv.seed(&keys, &values, len)?;
                for _ in 0..5 {
                    let _ = kv.attention_decode(&q_data)?;
                }
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = kv.attention_decode(&q_data)?;
                }
                let ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                // Bits K+V stockés par valeur, échelles (64 bits pour 64 valeurs) comprises.
                let bits = |encoding: super::kv_quant::KvEncoding| match encoding.bits() {
                    Some(bits) => bits + 1,
                    None if format == KvFormat::F32 => 32,
                    None => 16,
                };
                let bytes =
                    ((bits(format.keys()) + bits(format.values())) * len * kv_dim) as f64 / 8.0;
                let gbps = bytes / (ms / 1000.0) / 1.0e9;
                eprintln!(
                    "bench_sdpa q{q_heads}/kv{kv_heads} {format:?} len={len} \
                     ms_per_call={ms:.4} gbps_effective={gbps:.1}"
                );
            }
        }
    }
    Ok(())
}

/// SDPA 2-passes split-K (len ≥ seuil 2048) vs CPU — len=4096 (blocks=32).
#[test]
fn attention_decode_2pass_matches_cpu_len4096() -> Result<()> {
    run_attention_case(4096)
}

/// C1B — SDPA 2-passes split-K avec KV bf16 vs oracle CPU bf16.
#[test]
fn attention_decode_2pass_bf16_matches_cpu_len4096() -> Result<()> {
    run_attention_case_bf16(4096)
}

/// SDPA 2-passes vs CPU — len=8193 (impair, blocks=64, dernier bloc partiel).
#[test]
fn attention_decode_2pass_matches_cpu_len8193() -> Result<()> {
    run_attention_case(8193)
}

/// SDPA 2-passes vs CPU — len=33000 (≈32k, blocks=256), cas cible long-contexte.
#[test]
fn attention_decode_2pass_matches_cpu_len33000() -> Result<()> {
    run_attention_case(33000)
}

/// D-30B — SDPA 2-passes d128 vs CPU — len=4096 (Qwen3-30B : q32/kv4/hd128).
#[test]
fn attention_decode_2pass_d128_matches_cpu_len4096() -> Result<()> {
    run_attention_case_with_dims(4096, 32, 4, 128)
}

/// D-30B — SDPA 2-passes d128 + KV bf16 vs oracle CPU bf16.
#[test]
fn attention_decode_2pass_d128_bf16_matches_cpu_len4096() -> Result<()> {
    run_attention_case_bf16_with_dims(4096, 32, 4, 128)
}

/// D-30B — SDPA 2-passes d128 vs CPU — len=8193.
#[test]
fn attention_decode_2pass_d128_matches_cpu_len8193() -> Result<()> {
    run_attention_case_with_dims(8193, 32, 4, 128)
}

/// D-30B — SDPA 2-passes d128 vs CPU — len=33000.
#[test]
fn attention_decode_2pass_d128_matches_cpu_len33000() -> Result<()> {
    run_attention_case_with_dims(33000, 32, 4, 128)
}

/// D-30B — SDPA 2-passes d128 + KV bf16 vs oracle CPU bf16 — long contexte.
#[test]
fn attention_decode_2pass_d128_bf16_matches_cpu_len33000() -> Result<()> {
    run_attention_case_bf16_with_dims(33000, 32, 4, 128)
}

/// 1b.2 / R5 — len=1 (la requête n'attend qu'elle-même : softmax d'un seul
/// score = 1 → contexte = la valeur du token courant).
#[test]
fn attention_decode_matches_cpu_len1() -> Result<()> {
    run_attention_case(1)
}

/// 1b.2 — len=64 (cas nominal court).
#[test]
fn attention_decode_matches_cpu_len64() -> Result<()> {
    run_attention_case(64)
}

/// C1B — SDPA single-pass flash avec KV bf16 vs oracle CPU bf16.
#[test]
fn attention_decode_bf16_matches_cpu_len64() -> Result<()> {
    run_attention_case_bf16(64)
}

/// 1b.2 / R5 — len=257 : AU-DELÀ du plafond `seq ≤ 256` du kernel de prefill ;
/// prouve que le kernel decode gère un KV non borné (scores en device-scratch).
#[test]
fn attention_decode_matches_cpu_len257() -> Result<()> {
    run_attention_case(257)
}

// --- Micro-jalon R3/R1 : mécaniques du chaînage 40-couches (réserves Codex) ---

fn enc_scale(
    encoder: &metal::ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    input: &Buffer,
    output: &Buffer,
    scale: f32,
    n: usize,
) {
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(input), 0);
    encoder.set_buffer(1, Some(output), 0);
    set_f32(encoder, 2, scale);
    set_u32(encoder, 3, n as u32);
    dispatch(encoder, pipeline, n);
}

fn enc_add(
    encoder: &metal::ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    a: &Buffer,
    b: &Buffer,
    output: &Buffer,
    n: usize,
) {
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(a), 0);
    encoder.set_buffer(1, Some(b), 0);
    encoder.set_buffer(2, Some(output), 0);
    set_u32(encoder, 3, n as u32);
    dispatch(encoder, pipeline, n);
}

/// R3 — append device-side (écriture à un OFFSET par un dispatch) PUIS lecture
/// par le dispatch SUIVANT dans le MÊME compute encoder = correct SANS barrière
/// explicite : le hazard-tracking Metal par défaut (ressources tracked,
/// StorageModeShared) ordonne la lecture après l'écriture. Mime exactement
/// l'append KV[len] device-side puis l'attention qui lit KV[0..=len] (le cas
/// signalé par Codex pour 1c). À exécuter avec `MTL_DEBUG_LAYER=1` (Metal API
/// Validation) → aucune erreur attendue.
#[test]
fn resident_device_append_then_read_same_encoder() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let scale_pipeline = build_pipeline(state.device(), "resident_scale_f32");
    let add_pipeline = build_pipeline(state.device(), "resident_add_f32");
    let width = 4;
    let capacity_rows = 3;
    let append_row = 1; // offset NON nul (16 octets)

    let kv = state.persistent(capacity_rows * width, GpuElement::F32)?;
    let row0 = [1.0_f32, 2.0, 3.0, 4.0];
    write_f32_at(&kv, 0, &row0)?;
    let src = state.persistent(width, GpuElement::F32)?;
    let src_data = [10.0_f32, 20.0, 30.0, 40.0];
    write_f32_at(&src, 0, &src_data)?;
    let result = state.persistent(width, GpuElement::F32)?;
    let scale = 0.5_f32;
    let offset = (append_row * width * std::mem::size_of::<f32>()) as u64;

    let queue = state.device().new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    // dispatch 1 (APPEND) : kv[append_row] = src * scale (écriture device à offset).
    encoder.set_compute_pipeline_state(&scale_pipeline);
    encoder.set_buffer(0, Some(src.buffer()), 0);
    encoder.set_buffer(1, Some(kv.buffer()), offset);
    set_f32(encoder, 2, scale);
    set_u32(encoder, 3, width as u32);
    dispatch(encoder, &scale_pipeline, width);
    // dispatch 2 (LECTURE) : result = kv[append_row] + kv[0] — lit la ligne juste
    // écrite par le dispatch précédent, dans le MÊME encoder, sans barrière.
    encoder.set_compute_pipeline_state(&add_pipeline);
    encoder.set_buffer(0, Some(kv.buffer()), offset);
    encoder.set_buffer(1, Some(kv.buffer()), 0);
    encoder.set_buffer(2, Some(result.buffer()), 0);
    set_u32(encoder, 3, width as u32);
    dispatch(encoder, &add_pipeline, width);
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    let got = read_f32(&result);
    for (idx, value) in got.iter().enumerate() {
        let expected = src_data[idx] * scale + row0[idx];
        assert!(
            (value - expected).abs() <= 1.0e-5,
            "R3 read-after-write: idx={idx} got={value} exp={expected}"
        );
    }
    Ok(())
}

/// R1 — drop d'un scratch en fin de « couche » + REUSE du slot par la couche
/// suivante AVANT la fin GPU, dans UN encoder = correct (==CPU). Le pool POSSÈDE
/// le buffer (drop = libère le slot, ne désalloue pas) ; les 4 dispatches sur le
/// buffer réutilisé sont ordonnés par le hazard-tracking → la valeur de la
/// couche 0 (lue par son `add`) n'est pas clobbée par le `scale` de la couche 1.
/// C'est la mécanique EXACTE de l'assemblage 40-couches (BLOQUANT 3 Codex).
#[test]
fn resident_scratch_drop_reuse_within_one_encoder() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let scale_pipeline = build_pipeline(state.device(), "resident_scale_f32");
    let add_pipeline = build_pipeline(state.device(), "resident_add_f32");
    let n = 4;
    let x_data = [1.0_f32, 2.0, 3.0, 4.0];
    let scales = [2.0_f32, 5.0];

    let x = state.persistent(n, GpuElement::F32)?;
    write_f32_at(&x, 0, &x_data)?;
    let acc = state.persistent(n, GpuElement::F32)?;
    write_f32_at(&acc, 0, &[0.0_f32; 4])?;
    let pool = state.scratch();

    let queue = state.device().new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    // Couche 0 : tmp0 = x*scale0 ; acc += tmp0 ; DROP tmp0 (slot libéré).
    {
        let tmp0 = pool.lease(n, GpuElement::F32)?;
        enc_scale(
            encoder,
            &scale_pipeline,
            x.buffer(),
            tmp0.tensor().buffer(),
            scales[0],
            n,
        );
        enc_add(
            encoder,
            &add_pipeline,
            acc.buffer(),
            tmp0.tensor().buffer(),
            acc.buffer(),
            n,
        );
    }
    assert_eq!(
        pool.slot_count(),
        1,
        "un seul slot physique après la couche 0"
    );

    // Couche 1 : tmp1 REUSE le slot de tmp0 (même buffer) ; tmp1 = x*scale1 ; acc += tmp1.
    let tmp1 = pool.lease(n, GpuElement::F32)?;
    assert_eq!(
        pool.slot_count(),
        1,
        "le slot est RÉUTILISÉ (aucune nouvelle alloc)"
    );
    enc_scale(
        encoder,
        &scale_pipeline,
        x.buffer(),
        tmp1.tensor().buffer(),
        scales[1],
        n,
    );
    enc_add(
        encoder,
        &add_pipeline,
        acc.buffer(),
        tmp1.tensor().buffer(),
        acc.buffer(),
        n,
    );

    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();
    drop(tmp1); // après le wait

    let got = read_f32(&acc);
    for (idx, value) in got.iter().enumerate() {
        let expected = x_data[idx] * scales[0] + x_data[idx] * scales[1];
        assert!(
            (value - expected).abs() <= 1.0e-5,
            "R1 drop/reuse: idx={idx} got={value} exp={expected}"
        );
    }
    Ok(())
}

// --- 1c.1b / BLOQUANT 1 : gate q_proj (split q/gate GPU + attn_gate) ---

/// `split_q_gate` GPU == `split_attention_gate` CPU (decoder.rs) : désinterleave
/// la projection q_proj gated `[2·q_dim]` (layout par tête `[q | gate]`) sur les
/// dimensions RÉELLES (16 têtes, head_dim 256). Bit-exact (pur gather, aucune
/// arithmétique flottante). Sans lui, 1c devrait relire q/gate sur CPU au milieu.
#[test]
fn split_q_gate_matches_cpu() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (num_heads, head_dim) = (16, 256);
    let q_dim = num_heads * head_dim;
    let proj: Vec<f32> = (0..2 * q_dim)
        .map(|i| (i as f32 - q_dim as f32) * 0.001)
        .collect();
    let (gpu_q, gpu_gate) = state.split_q_gate(&proj, num_heads, head_dim)?;

    let mut cpu_q = Vec::with_capacity(q_dim);
    let mut cpu_gate = Vec::with_capacity(q_dim);
    for head in 0..num_heads {
        let base = head * 2 * head_dim;
        cpu_q.extend_from_slice(&proj[base..base + head_dim]);
        cpu_gate.extend_from_slice(&proj[base + head_dim..base + 2 * head_dim]);
    }
    assert_eq!(gpu_q, cpu_q, "q désinterleavé != split_attention_gate");
    assert_eq!(
        gpu_gate, cpu_gate,
        "gate désinterleavé != split_attention_gate"
    );
    Ok(())
}

/// `apply_attn_gate` GPU == `ctx · σ(gate)` CPU (le gate de sortie full-attn,
/// appliqué après l'attention). Tolérance (fast-math exp vs std exp).
#[test]
fn apply_attn_gate_matches_cpu() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let n = 4096; // q_dim réel Qwen3.6 full-attn
    let ctx: Vec<f32> = (0..n).map(|i| (i as f32 % 7.0 - 3.0) * 0.1).collect();
    let gate: Vec<f32> = (0..n).map(|i| (i as f32 % 5.0 - 2.0) * 0.5).collect();
    let gpu = state.apply_attn_gate(&ctx, &gate)?;

    let mut max_abs = 0.0_f32;
    for i in 0..n {
        let sigmoid = 1.0 / (1.0 + (-gate[i]).exp());
        max_abs = max_abs.max((gpu[i] - ctx[i] * sigmoid).abs());
    }
    assert!(max_abs <= 1.0e-6, "attn_gate vs CPU: max_abs={max_abs:e}");
    Ok(())
}

// --- 1c.2 : RoPE-decode position-aware + append KV device-side ---

/// `rms_norm_rope_decode` GPU == rms_norm+RoPE CPU À LA POSITION du token (pas
/// l'index de ligne — le kernel de prefill roterait à 0). Reproduit
/// `rms_norm_rope_heads_at` (decoder.rs).
#[test]
fn rms_norm_rope_decode_matches_cpu() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (num_heads, head_dim) = (2, 8);
    // rope_dims 8 = RoPE plein ; 4 = partiel (cas 35B hybride, rope_dims < head_dim).
    for rope_dims in [8_usize, 4] {
        let dim = num_heads * head_dim;
        let position = 5;
        let (eps, theta) = (1.0e-6_f32, 10_000.0_f32);
        let input: Vec<f32> = (0..dim).map(|i| (i as f32 % 11.0 - 5.0) * 0.1).collect();
        let weight: Vec<f32> = (0..head_dim).map(|i| 0.5 + i as f32 * 0.1).collect();
        let gpu = state.rms_norm_rope_decode(
            &input, &weight, num_heads, head_dim, rope_dims, rope_dims, position, eps, theta,
        )?;

        let inv = crate::rope::inv_freq(rope_dims, theta);
        let mut cpu = vec![0.0_f32; dim];
        for head in 0..num_heads {
            let start = head * head_dim;
            let sumsq: f32 = (0..head_dim)
                .map(|c| input[start + c] * input[start + c])
                .sum();
            let inv_rms = 1.0 / ((sumsq / head_dim as f32) + eps).sqrt();
            let normed: Vec<f32> = (0..head_dim)
                .map(|c| input[start + c] * inv_rms * weight[c])
                .collect();
            let pairs = rope_dims / 2;
            for c in 0..head_dim {
                cpu[start + c] = if c < rope_dims {
                    // Rotate-half : paire (pair, pair+pairs), exposant 2·pair/rope_dims.
                    let pair = if c < pairs { c } else { c - pairs };
                    let angle = position as f32 * inv[pair];
                    let (first, second) = (normed[pair], normed[pair + pairs]);
                    if c < pairs {
                        first * angle.cos() - second * angle.sin()
                    } else {
                        first * angle.sin() + second * angle.cos()
                    }
                } else {
                    normed[c]
                };
            }
        }
        let mut max_abs = 0.0_f32;
        for i in 0..dim {
            max_abs = max_abs.max((gpu[i] - cpu[i]).abs());
        }
        assert!(
            max_abs <= 1.0e-5,
            "rope decode vs CPU (rope_dims={rope_dims}): max_abs={max_abs:e}"
        );
    }
    Ok(())
}

/// `encode_append_kv` (device-side, offset) == append CPU : la ligne K/V du token
/// courant atterrit à `KV[len]` sans clobber `KV[0]`, et `len` avance. Metal API
/// Validation activée.
#[test]
fn encode_append_kv_device_matches_cpu() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (4, 2, 4);
    let kv_dim = kv_heads * head_dim;
    let mut kv = state.full_attention(4, q_heads, kv_heads, head_dim, false)?;
    let row0: Vec<f32> = (0..kv_dim).map(|i| i as f32).collect();
    kv.seed(&row0, &row0, 1)?;
    let k_data: Vec<f32> = (0..kv_dim).map(|i| 100.0 + i as f32).collect();
    let v_data: Vec<f32> = (0..kv_dim).map(|i| 200.0 + i as f32).collect();
    let k_buf = state.persistent(kv_dim, GpuElement::F32)?;
    write_f32_at(&k_buf, 0, &k_data)?;
    let v_buf = state.persistent(kv_dim, GpuElement::F32)?;
    write_f32_at(&v_buf, 0, &v_data)?;

    let queue = state.device().new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    kv.encode_append_kv(encoder, k_buf.buffer(), v_buf.buffer())?;
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();
    assert_eq!(kv.len(), 2);

    let gpu_keys = read_f32(kv.keys());
    let gpu_values = read_f32(kv.values());
    assert_eq!(&gpu_keys[0..kv_dim], &row0[..], "K row0 clobbé");
    assert_eq!(
        &gpu_keys[kv_dim..2 * kv_dim],
        &k_data[..],
        "K row1 device append"
    );
    assert_eq!(&gpu_values[0..kv_dim], &row0[..], "V row0 clobbé");
    assert_eq!(
        &gpu_values[kv_dim..2 * kv_dim],
        &v_data[..],
        "V row1 device append"
    );
    Ok(())
}

/// C1B — `encode_append_kv` f32→bf16 écrit la ligne device au bon offset et
/// arrondit exactement comme le seed CPU bf16.
#[test]
fn encode_append_kv_device_bf16_roundtrip() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (4, 2, 4);
    let kv_dim = kv_heads * head_dim;
    let mut kv = state.full_attention_bf16_for_test(4, q_heads, kv_heads, head_dim)?;
    let row0: Vec<f32> = (0..kv_dim).map(|i| (i as f32 - 4.0) * 0.125).collect();
    kv.seed(&row0, &row0, 1)?;
    let k_data: Vec<f32> = (0..kv_dim).map(|i| 100.125 + i as f32 * 0.03125).collect();
    let v_data: Vec<f32> = (0..kv_dim).map(|i| -200.25 + i as f32 * 0.0625).collect();
    let k_buf = state.persistent(kv_dim, GpuElement::F32)?;
    write_f32_at(&k_buf, 0, &k_data)?;
    let v_buf = state.persistent(kv_dim, GpuElement::F32)?;
    write_f32_at(&v_buf, 0, &v_data)?;

    let queue = state.device().new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    kv.encode_append_kv(encoder, k_buf.buffer(), v_buf.buffer())?;
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();
    assert_eq!(kv.len(), 2);

    let gpu_keys = read_bf16_as_f32(kv.keys());
    let gpu_values = read_bf16_as_f32(kv.values());
    for i in 0..kv_dim {
        assert_eq!(gpu_keys[i], bf16_round_to_f32(row0[i]), "K row0[{i}]");
        assert_eq!(
            gpu_keys[kv_dim + i],
            bf16_round_to_f32(k_data[i]),
            "K row1[{i}]"
        );
        assert_eq!(gpu_values[i], bf16_round_to_f32(row0[i]), "V row0[{i}]");
        assert_eq!(
            gpu_values[kv_dim + i],
            bf16_round_to_f32(v_data[i]),
            "V row1[{i}]"
        );
    }
    Ok(())
}

/// Rotation de K fusionnée à l'append (F8c) == rotation seule puis append,
/// bit à bit, en KV f32 et bf16, aux dimensions réelles (head_dim 64, 128 et
/// 256, RoPE complète ou partielle), sur une arène rebasée (F6, lignes
/// stockées et non absolues) remplie jusqu'à sa capacité ; l'append suivant
/// déborde. Le kill-switch replie sans rien encoder. La référence emploie
/// le kernel decode courant, qui partage son corps avec l’append.
#[test]
fn rope_append_kv_matches_rope_then_append_bitwise() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let queue = state.device().new_command_queue();
    let (q_heads, kv_heads, capacity, base) = (8, 2, 3, 5);
    for (head_dim, rope_dims) in [(64, 32), (128, 128), (256, 64)] {
        let kv_dim = kv_heads * head_dim;
        let mut dims = FullAttnLayerDims {
            hidden: 0,
            q_heads,
            kv_heads,
            head_dim,
            attn_scalar: 1.0,
            rope_dims,
            rope_frequency_dim: head_dim,
            position: 0,
            window_start: 0,
            eps: 1.0e-6,
            theta: 10_000.0,
            attn_output_gate: false,
        };
        let k_in = state.persistent(kv_dim, GpuElement::F32)?;
        let v_in = state.persistent(kv_dim, GpuElement::F32)?;
        let k_roped = state.persistent(kv_dim, GpuElement::F32)?;
        let frequencies =
            create_rope_frequencies(state.device(), dims.theta, dims.rope_frequency_dim)?;
        let weight = state.persistent(head_dim, GpuElement::F32)?;
        let norm: Vec<f32> = (0..head_dim)
            .map(|i| 0.5 + i as f32 / head_dim as f32)
            .collect();
        write_f32_at(&weight, 0, &norm)?;
        for kv_bf16 in [false, true] {
            let label = format!("head_dim={head_dim} kv_bf16={kv_bf16}");
            let make = |state: &DecodeResidentState| {
                let mut kv = if kv_bf16 {
                    state.full_attention_bf16_for_test(capacity, q_heads, kv_heads, head_dim)
                } else {
                    state.full_attention(capacity, q_heads, kv_heads, head_dim, false)
                }?;
                kv.rebase(base)?;
                Ok::<_, InferError>(kv)
            };
            let (mut fused, mut split) = (make(&state)?, make(&state)?);
            for row in 0..capacity {
                dims.position = base + row;
                let k_data: Vec<f32> = (0..kv_dim)
                    .map(|i| ((i * 7 + row * 13) % 23) as f32 * 0.37 - 4.1)
                    .collect();
                let v_data: Vec<f32> = (0..kv_dim)
                    .map(|i| ((i * 5 + row * 11) % 19) as f32 * 0.29 - 2.3)
                    .collect();
                write_f32_at(&k_in, 0, &k_data)?;
                write_f32_at(&v_in, 0, &v_data)?;
                let command_buffer = queue.new_command_buffer();
                let encoder = command_buffer.new_compute_command_encoder();
                let hit = crate::runtime_flags::with_rope_append_kv_override(true, || {
                    fused.encode_rope_append_kv(
                        encoder,
                        k_in.buffer(),
                        0,
                        Some(weight.buffer()),
                        v_in.buffer(),
                        0,
                        &dims,
                        &frequencies,
                    )
                })?;
                assert!(hit, "{label}: append fusionné attendu");
                let fallback = crate::runtime_flags::with_rope_append_kv_override(false, || {
                    split.encode_rope_append_kv(
                        encoder,
                        k_in.buffer(),
                        0,
                        Some(weight.buffer()),
                        v_in.buffer(),
                        0,
                        &dims,
                        &frequencies,
                    )
                })?;
                assert!(!fallback, "{label}: kill-switch ignoré");
                state.encode_rms_norm_rope_decode_with_offset(
                    encoder,
                    k_in.buffer(),
                    0,
                    Some(weight.buffer()),
                    k_roped.buffer(),
                    kv_heads,
                    head_dim,
                    rope_dims,
                    &frequencies,
                    dims.position,
                    dims.eps,
                )?;
                split.encode_append_kv(encoder, k_roped.buffer(), v_in.buffer())?;
                encoder.end_encoding();
                command_buffer.commit();
                command_buffer.wait_until_completed();
            }
            assert_eq!(fused.len(), base + capacity);
            assert_eq!(split.len(), fused.len());
            let bits = |tensor: &GpuTensor| -> Vec<u32> {
                if kv_bf16 {
                    read_bf16_as_f32(tensor)
                } else {
                    read_f32(tensor)
                }
                .iter()
                .map(|value| value.to_bits())
                .collect()
            };
            assert_eq!(bits(fused.keys()), bits(split.keys()), "{label}: K");
            assert_eq!(bits(fused.values()), bits(split.values()), "{label}: V");
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let overflow = crate::runtime_flags::with_rope_append_kv_override(true, || {
                fused.encode_rope_append_kv(
                    encoder,
                    k_in.buffer(),
                    0,
                    Some(weight.buffer()),
                    v_in.buffer(),
                    0,
                    &dims,
                    &frequencies,
                )
            });
            encoder.end_encoding();
            assert!(
                overflow.is_err(),
                "{label}: append au-delà de la capacité accepté"
            );
            assert_eq!(
                fused.len(),
                base + capacity,
                "{label}: len avancé sur overflow"
            );
        }
    }
    Ok(())
}

/// Encode le kernel de rotation d'avant la factorisation de son corps
/// (référence figée), avec les liaisons de `encode_rms_norm_rope_decode_param`.
pub(super) fn encode_legacy_rope(
    encoder: &metal::ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    input: &GpuTensor,
    weight: &GpuTensor,
    output: &GpuTensor,
    dims: &FullAttnLayerDims,
) -> Result<()> {
    let to_u32 = |value: usize| {
        u32::try_from(value).map_err(|_| InferError::Dimension("rope hors u32".to_string()))
    };
    let packed = [
        to_u32(dims.kv_heads)?,
        to_u32(dims.head_dim)?,
        to_u32(dims.rope_dims)?,
        to_u32(dims.position)?,
    ];
    let params = [dims.eps, dims.theta];
    let frequency_dim = to_u32(dims.rope_frequency_dim)?;
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(input.buffer()), 0);
    encoder.set_buffer(1, Some(weight.buffer()), 0);
    encoder.set_buffer(2, Some(output.buffer()), 0);
    encoder.set_bytes(
        3,
        std::mem::size_of::<[u32; 4]>() as u64,
        packed.as_ptr().cast::<c_void>(),
    );
    encoder.set_bytes(
        4,
        std::mem::size_of::<[f32; 2]>() as u64,
        params.as_ptr().cast::<c_void>(),
    );
    encoder.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        std::ptr::from_ref(&frequency_dim).cast::<c_void>(),
    );
    encoder.dispatch_thread_groups(
        MTLSize::new(u64::from(packed[0]), 1, 1),
        MTLSize::new(256, 1, 1),
    );
    crate::metal_backend::post_dispatch_barrier(encoder);
    Ok(())
}

/// Kernel figé avant F8c : témoin négatif de la dérive aux positions longues.
pub(crate) const LEGACY_ROPE_DECODE_KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void rms_norm_rope_heads_decode_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant float2& params [[buffer(4)]],
    constant uint& frequency_dim [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    const uint heads = dims.x;
    const uint head_dim = dims.y;
    const uint rope_dims = dims.z;
    const uint position = dims.w;
    const float eps = params.x;
    const float base_theta = params.y;
    if (head >= heads) { return; }

    threadgroup float partial[256];
    const uint start = head * head_dim;
    float sumsq = 0.0f;
    for (uint col = tid; col < head_dim; col += 256u) {
        const float value = input[start + col];
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_rms = rsqrt((partial[0] / float(head_dim)) + eps);
    const uint pairs = rope_dims / 2u;
    for (uint col = tid; col < head_dim; col += 256u) {
        float value = input[start + col] * inv_rms * weight[col];
        if (col < rope_dims) {
            const uint pair = (col < pairs) ? col : (col - pairs);
            const float exponent = float(2u * pair) / float(frequency_dim);
            const float angle = float(position) / pow(base_theta, exponent);
            const float c = cos(angle);
            const float s = sin(angle);
            const float first = input[start + pair] * inv_rms * weight[pair];
            const float second = input[start + pair + pairs] * inv_rms * weight[pair + pairs];
            value = (col < pairs) ? (first * c - second * s) : (first * s + second * c);
        }
        out[start + col] = value;
    }
}
"#;

/// Oracle BIT-EXACT dé-fusion du gate o_proj (gate E2.2 light-batch) :
/// `attn_gate` (ctx · σ(gate)) suivi du qmv == le kernel FUSIONNÉ
/// `affine_qmv_gated_input_fast` (chemin solo prod de l'o_proj), en bits —
/// l'expression sigmoïde est identique dans les deux kernels, compilés avec les
/// mêmes options fast-math.
#[test]
fn attn_gate_then_qmv_bitwise_matches_fused_gated_o_proj() -> Result<()> {
    let Some(mut state) = try_state()? else {
        return Ok(());
    };
    let executor = MetalExecutor::new()?;
    // Shape o_proj du 35B prod : out=hidden 2048, in=q_dim 4096.
    let (out_dim, in_dim) = (2048_usize, 4096_usize);
    for bits in [4_usize, 8] {
        let values_per_word = 32 / bits;
        let packed_cols = in_dim / values_per_word;
        let groups = in_dim / 64;
        let mut packed = Vec::with_capacity(out_dim * packed_cols);
        for row in 0..out_dim {
            for word in 0..packed_cols {
                let mut value = 0_u32;
                for lane in 0..values_per_word {
                    value |= (((row * 5 + word * 11 + lane) % (1 << bits)) as u32) << (lane * bits);
                }
                packed.push(value);
            }
        }
        let scales = crate::Tensor::from_vec(
            vec![out_dim, groups],
            (0..out_dim * groups)
                .map(|i| 0.003 + 0.000_2 * ((i % 5) as f32))
                .collect(),
        )?;
        let biases = crate::Tensor::from_vec(
            vec![out_dim, groups],
            (0..out_dim * groups)
                .map(|i| -0.02 + 0.001 * ((i % 9) as f32))
                .collect(),
        )?;
        let affine = crate::AffineQuantizedTensor::new(
            &[out_dim, packed_cols],
            packed,
            scales,
            biases,
            64,
            bits,
        )?;
        let weight = executor.resolve_linear_weight_buffers(
            &crate::LinearWeight::AffineQuantized(affine),
            "gate_bits_weight",
        )?;

        let ctx: Vec<f32> = (0..in_dim)
            .map(|i| ((((i * 29) % 97) as f32) - 48.0) / 53.0)
            .collect();
        let gate: Vec<f32> = (0..in_dim)
            .map(|i| ((((i * 41 + 3) % 89) as f32) - 44.0) / 17.0)
            .collect();
        let ctx_buf = state.persistent(in_dim, GpuElement::F32)?;
        write_f32_at(&ctx_buf, 0, &ctx)?;
        let gate_buf = state.persistent(in_dim, GpuElement::F32)?;
        write_f32_at(&gate_buf, 0, &gate)?;
        let gated = state.persistent(in_dim, GpuElement::F32)?;
        let out_fused = state.persistent(out_dim, GpuElement::F32)?;
        let out_split = state.persistent(out_dim, GpuElement::F32)?;

        let command_buffer = state.queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let fused = executor.encode_full_attn_o_proj_gated_buffers(
            encoder,
            ctx_buf.buffer(),
            gate_buf.buffer(),
            in_dim,
            &weight,
            out_fused.buffer(),
        )?;
        assert_eq!(
            fused,
            Some(out_dim),
            "le chemin o_proj fusionné doit s'appliquer en {bits} bits"
        );
        state.encode_attn_gate(
            encoder,
            ctx_buf.buffer(),
            gate_buf.buffer(),
            gated.buffer(),
            in_dim,
        )?;
        let split_out = executor.encode_matmul_weight_buffers(
            encoder,
            gated.buffer(),
            1,
            in_dim,
            &weight,
            out_split.buffer(),
            false,
        )?;
        assert_eq!(split_out, out_dim);
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;

        let fused_values = read_f32_buffer(out_fused.buffer(), out_dim)?;
        let split_values = read_f32_buffer(out_split.buffer(), out_dim)?;
        for (idx, (a, b)) in split_values.iter().zip(fused_values.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "o_proj gated {bits} bits: bits divergents à l'index {idx} (split={a:e} fused={b:e})"
            );
        }
    }
    Ok(())
}

// --- Positions GPU (RoPE / append KV / SDPA lus dans `ctrl[slot]`) ---

#[test]
fn gpu_position_templates_follow_ctrl_and_clamp_to_host_bound() -> Result<()> {
    use super::gpu_position::{gpu_position_params_cpu, gpu_position_templates};
    let templates = gpu_position_templates(4, 2, 128, 64, 6, 2, 0)?;
    assert_eq!(templates.len(), 8);
    let blocks = |len| super::utils::sdpa_2pass_blocks(len) as u32;
    // ctrl = 5 : ligne r rotée à 5+r, SDPA sur 5+r+1 lignes.
    assert_eq!(
        gpu_position_params_cpu(&templates, 5),
        vec![
            [4, 128, 64, 5],
            [2, 128, 64, 5],
            [4, 2, 128, 6],
            [4, 2, 6, blocks(7)],
            [4, 128, 64, 6],
            [2, 128, 64, 6],
            [4, 2, 128, 7],
            [4, 2, 7, blocks(8)],
        ]
    );
    // ctrl hors contrat : borné à max_position (jamais au-delà de la capacité).
    let clamped = gpu_position_params_cpu(&templates, u32::MAX);
    assert_eq!(clamped[0][3], 6);
    assert_eq!(clamped[2][3], 7);
    assert_eq!(clamped[4][3], 7);
    assert_eq!(clamped[7][2], 8);
    Ok(())
}

#[test]
fn gpu_position_preconditions_reject_unsupported_and_capacity() {
    use super::gpu_position::{check_gpu_position_rows, GPU_POSITION_MAX_ROWS};
    let f32 = KvFormat::F32;
    assert!(check_gpu_position_rows(16, 256, f32, 0, 14, 2).is_ok());
    assert!(matches!(
        check_gpu_position_rows(16, 256, f32, 0, 15, 2),
        Err(InferError::Dimension(_))
    ));
    assert!(matches!(
        check_gpu_position_rows(16, 256, f32, 0, usize::MAX, 2),
        Err(InferError::Dimension(_))
    ));
    assert!(matches!(
        check_gpu_position_rows(usize::MAX, 256, f32, 0, 0, 2),
        Err(InferError::Dimension(_))
    ));
    for (element, window, rows) in [
        (KvFormat::Bf16, 0, 2),
        (KvFormat::Q8, 0, 2),
        (f32, 3, 2),
        (f32, 0, 0),
        (f32, 0, GPU_POSITION_MAX_ROWS + 1),
    ] {
        assert!(
            matches!(
                check_gpu_position_rows(64, 256, element, window, 4, rows),
                Err(InferError::Config(_))
            ),
            "{element:?} window={window} rows={rows} doit être refusé (repli)"
        );
    }
}

const POS_Q: usize = 4;
const POS_KV: usize = 2;
const POS_HD: usize = 128;
const POS_ROPE: usize = 64;
const POS_ROWS: usize = 2;

struct PositionCycleBuffers<'a> {
    q_raw: &'a ScratchLease,
    k_raw: &'a ScratchLease,
    v_raw: &'a ScratchLease,
    q_norm: &'a ScratchLease,
    k_norm: &'a ScratchLease,
    q_roped: &'a ScratchLease,
    k_roped: &'a ScratchLease,
    scores: &'a ScratchLease,
    ctx: &'a [ScratchLease],
}

/// Une couche réduite à RoPE q/k + append + SDPA sur `POS_ROWS` lignes, en
/// position hôte (`gpu == None`, base `base`) ou GPU (`ctrl`).
fn encode_position_cycle(
    state: &DecodeResidentState,
    encoder: &metal::ComputeCommandEncoderRef,
    kv: &mut FullAttentionMetalState,
    gpu: Option<&super::gpu_position::GpuPositionRows<'_>>,
    base: usize,
    b: &PositionCycleBuffers<'_>,
) -> Result<()> {
    use super::gpu_position::rope_dims_param;
    let (eps, theta) = (1.0e-6_f32, 1.0e7_f32);
    let frequencies = create_rope_frequencies(state.device(), theta, POS_ROPE)?;
    for row in 0..POS_ROWS {
        let q_off = (row * POS_Q * POS_HD * 4) as u64;
        let kv_off = (row * POS_KV * POS_HD * 4) as u64;
        let (rope_q, rope_k) = match gpu {
            Some(g) => (g.rope_q(row), g.rope_k(row)),
            None => (
                rope_dims_param(POS_Q, POS_HD, POS_ROPE, base + row)?,
                rope_dims_param(POS_KV, POS_HD, POS_ROPE, base + row)?,
            ),
        };
        state.encode_rms_norm_rope_decode_param(
            encoder,
            b.q_raw.tensor().buffer(),
            q_off,
            Some(b.q_norm.tensor().buffer()),
            b.q_roped.tensor().buffer(),
            POS_Q,
            rope_q,
            &frequencies,
            eps,
        )?;
        state.encode_rms_norm_rope_decode_param(
            encoder,
            b.k_raw.tensor().buffer(),
            kv_off,
            Some(b.k_norm.tensor().buffer()),
            b.k_roped.tensor().buffer(),
            POS_KV,
            rope_k,
            &frequencies,
            eps,
        )?;
        let (k, v) = (b.k_roped.tensor().buffer(), b.v_raw.tensor().buffer());
        let (q, scores, ctx) = (
            b.q_roped.tensor().buffer(),
            b.scores.tensor().buffer(),
            b.ctx[row].tensor().buffer(),
        );
        match gpu {
            Some(g) => {
                kv.encode_append_kv_gpu_position(encoder, k, 0, v, kv_off, g, row)?;
                kv.encode_attention_decode_gpu_position(encoder, q, scores, ctx, g, row)?;
            }
            None => {
                kv.encode_append_kv_with_offsets(encoder, k, 0, v, kv_off)?;
                kv.encode_attention_decode_windowed(encoder, q, scores, ctx, 0)?;
            }
        }
    }
    Ok(())
}

pub(super) fn lease_with(state: &DecodeResidentState, data: &[f32]) -> Result<ScratchLease> {
    let lease = state.scratch().lease(data.len(), GpuElement::F32)?;
    seed_f32(lease.tensor(), data);
    Ok(lease)
}

/// Deux cycles de 2 lignes : cycle 1 à `P`, rejet simulé (position `P+1`,
/// réécriture de la ligne `P+1`), cycle 2 à `P+1`. Chemin hôte = 2 command
/// buffers avec `truncate` ; chemin GPU = 1 command buffer, `ctrl` modifié par
/// un blit entre les cycles, `len` hôte volontairement faux (0).
fn run_gpu_position_case(
    state: &DecodeResidentState,
    prefix: usize,
    capacity: usize,
) -> Result<()> {
    use super::gpu_position::{gpu_position_params_cpu, gpu_position_templates, GpuPosition};
    use super::utils::write_u32_at;
    let q_dim = POS_Q * POS_HD;
    let kv_dim = POS_KV * POS_HD;
    let keys: Vec<f32> = (0..prefix * kv_dim).map(|i| pseudo(i + 3)).collect();
    let values: Vec<f32> = (0..prefix * kv_dim).map(|i| pseudo(i + 11)).collect();
    let mut kv_host = state.full_attention_f32_for_test(capacity, POS_Q, POS_KV, POS_HD)?;
    kv_host.seed(&keys, &values, prefix)?;
    let mut kv_gpu = state.full_attention_f32_for_test(capacity, POS_Q, POS_KV, POS_HD)?;
    kv_gpu.seed(&keys, &values, prefix)?;
    kv_gpu.truncate(0)?;

    let q_norm = lease_with(
        state,
        &(0..POS_HD)
            .map(|i| 1.0 + 0.1 * pseudo(i + 5))
            .collect::<Vec<_>>(),
    )?;
    let k_norm = lease_with(
        state,
        &(0..POS_HD)
            .map(|i| 1.0 + 0.1 * pseudo(i + 9))
            .collect::<Vec<_>>(),
    )?;
    let mut inputs = Vec::new();
    for cycle in 0..2 {
        let seed = 1000 * (cycle + 1);
        inputs.push((
            lease_with(
                state,
                &(0..POS_ROWS * q_dim)
                    .map(|i| pseudo(seed + i))
                    .collect::<Vec<_>>(),
            )?,
            lease_with(
                state,
                &(0..POS_ROWS * kv_dim)
                    .map(|i| pseudo(seed + 7 + i))
                    .collect::<Vec<_>>(),
            )?,
            lease_with(
                state,
                &(0..POS_ROWS * kv_dim)
                    .map(|i| pseudo(seed + 13 + i))
                    .collect::<Vec<_>>(),
            )?,
        ));
    }
    let q_roped = state.scratch().lease(q_dim, GpuElement::F32)?;
    let k_roped = state.scratch().lease(kv_dim, GpuElement::F32)?;
    let scores = state.scratch().lease(POS_Q * capacity, GpuElement::F32)?;
    let mut ctx = Vec::new();
    for _ in 0..2 * 2 * POS_ROWS {
        ctx.push(state.scratch().lease(q_dim, GpuElement::F32)?);
    }
    let (ctx_host, ctx_gpu) = ctx.split_at(2 * POS_ROWS);
    let make = |cycle: usize, path: usize| PositionCycleBuffers {
        q_raw: &inputs[cycle].0,
        k_raw: &inputs[cycle].1,
        v_raw: &inputs[cycle].2,
        q_norm: &q_norm,
        k_norm: &k_norm,
        q_roped: &q_roped,
        k_roped: &k_roped,
        scores: &scores,
        ctx: &ctx[(path * 2 + cycle) * POS_ROWS..(path * 2 + cycle + 1) * POS_ROWS],
    };

    // Référence : positions hôte, rejet = truncate(P+1) entre les cycles.
    for (cycle, base) in [(0, prefix), (1, prefix + 1)] {
        kv_host.truncate(base)?;
        let command_buffer = state.queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encode_position_cycle(state, encoder, &mut kv_host, None, base, &make(cycle, 0))?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
    }

    // Position GPU : un seul command buffer, aucun readback intermédiaire.
    let ctrl = state.scratch().lease(2, GpuElement::U32)?;
    write_u32_at(
        ctrl.tensor(),
        0,
        &[
            999,
            u32::try_from(prefix).map_err(|_| InferError::Dimension("P".into()))?,
        ],
    )?;
    let next = state.scratch().lease(1, GpuElement::U32)?;
    write_u32_at(
        next.tensor(),
        0,
        &[u32::try_from(prefix + 1).map_err(|_| InferError::Dimension("P".into()))?],
    )?;
    let position = GpuPosition {
        rope_delta: 0,
        ctrl: ctrl.tensor().buffer(),
        slot: 1,
        max_position: prefix + 1,
    };
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let rows0 = state.encode_gpu_position_rows(
        encoder, &kv_gpu, position, POS_Q, POS_KV, POS_ROPE, 0, POS_ROWS,
    )?;
    encode_position_cycle(
        state,
        encoder,
        &mut kv_gpu,
        Some(&rows0),
        usize::MAX,
        &make(0, 1),
    )?;
    encoder.end_encoding();
    let blit = command_buffer.new_blit_command_encoder();
    blit.copy_from_buffer(next.tensor().buffer(), 0, ctrl.tensor().buffer(), 4, 4);
    blit.end_encoding();
    let encoder = command_buffer.new_compute_command_encoder();
    let rows1 = state.encode_gpu_position_rows(
        encoder, &kv_gpu, position, POS_Q, POS_KV, POS_ROPE, 0, POS_ROWS,
    )?;
    encode_position_cycle(
        state,
        encoder,
        &mut kv_gpu,
        Some(&rows1),
        usize::MAX,
        &make(1, 1),
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    assert_eq!(kv_gpu.len(), 0, "len hôte inchangé en position GPU");
    for (host, gpu) in ctx_host.iter().zip(ctx_gpu) {
        assert_close_eps(&read_f32(gpu.tensor()), &read_f32(host.tensor()), 0.0);
    }
    let rows = (prefix + 3) * kv_dim;
    assert_close_eps(
        &read_f32(kv_gpu.keys())[..rows],
        &read_f32(kv_host.keys())[..rows],
        0.0,
    );
    assert_close_eps(
        &read_f32(kv_gpu.values())[..rows],
        &read_f32(kv_host.values())[..rows],
        0.0,
    );

    let templates =
        gpu_position_templates(POS_Q, POS_KV, POS_HD, POS_ROPE, prefix + 1, POS_ROWS, 0)?;
    let expected = gpu_position_params_cpu(
        &templates,
        u32::try_from(prefix + 1).map_err(|_| InferError::Dimension("P".into()))?,
    );
    let params: Vec<u32> = read_f32(rows1.params())
        .into_iter()
        .map(f32::to_bits)
        .collect();
    for (index, entry) in expected.iter().enumerate() {
        assert_eq!(
            &params[index * 64..index * 64 + 4],
            entry,
            "params entrée {index}"
        );
    }
    Ok(())
}

/// Chemin en lignes fusionné (`rows.rs`) contre la boucle par ligne sur `ROWS`
/// lignes : RoPE q/k, append KV et attention. Mêmes kernels mono-ligne repris
/// dans le même ordre → égalité bit à bit des contextes et du KV.
fn run_rows_fused_case(
    state: &DecodeResidentState,
    prefix: usize,
    capacity: usize,
    head_dim: usize,
    format: KvFormat,
    max_rows_per_group: Option<usize>,
    rows: usize,
) -> Result<()> {
    use super::gpu_position::rope_dims_param;
    let (eps, theta) = (1.0e-6_f32, 1.0e7_f32);
    let frequencies = create_rope_frequencies(state.device(), theta, POS_ROPE)?;
    let q_dim = POS_Q * head_dim;
    let kv_dim = POS_KV * head_dim;
    let keys: Vec<f32> = (0..prefix * kv_dim).map(|i| pseudo(i + 3)).collect();
    let values: Vec<f32> = (0..prefix * kv_dim).map(|i| pseudo(i + 11)).collect();
    let make_kv = || -> Result<FullAttentionMetalState> {
        let mut kv =
            state.full_attention_format_for_test(capacity, POS_Q, POS_KV, head_dim, format)?;
        kv.seed(&keys, &values, prefix)?;
        Ok(kv)
    };
    let mut kv_loop = make_kv()?;
    let mut kv_fused = make_kv()?;
    assert!(
        kv_fused.rows_fused_supported(),
        "préconditions du chemin en lignes"
    );

    let q_norm = lease_with(
        state,
        &(0..head_dim)
            .map(|i| 1.0 + 0.1 * pseudo(i + 5))
            .collect::<Vec<_>>(),
    )?;
    let k_norm = lease_with(
        state,
        &(0..head_dim)
            .map(|i| 1.0 + 0.1 * pseudo(i + 9))
            .collect::<Vec<_>>(),
    )?;
    let q_raw = lease_with(
        state,
        &(0..rows * q_dim)
            .map(|i| pseudo(2000 + i))
            .collect::<Vec<_>>(),
    )?;
    let k_raw = lease_with(
        state,
        &(0..rows * kv_dim)
            .map(|i| pseudo(2007 + i))
            .collect::<Vec<_>>(),
    )?;
    let v_raw = lease_with(
        state,
        &(0..rows * kv_dim)
            .map(|i| pseudo(2013 + i))
            .collect::<Vec<_>>(),
    )?;

    // Référence : boucle par ligne (kernels mono-ligne).
    let q_roped = state.scratch().lease(q_dim, GpuElement::F32)?;
    let k_roped = state.scratch().lease(kv_dim, GpuElement::F32)?;
    let scores = state.scratch().lease(POS_Q * capacity, GpuElement::F32)?;
    let mut ctx_loop = Vec::new();
    for _ in 0..rows {
        ctx_loop.push(state.scratch().lease(q_dim, GpuElement::F32)?);
    }
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    for (row, ctx_row) in ctx_loop.iter().enumerate() {
        state.encode_rms_norm_rope_decode_param(
            encoder,
            q_raw.tensor().buffer(),
            (row * q_dim * 4) as u64,
            Some(q_norm.tensor().buffer()),
            q_roped.tensor().buffer(),
            POS_Q,
            rope_dims_param(POS_Q, head_dim, POS_ROPE, prefix + row)?,
            &frequencies,
            eps,
        )?;
        state.encode_rms_norm_rope_decode_param(
            encoder,
            k_raw.tensor().buffer(),
            (row * kv_dim * 4) as u64,
            Some(k_norm.tensor().buffer()),
            k_roped.tensor().buffer(),
            POS_KV,
            rope_dims_param(POS_KV, head_dim, POS_ROPE, prefix + row)?,
            &frequencies,
            eps,
        )?;
        kv_loop.encode_append_kv_with_offsets(
            encoder,
            k_roped.tensor().buffer(),
            0,
            v_raw.tensor().buffer(),
            (row * kv_dim * 4) as u64,
        )?;
        kv_loop.encode_attention_decode_windowed(
            encoder,
            q_roped.tensor().buffer(),
            scores.tensor().buffer(),
            ctx_row.tensor().buffer(),
            0,
        )?;
    }
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    // Chemin en lignes : un dispatch par étape.
    let kernels = state.rows_kernels()?;
    let q_rows = state.scratch().lease(rows * q_dim, GpuElement::F32)?;
    let k_rows = state.scratch().lease(rows * kv_dim, GpuElement::F32)?;
    let ctx_rows = state.scratch().lease(rows * q_dim, GpuElement::F32)?;
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    state.encode_rms_norm_rope_decode_rows(
        encoder,
        kernels,
        q_raw.tensor().buffer(),
        0,
        q_dim,
        Some(q_norm.tensor().buffer()),
        q_rows.tensor().buffer(),
        q_dim,
        POS_Q,
        head_dim,
        POS_ROPE,
        &frequencies,
        prefix,
        rows,
        eps,
    )?;
    state.encode_rms_norm_rope_decode_rows(
        encoder,
        kernels,
        k_raw.tensor().buffer(),
        0,
        kv_dim,
        Some(k_norm.tensor().buffer()),
        k_rows.tensor().buffer(),
        kv_dim,
        POS_KV,
        head_dim,
        POS_ROPE,
        &frequencies,
        prefix,
        rows,
        eps,
    )?;
    kv_fused.encode_append_kv_rows(
        encoder,
        kernels,
        k_rows.tensor().buffer(),
        0,
        kv_dim,
        v_raw.tensor().buffer(),
        0,
        kv_dim,
        rows,
    )?;
    kv_fused.encode_attention_decode_rows_chunked(
        encoder,
        kernels,
        q_rows.tensor().buffer(),
        ctx_rows.tensor().buffer(),
        rows,
        None,
        max_rows_per_group,
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    assert_eq!(kv_fused.len(), prefix + rows, "len après append en lignes");
    assert_eq!(kv_loop.len(), prefix + rows);
    let fused_ctx = read_f32(ctx_rows.tensor());
    for (row, expected) in ctx_loop.iter().enumerate() {
        assert_bits_rows(
            &fused_ctx[row * q_dim..(row + 1) * q_dim],
            &read_f32(expected.tensor()),
        );
    }
    if format.is_quantized() {
        assert!(
            kv_quant_bytes(&kv_fused)? == kv_quant_bytes(&kv_loop)?,
            "{format:?}: KV en lignes ≠ boucle"
        );
        return Ok(());
    }
    let cells = (prefix + rows) * kv_dim;
    let read_kv = |tensor: &GpuTensor| {
        if format == KvFormat::Bf16 {
            read_bf16_as_f32(tensor)
        } else {
            read_f32(tensor)
        }
    };
    let (keys_fused, keys_loop) = (read_kv(kv_fused.keys()), read_kv(kv_loop.keys()));
    let (values_fused, values_loop) = (read_kv(kv_fused.values()), read_kv(kv_loop.values()));
    assert_bits_rows(&keys_fused[..cells], &keys_loop[..cells]);
    assert_bits_rows(&values_fused[..cells], &values_loop[..cells]);
    Ok(())
}

/// Oracle O1 de l'attention full en lignes (RoPE q/k, append KV, flash ou
/// 2-passes, hors préfixe NAX) : bits de la boucle par ligne pour R = 1..9,
/// KV f32, bf16 et quantifiés, de part et d'autre du seuil 2-passes.
#[test]
#[ignore = "GPU Metal requis : échoue explicitement sans device"]
fn full_attn_rows_fused_matches_row_loop_all_rows() -> Result<()> {
    full_attn_rows_fused_matches_row_loop_all_rows_body()
}

/// Poids affine u4 gs64 synthétique `[out_dim, in_dim]`, résolu sur `executor`.
fn dense_layer_u4(
    executor: &MetalExecutor,
    out_dim: usize,
    in_dim: usize,
    seed: usize,
    label: &'static str,
) -> Result<crate::metal_backend::MetalLinearWeightBuffers> {
    let groups = in_dim / 64;
    let packed = (0..out_dim * in_dim / 8)
        .map(|word| {
            (0..8).fold(0_u32, |acc, lane| {
                let q = ((word * 8 + lane).wrapping_mul(2_654_435_761) ^ seed) % 16;
                acc | ((q as u32) << (lane * 4))
            })
        })
        .collect();
    let scales: Vec<f32> = (0..out_dim * groups)
        .map(|i| bf16_round_to_f32(0.002 + 0.0001 * ((i + seed) % 17) as f32))
        .collect();
    let biases: Vec<f32> = scales.iter().map(|s| bf16_round_to_f32(-s * 7.5)).collect();
    let weight = crate::AffineQuantizedTensor::new(
        &[out_dim, in_dim / 8],
        packed,
        crate::Tensor::from_vec(vec![out_dim, groups], scales)?,
        crate::Tensor::from_vec(vec![out_dim, groups], biases)?,
        64,
        4,
    )?;
    executor.resolve_linear_weight_buffers(&crate::LinearWeight::AffineQuantized(weight), label)
}

/// Oracle O1 d'une couche full-attn dense (27B : hidden 5120, 24/4 têtes de
/// 256, gate de sortie, QKV concaténé) : la ligne `r` de
/// `encode_full_attn_dense_layer_rows` (norme d'entrée, QKV, RoPE, append,
/// attention, o_proj, queue dense) contre `encode_full_attn_dense_layer` pas
/// par pas, en bits, R = 1..9, skinny coupé. Couvre la condition de miroir de
/// la norme fusionnée au QKV dans `encode_full_attn_dense_layer_rows_impl`.
#[test]
#[ignore = "GPU Metal requis : échoue explicitement sans device"]
fn full_attn_dense_layer_rows_matches_mono_bits() -> Result<()> {
    dense_layer_rows_vs_mono(false)
}

/// Même oracle en vérification greedy stricte : skinny au seuil par défaut,
/// matmuls de 3 lignes et plus servis par le qmv-T (engagement vérifié).
#[test]
#[ignore = "GPU Metal requis : échoue explicitement sans device"]
fn full_attn_dense_layer_rows_strict_qmvt_matches_mono_bits() -> Result<()> {
    dense_layer_rows_vs_mono(true)
}

fn dense_layer_rows_vs_mono(strict: bool) -> Result<()> {
    let state = try_state()?.ok_or_else(|| {
        InferError::Metal("aucun device Metal : test GPU non exécuté".to_string())
    })?;
    let executor = MetalExecutor::new()?;
    let (hidden, q_heads, kv_heads, head_dim, inter) =
        (5120usize, 24usize, 4usize, 256usize, 1024usize);
    let (q_dim, kv_dim) = (q_heads * head_dim, kv_heads * head_dim);
    let qkv = dense_layer_u4(&executor, 2 * q_dim + 2 * kv_dim, hidden, 11, "dl_qkv")?;
    assert!(
        executor.full_attn_qkv_split_rms_applies(&qkv, hidden),
        "le mono doit fusionner la norme au QKV pour que l'oracle couvre le miroir"
    );
    let o_proj = dense_layer_u4(&executor, hidden, q_dim, 12, "dl_o")?;
    let gate_proj = dense_layer_u4(&executor, inter, hidden, 13, "dl_gate")?;
    let up_proj = dense_layer_u4(&executor, inter, hidden, 14, "dl_up")?;
    let down_proj = dense_layer_u4(&executor, hidden, inter, 15, "dl_down")?;
    let norm = |seed: usize, len: usize| -> Vec<f32> {
        (0..len).map(|i| 1.0 + 0.1 * pseudo(seed + i)).collect()
    };
    let (input_norm_data, post_norm_data) = (norm(100, hidden), norm(200, hidden));
    let (q_norm_data, k_norm_data) = (norm(300, head_dim), norm(400, head_dim));
    let input_norm = executor.cached_buffer_from_f32(&input_norm_data, "dl_input_norm")?;
    let post_norm = executor.cached_buffer_from_f32(&post_norm_data, "dl_post_norm")?;
    let q_norm = executor.cached_buffer_from_f32(&q_norm_data, "dl_q_norm")?;
    let k_norm = executor.cached_buffer_from_f32(&k_norm_data, "dl_k_norm")?;
    let tail_score_data = [1.0_f32];
    let tail_score = executor.cached_buffer_from_f32(&tail_score_data, "dl_tail_score")?;
    let frequencies = create_rope_frequencies(state.device(), 1.0e7, 64)?;
    let weights = || FullAttnDenseLayerWeights {
        rope_frequencies: &frequencies,
        input_norm: &input_norm,
        qkv_proj: Some(&qkv),
        qkv_proj_without_gate: false,
        value_norm: false,
        // Projections séparées inutilisées : le QKV concaténé les remplace.
        q_proj: &qkv,
        k_proj: &qkv,
        v_proj: &qkv,
        o_proj: &o_proj,
        q_norm: Some(&q_norm),
        k_norm: Some(&k_norm),
        post_norm: &post_norm,
        pre_feedforward_norm: None,
        post_feedforward_norm: None,
        layer_scalar: None,
        gate_proj: &gate_proj,
        up_proj: &up_proj,
        down_proj: &down_proj,
        tail_score: &tail_score,
        parallel_moe: None,
        sigmoid_moe: None,
    };
    let dims = |position: usize| FullAttnLayerDims {
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        attn_scalar: head_dim as f32,
        rope_dims: 64,
        rope_frequency_dim: 64,
        position,
        window_start: 0,
        eps: 1.0e-6,
        theta: 1.0e7,
        attn_output_gate: true,
    };
    let prefix = 40usize;
    let keys: Vec<f32> = (0..prefix * kv_dim).map(|i| pseudo(i + 3)).collect();
    let values: Vec<f32> = (0..prefix * kv_dim).map(|i| pseudo(i + 11)).collect();
    let input: Vec<f32> = (0..9 * hidden).map(|i| 4.0 * pseudo(5000 + i)).collect();
    let run = || -> Result<()> {
        let mut failures = Vec::new();
        for rows in 1..=9 {
            let mut kv_mono =
                state.full_attention_f32_for_test(prefix + 16, q_heads, kv_heads, head_dim)?;
            kv_mono.seed(&keys, &values, prefix)?;
            let mut kv_rows =
                state.full_attention_f32_for_test(prefix + 16, q_heads, kv_heads, head_dim)?;
            kv_rows.seed(&keys, &values, prefix)?;
            let mut mono = Vec::new();
            for r in 0..rows {
                let layer_in = lease_with(&state, &input[r * hidden..(r + 1) * hidden])?;
                let layer_out = state.scratch().lease(hidden, GpuElement::F32)?;
                let command_buffer = state.queue().new_command_buffer();
                let encoder = command_buffer.new_compute_command_encoder();
                state.encode_full_attn_dense_layer(
                    &executor,
                    encoder,
                    &mut Vec::new(),
                    &mut kv_mono,
                    weights(),
                    dims(prefix + r),
                    layer_in.tensor().buffer(),
                    layer_out.tensor().buffer(),
                )?;
                encoder.end_encoding();
                commit_and_wait(command_buffer)?;
                mono.extend(read_f32(layer_out.tensor()));
            }
            let layer_in = lease_with(&state, &input[..rows * hidden])?;
            let layer_out = state.scratch().lease(rows * hidden, GpuElement::F32)?;
            let command_buffer = state.queue().new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            state.encode_full_attn_dense_layer_rows(
                &executor,
                encoder,
                &mut Vec::new(),
                &mut kv_rows,
                weights(),
                dims(prefix),
                rows,
                layer_in.tensor().buffer(),
                layer_out.tensor().buffer(),
            )?;
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;
            let got = read_f32(layer_out.tensor());
            for r in 0..rows {
                let bad = got[r * hidden..(r + 1) * hidden]
                    .iter()
                    .zip(&mono[r * hidden..(r + 1) * hidden])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let worst = got[r * hidden..(r + 1) * hidden]
                    .iter()
                    .zip(&mono[r * hidden..(r + 1) * hidden])
                    .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                if bad > 0 {
                    failures.push(format!(
                        "R={rows} ligne {r}: {bad}/{hidden} (écart max {worst:e})"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "couche dense ≠ mono : {failures:#?}");
        Ok(())
    };
    if !strict {
        return crate::metal_backend::with_qmm_skinny_min_batch_override(usize::MAX, run);
    }
    let before = crate::metal_backend::qmvt_dispatches_for_test();
    let _greedy = crate::metal_backend::install_verify_greedy_scope(true);
    crate::metal_backend::with_verify_strict_override(true, run)?;
    assert!(
        crate::metal_backend::qmvt_dispatches_for_test() > before,
        "mode strict : aucun qmv-T engagé"
    );
    Ok(())
}

fn full_attn_rows_fused_matches_row_loop_all_rows_body() -> Result<()> {
    let state = try_state()?.ok_or_else(|| {
        InferError::Metal("aucun device Metal : test GPU non exécuté".to_string())
    })?;
    for rows in 1..=9 {
        for head_dim in [128, 256] {
            for format in [KvFormat::F32, KvFormat::Bf16, KvFormat::Q8] {
                run_rows_fused_case(&state, 5, 16, head_dim, format, None, rows)?;
                run_rows_fused_case(&state, 2050, 2064, head_dim, format, None, rows)?;
            }
        }
        run_rows_fused_case(&state, 4221, 4232, 256, KvFormat::F32, None, rows)?;
    }
    // Contextes longs du greedy à KV bf16 (≥ 16k), hors préfixe NAX.
    for rows in 2..=4 {
        for prefix in [16390, 32819] {
            run_rows_fused_case(&state, prefix, prefix + 8, 256, KvFormat::Bf16, None, rows)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU Metal requis : échoue explicitement sans device"]
fn full_attn_rows_fused_matches_row_loop() -> Result<()> {
    let state = try_state()?.ok_or_else(|| {
        InferError::Metal("aucun device Metal : test GPU non exécuté".to_string())
    })?;
    let formats = [
        KvFormat::F32,
        KvFormat::Bf16,
        KvFormat::Q8,
        KvFormat::K8V4,
        KvFormat::Q4,
    ];
    for head_dim in [128, 256] {
        for format in formats {
            // Flash en lignes (len courte, 2-passes si quantifié), puis 2-passes en
            // lignes (len ≥ 2048) en un chunk et en chunks d'une ligne.
            run_rows_fused_case(&state, 5, 16, head_dim, format, None, 3)?;
            run_rows_fused_case(&state, 2050, 2060, head_dim, format, None, 3)?;
            run_rows_fused_case(&state, 2050, 2060, head_dim, format, Some(1), 3)?;
        }
    }
    // Frontières de partition chevauchées par les 3 lignes : seuil flash/2-passes
    // (lignes 2047, 2048, 2049) et nombre de blocs split-K (4222 → 32, 4224 → 64).
    run_rows_fused_case(&state, 2046, 2052, 128, KvFormat::F32, None, 3)?;
    run_rows_fused_case(&state, 4221, 4226, 256, KvFormat::F32, None, 3)?;
    run_rows_fused_case(&state, 4221, 4226, 256, KvFormat::Q4, None, 3)?;
    run_rows_fused_case(&state, 4221, 4226, 128, KvFormat::K8V4, None, 3)?;
    // Capacité insuffisante : erreur AVANT tout encodage, `len` inchangé.
    let kernels = state.rows_kernels()?;
    let mut kv = state.full_attention_f32_for_test(4, POS_Q, POS_KV, 128)?;
    kv.seed(
        &vec![0.0; 2 * POS_KV * 128],
        &vec![0.0; 2 * POS_KV * 128],
        2,
    )?;
    let rows = state.scratch().lease(3 * POS_KV * 128, GpuElement::F32)?;
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let buffer = rows.tensor().buffer();
    let kv_dim = POS_KV * 128;
    assert!(matches!(
        kv.encode_append_kv_rows(encoder, kernels, buffer, 0, kv_dim, buffer, 0, kv_dim, 3),
        Err(InferError::Dimension(_))
    ));
    encoder.end_encoding();
    assert_eq!(kv.len(), 2);
    Ok(())
}

/// Attention en lignes fenêtrée (drafter DFlash) contre la boucle naïve fenêtrée
/// ligne par ligne et l'oracle CPU, mêmes entrées : la ligne `row` d'un bloc posé
/// après `context` positions n'attend que `[max(0, context+row+1−window), context+row+1)`.
/// Retourne l'écart max (rows vs naïf, rows vs CPU).
#[allow(
    clippy::too_many_arguments,
    reason = "cas de test : contexte, bloc, fenêtre, format et découpage explicites"
)]
fn run_rows_windowed_case(
    state: &DecodeResidentState,
    context: usize,
    block: usize,
    window: usize,
    head_dim: usize,
    format: KvFormat,
    max_rows_per_group: Option<usize>,
    eps: f32,
) -> Result<(f32, f32)> {
    let total = context + block;
    let q_dim = POS_Q * head_dim;
    let kv_dim = POS_KV * head_dim;
    // q amplifié : softmax piquée, pour qu'une position hors fenêtre comptée à
    // tort se voie nettement au-dessus de la tolérance.
    let q: Vec<f32> = (0..block * q_dim)
        .map(|i| 30.0 * pseudo(5000 + i))
        .collect();
    let keys: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 3)).collect();
    let values: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 11)).collect();
    let (keys_ref, values_ref): (Vec<f32>, Vec<f32>) = if format == KvFormat::Bf16 {
        (
            keys.iter().copied().map(bf16_round_to_f32).collect(),
            values.iter().copied().map(bf16_round_to_f32).collect(),
        )
    } else {
        (keys.clone(), values.clone())
    };
    let kernels = state.rows_kernels()?;
    let make_kv = |len: usize| -> Result<FullAttentionMetalState> {
        let mut kv =
            state.full_attention_format_for_test(total, POS_Q, POS_KV, head_dim, format)?;
        kv.seed(&keys[..len * kv_dim], &values[..len * kv_dim], len)?;
        Ok(kv)
    };
    let kv_rows = make_kv(total)?;
    let mut kv_loop = make_kv(context)?;
    let q_buf = lease_with(state, &q)?;
    let k_block = lease_with(state, &keys[context * kv_dim..])?;
    let v_block = lease_with(state, &values[context * kv_dim..])?;
    let ctx_rows = state.scratch().lease(block * q_dim, GpuElement::F32)?;
    let ctx_loop = state.scratch().lease(block * q_dim, GpuElement::F32)?;
    let q_row = state.scratch().lease(q_dim, GpuElement::F32)?;
    let ctx_row = state.scratch().lease(q_dim, GpuElement::F32)?;
    let scores = state.scratch().lease(POS_Q * total, GpuElement::F32)?;
    let executor = MetalExecutor::new()?;

    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    kv_rows.encode_attention_decode_rows_chunked(
        encoder,
        kernels,
        q_buf.tensor().buffer(),
        ctx_rows.tensor().buffer(),
        block,
        Some(window),
        max_rows_per_group,
    )?;
    // Référence GPU : boucle naïve de `encode_block_attention` (dflash.rs).
    for row in 0..block {
        let q_offset = (row * q_dim * 4) as u64;
        let kv_offset = (row * kv_dim * 4) as u64;
        kv_loop.encode_append_kv_rows(
            encoder,
            kernels,
            k_block.tensor().buffer(),
            kv_offset,
            kv_dim,
            v_block.tensor().buffer(),
            kv_offset,
            kv_dim,
            1,
        )?;
        executor.encode_copy_with_offsets(
            encoder,
            q_buf.tensor().buffer(),
            q_offset,
            q_row.tensor().buffer(),
            0,
            q_dim,
        )?;
        kv_loop.encode_attention_decode_windowed(
            encoder,
            q_row.tensor().buffer(),
            scores.tensor().buffer(),
            ctx_row.tensor().buffer(),
            (context + row + 1).saturating_sub(window),
        )?;
        executor.encode_copy_with_offsets(
            encoder,
            ctx_row.tensor().buffer(),
            0,
            ctx_loop.tensor().buffer(),
            q_offset,
            q_dim,
        )?;
    }
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let (rows_out, loop_out) = (read_f32(ctx_rows.tensor()), read_f32(ctx_loop.tensor()));
    let label = format!("context={context} block={block} window={window} d{head_dim} {format:?}");
    // `f32::max` ignore les NaN : une sortie non finie passerait l'écart à 0.
    let max_delta = |a: &[f32], b: &[f32]| {
        assert!(
            a.iter().chain(b).all(|value| value.is_finite()),
            "{label}: sortie non finie"
        );
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };
    let (mut vs_loop, mut vs_cpu) = (0.0_f32, 0.0_f32);
    for row in 0..block {
        let len = context + row + 1;
        let start = len.saturating_sub(window);
        let range = row * q_dim..(row + 1) * q_dim;
        let cpu = cpu_attention_windowed(
            &q[range.clone()],
            &keys_ref,
            &values_ref,
            POS_Q,
            POS_KV,
            head_dim,
            len,
            start,
        );
        let d_loop = max_delta(&rows_out[range.clone()], &loop_out[range.clone()]);
        let d_cpu = max_delta(&rows_out[range.clone()], &cpu);
        assert!(
            d_loop <= eps,
            "{label} ligne {row}: rows vs naïf {d_loop:e} > {eps:e}"
        );
        assert!(
            d_cpu <= eps,
            "{label} ligne {row}: rows vs CPU {d_cpu:e} > {eps:e}"
        );
        if 4 * start >= window {
            // Quand la fenêtre exclut une part notable du contexte, elle change
            // réellement le résultat : sans elle, l'écart dépasse largement la
            // tolérance (le test discrimine bien la borne basse). Exclure quelques
            // positions sur 2048 reste, lui, sous la tolérance.
            let unwindowed = cpu_attention_windowed(
                &q[range.clone()],
                &keys_ref,
                &values_ref,
                POS_Q,
                POS_KV,
                head_dim,
                len,
                0,
            );
            let gap = max_delta(&cpu, &unwindowed);
            assert!(
                gap > 10.0 * eps,
                "{label} ligne {row}: fenêtre sans effet ({gap:e})"
            );
        }
        vs_loop = vs_loop.max(d_loop);
        vs_cpu = vs_cpu.max(d_cpu);
    }
    Ok((vs_loop, vs_cpu))
}

#[test]
#[ignore = "GPU Metal requis : échoue explicitement sans device"]
fn full_attn_rows_windowed_matches_naive_and_cpu() -> Result<()> {
    let state = try_state()?.ok_or_else(|| {
        InferError::Metal("aucun device Metal : test GPU non exécuté".to_string())
    })?;
    // Tolérance : naïf, flash et split-K réduisent la même softmax dans des
    // ordres différents (exp rapide, max glissant). Écart observé ≤ 2e-8 sur des
    // sorties ~1e-1 (imprimé en fin de test) : 1e-6 garde une marge ×50.
    const EPS: f32 = 1.0e-6;
    let mut worst = (0.0_f32, 0.0_f32);
    for head_dim in [128, 256] {
        for format in [KvFormat::F32, KvFormat::Bf16] {
            // (contexte, bloc, fenêtre, lignes par groupe) : flash en lignes.
            for (context, block, window, group) in [
                (5, 4, 16, None),     // contexte + bloc < fenêtre
                (12, 4, 16, None),    // dernière ligne = fenêtre
                (14, 4, 16, None),    // bloc qui franchit la fenêtre
                (16, 4, 16, None),    // contexte = fenêtre
                (40, 8, 16, None),    // contexte > fenêtre
                (40, 8, 16, Some(3)), // queue de chunk (3 + 3 + 2)
                (40, 8, 16, Some(1)),
                // Fenêtre < bloc : la borne basse tombe dans les lignes du bloc.
                (10, 8, 4, None),
                (40, 8, 3, None),
                (40, 8, 3, Some(3)),
                (40, 8, 1, None), // chaque ligne ne voit que sa propre position
                // 2-passes (longueur effective = fenêtre ≥ seuil 2048) : bloc qui
                // franchit la bascule flash → 2-passes, puis fenêtre pleine.
                (2044, 8, 2048, None),
                (4000, 16, 2048, None),
                (4000, 16, 2048, Some(3)),
                // Bascule du nombre de blocs split-K (4223 → 32, 4224 → 64).
                (4220, 6, 4224, None),
                (4300, 6, 4224, None),
            ] {
                let (d_loop, d_cpu) = run_rows_windowed_case(
                    &state, context, block, window, head_dim, format, group, EPS,
                )?;
                worst = (worst.0.max(d_loop), worst.1.max(d_cpu));
            }
        }
    }
    eprintln!(
        "rows fenêtré : écart max vs naïf {:e}, vs CPU {:e}",
        worst.0, worst.1
    );
    // Fenêtre sur KV quantifié ou nulle : refus explicite.
    let kernels = state.rows_kernels()?;
    let kv_dim = POS_KV * 128;
    let mut kv = state.full_attention_format_for_test(8, POS_Q, POS_KV, 128, KvFormat::Q8)?;
    kv.seed(&vec![0.0; 4 * kv_dim], &vec![0.0; 4 * kv_dim], 4)?;
    let q = state.scratch().lease(POS_Q * 128, GpuElement::F32)?;
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let buffer = q.tensor().buffer();
    assert!(matches!(
        kv.encode_attention_decode_rows_chunked(encoder, kernels, buffer, buffer, 1, Some(2), None),
        Err(InferError::Config(_))
    ));
    let mut kv = state.full_attention_format_for_test(8, POS_Q, POS_KV, 128, KvFormat::F32)?;
    kv.seed(&vec![0.0; 4 * kv_dim], &vec![0.0; 4 * kv_dim], 4)?;
    assert!(matches!(
        kv.encode_attention_decode_rows_chunked(encoder, kernels, buffer, buffer, 1, Some(0), None),
        Err(InferError::Dimension(_))
    ));
    encoder.end_encoding();
    Ok(())
}

#[test]
#[ignore = "GPU Metal requis : échoue explicitement sans device"]
fn gpu_position_two_cycles_one_command_buffer_matches_host_positions() -> Result<()> {
    let state = try_state()?.ok_or_else(|| {
        InferError::Metal("aucun device Metal : test GPU non exécuté".to_string())
    })?;
    // Flash single-pass (len courte), puis 2-passes split-K (len ≥ 2048 par défaut).
    run_gpu_position_case(&state, 5, 16)?;
    run_gpu_position_case(&state, 2050, 2060)
}

// ---------------------------------------------------------------------------
// Drafter DFlash 2 résident : oracle CPU `DFlashDraft` sur des poids synthétiques.
// ---------------------------------------------------------------------------

#[cfg(feature = "devtools")]
mod dflash_resident {
    use super::super::dflash::DFlashResident;
    use super::*;
    use crate::devtools::{
        DFlashAttentionWeights, DFlashConv, DFlashDraft, DFlashDraftInfo, DFlashDraftLayer,
        DFlashSelector,
    };
    use crate::{ForwardRuntime, GatedMlp, Linear, LinearWeight, Tensor};

    const HIDDEN: usize = 64;
    const INTER: usize = 96;
    const Q_HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 128;
    const TARGET_LAYERS: usize = 2;
    const CONV_K: usize = 2;
    const CONV_GROUP: usize = 16;
    const VOCAB: usize = 40;
    const RANK: usize = 8;
    const TOP_K: usize = 3;
    const BLOCK: usize = 4;
    const CONTEXT: usize = 5;
    const CAPACITY: usize = 16;
    const LAYERS: usize = 2;

    fn tensor(shape: &[usize], seed: usize, scale: f32) -> Tensor {
        let len: usize = shape.iter().product();
        Tensor::from_vec(
            shape.to_vec(),
            (0..len).map(|i| pseudo(seed + i) * scale).collect(),
        )
        .expect("invariant: tenseur synthétique")
    }

    fn norm(dim: usize, seed: usize) -> Tensor {
        Tensor::from_vec(
            vec![dim],
            (0..dim).map(|i| 1.0 + 0.5 * pseudo(seed + i)).collect(),
        )
        .expect("invariant: norme synthétique")
    }

    fn linear(rows: usize, cols: usize, seed: usize) -> Linear {
        Linear::new(tensor(&[rows, cols], seed, 1.0), None).expect("invariant: linéaire")
    }

    fn conv(seed: usize) -> DFlashConv {
        DFlashConv {
            base_kernel: tensor(&[2, CONV_K, HIDDEN], seed, 3.0),
            kernel_projection: linear(2 * CONV_K * (HIDDEN / CONV_GROUP), HIDDEN, seed + 1000),
            kernel_size: CONV_K,
            group_size: CONV_GROUP,
        }
    }

    fn draft(window: Option<usize>) -> DFlashDraft {
        draft_with_head_dim(window, HEAD_DIM)
    }

    fn draft_with_head_dim(window: Option<usize>, head_dim: usize) -> DFlashDraft {
        let layers = (0..LAYERS)
            .map(|layer| {
                let seed = 10_000 * (layer + 1);
                DFlashDraftLayer {
                    input_norm: norm(HIDDEN, seed + 1),
                    attention: DFlashAttentionWeights {
                        q_proj: linear(Q_HEADS * head_dim, HIDDEN, seed + 2),
                        k_proj: linear(KV_HEADS * head_dim, HIDDEN, seed + 3),
                        v_proj: linear(KV_HEADS * head_dim, HIDDEN, seed + 4),
                        o_proj: linear(HIDDEN, Q_HEADS * head_dim, seed + 5),
                        q_norm: norm(head_dim, seed + 6),
                        k_norm: norm(head_dim, seed + 7),
                    },
                    post_attention_norm: norm(HIDDEN, seed + 8),
                    mlp: GatedMlp::new(
                        linear(INTER, HIDDEN, seed + 9),
                        linear(INTER, HIDDEN, seed + 10),
                        linear(HIDDEN, INTER, seed + 11),
                    ),
                    attention_conv: Some(conv(seed + 12)),
                    mlp_conv: Some(conv(seed + 13)),
                }
            })
            .collect();
        DFlashDraft {
            snapshot_sources: Default::default(),
            info: DFlashDraftInfo {
                draft_dir: std::path::PathBuf::new(),
                weight_path: std::path::PathBuf::new(),
                tensor_count: 0,
                block_size: BLOCK,
                mask_token_id: 1,
                target_layer_ids: (0..TARGET_LAYERS).collect(),
                num_hidden_layers: LAYERS,
                hidden_size: HIDDEN,
                intermediate_size: INTER,
                num_attention_heads: Q_HEADS,
                num_key_value_heads: KV_HEADS,
                head_dim,
                rms_norm_eps: 1.0e-6,
                rope_theta: 10_000.0,
                layer_types: vec![
                    if window.is_some() {
                        "sliding_attention"
                    } else {
                        "full_attention"
                    }
                    .to_string();
                    LAYERS
                ],
                sliding_window: window,
                vocab_size: VOCAB,
                conv_kernel_size: CONV_K,
                conv_group_size: CONV_GROUP,
                selector_rank: RANK,
                selector_top_k: TOP_K,
            },
            quant: None,
            hidden_norm: norm(HIDDEN, 3),
            fc: linear(HIDDEN, TARGET_LAYERS * HIDDEN, 5),
            layers,
            norm: norm(HIDDEN, 7),
            selector: Some(DFlashSelector {
                hidden_projection: linear(RANK, HIDDEN, 11),
                predecessor_codebook: tensor(&[VOCAB, RANK], 13, 1.0).into(),
                successor_codebook: tensor(&[VOCAB, RANK], 17, 1.0).into(),
                rank: RANK,
                top_k: TOP_K,
            }),
        }
    }

    use crate::oracle::assert_close_rel as assert_close;

    fn run_case(window: Option<usize>) -> Result<()> {
        let Some(mut state) = try_state()? else {
            return Ok(());
        };
        let executor = MetalExecutor::new()?;
        let draft = draft(window);
        let selector = draft.selector.as_ref().expect("invariant: sélecteur");
        let lm_head = tensor(&[VOCAB, HIDDEN], 19, 4.0);
        let target_hidden = tensor(&[CONTEXT, TARGET_LAYERS * HIDDEN], 23, 8.0);
        let noise = tensor(&[BLOCK, HIDDEN], 29, 8.0);
        let anchor = 7usize;

        // Oracle CPU.
        let projected = draft.project_target_hidden(&target_hidden, ForwardRuntime::cpu())?;
        let states = draft.forward_projected_context(&noise, &projected, ForwardRuntime::cpu())?;
        let logits = states.matmul_rhs_t(&lm_head)?;
        let mut candidates_cpu = Vec::new();
        for row in 1..BLOCK {
            let mut row_candidates = selector.top_candidates(logits.row_slice(row)?);
            row_candidates.sort_by_key(|(token, _)| *token);
            candidates_cpu.push(row_candidates);
        }
        let block_states =
            Tensor::from_vec(vec![BLOCK - 1, HIDDEN], states.data()[HIDDEN..].to_vec())?;
        let path_cpu = selector.select(
            &block_states,
            &candidates_cpu,
            anchor,
            ForwardRuntime::cpu(),
        )?;

        // Chemin résident.
        let mut resident = DFlashResident::new(&state, &executor, &draft, CAPACITY)?;
        let hidden_buf = state.persistent(CONTEXT * TARGET_LAYERS * HIDDEN, GpuElement::F32)?;
        write_f32_at(&hidden_buf, 0, target_hidden.data())?;
        let noise_buf = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        write_f32_at(&noise_buf, 0, noise.data())?;
        let out_states = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        let out_index = state.persistent((BLOCK - 1) * TOP_K, GpuElement::U32)?;
        let out_value = state.persistent((BLOCK - 1) * TOP_K, GpuElement::F32)?;
        let out_projected = state.persistent(BLOCK * RANK, GpuElement::F32)?;
        let lm_head_buf = executor
            .resolve_linear_weight_buffers(&LinearWeight::Dense(lm_head.clone()), "test_lm_head")?;

        let command_buffer = state.queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let mut owned = Vec::new();
        resident.encode_context_append(
            &state,
            &executor,
            encoder,
            &mut owned,
            hidden_buf.buffer(),
            CONTEXT,
        )?;
        assert_eq!(resident.context_len(), CONTEXT);
        resident.encode_block(
            &state,
            &executor,
            encoder,
            &mut owned,
            noise_buf.buffer(),
            BLOCK,
            out_states.buffer(),
        )?;
        resident.encode_block_candidates(
            &state,
            &executor,
            encoder,
            &mut owned,
            out_states.buffer(),
            BLOCK,
            &lm_head_buf,
            TOP_K,
            out_index.buffer(),
            out_value.buffer(),
            Some(out_projected.buffer()),
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;

        assert_close(
            "états du bloc",
            &read_f32(&out_states),
            states.data(),
            2.0e-3,
        );
        let indices =
            crate::metal_backend::read_u32_buffer(out_index.buffer(), (BLOCK - 1) * TOP_K)?;
        let values = read_f32(&out_value);
        let mut candidates_gpu = Vec::new();
        for row in 0..BLOCK - 1 {
            let mut row_candidates: Vec<(usize, f32)> = (0..TOP_K)
                .map(|k| (indices[row * TOP_K + k] as usize, values[row * TOP_K + k]))
                .collect();
            row_candidates.sort_by_key(|(token, _)| *token);
            let tokens_gpu: Vec<usize> = row_candidates.iter().map(|(t, _)| *t).collect();
            let tokens_cpu: Vec<usize> = candidates_cpu[row].iter().map(|(t, _)| *t).collect();
            assert_eq!(tokens_gpu, tokens_cpu, "top-k ligne {}", row + 1);
            candidates_gpu.push(row_candidates);
        }
        let projected_gpu = read_f32(&out_projected);
        let path_gpu =
            selector.select_projected(&projected_gpu[RANK..], &candidates_gpu, anchor)?;
        assert_eq!(
            path_gpu, path_cpu,
            "parcours du sélecteur (fenêtre {window:?})"
        );
        Ok(())
    }

    #[test]
    fn dflash_resident_block_matches_cpu() -> Result<()> {
        run_case(None)?;
        // Fenêtre plus courte que contexte + bloc : chemin ligne par ligne fenêtré.
        run_case(Some(3))
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Même semis, mêmes formes de matmul, mêmes blocs et mêmes commits : seule
    /// l'origine physique diffère. Un GPU absent fait échouer cet oracle explicite.
    fn fixed_base_case(window: usize, prompt: usize, head_dim: usize) -> Result<()> {
        let mut state = try_state()?.ok_or_else(|| InferError::Metal("GPU Metal requis".into()))?;
        let executor = MetalExecutor::new()?;
        let draft = draft_with_head_dim(Some(window), head_dim);
        let selector = draft.selector.as_ref().expect("invariant: sélecteur");
        let skip = prompt.saturating_sub(window);
        let retained = prompt - skip;
        let max_new = 8;
        let capacity = retained + max_new + BLOCK + 1;
        let mut full =
            DFlashResident::new(&state, &executor, &draft, prompt + max_new + BLOCK + 1)?;
        let mut fixed = DFlashResident::new(&state, &executor, &draft, capacity)?;
        full.skip_context(skip)?;
        fixed.rebase(skip)?;
        let hidden = tensor(&[retained, TARGET_LAYERS * HIDDEN], 23 + skip, 8.0);
        let hidden_buf = state.persistent(retained * TARGET_LAYERS * HIDDEN, GpuElement::F32)?;
        write_f32_at(&hidden_buf, 0, hidden.data())?;
        let noise_buf = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        let out_states = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        let out_index = state.persistent((BLOCK - 1) * TOP_K, GpuElement::U32)?;
        let out_value = state.persistent((BLOCK - 1) * TOP_K, GpuElement::F32)?;
        let out_projected = state.persistent(BLOCK * RANK, GpuElement::F32)?;
        let lm_head = executor.resolve_linear_weight_buffers(
            &LinearWeight::Dense(tensor(&[VOCAB, HIDDEN], 19, 4.0)),
            "test_lm_head",
        )?;
        for resident in [&mut full, &mut fixed] {
            let cb = state.queue().new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            let mut owned = Vec::new();
            resident.encode_context_append(
                &state,
                &executor,
                encoder,
                &mut owned,
                hidden_buf.buffer(),
                retained,
            )?;
            encoder.end_encoding();
            commit_and_wait(cb)?;
            assert_eq!(resident.context_len(), prompt);
        }
        // Rebase après semis : refus sans mutation.
        assert!(matches!(fixed.rebase(skip), Err(InferError::Dimension(_))));
        // Rejets (0), acceptation partielle (1), puis bloc complet (BLOCK).
        // Les deux premiers blocs identiques sont reproposés sans aucun commit.
        for (turn, committed) in [0, 0, 1, BLOCK, 0].into_iter().enumerate() {
            let noise = tensor(&[BLOCK, HIDDEN], if turn < 2 { 29 } else { 29 + turn }, 8.0);
            write_f32_at(&noise_buf, 0, noise.data())?;
            let context = full.context_len();
            let useful_from = context.saturating_sub(window);
            let mut reference = None;
            for resident in [&mut full, &mut fixed] {
                let before = resident
                    .context_kv_for_test()
                    .map(|kv| kv.read_rows(useful_from, context - useful_from))
                    .collect::<Result<Vec<_>>>()?;
                let cb = state.queue().new_command_buffer();
                let encoder = cb.new_compute_command_encoder();
                let mut owned = Vec::new();
                resident.encode_block(
                    &state,
                    &executor,
                    encoder,
                    &mut owned,
                    noise_buf.buffer(),
                    BLOCK,
                    out_states.buffer(),
                )?;
                resident.encode_block_candidates(
                    &state,
                    &executor,
                    encoder,
                    &mut owned,
                    out_states.buffer(),
                    BLOCK,
                    &lm_head,
                    TOP_K,
                    out_index.buffer(),
                    out_value.buffer(),
                    Some(out_projected.buffer()),
                )?;
                encoder.end_encoding();
                commit_and_wait(cb)?;
                let indices =
                    crate::metal_backend::read_u32_buffer(out_index.buffer(), (BLOCK - 1) * TOP_K)?;
                let values = read_f32(&out_value);
                let projected = read_f32(&out_projected);
                let candidates: Vec<Vec<(usize, f32)>> = indices
                    .chunks_exact(TOP_K)
                    .zip(values.chunks_exact(TOP_K))
                    .map(|(ids, scores)| {
                        ids.iter()
                            .zip(scores)
                            .map(|(&id, &score)| (id as usize, score))
                            .collect()
                    })
                    .collect();
                let path = selector.select_projected(&projected[RANK..], &candidates, 7)?;
                let after = resident
                    .context_kv_for_test()
                    .map(|kv| kv.read_rows(useful_from, context - useful_from))
                    .collect::<Result<Vec<_>>>()?;
                let kv_bits = |rows: &Vec<(Vec<f32>, Vec<f32>)>| {
                    rows.iter()
                        .map(|(k, v)| (bits(k), bits(v)))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    kv_bits(&before),
                    kv_bits(&after),
                    "bloc temporaire: KV commis altéré"
                );
                assert_eq!(resident.context_len(), context);
                let result = (
                    bits(&read_f32(&out_states)),
                    indices,
                    bits(&values),
                    bits(&projected),
                    path,
                    kv_bits(&after),
                );
                if let Some(reference) = &reference {
                    assert_eq!(
                        &result, reference,
                        "base fixe: W={window}, P={prompt}, tour={turn}"
                    );
                } else {
                    reference = Some(result);
                }
            }
            for kv in fixed.context_kv_for_test() {
                assert_eq!(kv.capacity(), capacity);
                assert_eq!(kv.len(), context);
                assert_eq!(kv.stored_len(), context - skip);
                assert_eq!(
                    kv.rows_fused_supported(),
                    skip == 0 && super::super::utils::flash_sdpa_enabled()
                );
                assert_eq!(
                    kv.dflash_rows_supported(Some(window)),
                    super::super::utils::flash_sdpa_enabled()
                );
            }
            if committed > 0 {
                let accepted = tensor(&[committed, TARGET_LAYERS * HIDDEN], 500 + turn, 8.0);
                // Buffer distinct, assez grand même pour les prompts très courts.
                let accepted_buf =
                    state.persistent(committed * TARGET_LAYERS * HIDDEN, GpuElement::F32)?;
                write_f32_at(&accepted_buf, 0, accepted.data())?;
                for resident in [&mut full, &mut fixed] {
                    let cb = state.queue().new_command_buffer();
                    let encoder = cb.new_compute_command_encoder();
                    let mut owned = Vec::new();
                    resident.encode_context_append(
                        &state,
                        &executor,
                        encoder,
                        &mut owned,
                        accepted_buf.buffer(),
                        committed,
                    )?;
                    encoder.end_encoding();
                    commit_and_wait(cb)?;
                }
            }
        }
        Ok(())
    }

    /// W=2048 couvre le split-K ; W=64 couvre le flash et les chunks de semis.
    fn fixed_base_matrix(rows: bool) -> Result<()> {
        assert_eq!(
            crate::runtime_flags::dflash_windowed_rows(),
            rows,
            "lancer avec SARAGOSSA_RUST_DFLASH_WINDOWED_ROWS={}",
            u8::from(rows)
        );
        assert!(
            super::super::utils::flash_sdpa_enabled(),
            "FLASH_SDPA=1 requis"
        );
        assert!(
            super::super::utils::sdpa_2pass_enabled(),
            "SDPA_2PASS=1 requis"
        );
        assert_eq!(super::super::utils::sdpa_2pass_min_len(), 2048);
        for head_dim in [128, 256] {
            for window in [64, 2048] {
                for prompt in [3, window - 1, window, window + 1, window * 16 + 1] {
                    fixed_base_case(window, prompt, head_dim)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU Metal requis, DFLASH_WINDOWED_ROWS=1"]
    fn dflash_fixed_base_rows_matches_full_bits() -> Result<()> {
        fixed_base_matrix(true)
    }

    #[test]
    #[ignore = "GPU Metal requis, DFLASH_WINDOWED_ROWS=0"]
    fn dflash_fixed_base_fallback_matches_full_bits() -> Result<()> {
        fixed_base_matrix(false)
    }

    /// Début absolu non nul devenu zéro local : doit garder le kernel naïf
    /// du KV plein, même au seuil split-K et dans les deux formats denses.
    #[test]
    #[ignore = "GPU Metal requis"]
    fn dflash_fixed_base_window_start_bits() -> Result<()> {
        let state = try_state()?.ok_or_else(|| InferError::Metal("GPU Metal requis".into()))?;
        for bf16 in [false, true] {
            for window in [64, 2048] {
                let base = 65;
                let make = |capacity| {
                    if bf16 {
                        state.full_attention_bf16_for_test(capacity, Q_HEADS, KV_HEADS, HEAD_DIM)
                    } else {
                        state.full_attention_f32_for_test(capacity, Q_HEADS, KV_HEADS, HEAD_DIM)
                    }
                };
                let mut full = make(base + window)?;
                let mut fixed = make(window)?;
                fixed.rebase(base)?;
                let keys = tensor(&[base + window, KV_HEADS * HEAD_DIM], 53, 1.0);
                let values = tensor(&[base + window, KV_HEADS * HEAD_DIM], 71, 2.0);
                full.seed(keys.data(), values.data(), base + window)?;
                fixed.seed(
                    &keys.data()[base * KV_HEADS * HEAD_DIM..],
                    &values.data()[base * KV_HEADS * HEAD_DIM..],
                    base + window,
                )?;
                let q = tensor(&[Q_HEADS * HEAD_DIM], 97, 1.0);
                let reference = bits(&full.attention_decode_windowed(q.data(), base)?);
                assert_eq!(
                    reference,
                    bits(&fixed.attention_decode_windowed(q.data(), base)?)
                );
                // Mutation d'une ligne vers le passé, mêmes octets physiques :
                // la garde de rétention seule ne suffit pas, l'oracle doit rougir.
                let mut shifted = make(window)?;
                shifted.rebase(base - 1)?;
                shifted.seed(
                    &keys.data()[base * KV_HEADS * HEAD_DIM..],
                    &values.data()[base * KV_HEADS * HEAD_DIM..],
                    base - 1 + window,
                )?;
                assert_ne!(
                    reference,
                    bits(&shifted.attention_decode_windowed(q.data(), base)?),
                    "l'oracle doit détecter une base décalée d'une ligne"
                );
            }
        }
        Ok(())
    }

    type ContextSnapshot = Vec<(usize, usize, Vec<u32>, Vec<u32>)>;

    fn context_snapshot(resident: &DFlashResident, base: usize) -> Result<ContextSnapshot> {
        resident
            .context_kv_for_test()
            .map(|kv| {
                let (k, v) = kv.read_rows(base, kv.stored_len())?;
                Ok((kv.len(), kv.stored_len(), bits(&k), bits(&v)))
            })
            .collect()
    }

    /// Remplit la réserve max_new + ancre, propose jusqu'au dernier slot,
    /// puis remplit aussi la réserve temporaire : l'append suivant est atomiquement refusé.
    #[test]
    #[ignore = "GPU Metal requis"]
    fn dflash_fixed_base_capacity_boundary() -> Result<()> {
        let mut state = try_state()?.ok_or_else(|| InferError::Metal("GPU Metal requis".into()))?;
        let executor = MetalExecutor::new()?;
        let (window, prompt, max_new) = (64, 1024, 8);
        let base = prompt - window;
        let capacity = window + max_new + BLOCK + 1;
        let mut resident = DFlashResident::new(&state, &executor, &draft(Some(window)), capacity)?;
        resident.rebase(base)?;
        let hidden = state.persistent(window * TARGET_LAYERS * HIDDEN, GpuElement::F32)?;
        write_f32_at(
            &hidden,
            0,
            tensor(&[window, TARGET_LAYERS * HIDDEN], 23, 8.0).data(),
        )?;
        let noise = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        write_f32_at(&noise, 0, tensor(&[BLOCK, HIDDEN], 29, 8.0).data())?;
        let out = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        for rows in [window, max_new, 1] {
            let cb = state.queue().new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            let mut owned = Vec::new();
            resident.encode_context_append(
                &state,
                &executor,
                encoder,
                &mut owned,
                hidden.buffer(),
                rows,
            )?;
            encoder.end_encoding();
            commit_and_wait(cb)?;
        }
        assert_eq!(resident.context_len(), prompt + max_new + 1);
        for kv in resident.context_kv_for_test() {
            assert_eq!(kv.stored_len() + BLOCK, kv.capacity());
        }
        let before = context_snapshot(&resident, base)?;
        let cb = state.queue().new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        let mut owned = Vec::new();
        resident.encode_block(
            &state,
            &executor,
            encoder,
            &mut owned,
            noise.buffer(),
            BLOCK,
            out.buffer(),
        )?;
        encoder.end_encoding();
        commit_and_wait(cb)?;
        assert_eq!(resident.context_len(), prompt + max_new + 1);
        assert_eq!(context_snapshot(&resident, base)?, before);

        // Consomme les slots du bloc temporaire pour tester la borne physique d'append.
        let cb = state.queue().new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        resident.encode_context_append(
            &state,
            &executor,
            encoder,
            &mut owned,
            hidden.buffer(),
            BLOCK,
        )?;
        encoder.end_encoding();
        commit_and_wait(cb)?;
        assert_eq!(resident.context_len(), base + capacity);
        for kv in resident.context_kv_for_test() {
            assert_eq!(kv.stored_len(), kv.capacity());
        }
        let before = context_snapshot(&resident, base)?;
        let cb = state.queue().new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        let result = resident.encode_context_append(
            &state,
            &executor,
            encoder,
            &mut owned,
            hidden.buffer(),
            1,
        );
        encoder.end_encoding();
        assert!(
            matches!(result, Err(InferError::Dimension(ref message))
            if message == &format!("append KV rows: {capacity} + 1 lignes hors capacité {capacity}")),
            "refus de capacité attendu, reçu {result:?}"
        );
        commit_and_wait(cb)?;
        assert_eq!(resident.context_len(), base + capacity);
        assert_eq!(context_snapshot(&resident, base)?, before);
        Ok(())
    }

    /// Contrôle négatif : une mutation base = P-W+1 perd une ligne requise.
    /// L'oracle doit refuser la proposition, avant toute écriture temporaire.
    #[test]
    #[ignore = "GPU Metal requis"]
    fn dflash_fixed_base_rejects_shifted_base() -> Result<()> {
        let mut state = try_state()?.ok_or_else(|| InferError::Metal("GPU Metal requis".into()))?;
        let executor = MetalExecutor::new()?;
        let (window, prompt) = (64, 1024);
        let capacity = window + BLOCK + 1;
        let hidden = tensor(&[window, TARGET_LAYERS * HIDDEN], 23, 8.0);
        let hidden_buf = state.persistent(window * TARGET_LAYERS * HIDDEN, GpuElement::F32)?;
        let noise = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        write_f32_at(&noise, 0, tensor(&[BLOCK, HIDDEN], 29, 8.0).data())?;
        let out = state.persistent(BLOCK * HIDDEN, GpuElement::F32)?;
        // Même modèle, capacité, contexte absolu, bruit et suffixe capturé.
        // Seule la base décalée retire la première ligne requise au témoin.
        for shift in [0, 1] {
            let mut resident =
                DFlashResident::new(&state, &executor, &draft(Some(window)), capacity)?;
            let base = prompt - window + shift;
            resident.rebase(base)?;
            write_f32_at(
                &hidden_buf,
                0,
                &hidden.data()[shift * TARGET_LAYERS * HIDDEN..],
            )?;
            let cb = state.queue().new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            let mut owned = Vec::new();
            resident.encode_context_append(
                &state,
                &executor,
                encoder,
                &mut owned,
                hidden_buf.buffer(),
                window - shift,
            )?;
            encoder.end_encoding();
            commit_and_wait(cb)?;
            assert_eq!(resident.context_len(), prompt);
            let before = context_snapshot(&resident, base)?;
            for kv in resident.context_kv_for_test() {
                assert!(kv.stored_len() + BLOCK <= kv.capacity());
            }
            let cb = state.queue().new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            let result = resident.encode_block(
                &state,
                &executor,
                encoder,
                &mut owned,
                noise.buffer(),
                BLOCK,
                out.buffer(),
            );
            encoder.end_encoding();
            if shift == 0 {
                result?;
            } else {
                assert!(
                    matches!(result, Err(InferError::Dimension(ref message))
                    if message == "DFlash base 961 > début de fenêtre 960 (contexte 1024)"),
                    "refus de base attendu, reçu {result:?}"
                );
            }
            commit_and_wait(cb)?;
            assert_eq!(resident.context_len(), prompt);
            assert_eq!(context_snapshot(&resident, base)?, before);
        }
        Ok(())
    }
}

/// Semis de l'arène depuis une vue GPU partagée (K/V d'un prefill complet) :
/// mêmes octets que l'écriture CPU, en f32 comme en bf16 (arrondi au plus
/// proche pair des deux côtés, égalités comprises), sur un segment CPU suivi
/// d'une vue décalée.
#[test]
fn kv_seed_from_shared_view_matches_cpu_bytes() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads, head_dim) = (8, 2, 128);
    let kv_dim = kv_heads * head_dim;
    let rows = 5;
    // Valeurs quelconques et égalités bf16 exactes (bit 15 seul sous la coupe).
    let values: Vec<f32> = (0..(rows + 1) * kv_dim)
        .map(|i| {
            if i % 7 == 0 {
                f32::from_bits(0x3f80_8000 + ((i as u32 & 1) << 16))
            } else {
                (i as f32 * 0.3711).sin() * 13.0
            }
        })
        .collect();
    let buffer = state.device().new_buffer_with_data(
        values.as_ptr().cast(),
        (values.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    // La vue saute la première ligne : offset non nul dans le buffer source.
    // SAFETY: buffer propre au test, plus écrit après sa création.
    #[expect(unsafe_code, reason = "vue partagée sur un buffer de test figé")]
    let view =
        unsafe { crate::metal_backend::SharedF32Rows::new(buffer, kv_dim, (rows - 1) * kv_dim)? };
    let head = &values[..kv_dim];
    let bits: Vec<u16> = values.iter().copied().map(f32_to_bf16_bits).collect();
    let rounded: Vec<f32> = bits
        .iter()
        .map(|&bits| f32::from_bits(u32::from(bits) << 16))
        .collect();
    let bf16_buffer = state.device().new_buffer_with_data(
        bits.as_ptr().cast(),
        (bits.len() * std::mem::size_of::<u16>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    // SAFETY: buffer propre au test, plus écrit après sa création.
    #[expect(unsafe_code, reason = "vue partagée sur un buffer de test figé")]
    let bf16_view = unsafe {
        crate::metal_backend::SharedBf16Rows::new(bf16_buffer, kv_dim, (rows - 1) * kv_dim)?
    };
    for bf16 in [false, true] {
        // Variantes de test : dtype forcé, indépendant de SARAGOSSA_RUST_KV_BF16.
        let arena = |state: &DecodeResidentState| {
            if bf16 {
                state.full_attention_bf16_for_test(rows + 2, q_heads, kv_heads, head_dim)
            } else {
                state.full_attention_f32_for_test(rows + 2, q_heads, kv_heads, head_dim)
            }
        };
        let mut gpu = arena(&state)?;
        let mut cpu = arena(&state)?;
        let element = if bf16 {
            GpuElement::Bf16
        } else {
            GpuElement::F32
        };
        assert_eq!(gpu.keys().element(), element);
        let shared = [KvSegment::Cpu(head), KvSegment::Shared(&view)];
        let copied = [KvSegment::Cpu(head), KvSegment::Cpu(view.as_slice())];
        gpu.seed_segments(&shared, &shared, rows)?;
        cpu.seed_segments(&copied, &copied, rows)?;
        // Même KV stocké en bf16 (CPU puis vue GPU) : arène bf16 identique au
        // semis f32, arène f32 aux valeurs arrondies élargies.
        let mut stored = arena(&state)?;
        let bf16_head = [KvSegment::CpuBf16(&bits[..kv_dim])];
        let bf16_shared = [bf16_head[0], KvSegment::SharedBf16(&bf16_view)];
        stored.seed_segments(&bf16_shared, &bf16_shared, rows)?;
        let mut rounded_arena = arena(&state)?;
        let rounded_copied = [KvSegment::Cpu(&rounded[..rows * kv_dim])];
        rounded_arena.seed_segments(&rounded_copied, &rounded_copied, rows)?;
        let cells = rows * kv_dim;
        let reference = if bf16 { &cpu } else { &rounded_arena };
        // Octets comparés en u16 : deux par f32.
        let words = if bf16 { cells } else { 2 * cells };
        for (stored, reference) in [
            (stored.keys(), reference.keys()),
            (stored.values(), reference.values()),
        ] {
            assert_eq!(
                crate::metal_backend::read_u16_buffer(stored.buffer(), words)?,
                crate::metal_backend::read_u16_buffer(reference.buffer(), words)?,
                "semis depuis bf16 (arène bf16 = {bf16})"
            );
        }
        for (gpu, cpu) in [(gpu.keys(), cpu.keys()), (gpu.values(), cpu.values())] {
            if bf16 {
                assert_eq!(
                    crate::metal_backend::read_u16_buffer(gpu.buffer(), cells)?,
                    crate::metal_backend::read_u16_buffer(cpu.buffer(), cells)?,
                    "semis bf16"
                );
            } else {
                let gpu = read_f32_buffer(gpu.buffer(), cells)?;
                let cpu = read_f32_buffer(cpu.buffer(), cells)?;
                assert!(gpu
                    .iter()
                    .zip(&cpu)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    Ok(())
}

/// L'arène adopte les buffers bf16 d'un prefill : préfixe laissé en place,
/// queue semée à la suite, mêmes octets que le semis par copie. Droit
/// d'écriture exclusif tant qu'elle vit, préfixe jamais réécrit ni tronqué,
/// refus si la réserve est trop courte.
#[test]
fn kv_arena_adopts_prefill_bf16_buffers() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    if !super::kv_bf16_dense_by_default() {
        return Ok(());
    }
    let (q_heads, kv_heads, head_dim) = (8, 2, 128);
    let kv_dim = kv_heads * head_dim;
    let (prefix, tail, capacity) = (5, 2, 10);
    let bits: Vec<u16> = (0..(prefix + tail) * kv_dim)
        .map(|i| f32_to_bf16_bits((i as f32 * 0.3711).sin() * 7.0))
        .collect();
    // Réserve remplie d'octets étrangers (prolongement abandonné) : la queue
    // semée doit les remplacer.
    let mut stored = bits[..prefix * kv_dim].to_vec();
    stored.resize(capacity * kv_dim, 0x7fc0);
    let buffer = || {
        state.device().new_buffer_with_data(
            stored.as_ptr().cast(),
            (stored.len() * std::mem::size_of::<u16>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let (keys, values) = (buffer(), buffer());
    // SAFETY: buffers propres au test ; seule la réserve, hors vue, est écrite.
    #[expect(unsafe_code, reason = "vues partagées sur des buffers de test")]
    let (key_view, value_view) = unsafe {
        (
            crate::metal_backend::SharedBf16Rows::new(keys.clone(), 0, prefix * kv_dim)?,
            crate::metal_backend::SharedBf16Rows::new(values.clone(), 0, prefix * kv_dim)?,
        )
    };
    let adopt = |capacity| {
        state.full_attention_adopting(
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            true,
            [&key_view, &value_view],
        )
    };
    let tail_segments = [KvSegment::CpuBf16(&bits[prefix * kv_dim..])];
    let all_keys = [KvSegment::SharedBf16(&key_view), tail_segments[0]];
    let all_values = [KvSegment::SharedBf16(&value_view), tail_segments[0]];

    let mut adopted = adopt(capacity)?.expect("invariant: adoption de buffers qui ont la place");
    assert_eq!(adopted.keys().buffer().contents(), keys.contents());
    assert!(adopt(capacity)?.is_none(), "réserve déjà tenue");
    assert!(
        adopted
            .seed_segments(&all_keys, &all_values, prefix + tail)
            .is_err(),
        "le préfixe adopté n'est jamais resemé"
    );
    adopted.seed_segments(&tail_segments, &tail_segments, prefix + tail)?;
    assert!(
        adopted.truncate(prefix - 1).is_err(),
        "sous le préfixe adopté"
    );
    adopted.truncate(prefix + 1)?;

    let mut copied = state.full_attention_bf16_for_test(capacity, q_heads, kv_heads, head_dim)?;
    copied.seed_segments(&all_keys, &all_values, prefix + tail)?;
    let cells = (prefix + tail) * kv_dim;
    for (adopted, copied) in [
        (adopted.keys(), copied.keys()),
        (adopted.values(), copied.values()),
    ] {
        assert_eq!(
            crate::metal_backend::read_u16_buffer(adopted.buffer(), cells)?,
            crate::metal_backend::read_u16_buffer(copied.buffer(), cells)?,
            "arène adoptée"
        );
    }
    assert_eq!(key_view.as_slice(), &bits[..prefix * kv_dim]);
    // L'arène tient la réserve : un prolongement recopie.
    assert!(crate::metal_backend::InPlaceClaim::try_after([&key_view, &value_view]).is_none());
    drop(adopted);
    // Prolongement en place qui tient la réserve : l'arène recopie.
    let held = crate::metal_backend::InPlaceClaim::try_after([&key_view, &value_view]);
    assert!(held.is_some(), "réserve rendue par l'arène");
    assert!(
        adopt(capacity)?.is_none(),
        "réserve tenue par le prolongement"
    );
    drop(held);
    assert!(adopt(capacity + 1)?.is_none(), "réserve trop courte");
    assert!(adopt(capacity)?.is_some(), "réserve rendue au drop");
    Ok(())
}

/// Course prefill contre adoption : l'arène a jugé la vue du préfixe
/// adoptable (`is_whole`) avant qu'un prolongement en place ne prenne la
/// réserve, écrive et publie une vue plus longue. Revalidée sous le claim,
/// l'adoption refuse alors, sans toucher aux lignes publiées, puis accepte
/// dès que la vue plus longue meurt.
#[test]
fn kv_arena_adoption_revalidates_after_concurrent_extension() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    if !super::kv_bf16_dense_by_default() {
        return Ok(());
    }
    let (q_heads, kv_heads, head_dim) = (8, 2, 128);
    let kv_dim = kv_heads * head_dim;
    let (prefix, published, capacity) = (5, 7, 10);
    let buffer = || {
        state.device().new_buffer(
            (capacity * kv_dim * std::mem::size_of::<u16>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let (keys, values) = (buffer(), buffer());
    // SAFETY: buffers neufs propres au test, mis à zéro par Metal ; seules
    // les lignes réservées sont écrites ensuite, sous claim.
    #[expect(unsafe_code, reason = "vues partagées sur des buffers de test")]
    let (key_view, value_view) = unsafe {
        (
            crate::metal_backend::SharedBf16Rows::new(keys.clone(), 0, prefix * kv_dim)?,
            crate::metal_backend::SharedBf16Rows::new(values.clone(), 0, prefix * kv_dim)?,
        )
    };
    let adopt = || {
        state.full_attention_adopting(
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            true,
            [&key_view, &value_view],
        )
    };
    // L'arène lit l'état avant tout claim : adoptable.
    assert!(key_view.is_whole() && value_view.is_whole());
    // Le prolongement prend la réserve, écrit ses lignes et les publie.
    let claim = crate::metal_backend::InPlaceClaim::try_after([&key_view, &value_view])
        .expect("invariant: réserve libre");
    let marker = 0x3f80_u16;
    write_u16_rows(
        &keys,
        prefix * kv_dim,
        (published - prefix) * kv_dim,
        marker,
    );
    // SAFETY: lignes `[prefix, published)` écrites ci-dessus sur le CPU sous
    // `claim`, aucune commande GPU en vol.
    #[expect(unsafe_code, reason = "publication de lignes écrites sous claim")]
    let longer = unsafe {
        (
            key_view.extended(&claim, published * kv_dim)?,
            value_view.extended(&claim, published * kv_dim)?,
        )
    };
    drop(claim);
    assert!(adopt()?.is_none(), "vue publiée plus longue que le préfixe");
    assert!(longer.0.as_slice()[prefix * kv_dim..]
        .iter()
        .all(|&bits| bits == marker));
    drop(longer);
    let adopted = adopt()?.expect("invariant: plus aucune vue au-delà du préfixe");
    assert_eq!(adopted.len(), prefix);
    Ok(())
}

/// Écrit `len` bits bf16 `value` à partir de l'élément `offset` d'un buffer
/// partagé (lignes réservées, sous claim).
#[expect(unsafe_code, reason = "écriture CPU d'un buffer de test sous claim")]
fn write_u16_rows(buffer: &Buffer, offset: usize, len: usize, value: u16) {
    assert!((offset + len) * std::mem::size_of::<u16>() <= buffer.length() as usize);
    // SAFETY: buffer partagé dont la plage est vérifiée ci-dessus ; l'appelant
    // tient la réserve et aucune vue ne la couvre.
    unsafe {
        std::slice::from_raw_parts_mut(buffer.contents().cast::<u16>().add(offset), len)
            .fill(value);
    }
}

/// Valeur synthétique d'un KV quantifié : amplitude et centre variables par
/// groupe de 64, un groupe sur sept constant (échelle nulle).
fn kv_quant_value(i: usize) -> f32 {
    let group = i / 64;
    if group % 7 == 3 {
        return 2.5 - (group % 11) as f32 * 0.3;
    }
    // Hachage (splitmix) plutôt qu'un sinus : des lignes périodiques
    // produiraient des quasi-égalités de scores qui faussent la perte mesurée.
    let mut x = (i as u64) ^ 0x9e37_79b9_7f4a_7c15;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 31;
    let unit = (x % 65_536) as f32 / 65_536.0 - 0.5;
    unit * (1.0 + (group % 5) as f32 * 3.0) + (group % 3) as f32 * 0.7
}

#[allow(
    unsafe_code,
    reason = "lecture d'un MTLBuffer partagé après wait_until_completed (test)"
)]
fn read_bytes(tensor: &GpuTensor, count: usize) -> Vec<u8> {
    assert!(count <= tensor.byte_len(), "lecture hors buffer");
    let ptr = tensor.buffer().contents().cast::<u8>();
    assert!(!ptr.is_null(), "MTLBuffer partagé sans pointeur CPU");
    // SAFETY: buffer en StorageModeShared dont le command buffer a terminé ;
    // `count` octets dans la taille logique vérifiée ci-dessus.
    unsafe { std::slice::from_raw_parts(ptr, count).to_vec() }
}

/// Octets valides (codes K, codes V, échelles K, échelles V en bits) des
/// `len` premières lignes d'un KV quantifié.
fn kv_quant_bytes(kv: &FullAttentionMetalState) -> Result<[Vec<u8>; 4]> {
    let quant = kv
        .quant()
        .ok_or_else(|| InferError::Config("KV non quantifié".into()))?;
    let cells = kv.len() * kv.kv_dim();
    let scales = |tensor: &GpuTensor| -> Result<Vec<u8>> {
        Ok(read_f32_buffer(tensor.buffer(), cells / 64 * 2)?
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect())
    };
    let codes = |tensor: &GpuTensor, encoding: super::kv_quant::KvEncoding| {
        read_bytes(tensor, encoding.payload_len(cells).unwrap_or(0))
    };
    Ok([
        codes(kv.keys(), kv.format().keys()),
        codes(kv.values(), kv.format().values()),
        scales(quant.keys.scales())?,
        scales(quant.values.scales())?,
    ])
}

/// Écritures du KV quantifié sur GPU contre l'oracle CPU : semis (segment CPU
/// puis vue GPU à offset non nul), append mono-ligne, append en lignes (stride
/// source > kv_dim), troncature puis ré-append. Codes et échelles identiques
/// bit à bit ; `read_rows` déquantifie à l'identique.
fn run_kv_quant_writes_case(
    state: &DecodeResidentState,
    format: KvFormat,
    head_dim: usize,
) -> Result<()> {
    let (q_heads, kv_heads, rows) = (8, 2, 5);
    let kv_dim = kv_heads * head_dim;
    let data: Vec<f32> = (0..(rows + 1) * kv_dim).map(kv_quant_value).collect();
    let buffer = state.device().new_buffer_with_data(
        data.as_ptr().cast(),
        (data.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    // SAFETY: buffer propre au test, plus écrit après sa création.
    #[expect(unsafe_code, reason = "vue partagée sur un buffer de test figé")]
    let view =
        unsafe { crate::metal_backend::SharedF32Rows::new(buffer, kv_dim, (rows - 1) * kv_dim)? };
    let head = &data[..kv_dim];
    let make =
        || state.full_attention_format_for_test(rows + 6, q_heads, kv_heads, head_dim, format);
    let mut gpu = make()?;
    let mut cpu = make()?;
    assert_eq!(gpu.format(), format);
    let shared = [KvSegment::Cpu(head), KvSegment::Shared(&view)];
    let copied = [KvSegment::Cpu(head), KvSegment::Cpu(view.as_slice())];
    gpu.seed_segments(&shared, &shared, rows)?;
    cpu.seed_segments(&copied, &copied, rows)?;
    assert!(
        kv_quant_bytes(&gpu)? == kv_quant_bytes(&cpu)?,
        "{format:?} d{head_dim}: semis GPU ≠ CPU"
    );

    // Lignes source entrelacées K, V (stride 2·kv_dim) : append mono puis 2 lignes.
    let extra: Vec<f32> = (0..8 * kv_dim)
        .map(|i| kv_quant_value(i + 7777) * 1.7)
        .collect();
    let src = lease_with(state, &extra)?;
    let row_bytes = (kv_dim * 4) as u64;
    let kernels = state.rows_kernels()?;
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let buf = src.tensor().buffer();
    gpu.encode_append_kv_with_offsets(encoder, buf, 0, buf, row_bytes)?;
    gpu.encode_append_kv_rows(
        encoder,
        kernels,
        buf,
        2 * row_bytes,
        2 * kv_dim,
        buf,
        3 * row_bytes,
        2 * kv_dim,
        2,
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;
    for row in 0..3 {
        let k = &extra[2 * row * kv_dim..(2 * row + 1) * kv_dim];
        let v = &extra[(2 * row + 1) * kv_dim..(2 * row + 2) * kv_dim];
        cpu.append_row(k, v)?;
    }
    assert_eq!(gpu.len(), rows + 3);
    assert!(
        kv_quant_bytes(&gpu)? == kv_quant_bytes(&cpu)?,
        "{format:?} d{head_dim}: append GPU ≠ CPU"
    );

    // Rejet simulé : troncature puis ré-append d'une autre ligne au même rang.
    gpu.truncate(rows + 1)?;
    cpu.truncate(rows + 1)?;
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    gpu.encode_append_kv_with_offsets(encoder, buf, 6 * row_bytes, buf, 7 * row_bytes)?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;
    cpu.append_row(&extra[6 * kv_dim..7 * kv_dim], &extra[7 * kv_dim..])?;
    assert!(
        kv_quant_bytes(&gpu)? == kv_quant_bytes(&cpu)?,
        "{format:?} d{head_dim}: ré-append GPU ≠ CPU"
    );
    let (gpu_k, gpu_v) = gpu.read_rows(0, rows + 2)?;
    let (cpu_k, cpu_v) = cpu.read_rows(0, rows + 2)?;
    assert!(gpu_k
        .iter()
        .zip(&cpu_k)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(gpu_v
        .iter()
        .zip(&cpu_v)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    // Dernière ligne relue ≈ source (au demi-pas Q4 près, large ici).
    let last = &gpu_k[(rows + 1) * kv_dim..];
    let source = &extra[6 * kv_dim..7 * kv_dim];
    let max_err = last
        .iter()
        .zip(source)
        .fold(0.0_f32, |acc, (a, b)| acc.max((a - b).abs()));
    assert!(
        max_err < 2.0,
        "{format:?}: ligne relue trop loin ({max_err})"
    );
    Ok(())
}

#[test]
fn kv_quant_gpu_writes_match_cpu_bytes() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    for format in [KvFormat::Q8, KvFormat::K8V4, KvFormat::Q4] {
        for head_dim in [128, 256] {
            run_kv_quant_writes_case(&state, format, head_dim)?;
        }
    }
    // Volume : 4096 lignes quantifiées sur GPU contre CPU, mantisses quelconques
    // et grille de 1000 pas (égalités d'arrondi fréquentes) en alternance.
    let (rows, kv_dim) = (4096, 256);
    let data: Vec<f32> = (0..rows * kv_dim)
        .map(|i| {
            if (i / 64) % 2 == 0 {
                pseudo(i) * (1.0 + ((i / 64) % 9) as f32)
            } else {
                let bits = (i.wrapping_mul(2_654_435_761) >> 5) as u32 & 0x007f_ffff;
                f32::from_bits(0x3f80_0000 | bits) - 1.5
            }
        })
        .collect();
    let buffer = state.device().new_buffer_with_data(
        data.as_ptr().cast(),
        (data.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    // SAFETY: buffer propre au test, plus écrit après sa création.
    #[expect(unsafe_code, reason = "vue partagée sur un buffer de test figé")]
    let view = unsafe { crate::metal_backend::SharedF32Rows::new(buffer, 0, data.len())? };
    for format in [KvFormat::Q8, KvFormat::Q4] {
        let mut gpu = state.full_attention_format_for_test(rows, 8, 2, 128, format)?;
        let mut cpu = state.full_attention_format_for_test(rows, 8, 2, 128, format)?;
        let shared = [KvSegment::Shared(&view)];
        let copied = [KvSegment::Cpu(&data)];
        gpu.seed_segments(&shared, &shared, rows)?;
        cpu.seed_segments(&copied, &copied, rows)?;
        assert!(
            kv_quant_bytes(&gpu)? == kv_quant_bytes(&cpu)?,
            "{format:?}: semis volumineux GPU ≠ CPU"
        );
    }
    // Une ligne (kv_dim 256) coupée en segments de 64 et 192 : total juste,
    // segments hors lignes entières, refusés avant toute écriture.
    let mut kv = state.full_attention_format_for_test(4, 8, 2, 128, KvFormat::Q8)?;
    let row = vec![0.0_f32; 256];
    let split = [KvSegment::Cpu(&row[..64]), KvSegment::Cpu(&row[64..])];
    assert!(kv.seed_segments(&split, &split, 1).is_err());
    // head_dim sans attention quantifiée : refusé à la construction.
    assert!(state
        .full_attention_format_for_test(4, 8, 2, 64, KvFormat::Q8)
        .is_err());
    Ok(())
}

/// Déquantifie sur le CPU (oracle `kv_quant`) des lignes f32 encodées `encoding`.
fn kv_quant_oracle(
    encoding: super::kv_quant::KvEncoding,
    kv_dim: usize,
    values: &[f32],
) -> Result<Vec<f32>> {
    let mut payload = vec![0_u8; encoding.payload_len(values.len()).unwrap_or(0)];
    let mut scales = vec![0.0_f32; values.len() / 64 * 2];
    super::kv_quant::quantize_rows(encoding, kv_dim, values, &mut payload, &mut scales)?;
    let mut out = vec![0.0_f32; values.len()];
    super::kv_quant::dequantize_rows(encoding, kv_dim, &payload, &scales, &mut out)?;
    Ok(out)
}

fn max_mean_abs(actual: &[f32], expected: &[f32]) -> (f32, f32) {
    let max = actual
        .iter()
        .zip(expected)
        .fold(0.0_f32, |acc, (a, b)| acc.max((a - b).abs()));
    let sum: f32 = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .sum();
    (max, sum / actual.len().max(1) as f32)
}

/// Attention 2-passes sur KV quantifié (q16/kv2) contre `cpu_attention` sur le
/// KV déquantifié par l'oracle CPU (mêmes valeurs que lit le GPU) : seul
/// l'ordre de réduction et l'exponentielle fast-math diffèrent. L'écart à
/// l'attention exacte sur le KV f32 d'origine mesure la perte de
/// quantification ; il est affiché (`--nocapture`) et borné large.
fn run_attention_case_quant(len: usize, head_dim: usize, format: KvFormat) -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let (q_heads, kv_heads) = (16, 2);
    let kv_dim = kv_heads * head_dim;
    let mut kv = state.full_attention_format_for_test(len, q_heads, kv_heads, head_dim, format)?;
    let keys: Vec<f32> = (0..len * kv_dim).map(kv_quant_value).collect();
    let values: Vec<f32> = (0..len * kv_dim).map(|i| kv_quant_value(i + 7)).collect();
    kv.seed(&keys, &values, len)?;
    let q: Vec<f32> = (0..q_heads * head_dim)
        .map(|i| 2.0 * pseudo(i + 99))
        .collect();
    let gpu = kv.attention_decode(&q)?;
    let keys_deq = kv_quant_oracle(format.keys(), kv_dim, &keys)?;
    let values_deq = kv_quant_oracle(format.values(), kv_dim, &values)?;
    let cpu_deq = cpu_attention(&q, &keys_deq, &values_deq, q_heads, kv_heads, head_dim, len);
    let cpu_f32 = cpu_attention(&q, &keys, &values, q_heads, kv_heads, head_dim, len);
    let (max_deq, mean_deq) = max_mean_abs(&gpu, &cpu_deq);
    let (max_f32, mean_f32) = max_mean_abs(&gpu, &cpu_f32);
    eprintln!(
        "attention {format:?} d{head_dim} len={len}: vs oracle déquantifié max={max_deq:e} \
         moy={mean_deq:e} ; vs f32 exact max={max_f32:e} moy={mean_f32:e}"
    );
    // Mesuré (Apple GPU) : max 1,3e-5, moyenne 2,7e-6 à len=33000, 0 à len=1.
    // Bornes ×8 au-dessus, quatre ordres sous un défaut de lecture des codes ou
    // des échelles (valeurs jusqu'à ±7).
    assert!(
        max_deq <= 1.0e-4 && mean_deq <= 2.0e-5,
        "{format:?} d{head_dim} len={len}: GPU vs oracle déquantifié max={max_deq:e} moy={mean_deq:e}"
    );
    // Perte de quantification mesurée : Q8 ≤ 2,5e-2, V en Q4 ≤ 0,43 (len=1,
    // où la sortie est une ligne de V sans moyenne ; demi-pas Q4 ≈ 0,43 ici).
    let bound = if format.values() == super::kv_quant::KvEncoding::Q4 {
        0.6
    } else {
        0.05
    };
    assert!(
        max_f32 <= bound,
        "{format:?} d{head_dim} len={len}: perte de quantification max={max_f32:e}"
    );
    Ok(())
}

#[test]
fn attention_decode_quant_matches_dequantized_oracle() -> Result<()> {
    for format in [KvFormat::Q8, KvFormat::K8V4, KvFormat::Q4] {
        for head_dim in [128, 256] {
            for len in [1, 64, 4096, 33000] {
                run_attention_case_quant(len, head_dim, format)?;
            }
        }
    }
    Ok(())
}

// Adaptateur réservé aux oracles CPU/GPU.
impl DecodeResidentState {
    /// Désinterleave la projection q_proj `[2·q_dim]` (gate de sortie full-attn) en
    /// `q [q_dim]` + `gate [q_dim]` sur GPU, en UN command buffer ; renvoie `(q, gate)`.
    /// Reproduit `split_attention_gate` (decoder.rs) sans readback au milieu. La
    /// variante encode (encoder partagé) sera extraite en 1c.2.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `proj.len() != 2·num_heads·head_dim` ou si une
    /// dimension déborde / l'exécution Metal échoue.
    fn split_q_gate(
        &self,
        proj: &[f32],
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let q_dim = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| InferError::Dimension("split q/gate q_dim déborde".to_string()))?;
        if proj.len() != 2 * q_dim {
            return Err(InferError::Dimension(format!(
                "split q/gate: proj attendu {}, reçu {}",
                2 * q_dim,
                proj.len()
            )));
        }
        let proj_lease = self.scratch.lease(2 * q_dim, GpuElement::F32)?;
        write_f32_at(proj_lease.tensor(), 0, proj)?;
        let q_lease = self.scratch.lease(q_dim, GpuElement::F32)?;
        let gate_lease = self.scratch.lease(q_dim, GpuElement::F32)?;
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_split_q_gate(
            encoder,
            proj_lease.tensor().buffer(),
            q_lease.tensor().buffer(),
            gate_lease.tensor().buffer(),
            num_heads,
            head_dim,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;
        let q = read_f32_buffer(q_lease.tensor().buffer(), q_dim)?;
        let gate = read_f32_buffer(gate_lease.tensor().buffer(), q_dim)?;
        Ok((q, gate))
    }
}

// Adaptateur réservé aux oracles CPU/GPU.
impl DecodeResidentState {
    /// Applique le gate de sortie full-attn `out = ctx · σ(gate)` sur GPU, en UN
    /// command buffer. Variante encode extraite en 1c.2.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `ctx`/`gate` ont des longueurs différentes ou nulles,
    /// ou si l'exécution Metal échoue.
    fn apply_attn_gate(&self, ctx: &[f32], gate: &[f32]) -> Result<Vec<f32>> {
        let n = ctx.len();
        if n == 0 || gate.len() != n {
            return Err(InferError::Dimension(format!(
                "attn_gate: ctx={n}, gate={}",
                gate.len()
            )));
        }
        let ctx_lease = self.scratch.lease(n, GpuElement::F32)?;
        write_f32_at(ctx_lease.tensor(), 0, ctx)?;
        let gate_lease = self.scratch.lease(n, GpuElement::F32)?;
        write_f32_at(gate_lease.tensor(), 0, gate)?;
        let out_lease = self.scratch.lease(n, GpuElement::F32)?;
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_attn_gate(
            encoder,
            ctx_lease.tensor().buffer(),
            gate_lease.tensor().buffer(),
            out_lease.tensor().buffer(),
            n,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;
        read_f32_buffer(out_lease.tensor().buffer(), n)
    }
}

// Adaptateur réservé aux oracles CPU/GPU.
impl DecodeResidentState {
    /// Variante standalone (un command buffer) de [`Self::encode_rms_norm_rope_decode`]
    /// pour le test ==CPU. Renvoie le tenseur normé+roté `[num_heads·head_dim]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si `input`/`weight` ont des longueurs incohérentes ou si
    /// l'exécution Metal échoue.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror des paramètres rms_norm+RoPE"
    )]
    fn rms_norm_rope_decode(
        &self,
        input: &[f32],
        weight: &[f32],
        num_heads: usize,
        head_dim: usize,
        rope_dims: usize,
        frequency_dim: usize,
        position: usize,
        eps: f32,
        base_theta: f32,
    ) -> Result<Vec<f32>> {
        let dim = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| InferError::Dimension("rope dim déborde".to_string()))?;
        if input.len() != dim || weight.len() != head_dim {
            return Err(InferError::Dimension(format!(
                "rope decode: input={} (attendu {dim}), weight={} (attendu {head_dim})",
                input.len(),
                weight.len()
            )));
        }
        let in_lease = self.scratch.lease(dim, GpuElement::F32)?;
        write_f32_at(in_lease.tensor(), 0, input)?;
        let weight_lease = self.scratch.lease(head_dim, GpuElement::F32)?;
        write_f32_at(weight_lease.tensor(), 0, weight)?;
        let out_lease = self.scratch.lease(dim, GpuElement::F32)?;
        let frequencies = crate::metal_backend::rope::create_rope_frequencies(
            &self.device,
            base_theta,
            frequency_dim,
        )?;
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_rms_norm_rope_decode(
            encoder,
            in_lease.tensor().buffer(),
            Some(weight_lease.tensor().buffer()),
            out_lease.tensor().buffer(),
            num_heads,
            head_dim,
            rope_dims,
            &frequencies,
            position,
            eps,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;
        read_f32_buffer(out_lease.tensor().buffer(), dim)
    }
}
