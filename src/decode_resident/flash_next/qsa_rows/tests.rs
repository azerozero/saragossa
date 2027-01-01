//! Sparse attention with frozen selections, independent of the indexer.

use super::*;
use crate::decode_resident::rows_nax_tests::cpu_row_f64;
use crate::decode_resident::utils::bf16_round_f32;
use crate::linear_attention::tests::DeterministicF32;
use crate::metal_backend::{
    command_buffer_gpu_ns, commit_and_wait, read_f32_buffer, write_f32_buffer, write_u32_buffer,
};
use crate::qwen4_exp::math::relative_error;
use crate::runtime_flags::{
    with_qwen4_prefill_fast, with_qwen4_qsa_bf16_kv, with_qwen4_qsa_onepass, with_qwen4_qsa_stage,
};
use metal::{Device, MTLResourceOptions};

const INDEX: IndexerDims = IndexerDims {
    heads: 4,
    head_dim: 128,
    keep: 512,
    compress: 4,
};
const DIM: usize = 256;
const Q: usize = 16 * DIM;
const KV: usize = 2 * DIM;
const LONG: usize = 32768;
const DIMS: QsaDecodeDims = QsaDecodeDims {
    hidden: 2560,
    heads: 16,
    kv_heads: 2,
    head_dim: DIM,
    rotary_dim: 64,
    eps: 1e-6,
    dense_max: 2051,
    query_offset: 0,
    index_query_offset: 0,
};

thread_local! {
    pub(super) static ONEPASS_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn record_onepass(rows: usize) {
    ONEPASS_ROWS.set(ONEPASS_ROWS.get() + rows);
}

#[test]
fn qsa_onepass_requires_fast_sparse_prefill_geometry() {
    let eligible = || onepass_eligible((16, 2, DIM), INDEX, 2, false);
    with_qwen4_qsa_onepass(true, || {
        with_qwen4_prefill_fast(false, || assert!(!eligible()));
        with_qwen4_prefill_fast(true, || {
            assert!(eligible());
            assert!(!onepass_eligible((16, 2, DIM), INDEX, 1, false));
            assert!(!onepass_eligible((16, 2, DIM), INDEX, 2, true));
            for heads in [(16, 2, 128), (24, 2, DIM), (16, 4, DIM)] {
                assert!(!onepass_eligible(heads, INDEX, 2, false));
            }
            for idx in [
                IndexerDims { keep: 511, ..INDEX },
                IndexerDims {
                    compress: 8,
                    ..INDEX
                },
            ] {
                assert!(!onepass_eligible((16, 2, DIM), idx, 2, false));
            }
            with_qwen4_qsa_onepass(false, || assert!(!eligible()));
            assert!(eligible());
        });
    });
}

/// Include both ends of the cache and vary the interior by query. One block
/// per non-overlapping interval keeps the list unique and chronological.
fn selection(position: usize, rows: usize) -> Vec<u32> {
    (0..rows)
        .flat_map(|row| {
            let complete = (position + row + 1) / INDEX.compress;
            (0..INDEX.keep).map(move |i| {
                let lo = i * complete / INDEX.keep;
                let end = (i + 1) * complete / INDEX.keep;
                match i {
                    0 => 0,
                    511 => (end - 1) as u32,
                    _ => (lo + (row * 37 + i * 13) % (end - lo)) as u32,
                }
            })
        })
        .collect()
}

#[test]
fn qsa_onepass_fixtures_are_causal() {
    for (position, rows) in [(2051, 65), (LONG - 2048, 2048)] {
        for (row, selected) in selection(position, rows)
            .chunks_exact(INDEX.keep)
            .enumerate()
        {
            assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
            assert_eq!(selected[0], 0);
            assert_eq!(selected[511] as usize + 1, (position + row + 1) / 4);
        }
    }
}

/// Gather the frozen blocks and the incomplete causal block for the dense
/// f64 oracle. Round only the final context to the output buffer's f32.
fn cpu_row(q: &[f32], k: &[f32], v: &[f32], blocks: &[u32], visible: usize) -> Vec<f32> {
    let c = INDEX.compress;
    let tokens = blocks
        .iter()
        .flat_map(|&block| block as usize * c..(block as usize + 1) * c)
        .chain(visible / c * c..visible);
    let gather = |cache: &[f32]| {
        tokens
            .clone()
            .flat_map(|t| &cache[t * KV..(t + 1) * KV])
            .copied()
            .collect::<Vec<_>>()
    };
    let (keys, values) = (gather(k), gather(v));
    let prefix = keys.len() / KV - 1;
    cpu_row_f64(q, q, &keys, &values, 16, 2, DIM, prefix, 0, false)
        .into_iter()
        .map(|x| x as f32)
        .collect()
}

#[test]
fn qsa_onepass_cpu_oracle_gathers_blocks_and_tail() {
    let mut q = vec![0.0; Q];
    for head in q.chunks_exact_mut(DIM) {
        head[0] = 16.0;
    }
    let mut k = vec![0.0; 10 * KV];
    let mut v = vec![f32::NAN; 10 * KV];
    v[4 * KV..8 * KV].fill(0.0);
    for head in 0..2 {
        let start = 8 * KV + head * DIM;
        k[start] = 1.0;
        v[start..start + DIM].fill((head + 1) as f32);
    }
    let context = cpu_row(&q, &k, &v, &[1], 9);
    let p = std::f64::consts::E / (4.0 + std::f64::consts::E);
    for (head, row) in context.chunks_exact(DIM).enumerate() {
        let expected = (p * (1 + head / 8) as f64) as f32;
        assert!(row.iter().all(|&x| x == expected));
    }
}

#[test]
fn qsa_indexed_switch_only_gates_verification_rows() {
    for enabled in [false, true] {
        crate::runtime_flags::with_qwen4_qsa_indexed_ar(enabled, || {
            assert!(indexed_rows_allowed(false));
            assert_eq!(indexed_rows_allowed(true), enabled);
        });
    }
}

/// Compare the batched pass to both per-query routes. Each row has its own
/// selection and visibility, even across a block or the dense/sparse cut.
#[test]
#[ignore = "synthetic Metal verification QSA against compact gather"]
fn qsa_indexed_verify_rows_bitwise() -> Result<()> {
    use super::super::attention::SelectedKv;
    use crate::metal_backend::{install_dispatch_barrier_scope, EncoderEndGuard};
    use crate::runtime_flags::with_qwen4_qsa_indexed_ar;

    let _barriers = install_dispatch_barrier_scope();
    for (position, first, rows) in [(2051, 1, 1), (2051, 0, 2), (4094, 0, 2), (4095, 0, 8)] {
        let mut fixture = Fixture::exact(position, first, rows)?;
        let [queries, _, _] = fixture.randomize(false)?;
        let Fixture {
            arena,
            kernels,
            kv,
            scratch,
            ..
        } = &mut fixture;
        let alloc = |n: usize| {
            arena
                .device()
                .new_buffer((n * 4) as u64, MTLResourceOptions::StorageModeShared)
        };
        let guard = f32::from_bits(0x7fc0_dead);
        let len = (first + rows + 1) * Q;
        write_f32_buffer(&scratch.ctx, &vec![guard; len])?;
        let command = arena.queue().new_command_buffer();
        let encoder = EncoderEndGuard::new(command.new_compute_command_encoder());
        with_qwen4_qsa_indexed_ar(true, || {
            SparseRows {
                kernels,
                kv,
                mirror: None,
                idx: INDEX,
                is_verify: true,
            }
            .encode(
                encoder.encoder(),
                scratch,
                position,
                first,
                rows,
                #[cfg(feature = "devtools")]
                &mut None,
            )
        })?;
        encoder.end();
        commit_and_wait(command)?;
        let batch = read_f32_buffer(&scratch.ctx, len)?;
        assert!(batch[..first * Q]
            .iter()
            .chain(&batch[len - Q..])
            .all(|v| v.to_bits() == guard.to_bits()));
        let mut gathered = arena.full_attention_f32_for_test(2051, 16, 2, DIM)?;
        let (q, selected, scores, ctx) = (alloc(Q), alloc(INDEX.keep), alloc(16 * 2051), alloc(Q));
        let chosen = selection(position, rows);
        for r in (0..rows).rev() {
            let visible = position + r + 1;
            kv.truncate(visible)?;
            let start = (first + r) * Q;
            write_f32_buffer(&q, &queries[start..start + Q])?;
            write_u32_buffer(&selected, &chosen[r * INDEX.keep..(r + 1) * INDEX.keep])?;
            for indexed in [false, true] {
                gathered.truncate(0)?;
                write_f32_buffer(&ctx, &vec![guard; Q])?;
                let command = arena.queue().new_command_buffer();
                let encoder = EncoderEndGuard::new(command.new_compute_command_encoder());
                with_qwen4_qsa_indexed_ar(indexed, || {
                    SelectedKv::new(&selected, &mut gathered, INDEX, visible, true)
                        .expect("invariant: sparse verification fixture")
                        .encode(kernels, encoder.encoder(), kv, [&q, &scores, &ctx])
                })?;
                encoder.end();
                commit_and_wait(command)?;
                assert_eq!(gathered.len(), if indexed { 0 } else { 2048 + visible % 4 });
                let single = read_f32_buffer(&ctx, Q)?;
                for (i, (&a, &b)) in batch[start..start + Q].iter().zip(&single).enumerate() {
                    assert!(a.is_finite());
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "V={visible} row={r} indexed={indexed} i={i}"
                    );
                }
            }
        }
    }
    Ok(())
}

struct Fixture {
    arena: DecodeResidentState,
    kernels: FlashNextKernels,
    kv: FullAttentionMetalState,
    scratch: QsaRowsScratch,
    position: usize,
    first: usize,
    rows: usize,
}

impl Fixture {
    fn new(position: usize, first: usize, rows: usize) -> Result<Self> {
        let mut fixture = Self::exact(position, first, rows)?;
        fixture
            .kernels
            .prepare_fast_prefill(fixture.arena.device())?
            .prepare_qsa_bf16_kv(fixture.arena.device())?;
        assert!(
            fixture.kernels.fast_prefill()?.qsa_onepass.is_some(),
            "QSA requires NAX"
        );
        assert!(fixture.kernels.attention_indexed_staged.is_some());
        Ok(fixture)
    }

    fn exact(position: usize, first: usize, rows: usize) -> Result<Self> {
        let device = Device::system_default().ok_or_else(|| InferError::Metal("no GPU".into()))?;
        let kernels = FlashNextKernels::new(&device)?;
        let arena = DecodeResidentState::new(device)?;
        let capacity = position + rows + 1;
        let kv = arena.full_attention_f32_for_test(capacity, 16, 2, DIM)?;
        let scratch = QsaRowsScratch::new(
            |len| {
                arena
                    .device()
                    .new_buffer((len * 4) as u64, MTLResourceOptions::StorageModeShared)
            },
            first + rows + 1,
            DIMS,
            INDEX,
            capacity,
        );
        write_u32_buffer(&scratch.selected, &selection(position, rows))?;
        Ok(Self {
            arena,
            kernels,
            kv,
            scratch,
            position,
            first,
            rows,
        })
    }

    fn randomize(&mut self, rounded: bool) -> Result<[Vec<f32>; 3]> {
        let mut rng = DeterministicF32::new(0x35b0_0512);
        let mut data = |len, scale: f32| {
            let mut values = rng.fill(len, -scale, scale);
            if rounded {
                for v in &mut values {
                    *v = bf16_round_f32(*v);
                }
            }
            values
        };
        let len = self.position + self.rows;
        let q = data((self.first + self.rows) * Q, 1.75);
        let k = data(len * KV, 1.75);
        let v = data(len * KV, 1.0);
        write_f32_buffer(&self.scratch.q_roped, &q)?;
        self.kv.seed(&k, &v, len)?;
        Ok([q, k, v])
    }

    fn run(&self, onepass: bool, mirror: Option<(&MetalExecutor, &KvMirror)>) -> Result<u64> {
        let command = self.arena.queue().new_command_buffer();
        let encoder =
            crate::metal_backend::EncoderEndGuard::new(command.new_compute_command_encoder());
        ONEPASS_ROWS.set(0);
        with_qwen4_qsa_onepass(onepass, || {
            SparseRows {
                kernels: &self.kernels,
                kv: &self.kv,
                mirror,
                idx: INDEX,
                is_verify: false,
            }
            .encode(
                encoder.encoder(),
                &self.scratch,
                self.position,
                self.first,
                self.rows,
                #[cfg(feature = "devtools")]
                &mut None,
            )
        })?;
        encoder.end();
        commit_and_wait(command)?;
        assert_eq!(ONEPASS_ROWS.get(), if onepass { self.rows } else { 0 });
        Ok(command_buffer_gpu_ns(command))
    }

    fn output(
        &self,
        onepass: bool,
        mirror: Option<(&MetalExecutor, &KvMirror)>,
    ) -> Result<Vec<f32>> {
        let start = self.first * Q;
        let end = start + self.rows * Q;
        let guard = f32::from_bits(0x7fc0_dead);
        write_f32_buffer(&self.scratch.ctx, &vec![guard; end + Q])?;
        self.run(onepass, mirror)?;
        let out = read_f32_buffer(&self.scratch.ctx, end + Q)?;
        assert!(out[..start]
            .iter()
            .chain(&out[end..])
            .all(|x| x.to_bits() == guard.to_bits()));
        assert!(out[start..end].iter().all(|x| x.is_finite()));
        Ok(out[start..end].to_vec())
    }

    fn compare(
        &self,
        executor: &MetalExecutor,
        label: &str,
        limits: (f64, f64),
        inputs: Option<[Vec<f32>; 3]>,
    ) -> Result<Vec<f32>> {
        let reference = self.output(false, None)?;
        let got = self.output(true, None)?;
        let end = self.position + self.rows;
        let mirrors = MirrorPlan {
            tokens: end,
            layers: 1,
        }
        .allocate(executor.device())?;
        let mirrored = self.output(true, Some((executor, &mirrors[0])))?;
        assert_eq!(mirrors[0].filled.get(), end);
        for (i, (a, b)) in got.iter().zip(&mirrored).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label} mirror at {i}");
        }
        let check = |pair: &str, a: &[f32], b: &[f32], (max_abs, rel_l2): (f64, f64)| {
            assert_eq!(a.len(), b.len());
            let mut worst = (0.0_f64, 0.0_f64);
            for (x, y) in a.chunks_exact(Q).zip(b.chunks_exact(Q)) {
                let (rel, abs) = relative_error(x, y);
                assert!(rel.is_finite() && abs.is_finite());
                worst = (worst.0.max(abs), worst.1.max(rel));
            }
            eprintln!(
                "QSA {label} position={} {pair} worst row max_abs={:.6e} rel_l2={:.6e}",
                self.position, worst.0, worst.1
            );
            assert!(worst.0 <= max_abs && worst.1 <= rel_l2, "{label} {pair}");
        };
        check("one-pass vs two-pass", &got, &reference, limits);
        if let Some([q, k, v]) = inputs {
            // Cover every tail length and cross the 64-row split-K boundary.
            let start = self.rows - INDEX.compress;
            let selected = selection(self.position, self.rows);
            let mut cpu = Vec::with_capacity(INDEX.compress * Q);
            for row in start..self.rows {
                let offset = (self.first + row) * Q;
                let blocks = &selected[row * INDEX.keep..(row + 1) * INDEX.keep];
                cpu.extend(cpu_row(
                    &q[offset..offset + Q],
                    &k,
                    &v,
                    blocks,
                    self.position + row + 1,
                ));
            }
            check(
                "two-pass vs CPU",
                &reference[start * Q..],
                &cpu,
                (5e-6, 5e-5),
            );
            check("one-pass vs CPU", &got[start * Q..], &cpu, limits);
        }
        Ok(got)
    }
}

fn synthetic(run: impl FnOnce() -> Result<()>) -> Result<()> {
    with_qwen4_prefill_fast(true, || {
        with_qwen4_qsa_stage(true, || with_qwen4_qsa_onepass(true, run))
    })
}

#[test]
#[ignore = "synthetic Metal Q staging, compares context bits on Apple family 10"]
fn qwen4_qsa_q_hoist_bitwise() -> Result<()> {
    use crate::runtime_flags::with_qwen4_qsa_q_hoist;

    let executor = MetalExecutor::new()?;
    let _barriers = crate::metal_backend::install_dispatch_barrier_scope();
    let run = || {
        // The first four sparse rows see 2052..=2055 tokens (tails 0..=3).
        let mut case = Fixture::exact(2051, 3, INDEX.compress)?;
        if !executor.native_nax {
            // Hosted Metal without Apple family 10 must keep the fallback.
            let device = case.arena.device();
            let fast = case.kernels.prepare_fast_prefill(device)?;
            assert!(!with_qwen4_qsa_q_hoist(true, || fast.prepare_qsa_bf16_kv(device))?);
            return Ok(());
        }
        case.randomize(false)?;
        let mirrors = MirrorPlan {
            tokens: case.position + case.rows,
            layers: 1,
        }
        .allocate(executor.device())?;
        let mut read = |hoist| -> Result<_> {
            // Rebuild only the lazy reader. Both runs share Q, KV and block IDs.
            let device = case.arena.device();
            let fast = case.kernels.prepare_fast_prefill(device)?;
            fast.qsa_onepass_bf16_kv = None;
            assert!(with_qwen4_qsa_q_hoist(hoist, || fast.prepare_qsa_bf16_kv(device))?);
            let bytes = fast
                .qsa_onepass_bf16_kv
                .as_ref()
                .expect("invariant: prepared bf16 KV reader")
                .static_threadgroup_memory_length();
            Ok((bytes, case.output(true, Some((&executor, &mirrors[0])))?))
        };
        let (base_bytes, reference) = read(false)?;
        let (staged_bytes, staged) = read(true)?;
        assert!(staged_bytes > base_bytes, "expected a separate Q tile");
        for (i, (a, b)) in reference.iter().zip(&staged).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "tail={} component={}",
                i / Q,
                i % Q
            );
        }
        Ok(())
    };
    synthetic(|| with_qwen4_qsa_bf16_kv(true, run))
}

#[test]
#[ignore = "synthetic Metal oracle, requires Apple family 10 and the GPU lock"]
fn qwen4_qsa_onepass_oracle() -> Result<()> {
    let executor = MetalExecutor::new()?;
    let _barriers = crate::metal_backend::install_dispatch_barrier_scope();
    let run = || {
        // A mixed dense/sparse pass and a long suffix crossing the reference
        // path's 64-row scratch boundary. Separate accumulation error from
        // the additional BF16 rounding of real f32 inputs.
        for (position, first) in [(2051, 3), (LONG - 65, 0)] {
            let mut case = Fixture::new(position, first, 65)?;
            // NOTE: Bounds are about twice the worst row errors measured on
            // an Apple family 10 GPU on 2026-12-22. The extra f32 input error
            // comes from the BF16 cast inside the one-pass kernel.
            let inputs = case.randomize(true)?;
            case.compare(&executor, "BF16 inputs", (3e-7, 2e-6), Some(inputs))?;
            let inputs = case.randomize(false)?;
            case.compare(&executor, "f32 inputs", (7e-4, 6e-3), Some(inputs))?;
        }

        // Uniform logits. A dropped or repeated tail token shifts every
        // component by at least 0.49. The first future V is poisoned.
        let mut case = Fixture::new(LONG - 5, 0, 4)?;
        let mut v = vec![0.0; LONG * KV];
        for t in 0..3 {
            let start = (LONG - 4 + t) * KV;
            v[start..start + KV].fill((1024 << t) as f32);
        }
        v[(LONG - 1) * KV..].fill(f32::NAN);
        case.kv.seed(&vec![0.0; LONG * KV], &v, LONG)?;
        write_f32_buffer(&case.scratch.q_roped, &vec![0.0; 4 * Q])?;
        let got = case.compare(&executor, "tail", (0.0, 0.0), None)?;
        for (tail, row) in got.chunks_exact(Q).enumerate() {
            // NOTE: The kernel multiplies by the f32 reciprocal. Direct
            // division rounds differently for the three-token tail.
            let inv = 1.0 / (2048 + tail) as f32;
            let expected = (1024 * ((1 << tail) - 1)) as f32 * inv;
            assert!(row.iter().all(|&x| x == expected));
        }
        Ok(())
    };
    synthetic(|| with_qwen4_qsa_bf16_kv(true, run))
}

#[test]
#[ignore = "synthetic Metal microbench, requires Apple family 10 and the GPU lock"]
fn qwen4_qsa_onepass_32k_microbench() -> Result<()> {
    synthetic(|| {
        let mut case = Fixture::new(LONG - 2048, 0, 2048)?;
        case.randomize(false)?;
        let mirror = if crate::runtime_flags::qwen4_qsa_bf16_kv_enabled() {
            let executor = MetalExecutor::new()?;
            let plan = MirrorPlan {
                tokens: LONG,
                layers: 1,
            };
            let buffers = plan.allocate(executor.device())?;
            Some((executor, buffers))
        } else {
            None
        };
        // NOTE: Ordinary prefill relies on the serial encoder for ordering.
        // Explicit conversion barriers belong only in the correctness oracle.
        let mut ns = [0_u64; 2];
        for round in 0..=3 {
            for candidate in [false, true, true, false] {
                let elapsed = if let Some((executor, buffers)) = &mirror {
                    // NOTE: Warm-up fills the prefix. Each measured B includes
                    // packing the last 2048 rows and reading the complete cache.
                    let kv = &buffers[0];
                    if candidate && round > 0 {
                        kv.filled.set(case.position);
                    }
                    case.run(true, candidate.then_some((executor, kv)))?
                } else {
                    case.run(candidate, None)?
                };
                assert!(elapsed > 0, "missing Metal timestamps");
                if round > 0 {
                    ns[usize::from(candidate)] += elapsed;
                }
            }
        }
        let [a, b] = ns.map(|total| total as f64 / (6.0 * case.rows as f64 * 1000.0));
        let (control, candidate) = if mirror.is_some() {
            ("onepass", "bf16_kv")
        } else {
            ("staged", "onepass")
        };
        eprintln!("QSA 32k, 2048 queries, GPU us/query/layer: {control}={a:.3} {candidate}={b:.3} speedup={:.3}x", a / b);
        Ok(())
    })
}

/// Keep weights and compiled pipelines resident. Each generation resets the
/// session and includes the MTP seed and final prompt step in TTFT.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "real weights, SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_qsa_onepass_ttft_abba() -> super::super::tests::DiagResult {
    use super::super::session::FlashNextSession;
    use crate::qwen_loader::qwen4_exp::{Qwen4ExpCheckpoint, Qwen4ExpLayerKind};
    use crate::runtime_flags as flags;

    assert!(flags::qwen4_qsa_onepass_enabled() && flags::qwen4_qsa_stage_enabled());
    assert!(!super::super::profile::profile_requested());
    assert!(!flags::qwen4_prefill_profile() && !flags::decode_profile_enabled());
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing weights")?;
    let ids = super::super::tests::diag_ids()?;
    let n = ids.len();
    assert!(matches!(n, 4096 | 32768));
    let checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
    let layers = checkpoint
        .config
        .layer_kinds
        .iter()
        .filter(|kind| matches!(kind, Qwen4ExpLayerKind::Full))
        .count();
    let sparse = (n - 1 - 2051) * layers;
    assert!(sparse > 0);
    let _prefetch = checkpoint.prefetch_ngrams();
    let mut session = FlashNextSession::open(
        checkpoint,
        n + 1,
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    use super::super::tests::abba::{run, Observation};
    use crate::test_support::abba::Arm;
    // Warm B first to build the one-pass pipeline on the first FAST call.
    run(&ids, "mtp1-qsa", 2, true, |slot| {
        let candidate = slot.arm == Arm::B;
        ONEPASS_ROWS.set(0);
        let (ttft, first) = with_qwen4_qsa_onepass(candidate, || {
            super::super::tests::prefill_ttft::mtp_first(&mut session, &ids)
        })?;
        assert_eq!(session.guarded_chunk_rows, 2048, "unmatched prefill shape");
        assert_eq!(ONEPASS_ROWS.get(), if candidate { sparse } else { 0 });
        Ok(Observation {
            elapsed: ttft,
            first,
            prefill: None,
            rows: session.guarded_chunk_rows,
            reused: session.reused_prefix_tokens,
            dispatch: serde_json::json!({"onepass_rows": ONEPASS_ROWS.get()}),
        })
    })
}

#[test]
fn qsa_bf16_kv_requires_batched_sparse_onepass() {
    use super::super::tests::{check_child, flag_child};

    const CHILD: &str = "SARAGOSSA_TEST_QSA_MIRROR_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let end = |rows, base, tokens| MirrorPlan::eligible_end(DIMS, INDEX, rows, base, tokens);
        if mode != "enabled" {
            assert_eq!(end(2048, 0, LONG), None, "{mode}");
            return;
        }
        for tokens in 2047..=2051 {
            assert_eq!(end(2048, 0, tokens), None);
        }
        assert_eq!(end(2048, 0, 2052), Some(2052));
        assert_eq!(end(2, 0, LONG), Some(LONG));
        assert_eq!(end(1, 0, LONG), None);
        assert_eq!(end(2048, LONG, 1), None);
        let unsupported = QsaDecodeDims {
            kv_heads: 4,
            ..DIMS
        };
        assert_eq!(
            MirrorPlan::eligible_end(unsupported, INDEX, 2, 0, LONG),
            None
        );

        // NOTE: At seven rows, 293 dense chunks precede a single replay.
        // Two successive guard halvings can change eligibility in both directions.
        assert_eq!(end(7, 0, 2052), None);
        assert_eq!(end(7, 0, 2053), Some(2053));
        assert_eq!(end(586, 0, 2052), Some(2052));
        assert_eq!(end(293, 0, 2052), None);
        assert_eq!(end(146, 0, 2052), Some(2052));
        assert_eq!(end(2048, 0, 4097), Some(4096));
        assert_eq!(end(3, 2048, 4), None);
        assert_eq!(end(4, 2048, 5), Some(2052));
        return;
    }
    for (mode, value) in [
        ("enabled", "1"),
        ("SARAGOSSA_QWEN4_QSA_BF16_KV", "0"),
        ("SARAGOSSA_QWEN4_PREFILL_FAST", "0"),
        ("SARAGOSSA_QWEN4_QSA_ONEPASS", "0"),
        ("SARAGOSSA_QWEN4_QSA_ROWS", "0"),
        ("SARAGOSSA_RUST_FLASH_SDPA", "0"),
        ("SARAGOSSA_RUST_SDPA_2PASS", "0"),
        ("SARAGOSSA_RUST_SDPA_2PASS_MIN_LEN", "2049"),
    ] {
        let mut command = flag_child(
            module_path!(),
            "qsa_bf16_kv_requires_batched_sparse_onepass",
        );
        command.env("SARAGOSSA_QWEN4_QSA_BF16_KV", "1");
        if mode != "enabled" {
            command.env(mode, value);
        }
        check_child(&mut command, CHILD, mode);
    }
}

#[test]
fn qsa_bf16_kv_admission_preserves_required_workspace(
) -> std::result::Result<(), crate::MemoryGuardError> {
    let plan = MirrorPlan {
        tokens: 4096,
        layers: 10,
    };
    let cap = plan.bytes() + 1024;
    let guard = crate::MemoryGuard::from_limits(
        true,
        crate::MemoryLimits {
            static_cap: Some(cap),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        std::sync::Arc::new(|| Some(0)),
    );
    assert_eq!(plan.admit(&guard, 1024)?.bytes(), plan.bytes());
    assert_eq!(plan.admit(&guard, 1025)?.bytes(), 0);
    assert_eq!(plan.admit(&guard, cap)?.bytes(), 0);
    assert!(matches!(plan.admit(&guard, cap + 1), Err(e) if e.requested == cap + 1));
    Ok(())
}

#[test]
fn qsa_bf16_kv_budget_counts_both_planes_and_only_full_layers() {
    assert_eq!(MirrorPlan::default().bytes(), 0);
    for (tokens, layers, bytes) in [
        (2052, 1, 2052 * 2048),
        (4096, 10, 80 << 20),
        (LONG, 10, 640 << 20),
        (262_144, 10, 5_u64 << 30),
    ] {
        assert_eq!(MirrorPlan { tokens, layers }.bytes(), bytes);
    }
}

#[test]
#[ignore = "synthetic Metal bf16 KV mirror against the CPU rounding oracle"]
fn qwen4_qsa_bf16_kv_append_bitwise() -> Result<()> {
    use crate::metal_backend::{
        checked_buffer, install_dispatch_barrier_scope, read_u16_buffer, write_u16_buffer_at,
        EncoderEndGuard,
    };
    let _barriers = install_dispatch_barrier_scope();
    let executor = MetalExecutor::new()?;
    let device = executor.device();
    let queue = device.new_command_queue();
    let len = 9 * KV;
    let alloc = |width| {
        checked_buffer(
            device,
            len as u64 * width,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let (keys, values) = (alloc(4)?, alloc(4)?);
    let mirror = KvMirror {
        keys: alloc(2)?,
        values: alloc(2)?,
        filled: Default::default(),
    };
    let mut rng = DeterministicF32::new(0x35b0_bf16);
    let mut k = rng.fill(len, -2.0, 2.0);
    // NOTE: Include signed zeros and both tie directions for round-to-nearest-even.
    k[..4].copy_from_slice(&[
        0.0,
        -0.0,
        f32::from_bits(0x3f80_8000),
        f32::from_bits(0x3f81_8000),
    ]);
    let v = rng.fill(len, -1.0, 1.0);
    write_f32_buffer(&keys, &k)?;
    write_f32_buffer(&values, &v)?;
    const GUARD: u16 = 0x7fc1;
    for dst in [&mirror.keys, &mirror.values] {
        write_u16_buffer_at(dst, 0, &vec![GUARD; len])?;
    }
    let extend = |end| -> Result<()> {
        let command = queue.new_command_buffer();
        let encoder = EncoderEndGuard::new(command.new_compute_command_encoder());
        mirror.extend(&executor, encoder.encoder(), &keys, &values, end)?;
        encoder.end();
        commit_and_wait(command)
    };
    for end in [5, 8] {
        extend(end)?;
        for (src, dst) in [(&k, &mirror.keys), (&v, &mirror.values)] {
            let got = read_u16_buffer(dst, len)?;
            for (i, &bits) in got.iter().enumerate() {
                let expected = if i < end * KV {
                    (bf16_round_f32(src[i]).to_bits() >> 16) as u16
                } else {
                    GUARD
                };
                assert_eq!(bits, expected, "row end={end} element={i}");
            }
        }
        // NOTE: Poison the source prefix to detect accidental re-conversion.
        for src in [&keys, &values] {
            write_f32_buffer(src, &vec![f32::NAN; end * KV])?;
        }
    }
    assert!(extend(7).is_err());
    assert!(extend(10).is_err());
    assert_eq!(mirror.filled.get(), 8);
    Ok(())
}
