use super::super::mamba;
use super::*;
use crate::runtime_flags::{with_shared_ops, SharedOps};

fn shared_experts() -> SharedOps {
    SharedOps {
        expert_compile: true,
        moe_plan: true,
        moe_products: true,
        moe_combine: true,
        ..SharedOps::default()
    }
}

fn synthetic_expert_dims() -> Dims {
    Dims {
        hidden: 64,
        experts: 37,
        top_k: 6,
        latent: 64,
        inter: 96,
        shared_inter: 64,
    }
}

#[test]
fn grouped_plan_without_nax_keeps_tile_capacity() {
    let d = synthetic_expert_dims();
    let rows = d.experts;
    assert_eq!(d.grouped_plan(rows, None, |_| false), (None, None));
    for mode in [TiledPrecision::Fast, TiledPrecision::Precise] {
        let (words, grouped_experts) = d.grouped_plan(rows, Some(mode), |_| false);
        assert_eq!((words, grouped_experts), (Some(145), None));
        let fallback = OlalaFast {
            grouped_experts,
            ..OlalaFast::BASELINE
        };
        assert_eq!(
            d.expert_dispatch(rows, true, fallback),
            ExpertDispatch::Direct
        );
        assert_eq!(
            d.grouped_plan(rows, Some(mode), |_| true),
            (Some(145), Some(mode))
        );
    }
}

// Both halves are quiet NaNs, including when Fast writes compact bf16 H.
const POISON: u32 = 0x7fc1_7fc1;

struct Products {
    h: Vec<u32>,
    partial: Vec<u32>,
    sum: Vec<u32>,
}

impl Products {
    fn compare(&self, other: &Self) {
        for (name, a, b) in [
            ("H", &self.h, &other.h),
            ("partials", &self.partial, &other.partial),
            ("sum", &self.sum, &other.sum),
        ] {
            assert_eq!(a.len(), b.len(), "{name}");
            let first = a.iter().zip(b).position(|(x, y)| x != y);
            assert_eq!(first, None, "{name}: first differing word");
        }
    }

    fn sums(&self) -> Vec<f32> {
        self.sum.iter().copied().map(f32::from_bits).collect()
    }
}

fn guarded_words(buf: &metal::BufferRef, len: usize, bf16: bool) -> Result<Vec<u32>> {
    use crate::metal_backend::{read_u16_buffer, read_u32_buffer};
    let mut words = if bf16 {
        read_u16_buffer(buf, buf.length() as usize / 2)?
            .into_iter()
            .map(|v| u32::from(v) << 16)
            .collect()
    } else {
        read_u32_buffer(buf, buf.length() as usize / 4)?
    };
    let guard = if bf16 { POISON & 0xffff_0000 } else { POISON };
    assert!(
        words.len() > len && words[len..].iter().all(|&x| x == guard),
        "expert suffix"
    );
    words.truncate(len);
    assert!(
        words.iter().all(|&x| f32::from_bits(x).is_finite()),
        "unwritten expert output"
    );
    Ok(words)
}

fn restore_slots(compact: &[u32], slots: &[u32], width: usize) -> Vec<u32> {
    assert_eq!(compact.len(), slots.len() * width);
    let mut restored = vec![POISON; compact.len()];
    let mut seen = vec![false; slots.len()];
    for (row, &slot) in compact.chunks_exact(width).zip(slots) {
        let slot = slot as usize;
        assert!(
            !std::mem::replace(&mut seen[slot], true),
            "duplicate slot {slot}"
        );
        let begin = slot * width;
        restored[begin..begin + width].copy_from_slice(row);
    }
    restored
}

#[test]
fn compact_h_uses_each_runs_permutation() {
    assert_eq!(
        restore_slots(&[5, 6, 1, 2, 3, 4], &[2, 0, 1], 2),
        restore_slots(&[3, 4, 5, 6, 1, 2], &[1, 2, 0], 2)
    );
}

fn expert_products(
    moe: &OlalaMoeMetal,
    s: &Scratch,
    w: &Experts,
    rows: usize,
    path: ExpertDispatch,
    ops: SharedOps,
) -> Result<Products> {
    use crate::metal_backend::{
        commit_and_wait, read_u32_buffer, write_u32_buffer, EncoderEndGuard,
    };
    let d = moe.dims;
    let slots = rows * d.top_k;
    for buf in [&s.h, &s.partial, &s.routed_latent, &s.slots] {
        write_u32_buffer(buf, &vec![POISON; buf.length() as usize / 4])?;
    }
    moe.encoded_products.set([None; 2]);
    let queue = moe.executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    with_shared_ops(ops, || moe.encode_experts(s, guard.encoder(), w, rows))?;
    guard.end();
    commit_and_wait(cb)?;
    let scatter = path != ExpertDispatch::Direct;
    assert_eq!(
        moe.encoded_products.get(),
        [Some(path), scatter.then_some(path)]
    );
    let nax = path == ExpertDispatch::GroupedNax;
    let bf16 = nax && moe.fast.grouped_experts == Some(TiledPrecision::Fast);
    let mut h = guarded_words(&s.h, slots * d.inter, bf16)?;
    if nax {
        h = restore_slots(&h, &read_u32_buffer(&s.slots, slots)?, d.inter);
    }
    let partial = if scatter {
        guarded_words(&s.partial, slots * d.latent, false)?
    } else {
        Vec::new()
    };
    let sum = guarded_words(&s.routed_latent, rows * d.latent, false)?;
    assert!(sum.iter().any(|&v| f32::from_bits(v) != 0.0));
    Ok(Products { h, partial, sum })
}

#[test]
#[ignore = "Metal GPU, synthetic grouped SIMD products with ragged widths"]
fn olala_ops_grouped_simd_synthetic() -> Result<()> {
    use crate::metal_backend::{write_f32_buffer, write_u32_buffer};
    let d = Dims {
        experts: 4,
        top_k: 2,
        latent: 61,
        inter: 93,
        ..synthetic_expert_dims()
    };
    let rows = 33;
    let fast = OlalaFast {
        grouped_experts: None,
        ..OlalaFast::REDUCTIONS
    };
    let executor = MetalExecutor::new()?;
    let kernels = Kernels::new(&executor, fast, false)?;
    let moe = OlalaMoeMetal::from_layers(executor.into(), kernels, d, 1.0, vec![], rows + 1, fast);
    let s = moe.scratch(&mut ScratchPool::default())?;
    let samples = |n: usize, salt: usize| {
        (0..n)
            .map(|i| ((i * 13 + salt) % 31) as f32 / 32.0 - 0.375)
            .collect::<Vec<_>>()
    };
    let n = d.experts * d.latent * d.inter;
    let weights = experts_buffers(&moe.executor, &samples(n, 2), &samples(n, 3));
    write_f32_buffer(&s.latent, &samples(rows * d.latent, 5))?;
    let ids: Vec<_> = (0..rows as u32).flat_map(|i| [0, 1 + i % 3]).collect();
    write_u32_buffer(&s.ids, &ids)?;
    write_f32_buffer(&s.weights, &[0.25, 0.75, -100.0].repeat(rows))?;
    let run = |ops| expert_products(&moe, &s, &weights, rows, ExpertDispatch::GroupedSimd, ops);
    let legacy = run(SharedOps::default())?;
    legacy.compare(&run(shared_experts())?);
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic bf16 experts with skewed routing"]
fn olala_grouped_experts_synthetic() -> Result<()> {
    use crate::metal_backend::{commit_and_wait, read_u32_buffer, EncoderEndGuard};

    // Six slots per expert on average. Include empty, singleton, full,
    // 17-slot and multi-tile experts, with unequal weights and a margin.
    let d = synthetic_expert_dims();
    let rows = d.experts;
    let executor = MetalExecutor::new()?;
    assert_eq!(executor.grouped_relu2_cached_for_test(), [false, false]);
    let fast = OlalaFast {
        grouped_experts: Some(TiledPrecision::Fast),
        ..OlalaFast::BASELINE
    };
    let kernels = Kernels::new(&executor, fast, false)?;
    // NOTE: Leave at least one full tile after each active product.
    let mut moe =
        OlalaMoeMetal::from_layers(executor.into(), kernels, d, 1.0, vec![], rows + 3, fast);
    let scratch = moe.scratch(&mut ScratchPool::default())?;
    assert_eq!(moe.executor.grouped_relu2_cached_for_test(), [true, false]);
    let candidate = moe.fast;
    let nax = candidate.grouped_experts.is_some();
    let precise = OlalaFast {
        grouped_experts: nax.then_some(TiledPrecision::Precise),
        ..candidate
    };
    assert_eq!(
        moe.executor
            .grouped_relu2_pipelines(TiledPrecision::Precise)
            .is_some(),
        nax
    );
    assert_eq!(moe.executor.grouped_relu2_cached_for_test(), [true, true]);
    assert!(
        nax || !moe
            .executor
            .device()
            .supports_family(metal::MTLGPUFamily::Metal4),
        "grouped bf16 pipelines missing on Metal 4"
    );
    let queue = moe.executor.device().new_command_queue();
    let mut ids = Vec::new();
    let mut scores = Vec::new();
    for t in 0..rows as u32 {
        ids.extend([
            0,
            1 + u32::from(t >= 16),
            3 + u32::from(t >= 17),
            5 + u32::from(t != 0),
            7 + t % 11,
            18 + t * 7 % 17,
        ]);
        scores.extend((0..6).map(|j| (1 + (t + j) % 7) as f32 / 16.0));
        scores.push(-100.0); // Poison the margin column.
    }
    crate::metal_backend::write_f32_buffer(&scratch.ids, bytemuck::cast_slice(&ids))?;
    crate::metal_backend::write_f32_buffer(&scratch.weights, &scores)?;

    // Check the actual GPU plan even on macOS 15, where MPP is absent.
    let plan_words = 1 + 3 * d.max_tiles(rows);
    assert_eq!(
        scratch.offsets.length(),
        ((d.experts + 1) * size_of::<u32>()) as u64
    );
    assert!(
        scratch.group_index(ExpertDispatch::GroupedNax).length()
            >= (plan_words * size_of::<u32>()) as u64
    );
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    moe.encode_group(&scratch, guard.encoder(), rows, ExpertDispatch::GroupedNax);
    guard.end();
    commit_and_wait(cb)?;
    let plan = read_u32_buffer(scratch.group_index(ExpertDispatch::GroupedNax), plan_words)?;
    assert_eq!(plan[0], 42);
    let mut slots = read_u32_buffer(&scratch.slots, ids.len())?;
    let mut cursor = 0;
    for tile in plan[1..].chunks_exact(3).take(plan[0] as usize) {
        let (e, begin, end) = (tile[0], tile[1] as usize, tile[2] as usize);
        assert_eq!(begin, cursor);
        assert!((1..=MOE_COOP_TILE_M).contains(&(end - begin)));
        assert!(slots[begin..end].iter().all(|&s| ids[s as usize] == e));
        cursor = end;
    }
    assert_eq!(cursor, ids.len());
    slots.sort_unstable();
    assert!(slots.into_iter().eq(0..ids.len() as u32));

    // Small integers make every dot and bf16 conversion exact. Select three
    // signed inputs across K, including the last column, then mix all hidden
    // channels. The second pass uses dense weights and non-bf16 activations.
    let mut seed = 41_u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as f32 - 128.0
    };
    for dense in [false, true] {
        let mut w_in = vec![0.0; d.experts * d.inter * d.latent];
        for row in w_in.chunks_exact_mut(d.latent) {
            if dense {
                row.iter_mut().for_each(|x| *x = sample() / 512.0);
            } else {
                for k in [3, 32, d.latent - 1] {
                    row[k] = sample().signum();
                }
            }
        }
        let w_out: Vec<_> = (0..w_in.len()).map(|_| sample() / 512.0).collect();
        let w = experts_buffers(&moe.executor, &w_in, &w_out);
        assert!(w.bf16);
        let x: Vec<_> = (0..rows * d.latent)
            .map(|_| {
                if dense {
                    sample() / 127.0
                } else {
                    (sample() % 5.0).trunc()
                }
            })
            .collect();
        crate::metal_backend::write_f32_buffer(&scratch.latent, &x)?;
        let mut run = |mode| -> Result<_> {
            moe.fast = mode;
            let path = if mode.grouped_experts.is_some() {
                ExpertDispatch::GroupedNax
            } else {
                ExpertDispatch::Direct
            };
            let run = |ops| expert_products(&moe, &scratch, &w, rows, path, ops);
            let legacy = run(SharedOps::default())?;
            legacy.compare(&run(shared_experts())?);
            Ok(legacy.sums())
        };
        let got = run(candidate)?;
        let split = run(precise)?;
        let want = run(OlalaFast::EXACT)?;
        assert!(want.iter().any(|&v| v != 0.0));
        if dense && nax {
            use crate::olala_ref::tests::gemm::relative_l2;
            let fast = relative_l2(&got, &want);
            let precise = relative_l2(&split, &want);
            eprintln!("grouped relative L2 vs exact: fast={fast:.3e}, precise={precise:.3e}");
            assert!(fast < 0.015, "fast={fast:.3e}");
            assert!(precise < 5e-5, "precise={precise:.3e}");
            assert!(
                precise < fast / 50.0,
                "precise={precise:.3e}, fast={fast:.3e}"
            );
        } else {
            assert_eq!(got, want);
            assert_eq!(split, want);
        }
    }
    eprintln!(
        "olala-grouped-nax dispatched={} fallback={}",
        moe.grouped_products.get(),
        !nax
    );
    assert_eq!(moe.grouped_products.get(), if nax { 16 } else { 0 });
    assert_eq!(moe.grouped_precise.get(), if nax { 8 } else { 0 });
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic one-ulp top-k boundary"]
fn olala_router_compensated_margin_synthetic() -> Result<()> {
    use crate::metal_backend::{commit_and_wait, read_u32_buffer, EncoderEndGuard};

    // At 16, adding 2^-20 rounds back to 16. Expert 1 needs that residual
    // after cancellation with -16 from another lane. Expert 2 has the
    // same dot, but loses the residual at the first SIMD merge instead.
    // Both sigmoid scores are four ulps above 0.5. Bias expert 0 by three
    // ulps so the margin for k=2 is exactly one ulp.
    let executor = MetalExecutor::new()?;
    let [logits, select] = pipelines(
        &executor,
        SOURCE,
        [
            "olala_router_logits_compensated",
            "olala_router_select_fast",
        ],
    )?;
    let ulp = f32::EPSILON / 2.0;
    let residual = 16.0 * ulp;
    let mut gate = [0.0; 3 * 64];
    for (expert, channel) in [(1, 32), (2, 16)] {
        gate[expert * 64] = 16.0;
        gate[expert * 64 + channel] = residual;
        gate[expert * 64 + 1] = -16.0;
    }
    let buffer = |data: &[f32]| upload(&executor, data);
    let (x, gate) = (buffer(&[1.0; 64]), buffer(&gate));
    let bias = buffer(&[3.0 * ulp, 0.0, 0.0]);
    let (trace, ids, weights) = (buffer(&[0.0; 6]), buffer(&[0.0; 2]), buffer(&[0.0; 3]));
    let dims = [64_u32, 3, 2, 0];
    let queue = executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    let encoder = guard.encoder();
    encoder.set_compute_pipeline_state(&logits);
    bind(encoder, &[&x, &gate, &trace]);
    set_value(encoder, 3, &dims);
    dispatch(encoder, (1, 1), 256);
    encoder.set_compute_pipeline_state(&select);
    bind(encoder, &[&trace, &bias, &ids, &weights]);
    set_value(encoder, 4, &dims);
    set_value(encoder, 5, &1.0_f32);
    dispatch(encoder, (1, 1), 32);
    guard.end();
    commit_and_wait(cb)?;
    assert_eq!(read_f32_buffer(&trace, 3)?, [0.0, residual, residual]);
    assert_eq!(read_u32_buffer(&ids, 2)?, [1, 2]);
    assert_eq!(read_f32_buffer(&weights, 3)?[2], ulp);
    Ok(())
}

#[test]
fn olala_moe_reductions_are_single_row_and_independent() {
    use OlalaFast as Fast;
    let default = RowPlan {
        geodesic: "olala_geodesic_reorg",
        router: Router::Sequential,
        simd_experts: false,
    };
    let exact = RowPlan {
        geodesic: "olala_geodesic",
        router: Router::Exact,
        simd_experts: false,
    };
    let all = RowPlan {
        geodesic: "olala_geodesic_compensated",
        router: Router::Compensated,
        simd_experts: true,
    };
    for (flag, expected) in [
        (
            "geodesic",
            RowPlan {
                geodesic: all.geodesic,
                ..default
            },
        ),
        (
            "router",
            RowPlan {
                router: all.router,
                ..default
            },
        ),
        (
            "experts",
            RowPlan {
                simd_experts: true,
                ..default
            },
        ),
    ] {
        let fast = Fast::XP.resolve(false, Some(&format!("weights,reorg,{flag}")), Fast::EXACT);
        assert_eq!(RowPlan::new(fast, 1), expected);
        assert_eq!(fast.affine_kernels(), flag != "experts");
        assert_eq!(
            mamba::scan_kernels(fast, 128),
            mamba::scan_kernels(Fast::BASELINE, 128)
        );
        for rows in [2, 88, 256, 1024] {
            assert_eq!(RowPlan::new(fast, rows), default);
        }
    }
    for rows in [1, 256] {
        assert_eq!(RowPlan::new(Fast::EXACT, rows), exact);
        assert_eq!(RowPlan::new(Fast::BASELINE, rows), default);
    }
    assert_eq!(RowPlan::new(Fast::XP, 1), all);
    assert_eq!(RowPlan::new(Fast::XP, 256), default);
    assert_eq!(RowPlan::new(Fast::ALL, 1), all);
    assert_eq!(
        RowPlan::new(Fast::ALL, 256),
        RowPlan {
            geodesic: "olala_geodesic_fast",
            router: Router::Tree,
            simd_experts: true
        }
    );
}

#[test]
fn expert_dispatch_by_shape() {
    use ExpertDispatch::{Direct, GroupedNax, GroupedSeq, GroupedSimd, Parts};

    let d = Dims {
        hidden: 1536,
        experts: 256,
        top_k: 6,
        latent: 384,
        inter: 768,
        shared_inter: 1536,
    };
    let default = OlalaFast::BASELINE;
    for (rows, expected) in [
        (1, Parts),
        (2, Direct),
        (88, Direct), // tail of a 600-token prefill
        (256, Direct),
        (341, Direct),
        (342, GroupedSeq),
        (1024, GroupedSeq),
    ] {
        assert_eq!(d.expert_dispatch(rows, true, default), expected, "{rows}");
        assert_eq!(d.expert_dispatch(rows, true, OlalaFast::EXACT), Direct);
    }
    // Exactly eight slots per expert. The threshold follows the shape.
    let full = Dims { top_k: 8, ..d };
    assert_eq!(full.expert_dispatch(255, true, default), Direct);
    assert_eq!(full.expert_dispatch(256, true, default), GroupedSeq);

    // f32 and affine experts retain the original reorganization.
    assert_eq!(d.expert_dispatch(1, false, default), Parts);
    assert_eq!(d.expert_dispatch(256, false, default), GroupedSeq);
    let experts = OlalaFast {
        experts: true,
        ..default
    };
    for bf16 in [true, false] {
        assert_eq!(d.expert_dispatch(1, bf16, experts), Direct);
        for rows in [2, 256, 342] {
            assert_eq!(
                d.expert_dispatch(rows, bf16, experts),
                d.expert_dispatch(rows, bf16, default)
            );
        }
    }
    assert_eq!(d.expert_dispatch(1, true, OlalaFast::XP), Direct);
    assert_eq!(d.expert_dispatch(256, true, OlalaFast::XP), GroupedNax);
    assert_eq!(d.expert_dispatch(1, true, OlalaFast::ALL), Direct);
    assert_eq!(d.expert_dispatch(256, true, OlalaFast::ALL), GroupedNax);
    assert_eq!(d.expert_dispatch(256, false, OlalaFast::ALL), GroupedSimd);
    assert_eq!(
        d.expert_dispatch(256, true, OlalaFast::REDUCTIONS),
        GroupedSimd
    );
    let wide = Dims { latent: 513, ..d };
    assert_eq!(wide.expert_dispatch(256, true, OlalaFast::ALL), Direct);

    for precision in [TiledPrecision::Fast, TiledPrecision::Precise] {
        let grouped = OlalaFast {
            grouped_experts: Some(precision),
            ..default
        };
        assert!(grouped.affine_kernels());
        assert_eq!(d.expert_dispatch(1, true, grouped), Parts);
        for rows in [2, 88, 256, 342, 1024] {
            assert_eq!(d.expert_dispatch(rows, true, grouped), GroupedNax);
            assert_eq!(d.expert_dispatch(rows, false, grouped), GroupedSeq);
            for ragged in [wide, Dims { inter: 752, ..d }] {
                assert_eq!(
                    ragged.expert_dispatch(rows, true, grouped),
                    ragged.expert_dispatch(rows, true, default)
                );
            }
        }
    }
    // At most one partial tile per expert, even under extreme imbalance.
    assert_eq!(d.max_tiles(2), 12);
    assert_eq!(d.max_tiles(256), 336);
    assert_eq!(d.max_tiles(1024), 624);
}

#[test]
fn shared_expert_plans_match_every_legacy_dispatch() -> Result<()> {
    for (latent, inter) in [(16, 32), (384, 768), (384, 752), (513, 768), (512, 1025)] {
        let dims = Dims {
            experts: 256,
            latent,
            inter,
            ..synthetic_expert_dims()
        };
        for rows in [
            1, 2, 8, 31, 32, 33, 255, 256, 257, 341, 342, 1023, 1024, 1025,
        ] {
            let shape = dims.expert_shape(rows)?;
            assert_eq!(shape.max_tiles(), dims.max_tiles(rows));
            for fast in [
                OlalaFast::EXACT,
                OlalaFast::BASELINE,
                OlalaFast::REDUCTIONS,
                OlalaFast::XP,
                OlalaFast::ALL,
            ] {
                for bf16 in [false, true] {
                    let path = dims.expert_dispatch(rows, bf16, fast);
                    for gather in [false, true] {
                        assert_eq!(
                            shape.product_dims(path, gather),
                            dims.product_dims(path, rows, gather)
                        );
                    }
                    assert_eq!(
                        shape.select(dims.expert_policy(rows, bf16, fast)),
                        dims.expert_dispatch(rows, bf16, fast),
                        "rows={rows}, latent={latent}, inter={inter}, bf16={bf16}, {fast:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic packed expert products and sums"]
fn olala_ops_packed_experts_synthetic() -> Result<()> {
    use crate::metal_backend::{
        commit_and_wait, read_u32_buffer, write_f32_buffer, write_u32_buffer, EncoderEndGuard,
    };
    use crate::qwen_loader::olala::quantize_rows;

    // NOTE: Mini's routed widths are below gs64. Supply compatible stacks
    // and fixed sorted IDs to isolate each product and the ordered sum.
    let d = Dims {
        experts: 4,
        top_k: 2,
        inter: 128,
        ..synthetic_expert_dims()
    };
    let capacity = 33;
    let executor = MetalExecutor::new()?;
    let fast = OlalaFast::BASELINE;
    let kernels = with_shared_ops(shared_experts(), || Kernels::new(&executor, fast, true))?;
    let moe = OlalaMoeMetal::from_layers(executor.into(), kernels, d, 1.0, vec![], capacity, fast);
    let s = moe.scratch(&mut ScratchPool::default())?;
    let queue = moe.executor.device().new_command_queue();
    let values = |n: usize, salt: usize| {
        (0..n)
            .map(|i: usize| ((i * 13 + salt) % 31) as f32 / 37.0 - 0.4)
            .collect::<Vec<_>>()
    };
    let n = d.experts * d.latent * d.inter;
    write_f32_buffer(&s.latent, &values(capacity * d.latent, 5))?;
    write_u32_buffer(&s.ids, &[0, 3].repeat(capacity))?;
    write_f32_buffer(&s.weights, &[0.25, 0.75, -100.0].repeat(capacity))?;
    for bits in [4, 8] {
        let a = quantize_rows(&values(n, 2), d.latent, bits, false)?;
        let b = quantize_rows(&values(n, 3), d.inter, bits, false)?;
        let packed = affine_experts(&moe.executor, &a, &b);
        let plain = Experts {
            w_in: upload(&moe.executor, &a.dequantize(0..a.rows)),
            w_out: upload(&moe.executor, &b.dequantize(0..b.rows)),
            bf16: false,
            affine: None,
        };
        for rows in [1, 2, 31, 32, 33] {
            let run = |ops, weights: &Experts| -> Result<_> {
                let cb = queue.new_command_buffer();
                let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
                with_shared_ops(ops, || {
                    moe.encode_experts(&s, guard.encoder(), weights, rows)
                })?;
                guard.end();
                commit_and_wait(cb)?;
                Ok([
                    read_u32_buffer(&s.h, rows * d.top_k * d.inter)?,
                    read_u32_buffer(&s.partial, rows * d.top_k * d.latent)?,
                    read_u32_buffer(&s.routed_latent, rows * d.latent)?,
                ])
            };
            let oracle = run(SharedOps::default(), &plain)?;
            assert!(oracle[2].iter().any(|&v| v != 0));
            for ops in [SharedOps::default(), shared_experts()] {
                for buf in [&s.h, &s.partial, &s.routed_latent] {
                    write_f32_buffer(buf, &vec![f32::NAN; buf.length() as usize / 4])?;
                }
                let got = run(ops, &packed)?;
                for (i, (a, b)) in got.iter().zip(&oracle).enumerate() {
                    let first = a.iter().zip(b).position(|(x, y)| x != y);
                    assert_eq!(first, None, "u{bits} rows={rows} product={i} {ops:?}");
                }
            }
        }
    }
    Ok(())
}
