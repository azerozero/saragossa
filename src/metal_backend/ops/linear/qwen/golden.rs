//! CPU replay of the projection dispatches at 3abdd4f7facfc92c1f58f333d0f70e40ff0eaac8.
//!
//! The control ran qwen_projection_witness_synthetic with the exact preset,
//! fast math off, OPS7_EDGES=1 and OPS7_MICRO=1. Only policy installation
//! and the row list were backported. SHA-256 of the 690 ops7-bit lines:
//! f300da001d33bc99409f5a6e9c3ddd4abf6ca303682c93d5e65b7f606d54c444.
//!
//! Strip the digest, group by format and M, then pivot on entry. Map
//! standalone_qmm2 and affine_qmm2_* to Qmm2, the aligned and row variants
//! of each QMV to FastQmvU<bits>, and both tiled u8 group sizes to
//! QmmNaFusedTiledU8. The control traces fast dense and bf16 stage/rows
//! directly. Untagged standalone f32 uses the scalar kernel. Micro GEMM
//! alone emits f32_to_bf16. Coalesce identical tuples across M. K and the
//! original N are fixed by the witness, including for the 32-column suffix.
//! No current selector participates in generating these expectations.

use super::*;
use crate::metal_backend::matmul_select::affine_min_dim;
use std::collections::BTreeSet;

fn affine_choices(format: &str, layout: LinearLayout) -> Result<[String; 4]> {
    let (bits, group_size) = match format {
        "u8gs128" => (8, 128),
        _ => (
            format[1..].parse::<usize>().expect("invariant: bit width"),
            64,
        ),
    };
    let (n, k) = (layout.out_dim, layout.in_dim);
    let cols = k * bits / 32;
    let groups = k / group_size;
    let params = || Tensor::from_vec(vec![n, groups], vec![0.0; n * groups]);
    let w = AffineQuantizedTensor::new(
        &[n, cols],
        vec![0; n * cols],
        params()?,
        params()?,
        group_size,
        bits,
    )?;
    Ok([
        Entry::Standalone,
        Entry::Owned(&w),
        Entry::Resident { suffix: None },
        Entry::Resident { suffix: Some(32) },
    ]
    .map(|entry| {
        let kernel = entry.select_with(
            layout,
            AffinePrecision { bits, group_size },
            false,
            [64, 128, 192],
            |shape, precision, policy, prefer, owned| {
                assert_eq!(owned.is_some(), matches!(entry, Entry::Owned(_)));
                assert_eq!(shape.out_dim, n);
                // Supply all optional pipelines, including skinny and NA
                // exact. The real predicates must exclude them on this trace.
                shape.select_affine_with_pipelines(
                    precision,
                    policy,
                    prefer,
                    owned,
                    || affine_min_dim(QMM_NA_U4_DEFAULT_MIN_DIM, &[], owned),
                    |_| true,
                )
            },
        );
        format!("{kernel:?}")
    }))
}

// Runtime settings are cached for the process. A fresh libtest child
// exercises the real predicates without inheriting overrides or changing
// other tests' environment. Fail on a stale test filter as well.
fn isolated(profile: &str, qmm8: bool) -> bool {
    const CHILD: &str = "OPS7_GOLDEN_CHILD";
    if crate::runtime_flags::env_var_exact(CHILD).as_deref() == Some(profile) {
        ops::shadow::qwen_witness_policy().expect("invariant: isolated golden policy");
        return true;
    }
    let thread = std::thread::current();
    let name = thread.name().expect("invariant: libtest thread name");
    let output =
        std::process::Command::new(std::env::current_exe().expect("invariant: libtest executable"))
            .args(["--exact", name, "--nocapture"])
            .env_clear()
            .env(CHILD, profile)
            .env("OPS7_PROFILE", profile)
            .env("SARAGOSSA_RUST_QMM8", if qmm8 { "1" } else { "0" })
            .output()
            .expect("invariant: launch isolated libtest");
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed;"),
        "{name}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    false
}

#[test]
fn historical_projection_choices_without_device() -> Result<()> {
    if !isolated("exact", false) {
        return Ok(());
    }
    let mut cases = BTreeSet::new();
    for line in include_str!("3abdd4f7.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let fields: Vec<_> = line.split_whitespace().collect();
        let [format, k, n, standalone, owned, resident, suffix, batches] = fields[..] else {
            return Err(InferError::Config(format!("invalid witness: {line}")));
        };
        let dim = |s: &str| s.parse::<usize>().expect("invariant: witness dimension");
        let (k, n) = (dim(k), dim(n));
        for m in batches.split(',').map(dim) {
            let layout = LinearLayout::rhs_t(m, k, n);
            let three = |kernel: &str| [kernel, kernel, kernel, "-"].map(str::to_owned);
            let actual = match format {
                "dense" | "shared" => [
                    format!("{:?}", dense(layout, Some(false))),
                    format!("{:?}", dense(layout, None)),
                    format!("{:?}", dense(layout, None)),
                    "-".to_owned(),
                ],
                "bf16" => {
                    // The exact control had no x2 GEMM. Even with an x1
                    // pipeline, the 64-column weight must decline it.
                    assert!(bf16_x1(Some(&()), layout).is_none());
                    three(match matmul::dense_bf16_qmv_layout(m, k) {
                        (_, Some(_)) => "Bf16Rows",
                        (true, _) => "Bf16Stage",
                        _ => "Bf16Scalar",
                    })
                }
                "Nvfp4" | "Mxfp4" | "Mxfp8" => three(if micro_gemm(m, k) {
                    "MicroGemm"
                } else {
                    "MicroQmv"
                }),
                _ => affine_choices(format, layout)?,
            };
            assert_eq!(
                actual,
                [standalone, owned, resident, suffix],
                "{format} {layout:?}"
            );
            for (entry, kernel) in actual.iter().enumerate() {
                if kernel != "-" {
                    assert!(cases.insert((format, m, k, n, entry)), "duplicate {line}");
                }
            }
        }
    }
    assert_eq!(cases.len(), 690);
    Ok(())
}

#[test]
fn historical_bf16_prefill_floor_without_device() {
    if !isolated("default", false) {
        return;
    }
    // Additional boundary cases from 3abdd4f7 matmul.rs (the captured
    // N=64 never opens x1). Default GEMM settings, scoped dense prefill.
    for (scope, m, k, n, x1) in [
        (false, 64, 512, 128, false),
        (true, 63, 512, 128, false),
        (true, 64, 512, 128, true),
        (true, 64, 511, 128, false),
        (true, 65, 512, 192, false),
    ] {
        let _scope = crate::runtime_flags::DenseBf16X1Scope::enter(scope);
        let layout = LinearLayout::rhs_t(m, k, n);
        assert_eq!(bf16_x1(Some(&()), layout).is_some(), x1, "{layout:?}");
        assert!(bf16_x1::<()>(None, layout).is_none());
    }
}

#[test]
fn historical_affine_capability_boundaries_without_device() -> Result<()> {
    if !isolated("default", true) {
        return Ok(());
    }
    // Positive controls for the same predicates that decline in exact.
    let u4 = AffinePrecision {
        bits: 4,
        group_size: 64,
    };
    let choose = |m, k, n, floor| {
        LinearLayout::rhs_t(m, k, n).select_affine_with_pipelines(
            u4,
            LinearPolicy::Fast,
            false,
            None,
            || floor,
            |_| true,
        )
    };
    let floor = QMM_NA_U4_DEFAULT_MIN_DIM;
    assert_eq!(floor, 2048);
    assert_eq!(choose(7, 512, 64, floor), Kernel::Skinny);
    assert_eq!(choose(17, 512, 64, floor), Kernel::Skinny);
    with_qmm_skinny_min_batch_override(usize::MAX, || {
        assert_eq!(choose(17, 512, 64, floor), Kernel::Qmm8);
    });
    with_na_exact_variant(Some('b'), || {
        assert_eq!(choose(31, 512, 64, floor), Kernel::Skinny);
        assert_eq!(choose(32, 512, 64, floor), Kernel::QmmNaExact);
    });
    assert_eq!(choose(32, 2048, 1984, floor), Kernel::FastQmvU4);
    assert_eq!(choose(32, 1536, 2048, floor), Kernel::FastQmvU4);
    assert_eq!(choose(32, 2048, 2048, floor), Kernel::QmmNaFusedTiledU4);
    let w = crate::metal_backend::tests::test_affine_random_u4(64, 512, 21)?;
    let registered = [w.weight_id()];
    assert_eq!(affine_min_dim(floor, &registered, None), floor);
    assert_eq!(affine_min_dim(floor, &[], Some(&w)), floor);
    assert_eq!(affine_min_dim(floor, &registered, Some(&w)), 0);
    assert_eq!(choose(32, 512, 64, 0), Kernel::QmmNaFusedTiledU4);
    Ok(())
}
