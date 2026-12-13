//! Load-time requirements for each registered int8 weight family, including
//! the original projections replayed by sink mode.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Target {
    Dense { group_size: usize, k: usize },
    Routed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Required {
    Int8(&'static str),
    Main(&'static str),
    Grouping(&'static str),
}

fn required(selected: PrefillInt8, target: Target) -> Result<Vec<Required>> {
    use Required::{Grouping, Int8, Main};
    let enabled = match target {
        Target::Dense { .. } => selected.dense(),
        Target::Routed => selected.moe(),
    };
    if !enabled {
        return Ok(Vec::new());
    }
    let mut kernels = vec![Int8(if selected.activation_g64() {
        "na_int8_quant_rows_gs64"
    } else {
        "na_int8_quant_rows"
    })];
    match target {
        Target::Dense { group_size, k } => {
            kernels.push(Int8(if selected.dense_exact() {
                dense_exact::kernel(group_size, k, false)?
            } else if selected.activation_g64() {
                "gemm_nax_w8a8_g64"
            } else {
                "gemm_nax_w8a8"
            }));
            if selected.replaces_dense() {
                kernels.push(Main("qmv_w8a16_f32"));
            }
        }
        Target::Routed => {
            kernels.extend([
                Grouping("moe_g_fill_u32"),
                Grouping("moe_g_histogram"),
                Grouping("moe_g_offsets"),
                Grouping("moe_g_perm"),
                Main("swiglu_routed_f32"),
            ]);
            kernels.extend(if selected.activation_g64() {
                [
                    Int8("gemm_nax_w4a8_exact_g64_grouped"),
                    Int8("gemm_nax_w4a8_exact_g64_grouped_scatter"),
                ]
            } else if selected.moe_exact() {
                [
                    Int8("gemm_nax_w4a8_exact_grouped"),
                    Int8("gemm_nax_w4a8_exact_grouped_scatter"),
                ]
            } else {
                [
                    Int8("gemm_nax_w4a8_grouped"),
                    Int8("gemm_nax_w4a8_grouped_scatter"),
                ]
            });
        }
    }
    if selected.sink() {
        kernels.extend([Int8("na_int8_sink_mask"), Int8("na_int8_sink_select")]);
    }
    Ok(kernels)
}

impl MetalExecutor {
    /// Resolve lazy pipelines of the original resident aliases. The registered
    /// Qwen4 projections are affine or expanded f32; the latter's pipelines,
    /// like routed gather/fusion/combine, are already created at executor load.
    /// Optional cooperative routed kernels are checked by shared_rows_coop_ready
    /// before selection, and their grouping stages are required above.
    pub(super) fn preflight_qwen4_sink_replay(
        &self,
        selected: PrefillInt8,
        weight: &MetalLinearWeightBuffers,
    ) -> Result<()> {
        if !selected.sink() {
            return Ok(());
        }
        let MetalLinearWeightBuffers::AffineQuantized {
            packed_offset,
            scales_offset,
            biases_offset,
            out_dim,
            in_dim,
            group_size,
            bits,
            ..
        } = weight
        else {
            return Ok(());
        };
        // Loading normally has no row-exact scope. Replay does: when the NA
        // flag is unset its selected variant is b here, not the load-time None.
        // Cover short final chunks too. All lazy affine families have reached
        // their last batch variant by 32 rows (exact NA starts there).
        with_row_exact_matmuls(|| {
            for rows in 2..=super::super::na_exact::NA_EXACT_MIN_BATCH {
                for prefer_fast_affine in [false, true] {
                    use super::super::matmul_select::AffineMatmulKernel;
                    let kernel = self
                        .select_resident_affine_matmul_kernel(
                            rows,
                            *in_dim,
                            *out_dim,
                            *group_size,
                            *bits,
                            prefer_fast_affine,
                        )
                        .with_offsets(*packed_offset, *scales_offset, *biases_offset);
                    match kernel {
                        AffineMatmulKernel::QmmNaExact => {
                            let variant =
                                super::super::flags::na_exact_variant().ok_or_else(|| {
                                    InferError::Config(
                                        "sink replay selected exact NA without a variant".into(),
                                    )
                                })?;
                            self.na_exact_pipeline(&format!(
                                "na_exact_split_{variant}_gs{group_size}"
                            ))?;
                            self.na_exact_pipeline(&format!(
                                "gemm_nax_qb_exact_{variant}_u{bits}_gs{group_size}"
                            ))?;
                        }
                        AffineMatmulKernel::QmvT => {
                            // Same device/threadgroup choice as encode_affine_qmvt_buffers.
                            if rows > 15 || (*in_dim <= 8192 && *out_dim < 65536) {
                                self.qmvt_pipeline("affine_qmvt_prep_u4_gs64_f32")?;
                                self.qmvt_pipeline(&format!(
                                    "affine_qmvt_dev_u4_gs64_f32_r{rows}"
                                ))?;
                            } else {
                                let simdgroups = if *out_dim >= 65536 { 16 } else { 8 };
                                self.qmvt_pipeline(&format!(
                                    "affine_qmvt_tg_u4_gs64_f32_r{rows}_s{simdgroups}"
                                ))?;
                            }
                        }
                        AffineMatmulKernel::FastQmvU3
                        | AffineMatmulKernel::FastQmvU5
                        | AffineMatmulKernel::FastQmvU6
                            if rows >= 3
                                && qmv_rows_enabled()
                                && in_dim.is_multiple_of(512)
                                && out_dim.is_multiple_of(8) =>
                        {
                            let r = if rows <= 4 { 4 } else { 8 };
                            self.qmvt_pipeline(&format!(
                                "affine_qmv_fast_rows_u{bits}_gs64_f32_r{r}"
                            ))?;
                        }
                        // These paths only use pipelines resolved at executor load;
                        // optional NA families are selected only when available.
                        _ => {}
                    }
                }
            }
            Ok(())
        })
    }

    pub(super) fn preflight_qwen4_int8(&self, selected: PrefillInt8, target: Target) -> Result<()> {
        for requirement in required(selected, target)? {
            match requirement {
                Required::Int8(name) => {
                    self.na_int8_pipeline(name)?;
                }
                Required::Main(name) => {
                    self.qmvt_pipeline(name)?;
                }
                Required::Grouping(name) => {
                    // These are optional for the original NA fallback, but
                    // routed int8 always dispatches all four grouping stages.
                    let pipeline = match name {
                        "moe_g_fill_u32" => self.moe_g_fill_u32.as_ref(),
                        "moe_g_histogram" => self.moe_g_histogram.as_ref(),
                        "moe_g_offsets" => self.moe_g_offsets.as_ref(),
                        "moe_g_perm" => self.moe_g_perm.as_ref(),
                        _ => None,
                    };
                    if pipeline.is_none() {
                        return Err(InferError::Metal(format!(
                            "int8 prefill requires pipeline {name} at load"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_mode_preflights_its_dispatch_table() -> Result<()> {
        use PrefillInt8::*;
        use Required::{Grouping, Int8, Main};
        // Fixed dispatch inventory, independent of the mode predicate helpers.
        // Check each target separately so one family's list cannot hide a
        // missing quantizer or sink dependency in the other family's list.
        for (selected, dense, routed, g64, replacement, sink) in [
            (Off, None, None, false, false, false),
            (Moe, None, Some("approx"), false, false, false),
            (MoeExact, None, Some("exact"), false, false, false),
            (Dense, Some("approx"), None, false, false, false),
            (DenseReplace, Some("approx"), None, false, true, false),
            (All, Some("approx"), Some("approx"), false, false, false),
            (AllExact, Some("approx"), Some("exact"), false, false, false),
            (AllExactG64, Some("g64"), Some("g64"), true, false, false),
            (
                AllExactG64Keep,
                Some("g64"),
                Some("g64"),
                true,
                false,
                false,
            ),
            (AllExactG64Dx, Some("dx"), Some("g64"), true, false, false),
            (
                AllExactG64DxKeep,
                Some("dx"),
                Some("g64"),
                true,
                false,
                false,
            ),
            (
                AllExactG64DxKeepSink,
                Some("dx"),
                Some("g64"),
                true,
                false,
                true,
            ),
        ] {
            for (gs, k, exact_kernel) in [
                (64, 64, "gemm_nax_w8a8_exact_g64_gs64_bk64"),
                (64, 128, "gemm_nax_w8a8_exact_g64_gs64_bk128"),
                (128, 128, "gemm_nax_w8a8_exact_g64_gs128_bk128"),
            ] {
                for (target, family) in [
                    (Target::Dense { group_size: gs, k }, dense),
                    (Target::Routed, routed),
                ] {
                    let mut expected = BTreeSet::new();
                    if let Some(family) = family {
                        expected.insert(Int8(if g64 {
                            "na_int8_quant_rows_gs64"
                        } else {
                            "na_int8_quant_rows"
                        }));
                        match target {
                            Target::Dense { .. } => {
                                expected.insert(Int8(match family {
                                    "dx" => exact_kernel,
                                    "g64" => "gemm_nax_w8a8_g64",
                                    _ => "gemm_nax_w8a8",
                                }));
                                if replacement {
                                    expected.insert(Main("qmv_w8a16_f32"));
                                }
                            }
                            Target::Routed => {
                                expected.extend([
                                    Grouping("moe_g_fill_u32"),
                                    Grouping("moe_g_histogram"),
                                    Grouping("moe_g_offsets"),
                                    Grouping("moe_g_perm"),
                                    Main("swiglu_routed_f32"),
                                ]);
                                expected.extend(match family {
                                    "g64" => [
                                        Int8("gemm_nax_w4a8_exact_g64_grouped"),
                                        Int8("gemm_nax_w4a8_exact_g64_grouped_scatter"),
                                    ],
                                    "exact" => [
                                        Int8("gemm_nax_w4a8_exact_grouped"),
                                        Int8("gemm_nax_w4a8_exact_grouped_scatter"),
                                    ],
                                    _ => [
                                        Int8("gemm_nax_w4a8_grouped"),
                                        Int8("gemm_nax_w4a8_grouped_scatter"),
                                    ],
                                });
                            }
                        }
                        if sink {
                            expected
                                .extend([Int8("na_int8_sink_mask"), Int8("na_int8_sink_select")]);
                        }
                    }
                    assert_eq!(
                        required(selected, target)?
                            .into_iter()
                            .collect::<BTreeSet<_>>(),
                        expected,
                        "{selected:?}, gs={gs}, K={k}"
                    );
                }
            }
        }
        // Off must not even validate an int8-only layout.
        assert!(required(
            Off,
            Target::Dense {
                group_size: 0,
                k: 0
            }
        )?
        .is_empty());
        Ok(())
    }
}
