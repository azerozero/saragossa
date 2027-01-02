pub(crate) mod oracle;

use super::matmul_select::AffineMatmulKernel;
use super::*;

include!("tests/util.rs");
include!("tests/buffers_core.rs");
include!("tests/gdn_weight_storage.rs");
include!("tests/affine_offsets.rs");
mod dense_bf16;
mod dn_prefill;
#[cfg(feature = "devtools")]
pub(crate) mod dn_tiles;
#[cfg(feature = "devtools")]
mod long_prefill_bench;
mod micro;
mod moe_decode_fast;
mod moe_segments;
mod no_cast;
mod qwen_ops;

#[cfg(feature = "tts")]
pub(crate) fn audio_u6(
    ex: &MetalExecutor,
    rows: usize,
    offset: usize,
) -> Result<MetalLinearWeightBuffers> {
    let source = test_affine_varied_u6(rows, 512)?;
    let view = offset_weight(ex, &source, [offset, offset * 2, offset * 3], 0x7fff)?;
    ex.resolve_linear_weight_buffers(&LinearWeight::AffineQuantized(view), "audio_u6")
}

mod sibling_arithmetic;

pub(crate) fn folded_weights(ex: &MetalExecutor) -> Result<MetalMoeSharedWeights> {
    moe_segments::with_shared_u8(ex, moe_segments::weights(ex)?)
}

include!("tests/na_gemm_delta.rs");
mod na_gemm_u8;
mod na_gemm_u8_fast;
include!("tests/small_m_qmm.rs");
include!("tests/na_exact.rs");
include!("tests/coop_moe.rs");
include!("tests/moe_slot_order.rs");
include!("tests/quant_qmv_sampling.rs");
include!("tests/softcap_sampling.rs");
include!("tests/sampler_scan.rs");
include!("tests/qmv_u5.rs");
include!("tests/qmm_u56.rs");
include!("tests/tts_rows_cost.rs");
include!("tests/qmv_bandwidth.rs");
include!("tests/qmv_bits_probe.rs");
include!("tests/qmv_align64.rs");
include!("tests/moe_duo.rs");
include!("tests/linear_attention.rs");
include!("tests/attention.rs");
include!("tests/attention_generic.rs");
mod attention_online;
include!("tests/mtp_seed.rs");
include!("tests/verify_tree.rs");
include!("tests/moe_verify_rows.rs");
include!("tests/rows_exact.rs");
include!("tests/flash_next.rs");

include!("tests/moe_prefill_variants.rs");
include!("tests/gated_delta_variants.rs");
include!("tests/kernel_safety.rs");
