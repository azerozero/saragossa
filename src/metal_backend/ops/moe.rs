//! Routed expert plans. ReLU² products consume router order, while the
//! affine SwiGLU decode also owns selection. Routes stay on the GPU.

pub(in crate::metal_backend) mod qwen;

pub(crate) mod decode;
#[cfg(test)]
pub(in crate::metal_backend) mod oracle;

use crate::metal_backend::byte_helpers::{checked_u32, set_u32_bytes};
use crate::metal_backend::dimensions::checked_len;
use crate::metal_backend::dispatch_row_groups;
use crate::metal_backend::MOE_COOP_TILE_M;
use crate::{InferError, Result};
use metal::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertDispatch {
    Direct,
    Parts,
    GroupedSeq,
    GroupedSimd,
    GroupedNax,
}

impl ExpertDispatch {
    pub(crate) fn grouped(self) -> bool {
        matches!(
            self,
            Self::GroupedSeq | Self::GroupedSimd | Self::GroupedNax
        )
    }
}

/// The pipeline capability is resolved by the model before planning. The two
/// products swap their input and output widths, so both widths constrain NAX.
pub(crate) struct ExpertPolicy {
    pub(crate) bf16: bool,
    pub(crate) nax: bool,
    pub(crate) simd: bool,
    pub(crate) reorganize: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct ExpertShape {
    rows: usize,
    experts: usize,
    slots: usize,
    top_k: usize,
    latent: usize,
    inter: usize,
}

impl ExpertShape {
    pub(crate) fn new(rows: usize, [experts, top_k, latent, inter]: [usize; 4]) -> Result<Self> {
        if [rows, experts, top_k, latent, inter].contains(&0) || top_k > experts {
            return Err(InferError::Shape("invalid expert dimensions".into()));
        }
        let slots = checked_len(rows, top_k, "expert slots")?;
        checked_u32(slots, "expert slots")?;
        // NOTE: Each preceding row adds a margin after its top-k weights.
        // The folded and ordered sums index the last weight with a uint.
        checked_u32((slots - 1) + (rows - 1), "expert weight index")?;
        checked_u32(experts, "expert count")?;
        checked_u32(latent, "expert input")?;
        checked_u32(inter, "expert output")?;
        Ok(Self {
            rows,
            experts,
            slots,
            top_k,
            latent,
            inter,
        })
    }

    /// Each expert wastes at most one partial tile, and a live tile always
    /// contains at least one slot.
    pub(crate) fn max_tiles(self) -> usize {
        self.slots
            .min((self.slots + self.experts * (MOE_COOP_TILE_M - 1)) / MOE_COOP_TILE_M)
    }

    pub(crate) fn select(self, policy: ExpertPolicy) -> ExpertDispatch {
        #[cfg(test)]
        super::shadow::visit("moe_plan");
        let batched = self.rows > 1;
        if batched
            && policy.bf16
            && policy.nax
            && [self.latent, self.inter]
                .into_iter()
                .all(|n| n.is_multiple_of(32) && n <= u32::MAX as usize / self.slots)
        {
            return ExpertDispatch::GroupedNax;
        }
        if policy.simd {
            return if batched && self.latent <= 512 && self.inter <= 1024 {
                ExpertDispatch::GroupedSimd
            } else {
                ExpertDispatch::Direct
            };
        }
        if !policy.reorganize {
            ExpertDispatch::Direct
        } else if !batched {
            ExpertDispatch::Parts
        } else if policy.bf16 && self.slots < 8 * self.experts {
            ExpertDispatch::Direct
        } else {
            ExpertDispatch::GroupedSeq
        }
    }
}

/// The slot map is either the router's IDs or a device-computed permutation.
pub(crate) enum SlotMap<'a> {
    Ids(&'a BufferRef),
    Grouped {
        index: &'a BufferRef,
        slots: &'a BufferRef,
    },
}

pub(crate) struct Product<'a> {
    pub(crate) path: ExpertDispatch,
    pub(crate) gather: bool,
    pub(crate) simd: bool,
    pub(crate) slots: SlotMap<'a>,
    pub(crate) affine: Option<[&'a BufferRef; 2]>,
}

pub(crate) enum Combination<'a> {
    /// Direct output performs the weighted sum in the product itself.
    Folded {
        weights: &'a BufferRef,
        ids: &'a BufferRef,
        simd: bool,
    },
    /// Scatter has already restored slot order. Do not sort the sums again.
    Ordered,
}

impl ExpertShape {
    /// Match each shader's uint guards. Sequential and SIMD grouping use
    /// ulong offsets for H and partials, even when those exceed 2^32 words.
    pub(crate) fn validate_dispatch(self, path: ExpertDispatch) -> Result<()> {
        use ExpertDispatch::{Direct, GroupedNax, Parts};
        let check =
            |rows, width, label| checked_u32(checked_len(rows, width, label)?, label).map(|_| ());
        check(self.rows, self.latent, "expert sum")?;
        if matches!(path, Direct | Parts | GroupedNax) {
            check(self.slots, self.inter, "expert H")?;
        }
        if matches!(path, Parts | GroupedNax) {
            check(self.slots, self.latent, "expert partials")?;
        }
        Ok(())
    }

    pub(crate) fn product_dims(self, path: ExpertDispatch, gather: bool) -> [u32; 4] {
        let mut dims = [self.latent, self.inter, self.top_k, self.rows];
        if matches!(
            path,
            ExpertDispatch::GroupedNax | ExpertDispatch::GroupedSeq
        ) {
            dims[3] = 0;
            if !gather {
                dims.swap(0, 1);
            }
        }
        dims.map(|n| n as u32)
    }

    pub(crate) fn product(
        self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        [x, weight, y]: [&BufferRef; 3],
        product: Product<'_>,
    ) -> Result<()> {
        use ExpertDispatch::{Direct, GroupedNax, GroupedSeq, GroupedSimd, Parts};
        let path = product.path;
        let n = if product.gather {
            self.inter
        } else {
            self.latent
        };
        let (groups, threads) = match path {
            GroupedNax => ((n / 32, self.max_tiles()), 32),
            GroupedSeq => ((self.experts, n.div_ceil(128)), 128),
            GroupedSimd => ((self.experts, n.div_ceil(8)), 256),
            Direct | Parts => {
                let lanes = if product.gather && product.simd {
                    8
                } else {
                    256
                };
                let outputs = checked_len(self.slots, n, "expert product")?;
                ((outputs.div_ceil(lanes), 1), 256)
            }
        };
        if product.affine.is_some() && !matches!(path, Parts | GroupedSeq) {
            return Err(InferError::Shape("packed expert kernel mismatch".into()));
        }
        #[cfg(test)]
        super::shadow::visit("moe_products");
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(x), 0);
        encoder.set_buffer(1, Some(weight), 0);
        let at = match product.slots {
            SlotMap::Ids(ids) => {
                encoder.set_buffer(2, Some(ids), 0);
                3
            }
            SlotMap::Grouped { index, slots } => {
                encoder.set_buffer(2, Some(index), 0);
                encoder.set_buffer(3, Some(slots), 0);
                4
            }
        };
        encoder.set_buffer(at, Some(y), 0);
        set_u32_bytes(
            encoder,
            at + 1,
            &self.product_dims(path, product.gather),
            "expert product",
        )?;
        if let Some([scales, biases]) = product.affine {
            encoder.set_buffer(at + 2, Some(scales), 0);
            encoder.set_buffer(at + 3, Some(biases), 0);
        }
        dispatch_row_groups(encoder, groups, threads);
        Ok(())
    }

    pub(crate) fn combine(
        self,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        [input, scores, output]: [&BufferRef; 3],
        mode: Combination<'_>,
    ) -> Result<()> {
        let outputs = checked_len(self.rows, self.latent, "expert sum")?;
        #[cfg(test)]
        super::shadow::visit("moe_combine");
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(input), 0);
        let (at, lanes) = match mode {
            Combination::Folded { weights, ids, simd } => {
                encoder.set_buffer(1, Some(weights), 0);
                encoder.set_buffer(2, Some(ids), 0);
                (3, if simd { 8 } else { 256 })
            }
            Combination::Ordered => (1, 256),
        };
        encoder.set_buffer(at, Some(scores), 0);
        encoder.set_buffer(at + 1, Some(output), 0);
        set_u32_bytes(
            encoder,
            at + 2,
            &self.product_dims(ExpertDispatch::Direct, false),
            "expert sum",
        )?;
        dispatch_row_groups(encoder, (outputs.div_ceil(lanes), 1), 256);
        Ok(())
    }
}

#[test]
fn expert_shapes_reject_empty_and_overflowing_slots() {
    for dims in [[8, 0, 64, 64], [8, 9, 64, 64], [8, 2, 0, 64]] {
        assert!(ExpertShape::new(1, dims).is_err());
    }
    for rows in [0, usize::MAX, u32::MAX as usize] {
        assert!(ExpertShape::new(rows, [8, 2, 64, 64]).is_err());
    }
}

#[test]
fn expert_dispatch_checks_only_shader_uint_spans() -> Result<()> {
    use ExpertDispatch::{Direct, GroupedNax, GroupedSeq, GroupedSimd, Parts};
    let shape = |latent, inter| ExpertShape::new(1024, [64, 64, latent, inter]);
    let h = shape(16, 65536)?;
    let partial = shape(65536, 16)?;
    for path in [Direct, Parts, GroupedNax] {
        shape(65535, 65535)?.validate_dispatch(path)?;
        assert!(h.validate_dispatch(path).is_err());
    }
    for path in [Parts, GroupedNax] {
        assert!(partial.validate_dispatch(path).is_err());
    }
    partial.validate_dispatch(Direct)?;
    for path in [GroupedSeq, GroupedSimd] {
        h.validate_dispatch(path)?;
        partial.validate_dispatch(path)?;
        assert!(shape(1 << 22, 16)?.validate_dispatch(path).is_err());
    }
    let limit = u32::MAX as usize;
    let rows = limit / 2 + 1;
    ExpertShape::new(rows, [1, 1, 1, 1])?.validate_dispatch(Direct)?;
    assert!(ExpertShape::new(rows + 1, [1, 1, 1, 1]).is_err());
    ExpertShape::new(1, [1, 1, limit, limit])?.validate_dispatch(Parts)?;
    Ok(())
}
