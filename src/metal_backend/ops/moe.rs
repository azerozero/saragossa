//! Routed ReLU² expert plans. The router owns selection and rank order.
//! Grouping never reads indices back to the CPU.

use crate::metal_backend::byte_helpers::checked_u32;
use crate::metal_backend::dimensions::checked_len;
use crate::metal_backend::MOE_COOP_TILE_M;
use crate::{InferError, Result};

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
        checked_u32(experts, "expert count")?;
        checked_u32(latent, "expert input")?;
        checked_u32(inter, "expert output")?;
        Ok(Self {
            rows,
            experts,
            slots,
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

#[test]
fn expert_shapes_reject_empty_and_overflowing_slots() {
    for dims in [[8, 0, 64, 64], [8, 9, 64, 64], [8, 2, 0, 64]] {
        assert!(ExpertShape::new(1, dims).is_err());
    }
    for rows in [0, usize::MAX, u32::MAX as usize] {
        assert!(ExpertShape::new(rows, [8, 2, 64, 64]).is_err());
    }
}
