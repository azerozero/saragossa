//! In-place recurrences over checked state. History and capture policies
//! remain with the model.

pub(in crate::metal_backend) mod qwen;

mod delta;
pub(in crate::metal_backend) use delta::{use_sequence, DeltaScan};

use crate::metal_backend::byte_helpers::{checked_u32, set_u32_bytes};
use crate::metal_backend::{dispatch_row_groups, StatefulScan};
use crate::{InferError, Result};
use metal::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState};

pub(crate) struct MimoScan {
    pub(crate) end: usize,
    pub(crate) previous: usize,
    pub(crate) last: usize,
    dims: [u32; 4],
    chunk: [u32; 4],
}

impl MimoScan {
    pub(crate) fn new(
        position: usize,
        steps: u32,
        [heads, values, keys, rank, stride]: [usize; 5],
    ) -> Result<Self> {
        if steps == 0 || [heads, values, keys, rank, stride].contains(&0) {
            return Err(InferError::Shape("empty MIMO scan".into()));
        }
        let end = position
            .checked_add(steps as usize)
            .ok_or_else(|| InferError::Shape("MIMO position overflow".into()))?;
        Ok(Self {
            end,
            // NOTE: At position zero the kernel ignores the previous slot.
            previous: 1 - position % 2,
            last: (end - 1) % 2,
            dims: [
                checked_u32(values, "MIMO values")?,
                checked_u32(keys, "MIMO keys")?,
                checked_u32(rank, "MIMO rank")?,
                u32::from(position != 0),
            ],
            chunk: [
                steps,
                checked_u32(stride, "MIMO stride")?,
                checked_u32(heads, "MIMO heads")?,
                0,
            ],
        })
    }

    pub(crate) fn encode(
        &self,
        scan: &StatefulScan<'_>,
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        grid: [usize; 2],
        inputs: [&BufferRef; 11],
    ) -> Result<()> {
        #[cfg(test)]
        super::shadow::visit("scan");
        encoder.set_compute_pipeline_state(pipeline);
        for (index, input) in inputs.into_iter().enumerate() {
            encoder.set_buffer(index as u64, Some(input), 0);
        }
        scan.bind_in_place(encoder, [11, 11], 12);
        set_u32_bytes(encoder, 13, &self.dims, "MIMO dimensions")?;
        set_u32_bytes(encoder, 14, &self.chunk, "MIMO rows")?;
        dispatch_row_groups(encoder, (grid[0], self.chunk[2] as usize), grid[1]);
        Ok(())
    }
}

#[test]
fn mimo_chunk_parity_and_history_are_composable() -> Result<()> {
    let shape = [48, 64, 128, 4, 7344];
    for start in [0, 1, 2, 255, 1024, 2047] {
        for a in [1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025] {
            let first = MimoScan::new(start, a, shape)?;
            let second = MimoScan::new(first.end, 3, shape)?;
            let whole = MimoScan::new(start, a + 3, shape)?;
            assert_eq!(first.dims, [64, 128, 4, u32::from(start > 0)]);
            assert_eq!(first.chunk, [a, 7344, 48, 0]);
            assert_eq!(first.last, second.previous);
            assert_eq!((second.end, second.last), (whole.end, whole.last));
        }
    }
    assert!(MimoScan::new(0, 0, shape).is_err());
    assert!(MimoScan::new(usize::MAX, 1, shape).is_err());
    Ok(())
}
