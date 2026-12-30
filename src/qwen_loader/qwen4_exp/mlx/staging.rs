//! Host PLE gather shared by prefill, decode and the CPU reference.

use super::{cfg_err, Fragment, NgramStorage, Qwen4ExpCheckpoint, RowSource};
use crate::quantization::bf16_round;
use crate::safetensor::pread_exact;
use crate::{InferError, Result};
use rayon::prelude::*;

type Request<'a> = (u64, &'a mut [f32]);
type FragmentBatch<'a, 'b> = (&'a Fragment, &'a mut [Request<'b>]);

impl Qwen4ExpCheckpoint {
    /// Assign destinations before sorting so neither shard order nor work
    /// stealing can change token/head order. Small decode batches stay local.
    pub(crate) fn affine_ngram_rows_into(&self, ids: &[u64], out: &mut [f32]) -> Result<()> {
        let NgramStorage::Affine(table) = &self.ngram.storage else {
            return Err(cfg_err("affine n-gram table expected"));
        };
        let width = self.ngram.width;
        if ids.len().checked_mul(width) != Some(out.len()) {
            return Err(InferError::Shape(format!(
                "n-gram rows: {} values for {} rows of {width}",
                out.len(),
                ids.len()
            )));
        }
        #[cfg(test)]
        let mut gather = crate::chrome_trace::warm::Phase::new("affine PLE", "sort and group rows");
        let mut jobs: Vec<_> = ids
            .iter()
            .copied()
            .zip(out.chunks_exact_mut(width))
            .collect();
        jobs.sort_unstable_by_key(|job| job.0);
        let mut fragments = Vec::new();
        let mut remaining = jobs.as_mut_slice();
        while let Some(&(id, _)) = remaining.first() {
            let part = table.locate(id)?;
            let n = remaining.partition_point(|job| job.0 < part.end);
            let (batch, rest) = remaining.split_at_mut(n);
            fragments.push((part, batch));
            remaining = rest;
        }
        #[cfg(test)]
        gather.next("shard reads and dequantization");
        if ids.len() <= self.config.ngram_heads() {
            return self.gather_shard(&mut fragments);
        }
        // Concurrent preads on one file contend on macOS. Schedule one
        // reader per packed-weight file, even for interleaved fragments.
        fragments.sort_unstable_by_key(|(part, _)| part.sources[0].shard);
        fragments
            .par_chunk_by_mut(|(a, _), (b, _)| a.sources[0].shard == b.sources[0].shard)
            .try_for_each(|shard| self.gather_shard(shard))
    }

    /// Parallel batches use one task per packed-weight file. Each task
    /// decodes its shard serially, reusing scratch across fragments.
    fn gather_shard(&self, fragments: &mut [FragmentBatch<'_, '_>]) -> Result<()> {
        let mut scratch = Default::default();
        for (part, batch) in fragments {
            // Read each tensor once per contiguous run. Bound scratch to
            // 256 distinct rows without splitting duplicates across reads.
            for run in batch.chunk_by_mut(|a, b| b.0 - a.0 <= 1 && a.0 / 256 == b.0 / 256) {
                part.gather(self, run, &mut scratch)?;
            }
        }
        Ok(())
    }
}

impl RowSource {
    fn read(
        &self,
        ckpt: &Qwen4ExpCheckpoint,
        row: usize,
        count: usize,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        // index_shard validated the physical range, and the run stays
        // inside this fragment's validated row count.
        let header = &ckpt.shards[self.shard];
        let offset = header.data_start + (self.bytes.start + row * self.stride) as u64;
        buf.resize(count * self.stride, 0);
        pread_exact(&ckpt.files[self.shard], buf, offset)
            .map_err(|e| super::super::io(&header.path, e))
    }
}

impl Fragment {
    fn gather(
        &self,
        ckpt: &Qwen4ExpCheckpoint,
        run: &mut [Request<'_>],
        scratch: &mut [Vec<u8>; 3],
    ) -> Result<()> {
        let first = run[0].0;
        let row = (first - self.start) as usize;
        let count = (run[run.len() - 1].0 - first) as usize + 1;
        for (source, buf) in self.sources.iter().zip(scratch.iter_mut()) {
            source.read(ckpt, row, count, buf)?;
        }
        for (i, copies) in run.chunk_by_mut(|a, b| a.0 == b.0).enumerate() {
            let inputs = std::array::from_fn(|j| {
                let stride = self.sources[j].stride;
                &scratch[j][i * stride..(i + 1) * stride]
            });
            let [(_, dst), repeats @ ..] = copies else {
                return Err(cfg_err("empty affine n-gram run"));
            };
            decode_row(inputs, self.bits, self.group_size, ckpt.ngram.scale, dst);
            for (_, other) in repeats {
                other.copy_from_slice(dst);
            }
        }
        Ok(())
    }
}

pub(super) fn decode_row(
    [packed, scales, biases]: [&[u8]; 3],
    bits: usize,
    group_size: usize,
    weight_scale: f32,
    out: &mut [f32],
) {
    let bf16 =
        |bytes: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16);
    let mask = (1_u16 << bits) - 1;
    for (group, dst) in out.chunks_exact_mut(group_size).enumerate() {
        let scale = bf16(&scales[2 * group..]);
        let bias = bf16(&biases[2 * group..]);
        for (lane, value) in dst.iter_mut().enumerate() {
            // MLX packs low bits first. A 2..=8-bit code spans at most
            // two bytes, including across u32 and group boundaries.
            let bit = (group * group_size + lane) * bits;
            let byte = bit / 8;
            let pair =
                u16::from_le_bytes([packed[byte], packed.get(byte + 1).copied().unwrap_or(0)]);
            let q = ((pair >> (bit % 8)) & mask) as f32;
            // Match affine_rows, then MLX's two separate BF16 roundings.
            *value = bf16_round(bf16_round(q * scale + bias) * weight_scale);
        }
    }
}
