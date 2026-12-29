//! MLX variant of Qwen4-MoE. The n-gram ids address the concatenation of
//! the shards, ordered by numeric index. Only the packed words, scales and
//! biases of the requested rows leave the file.

mod staging;
#[cfg(all(test, feature = "devtools"))]
mod staging_tests;

use super::{
    affine, cfg_err, usize_of, AffineLayout, Expect, NgramStorage, NgramTable, Qwen4ExpCheckpoint,
    Qwen4ExpConfig, ShardTensorEntry, MAX_DIM, TRUNK,
};
use crate::{InferError, Result};
use safetensors::Dtype;
use std::collections::HashMap;
use std::ops::Range;

/// Relative to the shard's data section. A triplet can span multiple files.
struct RowSource {
    shard: usize,
    bytes: Range<usize>,
    stride: usize,
}

struct Fragment {
    base: String,
    start: u64,
    end: u64,
    bits: usize,
    group_size: usize,
    sources: [RowSource; 3],
}

pub(super) struct AffineNgrams {
    parts: Vec<Fragment>,
    padding: u64,
}

impl AffineNgrams {
    pub(super) fn table(
        config: &Qwen4ExpConfig,
        text: &serde_json::Value,
        index: &HashMap<String, (usize, ShardTensorEntry)>,
        layout: &AffineLayout,
    ) -> Result<NgramTable> {
        let count = usize_of(text, "split_ngram_parts")?;
        let padding = usize_of(text, "make_ngram_vocab_size_divisible_by")? as u64;
        if count == 0 || count > index.len() / 3 || !(1..=MAX_DIM as u64).contains(&padding) {
            return Err(cfg_err("invalid shard count or n-gram alignment"));
        }
        let prefix = format!(
            "{TRUNK}layers.{}.ple.ple_embedding.ngram_embedding.shards",
            config.ple_layer
        );
        let width = config.ple_dim / config.ngram_heads();
        let mut parts = Vec::with_capacity(count);
        let mut total = 0u64;
        for i in 0..count {
            let base = format!("{prefix}.{i}");
            let entry = index
                .get(&format!("{base}.weight"))
                .ok_or_else(|| cfg_err(format!("{base}: n-gram fragment missing")))?;
            let [rows, _] = entry.1.shape.as_slice() else {
                return Err(cfg_err(format!("{base}: matrix expected")));
            };
            let end = total
                .checked_add(*rows as u64)
                .filter(|end| *end > total)
                .ok_or_else(|| cfg_err(format!("{base}: invalid row count")))?;
            // The inventory checks these strides against each tensor's shape
            // and dtype before the checkpoint can serve reads.
            let (bits, group_size) = layout.quantization_of(&base);
            let source = |(shard, tensor): &(usize, ShardTensorEntry), stride| {
                let [start, end] = tensor.data_offsets;
                RowSource {
                    shard: *shard,
                    bytes: start..end,
                    stride,
                }
            };
            let params = |suffix: &str| {
                let name = format!("{base}.{suffix}");
                index
                    .get(&name)
                    .map(|entry| source(entry, width / group_size * 2))
                    .ok_or(InferError::MissingWeight(name))
            };
            let sources = [
                source(entry, width * bits / 8),
                params("scales")?,
                params("biases")?,
            ];
            parts.push(Fragment {
                base,
                start: total,
                end,
                bits,
                group_size,
                sources,
            });
            total = end;
        }
        // MLX even_shard_sizes puts one extra row in each of the first shards
        // until the remainder of the division is used up.
        for (i, part) in parts.iter().enumerate() {
            if part.end - part.start
                != total / count as u64 + u64::from((i as u64) < total % count as u64)
            {
                return Err(cfg_err(format!("{}: inconsistent n-gram split", part.base)));
            }
        }
        Ok(NgramTable {
            storage: NgramStorage::Affine(Self { parts, padding }),
            rows: total,
            width,
            scale: 1.0,
        })
    }

    pub(super) fn validate_padding(&self, vocabulary: u64, rows: u64) -> Result<()> {
        if vocabulary.next_multiple_of(self.padding) != rows {
            return Err(cfg_err(
                "MLX n-gram table incompatible with the aligned vocabulary",
            ));
        }
        Ok(())
    }

    pub(super) fn extend_inventory(&self, expected: &mut Vec<(String, Expect)>, width: usize) {
        expected.extend(
            self.parts
                .iter()
                .map(|p| (p.base.clone(), affine((p.end - p.start) as usize, width))),
        );
    }

    /// Base names of the fragments, in table order.
    #[cfg(test)]
    pub(super) fn bases(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().map(|p| p.base.as_str())
    }

    pub(super) fn ranges(&self) -> impl Iterator<Item = (usize, Range<usize>)> + '_ {
        self.parts
            .iter()
            .flat_map(|part| part.sources.iter())
            .map(|source| (source.shard, source.bytes.clone()))
    }

    fn locate(&self, id: u64) -> Result<&Fragment> {
        self.parts
            .get(self.parts.partition_point(|p| p.end <= id))
            .ok_or_else(|| InferError::Shape(format!("n-gram row {id} outside the table")))
    }
}

/// Matrices that the reference model and the resident path consume as f32.
pub(super) fn expanded_projection(base: &str) -> bool {
    [
        "block_inject_weight",
        "mlp.gate",
        "mlp.shared_expert_gate",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
    ]
    .iter()
    .any(|suffix| base.ends_with(suffix))
}

/// MLX depthwise convolutions have axes [channel, kernel, 1]. Their
/// contiguous storage is identical to [channel, 1, kernel]. Some small
/// projections, dense in our Flash-Next conversion, are affine here.
pub(super) fn adapt_inventory(
    expected: &mut [(String, Expect)],
    index: &HashMap<String, (usize, ShardTensorEntry)>,
) -> Result<()> {
    for (name, role) in expected {
        // Qwen4 BF16 exports keep the fused QSA routing projection dense.
        // Existing MLX checkpoints still supply its affine triplet.
        if let Expect::Affine {
            rows,
            cols,
            stack: None,
        } = role
        {
            if name.ends_with(".indexer.index_qk_proj")
                && index
                    .get(&format!("{name}.weight"))
                    .is_some_and(|(_, e)| e.dtype == Dtype::BF16)
            {
                *role = Expect::Float(vec![*rows, *cols]);
                name.push_str(".weight");
            }
            continue;
        }
        let Expect::Float(shape) = role else { continue };
        if let [_, one, kernel] = shape.as_mut_slice() {
            if name.ends_with("conv1d.weight") {
                std::mem::swap(one, kernel);
            }
        }
        if index.get(name).is_some_and(|(_, e)| e.dtype == Dtype::U32) {
            let [rows, cols] = shape.as_slice() else {
                return Err(cfg_err(format!("{name}: only matrices can be affine")));
            };
            let base = name
                .strip_suffix(".weight")
                .ok_or_else(|| cfg_err(format!("{name}: affine suffix missing")))?;
            if !expanded_projection(base) {
                return Err(cfg_err(format!("{name}: unexpected affine projection")));
            }
            *role = affine(*rows, *cols);
            name.truncate(base.len());
        }
    }
    Ok(())
}

impl Qwen4ExpCheckpoint {
    /// Keep existing affine indexers packed on the resident path.
    #[cfg(gpu_metal)]
    pub(crate) fn is_affine(&self, base: &str) -> Result<bool> {
        Ok(self.entry(&format!("{base}.weight"))?.1.dtype == Dtype::U32)
    }

    pub(crate) fn has_affine_ngrams(&self) -> bool {
        matches!(self.ngram.storage, NgramStorage::Affine(_))
    }
}
