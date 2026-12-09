//! N-gram table: compact FP8 copy and verification of the hashing parameters.
//!
//! The 128 shards `[2 500 012, 160]` are concatenated in numeric order into
//! a single file: it forms exactly the `[320 001 536, 160]` table in
//! E4M3FN, with row `r` at offset `r × 160`. The value is
//! `f32(e4m3) × weight_scale` with a single **per-tensor** scale.

use std::fs::File;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::plan::{hex, io_err, Source, TensorRef, IO_CHUNK};
use crate::safetensor::pwrite_all;
use crate::{InferError, Result};

pub(crate) use crate::qwen4_exp::ngram::{head_vocab_sizes, layer_multipliers, NGRAM_SEED};

/// Verified hashing parameters, published in `meta.json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct HashParams {
    pub(crate) seed: u64,
    pub(crate) ngram_size: usize,
    pub(crate) heads: usize,
    pub(crate) layer_multipliers: Vec<i64>,
    pub(crate) head_vocab_sizes: Vec<i64>,
    pub(crate) head_offsets: Vec<i64>,
    pub(crate) total_vocab: u64,
    pub(crate) padded_rows: u64,
}

/// Structural parameters of the text config that matter for hashing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NgramConfig {
    pub(crate) vocab_size: u64,
    pub(crate) ngram_size: usize,
    pub(crate) heads_per_ngram: usize,
    pub(crate) vocab_base: u64,
    pub(crate) divisible_by: u64,
}

fn i64_values(bytes: &[u8], name: &str) -> Result<Vec<i64>> {
    let chunks = bytes.chunks_exact(8);
    if !chunks.remainder().is_empty() {
        return Err(InferError::Shape(format!("{name}: misaligned I64")));
    }
    Ok(chunks
        .map(|chunk| {
            let mut raw = [0_u8; 8];
            raw.copy_from_slice(chunk);
            i64::from_le_bytes(raw)
        })
        .collect())
}

/// Recomputes the hashing parameters and compares them with the checkpoint buffers.
///
/// # Errors
///
/// Returns an error if a buffer differs from the recomputation (seed, primes,
/// offsets) or if the table does not have exactly `padded_rows` rows.
pub(crate) fn verify_hash_params(
    config: NgramConfig,
    multipliers: &[u8],
    vocab_sizes: &[u8],
    offsets: &[u8],
    table_rows: u64,
) -> Result<HashParams> {
    let heads = (config.ngram_size - 1) * config.heads_per_ngram;
    let expected_mult = layer_multipliers(config.vocab_size, config.ngram_size, 0, NGRAM_SEED);
    let stored_mult = i64_values(multipliers, "layer_multipliers")?;
    if stored_mult != expected_mult {
        return Err(InferError::Config(format!(
            "n-gram multipliers {stored_mult:?} ≠ recomputed from seed {NGRAM_SEED} {expected_mult:?}"
        )));
    }
    let expected_sizes = head_vocab_sizes(config.vocab_base, heads);
    let stored_sizes = i64_values(vocab_sizes, "ngram_heads_vocab_sizes")?;
    if stored_sizes != expected_sizes {
        return Err(InferError::Config(format!(
            "n-gram head sizes {stored_sizes:?} ≠ recomputed {expected_sizes:?}"
        )));
    }
    let mut expected_offsets = Vec::with_capacity(heads);
    let mut total = 0_i64;
    for size in &expected_sizes {
        expected_offsets.push(total);
        total += size;
    }
    let stored_offsets = i64_values(offsets, "ngram_heads_offsets")?;
    if stored_offsets != expected_offsets {
        return Err(InferError::Config(format!(
            "n-gram head offsets {stored_offsets:?} ≠ recomputed {expected_offsets:?}"
        )));
    }
    let total = total as u64;
    let padded = total.div_ceil(config.divisible_by) * config.divisible_by;
    if padded != table_rows {
        return Err(InferError::Config(format!(
            "n-gram table: {table_rows} rows, {padded} expected ({total} rounded up to {})",
            config.divisible_by
        )));
    }
    Ok(HashParams {
        seed: NGRAM_SEED,
        ngram_size: config.ngram_size,
        heads,
        layer_multipliers: stored_mult,
        head_vocab_sizes: stored_sizes,
        head_offsets: stored_offsets,
        total_vocab: total,
        padded_rows: padded,
    })
}

/// Copied segment: one source shard `shard_P`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct SegmentRecord {
    pub(crate) part: usize,
    pub(crate) source: String,
    /// Physical offset in `ngram_e4m3.bin` (distinct from `ngram_heads_offsets`,
    /// which describes the logical row space).
    pub(crate) offset: u64,
    pub(crate) len: u64,
    pub(crate) rows: usize,
    pub(crate) sha256: String,
}

/// Copies shard `tensor` to `offset` in `file`, rejecting any NaN byte.
///
/// # Errors
///
/// Returns a read or write error, or an error if the shard contains a
/// `0x7f`/`0xff` byte (E4M3FN NaN).
pub(crate) fn copy_segment(
    source: &Source,
    tensor: &TensorRef,
    part: usize,
    file: &File,
    path: &Path,
    offset: u64,
) -> Result<SegmentRecord> {
    let mut sha = Sha256::new();
    let mut start = 0;
    while start < tensor.len {
        let len = IO_CHUNK.min(tensor.len - start);
        let bytes = source.read(tensor, start, len)?;
        let nan = bytes.iter().filter(|byte| **byte & 0x7f == 0x7f).count();
        if nan != 0 {
            return Err(InferError::Config(format!(
                "{}: {nan} E4M3 NaN bytes in [{start}, {})",
                tensor.name,
                start + len
            )));
        }
        pwrite_all(file, &bytes, offset + start as u64).map_err(|source| io_err(path, source))?;
        sha.update(&bytes);
        start += len;
    }
    Ok(SegmentRecord {
        part,
        source: tensor.name.clone(),
        offset,
        len: tensor.len as u64,
        rows: tensor.shape[0],
        sha256: hex(sha.finalize()),
    })
}
