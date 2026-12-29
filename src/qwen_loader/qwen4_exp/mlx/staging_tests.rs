//! CPU oracle and timing for the affine PLE upload, without a Metal device.

use super::super::mlx_tests::{fixture, fixture_with_shards};
use super::{cfg_err, NgramStorage, Qwen4ExpCheckpoint};
use crate::quantization::bf16_round;
use crate::qwen4_exp::ngram::{flat_chunk_ids, NgramContext};
use crate::{runtime_flags, InferError, Result};
use std::path::Path;
use std::time::Instant;

type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Original one-token reader. Keep the general tensor loader as an
/// independent oracle for offsets, unpacking and the affine transform.
fn serial(ckpt: &Qwen4ExpCheckpoint, ids: &[u64]) -> Result<Vec<f32>> {
    let NgramStorage::Affine(table) = &ckpt.ngram.storage else {
        return Err(cfg_err("affine n-gram table expected"));
    };
    let mut out = Vec::with_capacity(ids.len() * ckpt.ngram_width());
    for &id in ids {
        let part = table.locate(id)?;
        let row = (id - part.start) as usize;
        let decoded = ckpt.affine_rows(&part.base, None, row..row + 1)?;
        out.extend(
            decoded
                .data()
                .iter()
                .map(|&x| bf16_round(bf16_round(x) * ckpt.ngram.scale)),
        );
    }
    Ok(out)
}

fn assert_bits(old: &[f32], new: &[f32]) {
    assert_eq!(old.len(), new.len());
    for (i, (a, b)) in old.iter().zip(new).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "PLE value {i}: {a} vs {b}");
    }
}

#[test]
fn affine_staging_matches_serial_at_fragment_boundaries() -> TestResult<()> {
    let (_old, mlx) = fixture()?;
    let ckpt = Qwen4ExpCheckpoint::open(mlx.path())?;
    let NgramStorage::Affine(table) = &ckpt.ngram.storage else {
        return Err("expected affine fixture".into());
    };
    let mut ids = vec![ckpt.ngram.rows - 1, 0, 0];
    for part in table.parts.iter().skip(1) {
        ids.extend([part.start, part.start - 1, part.start, part.start + 1]);
    }
    // Exercise repeated ids and contiguous, shuffled runs.
    let large: Vec<_> = (0..777).map(|i| (i * 13) % ckpt.ngram.rows).collect();
    for batch in [&[][..], &[0], &ids[..16], &ids, &large] {
        assert_bits(&serial(&ckpt, batch)?, &ckpt.ngram_rows(batch)?);
    }
    for id in [ckpt.ngram.rows, u64::MAX] {
        assert!(matches!(
            ckpt.ngram_rows(&[0, id]),
            Err(InferError::Shape(_))
        ));
    }
    assert!(matches!(
        ckpt.affine_ngram_rows_into(&[0], &mut []),
        Err(InferError::Shape(_))
    ));
    std::fs::File::create(mlx.path().join("model.safetensors"))?;
    assert!(matches!(ckpt.ngram_rows(&[0]), Err(InferError::Io { .. })));
    Ok(())
}

#[test]
fn affine_staging_matches_serial_across_interleaved_shards() -> TestResult<()> {
    let files = ["a.safetensors", "b.safetensors", "c.safetensors"];
    let (_old, mlx) = fixture_with_shards(&files)?;
    let ckpt = Qwen4ExpCheckpoint::open(mlx.path())?;
    let NgramStorage::Affine(table) = &ckpt.ngram.storage else {
        return Err("expected affine fixture".into());
    };
    // Visit fragments backwards. Sorting by row still leaves the files interleaved.
    let mut ids = Vec::new();
    for (i, part) in table.parts.iter().enumerate().rev() {
        assert_eq!(part.sources[0].shard, i % files.len());
        ids.push(if i % 2 == 0 { part.start } else { part.end - 1 });
    }
    assert!(ids.len() > ckpt.config.ngram_heads());
    assert_bits(&serial(&ckpt, &ids)?, &ckpt.ngram_rows(&ids)?);
    Ok(())
}

#[test]
fn affine_staging_preserves_packing_and_both_bf16_roundings() -> Result<()> {
    use crate::quantization::bf16_value;
    use crate::{dequantize_affine_u32, Tensor};

    // The mini fixture uses exact integers, and oQ4e has weight_scale=1.
    // Use fractional BF16 parameters here to make both roundings observable.
    let scales = [0x3e31, 0xbcab, 0x3d7b, 0x3f57];
    let biases = [0xbf5b, 0x3d22, 0x3f81, 0xbd99];
    let weight_scale = bf16_value(0x3f21);
    let tensor = |data: [u16; 4]| Tensor::from_vec(vec![1, 4], data.map(bf16_value).to_vec());
    let bytes = |data: [u16; 4]| {
        data.into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    };
    for bits in [2, 3, 4, 5, 6, 8] {
        let words = [0x37ad_c19bu32, 0x8e32_f654].repeat(bits);
        let packed: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
        let old = dequantize_affine_u32(
            &[1, words.len()],
            &words,
            &tensor(scales)?,
            &tensor(biases)?,
            16,
            bits,
        )?;
        let expected: Vec<_> = old
            .data()
            .iter()
            .map(|&x| bf16_round(bf16_round(x) * weight_scale))
            .collect();
        let mut actual = [f32::NAN; 64];
        super::staging::decode_row(
            [&packed, &bytes(scales), &bytes(biases)],
            bits,
            16,
            weight_scale,
            &mut actual,
        );
        assert_bits(&expected, &actual);
    }
    Ok(())
}

const ROWS: usize = 2048;

fn real_chunk() -> TestResult<(Qwen4ExpCheckpoint, Vec<Vec<u64>>)> {
    let dir = runtime_flags::env_var_os("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    let path = runtime_flags::env_var_os("SARAGOSSA_QWEN4_DIAG_IDS")
        .ok_or("missing SARAGOSSA_QWEN4_DIAG_IDS")?;
    let ckpt = Qwen4ExpCheckpoint::open(Path::new(&dir))?;
    let c = &ckpt.config;
    let p = &ckpt.ngram_params;
    assert!(ckpt.has_affine_ngrams());
    assert_eq!(c.ngram_heads(), 16);
    let mut context = NgramContext::new(c.ngram_size, c.eos);
    let mut ids = Vec::with_capacity(ROWS);
    for item in std::fs::read_to_string(path)?.split(',').take(ROWS) {
        let token = item.trim().parse::<u64>()?;
        assert!(token < c.vocab as u64);
        ids.push(context.step(
            token,
            c.heads_per_ngram,
            &p.multipliers,
            &p.vocab_sizes,
            &p.offsets,
        ));
    }
    assert_eq!(ids.len(), ROWS);
    Ok((ckpt, ids))
}

fn stage_serial(ckpt: &Qwen4ExpCheckpoint, rows: &[Vec<u64>], out: &mut [f32]) -> Result<()> {
    for (ids, dst) in rows.iter().zip(out.chunks_exact_mut(ckpt.config.ple_dim)) {
        dst.copy_from_slice(&serial(ckpt, ids)?);
    }
    Ok(())
}

fn stage_batch(ckpt: &Qwen4ExpCheckpoint, rows: &[Vec<u64>], out: &mut [f32]) -> Result<()> {
    let flat = flat_chunk_ids(rows, ckpt.config.ngram_heads())?;
    ckpt.affine_ngram_rows_into(&flat, out)
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn oq4e_affine_staging_matches_serial() -> TestResult<()> {
    let (ckpt, rows) = real_chunk()?;
    let mut old = vec![0.0; ROWS * ckpt.config.ple_dim];
    let mut new = vec![f32::NAN; old.len()];
    stage_serial(&ckpt, &rows, &mut old)?;
    stage_batch(&ckpt, &rows, &mut new)?;
    assert_bits(&old, &new);
    assert_bits(&old[..ckpt.config.ple_dim], &ckpt.ngram_rows(&rows[0])?);
    Ok(())
}

#[test]
#[ignore = "CPU benchmark: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn oq4e_affine_staging_bench() -> TestResult<()> {
    let (ckpt, rows) = real_chunk()?;
    let unique = rows
        .iter()
        .flatten()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let mut old = vec![0.0; ROWS * ckpt.config.ple_dim];
    let mut new = vec![f32::NAN; old.len()];
    // Warm both outputs, the page cache and Rayon. Time just the gather
    // into reused host slots, with hashing and equality checks outside.
    stage_serial(&ckpt, &rows, &mut old)?;
    stage_batch(&ckpt, &rows, &mut new)?;
    assert_bits(&old, &new);
    let mut times = [[0.0; 11]; 2];
    for i in 0..times[0].len() {
        for path in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            if path == 0 {
                stage_serial(&ckpt, &rows, &mut old)?;
            } else {
                stage_batch(&ckpt, &rows, &mut new)?;
            }
            times[path][i] = start.elapsed().as_secs_f64() * 1e3;
        }
        assert_bits(&old, &new);
    }
    let [old_ms, new_ms] = times.map(|mut samples| {
        samples.sort_unstable_by(f64::total_cmp);
        samples[samples.len() / 2]
    });
    eprintln!(
        "PLE CPU {ROWS} rows, {unique} unique ids, {} threads, median of 11: serial {old_ms:.3} ms, batched {new_ms:.3} ms, {:.2}x",
        rayon::current_num_threads(), old_ms / new_ms
    );
    Ok(())
}
