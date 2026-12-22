//! Frequency order for Flash-Next proposal rows. The target never uses this list.

use crate::{InferError, Result};
use sha2::{Digest, Sha256};

const RANKING: &[u8; 64 + 64_000 * 4] = include_bytes!("../../assets/qwen4_draft_vocab.bin");
pub(crate) const VOCAB: usize = 248_320;
pub(crate) const HIDDEN: usize = 2048;
pub(crate) const GROUP: usize = 64;

/// Packed u6 codes, two BF16 parameters per group and a u32 map entry.
pub(crate) const fn head_bytes(k: usize) -> u64 {
    (k * (HIDDEN * 6 / 8 + 4 * (HIDDEN / GROUP) + 4)) as u64
}

const _: () = assert!(head_bytes(64_000) <= 110_000_000);

/// Two file digests precede the little-endian IDs. Limit the temporary
/// storage even for a directory with an unexpected tokenizer.
pub(crate) fn matches_tokenizer(directory: &std::path::Path) -> bool {
    fn digest(path: &std::path::Path) -> std::io::Result<[u8; 32]> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut hash = Sha256::new();
        let mut buf = [0; 16_384];
        loop {
            let len = file.read(&mut buf)?;
            if len == 0 {
                return Ok(hash.finalize().into());
            }
            hash.update(&buf[..len]);
        }
    }
    ["tiktoken.model", "tokenizer_config.json"]
        .iter()
        .zip(RANKING[..64].chunks_exact(32))
        .all(|(name, hash)| digest(&directory.join(name)).is_ok_and(|actual| actual == hash))
}

/// Physical rows are in token order so lowest-index ties survive the gather.
pub(crate) struct DraftVocab(Vec<u32>);

fn ranked_ids(k: usize) -> impl Iterator<Item = u32> {
    RANKING[64..]
        .chunks_exact(4)
        .take(k)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

impl DraftVocab {
    /// Check eligibility before admitting or allocating the compact head.
    pub(crate) fn includes_eos(k: usize, eos: u64) -> bool {
        ranked_ids(k).any(|id| u64::from(id) == eos)
    }

    pub(crate) fn new(k: usize, vocab: usize, eos: u64) -> Result<Self> {
        if !matches!(k, 16_000 | 32_000 | 64_000) || vocab != VOCAB {
            return Err(InferError::Config(
                "unsupported Qwen4 draft vocabulary".into(),
            ));
        }
        Self::from_ranked(ranked_ids(k).collect(), vocab, eos)
    }

    pub(crate) fn from_ranked(mut ids: Vec<u32>, vocab: usize, eos: u64) -> Result<Self> {
        ids.sort_unstable();
        if ids.is_empty()
            || ids.iter().any(|&id| id as usize >= vocab)
            || ids.windows(2).any(|p| p[0] == p[1])
            || eos >= vocab as u64
            || ids.binary_search(&(eos as u32)).is_err()
        {
            return Err(InferError::Config("invalid Qwen4 draft ID map".into()));
        }
        Ok(Self(ids))
    }

    pub(crate) fn ids(&self) -> &[u32] {
        &self.0
    }

    pub(crate) fn global(&self, local: u32) -> Result<u32> {
        self.0
            .get(local as usize)
            .copied()
            .ok_or_else(|| InferError::Metal("draft index outside compact head".into()))
    }

    /// Gather bytes directly into the final shared allocation, including
    /// packed codes and BF16 metadata without any floating-point conversion.
    pub(crate) fn gather(&self, source: &[u8], dest: &mut [u8], stride: usize) -> Result<()> {
        if stride == 0
            || !source.len().is_multiple_of(stride)
            || self.0.len().checked_mul(stride) != Some(dest.len())
            || self
                .0
                .last()
                .is_none_or(|&id| id as usize >= source.len() / stride)
        {
            return Err(InferError::Shape("invalid compact draft row layout".into()));
        }
        for (&id, row) in self.0.iter().zip(dest.chunks_exact_mut(stride)) {
            let start = id as usize * stride;
            row.copy_from_slice(&source[start..start + stride]);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn mask(&self) -> Vec<bool> {
        let mut mask = vec![false; VOCAB];
        for &id in self.ids() {
            mask[id as usize] = true;
        }
        mask
    }
}

/// CPU oracle for DFlash. Mask before truncation, including candidates that
/// would not have survived the unrestricted top-k.
#[cfg(test)]
pub(crate) fn restricted_candidates(
    logits: &[f32],
    mask: &[bool],
    k: usize,
) -> Result<Vec<(usize, f32)>> {
    let mut candidates: Vec<_> = logits
        .iter()
        .copied()
        .enumerate()
        .zip(mask)
        .filter_map(|(pair, &keep)| keep.then_some(pair))
        .collect();
    if logits.len() != mask.len() || k == 0 || candidates.len() < k {
        return Err(InferError::Shape("invalid DFlash vocabulary mask".into()));
    }
    let compare = |a: &(usize, f32), b: &(usize, f32)| {
        // The Metal reduction treats the two signs of zero as a tie.
        if a.1 == b.1 {
            a.0.cmp(&b.0)
        } else {
            b.1.total_cmp(&a.1)
        }
    };
    candidates.select_nth_unstable_by(k - 1, compare);
    candidates.truncate(k);
    candidates.sort_unstable_by(compare);
    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::{DraftVocab, RANKING, VOCAB};
    use crate::qwen4_tokenizer::{Qwen4Tokenizer, RESERVED_SPECIAL_TOKENS};
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf};

    #[test]
    fn native_row_copy_preserves_bits_and_respects_the_budget() -> crate::Result<()> {
        let map = DraftVocab::from_ranked(vec![3, 0, 2], 4, 3)?;
        let mut dest = [0; 6];
        let source = [0x80, 0xff, 4, 3, 7, 0xfe, 0x7f, 0x01];
        map.gather(&source, &mut dest, 2)?;
        assert_eq!(dest, [0x80, 0xff, 7, 0xfe, 0x7f, 0x01]);
        assert_eq!(map.global(1)?, 2);
        assert!(map.gather(&source[..6], &mut dest, 2).is_err());
        assert!(map.gather(&source, &mut dest, usize::MAX).is_err());
        assert!(map.gather(&source, &mut dest[..4], 2).is_err());
        assert!(DraftVocab::from_ranked(vec![0, 0], 4, 0).is_err());
        assert!(DraftVocab::from_ranked(vec![0, 4], 4, 0).is_err());
        assert!(DraftVocab::from_ranked(vec![0, 1], 4, 2).is_err());
        assert_eq!(super::head_bytes(64_000), 106_752_000);
        assert_eq!(super::head_bytes(32_000), 53_376_000);
        Ok(())
    }

    #[test]
    fn eos_must_be_in_the_requested_prefix() {
        let next = super::ranked_ids(64_000)
            .nth(32_000)
            .expect("invariant: the frozen ranking has 64000 entries");
        assert!(!DraftVocab::includes_eos(32_000, u64::from(next)));
        assert!(DraftVocab::includes_eos(64_000, u64::from(next)));
        assert!(DraftVocab::includes_eos(32_000, 248_046));
        assert!(!DraftVocab::includes_eos(64_000, u64::MAX));
    }

    #[test]
    fn frozen_subsets_are_nested_sorted_and_invertible() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            crate::hex(Sha256::digest(RANKING)),
            "930f84a43e22666f510b9566b22fd8510e81538adbca8c88eba6b7873610ed76"
        );
        let mut previous = Vec::new();
        for k in [16_000, 32_000, 64_000] {
            let map = DraftVocab::new(k, VOCAB, 248_046)?;
            let mask = map.mask();
            assert_eq!(mask.iter().filter(|&&id| id).count(), k);
            assert!(previous.iter().all(|&id: &u32| mask[id as usize]));
            assert!(map.ids().windows(2).all(|pair| pair[0] < pair[1]));
            assert!(mask[VOCAB - RESERVED_SPECIAL_TOKENS..].iter().all(|&v| v));
            for (local, &global) in map.ids().iter().enumerate() {
                assert_eq!(map.global(local as u32)?, global);
            }
            assert!(map.global(k as u32).is_err());
            previous = map.ids().to_vec();
        }
        assert!(DraftVocab::new(1, VOCAB, 248_046).is_err());
        assert!(DraftVocab::new(32_000, VOCAB - 1, 248_046).is_err());
        assert!(DraftVocab::new(32_000, VOCAB, u64::MAX).is_err());
        assert!(!super::matches_tokenizer(tempfile::tempdir()?.path()));
        Ok(())
    }

    #[test]
    fn masking_precedes_top_k_and_keeps_lowest_ids_on_ties() -> crate::Result<()> {
        let row = [9.0, 3.0, 8.0, 3.0, 3.0];
        let mask = [false, true, false, true, true];
        assert_eq!(
            super::restricted_candidates(&row, &mask, 2)?,
            [(1, 3.0), (3, 3.0)]
        );
        assert!(super::restricted_candidates(&row, &mask, 4).is_err());
        assert!(super::restricted_candidates(&row, &mask[..4], 1).is_err());
        assert_eq!(
            super::restricted_candidates(&[-0.0, 0.0], &[true, true], 1)?[0].0,
            0
        );
        Ok(())
    }

    fn rank(counts: &[u64], controls: usize, k: usize) -> Vec<u32> {
        assert!(controls <= k && k <= counts.len());
        let ordinary = counts.len() - controls;
        let mut ids: Vec<_> = (0..ordinary).filter(|&id| counts[id] > 0).collect();
        ids.sort_unstable_by_key(|&id| (std::cmp::Reverse(counts[id]), id));
        assert!(
            ids.len() + controls >= k,
            "insufficient observed vocabulary"
        );
        (ordinary..counts.len())
            .chain(ids)
            .take(k)
            .map(|id| id as u32)
            .collect()
    }

    #[test]
    fn ranking_pins_controls_breaks_ties_by_id_and_nests() {
        let frequencies = [0, 3, 5, 3, 0, 1, 0, 0];
        let full = rank(&frequencies, 2, 6);
        assert_eq!(full, [6, 7, 2, 1, 3, 5]);
        assert_eq!(rank(&frequencies, 2, 4), full[..4]);
    }

    #[test]
    #[should_panic(expected = "insufficient observed vocabulary")]
    fn ranking_never_pads_with_unseen_ordinary_ids() {
        rank(&[0, 0, 1, 0], 1, 3);
    }

    /// Offline CPU builder. See docs/perf/flashnext-draft-vocab.md for the inputs.
    #[test]
    #[ignore = "CPU only: local tokenizer and public calibration corpora"]
    fn rebuild_ranking() -> Result<(), Box<dyn std::error::Error>> {
        let tokenizer_dir = PathBuf::from(std::env::var("RVOCAB_TOKENIZER")?);
        let tokenizer = Qwen4Tokenizer::from_dir(&tokenizer_dir)?;
        let mut counts = vec![0_u64; tokenizer.vocab_size()];
        let mut sources = Sha256::new();
        let data = fs::read(std::env::var("RVOCAB_SOURCES")?)?;
        sources.update(&data);
        let mut occurrences = 0;
        for line in std::str::from_utf8(&data)?.lines() {
            let item: serde_json::Value = serde_json::from_str(line)?;
            if item["language"] == "de" {
                continue;
            }
            let weight = match item["domain"].as_str() {
                Some("code") => 3,
                Some("prose") => 2,
                Some("tools" | "chat") => 1,
                _ => return Err("unrecognized corpus domain".into()),
            };
            let ids =
                tokenizer.tokenize_segment(item["text"].as_str().ok_or("missing text")?, false)?;
            occurrences += ids.len();
            for id in ids {
                counts[id as usize] += weight;
            }
        }
        let df00 = PathBuf::from(std::env::var("RVOCAB_CALIBRATION")?);
        for domain in ["code", "prose", "math"] {
            for lang in ["en", "fr", "zh"] {
                for n in [512, 4096, 32768] {
                    let path = df00.join(format!("calibration-{domain}-{lang}-{n}.ids"));
                    let data = fs::read_to_string(path)?;
                    sources.update(data.as_bytes());
                    let weight = match (domain, lang) {
                        ("math" | "prose", "zh") => 16,
                        ("math", _) => 8,
                        _ => 1,
                    };
                    let ids = data
                        .trim()
                        .split(',')
                        .map(str::parse::<usize>)
                        .collect::<Result<Vec<_>, _>>()?;
                    assert_eq!(ids.len(), n);
                    occurrences += n;
                    for id in ids {
                        counts[id] += weight;
                    }
                }
            }
        }
        eprintln!(
            "tokens={occurrences} distinct={} corpus_sha256={}",
            counts.iter().filter(|&&c| c > 0).count(),
            crate::hex(sources.finalize())
        );
        let ranking = rank(&counts, RESERVED_SPECIAL_TOKENS, 64_000);
        let mut bytes = Vec::new();
        for name in ["tiktoken.model", "tokenizer_config.json"] {
            let hash = Sha256::digest(fs::read(tokenizer_dir.join(name))?);
            eprintln!("{name} sha256={}", crate::hex(hash));
            bytes.extend_from_slice(&hash);
        }
        bytes.extend(ranking.into_iter().flat_map(u32::to_le_bytes));
        eprintln!("ranking_sha256={}", crate::hex(Sha256::digest(&bytes)));
        fs::write(std::env::var("RVOCAB_OUT")?, bytes)?;
        Ok(())
    }
}
