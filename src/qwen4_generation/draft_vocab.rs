//! Frequency order for Flash-Next proposal rows. The target never uses this list.

use crate::{InferError, Result};
use sha2::{Digest, Sha256};

const RANKING: &[u8; 64 + 64_000 * 4] = include_bytes!("../../assets/qwen4_draft_vocab.bin");
pub(crate) const VOCAB: usize = 248_320;

/// Two file digests precede the little-endian IDs. Check before allocating
/// the head so a tokenizer read never overlaps a second copy of its weights.
pub(crate) fn matches_tokenizer(directory: &std::path::Path) -> bool {
    ["tiktoken.model", "tokenizer_config.json"]
        .iter()
        .zip(RANKING[..64].chunks_exact(32))
        .all(|(name, hash)| {
            std::fs::read(directory.join(name))
                .is_ok_and(|bytes| &Sha256::digest(bytes)[..] == hash)
        })
}

/// Physical rows are in token order so lowest-index ties survive the gather.
pub(crate) struct DraftVocab(Vec<u32>);

impl DraftVocab {
    pub(crate) fn new(k: usize, vocab: usize, eos: u64) -> Result<Self> {
        if !matches!(k, 16_000 | 32_000 | 64_000) || vocab != VOCAB {
            return Err(InferError::Config(
                "unsupported Qwen4 draft vocabulary".into(),
            ));
        }
        let mut ids: Vec<_> = RANKING[64..]
            .chunks_exact(4)
            .take(k)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        ids.sort_unstable();
        if ids.len() != k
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
    let compare = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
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
    fn frozen_subsets_are_nested_sorted_and_invertible() -> crate::Result<()> {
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
        assert!(!super::matches_tokenizer(
            tempfile::tempdir().expect("temporary directory").path()
        ));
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
