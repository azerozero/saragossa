//! N-gram hashing of the `qwen4_exp` PLE (transformers `Qwen4ExpTextNGramEmbedding`).
//!
//! Ids: for each n ∈ 2..=ngram_size and each head of that n,
//! `id = (⊕_{j<n} tok_{t−j}·mult_j) mod head_prime + head_offset`. Shifted
//! tokens are replaced by EOS before the segment start (the segment starts
//! after the last strictly earlier EOS).

/// Hash seed: default of `Qwen4ExpTextConfig`, absent from `config.json`.
pub(crate) const NGRAM_SEED: u64 = 1234;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(SPLITMIX_GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    let value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Layer multipliers (`_build_layer_multipliers`).
pub(crate) fn layer_multipliers(
    unigram_vocab: u64,
    ngram_size: usize,
    ple_layer_index: u64,
    seed: u64,
) -> Vec<i64> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / unigram_vocab.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size as u64)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index + 1));
            // Bounded by 2·half_bound+1 ≤ i64::MAX, so the conversion is exact.
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Vocabulary size per head: the `(i+1)`-th prime after `base − 1`.
pub(crate) fn head_vocab_sizes(base: u64, heads: usize) -> Vec<i64> {
    let mut sizes = Vec::with_capacity(heads);
    let mut prime = base.saturating_sub(1);
    for _ in 0..heads {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
        sizes.push(prime as i64);
    }
    sizes
}

/// `_shift_right_ignore_eos`: token at `t − shift` if it stays in the segment
/// of `t`, EOS otherwise.
fn shifted(history: &[u64], eos: u64, shift: usize) -> Vec<u64> {
    let mut previous_eos: Option<usize> = None;
    let mut out = Vec::with_capacity(history.len());
    for (position, &token) in history.iter().enumerate() {
        // Segment: after the last EOS strictly before `position`.
        let segment_start = previous_eos.map_or(0, |eos_position| eos_position + 1);
        let valid = position >= shift && position - shift >= segment_start;
        out.push(if valid {
            history[position - shift]
        } else {
            eos
        });
        if token == eos {
            previous_eos = Some(position);
        }
    }
    out
}

/// Row ids `[tokens.len(), heads]` (bigram heads, then trigram heads, ...),
/// with the initial context filled with EOS (no cache).
///
/// `multipliers`, `vocab_sizes` and `offsets` are the checkpoint's I64
/// buffers. Products and XOR run in u64 (multipliers are bounded by
/// `2^63 / vocab`, so the product does not overflow), hence the modulo by a
/// positive prime is positive.
pub(crate) fn ngram_ids(
    tokens: &[u64],
    eos: u64,
    ngram_size: usize,
    heads_per_ngram: usize,
    multipliers: &[i64],
    vocab_sizes: &[i64],
    offsets: &[i64],
) -> Vec<u64> {
    let context = ngram_size.saturating_sub(1);
    let mut history = vec![eos; context];
    history.extend_from_slice(tokens);
    let shifts: Vec<Vec<u64>> = (0..ngram_size)
        .map(|shift| shifted(&history, eos, shift))
        .collect();
    let heads = context * heads_per_ngram;
    let mut ids = Vec::with_capacity(tokens.len() * heads);
    for position in context..history.len() {
        for n in 2..=ngram_size {
            let mut mixed = 0_u64;
            for (j, shift) in shifts.iter().enumerate().take(n) {
                mixed ^= shift[position].wrapping_mul(multipliers[j] as u64);
            }
            let first = (n - 2) * heads_per_ngram;
            for head in first..first + heads_per_ngram {
                let size = vocab_sizes[head] as u64;
                ids.push(mixed % size + offsets[head] as u64);
            }
        }
    }
    ids
}

/// Flatten a prefill chunk in token/head order. A short and a long row
/// could pass the total size check together and shift token boundaries.
#[cfg(any(gpu_metal, all(test, feature = "devtools")))]
pub(crate) fn flat_chunk_ids(ids: &[Vec<u64>], heads: usize) -> crate::Result<Vec<u64>> {
    let len = ids
        .len()
        .checked_mul(heads)
        .ok_or_else(|| crate::InferError::Shape("PLE: head count overflow".into()))?;
    let mut flat = Vec::with_capacity(len);
    for row in ids {
        if row.len() != heads {
            return Err(crate::InferError::Shape(format!(
                "PLE: {} n-gram heads, expected {heads}",
                row.len()
            )));
        }
        flat.extend_from_slice(row);
    }
    Ok(flat)
}

/// Incremental hash context: the previous `ngram_size − 1` tokens of the
/// current segment, most recent first, EOS before the segment start.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(any(test, gpu_metal))]
pub(crate) struct NgramContext {
    recent: Vec<u64>,
    eos: u64,
}

#[cfg(any(test, gpu_metal))]
impl NgramContext {
    /// Initial context (sequence start): filled with EOS, like `ngram_ids`.
    pub(crate) fn new(ngram_size: usize, eos: u64) -> Self {
        Self {
            recent: vec![eos; ngram_size.saturating_sub(1)],
            eos,
        }
    }

    /// Ids of the `(ngram_size − 1)·heads_per_ngram` heads for `token`, then
    /// advances the context. An EOS keeps its own history, but the next token
    /// starts from an empty segment (`_shift_right_ignore_eos`).
    pub(crate) fn step(
        &mut self,
        token: u64,
        heads_per_ngram: usize,
        multipliers: &[i64],
        vocab_sizes: &[i64],
        offsets: &[i64],
    ) -> Vec<u64> {
        let mut ids = Vec::with_capacity(self.recent.len() * heads_per_ngram);
        let mut mixed = token.wrapping_mul(multipliers[0] as u64);
        for (j, &previous) in self.recent.iter().enumerate() {
            mixed ^= previous.wrapping_mul(multipliers[j + 1] as u64);
            let first = j * heads_per_ngram;
            for head in first..first + heads_per_ngram {
                ids.push(mixed % vocab_sizes[head] as u64 + offsets[head] as u64);
            }
        }
        if token == self.eos {
            self.recent.iter_mut().for_each(|t| *t = self.eos);
        } else if !self.recent.is_empty() {
            self.recent.rotate_right(1);
            self.recent[0] = token;
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_checkpoint_hash_goldens() {
        // Values read from the official checkpoint (rev 236dfdf2).
        assert_eq!(
            layer_multipliers(248_320, 3, 0, NGRAM_SEED),
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        let sizes = head_vocab_sizes(20_000_000, 16);
        assert_eq!(sizes[..4], [20_000_003, 20_000_023, 20_000_033, 20_000_047]);
        assert_eq!(sizes[15], 20_000_171);
    }

    #[test]
    fn eos_restarts_context_but_keeps_its_own_history() {
        let eos = 5;
        // Effective history: [eos, eos, 7, 8, eos, 9].
        let history = [eos, eos, 7, 8, eos, 9];
        let one = shifted(&history, eos, 1);
        // The EOS (position 4) still sees 8; the 9 after it restarts after it.
        assert_eq!(one, vec![eos, eos, eos, 7, 8, eos]);
        let two = shifted(&history, eos, 2);
        assert_eq!(two, vec![eos, eos, eos, eos, 7, eos]);
    }

    #[test]
    fn incremental_context_matches_full_sequence_hash_with_eos() {
        let (eos, ngram_size, per) = (3_u64, 4_usize, 2_usize);
        let mult = [5_i64, 11, 17, 23];
        let sizes = [97_i64, 101, 103, 107, 109, 113];
        let offsets = [0_i64, 97, 198, 301, 408, 517];
        let tokens = [9_u64, 3, 3, 12, 40, 7, 3, 8, 8, 21, 3, 5, 6, 77, 1, 2];
        let full = ngram_ids(&tokens, eos, ngram_size, per, &mult, &sizes, &offsets);
        let mut context = NgramContext::new(ngram_size, eos);
        let heads = (ngram_size - 1) * per;
        for (t, &token) in tokens.iter().enumerate() {
            let ids = context.step(token, per, &mult, &sizes, &offsets);
            assert_eq!(ids, full[t * heads..(t + 1) * heads], "position {t}");
        }
    }

    #[test]
    fn ids_are_offset_by_head_and_ordered_bigrams_then_trigrams() {
        let mult = [3_i64, 5, 7];
        let sizes = [11_i64, 13, 17, 19];
        let offsets = [0_i64, 11, 24, 41];
        let ids = ngram_ids(&[2, 4], 1, 3, 2, &mult, &sizes, &offsets);
        assert_eq!(ids.len(), 2 * 4);
        // Token 4 at position 1: bigram 4·3 ⊕ 2·5, trigram ⊕ 1·7 (initial EOS).
        let bigram = (4 * 3) ^ (2 * 5);
        let trigram = bigram ^ 7;
        assert_eq!(
            ids[4..],
            [
                bigram % 11,
                bigram % 13 + 11,
                trigram % 17 + 24,
                trigram % 19 + 41
            ]
        );
    }
}
