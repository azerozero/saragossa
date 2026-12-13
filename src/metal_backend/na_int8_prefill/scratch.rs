//! Allocation lengths shared by int8 encoders and the prefill memory guard.
use super::*;

pub(super) struct ActivationScratch {
    pub(super) q_words: usize,
    pub(super) scales: usize,
    pub(super) sums: usize,
    pub(super) totals: usize,
}

impl ActivationScratch {
    pub(super) fn new(rows: usize, k: usize, g64: bool) -> Result<Self> {
        let cells = checked_len(rows, k, "int8 activation scratch")?;
        Ok(Self {
            q_words: cells.div_ceil(4),
            scales: if g64 { cells / 64 } else { rows },
            sums: cells / 64,
            totals: rows,
        })
    }

    fn elements(&self) -> [usize; 4] {
        [self.q_words, self.scales, self.sums, self.totals]
    }
}

pub(super) struct RoutedScratch {
    pub(super) total: usize,
    pub(super) experts: usize,
    pub(super) tiles: usize,
    pub(super) rows: usize,
    pub(super) hidden_cells: usize,
    input: ActivationScratch,
    hidden: ActivationScratch,
}

impl RoutedScratch {
    pub(super) fn new(
        rows: usize,
        top_k: usize,
        experts: usize,
        input_dim: usize,
        inter_dim: usize,
        g64: bool,
    ) -> Result<Self> {
        let total = checked_len(rows, top_k, "int8 routed slots")?;
        let tiles = total
            .div_ceil(64)
            .checked_add(experts)
            .ok_or_else(|| InferError::Dimension("int8 routing tiles overflow".into()))?;
        let padded = checked_len(tiles, 64, "int8 padded rows")?;
        Ok(Self {
            total,
            experts,
            tiles,
            rows: padded,
            hidden_cells: checked_len(padded, inter_dim, "int8 expert hidden")?,
            input: ActivationScratch::new(padded, input_dim, g64)?,
            hidden: ActivationScratch::new(padded, inter_dim, g64)?,
        })
    }

    pub(super) fn bytes(&self) -> Result<u64> {
        // Every allocation is f32/u32, including the packed activation bytes.
        // Count both activation shapes: scratch cache keys include their length,
        // so input and down-projection activations can coexist in the cache.
        let elements = [
            self.experts,
            self.experts,
            self.experts,
            self.tiles,
            self.rows,
            self.hidden_cells,
            self.hidden_cells,
            self.hidden_cells,
        ]
        .into_iter()
        .chain(self.input.elements())
        .chain(self.hidden.elements())
        .try_fold(0_usize, |sum, len| sum.checked_add(len))
        .ok_or_else(|| InferError::Dimension("int8 scratch size overflow".into()))?;
        Ok(checked_len(elements, 4, "int8 scratch bytes")? as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_int8_routed_scratch_counts_expert_padding() -> Result<()> {
        let layout = RoutedScratch::new(2, 10, 512, 2560, 640, true)?;
        assert_eq!((layout.total, layout.tiles, layout.rows), (20, 513, 32_832));
        assert_eq!(layout.hidden_cells * 12, 252_149_760);
        assert_eq!(layout.bytes()?, 370_747_140);
        assert!(layout.bytes()? > 2 * (1 << 20));
        let per_token = RoutedScratch::new(2, 10, 512, 2560, 640, false)?;
        assert_eq!(per_token.bytes()?, 364_443_396);
        Ok(())
    }

    #[test]
    fn qwen4_int8_routed_scratch_overflow_is_typed() {
        assert!(matches!(
            RoutedScratch::new(usize::MAX, 10, 512, 2560, 640, true),
            Err(InferError::Dimension(_) | InferError::Metal(_))
        ));
        assert!(matches!(
            RoutedScratch::new(2, 10, usize::MAX, 2560, 640, true),
            Err(InferError::Dimension(_) | InferError::Metal(_))
        ));
    }
}
