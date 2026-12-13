//! Allocation lengths shared by int8 encoders and the prefill memory guard.
use super::*;

thread_local! {
    static ROUTED_CAPACITY: Cell<usize> = const { Cell::new(0) };
}

/// All chunks in one request use the same allocation keys; dispatches keep
/// their actual row counts and only access the corresponding buffer prefixes.
pub(crate) fn with_routed_capacity<R>(rows: usize, run: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            ROUTED_CAPACITY.with(|value| value.set(self.0));
        }
    }
    let _restore = Restore(ROUTED_CAPACITY.with(|value| value.replace(rows)));
    run()
}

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
    /// Active layout and allocation capacity. Outside a row-prefill request,
    /// the capacity is the active shape, preserving standalone encoder calls.
    pub(super) fn for_chunk(
        rows: usize,
        top_k: usize,
        experts: usize,
        input_dim: usize,
        inter_dim: usize,
        g64: bool,
    ) -> Result<(Self, Self)> {
        let capacity = ROUTED_CAPACITY.with(Cell::get).max(rows);
        Ok((
            Self::new(rows, top_k, experts, input_dim, inter_dim, g64)?,
            Self::new(capacity, top_k, experts, input_dim, inter_dim, g64)?,
        ))
    }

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

    fn elements(&self) -> [usize; 8] {
        [
            self.experts,
            self.experts,
            self.experts,
            self.tiles,
            self.rows,
            self.hidden_cells,
            self.hidden_cells,
            self.hidden_cells,
        ]
    }

    pub(super) fn bytes(&self) -> Result<u64> {
        // Every allocation is f32/u32, including the packed activation bytes.
        // Count both activation shapes: scratch cache keys include their length,
        // so input and down-projection activations can coexist in the cache.
        let elements = self
            .elements()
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

    // The eight routed labels are distinct; each of the four activation
    // labels is shared by the input and down-projection shapes.
    fn allocation_keys(layout: &RoutedScratch) -> std::collections::BTreeSet<(usize, usize)> {
        layout
            .elements()
            .into_iter()
            .enumerate()
            .chain(
                [layout.input.elements(), layout.hidden.elements()]
                    .into_iter()
                    .flat_map(|elements| {
                        elements
                            .into_iter()
                            .enumerate()
                            .map(|(i, len)| (8 + i, len))
                    }),
            )
            .collect()
    }

    #[test]
    fn qwen4_int8_routed_remainder_reuses_full_chunk_capacity() -> Result<()> {
        // Review counterexample: 18 tokens, chunks 16 + 2, checkpoint MoE
        // dimensions. The old exact-length keys retained both padded shapes.
        let full = RoutedScratch::new(16, 8, 256, 2048, 512, true)?;
        let short = RoutedScratch::new(2, 8, 256, 2048, 512, true)?;
        let old_keys: std::collections::BTreeSet<_> = allocation_keys(&full)
            .union(&allocation_keys(&short))
            .copied()
            .collect();
        assert_eq!(
            old_keys.iter().map(|(_, len)| len * 4).sum::<usize>(),
            297_699_852
        );
        assert_eq!(full.bytes()?, 149_206_536);

        for g64 in [false, true] {
            with_routed_capacity(16, || -> Result<()> {
                let mut retained = std::collections::BTreeSet::new();
                let expected = RoutedScratch::new(16, 8, 256, 2048, 512, g64)?;
                for chunk in [(); 18].chunks(16) {
                    let (active, capacity) =
                        RoutedScratch::for_chunk(chunk.len(), 8, 256, 2048, 512, g64)?;
                    let original = RoutedScratch::new(chunk.len(), 8, 256, 2048, 512, g64)?;
                    assert_eq!(
                        (active.total, active.tiles, active.rows),
                        (original.total, original.tiles, original.rows)
                    );
                    assert_eq!(allocation_keys(&active), allocation_keys(&original));
                    assert_eq!(allocation_keys(&capacity), allocation_keys(&expected));
                    retained.extend(allocation_keys(&capacity));
                }
                let bytes = retained
                    .iter()
                    .map(|(_, len)| (*len as u64) * 4)
                    .sum::<u64>();
                assert!(bytes <= expected.bytes()?);
                if g64 {
                    assert_eq!(bytes, 149_140_488);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn qwen4_int8_routed_default_chunk_layout_is_unchanged() -> Result<()> {
        with_routed_capacity(1024, || -> Result<()> {
            let (active, capacity) = RoutedScratch::for_chunk(1024, 8, 256, 2048, 512, true)?;
            assert_eq!(
                (active.total, active.tiles, active.rows),
                (8192, 384, 24_576)
            );
            assert_eq!(allocation_keys(&active), allocation_keys(&capacity));
            assert_eq!(capacity.bytes()?, 222_073_344);
            Ok(())
        })
    }

    #[test]
    fn qwen4_int8_routed_capacity_restores_on_error() -> Result<()> {
        with_routed_capacity(16, || -> Result<()> {
            let failed: Result<()> =
                with_routed_capacity(1024, || Err(InferError::Config("test failure".into())));
            assert!(failed.is_err());
            let (_, capacity) = RoutedScratch::for_chunk(2, 8, 256, 2048, 512, true)?;
            assert_eq!(capacity.total, 16 * 8);
            Ok(())
        })?;
        let (active, capacity) = RoutedScratch::for_chunk(2, 8, 256, 2048, 512, true)?;
        assert_eq!(allocation_keys(&active), allocation_keys(&capacity));
        Ok(())
    }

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
