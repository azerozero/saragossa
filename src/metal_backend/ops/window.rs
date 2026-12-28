//! A contiguous causal view uses absolute positions. The window includes
//! the current query. Never trim a chunk's KV to the last query's window.
use crate::{InferError, Result};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CausalWindow {
    /// First visible key of the last query. Decode has exactly one query.
    pub(crate) start: usize,
    /// Preserve the per-query mask unless every query sees its whole prefix.
    pub(crate) mask: Option<usize>,
}

impl CausalWindow {
    pub(crate) fn new(position: usize, rows: usize, window: Option<usize>) -> Result<Self> {
        let end = position
            .checked_add(rows)
            .filter(|&end| rows != 0 && u32::try_from(end).is_ok())
            .ok_or_else(|| InferError::Dimension("invalid attention row range".into()))?;
        if window == Some(0) {
            return Err(InferError::Dimension(
                "windowed prefill with an empty window".into(),
            ));
        }
        let start = end.saturating_sub(window.unwrap_or(end));
        Ok(Self {
            start,
            mask: window.filter(|_| start > 0),
        })
    }

    pub(crate) fn decode(position: usize, window: Option<usize>) -> Result<usize> {
        let view = Self::new(position, 1, window)?;
        #[cfg(test)]
        super::shadow::visit("gemma_decode_window");
        Ok(view.start)
    }

    pub(in crate::metal_backend) fn prefill(
        position: usize,
        rows: usize,
        window: Option<usize>,
    ) -> Result<Option<usize>> {
        let view = Self::new(position, rows, window)?;
        #[cfg(test)]
        super::shadow::visit_rows(
            if view.mask.is_some() {
                "gemma_window"
            } else {
                "gemma_causal"
            },
            rows,
        );
        Ok(view.mask)
    }
}

#[test]
fn gemma_window_uses_the_absolute_last_query() -> Result<()> {
    for end in [
        1usize, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4100,
    ] {
        for size in [None, Some(1), Some(32), Some(1024), Some(2048)] {
            let start = size.map_or(0, |w| end.saturating_sub(w));
            let mask = size.filter(|&w| w < end);
            assert_eq!(CausalWindow::decode(end - 1, size)?, start);
            for rows in [1, end.div_ceil(2), end] {
                assert_eq!(CausalWindow::prefill(end - rows, rows, size)?, mask);
            }
        }
    }
    for (position, rows, size) in [
        (0, 0, None),
        (0, 1, Some(0)),
        (usize::MAX, 1, None),
        (u32::MAX as usize, 1, Some(1)),
    ] {
        assert!(CausalWindow::new(position, rows, size).is_err());
    }
    Ok(())
}
