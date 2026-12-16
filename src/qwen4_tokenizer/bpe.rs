//! Rank-priority byte-pair merging, with leftmost ties as in tiktoken.

use super::{Qwen4Error, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub(super) fn encode(
    piece: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    ids: &mut Vec<u32>,
) -> Result<()> {
    if piece.is_empty() {
        return Ok(());
    }
    if let Some(&rank) = ranks.get(piece) {
        ids.push(rank);
        return Ok(());
    }
    // Live nodes form a linked list of byte spans. Heap entries retain their
    // right edge so a merge invalidates old candidates without rescanning.
    let n = piece.len();
    let mut next: Vec<usize> = (1..=n).collect();
    let mut previous: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut live = vec![true; n];
    let mut heap = BinaryHeap::new();
    for i in 0..n - 1 {
        if let Some(&rank) = ranks.get(&piece[i..i + 2]) {
            heap.push(Reverse((rank, i, i + 1, i + 2)));
        }
    }
    while let Some(Reverse((_, left, right, end))) = heap.pop() {
        if !live[left] || !live[right] || next[left] != right || next[right] != end {
            continue;
        }
        next[left] = end;
        live[right] = false;
        if end < n {
            previous[end] = left;
        }
        for start in [previous[left], left] {
            if start == usize::MAX || next[start] == n {
                continue;
            }
            let middle = next[start];
            let end = next[middle];
            if let Some(&rank) = ranks.get(&piece[start..end]) {
                heap.push(Reverse((rank, start, middle, end)));
            }
        }
    }
    let mut start = 0;
    while start < n {
        let end = next[start];
        let rank = ranks
            .get(&piece[start..end])
            .ok_or_else(|| Qwen4Error::InvalidData("missing byte-pair rank".into()))?;
        ids.push(*rank);
        start = end;
    }
    Ok(())
}
