//! DFlash 2 verification tree (`SARAGOSSA_RUST_DFLASH_TREE=B`): CPU best-first
//! construction on the selector lattice and acceptance walk.
//!
//! The selector gives no target probability: each lattice row
//! (`top_k` scores of a position given the previous token) is normalized by
//! a log-softmax over its own candidates only, a heuristic good enough to rank
//! branches. A node is worth the sum of the log-softmax along its path; the `B`
//! best nodes are expanded in order (decreasing score, then
//! increasing position, candidate rank and parent), which reproduces the offline
//! analysis of the `SARAGOSSA_RUST_DFLASH_TREE_TRACE` traces. A node is
//! expanded only after its parent: the output order is topological (parent <
//! child), which the kernels assume (ancestors of a row before it).

use crate::{InferError, Result};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Maximum rows of a tree: the ancestor mask fits in a `u32`.
pub(in crate::decoder) const DFLASH_TREE_MAX_ROWS: usize = 32;

/// Tree flattened in topological order: row 0 is the anchor (already
/// committed token, root), every other row is a draft whose parent precedes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::decoder) struct DFlashTree {
    tokens: Vec<usize>,
    parents: Vec<usize>,
    depths: Vec<usize>,
    masks: Vec<u32>,
}

/// Candidate of the best-first queue: child `candidate` (rank in position
/// `position`) of node `parent`, with cumulative score `score`.
struct Frontier {
    score: f64,
    position: usize,
    candidate: usize,
    parent: usize,
}

impl PartialEq for Frontier {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Frontier {}

impl PartialOrd for Frontier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Frontier {
    // Max-heap: best score first, then smallest position, rank and parent
    // (deterministic tie-break, identical to the tuple of the offline script).
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.position.cmp(&self.position))
            .then_with(|| other.candidate.cmp(&self.candidate))
            .then_with(|| other.parent.cmp(&self.parent))
    }
}

/// Log-softmax in f64 over the scores of a lattice row.
fn log_softmax(scores: &[f32]) -> Vec<f64> {
    let max = scores
        .iter()
        .map(|&score| f64::from(score))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = scores
        .iter()
        .map(|&score| (f64::from(score) - max).exp())
        .sum();
    let log_z = max + sum.ln();
    scores
        .iter()
        .map(|&score| f64::from(score) - log_z)
        .collect()
}

impl DFlashTree {
    /// Degenerate tree `anchor → drafts[0] → drafts[1] → …`: same rows as the
    /// chain verification (oracle of the tree plumbing).
    ///
    /// # Errors
    ///
    /// Returns an error if the chain exceeds [`DFLASH_TREE_MAX_ROWS`] rows.
    #[cfg(test)]
    pub(in crate::decoder) fn chain(anchor: usize, drafts: &[usize]) -> Result<Self> {
        let mut tree = Self::root(anchor);
        for &token in drafts {
            tree.push(tree.len() - 1, token)?;
        }
        Ok(tree)
    }

    /// Builds the best-first tree of `budget` nodes excluding the anchor, with depth
    /// at most `max_depth` (and at most `candidates.len()` positions).
    /// `candidates[p]` lists the candidate tokens of position `p` (depth
    /// `p + 1`); `edge_scores(p, previous)` returns their scores given the
    /// previous token (anchor for `p = 0`), in the same order. Only the expanded
    /// nodes request their lattice row.
    ///
    /// # Errors
    ///
    /// Returns an error if the budget exceeds [`DFLASH_TREE_MAX_ROWS`] − 1, if
    /// a score row does not have the size of its candidates, or if
    /// `edge_scores` fails.
    pub(in crate::decoder) fn best_first(
        anchor: usize,
        candidates: &[Vec<usize>],
        budget: usize,
        max_depth: usize,
        mut edge_scores: impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        if budget >= DFLASH_TREE_MAX_ROWS {
            return Err(InferError::Config(format!(
                "DFlash tree: budget {budget} ≥ {DFLASH_TREE_MAX_ROWS} rows"
            )));
        }
        let positions = candidates.len().min(max_depth);
        let mut tree = Self::root(anchor);
        let mut heap = BinaryHeap::new();
        let mut expand = |heap: &mut BinaryHeap<Frontier>,
                          node: usize,
                          token: usize,
                          depth: usize,
                          base: f64|
         -> Result<()> {
            if depth >= positions {
                return Ok(());
            }
            let row = edge_scores(depth, token)?;
            if row.len() != candidates[depth].len() {
                return Err(InferError::Dimension(format!(
                    "DFlash tree: {} scores for {} candidates (position {depth})",
                    row.len(),
                    candidates[depth].len()
                )));
            }
            for (candidate, log_prob) in log_softmax(&row).into_iter().enumerate() {
                heap.push(Frontier {
                    score: base + log_prob,
                    position: depth,
                    candidate,
                    parent: node,
                });
            }
            Ok(())
        };
        expand(&mut heap, 0, anchor, 0, 0.0)?;
        while tree.len() <= budget {
            let Some(next) = heap.pop() else {
                break;
            };
            let token = candidates[next.position][next.candidate];
            let node = tree.push(next.parent, token)?;
            expand(&mut heap, node, token, next.position + 1, next.score)?;
        }
        Ok(tree)
    }

    fn root(anchor: usize) -> Self {
        Self {
            tokens: vec![anchor],
            parents: vec![0],
            depths: vec![0],
            masks: vec![1],
        }
    }

    /// Adds `token` under `parent` and returns the index of the new row.
    fn push(&mut self, parent: usize, token: usize) -> Result<usize> {
        let row = self.tokens.len();
        if row >= DFLASH_TREE_MAX_ROWS || parent >= row {
            return Err(InferError::Dimension(format!(
                "DFlash tree: row {row} under parent {parent} (max {DFLASH_TREE_MAX_ROWS})"
            )));
        }
        self.tokens.push(token);
        self.parents.push(parent);
        self.depths.push(self.depths[parent] + 1);
        self.masks.push(self.masks[parent] | (1u32 << row));
        Ok(row)
    }

    /// Rows of the tree, anchor included.
    pub(in crate::decoder) fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Tokens of the rows (row 0 = anchor).
    pub(in crate::decoder) fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    /// Parent of each row (0 for the root, meaningless).
    pub(in crate::decoder) fn parents(&self) -> &[usize] {
        &self.parents
    }

    /// Depth of each row (0 for the anchor): RoPE offset and conv taps.
    pub(in crate::decoder) fn depths(&self) -> &[usize] {
        &self.depths
    }

    /// Ancestor mask of each row: bit `j` set if row `j` is the row
    /// itself or one of its ancestors (rows visible to attention).
    pub(in crate::decoder) fn masks(&self) -> &[u32] {
        &self.masks
    }

    /// Child of `node` carrying `token`, if it exists (at most one: the
    /// candidates of a position are distinct).
    pub(in crate::decoder) fn child(&self, node: usize, token: usize) -> Option<usize> {
        (node + 1..self.len()).find(|&row| self.parents[row] == node && self.tokens[row] == token)
    }

    /// Path accepted from the root according to `targets` (argmax of each row):
    /// we descend to the child whose token equals the target of the current node.
    /// Returns the rows of the path (root included); the target of the last node is
    /// the next token. No stop or stop token handling: the generation loop
    /// applies its own while walking [`Self::child`].
    #[cfg(test)]
    pub(in crate::decoder) fn accepted_path(&self, targets: &[usize]) -> Vec<usize> {
        let mut path = vec![0];
        let mut node = 0;
        while let Some(child) = targets.get(node).and_then(|&t| self.child(node, t)) {
            path.push(child);
            node = child;
        }
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic synthetic lattice: `k` candidates per position, pseudo-random
    /// scores depending on the position, the previous token and the candidate.
    fn lattice(
        positions: usize,
        k: usize,
        seed: u64,
    ) -> (Vec<Vec<usize>>, impl Fn(usize, usize) -> Vec<f32>) {
        let candidates = (0..positions)
            .map(|p| (0..k).map(|c| 100 * (p + 1) + c).collect())
            .collect();
        let score = move |p: usize, prev: usize| {
            (0..k)
                .map(|c| {
                    let mut x = seed ^ ((p as u64) << 40) ^ ((prev as u64) << 16) ^ c as u64;
                    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    x ^= x >> 29;
                    (x % 1000) as f32 / 100.0
                })
                .collect()
        };
        (candidates, score)
    }

    fn check_topology(tree: &DFlashTree) {
        for row in 1..tree.len() {
            let parent = tree.parents()[row];
            assert!(parent < row, "parent {parent} after row {row}");
            assert_eq!(tree.depths()[row], tree.depths()[parent] + 1);
            assert_eq!(tree.masks()[row], tree.masks()[parent] | (1 << row));
        }
    }

    #[test]
    fn chain_tree_is_causal() -> Result<()> {
        let tree = DFlashTree::chain(7, &[1, 2, 3])?;
        assert_eq!(tree.tokens(), &[7, 1, 2, 3]);
        assert_eq!(tree.parents(), &[0, 0, 1, 2]);
        assert_eq!(tree.depths(), &[0, 1, 2, 3]);
        assert_eq!(tree.masks(), &[0b1, 0b11, 0b111, 0b1111]);
        assert_eq!(tree.accepted_path(&[1, 2, 9, 0]), vec![0, 1, 2]);
        assert_eq!(tree.accepted_path(&[1, 2, 3, 4]), vec![0, 1, 2, 3]);
        assert_eq!(tree.accepted_path(&[5, 2, 3, 4]), vec![0]);
        Ok(())
    }

    /// A single dominant branch (very peaked scores): the best-first tree
    /// becomes the selector's greedy chain again.
    #[test]
    fn peaked_lattice_degenerates_to_greedy_chain() -> Result<()> {
        let candidates: Vec<Vec<usize>> = (0..5).map(|p| vec![10 + p, 20 + p, 30 + p]).collect();
        let tree = DFlashTree::best_first(1, &candidates, 5, 8, |_, _| Ok(vec![0.0, 50.0, -3.0]))?;
        assert_eq!(tree, DFlashTree::chain(1, &[20, 21, 22, 23, 24])?);
        Ok(())
    }

    #[test]
    fn budget_and_depth_are_respected() -> Result<()> {
        let (candidates, score) = lattice(8, 16, 3);
        for budget in [1, 4, 8, 15] {
            for max_depth in [1, 2, 8, 20] {
                let tree = DFlashTree::best_first(5, &candidates, budget, max_depth, |p, prev| {
                    Ok(score(p, prev))
                })?;
                assert_eq!(tree.len(), budget + 1, "budget {budget} depth {max_depth}");
                check_topology(&tree);
                let deepest = tree.depths().iter().copied().max().unwrap_or(0);
                assert!(deepest <= max_depth.min(8));
                // Distinct siblings: a given token appears only once under a parent.
                for row in 1..tree.len() {
                    assert_eq!(
                        tree.child(tree.parents()[row], tree.tokens()[row]),
                        Some(row)
                    );
                }
            }
        }
        // Depth 1 with 3 candidates: the tree stops at 3 nodes.
        let (small, score) = lattice(4, 3, 1);
        let tree = DFlashTree::best_first(5, &small, 8, 1, |p, prev| Ok(score(p, prev)))?;
        assert_eq!(tree.len(), 4);
        assert!(DFlashTree::best_first(5, &small, 32, 4, |p, prev| Ok(score(p, prev))).is_err());
        Ok(())
    }

    /// Score ties: broken by candidate rank (smallest first),
    /// result stable from one call to the next.
    #[test]
    fn ties_break_on_candidate_rank() -> Result<()> {
        let candidates: Vec<Vec<usize>> = (0..3).map(|p| vec![10 + p, 20 + p, 30 + p]).collect();
        let tree = DFlashTree::best_first(1, &candidates, 3, 3, |_, _| Ok(vec![1.0; 3]))?;
        // The three children of the anchor (log 1/3) beat any grandchild (log 1/9).
        assert_eq!(tree.tokens(), &[1, 10, 20, 30]);
        assert_eq!(tree.parents(), &[0, 0, 0, 0]);
        let again = DFlashTree::best_first(1, &candidates, 3, 3, |_, _| Ok(vec![1.0; 3]))?;
        assert_eq!(tree, again);
        Ok(())
    }

    /// Same token under two different histories: two distinct nodes.
    #[test]
    fn duplicate_tokens_keep_their_history() -> Result<()> {
        let candidates = vec![vec![4, 5], vec![4, 5]];
        let tree = DFlashTree::best_first(1, &candidates, 6, 2, |_, _| Ok(vec![0.0, 0.0]))?;
        assert_eq!(tree.len(), 7);
        check_topology(&tree);
        let fours = (1..tree.len())
            .filter(|&row| tree.tokens()[row] == 4)
            .count();
        assert_eq!(fours, 3);
        assert_eq!(tree.accepted_path(&[5, 0, 4]).len(), 3);
        Ok(())
    }

    /// Brute force: the accepted path is the longest prefix of the
    /// `truth` continuation present in the tree, for random trees and
    /// continuations.
    #[test]
    fn accepted_path_is_longest_prefix_in_tree() -> Result<()> {
        for seed in 0..40u64 {
            let (candidates, score) = lattice(6, 4, seed);
            let tree = DFlashTree::best_first(9, &candidates, 10, 6, |p, prev| Ok(score(p, prev)))?;
            check_topology(&tree);
            let truth: Vec<usize> = (0..6)
                .map(|p| candidates[p][((seed as usize) * 7 + p * 3) % 4])
                .collect();
            // Targets per row: the row at depth d predicts truth[d].
            let targets: Vec<usize> = tree
                .depths()
                .iter()
                .map(|&d| truth.get(d).copied().unwrap_or(usize::MAX))
                .collect();
            let path = tree.accepted_path(&targets);
            let prefix_in_tree = |len: usize| {
                (1..tree.len()).any(|row| {
                    let mut tokens = Vec::new();
                    let mut node = row;
                    while node != 0 {
                        tokens.push(tree.tokens()[node]);
                        node = tree.parents()[node];
                    }
                    tokens.reverse();
                    tokens.len() == len && tokens[..] == truth[..len]
                })
            };
            let longest = (1..=6).rev().find(|&len| prefix_in_tree(len)).unwrap_or(0);
            assert_eq!(path.len() - 1, longest, "seed {seed}");
        }
        Ok(())
    }

    /// Offline replay of the `SARAGOSSA_RUST_DFLASH_TREE_TRACE` traces (JSONL):
    /// tokens per tour of the observed chain and of the best-first tree at budget
    /// B, with the same rule as the reference analysis (truth = greedy output,
    /// censored tours at the end ignored). `SARAGOSSA_RUST_DFLASH_TREE_REPLAY` lists
    /// the traces separated by `:`; without it, the test does nothing.
    #[test]
    #[ignore = "DFlash traces required (SARAGOSSA_RUST_DFLASH_TREE_REPLAY)"]
    fn replay_traces_tokens_per_tour() -> Result<()> {
        let Some(paths) = crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_TREE_REPLAY") else {
            eprintln!("skip DFlash tree replay: SARAGOSSA_RUST_DFLASH_TREE_REPLAY missing");
            return Ok(());
        };
        let as_usize = |value: &serde_json::Value| -> Vec<usize> {
            value
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .filter_map(serde_json::Value::as_u64)
                        .filter_map(|v| usize::try_from(v).ok())
                        .collect()
                })
                .unwrap_or_default()
        };
        for path in paths.split(':').filter(|path| !path.is_empty()) {
            let text = std::fs::read_to_string(path).map_err(|source| InferError::Io {
                path: path.into(),
                source,
            })?;
            let lines = text
                .lines()
                .map(serde_json::from_str::<serde_json::Value>)
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|error| InferError::Config(format!("trace {path}: {error}")))?;
            let Some((last, tours)) = lines.split_last() else {
                continue;
            };
            let generated = as_usize(&last["generated"]);
            let budgets = [8usize, 10, 12, 15];
            let mut chain = 0usize;
            let mut trees = [0usize; 4];
            let mut counted = 0usize;
            for tour in tours {
                let anchor_index = tour["anchor_index"].as_u64().unwrap_or(0) as usize;
                let drafts = as_usize(&tour["drafts"]);
                let candidates: Vec<Vec<usize>> = tour["candidates"]
                    .as_array()
                    .map(|rows| rows.iter().map(as_usize).collect())
                    .unwrap_or_default();
                let lattice: Vec<Vec<f32>> = tour["scores"]
                    .as_array()
                    .map(|rows| {
                        rows.iter()
                            .map(|row| {
                                row.as_array()
                                    .map(|v| {
                                        v.iter()
                                            .filter_map(|x| x.as_f64())
                                            .map(|x| x as f32)
                                            .collect()
                                    })
                                    .unwrap_or_default()
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let positions = candidates.len();
                if anchor_index + positions >= generated.len() || drafts.len() != positions {
                    continue;
                }
                let truth = &generated[anchor_index + 1..anchor_index + 1 + positions];
                counted += 1;
                chain += drafts.iter().zip(truth).take_while(|(d, t)| d == t).count() + 1;
                let anchor = generated[anchor_index];
                for (slot, &budget) in budgets.iter().enumerate() {
                    let tree = DFlashTree::best_first(
                        anchor,
                        &candidates,
                        budget,
                        positions,
                        |p, prev| {
                            let k = candidates[p].len();
                            let start = if p == 0 {
                                0
                            } else {
                                k * candidates[p - 1]
                                    .iter()
                                    .position(|&t| t == prev)
                                    .ok_or_else(|| {
                                        InferError::Dimension(format!(
                                            "previous {prev} missing (position {p})"
                                        ))
                                    })?
                            };
                            Ok(lattice[p][start..start + k].to_vec())
                        },
                    )?;
                    let targets: Vec<usize> = tree
                        .depths()
                        .iter()
                        .map(|&d| truth.get(d).copied().unwrap_or(usize::MAX))
                        .collect();
                    trees[slot] += tree.accepted_path(&targets).len();
                }
            }
            let mean = |total: usize| total as f64 / counted.max(1) as f64;
            let gains = budgets
                .iter()
                .zip(trees)
                .map(|(budget, total)| {
                    format!(
                        "B={budget} {:.3} ({:+.1} %)",
                        mean(total),
                        100.0 * (mean(total) / mean(chain) - 1.0)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!(
                "{path}: {counted} tours, chain {:.3} tokens/tour, {gains}",
                mean(chain)
            );
        }
        Ok(())
    }
}
