//! Tree for row-wise verification (DFlash 2, `SARAGOSSA_RUST_DFLASH_TREE`).
//!
//! Verification encodes its rows as usual; only the kernels that
//! assume a chain (RoPE at `position + row`, causal attention, conv k4
//! over the previous rows, sequential gated-delta scan) read the tree
//! installed here for the duration of encoding. Outside that scope nothing changes. A
//! chain `parent = row - 1` gives back exactly the historical arithmetic.

use crate::{InferError, Result};
use std::cell::RefCell;
use std::rc::Rc;

/// Flattened tree topology (rows in topological order, row 0 = root).
#[derive(Debug)]
pub(crate) struct VerifyTree {
    parents: Vec<u32>,
    depths: Vec<u32>,
    masks: Vec<u32>,
}

impl VerifyTree {
    /// Validates and freezes the topology: parent strictly before each row,
    /// depth = parent depth + 1, mask = parent mask plus the
    /// row itself, at most 32 rows (`u32` mask).
    ///
    /// # Errors
    ///
    /// Returns an error if the arrays disagree or violate these invariants.
    pub(crate) fn new(parents: &[usize], depths: &[usize], masks: &[u32]) -> Result<Self> {
        let rows = parents.len();
        if rows == 0 || rows > 32 || depths.len() != rows || masks.len() != rows {
            return Err(InferError::Dimension(format!(
                "verification tree: {rows} parents, {} depths, {} masks (1..=32)",
                depths.len(),
                masks.len()
            )));
        }
        let valid = depths[0] == 0
            && masks[0] == 1
            && (1..rows).all(|row| {
                let parent = parents[row];
                parent < row
                    && depths[row] == depths[parent] + 1
                    && masks[row] == masks[parent] | (1u32 << row)
            });
        if !valid {
            return Err(InferError::Dimension(
                "verification tree: invalid topology".to_string(),
            ));
        }
        let to_u32 = |values: &[usize]| {
            values
                .iter()
                .map(|&value| {
                    u32::try_from(value).map_err(|_| {
                        InferError::Dimension("verification tree exceeds u32".to_string())
                    })
                })
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            parents: to_u32(parents)?,
            depths: to_u32(depths)?,
            masks: masks.to_vec(),
        })
    }

    /// Rows of the tree.
    pub(crate) fn rows(&self) -> usize {
        self.parents.len()
    }

    /// Parent of each row (root: 0).
    pub(crate) fn parents(&self) -> &[u32] {
        &self.parents
    }

    /// Depth of each row (root: 0).
    pub(crate) fn depths(&self) -> &[u32] {
        &self.depths
    }

    /// Ancestor mask (self included) of each row.
    pub(crate) fn masks(&self) -> &[u32] {
        &self.masks
    }

    /// Typed error if the tree does not cover exactly `rows` rows.
    pub(crate) fn check_rows(&self, rows: usize, label: &str) -> Result<()> {
        if self.rows() != rows {
            return Err(InferError::Dimension(format!(
                "{label}: tree of {} rows for {rows} encoded rows",
                self.rows()
            )));
        }
        Ok(())
    }
}

thread_local! {
    // Per thread like the other encoding scopes: verification encodes and
    // commits on the thread that installs it.
    static VERIFY_TREE: RefCell<Option<Rc<VerifyTree>>> = const { RefCell::new(None) };
}

/// Restores the previous tree on scope exit, including on panic.
pub(crate) struct VerifyTreeScope(Option<Rc<VerifyTree>>);

impl Drop for VerifyTreeScope {
    fn drop(&mut self) {
        let previous = self.0.take();
        VERIFY_TREE.with(|slot| *slot.borrow_mut() = previous);
    }
}

/// Installs `tree` for the row-wise encodings of this thread until the drop of
/// guard.
pub(crate) fn install_verify_tree_scope(tree: Rc<VerifyTree>) -> VerifyTreeScope {
    VerifyTreeScope(VERIFY_TREE.with(|slot| slot.borrow_mut().replace(tree)))
}

/// Tree installed on this thread, if there is one.
pub(crate) fn verify_tree() -> Option<Rc<VerifyTree>> {
    VERIFY_TREE.with(|slot| slot.borrow().clone())
}

thread_local! {
    // True while a greedy (argmax) verification is being encoded: the request
    // exactness policy, read by the choice of the row-wise NAX prefix.
    static VERIFY_GREEDY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Restores the previous policy on scope exit, including on panic.
pub(crate) struct VerifyGreedyScope(bool);

impl Drop for VerifyGreedyScope {
    fn drop(&mut self) {
        VERIFY_GREEDY.with(|slot| slot.set(self.0));
    }
}

thread_local! {
    // Policy of the current request (zero temperature or not), set by the
    // speculative loops: verification derives its greedy scope from it whatever
    // the head type (`Skip` under `SARAGOSSA_RUST_GPU_ARGMAX=0`).
    static REQUEST_GREEDY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Restores the previous request policy on scope exit.
pub(crate) struct RequestGreedyScope(Option<bool>);

impl Drop for RequestGreedyScope {
    fn drop(&mut self) {
        REQUEST_GREEDY.with(|slot| slot.set(self.0));
    }
}

/// Sets the greedy policy of the request (`true` at zero temperature) for
/// the verifications of this thread until the guard is dropped.
pub(crate) fn install_request_greedy_scope(greedy: bool) -> RequestGreedyScope {
    RequestGreedyScope(REQUEST_GREEDY.with(|slot| slot.replace(Some(greedy))))
}

/// Greedy policy of the current request, if a speculative loop set it.
pub(crate) fn request_greedy() -> Option<bool> {
    REQUEST_GREEDY.with(std::cell::Cell::get)
}

/// Marks the row-wise encodings of this thread as greedy (`true`) or
/// sampled (`false`) until the guard is dropped.
pub(crate) fn install_verify_greedy_scope(greedy: bool) -> VerifyGreedyScope {
    VerifyGreedyScope(VERIFY_GREEDY.with(|slot| slot.replace(greedy)))
}

/// Row-wise NAX prefix allowed for the current encoding: global flag, and
/// for a greedy verification, `SARAGOSSA_RUST_VERIFY_ROWS_NAX_GREEDY` outside
/// strict mode.
pub(crate) fn verify_rows_nax_allowed() -> bool {
    crate::runtime_flags::verify_rows_nax_enabled()
        && (!VERIFY_GREEDY.with(std::cell::Cell::get)
            || (crate::runtime_flags::verify_rows_nax_greedy_enabled() && !verify_strict_active()))
}

#[cfg(test)]
thread_local! {
    static VERIFY_STRICT_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Forces strict mode on this thread for the duration of `run` (O1 oracles).
#[cfg(test)]
pub(crate) fn with_verify_strict_override<R>(strict: bool, run: impl FnOnce() -> R) -> R {
    /// Restores the previous setting, including on panic.
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            VERIFY_STRICT_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(VERIFY_STRICT_TEST_OVERRIDE.with(|cell| cell.replace(Some(strict))));
    run()
}

/// Greedy strict verification being encoded: greedy scope installed and
/// `SARAGOSSA_RUST_VERIFY_STRICT` active.
pub(crate) fn verify_strict_active() -> bool {
    if !VERIFY_GREEDY.with(std::cell::Cell::get) {
        return false;
    }
    #[cfg(test)]
    if let Some(strict) = VERIFY_STRICT_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return strict;
    }
    crate::runtime_flags::verify_strict_enabled()
}

#[cfg(test)]
mod greedy_scope_tests {
    use super::*;

    /// The greedy scope stacks and is restored on drop.
    #[test]
    fn verify_greedy_scope_nests_and_restores() {
        let greedy = || VERIFY_GREEDY.with(std::cell::Cell::get);
        assert!(!greedy());
        {
            let _outer = install_verify_greedy_scope(true);
            assert!(greedy());
            {
                let _inner = install_verify_greedy_scope(false);
                assert!(!greedy());
            }
            assert!(greedy());
        }
        assert!(!greedy());
    }

    /// The request policy stacks, is restored, and makes strict mode
    /// active when verification derives its greedy scope from it (`Skip` head).
    #[test]
    fn request_greedy_scope_drives_strict_policy() {
        assert_eq!(request_greedy(), None);
        {
            let _request = install_request_greedy_scope(true);
            assert_eq!(request_greedy(), Some(true));
            // Same as `next_final_states_resident_verify` with a non-argmax head.
            let _verify = install_verify_greedy_scope(request_greedy().unwrap_or(false));
            assert!(with_verify_strict_override(true, verify_strict_active));
            {
                let _sampled = install_request_greedy_scope(false);
                assert_eq!(request_greedy(), Some(false));
            }
            assert_eq!(request_greedy(), Some(true));
        }
        assert_eq!(request_greedy(), None);
    }
}
