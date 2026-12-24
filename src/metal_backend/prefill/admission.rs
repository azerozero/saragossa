//! Resident prefill checks independent of the encoder and its buffers.

use crate::{InferError, Result};

pub(super) fn validate_input(
    (rows, hidden_dim): (usize, usize),
    (seq, expected_hidden): (usize, usize),
    layers: usize,
    start: usize,
    prefix_layers: Option<usize>,
    extend_supported: bool,
) -> Result<()> {
    if rows.checked_add(start) != Some(seq) || hidden_dim != expected_hidden {
        return Err(InferError::Dimension(format!(
            "resident prefill input=[{rows},{hidden_dim}] after {start}, spec seq={seq} hidden={expected_hidden}"
        )));
    }
    if layers == 0 || rows == 0 {
        return Err(InferError::Config(
            "resident prefill without layer or without token".into(),
        ));
    }
    if prefix_layers.is_some_and(|count| count != layers) || (start > 0 && !extend_supported) {
        return Err(InferError::Config(
            "resident prefill extended out of scope".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_decision(
    noncausal: bool,
    rows: usize,
    chunks: usize,
    prefix_rows: Option<usize>,
    needs_cache: bool,
    segments: &[usize],
    captures: &[usize],
) -> Result<()> {
    if noncausal && (chunks != 1 || prefix_rows.unwrap_or(0) != 0 || needs_cache) {
        return Err(InferError::Config(
            "non-causal decision: whole prefill without required cache".into(),
        ));
    }
    // Packed sequences each own their state and exclude even a zero-row prefix.
    if !segments.is_empty()
        && (!noncausal
            || segments.contains(&0)
            || segments.iter().sum::<usize>() != rows
            || prefix_rows.is_some()
            || !captures.is_empty())
    {
        return Err(InferError::Config(
            "packed decision: non-empty sequences covering a whole prefill".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_captures(ids: &[usize], layers: usize) -> Result<()> {
    if let Some(bad) = ids.iter().find(|&&id| id >= layers) {
        return Err(InferError::Config(format!(
            "resident prefill capture layer {bad} outside the {layers} layers"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_admission_checks_input_before_prefix() {
        let validate = |rows, start, layers, prefix, extend| {
            validate_input((rows, 8), (5, 8), layers, start, prefix, extend)
        };
        assert!(validate(5, 0, 2, None, false).is_ok());
        assert!(validate(3, 2, 2, Some(2), true).is_ok());
        assert!(validate(3, 2, 2, Some(1), true).is_err());
        assert!(validate(3, 2, 2, Some(2), false).is_err());
        assert!(validate(0, 5, 2, Some(2), true).is_err());
        assert!(validate(5, 0, 0, None, true).is_err());
        assert!(matches!(
            validate(usize::MAX, 6, 0, Some(1), false),
            Err(InferError::Dimension(_))
        ));
        assert!(validate_input((5, 7), (5, 8), 2, 0, None, true).is_err());
    }

    #[test]
    fn prefill_admission_keeps_packed_sequences_independent() {
        let check = |noncausal, chunks, prefix, cache, segments: &[usize], captures: &[usize]| {
            validate_decision(noncausal, 5, chunks, prefix, cache, segments, captures)
        };
        assert!(check(false, 2, Some(1), true, &[], &[0]).is_ok());
        assert!(check(true, 1, Some(0), false, &[], &[0]).is_ok());
        assert!(check(true, 1, None, false, &[2, 3], &[]).is_ok());
        assert!(check(true, 2, None, false, &[], &[]).is_err());
        assert!(check(true, 1, Some(1), false, &[], &[]).is_err());
        assert!(check(true, 1, None, true, &[], &[]).is_err());
        assert!(check(false, 1, None, false, &[5], &[]).is_err());
        assert!(check(true, 1, Some(0), false, &[5], &[]).is_err());
        assert!(check(true, 1, None, false, &[5], &[0]).is_err());
        assert!(check(true, 1, None, false, &[5, 0], &[]).is_err());
        assert!(check(true, 1, None, false, &[2, 2], &[]).is_err());
    }

    #[test]
    fn prefill_admission_checks_only_capture_bounds() {
        assert!(validate_captures(&[], 2).is_ok());
        assert!(validate_captures(&[1, 0, 1], 2).is_ok());
        assert!(matches!(
            validate_captures(&[0, 2], 2),
            Err(InferError::Config(_))
        ));
    }
}
