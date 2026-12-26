//! Failure-only replay outside the seven- and three-dispatch measurements.

use super::*;

/// Bypass both scratch lookups at readback. Run just the producers with
/// the captured routing inputs, then read their actual destinations before
/// either down kernel can run. A second poison distinguishes a skipped store
/// from a repeatable numerical difference.
pub(super) fn hidden(
    ex: &MetalExecutor,
    op: Decode<'_>,
    rows: usize,
    old: &[Vec<u32>],
    new: &[Vec<u32>],
    i: usize,
) -> Result<()> {
    const SECOND: u32 = 0x7fc0_beef;
    if old[1].iter().any(|&id| id >= 256) {
        eprintln!("Cannot replay gather with out-of-range expert IDs");
        return Ok(());
    }
    let slots = rows * 8;
    let n = slots * 512;
    let ids = ex.buffer_from_slice(&old[1], "replay indices")?;
    let gathered = guarded(ex, n)?;
    let gate = guarded(ex, n)?;
    let up = guarded(ex, n)?;
    let split = guarded(ex, n)?;
    let mut pool = ScratchPool::default();
    let scratch = Scratch::new(ex, rows, Some(&mut pool))?;
    write_u32_buffer(&scratch.logits, &new[0])?;
    write_u32_buffer(&scratch.hidden, &vec![SECOND; n])?;
    let w = &op.weights.stacked;
    let mut owned = Vec::new();
    submit(ex, |enc| {
        assert!(ex.encode_gather_gate_up_swiglu(
            enc, &mut owned, op.input, rows, &w.gate, &w.up, &ids, slots, &gathered,
        )?);
        op.fixture(ex, enc, &scratch, true)?;
        // The standalone SwiGLU has no runtime activation choice. Compare it
        // on the same GPU, without approximating exp or simd_sum on the host.
        for (weight, dst) in [(&w.gate, &gate), (&w.up, &up)] {
            ex.encode_gather_matmul(enc, &mut owned, op.input, rows, weight, &ids, slots, dst)?;
        }
        ex.encode_swiglu(enc, &mut owned, &gate, &up, &split, n)
    })?;
    let reference = read_u32_buffer(&gathered, n)?;
    let folded = read_u32_buffer(&scratch.hidden, n)?;
    let split = read_u32_buffer(&split, n)?;
    let slot = i / 512;
    eprintln!(
        "hidden row={} rank={} expert={} col={} unwritten legacy_replay={} folded={} folded_replay={}",
        slot / 8,
        slot % 8,
        old[1][slot],
        i % 512,
        reference.iter().filter(|&&v| v == GUARD).count(),
        new[4].iter().filter(|&&v| v == GUARD).count(),
        folded.iter().filter(|&&v| v == SECOND).count(),
    );
    eprintln!(
        "legacy snapshot -> gather only: {}",
        difference(&old[4], &reference)
    );
    eprintln!(
        "folded snapshot -> select only: {}",
        difference(&new[4], &folded)
    );
    eprintln!(
        "gather only -> select only: {}",
        difference(&reference, &folded)
    );
    eprintln!(
        "split gate={:#010x} up={:#010x} swiglu={:#010x}, gather -> split: {}, select -> split: {}",
        read_u32_buffer(&gate, n)?[i],
        read_u32_buffer(&up, n)?[i],
        split[i],
        difference(&reference, &split),
        difference(&folded, &split),
    );
    Ok(())
}
