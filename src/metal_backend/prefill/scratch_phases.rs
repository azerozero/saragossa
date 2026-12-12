//! Storage shared between prefill temporaries with disjoint lifetimes.
//!
//! The cache keeps its key (label, length, element, namespace): only
//! requests of the same size share an MTLBuffer, always at offset zero.
//! No rounding, no maximal allocation, no kernel or dispatch change.
//!
//! Proof of the last reads in `global_attention` and `resident`:
//!
//! | Storage | Full attention | Linear attention | After attention |
//! |---|---|---|---|
//! | Q_CONTEXT | Q → RoPE, then context → gate/O | Z → RMS gate | - |
//! | ROPE_GATED | Q RoPE → attention, then gated context → O | gated → O | - |
//! | GATE | gate → gated context | Y → RMS gate | - |
//! | OUTPUT | O → residual/postnorm | O → residual/postnorm | MLP down → add |
//! | NORM | normed input → QKV projections | normed input → projections | postnorm → MLP |
//!
//! The two attention branches are exclusive. In each, the next first
//! write already depends on the result of the previous last reader:
//! Q → RoPE → attention → context → gate; projections → O → postnorm → MLP.
//! No dependency is therefore introduced between independent dispatches. The
//! encoders of `resident` are serial (`new_compute_command_encoder`); the
//! existing barriers stay intact. Per-pass profiling uses either
//! these same encoders, or successive encoders of the same command buffer,
//! or one commit/wait per section. No concurrent encoder uses these
//! labels; the GDN batch helper only has the resident prefill as a caller.
//!
//! Keeping a clone of the Buffer in `owned_buffers` preserves its lifetime,
//! not its values: no deferred read of these temporaries is encoded.
//! The ping-pong outputs, the `attention_state` residual, the KV and the SSM/
//! conv states stay distinct. DFlash copies the ping-pong after the tail; the MTP
//! seeding reads it after all the layers. `last_row_only` copies this same buffer
//! and `kv_only` skips attention/tail without reading O. Neither the captures, nor the
//! prefixes, nor the returned shared views retain these five storages.
//!
//! The last chunk reuses the capacities through `scratch_len_for_rows`; the
//! kernels keep writing/reading only their active rows. The other
//! shapes and namespaces stay isolated. Decode and the generic bf16
//! conversions keep their labels: no work is added on their path.
//!
//! For Qwen3.8-27B (H=5120, Q=6144, C=4079), the logical gain is
//! `4*C*(5*Q+3*H) = 751_841_280` bytes: the reference total goes from
//! 2.534332 GB to 1.782491 GB. This computation measures neither physical residency nor
//! throughput. The GDN QKV/conv of different size and the bf16 MLP stay
//! separate: sharing them would require new capacities/views, and an additional
//! proof for the generic kernels and their callers.

pub(in crate::metal_backend) const PHASE_Q_CONTEXT: &str = "resident_phase_q_context_z";
pub(in crate::metal_backend) const PHASE_ROPE_GATED: &str = "resident_phase_rope_gated";
pub(in crate::metal_backend) const PHASE_GATE: &str = "resident_phase_gate_y";
pub(in crate::metal_backend) const PHASE_OUTPUT: &str = "resident_phase_output_down";
pub(in crate::metal_backend) const PHASE_NORM: &str = "resident_phase_norm";

/// Allocation oracle only: the phases, kernels and dispatches stay those
/// of the resident prefill. No extra branching or state in production.
#[cfg(test)]
pub(super) mod test_support {
    use super::*;
    use crate::metal_backend::*;
    use std::cell::RefCell;

    pub(crate) struct PhaseAllocation {
        pub label: &'static str,
        pub requested: usize,
        // Keeping the buffers prevents an address from being reused in
        // the separate oracle and allows inspecting the real storage mode.
        pub buffer: Buffer,
    }

    struct Trace {
        distinct: bool,
        allocations: Vec<PhaseAllocation>,
    }

    thread_local! {
        static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    }

    pub(crate) fn with_phase_allocations<R>(
        distinct: bool,
        run: impl FnOnce() -> R,
    ) -> (R, Vec<PhaseAllocation>) {
        struct Restore(Option<Trace>);
        impl Drop for Restore {
            fn drop(&mut self) {
                TRACE.with(|trace| trace.replace(self.0.take()));
            }
        }
        let _restore = Restore(TRACE.with(|trace| {
            trace.replace(Some(Trace {
                distinct,
                allocations: Vec::new(),
            }))
        }));
        let result = run();
        let allocations = TRACE.with(|trace| {
            std::mem::take(
                &mut trace
                    .borrow_mut()
                    .as_mut()
                    .expect("invariant: trace active within its scope")
                    .allocations,
            )
        });
        (result, allocations)
    }

    pub(in crate::metal_backend) fn allocate_phase_scratch_for_test(
        executor: &MetalExecutor,
        len: usize,
        label: &'static str,
    ) -> Option<Result<Buffer>> {
        if ![
            PHASE_Q_CONTEXT,
            PHASE_ROPE_GATED,
            PHASE_GATE,
            PHASE_OUTPUT,
            PHASE_NORM,
        ]
        .contains(&label)
        {
            return None;
        }
        TRACE.with(|trace| {
            let mut trace = trace.borrow_mut();
            let trace = trace.as_mut()?;
            Some((|| {
                let buffer = if trace.distinct {
                    executor
                        .device
                        .new_buffer(byte_len::<f32>(len)?, scratch_resource_options())
                } else {
                    executor.scratch_buffer_with_options(
                        len,
                        MetalBufferElement::F32,
                        label,
                        scratch_resource_options(),
                    )?
                };
                trace.allocations.push(PhaseAllocation {
                    label,
                    requested: len,
                    buffer: buffer.clone(),
                });
                Ok(buffer)
            })())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_backend::*;

    #[test]
    fn prefill_phase_scratch_budget_27b() {
        let rows = 261_000_usize.div_ceil(261_000_usize.div_ceil(4096));
        let (h, q) = (5120, 6144);
        // Three GDN Q + two full-attention Q + two H outputs and one
        // H norm disappear. The other allocations stay unchanged.
        let before = rows * (8 * q + 5 * h) * 4;
        let after = rows * (3 * q + 2 * h) * 4;
        assert_eq!(rows, 4079);
        assert_eq!(before - after, rows * (5 * q + 3 * h) * 4);
        assert_eq!(before - after, 751_841_280);
    }

    /// Same storage rewritten three times in a serial encoder, with no added barrier:
    /// each phase publishes its result before the next rewrite.
    /// Compares the bits to RMS runs in all-distinct buffers.
    #[test]
    fn prefill_phase_reuse_is_bit_exact_without_weights() -> Result<()> {
        for private in [false, true] {
            with_private_scratch_override(private, check_phase_reuse)?;
        }
        Ok(())
    }

    fn check_phase_reuse() -> Result<()> {
        let executor = match MetalExecutor::new() {
            Ok(executor) => executor,
            Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
            Err(error) => return Err(error),
        };
        let labels = [
            PHASE_Q_CONTEXT,
            PHASE_ROPE_GATED,
            PHASE_GATE,
            PHASE_OUTPUT,
            PHASE_NORM,
        ];
        let (capacity, width) = (17, 64);
        let weights = executor.uncached_f32_buffer(width, "phase_test_norm")?;
        write_f32_buffer(&weights, &vec![1.0; width])?;
        let buffers = labels
            .iter()
            .map(|label| executor.private_f32_buffer(capacity * width, label))
            .collect::<Result<Vec<_>>>()?;
        let (entries, bytes) = executor.scratch_buffer_stats()?;
        assert_eq!(entries, labels.len());
        assert_eq!(bytes, (labels.len() * capacity * width * 4) as u64);

        let command = executor.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let mut results = Vec::new();
        let mut inputs = Vec::new();
        for (slot, label) in labels.iter().enumerate() {
            for phase in 0..3 {
                // The last phase simulates the shorter last chunk.
                let rows = if phase == 2 { capacity - 1 } else { capacity };
                let _rows = enter_scratch_row_capacity(rows, capacity);
                let shared = executor.private_f32_buffer(rows * width, label)?;
                assert_eq!(shared.as_ptr(), buffers[slot].as_ptr());
                let values = (0..rows * width)
                    .map(|i| ((i * 17 + phase * 31 + slot * 7) % 257) as f32 / 128.0 - 1.0)
                    .collect::<Vec<_>>();
                // Uploads must not reuse a memoized label:
                // all these inputs are consumed after the same commit.
                let input = executor.uncached_f32_buffer(values.len(), "phase_test_input")?;
                write_f32_buffer(&input, &values)?;
                let saved = executor.uncached_f32_buffer(rows * width, "phase_test_saved")?;
                let reference =
                    executor.uncached_f32_buffer(rows * width, "phase_test_reference")?;
                executor.encode_rms_norm_rows(
                    encoder, &input, &weights, &shared, rows, width, 1.0e-6,
                )?;
                executor.encode_copy(encoder, &shared, &saved, rows * width)?;
                executor.encode_rms_norm_rows(
                    encoder, &input, &weights, &reference, rows, width, 1.0e-6,
                )?;
                inputs.push(input);
                results.push((saved, reference, rows * width));
            }
        }
        guard.end();
        commit_and_wait(command)?;
        assert_eq!(executor.scratch_buffer_stats()?, (entries, bytes));
        for (saved, reference, len) in results {
            let bits = |buffer: &BufferRef| -> Result<Vec<u32>> {
                Ok(read_f32_buffer(buffer, len)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            assert_eq!(bits(&saved)?, bits(&reference)?);
        }
        // Neither another size nor another stream may reuse the slot.
        let different = executor.private_f32_buffer(capacity * width + 1, PHASE_NORM)?;
        assert_ne!(different.as_ptr(), buffers[4].as_ptr());
        let _namespace = install_scratch_namespace(771);
        let other_stream = executor.private_f32_buffer(capacity * width, PHASE_NORM)?;
        assert_ne!(other_stream.as_ptr(), buffers[4].as_ptr());
        Ok(())
    }
}
