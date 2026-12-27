//! Batch the independent MTP history writes of a completed trunk chunk.

use metal::{BufferRef, ComputeCommandEncoderRef};

use super::super::super::hc::{encode_hc_seed_rows, encode_mtp_add_streams, HcDims};
use super::super::super::ple::encode_rms_norm_1p_rows;
use super::super::MtpWork;
use super::{
    zeros, Brick, FlashNextSession, LayerState, MixerWeights, PrefillProfile, QsaRowsLayer,
    RowBuffers,
};
use crate::metal_backend::observer::StageEncoder;
use crate::metal_backend::{post_dispatch_barrier, write_u32_buffer};
use crate::{InferError, Result};

impl FlashNextSession {
    /// Gather all successor embeddings once. Only the last pair needs the
    /// complete layer. Its attention must see every preceding seed write.
    pub(in crate::decode_resident::flash_next::session) fn mtp_seed_chunk(
        &mut self,
        residuals: &BufferRef,
        tokens: &[usize],
        spare: Option<(&RowBuffers, &BufferRef)>,
        profile: &mut impl PrefillProfile,
    ) -> Result<()> {
        let count = tokens.len();
        if count == 0
            || !crate::runtime_flags::qwen4_mtp_seed_state_only()
            || !crate::runtime_flags::qwen4_mtp_seed_batched()
            || self.weights.embedding.is_none()
            || !self.weights.mtp.as_ref().is_some_and(|weights| {
                self.executor
                    .uses_replicated_qmv(&weights.fc_hidden, self.hc_dims.hc)
            })
        {
            return self.mtp_seed_per_row(residuals, tokens, profile);
        }

        let base = self.mtp_history_start()?;
        let width = self.hc_dims.width();
        let hidden = self.hc_dims.hidden;
        let bytes = std::mem::size_of::<f32>();
        if count > self.capacity.saturating_sub(base)
            || count > residuals.length() as usize / bytes / width
            || tokens.iter().any(|&id| id >= self.ckpt.config.vocab)
        {
            return Err(InferError::Shape("invalid MTP seed chunk".into()));
        }
        let rows = count - 1;
        // The completed trunk no longer reads Q|gate or gated attention.
        // Seed projects only K, V and the index key, leaving both free through
        // the final row copy. Replay and prefix restore have no row workspace.
        let reuse = |slot: usize, words: usize| {
            spare
                .map(|(buffers, _)| &buffers.qsa[slot])
                .filter(|b| b.length() as usize / bytes >= words)
                .cloned()
                .unwrap_or_else(|| zeros(&self.executor, words))
        };
        let indices = reuse(4, count);
        let ids: Vec<_> = tokens.iter().map(|&id| id as u32).collect();
        write_u32_buffer(&indices, &ids)?;
        let embeddings = reuse(0, count * hidden);
        self.submit_mtp_history(base, profile, |session, encoders| {
            let encoder = encoders.at(Brick::Hc)?.raw();
            session.gather_seed_embeddings(encoder, &indices, &embeddings, count)?;
            if rows > 0 {
                let (buffers, input) = spare
                    .ok_or_else(|| InferError::Shape("missing MTP seed row scratch".into()))?;
                if rows > input.length() as usize / bytes / width {
                    return Err(InferError::Shape("short MTP seed row scratch".into()));
                }
                session.encode_seed_fc(encoder, buffers, residuals, &embeddings, input, rows)?;
                session.encode_seed_mixer(encoder, buffers, input, rows)?;
            }

            let last = session
                .mtp
                .as_ref()
                .ok_or_else(|| InferError::Config("MTP buffers missing".into()))?;
            for (source, target, stride) in [
                (residuals, &last.h[0], width),
                (&*embeddings, &last.embed, hidden),
            ] {
                session.executor.encode_copy_with_offsets(
                    encoder,
                    source,
                    (rows * stride * bytes) as u64,
                    target,
                    0,
                    stride,
                )?;
            }
            post_dispatch_barrier(encoder);
            session.encode_mtp(encoders, base + rows, MtpWork::Residual)
        })
    }

    pub(super) fn gather_seed_embeddings(
        &self,
        encoder: &ComputeCommandEncoderRef,
        indices: &BufferRef,
        embeddings: &BufferRef,
        count: usize,
    ) -> Result<()> {
        let table = self
            .weights
            .embedding
            .as_ref()
            .ok_or_else(|| InferError::Config("MTP embedding table missing".into()))?;
        self.executor.encode_embeddings_from_indices_scaled(
            encoder,
            table,
            indices,
            embeddings,
            self.hc_dims.hidden,
            count,
            1.0,
            false,
        )?;
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(super) fn encode_seed_mixer(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &RowBuffers,
        input: &BufferRef,
        rows: usize,
    ) -> Result<()> {
        let weights = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| InferError::Config("MTP weights missing".into()))?;
        encode_hc_seed_rows(
            &self.kernels,
            &self.executor,
            encoder,
            &weights.layer.attn_hc,
            &buffers.hc,
            self.hc_dims,
            rows,
            input,
            &buffers.x,
        )?;
        let (MixerWeights::Full(qsa), Some(LayerState::Full(full))) =
            (&weights.layer.mixer, self.states.last_mut())
        else {
            return Err(InferError::Config("MTP seed requires a QSA layer".into()));
        };
        let indexer = qsa
            .indexer
            .as_ref()
            .ok_or_else(|| InferError::Config("MTP seed: QSA indexer missing".into()))?;
        let (kv, state) = &mut **full;
        let [_, k, v, key, _] = &buffers.qsa;
        QsaRowsLayer {
            arena: &self.arena,
            kernels: &self.kernels,
            executor: &self.executor,
            kv,
            weights: qsa,
            indexer,
            state,
            dims: self.qsa_dims,
            idx: self.indexer_dims,
            is_verify: false,
        }
        .encode_seed(encoder, &buffers.qsa_rows, &buffers.x, [k, v, key], rows)?;
        #[cfg(test)]
        {
            self.mtp_seed_state_rows += rows;
            self.mtp_seed_batched_rows += rows;
        }
        Ok(())
    }

    /// The two width-sized HC temporaries and the two hidden-sized branch
    /// buffers are dead until HC mixing. Only the sum in the idle ping-pong
    /// buffer crosses that boundary. The trunk residual stays immutable.
    pub(super) fn encode_seed_fc(
        &self,
        encoder: &ComputeCommandEncoderRef,
        buffers: &RowBuffers,
        residuals: &BufferRef,
        embeddings: &BufferRef,
        input: &BufferRef,
        rows: usize,
    ) -> Result<()> {
        let weights = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| InferError::Config("MTP weights missing".into()))?;
        let dims = self.hc_dims;
        let (e_normed, fe) = (&buffers.x, &buffers.branch);
        let (h_normed, fh) = (&buffers.hc.normed, &buffers.hc.up);
        encode_rms_norm_1p_rows(
            &self.kernels,
            encoder,
            embeddings,
            &weights.norm_embedding,
            e_normed,
            HcDims { hc: 1, ..dims },
            rows,
        );
        encode_rms_norm_1p_rows(
            &self.kernels,
            encoder,
            residuals,
            &weights.norm_hidden,
            h_normed,
            dims,
            rows,
        );
        post_dispatch_barrier(encoder);
        for (lhs, weight, output, batch) in [
            (e_normed, &weights.fc_embedding, fe, rows),
            (h_normed, &weights.fc_hidden, fh, rows * dims.hc),
        ] {
            self.executor.encode_affine_qmv_rows(
                encoder,
                lhs,
                batch,
                dims.hidden,
                weight,
                output,
                0,
            )?;
        }
        post_dispatch_barrier(encoder);
        encode_mtp_add_streams(&self.kernels, encoder, dims, rows, fh, fe, input)?;
        Ok(())
    }
}
