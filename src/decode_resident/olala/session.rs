//! Resident Olala session: one command buffer per token, from the embedding to the
//! chosen token.
//!
//! Each token encodes the normalized embedding (bf16 table on GPU), the 36
//! blocks ([`OlalaBlocksMetal`]) then, at the last token of a call, the
//! upstream cache roundings and bf16 lm_head followed by the argmax or the existing
//! GPU sampler; only the token id is read back. Prefill goes through
//! chunks of `chunk` tokens, one command buffer per chunk: projections as
//! matmul over all rows, causal attention and Mamba recurrence in
//! token order. Exact and default keep the per-token arithmetic. The linear
//! lever permits approximate GEMM at prefill. `chunk = 1` replays it token by token
//! (`SARAGOSSA_OLALA_PREFILL_CHUNK=1`, oracle).
//!
//! [`OlalaStateMode::Upstream`] reproduces the cache of `modeling_olala.py`
//! (`OlalaCache::new` of the reference): at the end of each call, last Mamba `k`/`x`
//! in bf16, and angle reduced mod 2π after a prefill of more than one token.
//! [`OlalaStateMode::Exact`] keeps the exact f32 states (`OlalaCache::exact`),
//! for the oracle.

use metal::{Buffer, MTLResourceOptions, NSRange};

use super::block::OlalaBlocksMetal;
use super::moe::exact_bf16;
use super::{f32_buffer, OlalaFast};
use crate::metal_backend::{
    commit_and_wait, post_dispatch_barrier, read_u32_buffer, EncoderEndGuard,
    MetalLinearWeightBuffers, MAX_SAMPLER_TOP_K,
};
use crate::olala_ref::OlalaReference;
use crate::{InferError, MemoryGuard, Result};

/// Roundings of the recurrent states between two calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OlalaStateMode {
    /// Upstream cache: Mamba `k`/`x` in bf16, angle reduced after prefill.
    Upstream,
    /// Exact f32 states: decode reproduces the full forward.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-by-layer path of the tests")
    )]
    Exact,
}

/// Parameters of the GPU sampler (temperature > 0).
#[derive(Clone, Copy, Debug)]
pub(crate) struct OlalaSampling {
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    pub(crate) seed: u64,
}

impl OlalaSampling {
    /// Top-k passed to the GPU sampler: `top_p` alone takes the maximal top-k.
    fn gpu_top_k(&self) -> usize {
        // ponytail: top_p alone goes through the maximal top-k of the GPU sampler (32);
        // CPU sampler if a client requires it.
        if self.top_k == 0 {
            MAX_SAMPLER_TOP_K
        } else {
            self.top_k
        }
    }

    /// Checks the parameters before any dispatch.
    ///
    /// # Errors
    ///
    /// Returns a config error for values outside the GPU sampler domain.
    pub(crate) fn check(&self) -> Result<()> {
        let valid = self.temperature.is_finite()
            && self.temperature > 0.0
            && self.top_p.is_finite()
            && self.top_p > 0.0
            && self.top_p <= 1.0
            && self.top_k <= MAX_SAMPLER_TOP_K;
        if valid {
            Ok(())
        } else {
            Err(InferError::Config(format!(
                "olala: sampling temperature {}, top_p {}, top_k {} out of range \
                 (top_k ≤ {MAX_SAMPLER_TOP_K}, top_p in ]0, 1])",
                self.temperature, self.top_p, self.top_k
            )))
        }
    }
}

/// Output of the last token of a call.
enum Head {
    Token(Option<(OlalaSampling, u64)>),
    #[cfg(test)]
    Logits,
}

/// Resident Olala generation session on Metal.
pub(crate) struct OlalaSession {
    pub(super) blocks: OlalaBlocksMetal,
    /// `[vocab, hidden]` bf16.
    embed: Buffer,
    lm_head: MetalLinearWeightBuffers,
    /// Embeddings `[chunk, hidden]`.
    input: Buffer,
    /// Final residual of the last token of a chunk, input of lm_head.
    last: Buffer,
    index: Buffer,
    #[cfg(test)]
    logits: Buffer,
    hidden: usize,
    vocab: usize,
    mode: OlalaStateMode,
    /// Maximum tokens per prefill command buffer.
    chunk: usize,
    /// Tokens already added, to reuse a common prefix.
    tokens: Vec<usize>,
    /// True after an error mid-call: GPU states inconsistent with
    /// `tokens`, reset required.
    dirty: bool,
}

impl OlalaSession {
    /// Loads the model of `reference` onto the GPU after admission by `guard`.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::MemoryGuard`] if the estimate exceeds the ceiling,
    /// a config error if embeddings or lm_head are not bf16, a read
    /// or Metal compilation error.
    pub(crate) fn new(
        reference: &OlalaReference,
        mode: OlalaStateMode,
        guard: &MemoryGuard,
    ) -> Result<Self> {
        Self::with_chunk(
            reference,
            mode,
            guard,
            crate::runtime_flags::olala_prefill_chunk_tokens(),
            OlalaFast::from_flags(),
        )
    }

    /// [`Self::new`] with prefill chunks of at most `chunk` tokens
    /// (1 to [`super::MAX_ROWS`]; 1 plays the prefill token by token) and
    /// the fast levers `fast` ([`OlalaFast::EXACT`]: exact kernels,
    /// oracle bit-identical to token by token).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::new`], plus a config error if `chunk`
    /// is out of bounds.
    pub(crate) fn with_chunk(
        reference: &OlalaReference,
        mode: OlalaStateMode,
        guard: &MemoryGuard,
        chunk: usize,
        fast: OlalaFast,
    ) -> Result<Self> {
        let ckpt = reference.checkpoint();
        guard
            .check_allocation(crate::qwen_loader::olala::resident_bytes_with(
                ckpt,
                fast.affine_kernels(),
            ))
            .map_err(InferError::MemoryGuard)?;
        let c = &ckpt.config;
        let bf16 = |name: &str| -> Result<Vec<u16>> {
            exact_bf16(&ckpt.floats(name)?)
                .ok_or_else(|| InferError::Config(format!("olala session: {name} bf16 expected")))
        };
        let blocks = OlalaBlocksMetal::new(reference, chunk, fast)?;
        let device = blocks.v.executor.device().clone();
        let raw = |data: &[u16]| {
            device.new_buffer_with_data(
                data.as_ptr().cast(),
                std::mem::size_of_val(data) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let embed = raw(&bf16("model.embedding.weight")?);
        let lm_head = MetalLinearWeightBuffers::DenseBf16 {
            rhs: raw(&bf16("lm_head.weight")?),
            out_dim: c.vocab,
            in_dim: c.hidden,
        };
        let executor = &blocks.v.executor;
        let input = f32_buffer(executor, &vec![0.0; chunk * c.hidden]);
        let last = f32_buffer(executor, &vec![0.0; c.hidden]);
        let index = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        #[cfg(test)]
        let logits = f32_buffer(executor, &vec![0.0; c.vocab]);
        // The GPU holds its own copies of the affine tensors.
        ckpt.clear_quant_cache();
        Ok(Self {
            blocks,
            embed,
            lm_head,
            input,
            last,
            index,
            #[cfg(test)]
            logits,
            hidden: c.hidden,
            vocab: c.vocab,
            mode,
            chunk,
            tokens: Vec::new(),
            dirty: false,
        })
    }

    /// Tokens already added to the session.
    #[cfg(test)]
    pub(crate) fn position(&self) -> usize {
        self.tokens.len()
    }

    /// Resets all states to zero.
    ///
    /// # Errors
    ///
    /// Returns an error if the reset command buffer fails.
    pub(crate) fn reset(&mut self) -> Result<()> {
        let command_buffer = self.blocks.queue.new_command_buffer().to_owned();
        let blit = command_buffer.new_blit_command_encoder();
        for buffer in self.blocks.m.reset_buffers() {
            blit.fill_buffer(buffer, NSRange::new(0, buffer.length()), 0);
        }
        blit.end_encoding();
        commit_and_wait(&command_buffer)?;
        self.blocks.v.reset();
        self.blocks.m.reset();
        self.tokens.clear();
        self.dirty = false;
        Ok(())
    }

    /// Adds `ids` (prefill if several tokens) and returns the token chosen
    /// after the last one: argmax, or GPU sampler at draw `draw`.
    ///
    /// # Errors
    ///
    /// Returns an error on an empty sequence, out-of-vocabulary token, invalid
    /// sampler or Metal failure.
    pub(crate) fn next_token(
        &mut self,
        ids: &[usize],
        sampling: Option<(OlalaSampling, usize)>,
    ) -> Result<usize> {
        let sampling =
            sampling.map(|(s, draw)| (s, crate::sampling::rng_state_for_draw(s.seed, draw)));
        self.run(ids, Head::Token(sampling))?;
        let id = read_u32_buffer(&self.index, 1)?
            .first()
            .copied()
            .ok_or_else(|| InferError::Metal("olala session: empty index".into()))?;
        Ok(id as usize)
    }

    /// Logits `[vocab]` after the last token of `ids`.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::next_token`].
    #[cfg(test)]
    pub(crate) fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.run(ids, Head::Logits)?;
        crate::metal_backend::read_f32_buffer(&self.logits, self.vocab)
    }

    /// Generates at most `max_tokens` tokens after `prompt`, reusing the
    /// tokens already in the session when `prompt` extends them; `on_token`
    /// returns false to stop. A `stop` token ends the generation
    /// (it is returned but not added to the session).
    ///
    /// # Errors
    ///
    /// Returns an error on an empty prompt or Metal failure.
    pub(crate) fn generate(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        stop: &[usize],
        sampling: Option<OlalaSampling>,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return Err(InferError::Shape("olala session: empty prompt".into()));
        }
        let reuse =
            !self.dirty && self.tokens.len() < prompt.len() && prompt.starts_with(&self.tokens);
        if !reuse {
            self.reset()?;
        }
        let mut input = prompt[self.tokens.len()..].to_vec();
        let mut out = Vec::with_capacity(max_tokens);
        for draw in 0..max_tokens {
            let token = self.next_token(&input, sampling.map(|s| (s, draw)))?;
            out.push(token);
            if stop.contains(&token) || !on_token(token) {
                break;
            }
            input = vec![token];
        }
        Ok(out)
    }

    /// Validates `ids` and the sampler before any dispatch, then plays the call;
    /// an error mid-call leaves the session dirty.
    fn run(&mut self, ids: &[usize], head: Head) -> Result<()> {
        if self.dirty {
            return Err(InferError::Config(
                "olala session: inconsistent state after an error, reset required".into(),
            ));
        }
        if ids.is_empty() {
            return Err(InferError::Shape("olala session: empty sequence".into()));
        }
        let vocab = self.vocab;
        let checked = ids
            .iter()
            .map(|&id| {
                u32::try_from(id)
                    .ok()
                    .filter(|_| id < vocab)
                    .ok_or_else(|| {
                        InferError::Shape(format!("olala session: token {id} out of vocabulary"))
                    })
            })
            .collect::<Result<Vec<u32>>>()?;
        if let Head::Token(Some((sampling, _))) = &head {
            sampling.check()?;
        }
        let result = self.play(&checked, head);
        if result.is_ok() {
            self.tokens.extend_from_slice(ids);
        } else {
            self.dirty = true;
            self.tokens.clear();
        }
        result
    }

    fn play(&mut self, ids: &[u32], head: Head) -> Result<()> {
        let prefill = ids.len() > 1;
        let mut parts = ids.chunks(self.chunk).peekable();
        let mut head = Some(head);
        while let Some(part) = parts.next() {
            let last = if parts.peek().is_none() {
                head.take().map(|h| (h, prefill))
            } else {
                None
            };
            self.pass(part, last)?;
        }
        Ok(())
    }

    /// Plays the following calls in chunks of at most `chunk` tokens (bounded
    /// by the session capacity; 1: token by token).
    #[cfg(test)]
    pub(crate) fn set_chunk(&mut self, chunk: usize) {
        let capacity = self.input.length() as usize / (4 * self.hidden);
        self.chunk = chunk.clamp(1, capacity);
    }

    /// Adds `ids` greedily like [`Self::next_token`], one command buffer
    /// per stage; GPU durations (ns) added to `acc` (`embed`, `V`, `M`,
    /// `MoE`, `lm_head`). Dotted mixer steps sum to their parent. Route tracing
    /// keeps whole mixers and tails. The result is that of `next_token`.
    #[cfg(test)]
    pub(crate) fn profile(
        &mut self,
        ids: &[usize],
        acc: &mut std::collections::BTreeMap<&'static str, u64>,
    ) -> Result<usize> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        let prefill = ids.len() > 1;
        let parts: Vec<&[u32]> = ids.chunks(self.chunk).collect();
        let input = self.input.clone();
        for (index, part) in parts.iter().enumerate() {
            let rows = part.len();
            let embed = self.embed.clone();
            *acc.entry("embed").or_default() += self.blocks.timed(|s, e| {
                s.moe.encode_embed(e, &embed, part, &input);
                Ok(())
            })?;
            let mut hidden = self.blocks.profile_layers(
                &input,
                rows,
                acc,
                self.blocks.trace_routes.is_none(),
            )?;
            if index + 1 < parts.len() {
                continue;
            }
            let (last, width, mode) = (self.last.clone(), self.hidden, self.mode);
            let (lm_head, index_buf) = (&self.lm_head, &self.index);
            *acc.entry("lm_head").or_default() += self.blocks.timed(|s, e| {
                if mode == OlalaStateMode::Upstream {
                    s.m.encode_round(e, prefill);
                }
                if rows > 1 {
                    s.v.executor.encode_copy_with_offsets(
                        e,
                        &hidden,
                        ((rows - 1) * width * 4) as u64,
                        &last,
                        0,
                        width,
                    )?;
                    post_dispatch_barrier(e);
                    hidden = last.clone();
                }
                let mut owned = Vec::new();
                s.v.executor.encode_lm_head_argmax_buffers(
                    e, &mut owned, &hidden, lm_head, index_buf, width,
                )
            })?;
        }
        self.tokens.extend(ids.iter().map(|&id| id as usize));
        let id = read_u32_buffer(&self.index, 1)?
            .first()
            .copied()
            .ok_or_else(|| InferError::Metal("olala session: empty index".into()))?;
        Ok(id as usize)
    }

    /// Recurrent states and visible KV, bits per layer (V then M).
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Result<Vec<(String, Vec<u32>)>> {
        let mut out = self.blocks.v.snapshot()?;
        out.extend(self.blocks.m.snapshot()?);
        Ok(out)
    }

    /// Simulates an error mid-call.
    #[cfg(test)]
    pub(crate) fn poison(&mut self) {
        self.dirty = true;
        self.tokens.clear();
    }

    /// One chunk of `ids` (at most `chunk` tokens) in a command buffer;
    /// `last` = `(output, prefill)` at the last chunk of the call.
    fn pass(&mut self, ids: &[u32], last: Option<(Head, bool)>) -> Result<()> {
        let command_buffer = self.blocks.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let mut owned = Vec::new();
        let input = self.input.clone();
        let rows = ids.len();
        self.blocks
            .moe
            .encode_embed(encoder, &self.embed, ids, &input);
        let mut hidden = self.blocks.encode_layers(encoder, &input, rows)?;
        if let Some((head, prefill)) = last {
            if self.mode == OlalaStateMode::Upstream {
                self.blocks.m.encode_round(encoder, prefill);
            }
            let executor = &self.blocks.v.executor;
            if rows > 1 {
                executor.encode_copy_with_offsets(
                    encoder,
                    &hidden,
                    ((rows - 1) * self.hidden * 4) as u64,
                    &self.last,
                    0,
                    self.hidden,
                )?;
                post_dispatch_barrier(encoder);
                hidden = self.last.clone();
            }
            match head {
                Head::Token(None) => executor.encode_lm_head_argmax_buffers(
                    encoder,
                    &mut owned,
                    &hidden,
                    &self.lm_head,
                    &self.index,
                    self.hidden,
                )?,
                Head::Token(Some((s, rng_state))) => {
                    if s.top_k == 0 && s.top_p >= 1.0 {
                        executor.encode_lm_head_sample_gumbel_buffers(
                            encoder,
                            &hidden,
                            &self.lm_head,
                            &self.index,
                            self.hidden,
                            s.temperature,
                            rng_state,
                            None,
                        )?;
                    } else {
                        let top_k = s.gpu_top_k();
                        executor.encode_lm_head_sample_topk_topp_buffers(
                            encoder,
                            &mut owned,
                            &hidden,
                            &self.lm_head,
                            &self.index,
                            self.hidden,
                            s.temperature,
                            s.top_p,
                            top_k,
                            rng_state,
                            None,
                        )?;
                    }
                }
                #[cfg(test)]
                Head::Logits => {
                    executor.encode_lm_head_logits_readback_buffers(
                        encoder,
                        &hidden,
                        &self.lm_head,
                        self.hidden,
                        &self.logits,
                    )?;
                }
            }
        }
        guard.end();
        commit_and_wait(&command_buffer)?;
        drop(owned);
        Ok(())
    }
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_profile_reconciles_synthetic() -> Result<()> {
    let (reference, golden) = crate::olala_ref::tests::mini();
    let ids = golden.ids("ids");
    for mode in [OlalaFast::EXACT, OlalaFast::DEFAULT, OlalaFast::ALL] {
        let open = || {
            OlalaSession::with_chunk(
                &reference,
                OlalaStateMode::Upstream,
                &MemoryGuard::disabled(),
                8,
                mode,
            )
        };
        let (mut plain, mut profiled) = (open()?, open()?);
        // Cross the mini KV window with a ragged chunk, then decode.
        for call in [&ids[..11], &ids[11..12]] {
            let mut acc = std::collections::BTreeMap::new();
            assert_eq!(
                profiled.profile(call, &mut acc)?,
                plain.next_token(call, None)?
            );
            assert_eq!(profiled.snapshot()?, plain.snapshot()?, "{mode:?}");
            assert_eq!(acc.contains_key("M.3 state copy"), call.len() > 1);
            assert_eq!(
                acc["M"],
                acc["M.0 in_proj"]
                    + acc["M.1 prep"]
                    + acc["M.2 scan"]
                    + acc.get("M.3 state copy").copied().unwrap_or_default()
                    + acc["M.4 out_proj"]
            );
            assert_eq!(
                acc["V"],
                acc["V.0 in_proj"]
                    + acc["V.1 prep"]
                    + acc["V.2 attention"]
                    + acc["V.3 diff_gate"]
                    + acc["V.4 out_proj"]
            );
        }
    }
    Ok(())
}

/// Pin the actual projections on the ordinary, unsplit prefill and decode paths.
#[test]
#[ignore = "Metal GPU, bf16 weights: SARAGOSSA_OLALA_DIR"]
fn olala_projection_routing_golden_real() -> Result<()> {
    use crate::olala_ref::tests::env_dir;
    use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaLayerKind};

    let reference = OlalaReference::new(OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR"))?);
    for mode in [
        OlalaFast::EXACT,
        OlalaFast::DEFAULT,
        OlalaFast::DEFAULT_LINEAR,
        OlalaFast {
            linear: Some(super::TiledPrecision::Precise),
            ..OlalaFast::DEFAULT
        },
        OlalaFast::ALL,
    ] {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            256,
            mode,
        )?;
        let available = gpu.blocks.v.executor.linear_nax_test_pipelines_available();
        for rows in [256, 33, 31, 1] {
            let nax = mode.linear.is_some() && rows >= 32 && available;
            let before = gpu.blocks.v.executor.linear_by_quant_shape_dispatches();
            let paths = crate::metal_backend::capture_dispatch_paths(|| {
                gpu.next_token(&vec![0; rows], None).map(drop)
            })?;
            // The thread-local counter covers all three executors.
            let dispatches = gpu.blocks.v.executor.linear_by_quant_shape_dispatches() - before;
            let layers = &reference.checkpoint().config.layer_kinds;
            assert_eq!(dispatches, if nax { 6 * layers.len() } else { 0 });
            eprintln!("{mode:?}, rows {rows}: {dispatches} shared NAX projections");
            let (aligned, fallback) = match (mode, rows) {
                (OlalaFast::EXACT, _) => ("dense_qmv_fast_f32", "dense_matmul_rhs_t_f32"),
                (_, 1) => ("dense_qmv_rhs_bf16_stage_f32", "dense_qmv_rhs_bf16_f32"),
                _ => ("dense_qmv_rhs_bf16_rows_f32", "dense_qmv_rhs_bf16_f32"),
            };
            let mut paths = paths.iter();
            for (layer, kind) in layers.iter().enumerate() {
                let (input, n, k) = match kind {
                    OlalaLayerKind::Mamba => (aligned, 7344, 3072),
                    OlalaLayerKind::Attention if mode == OlalaFast::EXACT => {
                        (fallback, 11908, 4608)
                    }
                    OlalaLayerKind::Attention => (aligned, 11908, 4608),
                };
                for (kernel, n, k) in [
                    (input, n, 1536),
                    (aligned, 1536, k),
                    (aligned, 384, 1536),
                    (fallback, 1536, 384),
                    (aligned, 1536, 1536),
                    (aligned, 1536, 1536),
                ] {
                    let kernel = if nax && mode.linear == Some(super::TiledPrecision::Precise) {
                        "gemm_nax_bf16_nt_tiled_x2"
                    } else if nax {
                        let cast = format!("f32_to_bf16 M={} N=1 K=0", rows * k);
                        assert_eq!(paths.next(), Some(&cast), "{mode:?} layer {layer}");
                        "gemm_nax_bf16_nt"
                    } else {
                        kernel
                    };
                    let want = format!("{kernel} M={rows} N={n} K={k}");
                    assert_eq!(paths.next(), Some(&want), "{mode:?} layer {layer}");
                }
            }
            let head = format!("dense_qmv_rhs_bf16_stage_f32 M=1 N={} K=1536", gpu.vocab);
            assert_eq!(paths.next(), Some(&head));
            assert_eq!(paths.next(), None);
        }
    }
    Ok(())
}
