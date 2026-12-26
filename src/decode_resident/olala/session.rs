//! Resident Olala session: one command buffer per token, from the embedding to the
//! chosen token.
//!
//! Each token encodes the normalized embedding (bf16 table on GPU), the 36
//! blocks ([`OlalaBlocksMetal`]) then, at the last token of a call, the
//! upstream cache roundings and bf16 lm_head. Greedy and GPU sampling read back
//! only the token id. Nucleus sampling without a top-k limit reads all logits
//! for the CPU sampler. Prefill goes through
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

#[cfg(test)]
use super::block::Timings;
use super::block::{Execution, OlalaBlocksMetal};
use super::{copy_last_row, exact_bf16, upload, OlalaFast, Pass};
use crate::metal_backend::{
    commit_and_wait, post_dispatch_barrier, read_u32_buffer, MetalLinearWeightBuffers,
    ScratchLease, MAX_SAMPLER_TOP_K,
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

/// Sampling parameters (temperature > 0).
#[derive(Clone, Copy, Debug)]
pub(crate) struct OlalaSampling {
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    pub(crate) seed: u64,
}

impl OlalaSampling {
    /// Checks the parameters before any dispatch.
    ///
    /// # Errors
    ///
    /// Returns a config error for values outside the sampler domain.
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
#[derive(Clone, Copy)]
enum Head {
    Token(Option<(OlalaSampling, u64)>),
    Logits,
}

/// Held across chunk submissions, including the final GPU readback.
struct Request {
    head: Head,
    prefill: bool,
    last: ScratchLease,
    output: ScratchLease,
    owned: Vec<Buffer>,
}

/// Resident Olala generation session on Metal.
pub(crate) struct OlalaSession {
    pub(super) blocks: OlalaBlocksMetal,
    /// `[vocab, hidden]` bf16.
    embed: Buffer,
    lm_head: MetalLinearWeightBuffers,
    hidden: usize,
    vocab: usize,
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
            OlalaFast::from_flags(reference.checkpoint().quant_bits().is_some()),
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
        let mut blocks = OlalaBlocksMetal::new(reference, chunk, fast)?;
        blocks.m.mode = mode;
        let bf16 = |name: &str| -> Result<Buffer> {
            let bits = exact_bf16(&ckpt.floats(name)?).ok_or_else(|| {
                InferError::Config(format!("olala session: {name} bf16 expected"))
            })?;
            Ok(upload(&blocks.v.executor, &bits))
        };
        let embed = bf16("model.embedding.weight")?;
        let lm_head = MetalLinearWeightBuffers::DenseBf16 {
            rhs: bf16("lm_head.weight")?,
            out_dim: c.vocab,
            in_dim: c.hidden,
        };
        // The GPU holds its own copies of the affine tensors.
        ckpt.clear_quant_cache();
        Ok(Self {
            blocks,
            embed,
            lm_head,
            hidden: c.hidden,
            vocab: c.vocab,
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
        let command_buffer = self.blocks.v.queue.new_command_buffer().to_owned();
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
    /// after the last one: argmax, or sampling at draw `draw`.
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
        // A nucleus can extend beyond the GPU sampler's bounded candidate set.
        if let Some((s, state)) = sampling.filter(|(s, _)| s.top_k == 0 && s.top_p < 1.0) {
            s.check()?;
            return crate::sample_token(
                &self.logits(ids)?,
                s.temperature,
                s.top_p,
                &mut crate::DeterministicSampler::new(state),
            );
        }
        let output = self.run(
            ids,
            Head::Token(sampling),
            #[cfg(test)]
            None,
        )?;
        Self::read_token(&output)
    }

    fn read_token(output: &Buffer) -> Result<usize> {
        let id = read_u32_buffer(output, 1)?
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
    pub(crate) fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        let output = self.run(
            ids,
            Head::Logits,
            #[cfg(test)]
            None,
        )?;
        crate::metal_backend::read_f32_buffer(&output, self.vocab)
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
    fn run(
        &mut self,
        ids: &[usize],
        head: Head,
        #[cfg(test)] timings: Option<&mut Timings>,
    ) -> Result<ScratchLease> {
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
        let result = self.play(
            &checked,
            head,
            #[cfg(test)]
            timings,
        );
        if result.is_ok() {
            self.tokens.extend_from_slice(ids);
        } else {
            self.dirty = true;
            self.tokens.clear();
        }
        result
    }

    fn play(
        &mut self,
        ids: &[u32],
        head: Head,
        #[cfg(test)] mut timings: Option<&mut Timings>,
    ) -> Result<ScratchLease> {
        let queue = self.blocks.v.queue.clone();
        let mut buffer = |label, width| {
            self.blocks.pool.lease::<u32>(
                self.blocks.v.executor.device(),
                label,
                MTLResourceOptions::StorageModeShared,
                [1, width],
            )
        };
        let mut request = Request {
            head,
            prefill: ids.len() > 1,
            last: buffer("head.last", self.hidden)?,
            output: match head {
                Head::Token(_) => buffer("head.index", 1)?,
                Head::Logits => buffer("head.logits", self.vocab)?,
            },
            owned: Vec::new(),
        };

        let mut parts = ids.chunks(self.chunk).peekable();
        while let Some(part) = parts.next() {
            let io = self.blocks.residuals()?;
            Execution::submit(
                &queue,
                #[cfg(test)]
                timings.as_deref_mut(),
                |pass| {
                    pass.stage("embed", |e| {
                        self.blocks.moe.encode_embed(e, &self.embed, part, &io[0]);
                        Ok(())
                    })?;
                    // A one-row tail still belongs to the original prefill call.
                    let chunk = Pass::new(part.len(), request.prefill);
                    let hidden = self.blocks.encode_layers(pass, &io, chunk)?;
                    if parts.peek().is_none() {
                        pass.stage("lm_head", |e| {
                            self.encode_head(e, hidden, part.len(), &mut request)
                        })?;
                    }
                    Ok(())
                },
            )?;
        }
        Ok(request.output)
    }

    /// Plays the following calls in chunks of at most `chunk` tokens (bounded
    /// by the session capacity; 1: token by token).
    #[cfg(test)]
    pub(crate) fn set_chunk(&mut self, chunk: usize) {
        self.chunk = chunk.clamp(1, self.blocks.v.rows);
    }

    /// Adds `ids` greedily like [`Self::next_token`], one command buffer
    /// per stage; GPU durations (ns) added to `acc` (`embed`, `V`, `M`,
    /// `MoE`, `lm_head`). Dotted mixer steps sum to their parent. Route tracing
    /// keeps whole mixers and tails. The result is that of `next_token`.
    #[cfg(test)]
    pub(crate) fn profile(&mut self, ids: &[usize], acc: &mut Timings) -> Result<usize> {
        let output = self.run(ids, Head::Token(None), Some(acc))?;
        Self::read_token(&output)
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

    fn encode_head(
        &self,
        encoder: &metal::ComputeCommandEncoderRef,
        hidden: &Buffer,
        rows: usize,
        request: &mut Request,
    ) -> Result<()> {
        #[cfg(test)]
        super::witness_paths::record(
            match request.head {
                Head::Token(None) => "head.argmax",
                Head::Token(Some((s, _))) if s.top_k == 0 && s.top_p >= 1.0 => "head.gumbel",
                Head::Token(Some(_)) => "head.topk",
                Head::Logits => "head.logits",
            },
            rows,
            self.vocab,
            self.hidden,
        );
        self.blocks.m.encode_round(encoder, request.prefill);
        let executor = &self.blocks.v.executor;
        let hidden = if rows > 1 {
            copy_last_row(
                executor,
                encoder,
                hidden,
                &request.last,
                [rows, self.hidden],
            )?;
            post_dispatch_barrier(encoder);
            &*request.last
        } else {
            hidden
        };
        match request.head {
            Head::Token(None) => executor.encode_lm_head_argmax_buffers(
                encoder,
                &mut request.owned,
                hidden,
                &self.lm_head,
                &request.output,
                self.hidden,
            )?,
            Head::Token(Some((s, rng_state))) => {
                if s.top_k == 0 && s.top_p >= 1.0 {
                    executor.encode_lm_head_sample_gumbel_buffers(
                        encoder,
                        hidden,
                        &self.lm_head,
                        &request.output,
                        self.hidden,
                        s.temperature,
                        rng_state,
                        None,
                    )?;
                } else {
                    executor.encode_lm_head_sample_topk_topp_buffers(
                        encoder,
                        &mut request.owned,
                        hidden,
                        &self.lm_head,
                        &request.output,
                        self.hidden,
                        s.temperature,
                        s.top_p,
                        s.top_k,
                        rng_state,
                        None,
                    )?;
                }
            }
            Head::Logits => {
                executor.encode_lm_head_logits_readback_buffers(
                    encoder,
                    hidden,
                    &self.lm_head,
                    self.hidden,
                    &request.output,
                )?;
            }
        }
        Ok(())
    }
}

/// Count only Olala pool allocations. The model, persistent states, route
/// capture and the backend's own projection cache are independent owners.
#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_scratch_reuse_synthetic() -> Result<()> {
    use metal::foreign_types::ForeignTypeRef;

    let (reference, golden) = crate::olala_ref::tests::mini();
    // Cross the 32-row NAX threshold and leave a single-row prefill tail.
    let ids: Vec<_> = golden.ids("ids").into_iter().cycle().take(35).collect();
    for mode in [
        OlalaFast::EXACT,
        OlalaFast::BASELINE,
        OlalaFast::XP,
        OlalaFast::ALL,
    ] {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            33,
            mode,
        )?;
        let ordered = matches!(
            gpu.blocks.v.kernels.attention,
            super::Attention::Ordered { .. }
        );
        // 2 residuals + 1 mixer output + 8 M (including shared proj and q)
        // + 3 V-only + 13 MoE + 2 head (last, logits). Ordered V adds
        // scores. Grouped experts reserve a separate NAX tile plan.
        let expected = 29 + ordered as usize + usize::from(mode.grouped_experts.is_some());
        assert_eq!(
            gpu.blocks.pool.allocations(),
            expected - 2,
            "at load: {mode:?}"
        );
        {
            let io = gpu.blocks.residuals()?;
            let y = gpu.blocks.mixer_output()?;
            assert_ne!(io[0].as_ptr(), io[1].as_ptr());
            assert_ne!(io[0].as_ptr(), y.as_ptr());
            assert_ne!(io[1].as_ptr(), y.as_ptr());
        }
        // NOTE: Fail late in tail allocation while both head leases are live.
        let conflict = gpu.blocks.pool.lease::<u32>(
            gpu.blocks.v.executor.device(),
            "moe.offsets",
            MTLResourceOptions::StorageModeShared,
            [1, 1],
        )?;
        let error = gpu
            .logits(&ids[..1])
            .expect_err("invariant: conflicting tail lease");
        assert!(error
            .to_string()
            .contains("conflicting scratch lease: moe.offsets"));
        assert_eq!(gpu.blocks.pool.live_leases(), 1);
        drop(conflict);
        assert_eq!(gpu.blocks.pool.live_leases(), 0);
        let mut replay = |chunk| -> Result<_> {
            gpu.reset()?;
            gpu.set_chunk(chunk);
            gpu.blocks.moe.capture_routes(ids.len());
            let mut logits = Vec::new();
            for call in [&ids[..ids.len() - 1], &ids[ids.len() - 1..]] {
                gpu.blocks.tail_leases = 0;
                logits.extend(gpu.logits(call)?.into_iter().map(f32::to_bits));
                // NOTE: Two head buffers, two residuals, mixer output,
                // thirteen expert roles and the optional tile plan.
                assert_eq!(
                    gpu.blocks.tail_leases,
                    18 + usize::from(mode.grouped_experts.is_some())
                );
                assert_eq!(gpu.blocks.pool.live_leases(), 0);
            }
            assert_eq!(
                gpu.blocks.pool.allocations(),
                expected,
                "{mode:?}, chunk {chunk}"
            );
            let routes = gpu.blocks.moe.take_routes()?;
            let config = &reference.checkpoint().config;
            assert_eq!(
                routes.len(),
                ids.len() * config.layer_kinds.len() * (2 * config.top_k + 1)
            );
            Ok((logits, routes, gpu.snapshot()?))
        };
        let single = replay(1)?;
        for chunk in [33, 8, 7, 3, 1] {
            let bits = replay(chunk)?;
            // Xp and ALL change reduction order with chunk size. Replay the same
            // shape there, and require cross-chunk identity on exact paths.
            if matches!(mode, OlalaFast::XP | OlalaFast::ALL) && chunk != 1 {
                assert_eq!(bits, replay(chunk)?, "{mode:?}, chunk {chunk}");
            } else {
                assert_eq!(bits, single, "{mode:?}, chunk {chunk}");
            }
        }
        gpu.next_token(&ids[..1], None)?;
        assert_eq!(gpu.blocks.pool.allocations(), expected + 1, "head.index");
    }
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_profile_reconciles_synthetic() -> Result<()> {
    let (reference, golden) = crate::olala_ref::tests::mini();
    let ids = golden.ids("ids");
    for mode in [
        OlalaFast::EXACT,
        OlalaFast::BASELINE,
        OlalaFast::XP,
        OlalaFast::ALL,
    ] {
        let open = || {
            OlalaSession::with_chunk(
                &reference,
                OlalaStateMode::Upstream,
                &MemoryGuard::disabled(),
                8,
                mode,
            )
        };
        let (mut plain, mut profiled, mut traced) = (open()?, open()?, open()?);
        // Cross the mini KV window with a ragged chunk, then decode.
        for call in [&ids[..11], &ids[11..12]] {
            let mut acc = Timings::new();
            // Trace mode submits whole mixers and tails. A second router
            // replay would either duplicate the capture or advance state.
            let mut whole = Timings::new();
            traced.blocks.trace_routes = Some(Vec::new());
            traced.blocks.moe.capture_routes(call.len());
            plain.blocks.moe.capture_routes(call.len());
            let token = plain.next_token(call, None)?;
            assert_eq!(profiled.profile(call, &mut acc)?, token);
            assert_eq!(traced.profile(call, &mut whole)?, token);
            assert_eq!(
                traced.blocks.moe.take_routes()?,
                plain.blocks.moe.take_routes()?,
                "{mode:?}"
            );
            let state = plain.snapshot()?;
            assert_eq!(profiled.snapshot()?, state, "{mode:?}");
            assert_eq!(traced.snapshot()?, state, "{mode:?}");
            assert_eq!(
                whole.keys().copied().collect::<Vec<_>>(),
                ["M", "MoE", "V", "embed", "lm_head"]
            );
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

/// A one-row tail of a multi-row prompt must stay on the original path,
/// including in the split stage profiler.
#[test]
#[ignore = "Metal GPU, synthetic ragged Olala prefill"]
fn olala_moe_decode_prefill_synthetic() -> Result<()> {
    let (reference, golden) = crate::olala_ref::tests::mini();
    let ids = golden.ids("ids");
    let open = |moe_decode| {
        OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            8,
            OlalaFast {
                moe_decode,
                ..OlalaFast::XP
            },
        )
    };
    let (mut current, mut fused) = (open(false)?, open(true)?);
    for chunk in [1, 8] {
        for session in [&mut current, &mut fused] {
            session.reset()?;
            session.set_chunk(chunk);
        }
        assert_eq!(current.logits(&ids[..9])?, fused.logits(&ids[..9])?);
        assert_eq!(current.snapshot()?, fused.snapshot()?);
        assert_eq!(fused.blocks.moe.fused_tails.get(), 0);
    }
    fused.reset()?;
    let mut acc = std::collections::BTreeMap::new();
    fused.profile(&ids[..9], &mut acc)?;
    assert!(acc.contains_key("MoE.7 geodesic"));
    assert!(!acc.contains_key("MoE.2 reduce slices"));
    assert!(!acc.contains_key("MoE.3 up + geodesic"));
    assert_eq!(fused.blocks.moe.fused_tails.get(), 0);
    acc.clear();
    fused.profile(&ids[9..10], &mut acc)?;
    assert_eq!(acc.keys().filter(|key| key.starts_with("MoE.")).count(), 4);
    assert!(acc.contains_key("MoE.2 reduce slices"));
    assert!(acc.contains_key("MoE.3 up + geodesic"));
    assert_eq!(
        fused.blocks.moe.fused_tails.get(),
        reference.checkpoint().config.layer_kinds.len()
    );
    Ok(())
}

/// Pin the actual projections on the ordinary, unsplit prefill and decode paths.
#[test]
#[ignore = "Metal GPU, bf16 weights: SARAGOSSA_OLALA_DIR"]
fn olala_projection_routing_golden_real() -> Result<()> {
    use super::TiledPrecision;
    use crate::olala_ref::tests::env_dir;
    use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaLayerKind};

    let reference = OlalaReference::new(OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR"))?);
    for mode in [
        OlalaFast::EXACT,
        OlalaFast {
            reorg: true,
            ..OlalaFast::EXACT
        },
        // Split NAX declines f32 weights. Single-plane NAX can accept them
        // for prefill, but must return to the same f32 order on short rows.
        OlalaFast {
            linear: Some(TiledPrecision::Precise),
            ..OlalaFast::EXACT
        },
        OlalaFast {
            linear: Some(TiledPrecision::Fast),
            ..OlalaFast::EXACT
        },
        OlalaFast::V4_X,
        OlalaFast::XP,
        OlalaFast::BASELINE,
        OlalaFast::BASELINE_LINEAR,
        OlalaFast {
            linear: Some(TiledPrecision::Fast),
            ..OlalaFast::BASELINE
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
        let supported_weights = match mode.linear {
            Some(TiledPrecision::Precise) => mode.weights,
            Some(TiledPrecision::Fast) => true,
            None => false,
        };
        for rows in [256, 33, 31, 1] {
            let nax = supported_weights && rows >= 32 && available;
            let before = gpu.blocks.v.executor.linear_by_quant_shape_dispatches();
            let tails = gpu.blocks.moe.fused_tails.get();
            let paths = crate::metal_backend::capture_dispatch_paths(|| {
                gpu.next_token(&vec![0; rows], None).map(drop)
            })?;
            let dispatches = gpu.blocks.v.executor.linear_by_quant_shape_dispatches() - before;
            let layers = &reference.checkpoint().config.layer_kinds;
            // Fused MoE absorbs down, up and both shared projections.
            let fused = rows == 1 && mode.moe_decode;
            assert_eq!(
                gpu.blocks.moe.fused_tails.get() - tails,
                if fused { layers.len() } else { 0 }
            );
            assert_eq!(dispatches, if nax { 6 * layers.len() } else { 0 });
            eprintln!("{mode:?}, rows {rows}: {dispatches} shared NAX projections");
            let (aligned, fallback) = if !mode.weights {
                ("dense_matmul_rhs_t_f32", "dense_matmul_rhs_t_f32")
            } else if rows == 1 {
                ("dense_qmv_rhs_bf16_stage_f32", "dense_qmv_rhs_bf16_f32")
            } else {
                ("dense_qmv_rhs_bf16_rows_f32", "dense_qmv_rhs_bf16_f32")
            };
            let mut paths = paths.iter();
            for (layer, kind) in layers.iter().enumerate() {
                let (n, k) = match kind {
                    OlalaLayerKind::Mamba => (7344, 3072),
                    OlalaLayerKind::Attention => (11908, 4608),
                };
                let projections = [
                    (aligned, n, 1536),
                    (aligned, 1536, k),
                    (aligned, 384, 1536),
                    (fallback, 1536, 384),
                    (aligned, 1536, 1536),
                    (aligned, 1536, 1536),
                ];
                for (kernel, n, k) in projections.into_iter().take(if fused { 2 } else { 6 }) {
                    let kernel = if nax && mode.linear == Some(TiledPrecision::Precise) {
                        "gemm_nax_bf16_nt_tiled_x2"
                    } else if nax {
                        let cast = format!("f32_to_bf16 M={} N=1 K=0", rows * k);
                        assert_eq!(paths.next(), Some(&cast), "{mode:?} layer {layer}");
                        if !mode.weights {
                            let rhs = format!("f32_to_bf16 M={} N=1 K=0", n * k);
                            assert_eq!(paths.next(), Some(&rhs), "{mode:?} layer {layer}");
                        }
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
