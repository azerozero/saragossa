//! Session résidente Olala : un command buffer par token, de l'embedding au
//! token choisi.
//!
//! Chaque token encode l'embedding normalisé (table bf16 sur GPU), les 36
//! blocs ([`OlalaBlocksMetal`]) puis, au dernier token d'un appel, les
//! arrondis du cache amont et lm_head bf16 suivi de l'argmax ou du sampler
//! GPU existant ; seul l'identifiant du token est relu. Le prefill passe par
//! morceaux de `chunk` tokens, un command buffer par morceau : projections en
//! matmul sur toutes les lignes, attention causale et récurrence Mamba dans
//! l'ordre des tokens ; chaque ligne refait le calcul du decode d'un token
//! dans le même ordre f32. `chunk = 1` rejoue le prefill token par token
//! (`SARAGOSSA_OLALA_PREFILL_CHUNK=1`, oracle).
//!
//! [`OlalaStateMode::Upstream`] reproduit le cache de `modeling_olala.py`
//! (`OlalaCache::new` de la référence) : en fin de chaque appel, dernier `k`/`x`
//! Mamba en bf16, et angle réduit mod 2π après un prefill de plus d'un token.
//! [`OlalaStateMode::Exact`] garde les états f32 exacts (`OlalaCache::exact`),
//! pour l'oracle.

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

/// Arrondis des états récurrents entre deux appels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OlalaStateMode {
    /// Cache amont : `k`/`x` Mamba bf16, angle réduit après prefill.
    Upstream,
    /// États f32 exacts : le decode reproduit le forward complet.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    Exact,
}

/// Paramètres du sampler GPU (température > 0).
#[derive(Clone, Copy, Debug)]
pub(crate) struct OlalaSampling {
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    pub(crate) seed: u64,
}

impl OlalaSampling {
    /// Top-k passé au sampler GPU : `top_p` seul prend le top-k maximal.
    fn gpu_top_k(&self) -> usize {
        // ponytail: top_p seul passe par le top-k maximal du sampler GPU (32) ;
        // sampler CPU si un client l'exige.
        if self.top_k == 0 {
            MAX_SAMPLER_TOP_K
        } else {
            self.top_k
        }
    }

    /// Vérifie les paramètres avant tout dispatch.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config hors domaine du sampler GPU.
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
                "olala : sampling température {}, top_p {}, top_k {} hors domaine \
                 (top_k ≤ {MAX_SAMPLER_TOP_K}, top_p dans ]0, 1])",
                self.temperature, self.top_p, self.top_k
            )))
        }
    }
}

/// Sortie du dernier token d'un appel.
enum Head {
    Token(Option<(OlalaSampling, u64)>),
    #[cfg(test)]
    Logits,
}

/// Session de génération Olala résidente sur Metal.
pub(crate) struct OlalaSession {
    pub(super) blocks: OlalaBlocksMetal,
    /// `[vocab, hidden]` bf16.
    embed: Buffer,
    lm_head: MetalLinearWeightBuffers,
    /// Embeddings `[chunk, hidden]`.
    input: Buffer,
    /// Résiduel final du dernier token d'un morceau, entrée de lm_head.
    last: Buffer,
    index: Buffer,
    #[cfg(test)]
    logits: Buffer,
    hidden: usize,
    vocab: usize,
    mode: OlalaStateMode,
    /// Tokens au plus par command buffer de prefill.
    chunk: usize,
    /// Tokens déjà ajoutés, pour réutiliser un préfixe commun.
    tokens: Vec<usize>,
    /// Vrai après une erreur en cours d'appel : états GPU incohérents avec
    /// `tokens`, remise à zéro obligatoire.
    dirty: bool,
}

impl OlalaSession {
    /// Charge le modèle de `reference` sur GPU après admission par `guard`.
    ///
    /// # Errors
    ///
    /// Renvoie [`InferError::MemoryGuard`] si l'estimation dépasse le plafond,
    /// une erreur de config si embeddings ou lm_head ne sont pas bf16, de
    /// lecture ou de compilation Metal.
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

    /// [`Self::new`] avec des morceaux de prefill d'au plus `chunk` tokens
    /// (1 à [`super::MAX_ROWS`] ; 1 joue le prefill token par token) et
    /// les leviers rapides `fast` ([`OlalaFast::EXACT`] : kernels exacts,
    /// oracle identique au bit au token par token).
    ///
    /// # Errors
    ///
    /// Mêmes erreurs que [`Self::new`], plus une erreur de config si `chunk`
    /// est hors bornes.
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
                fast.weights && fast.reorg && !fast.reductions,
            ))
            .map_err(InferError::MemoryGuard)?;
        let c = &ckpt.config;
        let bf16 = |name: &str| -> Result<Vec<u16>> {
            exact_bf16(&ckpt.floats(name)?)
                .ok_or_else(|| InferError::Config(format!("olala session : {name} bf16 attendu")))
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

    /// Tokens déjà ajoutés à la session.
    #[cfg(test)]
    pub(crate) fn position(&self) -> usize {
        self.tokens.len()
    }

    /// Remet tous les états à zéro.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le command buffer de remise à zéro échoue.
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

    /// Ajoute `ids` (prefill si plusieurs tokens) et renvoie le token choisi
    /// après le dernier : argmax, ou sampler GPU au tirage `draw`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur séquence vide, token hors vocabulaire, sampler
    /// invalide ou échec Metal.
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
            .ok_or_else(|| InferError::Metal("olala session : index vide".into()))?;
        Ok(id as usize)
    }

    /// Logits `[vocab]` après le dernier token de `ids`.
    ///
    /// # Errors
    ///
    /// Mêmes erreurs que [`Self::next_token`].
    #[cfg(test)]
    pub(crate) fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.run(ids, Head::Logits)?;
        crate::metal_backend::read_f32_buffer(&self.logits, self.vocab)
    }

    /// Génère au plus `max_tokens` tokens après `prompt`, en réutilisant les
    /// tokens déjà en session quand `prompt` les prolonge ; `on_token`
    /// renvoie faux pour arrêter. Un token de `stop` termine la génération
    /// (il est rendu mais pas ajouté à la session).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur prompt vide ou échec Metal.
    pub(crate) fn generate(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        stop: &[usize],
        sampling: Option<OlalaSampling>,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return Err(InferError::Shape("olala session : prompt vide".into()));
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

    /// Valide `ids` et le sampler avant tout dispatch, puis joue l'appel ;
    /// une erreur en cours d'appel rend la session sale.
    fn run(&mut self, ids: &[usize], head: Head) -> Result<()> {
        if self.dirty {
            return Err(InferError::Config(
                "olala session : état incohérent après une erreur, remise à zéro requise".into(),
            ));
        }
        if ids.is_empty() {
            return Err(InferError::Shape("olala session : séquence vide".into()));
        }
        let vocab = self.vocab;
        let checked = ids
            .iter()
            .map(|&id| {
                u32::try_from(id)
                    .ok()
                    .filter(|_| id < vocab)
                    .ok_or_else(|| {
                        InferError::Shape(format!("olala session : token {id} hors vocabulaire"))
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

    /// Joue les appels suivants par morceaux d'au plus `chunk` tokens (borné
    /// à la capacité de la session ; 1 : token par token).
    #[cfg(test)]
    pub(crate) fn set_chunk(&mut self, chunk: usize) {
        let capacity = self.input.length() as usize / (4 * self.hidden);
        self.chunk = chunk.clamp(1, capacity);
    }

    /// Ajoute `ids` en greedy comme [`Self::next_token`], un command buffer
    /// par poste ; durées GPU (ns) ajoutées à `acc` (`embed`, `V`, `M`,
    /// `MoE`, `lm_head`). Mesure seule : le résultat est celui de `next_token`.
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
            .ok_or_else(|| InferError::Metal("olala session : index vide".into()))?;
        Ok(id as usize)
    }

    /// États récurrents et KV visibles, bits par couche (V puis M).
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Result<Vec<(String, Vec<u32>)>> {
        let mut out = self.blocks.v.snapshot()?;
        out.extend(self.blocks.m.snapshot()?);
        Ok(out)
    }

    /// Simule une erreur en cours d'appel.
    #[cfg(test)]
    pub(crate) fn poison(&mut self) {
        self.dirty = true;
        self.tokens.clear();
    }

    /// Un morceau de `ids` (au plus `chunk` tokens) dans un command buffer ;
    /// `last` = `(sortie, prefill)` au dernier morceau de l'appel.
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
