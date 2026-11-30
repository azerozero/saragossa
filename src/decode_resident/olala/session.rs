//! Session résidente Olala : un command buffer par token, de l'embedding au
//! token choisi.
//!
//! Chaque token encode l'embedding normalisé (table bf16 sur GPU), les 36
//! blocs ([`OlalaBlocksMetal`]) puis, au dernier token d'un appel, les
//! arrondis du cache amont et lm_head bf16 suivi de l'argmax ou du sampler
//! GPU existant ; seul l'identifiant du token est relu. Le prefill est joué
//! token par token (le scan par morceaux est l'étape 9).
//!
//! [`OlalaStateMode::Upstream`] reproduit le cache de `modeling_olala.py`
//! (`OlalaCache::new` de la référence) : en fin de chaque appel, dernier `k`/`x`
//! Mamba en bf16, et angle réduit mod 2π après un prefill de plus d'un token.
//! [`OlalaStateMode::Exact`] garde les états f32 exacts (`OlalaCache::exact`),
//! pour l'oracle.

use metal::{Buffer, MTLResourceOptions, NSRange};

use super::block::OlalaBlocksMetal;
use super::f32_buffer;
use super::moe::exact_bf16;
use crate::metal_backend::{
    commit_and_wait, read_u32_buffer, EncoderEndGuard, MetalLinearWeightBuffers, MAX_SAMPLER_TOP_K,
};
use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::OlalaCheckpoint;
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

/// Sortie du dernier token d'un appel.
enum Head {
    Token(Option<(OlalaSampling, u64)>),
    #[cfg(test)]
    Logits,
}

/// Session de génération Olala résidente sur Metal.
pub(crate) struct OlalaSession {
    blocks: OlalaBlocksMetal,
    /// `[vocab, hidden]` bf16.
    embed: Buffer,
    lm_head: MetalLinearWeightBuffers,
    input: Buffer,
    index: Buffer,
    #[cfg(test)]
    logits: Buffer,
    hidden: usize,
    vocab: usize,
    mode: OlalaStateMode,
    /// Tokens déjà ajoutés, pour réutiliser un préfixe commun.
    tokens: Vec<usize>,
}

/// Octets résidents estimés : poids f32 sur GPU sauf experts, embeddings et
/// lm_head gardés en bf16, plus l'anneau KV bf16 des couches V et les
/// transitoires de conversion d'une couche (pile d'experts en f32).
pub(crate) fn resident_bytes(ckpt: &OlalaCheckpoint) -> u64 {
    let c = &ckpt.config;
    let mut total = 0_u64;
    let mut largest = 0_u64;
    for (name, shape) in ckpt.tensor_shapes() {
        let elems = shape.iter().product::<usize>() as u64;
        let bf16 = name.contains(".experts.")
            || name == "model.embedding.weight"
            || name == "lm_head.weight";
        total += elems * if bf16 { 2 } else { 4 };
        largest = largest.max(elems * 4);
    }
    let attention = c
        .layer_kinds
        .iter()
        .filter(|k| **k == crate::qwen_loader::olala::OlalaLayerKind::Attention)
        .count() as u64;
    let kv = 2 * (c.window as u64 + 1) * (c.noise_heads() * c.head_dim) as u64 * 2;
    total + attention * kv + largest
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
        let ckpt = reference.checkpoint();
        guard
            .check_allocation(resident_bytes(ckpt))
            .map_err(InferError::MemoryGuard)?;
        let c = &ckpt.config;
        let bf16 = |name: &str| -> Result<Vec<u16>> {
            exact_bf16(&ckpt.floats(name)?)
                .ok_or_else(|| InferError::Config(format!("olala session : {name} bf16 attendu")))
        };
        let blocks = OlalaBlocksMetal::new(reference)?;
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
        let input = f32_buffer(executor, &vec![0.0; c.hidden]);
        let index = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
        #[cfg(test)]
        let logits = f32_buffer(executor, &vec![0.0; c.vocab]);
        Ok(Self {
            blocks,
            embed,
            lm_head,
            input,
            index,
            #[cfg(test)]
            logits,
            hidden: c.hidden,
            vocab: c.vocab,
            mode,
            tokens: Vec::new(),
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
        let reuse = self.tokens.len() < prompt.len() && prompt.starts_with(&self.tokens);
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

    fn run(&mut self, ids: &[usize], head: Head) -> Result<()> {
        let Some((&last, prefix)) = ids.split_last() else {
            return Err(InferError::Shape("olala session : séquence vide".into()));
        };
        let vocab = self.vocab;
        let token_id = |id: usize| {
            u32::try_from(id)
                .ok()
                .filter(|_| id < vocab)
                .ok_or_else(|| {
                    InferError::Shape(format!("olala session : token {id} hors vocabulaire"))
                })
        };
        for &id in prefix {
            let id = token_id(id)?;
            self.token(id, None)?;
        }
        let id = token_id(last)?;
        self.token(id, Some((head, ids.len() > 1)))?;
        self.tokens.extend_from_slice(ids);
        Ok(())
    }

    /// Un token dans un command buffer ; `last` = `(sortie, prefill)` au
    /// dernier token de l'appel.
    fn token(&mut self, id: u32, last: Option<(Head, bool)>) -> Result<()> {
        let command_buffer = self.blocks.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let mut owned = Vec::new();
        let input = self.input.clone();
        self.blocks
            .moe
            .encode_embed(encoder, &self.embed, id, &input);
        let hidden = self.blocks.encode_layers(encoder, &input)?;
        if let Some((head, prefill)) = last {
            if self.mode == OlalaStateMode::Upstream {
                self.blocks.m.encode_round(encoder, prefill);
            }
            let executor = &self.blocks.v.executor;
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
                        // ponytail: top_p seul passe par le top-k maximal du
                        // sampler GPU (32) ; sampler CPU si un client l'exige.
                        let top_k = if s.top_k == 0 {
                            MAX_SAMPLER_TOP_K
                        } else {
                            s.top_k
                        };
                        if top_k > MAX_SAMPLER_TOP_K {
                            return Err(InferError::Config(format!(
                                "olala session : top_k {top_k} > {MAX_SAMPLER_TOP_K}"
                            )));
                        }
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
