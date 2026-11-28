use super::super::*;
#[cfg(all(target_os = "macos", feature = "metal"))]
use super::types::*;
#[cfg(all(target_os = "macos", feature = "metal"))]
use crate::MetalExecutor;

#[cfg(all(target_os = "macos", feature = "metal"))]
type GemmaTailBuffers = (Option<metal::Buffer>, Option<metal::Buffer>, Option<f32>);

#[cfg(all(target_os = "macos", feature = "metal"))]
fn resolve_gemma_tail_buffers(
    metal: &MetalExecutor,
    layer: &DecoderLayer,
) -> Result<GemmaTailBuffers> {
    let Some(pre_norm) = layer.pre_feedforward_norm.as_ref() else {
        return Ok((None, None, None));
    };
    let post_norm = layer
        .post_feedforward_norm
        .as_ref()
        .ok_or_else(|| InferError::Config("post_feedforward_norm Gemma absent".to_string()))?;
    let layer_scalar = layer
        .layer_scalar
        .as_ref()
        .map(|scalar| {
            scalar
                .data()
                .first()
                .copied()
                .ok_or_else(|| InferError::Dimension("layer_scalar Gemma4 vide".to_string()))
        })
        .transpose()?;
    Ok((
        Some(metal.cached_buffer_from_f32(pre_norm.data(), "resident_gemma_pre_feedforward_norm")?),
        Some(
            metal
                .cached_buffer_from_f32(post_norm.data(), "resident_gemma_post_feedforward_norm")?,
        ),
        layer_scalar,
    ))
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn resolve_gemma_parallel_moe_buffers(
    metal: &MetalExecutor,
    layer: &DecoderLayer,
    hidden: usize,
    dense_inter_dim: usize,
) -> Result<Option<ResidentGemmaParallelMoeBuffers>> {
    let Some(parallel_moe) = layer.parallel_moe.as_ref() else {
        return Ok(None);
    };
    let FeedForward::Moe(parallel_moe) = parallel_moe else {
        return Err(InferError::Config(
            "parallel_moe Gemma4 n'est pas un MoE".to_string(),
        ));
    };
    let parts = parallel_moe
        .gemma4_metal_parts()
        .ok_or_else(|| InferError::Config("parallel_moe Gemma4 non encodable Metal".to_string()))?;
    let required_norm = |value: Option<&Tensor>, label: &'static str| -> Result<metal::Buffer> {
        let value = value.ok_or_else(|| InferError::Config(format!("{label} Gemma4 absent")))?;
        if value.len() != hidden {
            return Err(InferError::Dimension(format!(
                "{label} Gemma4 len={}, attendu {hidden}",
                value.len()
            )));
        }
        metal.cached_buffer_from_f32(value.data(), label)
    };
    let router_norm = parts
        .router_norm
        .map(|(weight, eps)| {
            if weight.len() != hidden || !eps.is_finite() || eps <= 0.0 {
                return Err(InferError::Dimension(format!(
                    "router_norm Gemma4 len={} eps={eps}, attendu {hidden}",
                    weight.len()
                )));
            }
            Ok((
                metal.cached_buffer_from_f32(weight.data(), "resident_gemma4_router_norm")?,
                eps,
            ))
        })
        .transpose()?;
    let per_expert_scale = parts
        .per_expert_scale
        .map(|scale| {
            if scale.len() != parts.experts.len() {
                return Err(InferError::Dimension(format!(
                    "per_expert_scale Gemma4 len={}, attendu {}",
                    scale.len(),
                    parts.experts.len()
                )));
            }
            metal.cached_buffer_from_f32(scale.data(), "resident_gemma4_per_expert_scale")
        })
        .transpose()?;

    Ok(Some(ResidentGemmaParallelMoeBuffers {
        post_feedforward_norm_1: required_norm(
            layer.post_feedforward_norm_1.as_ref(),
            "resident_gemma4_post_feedforward_norm_1",
        )?,
        moe: metal.resolve_moe_routed_weights(parts.router, parts.experts)?,
        top_k: parts.top_k,
        router_norm,
        per_expert_scale,
        pre_feedforward_norm_2: required_norm(
            layer.pre_feedforward_norm_2.as_ref(),
            "resident_gemma4_pre_feedforward_norm_2",
        )?,
        post_feedforward_norm_2: required_norm(
            layer.post_feedforward_norm_2.as_ref(),
            "resident_gemma4_post_feedforward_norm_2",
        )?,
        dense_inter_dim,
    }))
}

/// Vrai si toutes les projections des experts sont affines : le stack MoE
/// résident (`build_stacked_affine`) n'accepte rien d'autre.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn experts_are_affine(experts: &[GatedMlp]) -> bool {
    experts.iter().all(|expert| {
        let (gate, up, down) = expert.projections();
        [gate, up, down]
            .iter()
            .all(|linear| linear.weight().affine_quantized().is_some())
    })
}

impl CausalDecoder {
    /// Vrai si la tête MTP tient le contrat du decode résident. Sinon (MoE sans
    /// porte de sortie, routeur non softmax, experts non affines), la raison est
    /// tracée et l'arène MTP reste absente.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(in crate::decoder) fn resident_mtp_head_supported(&self, head: &MtpHead) -> bool {
        let FeedForward::Moe(mlp) = &head.layer.mlp else {
            return true;
        };
        let reason = if !self.config.attn_output_gate {
            Some("attn_output_gate absent")
        } else {
            match mlp.shared_metal_parts() {
                None => Some("MoE hors contrat (softmax + expert partagé gated)"),
                Some((_, experts, ..)) if !experts_are_affine(experts) => {
                    Some("experts non affines")
                }
                Some(_) => None,
            }
        };
        if let Some(reason) = reason {
            if crate::decoder::flags::trace_resident_enabled() {
                eprintln!("decode résident full: arène MTP désactivée, tête MoE : {reason}");
            }
            return false;
        }
        true
    }

    /// Buffers résidents de la couche de la tête MTP : MLP dense (27B) ou MoE
    /// à expert partagé (35B-A3B), même résolution que la couche du tronc.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur typée pour une tête MoE hors du contrat résident
    /// (routeur non softmax, expert partagé absent, experts non affines).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn resident_mtp_layer(
        &self,
        metal: &MetalExecutor,
        head: &MtpHead,
        qkv_proj: Option<MetalLinearWeightBuffers>,
        v_proj: &Linear,
        q_norm: &Tensor,
        k_norm: &Tensor,
    ) -> Result<ResidentMtpLayer> {
        let theta = self.config.rope_theta.ok_or_else(|| {
            InferError::Config("rope_theta absent (setup MTP résident)".to_string())
        })?;
        let head_dim = self.config.head_dim.ok_or_else(|| {
            InferError::Config("head_dim absent (setup MTP résident)".to_string())
        })?;
        let rope_frequencies =
            metal.rope_frequencies(theta, self.config.rope_dims.unwrap_or(head_dim))?;
        let input_norm = metal
            .cached_buffer_from_f32(head.layer.input_norm.data(), "resident_mtp_input_norm")?;
        let q_proj = metal.resolve_linear_weight_buffers(
            head.layer.attention.q_proj.weight(),
            "resident_mtp_q_proj",
        )?;
        let k_proj = metal.resolve_linear_weight_buffers(
            head.layer.attention.k_proj.weight(),
            "resident_mtp_k_proj",
        )?;
        let v_proj = metal.resolve_linear_weight_buffers(v_proj.weight(), "resident_mtp_v_proj")?;
        let o_proj = metal.resolve_linear_weight_buffers(
            head.layer.attention.o_proj.weight(),
            "resident_mtp_o_proj",
        )?;
        let q_norm = metal.cached_buffer_from_f32(q_norm.data(), "resident_mtp_q_norm")?;
        let k_norm = metal.cached_buffer_from_f32(k_norm.data(), "resident_mtp_k_norm")?;
        let post_norm = metal.cached_buffer_from_f32(
            head.layer.post_attention_norm.data(),
            "resident_mtp_post_norm",
        )?;
        match &head.layer.mlp {
            FeedForward::Dense(mlp) => {
                let (gate_proj, up_proj, down_proj) = mlp.projections();
                Ok(ResidentMtpLayer::Dense(ResidentFullDenseBuffers {
                    rope_frequencies,
                    sigmoid_moe: None,
                    input_norm,
                    qkv_proj,
                    value_norm: false,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm: Some(q_norm),
                    k_norm: Some(k_norm),
                    post_norm,
                    pre_feedforward_norm: None,
                    post_feedforward_norm: None,
                    layer_scalar: None,
                    gate_proj: metal
                        .resolve_linear_weight_buffers(gate_proj.weight(), "resident_mtp_gate")?,
                    up_proj: metal
                        .resolve_linear_weight_buffers(up_proj.weight(), "resident_mtp_up")?,
                    down_proj: metal
                        .resolve_linear_weight_buffers(down_proj.weight(), "resident_mtp_down")?,
                    parallel_moe: None,
                }))
            }
            FeedForward::Moe(mlp) => {
                if !self.config.attn_output_gate {
                    return Err(InferError::Config(
                        "tête MTP MoE résidente : attn_output_gate requis".to_string(),
                    ));
                }
                let (router, experts, top_k, shared_expert, shared_gate) =
                    mlp.shared_metal_parts().ok_or_else(|| {
                        InferError::Config(
                            "tête MTP MoE hors contrat résident (softmax + expert partagé gated)"
                                .to_string(),
                        )
                    })?;
                if !experts_are_affine(experts) {
                    return Err(InferError::Config(
                        "tête MTP MoE résidente : experts affines requis (quantifier à la charge)"
                            .to_string(),
                    ));
                }
                Ok(ResidentMtpLayer::Moe(ResidentFullMoeBuffers {
                    rope_frequencies,
                    input_norm,
                    qkv_proj,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    post_norm,
                    pre_feedforward_norm: None,
                    post_feedforward_norm: None,
                    layer_scalar: None,
                    moe: metal.resolve_moe_shared_weights(
                        router,
                        experts,
                        shared_expert,
                        shared_gate,
                    )?,
                    top_k,
                }))
            }
        }
    }

    /// Renvoie `true` si le decode résident COMPLET (1c) est applicable : un
    /// executor Metal, des dimensions GQA valides, un lm_head biasless (argmax
    /// GPU), et TOUTES les couches encodables en résident
    /// ([`DecoderLayer::supports_resident_full`]).
    ///
    /// Validation EN AMONT (réserve majeure 6) : le forward résident est
    /// tout-ou-rien — soit le command buffer unique est entièrement GPU, soit on
    /// retombe sur le per-op AVANT de commencer, jamais un readback CPU au milieu.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(crate) fn supports_resident_full_decode(&self) -> bool {
        let unsupported = self.resident_full_decode_unsupported_reason();
        if let Some(reason) = unsupported.as_ref() {
            if crate::decoder::flags::trace_resident_enabled() {
                eprintln!("decode résident full désactivé: {reason}");
            }
            return false;
        }
        true
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn resident_full_decode_unsupported_reason(&self) -> Option<String> {
        if self.resident_metal().is_none() {
            return Some("executor Metal absent".to_string());
        }
        if self.config.head_dim.is_none() {
            return Some("head_dim absent".to_string());
        }
        if self.config.num_attention_heads == 0 {
            return Some("num_attention_heads nul".to_string());
        }
        for index in 0..self.layers.len() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let Ok(head_dim) = self.plan.layers[index].resident.head_dim() else {
                return Some(format!("couche {index}: head_dim absent"));
            };
            let kv_heads = self.plan.layers[index].resident.kv_heads;
            if head_dim == 0 || kv_heads == 0 || self.config.num_attention_heads % kv_heads != 0 {
                return Some(format!(
                    "couche {index}: GQA invalide q_heads={} kv_heads={kv_heads} head_dim={head_dim}",
                    self.config.num_attention_heads
                ));
            }
        }
        if self.lm_head.bias().is_some() {
            return Some("lm_head biaisé".to_string());
        }
        // Le chemin full-attn résident fusionne TOUJOURS norm+RoPE à la position
        // (`encode_rms_norm_rope_decode`) → exiger rope_theta présent (sinon le
        // per-op ferait rms_norm sans RoPE, divergence).
        if self.config.rope_theta.is_none() {
            return Some("rope_theta absent".to_string());
        }
        // Les kernels résidents n'implémentent que le rotate-half : tout autre
        // appariement RoPE retombe sur le chemin per-op (qui le supporte).
        if self.config.rope_style != RopeStyle::Halves {
            return Some(format!(
                "rope_style {:?} non supporté",
                self.config.rope_style
            ));
        }
        // Les kernels résidents appliquent aussi des positions RoPE brutes :
        // exclure tout modèle à rope_scaling linear (defense-in-depth — Gemma
        // est déjà hors périmètre via sa double norme feed-forward par couche).
        if self.config.rope_position_scale.is_some() {
            return Some("rope_position_scale présent".to_string());
        }
        if !decode_resident_full_linear_enabled() && self.has_resident_linear_attention_layer() {
            return Some(
                "couches linear-attn en decode résident full désactivées \
                 (SARAGOSSA_RUST_DECODE_RESIDENT_FULL_LINEAR=0)"
                    .to_string(),
            );
        }
        self.layers.iter().enumerate().find_map(|(index, layer)| {
            if layer.supports_resident_full() {
                None
            } else {
                let reason = resident_full_layer_unsupported_reason(layer)
                    .unwrap_or_else(|| "raison inconnue".to_string());
                Some(format!("couche {index}: {reason}"))
            }
        })
    }

    /// KV résident bf16 par défaut pour une génération : échantillonnée, ou
    /// greedy sur un prompt d'au moins `kv_bf16_greedy_min_tokens` positions, où
    /// la bande passante KV domine le decode (greedy MTP 32k 35,6 → 40,9 tok/s,
    /// 64k 25,7 → 31,4 tok/s, empreinte −2,3 / −4,6 Go, 25 oct. 2026, 27B 4 bits ;
    /// seule divergence de texte vue à 64k, un near-tie de marge 0,0015 contre
    /// 3,09 en médiane). Le greedy court reste f32 pour ses oracles md5 ; les
    /// arènes d'extension, TTS et oracles passent `false` : leurs lignes relues
    /// vers le cache CPU restent f32 exactes. Le DFlash résident suit cette règle.
    // NOTE: Les oracles md5 du harnais pairwise portent sur des prompts courts
    // (≤ 3,5k tokens) et ne franchissent pas ce seuil ; ctxbench vérifie des
    // marqueurs, pas des md5.
    pub(in crate::decoder) fn resident_kv_bf16(sampled: bool, prompt_len: usize) -> bool {
        sampled || prompt_len >= crate::runtime_flags::kv_bf16_greedy_min_tokens()
    }

    /// Prépare le decode full-attn résident : alloue les buffers KV GPU des
    /// couches full-attn et les seed depuis le K/V (rope'd) du prefill (CPU,
    /// `keys`/`values`). Une couche sans KV prefill cohérent reste sur le chemin
    /// CPU (`full` laissé à `None`) → l'activation est sûre et incrémentale.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la compilation du kernel résident, une allocation ou
    /// le seed échoue.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(in crate::decoder) fn setup_resident_decode(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        kv_bf16: bool,
    ) -> Result<()> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(());
        };
        let q_heads = self.config.num_attention_heads;
        if q_heads == 0 {
            return Ok(());
        }
        let prefill_len = cache.position;
        let capacity = prefill_len
            .checked_add(max_new_tokens)
            .ok_or_else(|| InferError::Dimension("capacité KV résidente déborde".to_string()))?;
        if capacity == 0 {
            return Ok(());
        }
        let arena = DecodeResidentState::new(metal.device().clone())?;
        for (index, layer_cache) in cache.layers.iter_mut().enumerate() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let head_dim = self.plan.layers[index].resident.head_dim()?;
            let kv_heads = self.plan.layers[index].resident.kv_heads;
            if head_dim == 0 || kv_heads == 0 || q_heads % kv_heads != 0 {
                continue;
            }
            let kv_dim = kv_heads.checked_mul(head_dim).ok_or_else(|| {
                InferError::Dimension("kv_dim résident full-attn déborde".to_string())
            })?;
            // Seed depuis le K/V (rope'd) du prefill ; si absent/incohérent, la
            // couche reste sur le chemin CPU (oracle), pas d'erreur.
            if layer_cache.keys.len() != prefill_len * kv_dim
                || layer_cache.values.len() != prefill_len * kv_dim
            {
                continue;
            }
            layer_cache.full = Some(resident_full_attention_state(
                &arena,
                layer_cache,
                (capacity, prefill_len),
                (q_heads, kv_heads, head_dim),
                kv_bf16,
                (
                    self.plan.layers[index].resident.sliding_window.is_some(),
                    self.layer_kv_adoption_allowed(index),
                ),
                None,
            )?);
        }
        Ok(())
    }

    /// Prépare le decode résident COMPLET (1c) : valide que TOUS les états par
    /// couche sont prêts (KV full-attn seedable depuis le prefill, état conv/ssm
    /// linear-attn peuplé par le prefill résident per-op), alloue l'arène + le
    /// ping-pong hidden + le buffer `u32` du token, puis seed les KV full-attn.
    ///
    /// Renvoie `Ok(false)` (tout-ou-rien, MAJEUR 6) si une précondition manque
    /// → l'appelant retombe sur le per-op SANS mutation laissée (validation AVANT
    /// seeding) ; `Ok(true)` si l'arène résidente est prête dans `cache.resident`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la compilation des kernels, une allocation ou un seed
    /// échoue.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(in crate::decoder) fn setup_resident_full_decode(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        kv_bf16: bool,
    ) -> Result<bool> {
        self.setup_resident_full_decode_with_slot(cache, max_new_tokens, draft_headroom, 0, kv_bf16)
    }

    /// Variante light-batch de [`Self::setup_resident_full_decode`] : `slot`
    /// namespace le scratch label-keyed de l'exécuteur partagé pour ce flux
    /// (slot 0 = chemin mono-flux historique, clés inchangées).
    ///
    /// `draft_headroom` = profondeur de draft spéculatif (0 hors spéculatif). Le
    /// decode spéculatif appende les lignes de draft AVANT de tronquer les rejetées :
    /// la longueur KV dépasse donc transitoirement le nombre de tokens commités, de
    /// jusqu'à `max_draft`. Sans cette marge, une génération qui va au bout de son
    /// budget déborde (`append KV résident: capacité N atteinte`) — observé à D3,
    /// latent à D2 selon l'alignement du dernier pas.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(in crate::decoder) fn setup_resident_full_decode_with_slot(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        slot: u64,
        kv_bf16: bool,
    ) -> Result<bool> {
        self.setup_resident_full_decode_inner(
            cache,
            max_new_tokens,
            draft_headroom,
            slot,
            kv_bf16,
            None,
        )
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(in crate::decoder) fn setup_resident_full_decode_with_mtp_history(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        kv_bf16: bool,
        history: Option<&LayerKvCache>,
    ) -> Result<bool> {
        self.setup_resident_full_decode_inner(
            cache,
            max_new_tokens,
            draft_headroom,
            0,
            kv_bf16,
            history,
        )
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "setup commun aux slots et au semis MTP"
    )]
    fn setup_resident_full_decode_inner(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        slot: u64,
        kv_bf16: bool,
        mtp_history: Option<&LayerKvCache>,
    ) -> Result<bool> {
        let Some(metal) = self.resident_metal() else {
            return Ok(false);
        };
        let Some(base_head_dim) = self.config.head_dim else {
            return Ok(false);
        };
        let q_heads = self.config.num_attention_heads;
        let base_kv_heads = self.config.num_key_value_heads;
        if q_heads == 0 || base_kv_heads == 0 || base_head_dim == 0 {
            return Ok(false);
        }
        let hidden = self.final_norm.data().len();
        if hidden == 0 {
            return Ok(false);
        }
        let prefill_len = cache.position;
        let capacity = prefill_len
            .checked_add(max_new_tokens)
            .and_then(|value| value.checked_add(draft_headroom))
            .ok_or_else(|| InferError::Dimension("capacité KV résidente déborde".to_string()))?;
        if capacity == 0 {
            return Ok(false);
        }
        // Validation AVANT toute mutation (tout-ou-rien) : KV full-attn seedable et
        // état conv/ssm linear-attn présent (peuplé par le prefill résident per-op).
        for (index, layer_cache) in cache.layers.iter().enumerate() {
            if self.plan.layers[index].resident_full {
                let head_dim = self.plan.layers[index].resident.head_dim()?;
                let kv_heads = self.plan.layers[index].resident.kv_heads;
                if head_dim == 0 || kv_heads == 0 || q_heads % kv_heads != 0 {
                    return Ok(false);
                }
                let kv_dim = kv_heads.checked_mul(head_dim).ok_or_else(|| {
                    InferError::Dimension("kv_dim résident full-attn déborde".to_string())
                })?;
                if layer_cache.keys.len() != prefill_len * kv_dim
                    || layer_cache.values.len() != prefill_len * kv_dim
                {
                    if crate::decoder::flags::trace_resident_enabled() {
                        eprintln!(
                            "decode résident full setup désactivé: couche {index} KV full len keys={} values={} attendu={}",
                            layer_cache.keys.len(),
                            layer_cache.values.len(),
                            prefill_len * kv_dim
                        );
                    }
                    return Ok(false);
                }
            } else if layer_cache.linear.metal_state().is_none() {
                if crate::decoder::flags::trace_resident_enabled() {
                    eprintln!(
                        "decode résident full setup désactivé: couche {index} état linear-attn Metal absent"
                    );
                }
                return Ok(false);
            }
        }
        // NOTE: arène hors budget mémoire → on DÉGRADE vers le decode per-op
        // (empreinte plus basse) au lieu d'échouer la génération — même patron
        // de repli que les early-returns voisins. C'est l'esprit de la garde :
        // continuer avec moins de mémoire, jamais geler ni casser le tour.
        if let Err(error) = self.check_resident_full_decode_allocation(
            cache,
            capacity,
            hidden,
            max_new_tokens,
            kv_bf16,
            mtp_history,
        ) {
            if crate::decoder::flags::trace_resident_enabled() {
                eprintln!("decode résident full setup désactivé: budget mémoire ({error})");
            }
            return Ok(false);
        }
        // Instrumentation Phase 2 (byte-id, hors chemin prod) : chiffre les
        // sous-postes du setup pour distinguer l'invariant (poolable) du
        // prompt-dépendant. Cf. `SARAGOSSA_RUST_MTP_SETUP_TRACE`.
        let trace_setup = crate::decoder::flags::mtp_setup_trace_enabled();
        if trace_setup {
            // Vide l'accumulateur global avant la boucle pour n'attribuer que
            // les concats de CE setup.
            let _ = crate::metal_backend::take_concat_profile();
        }
        let t_weights = trace_setup.then(std::time::Instant::now);
        // Alloc GPU avant la construction des buffers de poids : le delta émis au
        // trace mesure la VRAM ajoutée par les concats (retenue par le cache concat
        // quand il est actif, transitoire sinon) — coût mémoire du cache.
        let alloc_before = trace_setup.then(|| metal.device().current_allocated_size());
        let mut layer_buffers = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            if self.plan.layers[index].resident_full {
                let AttentionBlock::Full(attention) = &layer.attention else {
                    return Ok(false);
                };
                // Sans QK-norm (Llama, Mistral), seul le tail dense est câblé.
                let (q_norm, k_norm) = (attention.q_norm.as_ref(), attention.k_norm.as_ref());
                if q_norm.is_some() != k_norm.is_some() {
                    return Ok(false);
                }
                // Même géométrie que le decode, résolue une seule fois par couche.
                let theta = self.config.rope_theta.ok_or_else(|| {
                    InferError::Config("rope_theta absent (setup résident)".to_string())
                })?;
                let rope = self.plan.layers[index]
                    .resident
                    .resident_full_attn_layer_dims(0, 0, 0.0, theta)?;
                let rope_frequencies = metal.rope_frequencies_scaled(
                    rope.theta,
                    rope.rope_frequency_dim,
                    self.config.rope_llama3,
                )?;
                let v_proj = attention.resident_v_proj();
                let Some(post_norm) = layer.post_attention_norm.as_ref() else {
                    return Ok(false);
                };
                // MoE flint : expert partagé sans gate porté par le tail dense,
                // routé sigmoïde en plus (cf. `FullAttnDenseLayerWeights::sigmoid_moe`).
                let sigmoid_moe = match layer.mlp.as_ref() {
                    Some(FeedForward::Moe(mlp)) => mlp.sigmoid_metal_parts(),
                    _ => None,
                };
                match layer.mlp.as_ref() {
                    Some(FeedForward::Moe(mlp)) if sigmoid_moe.is_none() => {
                        let (Some(q_norm), Some(k_norm)) = (q_norm, k_norm) else {
                            return Ok(false);
                        };
                        let (pre_feedforward_norm, post_feedforward_norm, layer_scalar) =
                            resolve_gemma_tail_buffers(metal, layer)?;
                        let input_norm = metal.cached_buffer_from_f32(
                            layer.input_norm.data(),
                            "resident_full_input_norm",
                        )?;
                        let qkv_proj = if decode_resident_full_qkv_concat_enabled() {
                            match metal.resolve_concat_linear_weight_buffers(
                                &[
                                    attention.q_proj.weight(),
                                    attention.k_proj.weight(),
                                    v_proj.weight(),
                                ],
                                "resident_full_qkv_proj",
                            ) {
                                Ok(weights) => Some(weights),
                                Err(InferError::Dimension(_)) => None,
                                Err(error) => return Err(error),
                            }
                        } else {
                            None
                        };
                        let o_proj = metal.resolve_linear_weight_buffers(
                            attention.o_proj.weight(),
                            "resident_full_o_proj",
                        )?;
                        let q_norm =
                            metal.cached_buffer_from_f32(q_norm.data(), "resident_full_q_norm")?;
                        let k_norm =
                            metal.cached_buffer_from_f32(k_norm.data(), "resident_full_k_norm")?;
                        let post_norm = metal
                            .cached_buffer_from_f32(post_norm.data(), "resident_full_post_norm")?;
                        if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                            mlp.shared_metal_parts()
                        {
                            layer_buffers.push(ResidentLayerBuffers::FullMoe(
                                ResidentFullMoeBuffers {
                                    rope_frequencies,
                                    input_norm,
                                    qkv_proj,
                                    q_proj: metal.resolve_linear_weight_buffers(
                                        attention.q_proj.weight(),
                                        "resident_full_q_proj",
                                    )?,
                                    k_proj: metal.resolve_linear_weight_buffers(
                                        attention.k_proj.weight(),
                                        "resident_full_k_proj",
                                    )?,
                                    v_proj: metal.resolve_linear_weight_buffers(
                                        v_proj.weight(),
                                        "resident_full_v_proj",
                                    )?,
                                    o_proj,
                                    q_norm,
                                    k_norm,
                                    post_norm,
                                    pre_feedforward_norm,
                                    post_feedforward_norm,
                                    layer_scalar,
                                    moe: metal.resolve_moe_shared_weights(
                                        router,
                                        experts,
                                        shared_expert,
                                        shared_gate,
                                    )?,
                                    top_k,
                                },
                            ));
                        } else if let Some((router, experts, top_k)) = mlp.metal_parts() {
                            let Some(qkv_proj) = qkv_proj else {
                                return Ok(false);
                            };
                            layer_buffers.push(ResidentLayerBuffers::FullRouted(
                                ResidentFullRoutedBuffers {
                                    rope_frequencies,
                                    input_norm,
                                    qkv_proj,
                                    o_proj,
                                    q_norm,
                                    k_norm,
                                    post_norm,
                                    pre_feedforward_norm,
                                    post_feedforward_norm,
                                    layer_scalar,
                                    moe: metal.resolve_moe_routed_weights(router, experts)?,
                                    top_k,
                                },
                            ));
                        } else {
                            return Ok(false);
                        }
                    }
                    Some(mlp) => {
                        let (dense_mlp, sigmoid_moe) = match (mlp, sigmoid_moe) {
                            (FeedForward::Dense(mlp), _) => (mlp.as_ref(), None),
                            (FeedForward::Moe(_), Some((router, experts, top_k, shared))) => (
                                shared,
                                Some((metal.resolve_moe_routed_weights(router, experts)?, top_k)),
                            ),
                            (FeedForward::Moe(_), None) => return Ok(false),
                        };
                        let (pre_feedforward_norm, post_feedforward_norm, layer_scalar) =
                            resolve_gemma_tail_buffers(metal, layer)?;
                        let (gate_proj, up_proj, down_proj) = dense_mlp.projections();
                        let dense_inter_dim =
                            gate_proj.weight().shape().first().copied().ok_or_else(|| {
                                InferError::Dimension(
                                    "gate_proj Gemma4 sans dimension de sortie".to_string(),
                                )
                            })?;
                        let parallel_moe = resolve_gemma_parallel_moe_buffers(
                            metal,
                            layer,
                            hidden,
                            dense_inter_dim,
                        )?;
                        let qkv_sources = [
                            attention.q_proj.weight(),
                            attention.k_proj.weight(),
                            v_proj.weight(),
                        ];
                        // NOTE: flint (sinks) concatène q/k/v : une projection au
                        // lieu de trois, chaque ligne de qmv calculée à
                        // l'identique. Sa copie des poids adossés au stockage
                        // (~250 Mo) n'est faite que si elle tient, elle comprise,
                        // dans le budget VRAM ; sinon trois projections. Les
                        // autres modèles gardent leur règle : aucune duplication.
                        let concat_allowed = if self.config.attention_sinks {
                            metal.concat_copy_fits_vram_budget(&qkv_sources)
                        } else {
                            !metal.concat_would_duplicate_affine_storage(&qkv_sources)
                        };
                        let qkv_proj =
                            if decode_resident_full_qkv_concat_enabled() && concat_allowed {
                                match metal.resolve_concat_linear_weight_buffers(
                                    &qkv_sources,
                                    "resident_dense_full_qkv_proj",
                                ) {
                                    Ok(weights) => Some(weights),
                                    Err(InferError::Dimension(_)) => None,
                                    Err(error) => return Err(error),
                                }
                            } else {
                                None
                            };
                        layer_buffers.push(ResidentLayerBuffers::FullDense(
                            ResidentFullDenseBuffers {
                                rope_frequencies,
                                input_norm: metal.cached_buffer_from_f32(
                                    layer.input_norm.data(),
                                    "resident_dense_full_input_norm",
                                )?,
                                qkv_proj,
                                value_norm: attention.value_norm,
                                q_proj: metal.resolve_linear_weight_buffers(
                                    attention.q_proj.weight(),
                                    "resident_dense_full_q_proj",
                                )?,
                                k_proj: metal.resolve_linear_weight_buffers(
                                    attention.k_proj.weight(),
                                    "resident_dense_full_k_proj",
                                )?,
                                v_proj: metal.resolve_linear_weight_buffers(
                                    v_proj.weight(),
                                    "resident_dense_full_v_proj",
                                )?,
                                o_proj: metal.resolve_linear_weight_buffers(
                                    attention.o_proj.weight(),
                                    "resident_dense_full_o_proj",
                                )?,
                                q_norm: q_norm
                                    .map(|norm| {
                                        metal.cached_buffer_from_f32(
                                            norm.data(),
                                            "resident_dense_full_q_norm",
                                        )
                                    })
                                    .transpose()?,
                                k_norm: k_norm
                                    .map(|norm| {
                                        metal.cached_buffer_from_f32(
                                            norm.data(),
                                            "resident_dense_full_k_norm",
                                        )
                                    })
                                    .transpose()?,
                                post_norm: metal.cached_buffer_from_f32(
                                    post_norm.data(),
                                    "resident_dense_full_post_norm",
                                )?,
                                pre_feedforward_norm,
                                post_feedforward_norm,
                                layer_scalar,
                                gate_proj: metal.resolve_linear_weight_buffers(
                                    gate_proj.weight(),
                                    "resident_dense_gate_proj",
                                )?,
                                up_proj: metal.resolve_linear_weight_buffers(
                                    up_proj.weight(),
                                    "resident_dense_up_proj",
                                )?,
                                down_proj: metal.resolve_linear_weight_buffers(
                                    down_proj.weight(),
                                    "resident_dense_down_proj",
                                )?,
                                parallel_moe,
                                sigmoid_moe,
                            },
                        ));
                    }
                    _ => layer_buffers.push(ResidentLayerBuffers::Other),
                }
            } else {
                let AttentionBlock::Linear(linear) = &layer.attention else {
                    return Ok(false);
                };
                let Some(post_norm) = layer.post_attention_norm.as_ref() else {
                    return Ok(false);
                };
                match layer.mlp.as_ref() {
                    Some(FeedForward::Moe(mlp)) => {
                        let Some((router, experts, top_k, shared_expert, shared_gate)) =
                            mlp.shared_metal_parts()
                        else {
                            return Ok(false);
                        };
                        layer_buffers.push(ResidentLayerBuffers::LinearMoe(
                            ResidentLinearMoeBuffers {
                                input_norm: metal.cached_buffer_from_f32(
                                    layer.input_norm.data(),
                                    "resident_linear_input_norm",
                                )?,
                                linear: metal.resolve_linear_attn_resident_dense_weights(
                                    linear.resident_weights(),
                                )?,
                                post_norm: metal.cached_buffer_from_f32(
                                    post_norm.data(),
                                    "resident_linear_post_norm",
                                )?,
                                moe: metal.resolve_moe_shared_weights(
                                    router,
                                    experts,
                                    shared_expert,
                                    shared_gate,
                                )?,
                                top_k,
                            },
                        ));
                    }
                    Some(FeedForward::Dense(mlp)) => {
                        let (gate_proj, up_proj, down_proj) = mlp.projections();
                        layer_buffers.push(ResidentLayerBuffers::LinearDense(
                            ResidentLinearDenseBuffers {
                                input_norm: metal.cached_buffer_from_f32(
                                    layer.input_norm.data(),
                                    "resident_dense_linear_input_norm",
                                )?,
                                linear: metal.resolve_linear_attn_resident_dense_weights(
                                    linear.resident_weights(),
                                )?,
                                post_norm: metal.cached_buffer_from_f32(
                                    post_norm.data(),
                                    "resident_dense_linear_post_norm",
                                )?,
                                gate_proj: metal.resolve_linear_weight_buffers(
                                    gate_proj.weight(),
                                    "resident_dense_gate_proj",
                                )?,
                                up_proj: metal.resolve_linear_weight_buffers(
                                    up_proj.weight(),
                                    "resident_dense_up_proj",
                                )?,
                                down_proj: metal.resolve_linear_weight_buffers(
                                    down_proj.weight(),
                                    "resident_dense_down_proj",
                                )?,
                            },
                        ));
                    }
                    _ => layer_buffers.push(ResidentLayerBuffers::Other),
                }
            }
        }
        if let Some(t) = t_weights {
            let (concat_us, concat_count) = crate::metal_backend::take_concat_profile();
            let gpu_alloc_delta_mb = alloc_before
                .map(|before| {
                    metal
                        .device()
                        .current_allocated_size()
                        .saturating_sub(before) as f64
                        / 1e6
                })
                .unwrap_or(0.0);
            eprintln!(
                "mtp_setup weight_buffers_us={} concat_us={concat_us} concat_count={concat_count} layers={} gpu_alloc_delta_mb={gpu_alloc_delta_mb:.1}",
                t.elapsed().as_micros(),
                self.layers.len()
            );
        }
        let t_arena_new = trace_setup.then(std::time::Instant::now);
        let mut arena = DecodeResidentState::new(metal.device().clone())?;
        if let Some(t) = t_arena_new {
            eprintln!("mtp_setup arena_new_kernels_us={}", t.elapsed().as_micros());
        }
        arena.set_scratch_namespace(slot);
        if self.config.parallel_moe {
            arena.prepare_pipeline_scratch(RESIDENT_PIPELINE_WINDOW);
        }
        let t_kv_seed = trace_setup.then(std::time::Instant::now);
        for (index, layer_cache) in cache.layers.iter_mut().enumerate() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let head_dim = self.plan.layers[index].resident.head_dim()?;
            let kv_heads = self.plan.layers[index].resident.kv_heads;
            let sinks = match &self.layers[index].attention {
                AttentionBlock::Full(attention) => attention.sinks.as_ref(),
                AttentionBlock::Linear(_) => None,
            };
            match resident_full_attention_state(
                &arena,
                layer_cache,
                (capacity, prefill_len),
                (q_heads, kv_heads, head_dim),
                kv_bf16,
                // Les sinks n'ont pas de variante quantifiée : KV dense, comme
                // une fenêtre glissante.
                (
                    self.plan.layers[index].resident.sliding_window.is_some() || sinks.is_some(),
                    self.layer_kv_adoption_allowed(index),
                ),
                self.memory_guard.as_ref(),
            ) {
                Ok(mut full) => {
                    if let Some(sinks) = sinks {
                        full.set_sinks(
                            &arena,
                            metal
                                .cached_buffer_from_f32(sinks.data(), "resident_attention_sinks")?,
                        )?;
                    }
                    layer_cache.full = Some(full);
                }
                // Adoption ratée hors budget : decode per-op, comme la garde.
                Err(InferError::MemoryGuard(error)) => {
                    for layer_cache in &mut cache.layers {
                        layer_cache.full = None;
                    }
                    if crate::decoder::flags::trace_resident_enabled() {
                        eprintln!("decode résident full setup désactivé: budget mémoire ({error})");
                    }
                    return Ok(false);
                }
                Err(error) => return Err(error),
            }
        }
        if let Some(t) = t_kv_seed {
            eprintln!(
                "mtp_setup kv_seed_us={} kv_bf16={kv_bf16}",
                t.elapsed().as_micros()
            );
        }
        let t_mtp_arena = trace_setup.then(std::time::Instant::now);
        let hidden_a = arena.persistent(hidden, GpuElement::F32)?;
        let hidden_b = arena.persistent(hidden, GpuElement::F32)?;
        let mut pipeline_hidden_ring = Vec::with_capacity(RESIDENT_PIPELINE_WINDOW);
        pipeline_hidden_ring.push((hidden_a.clone(), hidden_b.clone()));
        for _ in 1..RESIDENT_PIPELINE_WINDOW {
            pipeline_hidden_ring.push((
                arena.persistent(hidden, GpuElement::F32)?,
                arena.persistent(hidden, GpuElement::F32)?,
            ));
        }
        let index = arena.persistent(1, GpuElement::U32)?;
        let mut index_ring = Vec::with_capacity(RESIDENT_PIPELINE_WINDOW);
        for _ in 0..RESIDENT_PIPELINE_WINDOW {
            index_ring.push(arena.persistent(1, GpuElement::U32)?);
        }
        // Une tête hors contrat résident désactive l'arène MTP (trace) au lieu de
        // faire échouer tout le decode résident : même politique qu'avant la tête MoE.
        let mtp =
            if let Some(head) = self
                .mtp
                .as_ref()
                .filter(|head| self.resident_mtp_head_supported(head))
            {
                let q_norm = head.layer.attention.q_norm.as_ref().ok_or_else(|| {
                    InferError::Config("q_norm MTP manquant (résident)".to_string())
                })?;
                let k_norm = head.layer.attention.k_norm.as_ref().ok_or_else(|| {
                    InferError::Config("k_norm MTP manquant (résident)".to_string())
                })?;
                let v_proj = head.layer.attention.v_proj.as_ref().ok_or_else(|| {
                    InferError::Config("v_proj MTP manquant (résident)".to_string())
                })?;
                let qkv_sources = [
                    head.layer.attention.q_proj.weight(),
                    head.layer.attention.k_proj.weight(),
                    v_proj.weight(),
                ];
                let qkv_proj = if metal.concat_would_duplicate_affine_storage(&qkv_sources) {
                    None
                } else {
                    match metal
                        .resolve_concat_linear_weight_buffers(&qkv_sources, "resident_mtp_qkv_proj")
                    {
                        Ok(weights) => Some(weights),
                        Err(InferError::Dimension(_)) => None,
                        Err(error) => return Err(error),
                    }
                };
                // KV de l'arène MTP : même dtype f32/bf16 résolu que le KV principal,
                // jamais quantifié (son oracle compare les octets bruts).
                let t_seed = trace_setup.then(std::time::Instant::now);
                let kv = if let Some(history) = mtp_history {
                    match resident_full_attention_state(
                        &arena,
                        history,
                        (capacity, history.len()),
                        (q_heads, base_kv_heads, base_head_dim),
                        kv_bf16,
                        (true, true),
                        self.memory_guard.as_ref(),
                    ) {
                        Ok(kv) => kv,
                        Err(InferError::MemoryGuard(error)) => {
                            // Le claim peut être pris après l'estimation. Le
                            // tronc déjà installé doit rendre ses allocations
                            // et ses claims avant la reconstruction f32.
                            for layer_cache in &mut cache.layers {
                                layer_cache.full = None;
                            }
                            cache.resident = None;
                            if crate::decoder::flags::trace_resident_enabled() {
                                eprintln!(
                                    "decode résident MTP setup désactivé: budget mémoire ({error})"
                                );
                            }
                            return Ok(false);
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    arena.full_attention_dense(
                        capacity,
                        q_heads,
                        base_kv_heads,
                        base_head_dim,
                        kv_bf16,
                    )?
                };
                if let (Some(start), Some(history)) = (t_seed, mtp_history) {
                    eprintln!(
                        "mtp_setup seed_mtp_history_us={} history_len={}",
                        start.elapsed().as_micros(),
                        history.len(),
                    );
                }
                // devtools est aussi actif par défaut en release. Garder le
                // coût d'allocation au setup lorsque l'oracle est demandé.
                #[cfg(feature = "devtools")]
                let append_oracle_kv =
                    crate::decoder::flags::env_flag("SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE", false)
                        .then(|| {
                            arena.full_attention_dense(
                                capacity,
                                q_heads,
                                base_kv_heads,
                                base_head_dim,
                                kv_bf16,
                            )
                        })
                        .transpose()?;
                let hidden_a = arena.persistent(hidden, GpuElement::F32)?;
                let hidden_b = arena.persistent(hidden, GpuElement::F32)?;
                let index = arena.persistent(1, GpuElement::U32)?;
                let draft_indices = arena.persistent(max_new_tokens.max(1), GpuElement::U32)?;
                let verify_hidden_rows = arena.persistent(
                    3usize.checked_mul(hidden).ok_or_else(|| {
                        InferError::Dimension("MTP verify hidden rows déborde".to_string())
                    })?,
                    GpuElement::F32,
                )?;
                let pending_append_indices = arena.persistent(2, GpuElement::U32)?;
                let embedding = arena.persistent(hidden, GpuElement::F32)?;
                let concat = arena.persistent(
                    hidden.checked_mul(2).ok_or_else(|| {
                        InferError::Dimension("MTP concat hidden déborde".to_string())
                    })?,
                    GpuElement::F32,
                )?;
                let fc_out = arena.persistent(hidden, GpuElement::F32)?;
                Some(ResidentMtpArena {
                    pre_fc_norm_embedding: metal.cached_buffer_from_f32(
                        head.pre_fc_norm_embedding.data(),
                        "resident_mtp_pre_fc_norm_embedding",
                    )?,
                    pre_fc_norm_hidden: metal.cached_buffer_from_f32(
                        head.pre_fc_norm_hidden.data(),
                        "resident_mtp_pre_fc_norm_hidden",
                    )?,
                    fc: metal.resolve_linear_weight_buffers(head.fc.weight(), "resident_mtp_fc")?,
                    layer: self
                        .resident_mtp_layer(metal, head, qkv_proj, v_proj, q_norm, k_norm)?,
                    norm: metal.cached_buffer_from_f32(head.norm.data(), "resident_mtp_norm")?,
                    draft_lm_head: metal.resolve_linear_weight_buffers(
                        self.mtp_draft_lm_head().weight(),
                        "resident_mtp_draft_lm_head",
                    )?,
                    kv,
                    #[cfg(feature = "devtools")]
                    append_oracle_kv,
                    #[cfg(feature = "devtools")]
                    append_oracle_len: 0,
                    hidden_a,
                    hidden_b,
                    current_is_a: true,
                    index,
                    draft_indices,
                    verify_hidden_rows,
                    pending_append_indices,
                    pending_append_start: 0,
                    pending_append_count: 0,
                    embedding,
                    concat,
                    fc_out,
                })
            } else {
                None
            };
        cache.resident = Some(ResidentArena {
            state: arena,
            hidden_a,
            hidden_b,
            pipeline_hidden_ring,
            index,
            index_ring,
            layers: layer_buffers,
            dense_tail_score: metal.cached_buffer_from_f32(&[1.0], "resident_dense_tail_score")?,
            embed_tokens: metal.resolve_embedding_weight_buffers(&self.embed_tokens)?,
            final_norm: metal
                .cached_buffer_from_f32(self.final_norm.data(), "resident_final_norm")?,
            lm_head: metal
                .resolve_linear_weight_buffers(self.lm_head.weight(), "resident_lm_head")?,
            mtp,
            #[cfg(feature = "tts")]
            tts_fused_qkv: None,
        });
        if let Some(t) = t_mtp_arena {
            eprintln!("mtp_setup mtp_arena_us={}", t.elapsed().as_micros());
        }
        Ok(true)
    }

    /// L'arène peut-elle adopter le K/V du prefill de cette couche ? Oui hors
    /// fenêtre glissante, et pour une fenêtrée à sinks (flint) : l'arène y
    /// garde ses lignes à leur position absolue et le decode fenêtré lit
    /// `window_start..len`, comme sur une copie. Une couche dont le K/V est
    /// borné à la fenêtre (`SARAGOSSA_RUST_FLINT_WINDOW_KV`, base non nulle)
    /// n'est jamais adoptée : sa queue est recopiée
    /// (`resident_full_attention_state`).
    ///
    /// TODO: adopter aussi les fenêtrées sans sinks (Gemma 4, prefill résident
    /// opt-in, NAX d256) une fois couvertes par un test d'adoption contre
    /// copie ; aucun modèle synthétique ne prend encore ce chemin.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn layer_kv_adoption_allowed(&self, index: usize) -> bool {
        self.plan.layers[index].resident.sliding_window.is_none()
            || matches!(
                self.layers.get(index).map(|layer| &layer.attention),
                Some(AttentionBlock::Full(attention)) if attention.sinks.is_some()
            )
    }

    // Ne sert qu'au chemin résident Metal (`setup_resident_full_decode_with_slot`)
    // et référence `RESIDENT_PIPELINE_WINDOW`, lui-même gaté : sans ce `cfg`, la
    // compilation sans la feature `metal` échoue.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn check_resident_full_decode_allocation(
        &self,
        cache: &CausalDecoderCache,
        capacity: usize,
        hidden: usize,
        max_new_tokens: usize,
        kv_bf16: bool,
        mtp_history: Option<&LayerKvCache>,
    ) -> Result<()> {
        let Some(guard) = self.memory_guard.as_ref() else {
            return Ok(());
        };
        // Une couche dont les buffers du prefill ont la place sera adoptée,
        // sans allocation ; si l'adoption échoue ensuite (droit d'écriture
        // déjà pris, vue plus longue publiée entre-temps),
        // `resident_full_attention_state` revérifie le budget avant d'allouer.
        let element = crate::decode_resident::kv_element_bytes(kv_bf16);
        let mut kv_bytes = 0_u64;
        for (index, layer_cache) in cache.layers.iter().enumerate() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let kv_dim = self.plan.layers[index].resident.kv_dim()?;
            if self.layer_kv_adoption_allowed(index)
                && layer_cache.base_rows() == 0
                && layer_adoptable(
                    layer_cache,
                    capacity,
                    kv_dim,
                    kv_bf16,
                    self.plan.layers[index].resident.sliding_window.is_some(),
                )
            {
                continue;
            }
            // Couche bornée à sa fenêtre : l'arène ne porte que sa queue, au
            // format réellement alloué (dense pour fenêtre et sinks, comme
            // l'appel de `resident_full_attention_state`).
            let dense = self.plan.layers[index].resident.sliding_window.is_some()
                || matches!(
                    &self.layers[index].attention,
                    AttentionBlock::Full(attention) if attention.sinks.is_some()
                );
            kv_bytes = kv_bytes.saturating_add(resident_kv_budget(
                kv_bf16,
                dense,
                (
                    self.config.num_attention_heads,
                    self.plan.layers[index].resident.kv_heads,
                    self.plan.layers[index].resident.head_dim()?,
                ),
                arena_rows(layer_cache, capacity)?,
            )?);
        }
        let base_bytes = checked_bytes(
            &[2, hidden],
            std::mem::size_of::<f32>(),
            "ping-pong résident",
        )?
        .saturating_add(checked_bytes(
            &[1 + RESIDENT_PIPELINE_WINDOW],
            std::mem::size_of::<u32>(),
            "index résident",
        )?);
        let mtp_bytes = if self.mtp.is_some() {
            let mut mtp_kv_states = 1 + usize::from(
                cfg!(feature = "devtools")
                    && crate::decoder::flags::env_flag(
                        "SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE",
                        false,
                    ),
            );
            let mtp_head_dim = self.config.head_dim.ok_or_else(|| {
                InferError::Dimension("head_dim MTP résident manquant".to_string())
            })?;
            let mtp_kv_dim = checked_product(
                &[self.config.num_key_value_heads, mtp_head_dim],
                "kv_dim MTP résident",
            )?;
            if mtp_history.is_some_and(|history| {
                history.base_rows() == 0
                    && layer_adoptable(history, capacity, mtp_kv_dim, kv_bf16, true)
            }) {
                mtp_kv_states -= 1;
            }
            checked_bytes(
                &[mtp_kv_states, 2, capacity, mtp_kv_dim],
                element,
                "KV MTP résident",
            )?
            .saturating_add(checked_bytes(
                &[10, hidden],
                std::mem::size_of::<f32>(),
                "buffers MTP résidents",
            )?)
            .saturating_add(checked_bytes(
                &[max_new_tokens.max(1) + 3],
                std::mem::size_of::<u32>(),
                "indices MTP résidents",
            )?)
        } else {
            0
        };
        guard
            .check_allocation(
                kv_bytes
                    .saturating_add(base_bytes)
                    .saturating_add(mtp_bytes),
            )
            .map_err(InferError::MemoryGuard)
    }
}

fn checked_product(factors: &[usize], label: &str) -> Result<usize> {
    factors.iter().try_fold(1_usize, |acc, value| {
        acc.checked_mul(*value)
            .ok_or_else(|| InferError::Dimension(format!("{label} déborde")))
    })
}

/// Octets K/V de l'arène d'une couche au format réellement alloué.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn resident_kv_budget(
    kv_bf16: bool,
    dense: bool,
    heads: (usize, usize, usize),
    rows: usize,
) -> Result<u64> {
    crate::decode_resident::resident_kv_bytes(kv_bf16, dense, heads, rows)
        .ok_or_else(|| InferError::Dimension("KV résident bytes déborde".to_string()))
}

fn checked_bytes(factors: &[usize], element_bytes: usize, label: &str) -> Result<u64> {
    let elements = checked_product(factors, label)?;
    let bytes = elements
        .checked_mul(element_bytes)
        .ok_or_else(|| InferError::Dimension(format!("{label} bytes déborde")))?;
    u64::try_from(bytes).map_err(|_| InferError::Dimension(format!("{label} hors u64")))
}

/// État full-attn résident d'une couche : adopte les buffers K/V bf16 du
/// prefill quand ils ont la place (préfixe laissé en place, segments suivants
/// semés à la suite, sans second exemplaire du K/V), sinon alloue et sème tout.
/// `dense` (fenêtre glissante ou sinks : attention sans variante quantifiée)
/// impose un KV f32 ou bf16 même si `SARAGOSSA_RUST_KV_QUANT` est posé ;
/// `adoption_allowed` faux force la copie
/// ([`CausalDecoder::layer_kv_adoption_allowed`]).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn resident_full_attention_state(
    arena: &DecodeResidentState,
    layer_cache: &LayerKvCache,
    (capacity, prefill_len): (usize, usize),
    (q_heads, kv_heads, head_dim): (usize, usize, usize),
    kv_bf16: bool,
    (dense, adoption_allowed): (bool, bool),
    budget: Option<&MemoryGuard>,
) -> Result<crate::decode_resident::FullAttentionMetalState> {
    let (keys, values) = (layer_cache.keys.segments(), layer_cache.values.segments());
    let kv_dim = kv_heads * head_dim;
    // K/V borné à la fenêtre (couche glissante à sinks) : l'arène sème la
    // queue à la ligne 0 de son buffer et traduit les positions absolues.
    // ponytail: pas d'adoption en v1, la queue (≈ 0,5 Mio par couche) est
    // recopiée ; adopter exigerait une réserve derrière le buffer de queue.
    let base = layer_cache.base_rows();
    let capacity = arena_rows(layer_cache, capacity)?;
    let adoptable = adoption_allowed
        && base == 0
        && layer_adoptable(layer_cache, capacity, kv_dim, kv_bf16, dense);
    if let (true, Some(key_prefix), Some(value_prefix)) = (
        adoptable,
        layer_cache.keys.adoptable_bf16_prefix(),
        layer_cache.values.adoptable_bf16_prefix(),
    ) {
        let adopt = if dense {
            DecodeResidentState::full_attention_dense_adopting
        } else {
            DecodeResidentState::full_attention_adopting
        };
        if let Some(mut full) = adopt(
            arena,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            kv_bf16,
            [key_prefix, value_prefix],
        )? {
            let floor = full.len();
            full.seed_segments(&keys[1..], &values[1..], prefill_len)?;
            if crate::decoder::flags::trace_resident_enabled() {
                eprintln!(
                    "kv résident adopté : préfixe {floor} lignes, {} semées",
                    prefill_len - floor
                );
            }
            return Ok(full);
        }
    }
    // Budget revérifié avant toute allocation de repli, quel que soit
    // l'indice `adoptable` : il change entre l'estimation de la garde et ici
    // (un prolongement en place publie une vue plus longue, une arène prend
    // la réserve), et une couche que la garde a crue adoptée n'a pas été
    // comptée.
    if let Some(guard) = budget {
        guard
            .check_allocation(resident_kv_budget(
                kv_bf16,
                dense,
                (q_heads, kv_heads, head_dim),
                capacity,
            )?)
            .map_err(InferError::MemoryGuard)?;
    }
    let mut full = if dense {
        arena.full_attention_dense(capacity, q_heads, kv_heads, head_dim, kv_bf16)?
    } else {
        arena.full_attention(capacity, q_heads, kv_heads, head_dim, kv_bf16)?
    };
    full.rebase(base)?;
    full.seed_segments(&keys, &values, prefill_len)?;
    Ok(full)
}

/// Lignes de l'arène d'une couche pour `capacity` positions absolues : sans
/// les lignes sorties de la fenêtre (`LayerKvCache::base_rows`).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn arena_rows(layer_cache: &LayerKvCache, capacity: usize) -> Result<usize> {
    let base = layer_cache.base_rows();
    capacity.checked_sub(base).ok_or_else(|| {
        InferError::Dimension(format!(
            "arène KV de {capacity} positions sous la base {base}"
        ))
    })
}

/// Les buffers K/V du prefill de cette couche seront-ils adoptés par une
/// arène de `capacity` lignes : bf16 dense résolu, vues entières du prefill
/// avec la place nécessaire.
/// Le droit d'écriture, lui, n'est pris qu'à l'adoption.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn layer_adoptable(
    layer_cache: &LayerKvCache,
    capacity: usize,
    kv_dim: usize,
    kv_bf16: bool,
    dense: bool,
) -> bool {
    let bytes = capacity
        .checked_mul(kv_dim)
        .and_then(|cells| cells.checked_mul(std::mem::size_of::<u16>()))
        .and_then(|bytes| u64::try_from(bytes).ok());
    (crate::decode_resident::kv_bf16_dense(kv_bf16)
        || (dense && crate::decode_resident::kv_element_bytes(kv_bf16) == 2))
        && bytes.is_some_and(|bytes| {
            [&layer_cache.keys, &layer_cache.values].iter().all(|rows| {
                rows.adoptable_bf16_prefix()
                    .is_some_and(|prefix| prefix.buffer().length() >= bytes)
            })
        })
}

#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod tests {
    use super::*;
    use crate::decoder::attention_ops::AttentionLayout;

    /// Course entre la garde mémoire et l'adoption : la couche était
    /// adoptable à l'estimation (K/V hors budget), puis un prolongement en
    /// place publie une vue plus longue. L'adoption refuse, et l'allocation de
    /// repli repasse par la garde au lieu de la contourner.
    #[test]
    fn fallback_allocation_rechecks_budget_after_adoption_race() -> Result<()> {
        let Some(device) = metal::Device::system_default() else {
            return Ok(());
        };
        if !crate::decode_resident::kv_bf16_dense_by_default() {
            return Ok(());
        }
        let arena = DecodeResidentState::new(device.clone())?;
        let (q_heads, kv_heads, head_dim) = (8, 2, 128);
        let kv_dim = kv_heads * head_dim;
        let (prefix, published, capacity) = (5, 7, 10);
        let buffer = || {
            device.new_buffer(
                (capacity * kv_dim * std::mem::size_of::<u16>()) as u64,
                metal::MTLResourceOptions::StorageModeShared,
            )
        };
        // SAFETY: buffers neufs propres au test, mis à zéro par Metal ; seule
        // la réserve, hors des vues, serait écrite, sous claim.
        #[expect(unsafe_code, reason = "vues partagées sur des buffers de test")]
        let (key, value) = unsafe {
            (
                crate::metal_backend::SharedBf16Rows::new(buffer(), 0, prefix * kv_dim)?,
                crate::metal_backend::SharedBf16Rows::new(buffer(), 0, prefix * kv_dim)?,
            )
        };
        let layout = AttentionLayout {
            num_attention_heads: q_heads,
            num_key_value_heads: kv_heads,
            head_dim,
            rope_dims: head_dim,
            attn_scalar: head_dim as f32,
            sliding_window: None,
        };
        let mut layer_cache = LayerKvCache::default();
        layer_cache.append_prefill(
            crate::metal_backend::PrefillKvRows::SharedBf16(key.clone()),
            crate::metal_backend::PrefillKvRows::SharedBf16(value.clone()),
            kv_dim,
            0,
            &layout,
        )?;
        // Estimation de la garde : couche adoptée, K/V hors budget.
        assert!(layer_adoptable(&layer_cache, capacity, kv_dim, true, false));
        // Prolongement en place publié entre l'estimation et l'adoption.
        let claim = crate::metal_backend::InPlaceClaim::try_after([&key, &value])
            .expect("invariant: réserve libre");
        // SAFETY: lignes réservées mises à zéro par Metal, aucune commande en
        // vol ; seule la fin publiée compte ici.
        #[expect(unsafe_code, reason = "publication de lignes sous claim")]
        let longer = unsafe {
            (
                key.extended(&claim, published * kv_dim)?,
                value.extended(&claim, published * kv_dim)?,
            )
        };
        drop(claim);
        let refusing = MemoryGuard::from_limits(
            true,
            crate::memory_guard::MemoryLimits {
                static_cap: Some(1),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            std::sync::Arc::new(|| Some(0)),
        );
        let state = |budget| {
            resident_full_attention_state(
                &arena,
                &layer_cache,
                (capacity, prefix),
                (q_heads, kv_heads, head_dim),
                true,
                (false, true),
                budget,
            )
        };
        assert!(
            matches!(state(Some(&refusing)), Err(InferError::MemoryGuard(_))),
            "allocation de repli hors budget"
        );
        // Sans garde, le repli alloue et sème une arène propre.
        let fallback = state(None)?;
        assert_ne!(
            fallback.keys().buffer().contents(),
            longer.0.buffer().contents()
        );
        Ok(())
    }
}
