//! Log-probabilités du modèle : génération instrumentée et score d'un texte.
//!
//! Comme l'API OpenAI, les valeurs rendues sont celles du modèle,
//! `log_softmax` des logits bruts (softcapping final compris), avant
//! température, top-k, top-p ou contrainte de grammaire. Le token choisi
//! suit, lui, la distribution de sampling demandée.

use super::generation::generated_matches_stop_sequence;
use super::*;

/// Lignes projetées par le lm_head à la fois lors du score d'un texte : borne
/// le pic mémoire à `ROWS × vocab × 4` octets au lieu de `seq × vocab × 4`.
const SCORE_ROWS: usize = 64;

/// Plafond de tokens d'un texte noté. Le score passe par le prefill per-op
/// non découpé, dont l'attention matérialise des scores `têtes × seq²` :
/// au-delà, le coût mémoire croît quadratiquement sans garde utile.
pub const SCORE_MAX_TOKENS: usize = 8192;

/// Log-probabilité d'un token et alternatives les plus probables.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    /// Token observé (généré ou lu dans le texte noté).
    pub token: usize,
    /// `log p(token)` sous la distribution du modèle.
    pub logprob: f32,
    /// `top_n` tokens les plus probables, triés par logprob décroissant
    /// (à égalité, id croissant).
    pub top: Vec<(usize, f32)>,
}

/// Calcule la log-probabilité de `token` et le top-`top_n` d'une ligne de
/// logits. La normalisation est cumulée en f64 sur tout le vocabulaire.
///
/// # Errors
///
/// Renvoie une erreur si la ligne est vide, non finie ou si `token` en sort.
pub fn token_logprob(logits: &[f32], token: usize, top_n: usize) -> Result<TokenLogprob> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Err(InferError::Dimension(
            "logprobs: logits vides ou non finis".to_string(),
        ));
    }
    let chosen = *logits.get(token).ok_or_else(|| {
        InferError::Dimension(format!(
            "logprobs: token {token} hors vocabulaire {}",
            logits.len()
        ))
    })?;
    let sum: f64 = logits.iter().map(|&v| f64::from((v - max).exp())).sum();
    let log_z = f64::from(max) + sum.ln();
    let logprob = |value: f32| (f64::from(value) - log_z) as f32;
    // Insertion dans un top trié : top_n ≤ 20, un tas n'apporterait rien.
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(top_n + 1);
    if top_n > 0 {
        for (id, &value) in logits.iter().enumerate() {
            if top.len() == top_n && top.last().is_some_and(|&(_, low)| value <= low) {
                continue;
            }
            let at = top.partition_point(|&(_, kept)| kept >= value);
            top.insert(at, (id, value));
            top.truncate(top_n);
        }
    }
    Ok(TokenLogprob {
        token,
        logprob: logprob(chosen),
        top: top.into_iter().map(|(id, v)| (id, logprob(v))).collect(),
    })
}

impl CausalDecoder {
    /// Génère depuis un état de prompt en rendant la log-probabilité de chaque
    /// token émis. `on_token` reçoit chaque entrée et arrête la génération en
    /// rendant `false`.
    ///
    /// NOTE: chemin dédié, non pipeliné et sans spéculation : chaque pas relit
    /// la ligne de logits complète (mémoire unifiée, aucune copie GPU→CPU) et
    /// choisit le token sur CPU. Le decode par défaut, qui ne demande pas de
    /// logprobs, n'emprunte jamais ce chemin.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'état est vide ou si un pas de decode échoue.
    pub fn generate_with_logprobs_from_prompt_state(
        &self,
        state: CausalDecoderPromptState,
        prefill: Duration,
        max_new_tokens: usize,
        options: &GenerationOptions,
        top_n: usize,
        mut on_token: impl FnMut(&TokenLogprob) -> bool,
    ) -> Result<(GenerationOutput, Vec<TokenLogprob>)> {
        let mut tokens = Vec::with_capacity(max_new_tokens);
        let mut entries = Vec::with_capacity(max_new_tokens);
        let started = Instant::now();
        let mut decode_tokens = 0;
        if max_new_tokens > 0 {
            if state.position() == 0 {
                return Err(InferError::Dimension("état de prompt vide".to_string()));
            }
            let (mut cache, final_state) = state.into_parts();
            let resident = self.setup_logprobs_resident(&mut cache, max_new_tokens, options)?;
            let mut sampler = DeterministicSampler::new(options.seed);
            let mut logits = self.logits_from_final_state(&final_state)?.into_data();
            for step in 0..max_new_tokens {
                let token = choose_token(&logits, options, &mut sampler)?;
                if options.stop_token_ids.contains(&token) {
                    break;
                }
                let entry = token_logprob(&logits, token, top_n)?;
                tokens.push(token);
                let keep = on_token(&entry);
                entries.push(entry);
                if !keep
                    || generated_matches_stop_sequence(&tokens, &options.stop_sequences)
                    || step + 1 == max_new_tokens
                {
                    break;
                }
                logits = self.next_logprob_logits(&mut cache, token, resident)?;
                decode_tokens += 1;
            }
        }
        let output = GenerationOutput {
            tokens,
            timings: GenerationTimings {
                prefill,
                decode: started.elapsed(),
                decode_tokens,
            },
        };
        Ok((output, entries))
    }

    /// Log-probabilité de chaque token de `prompt` sachant ceux qui le
    /// précèdent (`prompt.len() - 1` entrées, le premier token n'a pas de
    /// contexte). Même prefill batché que [`Self::teacher_forced_logits`]
    /// (outil `kl-eval`), mais lm_head projeté par blocs de lignes.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le prefill batché est indisponible ou découpé
    /// (`SARAGOSSA_RUST_PREFILL_CHUNK`), ou si une projection échoue.
    pub fn prompt_logprobs(&self, prompt: &[usize], top_n: usize) -> Result<Vec<TokenLogprob>> {
        if prompt.len() < 2 {
            return Ok(Vec::new());
        }
        let cap = self.score_max_tokens();
        if prompt.len() > cap {
            return Err(InferError::Config(format!(
                "score: {} tokens au-delà du plafond de {cap}",
                prompt.len()
            )));
        }
        if !self.can_prefill_batched() {
            return Err(InferError::Config(
                "score: prefill batché indisponible pour ce modèle".into(),
            ));
        }
        let chunk_size = prefill_chunk_size();
        if chunk_size > 0 && chunk_size < prompt.len() {
            return Err(InferError::Config(
                "score: prefill en morceaux, désactiver SARAGOSSA_RUST_PREFILL_CHUNK".into(),
            ));
        }
        self.ensure_prompt_within_prefill_cap(prompt.len())?;
        self.ensure_score_fits(prompt.len())?;
        // Prompt entier, comme `teacher_forced_logits` : les lignes notées
        // sortent des mêmes kernels batchés, la dernière ligne est ignorée.
        let (_, hidden, _) = self.prefill_cache_state_batched_per_op(prompt)?;
        let states = rms_norm(&hidden, &self.final_norm, self.config.rms_eps)?;
        let (rows, width) = states.as_matrix()?;
        if rows != prompt.len() {
            return Err(InferError::Dimension(
                "score: une ligne d'état par position attendue".into(),
            ));
        }
        let data = states.data();
        let mut entries = Vec::with_capacity(rows - 1);
        let mut start = 0;
        while start < rows - 1 {
            let end = (start + SCORE_ROWS).min(rows - 1);
            let block = Tensor::from_vec(
                vec![end - start, width],
                data[start * width..end * width].to_vec(),
            )?;
            let logits = self
                .lm_head
                .forward_with_runtime(&block, self.forward_runtime())?;
            let (_, vocab) = logits.as_matrix()?;
            let mut values = logits.into_data();
            if let Some(softcap) = self.config.final_logit_softcapping.filter(|c| *c > 0.0) {
                for value in &mut values {
                    *value = (*value / softcap).tanh() * softcap;
                }
            }
            for (offset, row) in values.chunks_exact(vocab).enumerate() {
                entries.push(token_logprob(row, prompt[start + offset + 1], top_n)?);
            }
            start = end;
        }
        Ok(entries)
    }

    /// Plafond de tokens d'un score : `SCORE_MAX_TOKENS` (8192) borné par le
    /// contexte du modèle.
    #[must_use]
    pub fn score_max_tokens(&self) -> usize {
        self.config
            .max_position_embeddings
            .map_or(SCORE_MAX_TOKENS, |context| context.min(SCORE_MAX_TOKENS))
    }

    /// Sous garde mémoire, refuse un score dont le K/V, les scores
    /// d'attention per-op (`têtes × seq² × f32`, une couche à la fois) et les
    /// états `seq × hidden` dépassent le budget restant. Le bloc de logits
    /// (`SCORE_ROWS × vocab`, quelques dizaines de Mo) ne dépend pas de `seq`.
    fn ensure_score_fits(&self, tokens: usize) -> Result<()> {
        let Some(guard) = self.memory_guard.as_ref() else {
            return Ok(());
        };
        let to_u64 = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
        let f32_bytes = |values: usize| to_u64(values).saturating_mul(4);
        let attention = f32_bytes(
            self.config
                .num_attention_heads
                .saturating_mul(tokens)
                .saturating_mul(tokens),
        );
        // Résiduel, état normé et sortie de couche coexistent.
        let states =
            f32_bytes(tokens.saturating_mul(self.final_norm.data().len())).saturating_mul(3);
        let total = self
            .cold_prefill_kv_bytes(tokens)
            .saturating_add(attention)
            .saturating_add(states);
        guard
            .check_allocation(total)
            .map_err(InferError::MemoryGuard)
    }

    /// Arène du decode résident complet si le modèle la porte, avec la même
    /// règle de KV bf16 que le greedy : les logits relus sont ceux du decode
    /// par défaut, à la fusion de l'argmax près.
    fn setup_logprobs_resident(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<bool> {
        #[cfg(gpu_metal)]
        {
            if decode_resident_full_enabled() && self.supports_resident_full_decode() {
                let kv_bf16 =
                    Self::resident_kv_bf16(options.temperature > f32::EPSILON, cache.position);
                return self.setup_resident_full_decode(cache, max_new_tokens, 0, kv_bf16);
            }
            Ok(false)
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (cache, max_new_tokens, options);
            Ok(false)
        }
    }

    fn next_logprob_logits(
        &self,
        cache: &mut CausalDecoderCache,
        token: usize,
        resident: bool,
    ) -> Result<Vec<f32>> {
        #[cfg(gpu_metal)]
        if resident {
            let raw = self.resident_reference_step(cache, token)?;
            return Ok(self.finalize_logits(&Tensor::row(raw)?)?.into_data());
        }
        #[cfg(not(gpu_metal))]
        let _ = resident;
        let state = self.next_decode_state(cache, token)?;
        Ok(self.logits_from_final_state(&state)?.into_data())
    }
}

/// Choix du token sur la ligne relue, contrainte de grammaire comprise.
fn choose_token(
    logits: &[f32],
    options: &GenerationOptions,
    sampler: &mut DeterministicSampler,
) -> Result<usize> {
    let Some(constraint) = &options.token_constraint else {
        return sample_token_top_k_top_p(
            logits,
            options.temperature,
            options.top_p,
            options.top_k,
            sampler,
        );
    };
    let mut masked = logits.to_vec();
    constraint.mask_logits(&mut masked)?;
    let token = sample_token_top_k_top_p(
        &masked,
        options.temperature,
        options.top_p,
        options.top_k,
        sampler,
    )?;
    constraint.accept_token(token)?;
    Ok(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_logprob_matches_log_softmax_and_sorts_top() {
        let logits = [1.0_f32, 3.0, 2.0, 3.0];
        let z: f64 = logits.iter().map(|v| f64::from(*v).exp()).sum();
        let entry = token_logprob(&logits, 2, 3).expect("logprob");
        assert!((f64::from(entry.logprob) - (2.0 - z.ln())).abs() < 1e-6);
        // Égalité 3.0 : id croissant d'abord.
        assert_eq!(
            entry.top.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            [1, 3, 2]
        );
        let mass: f32 = entry.top.iter().map(|(_, lp)| lp.exp()).sum();
        assert!(mass <= 1.0 + 1e-6);
        assert!(token_logprob(&logits, 0, 0).expect("top 0").top.is_empty());
        assert!(token_logprob(&logits, 4, 1).is_err());
        assert!(token_logprob(&[f32::NAN], 0, 1).is_err());
    }

    #[test]
    fn generation_with_logprobs_matches_greedy_and_scoring() {
        let model = tiny_model();
        let prompt = [0_usize, 2, 1, 0];
        let options = GenerationOptions::default();
        let state = model
            .prefill_prompt_state_uncached(&prompt)
            .expect("prefill");
        let reference = model
            .generate_greedy_timed_from_prompt_state_with_options(
                state.clone(),
                Duration::ZERO,
                6,
                &options,
            )
            .expect("greedy")
            .tokens;
        let (output, entries) = model
            .generate_with_logprobs_from_prompt_state(state, Duration::ZERO, 6, &options, 2, |_| {
                true
            })
            .expect("logprobs");
        assert_eq!(output.tokens, reference);
        assert_eq!(entries.len(), reference.len());
        // Le texte prompt + sortie noté en teacher forcing rend les mêmes valeurs.
        let mut text = prompt.to_vec();
        text.extend(&reference);
        let scored = model.prompt_logprobs(&text, 2).expect("score");
        assert_eq!(scored.len(), text.len() - 1);
        for (generated, scored) in entries.iter().zip(&scored[prompt.len() - 1..]) {
            assert_eq!(generated.token, scored.token);
            assert!((generated.logprob - scored.logprob).abs() < 1e-4);
            assert_eq!(generated.top[0].0, generated.token, "greedy = top 1");
        }
    }

    #[test]
    fn score_refuses_long_prompts_before_any_prefill() {
        let mut model = tiny_model();
        assert_eq!(model.score_max_tokens(), SCORE_MAX_TOKENS);
        let long = vec![0_usize; SCORE_MAX_TOKENS + 1];
        let error = model.prompt_logprobs(&long, 0).expect_err("plafond");
        assert!(error.to_string().contains("plafond"), "{error}");
        model.config.max_position_embeddings = Some(16);
        assert_eq!(model.score_max_tokens(), 16);
        assert!(model.prompt_logprobs(&[0; 17], 0).is_err());
        // Garde mémoire saturée : refus typé avant le prefill.
        let guard = MemoryGuard::from_limits(
            true,
            crate::memory_guard::MemoryLimits {
                static_cap: Some(1 << 20),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            std::sync::Arc::new(|| Some(1 << 20)),
        );
        let guarded = tiny_model().with_memory_guard(guard);
        assert!(matches!(
            guarded.prompt_logprobs(&[0, 1, 2], 0),
            Err(InferError::MemoryGuard(_))
        ));
        assert!(tiny_model().prompt_logprobs(&[0, 1, 2], 0).is_ok());
    }

    fn tiny_model() -> CausalDecoder {
        let mut tensors = HashMap::new();
        let mut set = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
            tensors.insert(
                name.to_string(),
                Tensor::from_vec(shape, values).expect("invariant: tenseur test"),
            );
        };
        set(
            "embed_tokens.weight",
            vec![3, 2],
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        );
        set("layers.0.input_layernorm.weight", vec![2], vec![1.0, 1.0]);
        set("norm.weight", vec![2], vec![1.0, 1.0]);
        set(
            "layers.0.self_attn.q_proj.weight",
            vec![2, 2],
            vec![0.9, -0.4, 0.3, 1.2],
        );
        set(
            "layers.0.self_attn.k_proj.weight",
            vec![2, 2],
            vec![1.1, 0.5, -0.6, 0.8],
        );
        set(
            "layers.0.self_attn.v_proj.weight",
            vec![2, 2],
            vec![-0.7, 1.3, 0.9, 0.2],
        );
        set(
            "layers.0.self_attn.o_proj.weight",
            vec![2, 2],
            vec![1.4, -0.9, 0.6, 1.0],
        );
        set(
            "lm_head.weight",
            vec![3, 2],
            vec![1.0, -1.0, -1.0, 1.1, 0.4, 0.3],
        );
        CausalDecoder::from_tensors(tensors, CausalDecoderConfig::default())
            .expect("invariant: modèle tiny valide")
    }
}
