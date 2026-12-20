//! Slot lifecycle for the single-engine Flash-Next path.

use super::*;
use saragossa::qwen4_generation::{validate_speculation, DEFAULT_MTP_DEPTH};

impl ServeState {
    #[cfg(all(test, gpu_metal))]
    pub(in crate::serve) fn qwen4_loaded(&self, model: &str) -> bool {
        self.models
            .iter()
            .any(|slot| slot.id == model && slot.qwen4.is_some())
    }

    /// Validates capabilities without opening the tokenizer or model weights.
    pub(super) fn validate_qwen4(&self, request: &ChatCompletionRequest) -> ServeResult<bool> {
        let is_qwen4 = self
            .models
            .iter()
            .any(|slot| slot.id == request.model && slot.is_qwen4);
        if is_qwen4 {
            super::super::qwen4::validate_request(
                request,
                &self.args,
                saragossa::runtime_flags::env_var,
            )?;
        }
        Ok(is_qwen4)
    }

    #[cfg(gpu_metal)]
    pub(super) fn ensure_qwen4_loaded(&mut self, index: usize) -> ServeResult<()> {
        if self.args.engines > 1 || self.backend != RuntimeKind::Metal {
            return Err(ServeError::Http(
                "Qwen4 Flash-Next requires --engines 1 and --backend metal".into(),
            ));
        }
        if self.models[index].qwen4.is_none() {
            self.enforce_model_pool_limit(index);
            let mut checkpoint = saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint::open(
                &self.models[index].path,
            )?;
            let mode = validate_speculation(
                saragossa::runtime_flags::env_var,
                0.0,
                DEFAULT_MTP_DEPTH.min(checkpoint.config.mtp_layers),
            )?;
            if mode.mtp_depth() == 0 {
                checkpoint.config.mtp_layers = 0;
            }
            let capacity = self
                .args
                .max_tokens_cap
                .min(saragossa::qwen4_generation::MAX_SESSION_CAPACITY);
            let additional = saragossa::qwen4_generation::FlashNextGenerator::load_bytes(
                &checkpoint,
                capacity,
                &mode,
            )?;
            self.enforce_memory_budget(additional, Some(index))?;
            let started = Instant::now();
            let loaded = super::super::qwen4::LoadedQwen4::load(
                &self.models[index].path,
                checkpoint,
                capacity,
                mode,
            )?;
            self.models[index].qwen4 = Some(Box::new(loaded));
            self.models[index].status.set_loaded(true);
            serve_log!(
                "saragossa serve loaded model={} family=qwen4 in_ms={}",
                self.models[index].id,
                started.elapsed().as_millis()
            );
        }
        Ok(())
    }

    #[cfg(not(gpu_metal))]
    pub(super) fn ensure_qwen4_loaded(&mut self, _index: usize) -> ServeResult<()> {
        validate_speculation(saragossa::runtime_flags::env_var, 0.0, DEFAULT_MTP_DEPTH)?;
        Err(ServeError::InvalidParameter {
            param: "backend",
            message: "Qwen4 Flash-Next requires a Metal build",
        })
    }

    #[cfg(gpu_metal)]
    pub(super) fn complete_qwen4(
        &mut self,
        request: &ChatCompletionRequest,
        max_tokens: usize,
        session_key: Option<&str>,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<ServedCompletion> {
        let index = self
            .models
            .iter()
            .position(|slot| slot.id == request.model)
            .ok_or_else(|| ServeError::UnknownModel(request.model.clone()))?;
        self.ensure_loaded_index(index)?;
        self.clock = self.clock.saturating_add(1);
        self.models[index].last_used = self.clock;
        let loaded = self.models[index]
            .qwen4
            .as_mut()
            .ok_or_else(|| ServeError::args("Qwen4 model missing after loading"))?;
        let session = request.session_key(session_key);
        let (blocks, budget) =
            super::super::qwen4::prefix_limits(request, &self.args, session.as_deref());
        let root = BlockHash::for_session(session.as_deref()).bytes();
        let result = loaded.complete(
            request,
            max_tokens,
            (root, blocks, budget),
            &self.memory_guard,
            on_event,
        );
        let is_loaded = loaded.is_loaded();
        self.models[index].status.set_loaded(is_loaded);
        let (completion, path) = result?;
        self.models[index].status.metrics.record(
            completion.prompt_tokens,
            completion.usage.completion_tokens(),
            (max_tokens > 0).then_some(path),
            None,
        );
        self.enforce_memory_budget(0, Some(index))?;
        Ok(completion)
    }

    #[cfg(not(gpu_metal))]
    pub(super) fn complete_qwen4(
        &mut self,
        _request: &ChatCompletionRequest,
        _max_tokens: usize,
        _session_key: Option<&str>,
        _on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<ServedCompletion> {
        Err(ServeError::InvalidParameter {
            param: "backend",
            message: "Qwen4 Flash-Next requires a Metal build",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_next_dispatch_is_lazy_and_never_uses_generic_caches_or_batches() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .unwrap();
        let args = ServeArgs::parse([
            "--model".into(),
            format!("qwen4={}", directory.path().display()),
            "--backend".into(),
            "metal".into(),
            "--engines".into(),
            "1".into(),
        ])
        .unwrap();
        let mut state = ServeState::new(&args);
        assert!(state.models[0].is_qwen4);
        assert!(!state.models[0].is_occupied());
        assert_eq!(state.model_ids(), ["qwen4"]);
        // No tokenizer or weights exist: parsing and batch admission must not load them.
        let request = ChatCompletionRequest::parse(
            br#"{"model":"qwen4","messages":[{"role":"user","content":"Hi"}]}"#,
        )
        .unwrap();
        assert!(state.output_parser(&request).unwrap().is_none());
        assert!(state.response_output_parser(&request).unwrap().is_none());
        assert!(!state.batch_ready("qwen4"));
        assert_eq!(state.loaded_count(), 0);
        assert!(state.models[0].loaded.is_none());
        #[cfg(not(gpu_metal))]
        assert!(state
            .complete(request, None)
            .unwrap_err()
            .to_string()
            .contains("Metal build"));
        state.unload_idle(1);
        state.invalidate_models();
        assert_eq!(state.loaded_count(), 0);
    }
}
