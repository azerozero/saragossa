//! Slot lifecycle for the single-engine Flash-Next path.

use super::*;
use saragossa::qwen4_generation::{validate_speculation, DEFAULT_MTP_DEPTH};

#[cfg(gpu_metal)]
use super::super::qwen4::LoadedQwen4;

#[cfg(any(gpu_metal, test))]
pub(super) enum Session {
    #[cfg(gpu_metal)]
    Metal(Box<LoadedQwen4>),
    // Exercise the same admission and cleanup paths without weights or a device.
    #[cfg(test)]
    Fixture(Option<()>),
}

#[cfg(any(gpu_metal, test))]
impl Session {
    fn is_loaded(&self) -> bool {
        match self {
            #[cfg(gpu_metal)]
            Self::Metal(loaded) => loaded.is_loaded(),
            #[cfg(test)]
            Self::Fixture(generator) => generator.is_some(),
        }
    }
}

#[cfg(any(gpu_metal, test))]
impl ModelSlot {
    fn with_qwen4<T>(
        &mut self,
        run: impl FnOnce(&mut Session) -> ServeResult<T>,
    ) -> ServeResult<T> {
        let loaded = self
            .qwen4
            .as_mut()
            .ok_or_else(|| ServeError::args("Qwen4 model missing after loading"))?;
        let result = run(loaded);
        // Growth drops the old weights before reopening. A failed reset
        // also discards the generator. Both need fresh admission next time.
        if !loaded.is_loaded() {
            self.unload();
        }
        result
    }
}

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

    #[cfg(any(gpu_metal, test))]
    fn admit_qwen4(
        &mut self,
        index: usize,
        load: impl FnOnce(&mut Self) -> ServeResult<Session>,
    ) -> ServeResult<()> {
        if self.args.engines > 1 || self.backend != RuntimeKind::Metal {
            return Err(ServeError::Http(
                "Qwen4 Flash-Next requires --engines 1 and --backend metal".into(),
            ));
        }
        if self.models[index].qwen4.is_none() {
            self.enforce_model_pool_limit(index);
            let loaded = load(self)?;
            let slot = &mut self.models[index];
            match &loaded {
                #[cfg(gpu_metal)]
                Session::Metal(model) => slot.status.publish(model.weight_bytes, model.kv_bytes()),
                #[cfg(test)]
                Session::Fixture(_) => slot.status.set_loaded(true),
            }
            slot.qwen4 = Some(loaded);
        }
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(super) fn ensure_qwen4_loaded(&mut self, index: usize) -> ServeResult<()> {
        self.admit_qwen4(index, |state| {
            let mut checkpoint = saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint::open(
                &state.models[index].path,
            )?;
            let mode = validate_speculation(
                saragossa::runtime_flags::env_var,
                0.0,
                DEFAULT_MTP_DEPTH.min(checkpoint.config.mtp_layers),
            )?;
            if mode.mtp_depth() == 0 {
                checkpoint.config.mtp_layers = 0;
            }
            let capacity = state
                .args
                .max_tokens_cap
                .min(saragossa::qwen4_generation::MAX_SESSION_CAPACITY);
            let additional = saragossa::qwen4_generation::FlashNextGenerator::load_bytes(
                &checkpoint,
                capacity,
                &mode,
            )?;
            state.enforce_memory_budget(additional, Some(index))?;
            let started = Instant::now();
            let loaded = LoadedQwen4::load(&state.models[index].path, checkpoint, capacity, mode)?;
            serve_log!(
                "saragossa serve loaded model={} family=qwen4 in_ms={}",
                state.models[index].id,
                started.elapsed().as_millis()
            );
            Ok(Session::Metal(Box::new(loaded)))
        })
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
        let prefix = super::super::qwen4::prefix_settings(request, &self.args, session_key);
        let mut first_token = None;
        let result = self.models[index].with_qwen4(|session| match session {
            Session::Metal(loaded) => {
                let result =
                    loaded.complete(request, max_tokens, prefix, &self.memory_guard, on_event);
                first_token = loaded.first_token;
                result
            }
            #[cfg(test)]
            Session::Fixture(_) => Err(ServeError::args("Qwen4 fixture cannot generate")),
        });
        if let Ok((completion, path)) = &result {
            self.models[index].status.metrics.record(
                completion.prompt_tokens,
                completion.usage.completion_tokens(),
                (max_tokens > 0).then_some(*path),
                None,
                Observation {
                    timings: completion.timings,
                    reused: completion.reused_prefix_tokens,
                    first_token,
                },
            );
        }
        self.finish_generation(index, result.map(|(completion, _)| completion))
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
    fn discarded_generator_releases_pool_and_status_before_returning_error() -> crate::CliResult<()>
    {
        let directory = tempfile::tempdir()?;
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )?;
        let args = ServeArgs::parse([
            "--model".into(),
            format!("qwen4={}", directory.path().display()),
            "--backend".into(),
            "metal".into(),
            "--engines".into(),
            "1".into(),
        ])?;
        let mut state = ServeState::new(&args);
        let status = state.status();
        let mut admissions = 0;
        for (index, failure) in ["growth", "reset"].into_iter().enumerate() {
            state.admit_qwen4(0, |_| {
                admissions += 1;
                Ok(Session::Fixture(Some(())))
            })?;
            assert_eq!(admissions, index + 1);
            // An error before dropping the generator must leave it reusable.
            let rejected = state.models[0].with_qwen4::<()>(|_| Err(ServeError::args("rejected")));
            assert!(rejected.is_err());
            assert_eq!(state.loaded_count(), 1);
            assert_eq!(status.snapshot()["models"][0]["loaded"], true);
            state.admit_qwen4(0, |_| Err(ServeError::args("unexpected reload")))?;

            let result = state.models[0].with_qwen4::<()>(|session| {
                *session = Session::Fixture(None);
                Err(ServeError::args(failure))
            });
            assert!(matches!(result, Err(ServeError::Args(message)) if message == failure));
            assert_eq!(status.snapshot()["models"][0]["loaded"], false);
            assert_eq!(state.loaded_count(), 0);
            assert_eq!(state.evict_lru_model(None), None);
            assert!(state.models[0].qwen4.is_none());
        }
        assert!(state
            .admit_qwen4(0, |_| Err(ServeError::args("load refused")))
            .is_err());
        assert_eq!(state.loaded_count(), 0);
        Ok(())
    }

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
