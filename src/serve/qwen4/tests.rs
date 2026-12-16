use super::*;
use serde_json::json;

fn request(extra: serde_json::Value) -> ChatCompletionRequest {
    let mut body = json!({"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    ChatCompletionRequest::parse(&serde_json::to_vec(&body).unwrap()).unwrap()
}

fn args() -> ServeArgs {
    ServeArgs::parse(["--backend", "metal", "--engines", "1"].map(str::to_string)).unwrap()
}

#[test]
fn capabilities_fail_before_weights_with_feature_named_400_errors() {
    let args = args();
    for (extra, feature) in [
        (json!({"prefix_cache": true}), "prefix cache"),
        (json!({"prefix_cache_ssd": "/cache"}), "SSD caching"),
        (json!({"light_batch": true}), "light-batch"),
        (json!({"dflash": true}), "DFlash"),
        (json!({"guided_regex": "[a-z]+"}), "guided decoding"),
        (
            json!({"response_format": {"type": "json_object"}}),
            "guided decoding",
        ),
        (
            json!({"response_format": {"type": "json_lines"}}),
            "guided decoding",
        ),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"top_logprobs": 0}), "logprobs"),
        (
            json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
            "tools",
        ),
        (json!({"tool_choice": "required"}), "tools"),
        (json!({"parallel_tool_calls": true}), "tools"),
        (json!({"functions": [{"name": "f"}]}), "tools"),
        (
            json!({"messages": [{"role": "assistant", "function_call": {"name": "f", "arguments": "{}"}}]}),
            "tools",
        ),
        (
            json!({"messages": [{"role": "tool", "content": "result"}]}),
            "tools",
        ),
        (
            json!({"messages": [{"role": "assistant", "tool_calls": [{"id": "call", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}]}),
            "tools",
        ),
        (json!({"extra_body": {"dflash": true}}), "DFlash"),
    ] {
        let error = validate_request(&request(extra), &args, |_| None).unwrap_err();
        assert_eq!(crate::serve::http::error_status(&error), 400);
        assert!(error.to_string().contains(feature), "{error}");
    }
}

#[test]
fn automatic_caches_stay_off_but_explicit_environment_options_are_rejected() {
    let mut args = args();
    let request = request(json!({
        "prefix_cache": false, "dflash": false, "light_batch": 0,
        "tools": [], "tool_choice": "none", "logprobs": false,
        "response_format": {"type": "text"}, "user": "same-session"
    }));
    validate_request(&request, &args, |_| None).unwrap();
    for &(name, feature) in UNSUPPORTED_ENV {
        let error =
            validate_request(&request, &args, |key| (key == name).then(|| "1".into())).unwrap_err();
        assert_eq!(crate::serve::http::error_status(&error), 400);
        assert!(error.to_string().contains(feature), "{name}: {error}");
        for off in ["0", "false", "off", ""] {
            validate_request(&request, &args, |key| (key == name).then(|| off.into())).unwrap();
        }
    }
    args.qwen4_unsupported_option = Some("SSD caching");
    assert!(validate_request(&request, &args, |_| None)
        .unwrap_err()
        .to_string()
        .contains("SSD caching"));
    args.qwen4_unsupported_option = None;
    args.backend = RuntimeKind::Cpu;
    assert!(validate_request(&request, &args, |_| None)
        .unwrap_err()
        .to_string()
        .contains("CPU backend"));
}

#[test]
fn cli_and_toml_registration_reject_multiple_qwen4_engines_without_weights() {
    let directory = tempfile::tempdir().unwrap();
    for model_type in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"] {
        std::fs::write(
            directory.path().join("config.json"),
            json!({"model_type": model_type}).to_string(),
        )
        .unwrap();
        let registration = format!("qwen4={}", directory.path().display());
        let one =
            ServeArgs::parse(["--model", &registration, "--engines", "1"].map(str::to_string))
                .unwrap();
        assert_eq!(one.models.len(), 1);
        for engines in ["2", "16"] {
            let error = ServeArgs::parse(
                ["--model", &registration, "--engines", engines].map(str::to_string),
            )
            .unwrap_err();
            assert!(error.to_string().contains("requires --engines 1"));
        }
        let profile = saragossa::runtime_flags::Profile::parse(&format!(
            "[serve]\nengines = 2\n[[models]]\nid = \"qwen4\"\npath = {:?}\n",
            directory.path().to_str().unwrap()
        ))
        .unwrap();
        let error = ServeArgs::parse_with(&profile, Vec::new()).unwrap_err();
        assert!(error.to_string().contains("requires --engines 1"));
        let from_profile =
            ServeArgs::parse_with(&profile, ["--engines", "1"].map(str::to_string)).unwrap();
        assert_eq!(from_profile.models, one.models);
    }
    for model_type in ["qwen3_moe", "qwen4_moe_vision", "gemma4"] {
        std::fs::write(
            directory.path().join("config.json"),
            json!({"model_type": model_type}).to_string(),
        )
        .unwrap();
        assert!(!is_model_dir(directory.path()));
        validate_engines(
            &[ServeModelConfig {
                id: "other".into(),
                path: directory.path().into(),
                hf_repo: None,
            }],
            2,
        )
        .unwrap();
    }
}

#[test]
fn explicit_ssd_and_profile_prefix_options_are_retained_for_request_errors() {
    for raw in [
        vec!["--prefix-cache-ssd-dir", "/cache"],
        vec!["--prefix-cache-ssd-gib", "2"],
        vec!["--prefix-cache-ssd-priority-tokens", "0"],
    ] {
        let args = ServeArgs::parse(raw.into_iter().map(str::to_string)).unwrap();
        assert_eq!(args.qwen4_unsupported_option, Some("SSD caching"));
    }
    let profile =
        saragossa::runtime_flags::Profile::parse("[serve]\nprefix_cache_bytes = 1024\n").unwrap();
    let args = ServeArgs::parse_with(&profile, Vec::new()).unwrap();
    assert_eq!(args.qwen4_unsupported_option, Some("prefix cache"));
}

#[test]
fn chat_options_dispatch_greedy_to_depth_one_and_sampling_to_ar() {
    use saragossa::qwen4_generation::{GenerationMode, DEFAULT_MTP_DEPTH};

    let mut request = request(json!({"seed": -1, "top_k": 17, "top_p": 0.8}));
    let options = generation_options(&request, vec![7, 9], vec![vec![3, 4]]);
    assert_eq!(options.stop_token_ids, [7, 9]);
    assert_eq!(options.stop_sequences, [vec![3, 4]]);
    assert_eq!(options.seed, u64::MAX);
    assert_eq!(options.top_k, 17);
    assert_eq!(options.top_p, 0.8);
    assert_eq!(
        GenerationMode::from_options(&options, DEFAULT_MTP_DEPTH).unwrap(),
        GenerationMode::Speculative { depth: 1 }
    );
    for temperature in [f32::EPSILON / 2.0, 0.7] {
        request.temperature = Some(temperature);
        let options = generation_options(&request, vec![7], Vec::new());
        assert_eq!(
            GenerationMode::from_options(&options, DEFAULT_MTP_DEPTH).unwrap(),
            GenerationMode::Sampled
        );
    }
}
