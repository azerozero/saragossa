//! Exercises prompt_encoding itself, without loading or running the LLM weights.
use super::*;

#[allow(dead_code)]
#[path = "../../golden/external.rs"]
mod external;
use external::*;

fn template_model(path: &std::path::Path) -> TestResult<LoadedModel> {
    let assets = ModelAssets {
        model_dir: path.to_path_buf(),
        config: saragossa::ModelConfig::from_file(path.join("config.json"))?,
        tokenizer: saragossa::RustTokenizer::from_file(path.join("tokenizer.json"))?,
        shards: Vec::new(),
        catalog: saragossa::WeightCatalog::from_shards(&[])?,
        mtp: Default::default(),
    };
    // Minimal sentinel: prompt_encoding never consults the decoder.
    let mut weights: std::collections::HashMap<String, saragossa::Tensor> = [
        (
            "embed_tokens.weight".to_string(),
            saragossa::Tensor::from_vec(vec![1, 1], vec![1.0])?,
        ),
        (
            "norm.weight".to_string(),
            saragossa::Tensor::from_vec(vec![1], vec![1.0])?,
        ),
        (
            "lm_head.weight".to_string(),
            saragossa::Tensor::from_vec(vec![1, 1], vec![1.0])?,
        ),
    ]
    .into_iter()
    .collect();
    weights.insert(
        "layers.0.input_layernorm.weight".into(),
        saragossa::Tensor::from_vec(vec![1], vec![1.0])?,
    );
    for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        weights.insert(
            format!("layers.0.self_attn.{projection}.weight"),
            saragossa::Tensor::from_vec(vec![1, 1], vec![1.0])?,
        );
    }
    let decoder = CausalDecoder::from_tensors(
        weights,
        saragossa::CausalDecoderConfig {
            rope_theta: None,
            ..Default::default()
        },
    )?;
    Ok(LoadedModel {
        id: "reference".into(),
        metrics: Arc::default(),
        llm: std::sync::Arc::new(SharedLlm {
            assets,
            decoder,
            preset: None,
            mtp_active: false,
        }),
        json_token_catalog: OnceLock::new(),
        schema_token_catalog: OnceLock::new(),
        prefix_cache: BlockAwarePrefixCache::from_runtime_flags()?,
    })
}

#[test]
fn external_serve_template_fixtures_parse() -> TestResult {
    for (name, _) in CHAT_MODELS {
        let fixture: ChatFixture = json(&format!("chat_templates/{name}"))?;
        assert_eq!(fixture.model, name);
        assert!(!fixture.cases.is_empty());
    }
    Ok(())
}

fn compare() -> TestResult<Option<Vec<String>>> {
    let mut compared = 0;
    let mut failures = Vec::new();
    for (name, env) in CHAT_MODELS {
        let Some(path) = local(env)? else {
            return Ok(None);
        };
        let stem = format!("chat_templates/{name}");
        check_model(&stem, &path)?;
        let loaded = template_model(&path)?;
        let fixture: ChatFixture = json(&stem)?;
        for case in fixture.cases {
            // serve always opens the generation turn and rejects thinking=true.
            if !case.add_generation_prompt || case.enable_thinking == Some(true) {
                continue;
            }
            let thinking = case
                .enable_thinking
                .map(|b| format!(r#", "chat_template_kwargs":{{"enable_thinking":{b}}}"#))
                .unwrap_or_default();
            let wire = format!(
                r#"{{"model":"reference","messages":{},"tools":{}{thinking}}}"#,
                case.messages.get(),
                case.tools.get()
            );
            let request = ChatCompletionRequest::parse(wire.as_bytes())?;
            let label = format!("{name}/{}", case.name);
            compared += 1;
            let mismatch = match (loaded.prompt_encoding(&request), case.token_ids) {
                (Ok(actual), Some(expected)) => {
                    let expected: Vec<usize> = expected.into_iter().map(|v| v as usize).collect();
                    (actual.tokens != expected).then(|| {
                        format!(
                            "{label}: Rust tokens={:?}; reference={expected:?}",
                            actual.tokens
                        )
                    })
                }
                (Err(error), None) if is_role_rejection(&error, case.error.as_deref()) => None,
                (Err(error), None) => {
                    // A tokenizer/IO failure or another HTTP 400 is not a role rejection.
                    return Err(format!("{label}: unexpected rejection category: {error}").into());
                }
                (Ok(_), None) => Some(format!(
                    "{label}: Rust accepts, reference rejects {:?}",
                    case.error
                )),
                (Err(error), Some(_)) => {
                    return Err(format!("{label}: Rust rejects {error}, reference accepts").into());
                }
            };
            if let Some(detail) = mismatch {
                eprintln!("{detail}");
                failures.push(label);
            }
        }
    }
    assert_eq!(compared, 8);
    Ok(Some(failures))
}

fn is_role_rejection(error: &ServeError, expected: Option<&str>) -> bool {
    expected == Some(ROLE_ALTERNATION_ERROR)
        && matches!(error, ServeError::Http(message)
            if message == "Conversation roles must alternate user/assistant/user/assistant/...")
}

#[test]
fn external_serve_rejection_requires_role_category() {
    let message = "Conversation roles must alternate user/assistant/user/assistant/...";
    assert!(is_role_rejection(
        &ServeError::Http(message.into()),
        Some(ROLE_ALTERNATION_ERROR)
    ));
    assert!(!is_role_rejection(
        &ServeError::Args(message.into()),
        Some(ROLE_ALTERNATION_ERROR)
    ));
    assert!(!is_role_rejection(
        &ServeError::Http("tokenizer absent".into()),
        Some(ROLE_ALTERNATION_ERROR)
    ));
    assert!(!is_role_rejection(&ServeError::Http(message.into()), None));
}

// main fixes the five former gaps of the prompt_encoding path.
const KNOWN_DIFFERENCES: &[&str] = &[];

#[test]
#[ignore = "local tokenizers required; 8 cases, parity expected; tools/goldens/README.md#suivi-des-ecarts"]
fn external_serve_templates_known_differences_are_stable() -> TestResult {
    if let Some(differences) = compare()? {
        assert_known_differences(&differences, KNOWN_DIFFERENCES);
    }
    Ok(())
}

#[test]
#[ignore = "strict parity, local tokenizers required; 8 cases, parity expected; tools/goldens/README.md#suivi-des-ecarts"]
fn external_serve_templates_strict_parity_matches_transformers() -> TestResult {
    if let Some(differences) = compare()? {
        assert_known_differences(&differences, &[]);
    }
    Ok(())
}
