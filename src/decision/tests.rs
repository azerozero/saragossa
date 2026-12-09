use super::*;

#[test]
fn readout_calibration_uses_only_valid_rows() -> Result<()> {
    let w = Tensor::from_vec(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 1000.0, 1000.0])?;
    let p = calibrated_readout(&[2.0, 0.0], &w, 2, 2.0)?;
    assert!((p[0] - 0.7310586).abs() < 1e-6);
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert_eq!(calibrated_readout(&[2.0, 0.0], &w, 1, 1.0)?, [1.0]);
    assert!(calibrated_readout(&[2.0], &w, 2, 1.0).is_err());
    assert!(calibrated_readout(&[2.0, 0.0], &w, 2, 0.0).is_err());
    assert!(calibrated_readout(&[f32::NAN, 0.0], &w, 2, 1.0).is_err());
    Ok(())
}

#[test]
fn answer_semantics_and_validation() -> Result<()> {
    for empty in [
        json!(null),
        json!(false),
        json!(0),
        json!(""),
        json!([]),
        json!({}),
    ] {
        assert!(!truthy(&empty));
    }
    let (_, defaults) = options(&json!({"type":"noul","criteria":{"false":[],"true":{}}}))?;
    assert_eq!(defaults, [json!("No / false"), json!("Yes / true")]);
    let choice = json!({"type":"choice","criteria":{"z":"last alphabetically","a":null}});
    let a = format_answer(&choice, &[0.75, 0.25], false)?;
    assert_eq!(a["choice"], "z");
    assert_eq!(a["confidence"], 0.5);
    assert_eq!(
        format_answer(&json!({"type":"noul"}), &[0.25, 0.75], false)?["noul"],
        0.75
    );
    let score = json!({"type":"score","criteria":["bad","neutral","good"]});
    let s = format_answer(&score, &[0.25, 0.5, 0.25], false)?;
    assert_eq!(s["score"], 1.0);
    assert_eq!(s["confidence"], 0.25);
    assert!(options(&json!({"type":"score","criteria":["alone"]})).is_err());
    assert!(validate_request(&json!({"state":"s","questions":{},"think":true})).is_err());
    assert!(validate_request(&json!({"state":"s","questions":{"q":choice},"images":[]})).is_err());
    assert_eq!(describe(&json!({"x":[true,"é"]})), "{\"x\": [true, \"é\"]}");
    Ok(())
}

#[test]
fn decision_mask_scope_is_nested_and_thread_local() {
    assert!(!crate::runtime_flags::decision_noncausal());
    crate::runtime_flags::with_decision_noncausal(|| {
        assert!(crate::runtime_flags::decision_noncausal());
        crate::runtime_flags::with_decision_noncausal(|| {
            assert!(crate::runtime_flags::decision_noncausal())
        });
        assert!(crate::runtime_flags::decision_noncausal());
        assert!(
            !std::thread::spawn(crate::runtime_flags::decision_noncausal)
                .join()
                .unwrap()
        );
    });
    assert!(!crate::runtime_flags::decision_noncausal());
}

#[test]
fn d3_answer_semantics_and_validation() -> Result<()> {
    assert!(check_d3(&json!({"type":"score","criteria":["a"]})).is_err());
    assert!(check_d3(&json!({"type":"score","criteria":(0..11).collect::<Vec<_>>()})).is_err());
    assert!(check_d3(&json!({"type":"score","criteria":["a","a"]})).is_err());
    assert!(check_d3(&json!({"type":"score","criteria":[1,"1"]})).is_err());
    assert!(check_d3(&json!({"type":"noul","criteria":{"maybe":"x"}})).is_err());
    assert!(check_d3(&json!({"type":"noul","criteria":[]})).is_err());
    assert!(check_d3(&json!({"type":"choice","criteria":{"":"x"}})).is_err());
    check_d3(&json!({"type":"noul","criteria":null}))?;
    let choice = json!({"type":"choice","criteria":{"a":null,"b":null}});
    assert_eq!(
        format_answer(&choice, &[0.5, 0.5], true)?["confidence"],
        0.0
    );
    assert_eq!(
        format_answer(&choice, &[1.0, 0.0], true)?["confidence"],
        1.0
    );
    let score = json!({"type":"score","criteria":["low",{"z":1,"a":[true,"é"]}]});
    let s = format_answer(&score, &[0.25, 0.75], true)?;
    assert_eq!(s["legend"]["1"], "{\"a\":[true,\"é\"],\"z\":1}");
    assert_eq!(s["score"], 0.75);
    Ok(())
}

/// Compares saragossa to a frozen f32 reference: prompts, tokens, positions,
/// probabilities and, if the reference provides them, the non-numeric fields of
/// the answers. Returns the maximum absolute gap.
fn real_weight_oracle(env: &str, fixtures: &str, frozen: f64) -> Result<f64> {
    let path =
        crate::runtime_flags::env_var_os(env).ok_or_else(|| invalid(format!("{env} required")))?;
    let model = DecisionModel::load(std::path::PathBuf::from(path), true)?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(fixtures);
    let reference = read_json(&root.join("reference-f32.json"))?;
    let tolerance = read_json(&root.join("tolerance.json"))?["max_abs_probability"]
        .as_f64()
        .ok_or_else(|| invalid("measured bf16 tolerance required"))?;
    // Threshold set on the reference before the first Rust comparison.
    assert!((tolerance - frozen).abs() < 1e-12);
    let mut records = reference["records"]
        .as_array()
        .ok_or_else(|| invalid("empty reference"))?
        .clone();
    // Probes with combining marks (Devanagari, vocalized Arabic), generated
    // separately: they tell the Qwen2 regex apart from the Qwen3.5 one.
    let marks = root.join("reference-marks.json");
    if marks.exists() {
        records.extend(read_json(&marks)?["records"].as_array().cloned().unwrap());
    }
    let records = &records;
    let mut maximum = 0.0_f64;
    let mut compare = |actual: &[Vec<f32>], expected: &Value| {
        let expected: Vec<Vec<f32>> = serde_json::from_value(expected.clone()).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                assert!(a.is_finite() && b.is_finite());
                maximum = maximum.max(f64::from((a - b).abs()));
            }
        }
    };
    for record in records {
        // THX: one sequence at the record level; d3: one per question.
        let sequences = record["sequences"]
            .as_array()
            .cloned()
            .unwrap_or_else(|| vec![record.clone()]);
        let encoded = model.encode(&record["request"])?;
        assert_eq!(encoded.len(), sequences.len());
        let mut actual = Vec::new();
        for (e, s) in encoded.iter().zip(&sequences) {
            assert_eq!(e.text, s["text"].as_str().unwrap());
            assert_eq!(json!(e.tokens), s["tokens"]);
            if let Some(markers) = s.get("markers") {
                assert_eq!(&json!(e.markers), markers);
            }
            actual.extend(model.probabilities(&e.tokens, &e.markers, &e.counts)?);
        }
        compare(&actual, &record["probabilities"]);
        if let Some(answers) = record["answers"].as_object() {
            // THX reference: `Decider.decide`, joint reading forced.
            let mut request = record["request"].clone();
            if model.marker_id.is_some() && model.separator_id.is_none() {
                request["joint"] = json!(true);
            }
            let ours = model.decide(&request)?;
            for (key, reference) in answers {
                for (field, value) in reference.as_object().unwrap() {
                    if !value.is_number() && field != "probabilities" {
                        assert_eq!(&ours["answers"][key][field], value, "{key}.{field}");
                    }
                }
            }
        }
    }
    let long = read_json(&root.join("reference-long.json"))?;
    for record in long
        .as_array()
        .ok_or_else(|| invalid("long oracle missing"))?
    {
        let tokens: Vec<usize> = serde_json::from_value(record["tokens"].clone()).unwrap();
        let markers: Vec<usize> = record
            .get("markers")
            .map_or(Ok(vec![tokens.len() - 1]), |m| {
                serde_json::from_value(m.clone())
            })
            .unwrap();
        let counts: Vec<usize> = serde_json::from_value(record["counts"].clone()).unwrap();
        compare(
            &model.probabilities(&tokens, &markers, &counts)?,
            &record["probabilities"],
        );
    }
    eprintln!("decision oracle {fixtures} max_abs={maximum:.9} tolerance={tolerance:.9}");
    assert!(
        maximum <= tolerance,
        "gap {maximum} > accepted bf16 noise {tolerance}"
    );
    Ok(maximum)
}

#[test]
#[ignore = "local THX-02 weights, f32 reference and GPU lock required"]
fn decision_real_weight_oracle() -> Result<()> {
    real_weight_oracle(
        "SARAGOSSA_DECISION_MODEL",
        "tests/fixtures/decision",
        0.012_218_342_853_546_142,
    )
    .map(drop)
}

#[test]
#[ignore = "local d3-flash weights, f32 reference and GPU lock required"]
fn decision_d3_real_weight_oracle() -> Result<()> {
    real_weight_oracle(
        "SARAGOSSA_DECISION_D3_MODEL",
        "tests/fixtures/decision/d3",
        0.018_397_973_609_924_317,
    )
    .map(drop)
}

#[test]
#[ignore = "local d3-mini weights, f32 reference and GPU lock required"]
fn decision_d3_mini_real_weight_oracle() -> Result<()> {
    real_weight_oracle(
        "SARAGOSSA_DECISION_D3_MINI_MODEL",
        "tests/fixtures/decision/d3-mini",
        0.013_256_834_579_467_773,
    )
    .map(drop)
}

#[test]
fn tta_plan_matches_reference_engine() -> Result<()> {
    // engine.orders(3, 4), orders(2, 4) (reverse = shift), orders(4, 1).
    assert_eq!(orders(3, 4), [[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1]]);
    assert_eq!(orders(2, 4), [[0, 1], [1, 0]]);
    assert_eq!(orders(4, 1), [[0, 1, 2, 3]]);
    let q = json!({"type":"choice","criteria":{"a":"x","b":null,"c":"z"}});
    let p = permuted(&q, &[2, 0, 1]);
    let keys: Vec<&String> = p["criteria"].as_object().unwrap().keys().collect();
    assert_eq!(keys, ["c", "a", "b"]);
    assert_eq!(p["criteria"]["b"], Value::Null);
    let g = geo_mean(&[vec![0.5, 0.5], vec![0.8, 0.2]])?;
    assert!((g[0] - 0.4_f64.sqrt() / (0.4_f64.sqrt() + 0.1_f64.sqrt())).abs() < 1e-12);
    assert!((geo_mean(&[vec![0.0, 1.0]])?[0] - 1e-9 / (1.0 + 1e-9)).abs() < 1e-18);
    assert!(geo_mean(&[]).is_err() && geo_mean(&[vec![1.0], vec![0.5, 0.5]]).is_err());
    let many: Map<String, Value> = (0..65)
        .map(|i| (i.to_string(), json!({"type":"noul"})))
        .collect();
    assert!(validate_request(&json!({"state":"","questions":many})).is_err());
    for (request, k) in [
        (json!({"state":"","questions":{}}), 1),
        (json!({"tta":4}), 4),
        (json!({"tta":20}), 8),
        (json!({"tta":-3}), 1),
    ] {
        assert_eq!(tta(&request)?, k);
    }
    assert!(tta(&json!({"tta":"4"})).is_err());
    let noul =
        |i: &str| json!({"type":"noul","instructions":i,"criteria":{"true":"y","false":"n"}});
    let joint = json!({"a":noul("x"),"b":{"type":"noul","instructions":"y","criteria":{"false":"n","true":"y"}}});
    assert!(facet_joint(joint.as_object().unwrap()));
    let split = json!({"a":noul("x"),"b":{"type":"noul","criteria":{"true":"y","false":"n"}}});
    assert!(!facet_joint(split.as_object().unwrap()));
    assert!(!facet_joint(json!({"a":noul("x")}).as_object().unwrap()));
    validate_request(&json!({"state":"s","tta":4,"questions":{"q":q}}))?;
    Ok(())
}

/// TTA=4 against `runtime.plan` driven by the f32 reference: tokens of each
/// reading, averaged probabilities, non-numeric fields; then packed
/// readings against separate readings.
#[test]
#[ignore = "local THX-02 weights, f32 reference and GPU lock required"]
fn decision_tta_real_weight_oracle() -> Result<()> {
    let path = crate::runtime_flags::env_var_os("SARAGOSSA_DECISION_MODEL")
        .ok_or_else(|| invalid("SARAGOSSA_DECISION_MODEL required"))?;
    let model = DecisionModel::load(std::path::PathBuf::from(path), true)?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decision/tta");
    let tolerance = read_json(&root.join("tolerance.json"))?["max_abs_probability"]
        .as_f64()
        .ok_or_else(|| invalid("measured bf16 tolerance required"))?;
    // Threshold frozen on the reference before the first Rust comparison.
    assert!((tolerance - 0.016_482_946_049_255_46).abs() < 1e-12);
    let reference = read_json(&root.join("reference-f32.json"))?;
    let (mut maximum, mut packing) = (0.0_f64, 0_usize);
    for record in reference["records"].as_array().unwrap() {
        let mut request = record["request"].clone();
        request["tta"] = json!(4);
        let questions = validate_request(&request)?;
        let joint = facet_joint(questions);
        let reads = if joint {
            vec![]
        } else {
            model.tta_reads(&request, questions, 4)?
        };
        let expected = record["reads"].as_array().unwrap();
        if joint {
            assert_eq!(json!([model.encode(&request)?[0].tokens]), json!(expected));
        } else {
            // tta=1: only the readings in the original order.
            let identity: Vec<&Vec<usize>> = reads
                .iter()
                .filter(|r| {
                    r.1.as_ref()
                        .is_none_or(|o| o.iter().enumerate().all(|(i, &j)| i == j))
                })
                .map(|r| &r.2.tokens)
                .collect();
            let single: Vec<Vec<usize>> = model
                .tta_reads(&request, questions, 1)?
                .into_iter()
                .map(|r| r.2.tokens)
                .collect();
            assert_eq!(identity, single.iter().collect::<Vec<_>>());
        }
        if !joint {
            assert_eq!(reads.len(), expected.len());
            for (read, tokens) in reads.iter().zip(expected) {
                assert_eq!(&json!(read.2.tokens), tokens);
            }
            let packed = model.probabilities_packed(
                &reads
                    .iter()
                    .map(|r| (&r.2.tokens[..], &r.2.markers[..], &r.2.counts[..]))
                    .collect::<Vec<_>>(),
            )?;
            for (read, p) in reads.iter().zip(&packed) {
                let alone = model.probabilities(&read.2.tokens, &read.2.markers, &read.2.counts)?;
                // Exact packing: same bits as the single reading.
                for (a, b) in alone[0].iter().zip(&p[0]) {
                    assert_eq!(a.to_bits(), b.to_bits(), "empaquetage {a} != {b}");
                    packing += 1;
                }
            }
        }
        let ours = model.decide(&request)?;
        let answers = record["answers"].as_object().unwrap();
        for ((key, question), reference) in questions
            .iter()
            .zip(record["probabilities"].as_array().unwrap())
        {
            let answer = &ours["answers"][key];
            let (keys, _) = options(question)?;
            for (k, r) in keys.iter().zip(reference.as_array().unwrap()) {
                let p = if answer["type"] == "noul" {
                    let t = answer["noul"].as_f64().unwrap();
                    if k == "true" {
                        t
                    } else {
                        1.0 - t
                    }
                } else {
                    answer["probabilities"][k].as_f64().unwrap()
                };
                maximum = maximum.max((p - r.as_f64().unwrap()).abs());
            }
            for (field, value) in answers[key].as_object().unwrap() {
                if !value.is_number() && field != "probabilities" {
                    assert_eq!(&answer[field], value, "{key}.{field}");
                }
            }
        }
    }
    eprintln!("decision tta oracle max_abs={maximum:.9} packed_bit_equal={packing} tolerance={tolerance:.9}");
    assert!(
        maximum <= tolerance,
        "gap {maximum} > accepted bf16 noise {tolerance}"
    );
    assert!(packing > 0, "no packed reading compared");
    Ok(())
}

#[test]
#[ignore = "local pplx-decider-flash-v1.2 weights, f32 reference and GPU lock required"]
fn decision_pplx_flash_v12_real_weight_oracle() -> Result<()> {
    real_weight_oracle(
        "SARAGOSSA_DECISION_PPLX_FLASH_MODEL",
        "tests/fixtures/decision/pplx-flash-v1.2",
        0.020_821_021_629_333_497,
    )
    .map(drop)
}

#[test]
#[ignore = "local pplx-decider-flash-v1.3 weights, f32 reference and GPU lock required"]
fn decision_pplx_flash_v13_real_weight_oracle() -> Result<()> {
    real_weight_oracle(
        "SARAGOSSA_DECISION_PPLX_FLASH_V13_MODEL",
        "tests/fixtures/decision/pplx-flash-v1.3",
        0.021_005_676_818_847_657,
    )
    .map(drop)
}
