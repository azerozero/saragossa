use super::*;

#[test]
fn options_and_answers_follow_reference() -> Result<()> {
    let choice = json!({"type":"choice","criteria":{"zeta":null,"alpha":"a","Beta":"b"}});
    let keys: Vec<String> = options(&choice)?.into_iter().map(|o| o.0).collect();
    assert_eq!(keys, ["Beta", "alpha", "zeta"], "tri par code point");
    let noul = options(&json!({"type":"noul","criteria":{"true":"oui"}}))?;
    assert_eq!(noul[0], ("true".into(), json!("oui")));
    assert_eq!(noul[1].0, "false");
    assert!(
        validate(&json!({"state":"","questions":{"q":{"type":"choice","criteria":{}}}})).is_err()
    );
    assert!(validate(&json!({"state":"","questions":{"q":{"type":"x"}}})).is_err());
    assert!(validate(&json!({"questions":{"q":{"type":"noul"}}})).is_err());
    // round(x, 4) de Python, sur la valeur binaire exacte.
    for (x, r) in [
        (0.12345, 0.1235),
        (0.99996, 1.0),
        (0.00005, 0.0001),
        (0.00015, 0.0001),
    ] {
        assert_eq!(round4(x), json!(r), "{x}");
    }
    // Premier maximum dans l'ordre de la requête, pas dans l'ordre trié.
    let p: HashMap<&str, f64> = [("zeta", 0.4), ("alpha", 0.4), ("Beta", 0.2)].into();
    let a = answer(&choice, &p)?;
    assert_eq!(a["choice"], "zeta");
    assert_eq!(
        a["probabilities"]
            .as_object()
            .map(|o| o.keys().cloned().collect::<Vec<_>>()),
        Some(vec!["zeta".to_string(), "alpha".into(), "Beta".into()])
    );
    let score = json!({"type":"score","criteria":["lo","hi"]});
    let a = answer(&score, &[("0", 0.25), ("1", 0.75)].into())?;
    assert_eq!(a["score"], json!(0.75));
    assert_eq!(a["legend"], json!({"0":"lo","1":"hi"}));
    Ok(())
}

/// Oracle f32 de `joint_schema_model.py` (MPS) : tokens, intervalles,
/// probabilités et réponses SystemOne.
#[test]
#[ignore = "poids Clef locaux, référence f32 et verrou GPU requis"]
fn decision_clef_flash_real_weight_oracle() -> Result<()> {
    let path = crate::runtime_flags::env_var_os("SARAGOSSA_DECISION_CLEF_MODEL")
        .ok_or_else(|| invalid("SARAGOSSA_DECISION_CLEF_MODEL requis"))?;
    let model = ClefModel::load(std::path::PathBuf::from(path), true)?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decision/clef-flash");
    let tolerance = read_json(&root.join("tolerance.json"))?["max_abs_probability"]
        .as_f64()
        .ok_or_else(|| invalid("tolérance requise"))?;
    // Seuil établi sur la référence avant la première comparaison Rust.
    assert!((tolerance - 0.009_040_998_054_504_394).abs() < 1e-12);
    let reference = read_json(&root.join("reference-f32.json"))?;
    let mut maximum = 0.0_f64;
    let mut skipped = 0;
    for record in reference["records"].as_array().into_iter().flatten() {
        let request = &record["request"];
        // Écart assumé : saragossa neutralise les tokens spéciaux littéraux du
        // contenu, la référence Clef non ; ces requêtes divergent par conception.
        let text = request.to_string();
        if model.escapes.iter().any(|t| text.contains(t.as_str())) {
            skipped += 1;
            continue;
        }
        let encoded = model.encode(request)?;
        let expected: Vec<usize> = serde_json::from_value(record["tokens"].clone()).unwrap();
        let first = encoded
            .tokens
            .iter()
            .zip(&expected)
            .position(|(a, b)| a != b);
        assert!(
            first.is_none() && encoded.tokens.len() == expected.len(),
            "tokens divergents en {first:?} : {:?} contre {:?}",
            first.map(|i| &encoded.tokens[i..(i + 8).min(encoded.tokens.len())]),
            first.map(|i| &expected[i..(i + 8).min(expected.len())]),
        );
        for (q, r) in encoded
            .questions
            .iter()
            .zip(record["questions"].as_array().unwrap())
        {
            assert_eq!(json!(q.id), r["id"]);
            assert_eq!(json!(q.kind), r["type"]);
            assert_eq!(json!([q.span.0, q.span.1]), r["span"]);
            assert_eq!(
                json!(q.options.iter().map(|s| [s.0, s.1]).collect::<Vec<_>>()),
                r["options"]
            );
            assert_eq!(json!(q.option_ids), r["option_ids"]);
        }
        let logits = model.logits(&encoded)?;
        let expected: Vec<Vec<f64>> =
            serde_json::from_value(record["probabilities"].clone()).unwrap();
        for (mut p, e) in logits.into_iter().zip(&expected) {
            softmax(&mut p);
            assert_eq!(p.len(), e.len());
            for (a, b) in p.iter().zip(e) {
                maximum = maximum.max((f64::from(*a) - b).abs());
            }
        }
        let ours = model.systemone(request)?;
        let theirs = &record["response"];
        assert_eq!(ours["usage"], theirs["usage"]);
        assert_eq!(ours["model"], theirs["model"]);
        for (key, answer) in theirs["answers"].as_object().unwrap() {
            for (field, value) in answer.as_object().unwrap() {
                if field == "choice" || field == "type" || field == "legend" {
                    assert_eq!(&ours["answers"][key][field], value, "{key}.{field}");
                }
            }
        }
    }
    eprintln!(
        "decision clef-flash max_abs={maximum:.9} tolerance={tolerance:.9} neutralisées={skipped}"
    );
    assert!(
        skipped <= 1,
        "une seule requête à token spécial littéral attendue"
    );
    assert!(
        maximum <= tolerance,
        "écart {maximum} > bruit bf16 admis {tolerance}"
    );
    Ok(())
}
