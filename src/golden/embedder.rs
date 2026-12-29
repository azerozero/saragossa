use super::external::*;
use crate::text_embedder::TextEmbedder;
use sha2::{Digest, Sha256};

// CPU replay of the E5 fixture in case order, one little-endian f32 vector per digest.
const E5_CPU_SHA256: [&str; 20] = [
    "5dbc6125eccc207d258cd9f0567e54bf70e3e6f18b2beac8f666577d4db8a6e7",
    "9ce1c3125eb5c4785bd1c18c64249b3067b3e5e9cbf2210177f143e313c6739e",
    "dfb37acd947bd077b67e0afade073ae9fdf81521f3bb68ed5697d9145691aa21",
    "e5074ad02486e5260dd1aebad86b2a01883792ccf7e07314325ac1d9121f13a9",
    "cd8375980c43ab00cbc0bbcdc5951900e6e782f4b5d0e6ab3aa9b4dab840a8ae",
    "f09754c91a853cd44dabdefe719ed0e8f2d59ccb5d6d0f2f86ce5505a66d80ef",
    "65b1f6b0851bf1492fb24819d89f85f8238d1999075b5e1e9f7bca7d83efd64c",
    "a14f8faa32471a8f7b50464cf46feae072a1786840eab24652774d19a5c00692",
    "b691ed97b55c071b2d2b0e929a3e54ead7d57b67eca49c6dff1d29cc6355a7a9",
    "ff9ac65905304a2f21ed75630f0f26d00efc8dc3032c858416e651e7382b5d51",
    "764a3a0c454e549f16f59dcaa33b29a908fd8f64318d6acfbe3eb39e189887c8",
    "bd4ea4d20daca2386639a1812ab0a0385eb24a2125915f96dfae9e80bac0dcf8",
    "db01279493c35ee2eb465d61bf4234a59c03fbe5a19eb9d407ec54da3db3f92c",
    "dd80ff990f13d1f0706199d6371a87bb2849ee4bf541251544c49c980bc5eb6b",
    "1413562d0eeb9bb7c2624274e292426ccef8588bd999f50e6b9a85e246dd9d59",
    "9a44e5cc41e5d17b5bd6c235bd93564a93d9ba9d5ff6147bef9471ff82ca87f3",
    "25e34b21e06e2e4223e83d511282af882f41e80ec844d3a9348bc089f48d3105",
    "1a7a6913b80331a431c40b3b0b2031a6660c7abaa04566033b4f5e456844ae96",
    "9fa2165354a592ac856586ac004504c90466af3426923510830e0440c7262ea1",
    "1257c11ee019209320be9563c8b9a412bb0b99c35448cc74c73620a298c9c621",
];

fn vectors() -> TestResult<Vec<f32>> {
    let (header, _) = read("embedder/e5")?;
    assert_eq!(header.dtype, "f32");
    assert_eq!(header.shape, [20, 384]);
    // Same little-endian reader as the legacy TTS/Whisper goldens.
    let (_, vectors) = super::read_f32(&root().join("embedder/e5").to_string_lossy())?;
    Ok(vectors)
}

#[test]
fn external_embedder_fixture_parse() -> TestResult {
    for row in vectors()?.chunks_exact(384) {
        assert!(row.iter().all(|v| v.is_finite()));
        let norm = row.iter().map(|v| v * v).sum::<f32>();
        assert!((norm - 1.0).abs() < 1e-5, "norme={norm}");
    }
    Ok(())
}

fn compare() -> TestResult<Option<Vec<String>>> {
    let Some(path) = local("SARAGOSSA_EMBEDDER_DIR")? else {
        return Ok(None);
    };
    check_model("embedder/e5", &path)?;
    let model = TextEmbedder::load_local(path)?;
    let header: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join("embedder/e5.json"))?)?;
    let expected = vectors()?;
    let cases = header["cases"].as_array().ok_or("cases missing")?;
    assert_eq!(cases.len(), E5_CPU_SHA256.len());
    let mut failures = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let text = case["text"].as_str().ok_or("text missing")?;
        let actual = if case["kind"] == "query" {
            model.embed_query(text)?
        } else {
            model.embed_passage(text)?
        };
        assert_eq!(actual.len(), 384);
        assert!(
            actual.iter().all(|value| value.is_finite()),
            "{index}: non-finite vector"
        );
        let reference = &expected[index * 384..(index + 1) * 384];
        let dot = actual
            .iter()
            .zip(reference)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>();
        let norm = |values: &[f32]| {
            values
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let cosine = dot / (norm(&actual) * norm(reference));
        let max_abs = actual
            .iter()
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let mut digest = Sha256::new();
        for value in actual {
            digest.update(value.to_le_bytes());
        }
        let sha256 = crate::hex(digest.finalize());
        eprintln!("embedder[{index}]: cosine={cosine:.9} max_abs={max_abs:.9} sha256={sha256}");
        assert_eq!(
            sha256, E5_CPU_SHA256[index],
            "embedder[{index}]: CPU replay"
        );
        if !cosine.is_finite() || cosine < 0.9999 || !max_abs.is_finite() || max_abs > 0.001 {
            failures.push(format!(
                "{index}/{}",
                case["kind"].as_str().ok_or("kind missing")?
            ));
        }
    }
    Ok(Some(failures))
}

#[test]
#[ignore = "real CPU: SARAGOSSA_EMBEDDER_DIR; known difference 8/query (empty query); tools/goldens/README.md#suivi-des-ecarts"]
fn external_embedder_known_differences_are_stable() -> TestResult {
    if let Some(differences) = compare()? {
        assert_known_differences(&differences, &["8/query"]);
    }
    Ok(())
}

#[test]
#[ignore = "strict CPU parity: SARAGOSSA_EMBEDDER_DIR; empty query diverges; tools/goldens/README.md#suivi-des-ecarts"]
fn external_embedder_strict_parity_matches_sentence_transformers() -> TestResult {
    if let Some(differences) = compare()? {
        assert_known_differences(&differences, &[]);
    }
    Ok(())
}
