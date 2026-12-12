//! json/bin consistency of the TTS and Whisper goldens: a fixture does not drift
//! from its header (dtype, shape, size) without the ordinary suite noticing.

use std::path::Path;

#[test]
fn golden_headers_match_payload_sizes() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let mut checked = 0;
    let mut orphans = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("invariant: readable tests/golden") {
        let path = entry.expect("invariant: readable entry").path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext == "json" {
            let header: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).expect("invariant: readable json"))
                    .unwrap_or_else(|e| panic!("{}: json invalide: {e}", path.display()));
            let elements: u64 = header["shape"]
                .as_array()
                .unwrap_or_else(|| panic!("{}: shape absent", path.display()))
                .iter()
                .map(|d| d.as_u64().expect("invariant: integer dimension"))
                .product();
            let dtype = header["dtype"].as_str().unwrap_or("");
            let (payload, expected) = match dtype {
                "f32" | "i32" => (path.with_extension("bin"), vec![elements * 4]),
                // The `.txt` files carry an optional trailing newline.
                "utf8" => (path.with_extension("txt"), vec![elements, elements + 1]),
                other => panic!("{}: dtype inconnu {other}", path.display()),
            };
            let size = std::fs::metadata(&payload)
                .unwrap_or_else(|e| panic!("{}: charge absente: {e}", payload.display()))
                .len();
            assert!(
                expected.contains(&size),
                "{}: {size} bytes, expected {expected:?}",
                payload.display()
            );
            checked += 1;
        } else if (ext == "bin" || ext == "txt") && !path.with_extension("json").exists() {
            orphans.push(path.display().to_string());
        }
    }
    assert!(
        orphans.is_empty(),
        "payloads without a json header: {orphans:?}"
    );
    assert!(checked >= 20, "fixtures golden introuvables ({checked})");
}
