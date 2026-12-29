#![cfg(feature = "embed")]
#[path = "support/mini_embedder.rs"]
mod mini_embedder;

// The two orthogonal directions repeat every four coordinates. Pin the
// normalized f32 bits as well as checking the analytical result below.
fn assert_embedding_bits(vector: &[f32; 384], pattern: [u32; 4]) {
    for (i, value) in vector.iter().enumerate() {
        assert_eq!(value.to_bits(), pattern[i % 4], "coordinate {i}");
    }
}

#[test]
fn golden_synthetic_embedder_cpu() {
    let dir = tempfile::tempdir().expect("invariant: temporary directory");
    mini_embedder::write_model(dir.path());
    let model =
        saragossa::TextEmbedder::load_local(dir.path()).expect("invariant: valid mini BERT");
    for (text, passage, mixed) in [
        ("", false, false),
        ("", true, false),
        ("rouge", false, false),
        ("bleu", true, false),
        ("bleu", false, true),
        ("rouge", true, true),
    ] {
        let got = if passage {
            model.embed_passage(text)
        } else {
            model.embed_query(text)
        }
        .expect("invariant: synthetic vocabulary");
        mini_embedder::assert_golden(&got, mixed, passage);
        let pattern = if mixed {
            [0x3d93_cd30, 0, 0, 0xbd93_cd30]
        } else if passage {
            [0x3d51_05eb, 0x3d51_05eb, 0xbd51_05eb, 0xbd51_05eb]
        } else {
            [0x3d51_05eb, 0xbd51_05eb, 0x3d51_05eb, 0xbd51_05eb]
        };
        assert_embedding_bits(&got, pattern);
    }
    let uneven = model
        .embed_query("bleu bleu")
        .expect("invariant: three synthetic tokens");
    mini_embedder::assert_uneven_golden(&uneven);
    assert_embedding_bits(
        &uneven,
        [0x3d8d_6db8, 0x3cab_bc6e, 0xbcab_bc6e, 0xbd8d_6db8],
    );
}

#[cfg(all(unix, feature = "devtools"))]
#[test]
fn embeddings_http_cpu_matches_synthetic_golden() {
    use std::io::{Read, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};
    struct Server(Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    // A private socket avoids the race between reserving and binding a TCP port.
    let dir = tempfile::tempdir().expect("invariant: temporary directory");
    mini_embedder::write_model(dir.path());
    let socket = dir.path().join("http.sock");
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_saragossa"))
            .args(["serve", "--backend", "cpu", "--embed-model"])
            .arg(dir.path())
            .arg("--socket")
            .arg(&socket)
            .env("HF_HUB_OFFLINE", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .expect("invariant: binaire de test"),
    );
    let deadline = Instant::now() + Duration::from_secs(15);
    while !socket.exists() {
        assert!(
            server
                .0
                .try_wait()
                .expect("invariant: processus enfant")
                .is_none(),
            "server stopped"
        );
        assert!(Instant::now() < deadline, "server startup timed out");
        std::thread::sleep(Duration::from_millis(20));
    }
    let mode = std::fs::metadata(&socket)
        .expect("socket metadata")
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
    for (input, count) in [
        (serde_json::json!("bleu"), 1),
        (serde_json::json!(["bleu", "rouge"]), 2),
    ] {
        let body = serde_json::json!({"model":"synthetic", "input":input}).to_string();
        let mut stream = UnixStream::connect(&socket).expect("invariant: socket local");
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .expect("invariant: timeout");
        write!(stream, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body)
            .expect("invariant: request write");
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .expect("invariant: HTTP response");
        let (headers, body) = response
            .split_once("\r\n\r\n")
            .expect("invariant: HTTP headers");
        assert!(headers.starts_with("HTTP/1.1 200 "), "{headers}");
        assert!(headers
            .to_ascii_lowercase()
            .contains("content-type: application/json"));
        let value: serde_json::Value =
            serde_json::from_str(body).expect("invariant: JSON response");
        assert_eq!(value["model"], "synthetic");
        assert_eq!(value["object"], "list");
        let data = value["data"].as_array().expect("invariant: data array");
        assert_eq!(data.len(), count);
        for (i, item) in data.iter().enumerate() {
            assert_eq!(item["index"], i);
            assert_eq!(item["object"], "embedding");
            let vector: Vec<f32> = serde_json::from_value(item["embedding"].clone())
                .expect("invariant: vecteur float");
            mini_embedder::assert_golden(&vector, i == 1, true);
        }
    }
}
