//! Check direct Rust paths and imports even in feature-gated sources.
//! This does not resolve re-exports, method receivers or macro expansions.
//! Replay drivers run both arms. Only the independent calculations below
//! produce expected values. The model references have their own allowlists
//! in cpu_oracles, including the CPU math they are allowed to share.

use proc_macro2::{Delimiter, TokenStream, TokenTree};

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Production,
    Kernels,
    Oracle,
}

fn test_only(attr: &proc_macro2::Group) -> bool {
    let tokens: Vec<_> = attr.stream().into_iter().collect();
    let test = |t: &TokenTree| matches!(t, TokenTree::Ident(id) if id == "test");
    match tokens.as_slice() {
        [id] => test(id),
        [TokenTree::Ident(cfg), TokenTree::Group(args)] if cfg == "cfg" => {
            let args: Vec<_> = args.stream().into_iter().collect();
            match args.as_slice() {
                [id] => test(id),
                [TokenTree::Ident(all), TokenTree::Group(terms)] if all == "all" => {
                    terms.stream().into_iter().any(|t| test(&t))
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn forbidden(side: Side, name: &str) -> bool {
    match side {
        Side::Oracle => matches!(
            name,
            "ops"
                | "cpu"
                | "metal"
                | "metal_backend"
                | "MetalExecutor"
                | "decode_resident"
                | "decoder"
                | "AudioMath"
                | "super"
                | "matmul_select"
                | "activation"
                | "tensor"
                | "saragossa"
        ),
        Side::Kernels
            if matches!(
                name,
                "olala_ref" | "qwen4_exp" | "OlalaReference" | "Qwen4ExpReference"
            ) =>
        {
            true
        }
        _ => {
            matches!(
                name,
                "tests"
                    | "test_support"
                    | "oracle"
                    | "moe_decode_oracle"
                    | "golden"
                    | "golden_tests"
                    | "reference_goldens"
                    | "qwen_ops"
                    | "gemma_ops"
                    | "audio_ops"
                    | "shadow"
                    | "witness_paths"
                    | "witnesses"
                    | "reference_rotate_half"
                    | "gemma_global_attention_prefill_oracle"
            ) || name.ends_with("_oracles")
        }
    }
}

fn separator(tokens: &[TokenTree]) -> bool {
    matches!(tokens, [TokenTree::Punct(a), TokenTree::Punct(b), ..]
        if a.as_char() == ':' && b.as_char() == ':')
}

// A test attribute applies to one item or statement, never the rest of the
// file. Braces and semicolons inside nested token groups do not end it.
fn check(stream: TokenStream, side: Side, mut importing: bool) -> Result<(), (usize, String)> {
    let tokens: Vec<_> = stream.into_iter().collect();
    let mut skip = false;
    for (i, token) in tokens.iter().enumerate() {
        if skip {
            skip = !matches!(token, TokenTree::Punct(p) if p.as_char() == ';')
                && !matches!(token, TokenTree::Group(g) if g.delimiter() == Delimiter::Brace);
            continue;
        }
        match token {
            TokenTree::Group(g)
                if g.delimiter() == Delimiter::Bracket
                    && matches!(tokens[..i].last(), Some(TokenTree::Punct(p)) if p.as_char() == '#') =>
            {
                skip = side != Side::Oracle && test_only(g);
            }
            TokenTree::Group(g) => check(g.stream(), side, importing)?,
            TokenTree::Punct(p) if p.as_char() == ';' => importing = false,
            TokenTree::Ident(id) if id == "use" => importing = true,
            TokenTree::Ident(id)
                if importing
                    || separator(&tokens[i + 1..])
                    || separator(&tokens[i.saturating_sub(2)..i])
                    || matches!(tokens[..i].last(), Some(TokenTree::Ident(prev)) if prev == "mod") =>
            {
                let name = id.to_string();
                if forbidden(side, name.trim_start_matches("r#"))
                    || (side == Side::Oracle && importing && name == "crate")
                {
                    return Err((id.span().start().line, name));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn assert_independent(path: &str, tokens: TokenStream) {
    if let Err((line, name)) = check(tokens, Side::Oracle, false) {
        panic!("{path}:{line}: forbidden dependency on {name}");
    }
}

#[test]
fn production_does_not_import_test_oracles() {
    let mut violations = Vec::new();
    super::rust_sources("src", &mut |path, text| {
        // Out-of-line test modules. Their declarations in production files
        // are still checked, including the cfg on each oracle or shadow.
        if path.split('/').any(|part| {
            matches!(part, "tests" | "tests.rs" | "test_support" | "golden")
                || part.ends_with("_tests")
                || part.ends_with("_tests.rs")
                || part.ends_with("_oracles.rs")
        }) || matches!(
            path,
            "src/test_support.rs"
                | "src/golden.rs"
                | "src/decoder/qwen_ops.rs"
                | "src/decoder/gemma_ops.rs"
                | "src/whisper/audio_ops.rs"
                | "src/decoder/resident/qwen_ahead/fixture.rs"
                | "src/decode_resident/flash_next/profile_long.rs"
                | "src/serve/enhance/latency.rs"
                | "src/metal_backend/ops/linear/projection/golden.rs"
        ) || path.ends_with("/reference_goldens.rs")
            || path == "src/metal_backend/ops/shadow.rs"
            || path.starts_with("src/metal_backend/ops/shadow/")
        {
            return;
        }
        let side = if path.starts_with("src/ops/") || path.starts_with("src/metal_backend/") {
            Side::Kernels
        } else {
            Side::Production
        };
        if let Err((line, name)) = check(super::rust_tokens(path, text), side, false) {
            violations.push(format!("{path}:{line}: forbidden dependency on {name}"));
        }
    });
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn scalar_oracles_do_not_call_the_plans_they_check() {
    // In mixed files, isolate the free reference functions. The driver
    // (e.g. AudioMath) must still be able to invoke both implementations.
    for (path, functions) in [
        ("src/metal_backend/ops/moe/oracle.rs", &[][..]),
        ("src/metal_backend/tests/oracle.rs", &[]),
        ("src/test_support/prefill.rs", &[]),
        (
            "src/tts/audio_math.rs",
            &["dot", "gelu_scalar", "erf_approx", "softmax_in_place"],
        ),
        (
            "src/decoder/attention_ops.rs",
            &["gemma_global_attention_prefill_oracle"],
        ),
        (
            "src/metal_backend/tests/attention_online.rs",
            &["reference"],
        ),
        ("src/decode_resident/rope_tests.rs", &["reference"]),
        ("src/rope.rs", &["reference_rotate_half"]),
        (
            "src/decode_resident/flash_next/dflash/tests/fast_taps/oracle.rs",
            &["project"],
        ),
    ] {
        let source =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
                .expect("invariant: scalar oracle is present");
        let tokens = super::rust_tokens(path, &source);
        if functions.is_empty() {
            assert_independent(path, tokens);
            continue;
        }
        let items: Vec<_> = tokens.into_iter().collect();
        for &name in functions {
            let start = items
                .windows(2)
                .position(|pair| {
                    matches!(pair,
                        [TokenTree::Ident(kw), TokenTree::Ident(id)] if kw == "fn" && id == name
                    )
                })
                .unwrap_or_else(|| panic!("{path}: missing oracle {name}"));
            let body = items[start..]
                .iter()
                .find_map(|token| match token {
                    TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => Some(g.stream()),
                    _ => None,
                })
                .expect("invariant: free function has a body");
            assert_independent(path, body);
        }
    }
}

#[test]
fn guard_checks_both_directions_and_scopes_test_exceptions() {
    let scan = |side, source| check(super::rust_tokens("fixture.rs", source), side, false);
    for source in [
        "use crate::{Tensor, oracle as compare};",
        "use super::moe::{self, r#oracle};",
        "#[cfg(gpu_metal)] fn run() { crate::test_support::prefill::attention_f64(); }",
        "#[cfg(any(test, gpu_metal))] use crate::golden::*;",
        "#[test] fn check() {} use super::shadow;",
        "#[cfg(test)] mod tests; mod oracle;",
    ] {
        assert!(scan(Side::Production, source).is_err(), "{source}");
    }
    for source in [
        "use crate::{metal_backend as backend, Tensor};",
        "fn expected() { super::decode::select(); }",
        "use super::*;",
        "use crate as engine;",
        "#[cfg(test)] use crate::ops::cpu as shared;",
        "fn dot() { cpu::dot(a, b) }",
    ] {
        assert!(scan(Side::Oracle, source).is_err(), "{source}");
    }
    assert!(scan(Side::Kernels, "use crate::olala_ref::OlalaReference;").is_err());
    assert!(scan(
        Side::Production,
        r#"
        #[cfg(all(test, gpu_metal))] use crate::{oracle, test_support};
        #[cfg(test)] mod tests { use super::oracle; }
        fn run() { #[cfg(test)] ops::shadow::visit("run"); }
        // use crate::oracle;
        const LABEL: &str = "crate::golden";
    "#
    )
    .is_ok());
}
