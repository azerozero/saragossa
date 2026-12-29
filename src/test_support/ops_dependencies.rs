//! Check direct Rust paths and imports even in feature-gated sources.
//! In mixed files, check the named free functions against file-level imports.
//! A glob from outside the allowlist makes unresolved bare calls suspect.
//! Local helpers are trusted by name, without following their call graph.
//! This token scan does not expand macros, resolve re-exports, infer method
//! receivers or track indirect calls through values. It follows one import
//! binding, without resolving chains of aliases. Conditional imports and
//! shadowed names can cause false positives. Only simple test cfgs are skipped.
//!
//! Replay drivers run both arms. Only the independent calculations below
//! produce expected values. The model references have their own allowlists
//! in cpu_oracles, including the CPU math they are allowed to share.

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::collections::{BTreeMap, BTreeSet};

type Check = Result<(), (usize, String)>;

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Production,
    Kernels,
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
fn check_production(stream: TokenStream, side: Side, mut importing: bool) -> Check {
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
                skip = test_only(g);
            }
            TokenTree::Group(g) => check_production(g.stream(), side, importing)?,
            TokenTree::Punct(p) if p.as_char() == ';' => importing = false,
            TokenTree::Ident(id) if id == "use" => importing = true,
            TokenTree::Ident(id)
                if importing
                    || separator(&tokens[i + 1..])
                    || separator(&tokens[i.saturating_sub(2)..i])
                    || matches!(tokens[..i].last(), Some(TokenTree::Ident(prev)) if prev == "mod") =>
            {
                let name = id.to_string();
                if forbidden(side, name.trim_start_matches("r#")) {
                    return Err((id.span().start().line, name));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn excluded(path: &str) -> bool {
    // Out-of-line test modules. Their declarations in production files
    // are still checked, including the cfg on each oracle or shadow.
    path.split('/').any(|part| {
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
}

#[test]
fn exclusions_keep_production_neighbors_in_scope() {
    for (test, production) in [
        ("src/decoder/qwen_ops.rs", "src/decoder/attention_ops.rs"),
        (
            "src/metal_backend/ops/shadow/audio.rs",
            "src/metal_backend/ops/linear.rs",
        ),
        (
            "src/decode_resident/rope_tests.rs",
            "src/decode_resident/attention.rs",
        ),
        (
            "src/test_support/prefill.rs",
            "src/metal_backend/prefill.rs",
        ),
        ("src/decoder/tests.rs", "src/decoder.rs"),
    ] {
        assert!(excluded(test), "{test}");
        assert!(!excluded(production), "{production}");
    }
}

#[test]
fn production_does_not_import_test_oracles() {
    let mut violations = Vec::new();
    let mut scanned = 0;
    super::rust_sources("src", &mut |path, text| {
        if excluded(path) {
            return;
        }
        scanned += 1;
        let side = if path.starts_with("src/ops/") || path.starts_with("src/metal_backend/") {
            Side::Kernels
        } else {
            Side::Production
        };
        if let Err((line, name)) = check_production(super::rust_tokens(path, text), side, false) {
            violations.push(format!("{path}:{line}: forbidden dependency on {name}"));
        }
    });
    assert!(scanned >= 400, "only scanned {scanned} production files");
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

// Keep exceptions to individual helpers and the one enum variant, so allowing
// the reference rotation never grants access to the production RoPE tables.
fn oracle_path_allowed(path: &str) -> bool {
    matches!(
        path.split("::").next(),
        Some("std" | "core" | "f32" | "f64" | "Vec" | "String")
    ) || path == "crate::test_support"
        || path.starts_with("crate::test_support::")
        || matches!(
            path,
            "crate::rope::reference_rotate_half"
                | "crate::qwen4_exp::math::relative_error"
                | "crate::quantization::bf16_round"
                | "RopeStyle::Halves"
        )
}

#[derive(Clone, Default)]
struct OracleScope {
    imports: BTreeMap<String, String>,
    local_functions: BTreeSet<String>,
    untrusted_glob: bool,
}

fn ident(id: &proc_macro2::Ident) -> String {
    id.to_string().trim_start_matches("r#").to_owned()
}

impl OracleScope {
    // A replay driver can import either arm. A use inside an oracle (or in a
    // dedicated oracle file) must itself be allowed, even if currently unused.
    fn import(&mut self, prefix: &str, tokens: &[TokenTree], driver: bool) -> Check {
        let Some((first, rest)) = tokens.split_first() else {
            return Ok(());
        };
        let line = first.span().start().line;
        if let TokenTree::Group(group) = first {
            let entries: Vec<_> = group.stream().into_iter().collect();
            for entry in entries.split(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ',')) {
                self.import(prefix, entry, driver)?;
            }
            return Ok(());
        }
        if separator(tokens) {
            return self.import(prefix, &tokens[2..], driver);
        }
        let name = first.to_string();
        let name = name.trim_start_matches("r#");
        let path = if name == "self" && !prefix.is_empty() {
            prefix.to_owned()
        } else if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}::{name}")
        };
        if separator(rest) {
            return self.import(&path, &rest[2..], driver);
        }
        let allowed = oracle_path_allowed(&path);
        if !driver && !allowed {
            return Err((line, path));
        }
        if name == "*" {
            self.untrusted_glob |= !allowed;
        } else {
            let binding = match rest {
                [TokenTree::Ident(kw), TokenTree::Ident(alias)] if kw == "as" => ident(alias),
                _ => path.rsplit("::").next().unwrap_or(name).to_owned(),
            };
            self.imports.insert(binding, path);
        }
        Ok(())
    }

    fn collect(&mut self, tokens: &[TokenTree], driver: bool) -> Check {
        for (i, token) in tokens.iter().enumerate() {
            let rest = &tokens[i + 1..];
            match token {
                TokenTree::Ident(kw) if kw == "use" => {
                    let end = rest
                        .iter()
                        .position(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ';'))
                        .expect("invariant: use item ends with a semicolon");
                    self.import("", &rest[..end], driver)?;
                }
                TokenTree::Ident(kw) if kw == "fn" => {
                    if let Some(TokenTree::Ident(name)) = rest.first() {
                        self.local_functions.insert(ident(name));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn check_bare_call(&self, id: &proc_macro2::Ident) -> Check {
        let name = ident(id);
        if let Some(path) = self.imports.get(&name) {
            if !oracle_path_allowed(path) {
                return Err((id.span().start().line, path.clone()));
            }
        } else if self.untrusted_glob && !self.local_functions.contains(&name) {
            // Control flow before parentheses and prelude constructors look
            // like calls. Everything else needs a known source under a glob.
            match name.as_str() {
                "if" | "let" | "for" | "while" | "match" | "return" | "in" => {}
                "Ok" | "Err" | "Some" => {}
                _ => return Err((id.span().start().line, format!("{name} via glob"))),
            }
        }
        Ok(())
    }

    fn check(&self, mut tokens: &[TokenTree]) -> Check {
        let mut scope = self.clone();
        scope.collect(tokens, false)?;
        while let Some((token, rest)) = tokens.split_first() {
            tokens = rest;
            match token {
                TokenTree::Group(g) => scope.check(&g.stream().into_iter().collect::<Vec<_>>())?,
                TokenTree::Ident(kw) if kw == "use" => {
                    // Already checked when collecting the scope, including groups.
                    tokens = rest
                        .splitn(
                            2,
                            |t| matches!(t, TokenTree::Punct(p) if p.as_char() == ';'),
                        )
                        .nth(1)
                        .unwrap_or_default();
                }
                TokenTree::Punct(dot)
                    if dot.as_char() == '.'
                        && matches!(rest.first(), Some(TokenTree::Ident(_))) =>
                {
                    tokens = &rest[1..];
                }
                TokenTree::Ident(id) if separator(rest) => {
                    let root = ident(id);
                    let mut path = scope.imports.get(&root).cloned().unwrap_or(root);
                    while separator(tokens) {
                        let Some(TokenTree::Ident(segment)) = tokens.get(2) else {
                            break;
                        };
                        path.push_str("::");
                        path.push_str(&ident(segment));
                        tokens = &tokens[3..];
                    }
                    if !oracle_path_allowed(&path) {
                        return Err((id.span().start().line, path));
                    }
                }
                TokenTree::Ident(id) if matches!(rest.first(), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis) =>
                {
                    scope.check_bare_call(id)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

fn check_oracle(tokens: TokenStream, functions: &[&str]) -> Check {
    let items: Vec<_> = tokens.into_iter().collect();
    let mut scope = OracleScope::default();
    if functions.is_empty() {
        return scope.check(&items);
    }
    scope.collect(&items, true)?;
    for &name in functions {
        let mut found = false;
        for (i, pair) in items.windows(2).enumerate() {
            if !matches!(pair, [TokenTree::Ident(kw), TokenTree::Ident(id)] if kw == "fn" && id == name)
            {
                continue;
            }
            found = true;
            let body = items[i..]
                .iter()
                .find_map(|token| match token {
                    TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => Some(g.stream()),
                    _ => None,
                })
                .expect("invariant: free function has a body");
            scope.check(&body.into_iter().collect::<Vec<_>>())?;
        }
        if !found {
            return Err((1, format!("missing oracle {name}")));
        }
    }
    Ok(())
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
        if let Err((line, name)) = check_oracle(tokens, functions) {
            panic!("{path}:{line}: forbidden dependency on {name}");
        }
    }
}

#[test]
fn mixed_oracles_reject_file_imports_used_by_bare_calls() {
    let scan = |source| check_oracle(super::rust_tokens("fixture.rs", source), &["expected"]);
    for source in [
        "use crate::ops::cpu::dot as shared; fn expected() { shared(a, b) }",
        "use super::*; fn expected() { dot(a, b) }",
        "use crate::{ops::cpu::{dot as shared}}; fn expected() { shared(a, b) }",
        "use crate::whisper as audio; fn expected() { audio::run() }",
        "fn expected() { crate::whisper::run() }",
        "fn expected() { crate::tts::run() }",
        "fn expected() { ::saragossa::whisper::run() }",
        "fn expected() { crate::rope::inv_freq_scaled() }",
        "fn expected() { shared(a, b) } use crate::ops::cpu::dot as shared;",
    ] {
        assert!(scan(source).is_err(), "{source}");
    }
    assert!(scan(
        r#"
        use super::*;
        use crate::ops::cpu::dot as shared;
        use crate::test_support::prefill::attention_f64 as reference;
        fn driver() { shared(a, b) }
        fn expected() { local(); reference(); std::hint::black_box(0); }
        fn local() {}
    "#
    )
    .is_ok());
}

#[test]
fn guard_checks_both_directions_and_scopes_test_exceptions() {
    let scan =
        |side, source| check_production(super::rust_tokens("fixture.rs", source), side, false);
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
        assert!(
            check_oracle(super::rust_tokens("fixture.rs", source), &[]).is_err(),
            "{source}"
        );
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
