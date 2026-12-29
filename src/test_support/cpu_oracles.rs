//! Keep CPU oracles independent of the kernels they judge. They share data
//! types, loaders and CPU math. Only the CPU subtree of `ops` is allowed.
//! Check its sources too, so it cannot hide a direct GPU dependency.
//! Only direct dependencies are checked, including inline tests and cfg-disabled
//! code. Transitive GPU use through allowed roots is outside this guard.

use proc_macro2::{Delimiter, TokenStream, TokenTree};

const COMMON: &[&str] = &["InferError", "Result", "Tensor"];
const CPU: &[&str] = &["activation", "tensor"];
const OLALA: &[&str] = &[
    "qwen_loader",
    "test_support",
    "olala_ref",
    "hex",
    "linear_attention",
    "quantization",
    "runtime_flags",
];
const QWEN: &[&str] = &[
    "qwen_loader",
    "test_support",
    "Linear",
    "argmax",
    "linear_attention",
    "rope",
    "devtools",
    "oracle",
    "safetensor",
];

// These trees use the standard Rust file layout. A mod.rs names its parent
// directory, whereas any other file introduces one more module.
fn module_depth(path: &str) -> usize {
    path.split('/')
        .skip(1)
        .filter(|part| *part != "mod.rs")
        .count()
}

fn qualified_tail(tokens: &[TokenTree]) -> Option<&[TokenTree]> {
    match tokens {
        [TokenTree::Punct(a), TokenTree::Punct(b), tail @ ..]
            if a.as_char() == ':' && b.as_char() == ':' =>
        {
            Some(tail)
        }
        _ => None,
    }
}

type Check = Result<(), (usize, String)>;

fn check_root(path: &[TokenTree], depth: usize, allowed: &[&str]) -> Check {
    let Some((token, rest)) = path.split_first() else {
        return Ok(());
    };
    if let TokenTree::Group(group) = token {
        if group.delimiter() != Delimiter::Brace {
            return Err((
                token.span().start().line,
                "expected a grouped import".into(),
            ));
        }
        let items: Vec<_> = group.stream().into_iter().collect();
        for entry in items.split(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ',')) {
            check_root(entry, depth, allowed)?;
        }
        return Ok(());
    }
    // Until the last super reaches the crate, the root is the oracle itself.
    if depth > 0 {
        if matches!(token, TokenTree::Ident(id) if id == "super") {
            if let Some(tail) = qualified_tail(rest) {
                return check_root(tail, depth - 1, allowed);
            }
            if depth == 1 {
                return Err((token.span().start().line, "crate alias".into()));
            }
        }
        return Ok(());
    }
    let name = token.to_string();
    let cpu_math = name == "ops"
        && matches!(qualified_tail(rest), Some([TokenTree::Ident(id), ..]) if id == "cpu");
    if cpu_math || COMMON.contains(&name.as_str()) || allowed.contains(&name.as_str()) {
        Ok(())
    } else {
        Err((
            token.span().start().line,
            format!("unreviewed crate dependency: {name}"),
        ))
    }
}

fn check_paths(stream: TokenStream, allowed: &[&str], depth: usize, mut importing: bool) -> Check {
    let tokens: Vec<_> = stream.into_iter().collect();
    for (i, token) in tokens.iter().enumerate() {
        let id = match token {
            TokenTree::Group(group) => {
                let inline_module = group.delimiter() == Delimiter::Brace
                    && matches!(&tokens[..i], [.., TokenTree::Ident(id), TokenTree::Ident(_)] if id == "mod");
                check_paths(
                    group.stream(),
                    allowed,
                    depth + usize::from(inline_module),
                    importing,
                )?;
                continue;
            }
            TokenTree::Ident(id) if id == "use" => {
                importing = true;
                continue;
            }
            TokenTree::Punct(p) if p.as_char() == ';' => {
                importing = false;
                continue;
            }
            TokenTree::Ident(id) => id.to_string(),
            _ => continue,
        };
        // The root allowlist handles crate::ops. A bare ops can refer to
        // std::ops, including after a grouped import or a module import.
        let name = id.trim_start_matches("r#");
        let tail = qualified_tail(&tokens[i + 1..]);
        if (importing || tail.is_some())
            && matches!(
                name,
                "metal" | "metal_backend" | "decode_resident" | "MetalExecutor" | "gpu_ops"
            )
        {
            return Err((token.span().start().line, format!("GPU dependency: {name}")));
        }
        match (name, tail) {
            ("crate", Some(path)) => check_root(path, 0, allowed)?,
            ("super", _) if importing || tail.is_some() => {
                check_root(&tokens[i..], depth, allowed)?
            }
            ("crate", None) if importing => {
                return Err((token.span().start().line, "crate alias".into()))
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_source(path: &str, text: &str, allowed: &[&str]) -> Result<(), String> {
    let tokens = super::rust_tokens(path, text);
    check_paths(tokens, allowed, module_depth(path), false)
        .map_err(|(line, reason)| format!("{path}:{line}: {reason}"))
}

#[test]
fn rejected_dependency_names_the_source_and_line() {
    let source = "use crate::{Tensor,\n    new_backend::mul};";
    assert_eq!(
        check_source("src/qwen4_exp/moe.rs", source, QWEN),
        Err("src/qwen4_exp/moe.rs:2: unreviewed crate dependency: new_backend".into())
    );
}

#[test]
fn oracle_guard_allows_only_cpu_and_standard_ops() {
    let check = |text: &str| check_source("src/olala_ref/tests.rs", text, OLALA);
    for source in [
        "use crate::ops::cpu::{linear, sigmoid};",
        "use super::super::ops::cpu as math;",
        "use std::{fmt, ops::Range};",
        "use std::ops; fn f<T: ops::Add>() {}",
    ] {
        assert!(check(source).is_ok(), "{source}");
    }
    for source in [
        "use crate::{Tensor, ops::Range};",
        "crate::ops::add();",
        "use crate::ops as all_ops;",
        "use crate::ops::{cpu, other};",
        "use crate::qwen4_exp::math::linear;",
    ] {
        assert!(check(source).is_err(), "{source}");
    }
}

#[test]
fn oracle_guard_resolves_parent_modules_before_checking_the_root() {
    let check = |file: &str, text: &str| check_source(file, text, QWEN);
    let root = "src/qwen4_exp/mod.rs";
    let child = "src/qwen4_exp/moe.rs";
    assert!(check(root, "use super::new_backend;").is_err());
    assert!(check(child, "use super::math::linear;").is_ok());
    assert!(check(child, "use super::super::{Tensor, rope};").is_ok());
    assert!(check(child, "use super::{math, super::new_backend};").is_err());
    assert!(check(child, "fn f() { super::super::ops::run(); }").is_err());
    assert!(check(child, "use super::super as engine;").is_err());
    assert!(check(child, "mod tests { use super::super::math; }").is_ok());
    assert!(check(child, "mod tests { use super::super::super::new_backend; }").is_err());
}

#[test]
fn cpu_oracles_keep_their_own_math() {
    for (dir, allowed) in [
        ("src/olala_ref", OLALA),
        ("src/qwen4_exp", QWEN),
        ("src/ops", CPU),
        ("src/text_embedder", &[]),
    ] {
        super::rust_sources(dir, &mut |path, text| {
            check_source(path, text, allowed).unwrap_or_else(|reason| panic!("{reason}"));
        });
    }
}

#[test]
fn oracle_guard_checks_groups_aliases_and_calls() {
    let check = |text: &str| check_source("src/olala_ref/tests.rs", text, OLALA);
    for source in [
        "use crate::{Tensor, new_backend::{mul as product, add}};",
        "use super::super::{metal_backend as gpu, Tensor};",
        "use crate::ops::linear as project;",
        "use crate::*;",
        "use crate as engine;",
        "fn f() { crate::decode_resident::run(); }",
        "#[cfg(gpu_metal)] use metal::Buffer;",
    ] {
        assert!(check(source).is_err(), "{source}");
    }
    assert!(check(
        r#"
        // use crate::metal_backend::ops;
        use std::ops::Range;
        let ops = 2;
        use crate::{Tensor, ops::cpu::{silu, linear}};
        pub(crate) fn label() -> &'static str { "crate::ops" }
    "#
    )
    .is_ok());
}
