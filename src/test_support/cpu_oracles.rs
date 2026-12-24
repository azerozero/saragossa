//! Keep CPU oracles independent of the kernels they judge. They share data
//! types, loaders and CPU math. GPU imports (metal_backend, decode_resident)
//! and the planned ops facade would make comparisons circular.
//! Check direct source dependencies, including inline tests and cfg-disabled code.

use proc_macro2::{Delimiter, TokenStream, TokenTree};

// Crate roots in use today. Olala reuses qwen4_exp::math. The fixture
// helpers include crate::oracle, the CPU assertion helpers on both targets.
const COMMON: &[&str] = &[
    "InferError",
    "Result",
    "Tensor",
    "qwen_loader",
    "test_support",
];
const OLALA: &[&str] = &[
    "qwen4_exp",
    "olala_ref",
    "hex",
    "linear_attention",
    "quantization",
    "runtime_flags",
];
const QWEN: &[&str] = &[
    "Linear",
    "argmax",
    "linear_attention",
    "rope",
    "devtools",
    "oracle",
    "safetensor",
];

fn check_root(token: &TokenTree, allowed: &[&str]) -> Result<(), String> {
    if let TokenTree::Group(group) = token {
        assert_eq!(group.delimiter(), Delimiter::Brace);
        let items: Vec<_> = group.stream().into_iter().collect();
        for entry in items.split(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ',')) {
            if let Some(first) = entry.first() {
                check_root(first, allowed)?;
            }
        }
        return Ok(());
    }
    let name = token.to_string();
    if COMMON.contains(&name.as_str()) || allowed.contains(&name.as_str()) {
        Ok(())
    } else {
        Err(format!("unreviewed crate dependency: {name}"))
    }
}

fn check_paths(stream: TokenStream, allowed: &[&str], mut importing: bool) -> Result<(), String> {
    let tokens: Vec<_> = stream.into_iter().collect();
    for (i, token) in tokens.iter().enumerate() {
        let id = match token {
            TokenTree::Group(group) => {
                check_paths(group.stream(), allowed, importing)?;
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
        let qualified = matches!(&tokens[i + 1..], [TokenTree::Punct(a), TokenTree::Punct(b), _, ..]
            if a.as_char() == ':' && b.as_char() == ':');
        if (importing || qualified)
            && matches!(
                name,
                "metal" | "metal_backend" | "decode_resident" | "MetalExecutor" | "gpu_ops"
            )
        {
            return Err(format!("GPU dependency: {name}"));
        }
        if name == "crate" && qualified {
            check_root(&tokens[i + 3], allowed)?;
        } else if name == "crate"
            && matches!(tokens.get(i+1), Some(TokenTree::Ident(id)) if id == "as")
        {
            return Err("crate alias".into());
        }
    }
    Ok(())
}

#[test]
fn oracle_guard_distinguishes_standard_ops_from_crate_ops() {
    let check = |text: &str| check_paths(text.parse().expect("valid test tokens"), OLALA, false);
    for source in [
        "use std::{fmt, ops::Range};",
        "use std::ops; fn f<T: ops::Add>() {}",
    ] {
        assert!(check(source).is_ok(), "{source}");
    }
    for source in ["use crate::{Tensor, ops::Range};", "crate::ops::add();"] {
        assert!(check(source).is_err(), "{source}");
    }
}

#[test]
fn cpu_oracles_keep_their_own_math() {
    for (dir, allowed) in [("src/olala_ref", OLALA), ("src/qwen4_exp", QWEN)] {
        super::rust_sources(dir, &mut |path, text| {
            let tokens = text.parse().expect("invariant: Rust tokens");
            if let Err(reason) = check_paths(tokens, allowed, false) {
                panic!("{path}: {reason}");
            }
        });
    }
}

#[test]
fn oracle_guard_checks_groups_aliases_and_calls() {
    let check =
        |text: &str| check_paths(text.parse().expect("invariant: Rust tokens"), OLALA, false);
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
        use crate::{Tensor, qwen4_exp::math::{silu, linear}};
        pub(crate) fn label() -> &'static str { "crate::ops" }
    "#
    )
    .is_ok());
}
