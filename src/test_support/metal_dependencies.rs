//! Keep resident decode above the Metal backend, even in target-specific code.

use proc_macro2::{TokenStream, TokenTree};

fn resident_reference(stream: TokenStream, mut importing: bool) -> Option<usize> {
    let tokens: Vec<_> = stream.into_iter().collect();
    for (i, token) in tokens.iter().enumerate() {
        match token {
            TokenTree::Group(group) => {
                if let Some(line) = resident_reference(group.stream(), importing) {
                    return Some(line);
                }
            }
            TokenTree::Ident(id) if id == "use" => importing = true,
            TokenTree::Punct(p) if p.as_char() == ';' => importing = false,
            TokenTree::Ident(id) if id == "decode_resident" || id == "r#decode_resident" => {
                // NOTE: Grouped imports can name the module without either separator.
                let separator = |pair: &[TokenTree]| {
                    matches!(pair, [TokenTree::Punct(a), TokenTree::Punct(b)]
                        if a.as_char() == ':' && b.as_char() == ':')
                };
                if importing
                    || separator(&tokens[i.saturating_sub(2)..i])
                    || tokens[i + 1..].get(..2).is_some_and(separator)
                {
                    return Some(id.span().start().line);
                }
            }
            _ => {}
        }
    }
    None
}

#[test]
fn metal_backend_does_not_depend_on_decode_resident() {
    super::rust_sources("src/metal_backend", &mut |path, text| {
        // NOTE: These integration tests seed the decode arena from prefill buffers.
        if path == "src/metal_backend/prefill/tests.rs" {
            return;
        }
        if let Some(line) = resident_reference(super::rust_tokens(path, text), false) {
            panic!("{path}:{line}: metal_backend must not depend on crate::decode_resident");
        }
    });
}

#[test]
fn guard_checks_imports_and_paths_but_ignores_prose() {
    let check = |text| resident_reference(super::rust_tokens("fixture.rs", text), false);
    for source in [
        "use crate::decode_resident::KvSegment;",
        "use crate::{Tensor, decode_resident as arena};",
        "use super::super::{r#decode_resident};",
        "fn f() { crate::decode_resident::kv_bf16_dense_by_default(); }",
        "#[cfg(any())] type Pool = crate::decode_resident::ScratchPool;",
        "call!(crate::decode_resident);",
    ] {
        assert_eq!(check(source), Some(1), "{source}");
    }
    assert_eq!(check("use crate::{Tensor,\n decode_resident};"), Some(2));
    assert_eq!(
        check(
            r#"
            // use crate::decode_resident;
            use crate::metal_backend::KvSegment;
            let decode_resident = "crate::decode_resident::ScratchPool";
        "#
        ),
        None
    );
}
