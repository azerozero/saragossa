//! Pin the permission at every Metal compile site, including cfg-disabled code.
//! A shared library cache must key on the effective bit after the runtime veto.
//! Explicit MSL fast:: operations and source defines are outside this contract.
//! The token scan distinguishes crate-qualified calls to the resident
//! compile_kernel wrapper from other functions and methods. For imports it
//! can only match names (compile_kernel or kernels::compile_kernel). Renames
//! can hide a call and shadowing can introduce a false positive.

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::collections::BTreeMap;

// Each row is in source order. The single-kernel wrapper always opts in.
// Forwarding arguments are checked too, so inverting a bit inside a helper fails.
const GLOBAL: &str = "true";
const PRECISE: &str = "false";
const SITES: &[(&str, &[&str])] = &[
    ("examples/mtp_qmm_gate.rs", &[GLOBAL]),
    // NOTE: All 23 attention, gate, RoPE and copy kernels allow the global policy.
    ("src/decode_resident/arena.rs", &[GLOBAL; 3]),
    ("src/decode_resident/attention.rs", &[GLOBAL]),
    ("src/decode_resident/dflash.rs", &[GLOBAL; 2]),
    ("src/decode_resident/flash_next/hc_boundary.rs", &[PRECISE]),
    // HC, base, batch scores, indexed, staged indexed, test copy.
    (
        "src/decode_resident/flash_next/kernels.rs",
        &[PRECISE, PRECISE, PRECISE, GLOBAL, GLOBAL, PRECISE],
    ),
    (
        "src/decode_resident/flash_next/prefill_kernels.rs",
        &[PRECISE, GLOBAL],
    ),
    ("src/decode_resident/flash_next/tests.rs", &[GLOBAL]),
    ("src/decode_resident/gpu_position.rs", &[GLOBAL; 2]),
    ("src/decode_resident/kernels.rs", &[GLOBAL, "fast_math"]),
    ("src/decode_resident/kv_quant.rs", &[PRECISE, GLOBAL]),
    ("src/decode_resident/olala/mod.rs", &[PRECISE]),
    // NOTE: The base library and the u4/u8 group both veto fast math.
    ("src/decode_resident/olala/moe.rs", &[PRECISE; 2]),
    ("src/decode_resident/olala/moe/decode.rs", &[PRECISE]),
    ("src/decode_resident/rope_tests.rs", &[GLOBAL]),
    ("src/decode_resident/rows.rs", &[GLOBAL; 2]),
    ("src/decode_resident/tests.rs", &[GLOBAL]),
    ("src/decode_resident/tts_sampler.rs", &[PRECISE]),
    ("src/denoise/gpu.rs", &[PRECISE]),
    ("src/denoise/gpu_probe.rs", &[GLOBAL]),
    ("src/metal_backend/attention/online.rs", &[PRECISE; 2]),
    // Tiled online attention compiles with Steel and follows the global flag.
    ("src/metal_backend/attention/online/tiled.rs", &[GLOBAL]),
    ("src/metal_backend/dn_prefill.rs", &[GLOBAL, GLOBAL]),
    ("src/metal_backend/hc_up_mix.rs", &[PRECISE]),
    ("src/metal_backend/micro.rs", &["fast"]),
    ("src/metal_backend/moe_shared/shared_u8.rs", &[GLOBAL]),
    ("src/metal_backend/mtp_control.rs", &[GLOBAL]),
    ("src/metal_backend/na_exact.rs", &[PRECISE]),
    ("src/metal_backend/ops/moe/decode.rs", &[GLOBAL]),
    // Standalone helper, segmented NA, NA, Steel, causal, NAX, matmul, top-k.
    (
        "src/metal_backend/pipelines.rs",
        &[
            "allow_fast_math",
            GLOBAL,
            GLOBAL,
            GLOBAL,
            GLOBAL,
            GLOBAL,
            GLOBAL,
            GLOBAL,
        ],
    ),
    ("src/metal_backend/row_trace.rs", &[GLOBAL]),
    ("src/metal_backend/sparse_tests.rs", &[GLOBAL]),
    ("src/metal_backend/tests/dn_tiles.rs", &[GLOBAL]),
    ("src/metal_backend/tests/kernel_safety.rs", &[GLOBAL]),
    ("src/metal_backend/tests/long_prefill_bench.rs", &[GLOBAL]),
    ("src/metal_backend/tests/micro.rs", &[GLOBAL]),
    ("src/metal_backend/tests/na_exact.rs", &[PRECISE]),
    ("src/metal_backend/tests/na_gemm_delta.rs", &[GLOBAL; 2]),
    ("src/metal_backend/tests/na_gemm_u8.rs", &[GLOBAL; 2]),
    ("src/metal_backend/tests/rows_exact.rs", &[GLOBAL]),
    (
        "src/metal_backend/tests/sibling_arithmetic.rs",
        &[GLOBAL; 2],
    ),
    // NOTE: the probe only proves metal_tensor is absent; the fallback GEMM is exact.
    ("src/metal_backend/whisper_ops_tests.rs", &[GLOBAL, PRECISE]),
    ("src/tts_codec_gpu.rs", &[GLOBAL]),
    ("src/tts_codec_gpu/prefix.rs", &[PRECISE]),
];

fn resident_kernel(mut prefix: &[TokenTree]) -> bool {
    if matches!(prefix.last(), Some(TokenTree::Punct(p)) if p.as_char() == '.') {
        return false;
    }
    let mut modules = Vec::new();
    while let [rest @ .., TokenTree::Ident(id), TokenTree::Punct(a), TokenTree::Punct(b)] = prefix {
        if a.as_char() != ':' || b.as_char() != ':' {
            break;
        }
        modules.push(id.to_string());
        prefix = rest;
    }
    modules.reverse();
    match modules.first().map(String::as_str) {
        Some("crate") => modules == ["crate", "decode_resident", "kernels"],
        Some(_) => modules.last().is_some_and(|name| name == "kernels"),
        None => true,
    }
}

struct Site {
    line: usize,
    policy: String,
}

fn scan(path: &str, text: &str) -> Vec<Site> {
    let mut sites = Vec::new();
    collect(path, super::rust_tokens(path, text), None, &mut sites);
    sites
}

fn collect(path: &str, stream: TokenStream, inherited: Option<&str>, sites: &mut Vec<Site>) {
    // Direct compiles either borrow the local compile_options result (some
    // probes reuse it in a nested block) or construct the options inline.
    let mut options = inherited.map(str::to_owned);
    let tokens: Vec<_> = stream.into_iter().collect();
    for (i, token) in tokens.iter().enumerate() {
        let TokenTree::Group(group) = token else {
            continue;
        };
        let args = group.stream();
        let call = match &tokens[..i] {
            [.., TokenTree::Ident(id), _] if id == "fn" => None,
            [prefix @ .., TokenTree::Ident(id)] if group.delimiter() == Delimiter::Parenthesis => {
                Some((prefix, id))
            }
            _ => None,
        };
        let Some((prefix, callee)) = call else {
            collect(path, args, options.as_deref(), sites);
            continue;
        };
        let line = callee.span().start().line;
        // Groups keep nested commas in arrays, calls and macros out of the argument list.
        let argument = |index: usize| -> String {
            let args: Vec<_> = args.clone().into_iter().collect();
            args.split(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ','))
                .nth(index)
                .filter(|arg| !arg.is_empty())
                .unwrap_or_else(|| panic!("{path}:{line}: {callee} missing argument {}", index + 1))
                .iter()
                .map(TokenTree::to_string)
                .collect()
        };
        let mut record = |policy| sites.push(Site { line, policy });
        match callee.to_string().as_str() {
            "compile_kernel" if resident_kernel(prefix) => record(GLOBAL.into()),
            "compile_kernels" => record(argument(3)),
            "compile_library" => record(argument(2)),
            "compile_options" => options = Some(argument(0)),
            "new_library_with_source" => {
                let arg = argument(1);
                let flag = match arg.as_str() {
                    "&options" | "&opts" => options.as_deref(),
                    _ => arg
                        .split_once("compile_options(")
                        .and_then(|(_, flag)| flag.strip_suffix(')')),
                }
                .unwrap_or_else(|| panic!("{path}:{line}: untracked Metal options: {arg}"));
                record(flag.to_owned());
            }
            "set_fast_math_enabled" => assert_eq!(
                argument(0),
                "allow_fast_math&&flags::metal_fast_math_enabled()",
                "{path}:{line}: fast math must respect the runtime veto"
            ),
            "set_math_mode" => panic!("{path}:{line}: review the new Metal math mode"),
            _ => {}
        }
        collect(path, args, options.as_deref(), sites);
    }
}

#[test]
fn nested_syntax_preserves_site_order_and_local_options() {
    let sites = scan(
        "nested.rs",
        r#"
        fn compile_library() {}
        // compile_kernels(device, source, &names, true)
        compile_library(device, format!("{},{}", a, b), false, "example");
        let options = compile_options(true);
        { let options = compile_options(false); device.new_library_with_source(s, &options); }
        device.new_library_with_source(s, &options);
        compile_kernels(device, source, &["a", "b"], !fast_math);
    "#,
    );
    let policies: Vec<_> = sites.iter().map(|site| site.policy.as_str()).collect();
    assert_eq!(policies, [PRECISE, PRECISE, GLOBAL, "!fast_math"]);
}

#[test]
fn single_kernel_calls_exclude_unrelated_callees() {
    let sites = scan(
        "calls.rs",
        r#"
        device.compile_kernel();
        crate::other::kernels::compile_kernel();
        crate::decode_resident::kernels::compile_kernel(device, src, name);
        kernels::compile_kernel(device, src, name);
        compile_kernel(device, src, name);
        "#,
    );
    let lines: Vec<_> = sites.iter().map(|site| site.line).collect();
    assert_eq!(lines, [4, 5, 6]);
}

#[test]
#[should_panic(expected = "tokens.rs:2: cannot tokenize Rust source")]
fn invalid_tokens_name_the_source() {
    scan("tokens.rs", "fn f() {}\n}");
}

#[test]
#[should_panic(expected = "veto.rs:1: fast math must respect the runtime veto")]
fn missing_runtime_veto_names_the_call() {
    scan("veto.rs", "options.set_fast_math_enabled(true);");
}

#[test]
#[should_panic(expected = "args.rs:2: compile_kernels missing argument 4")]
fn missing_permission_names_the_call() {
    scan("args.rs", "\ncompile_kernels(device, src, names,);");
}

#[test]
#[should_panic(expected = "options.rs:1: untracked Metal options")]
fn raw_options_cannot_bypass_the_global_veto() {
    let source = "device.new_library_with_source(source, &CompileOptions::new())";
    scan("options.rs", source);
}

#[test]
#[should_panic(expected = "mode.rs:2: review the new Metal math mode")]
fn new_math_mode_names_the_call() {
    scan("mode.rs", "fn f() {\n options.set_math_mode(mode); }");
}

fn check_policies(path: &str, sites: &[Site], policies: &[&str]) {
    for (index, site) in sites.iter().enumerate() {
        let policy = site.policy.as_str();
        assert!(
            matches!(
                policy,
                PRECISE | GLOBAL | "fast" | "fast_math" | "allow_fast_math"
            ),
            "{path}:{}: unrecognized fast-math policy: {policy}",
            site.line
        );
        assert_eq!(
            Some(policy),
            policies.get(index).copied(),
            "{path}:{}: unexpected fast-math policy at site {}",
            site.line,
            index + 1
        );
    }
    assert_eq!(sites.len(), policies.len(), "{path}: missing compile sites");
}

#[test]
#[should_panic(expected = "policy.rs:1: unrecognized fast-math policy: !fast_math")]
fn listing_an_unknown_policy_does_not_authorize_it() {
    let sites = scan(
        "policy.rs",
        "compile_kernels(device, src, names, !fast_math);",
    );
    check_policies("policy.rs", &sites, &["!fast_math"]);
}

#[test]
fn compile_sites_preserve_fast_math_policy() {
    let mut expected = BTreeMap::from_iter(SITES.iter().copied());
    for dir in ["src", "examples", "tests"] {
        super::rust_sources(dir, &mut |path, text| {
            if ![
                "compile_kernel",
                "compile_library",
                "new_library_with_source",
                "set_fast_math_enabled",
                "set_math_mode",
            ]
            .iter()
            .any(|name| text.contains(name))
            {
                return;
            }
            let policies = expected.remove(path).unwrap_or_default();
            check_policies(path, &scan(path, text), policies);
        });
    }
    assert!(expected.is_empty(), "compile sites removed: {expected:?}");
}

#[test]
fn effective_fast_math_requires_both_site_and_runtime_permission() {
    let pipelines = include_str!("../metal_backend/pipelines.rs");
    assert_eq!(
        pipelines.matches(".set_fast_math_enabled(").count(),
        1,
        "src/metal_backend/pipelines.rs: expected one fast-math setter"
    );
    let micro = include_str!("../metal_backend/micro.rs");
    assert!(
        micro.contains(r#"let fast = name.starts_with("micro_gemm_gate_up_swiglu_");"#),
        "src/metal_backend/micro.rs: review the micro kernel policy"
    );

    #[cfg(gpu_metal)]
    for enabled in [false, true] {
        crate::metal_backend::with_metal_fast_math_override(enabled, || {
            for allow in [false, true] {
                let options = crate::metal_backend::compile_options(allow);
                assert_eq!(
                    options.is_fast_math_enabled(),
                    allow && enabled,
                    "src/metal_backend/pipelines.rs: site={allow}, runtime={enabled}"
                );
            }
        });
    }
}
