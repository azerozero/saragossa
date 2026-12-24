//! Pin the permission at every Metal compile site, including cfg-disabled code.
//! A shared library cache must key on the effective bit after the runtime veto.
//! Explicit MSL fast:: operations and source defines are outside this contract.

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::collections::BTreeMap;

// Each row is in source order. The single-kernel wrapper always opts in.
// Forwarding arguments are checked too, so inverting a bit inside a helper fails.
const GLOBAL: &str = "true";
const PRECISE: &str = "false";
const SITES: &[(&str, &[&str])] = &[
    ("examples/mtp_qmm_gate.rs", &[GLOBAL]),
    ("src/decode_resident/arena.rs", &[GLOBAL; 20]),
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
    ("src/decode_resident/olala/moe.rs", &[PRECISE]),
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
    ("src/metal_backend/dn_prefill.rs", &[GLOBAL]),
    ("src/metal_backend/micro.rs", &["fast"]),
    ("src/metal_backend/moe_shared/shared_u8.rs", &[GLOBAL]),
    ("src/metal_backend/mtp_control.rs", &[GLOBAL]),
    ("src/metal_backend/na_exact.rs", &[PRECISE]),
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
    ("src/metal_backend/tests/micro.rs", &[GLOBAL]),
    ("src/metal_backend/tests/na_exact.rs", &[PRECISE]),
    ("src/metal_backend/tests/na_gemm_delta.rs", &[GLOBAL; 2]),
    ("src/metal_backend/tests/na_gemm_u8.rs", &[GLOBAL; 2]),
    ("src/metal_backend/tests/rows_exact.rs", &[GLOBAL]),
    ("src/tts_codec_gpu.rs", &[GLOBAL]),
    ("src/tts_codec_gpu/prefix.rs", &[PRECISE]),
];

// Groups keep nested commas in arrays, calls and macros out of the argument list.
fn argument(args: &TokenStream, index: usize) -> String {
    let args: Vec<_> = args.clone().into_iter().collect();
    args.split(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ','))
        .nth(index)
        .expect("invariant: compile argument")
        .iter()
        .map(TokenTree::to_string)
        .collect()
}

fn collect(stream: TokenStream, inherited: &str, sites: &mut Vec<String>) {
    // Direct compiles either borrow the local compile_options result (some
    // probes reuse it in a nested block) or construct the options inline.
    let mut options = inherited.to_owned();
    let tokens: Vec<_> = stream.into_iter().collect();
    for (i, token) in tokens.iter().enumerate() {
        let TokenTree::Group(group) = token else {
            continue;
        };
        let args = group.stream();
        let name = match &tokens[..i] {
            [.., TokenTree::Ident(id), _] if id == "fn" => None,
            [.., TokenTree::Ident(id)] if group.delimiter() == Delimiter::Parenthesis => {
                Some(id.to_string())
            }
            _ => None,
        };
        match name.as_deref() {
            Some("compile_kernel") => sites.push(GLOBAL.into()),
            Some("compile_kernels") => sites.push(argument(&args, 3)),
            Some("compile_library") => sites.push(argument(&args, 2)),
            Some("compile_options") => options = argument(&args, 0),
            Some("new_library_with_source") => {
                let arg = argument(&args, 1);
                let flag = match arg.as_str() {
                    "&options" | "&opts" => options.clone(),
                    _ => arg
                        .split_once("compile_options(")
                        .and_then(|(_, flag)| flag.strip_suffix(')'))
                        .unwrap_or_else(|| panic!("untracked Metal options: {arg}"))
                        .to_owned(),
                };
                sites.push(flag);
            }
            Some("set_fast_math_enabled") => assert_eq!(
                argument(&args, 0),
                "allow_fast_math&&flags::metal_fast_math_enabled()"
            ),
            Some("set_math_mode") => panic!("review the new Metal math mode"),
            _ => {}
        }
        collect(args, &options, sites);
    }
}

#[test]
fn nested_syntax_preserves_site_order_and_local_options() {
    let mut sites = Vec::new();
    collect(
        r#"
        fn compile_library() {}
        // compile_kernels(device, source, &names, true)
        compile_library(device, format!("{},{}", a, b), false, "example");
        let options = compile_options(true);
        { let options = compile_options(false); device.new_library_with_source(s, &options); }
        device.new_library_with_source(s, &options);
        compile_kernels(device, source, &["a", "b"], !fast_math);
    "#
        .parse()
        .expect("invariant: Rust tokens"),
        "",
        &mut sites,
    );
    assert_eq!(sites, [PRECISE, PRECISE, GLOBAL, "!fast_math"]);
}

#[test]
#[should_panic(expected = "untracked Metal options")]
fn raw_options_cannot_bypass_the_global_veto() {
    let source = "device.new_library_with_source(source, &CompileOptions::new())";
    collect(
        source.parse().expect("invariant: Rust tokens"),
        "",
        &mut Vec::new(),
    );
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
            let mut sites = Vec::new();
            collect(
                text.parse().expect("invariant: Rust tokens"),
                "",
                &mut sites,
            );
            assert_eq!(sites, expected.remove(path).unwrap_or_default(), "{path}");
        });
    }
    assert!(expected.is_empty(), "compile sites removed: {expected:?}");
}

#[test]
fn effective_fast_math_requires_both_site_and_runtime_permission() {
    let pipelines = include_str!("../metal_backend/pipelines.rs");
    assert_eq!(pipelines.matches(".set_fast_math_enabled(").count(), 1);
    let micro = include_str!("../metal_backend/micro.rs");
    assert!(micro.contains(r#"let fast = name.starts_with("micro_gemm_gate_up_swiglu_");"#));

    #[cfg(gpu_metal)]
    for enabled in [false, true] {
        crate::metal_backend::with_metal_fast_math_override(enabled, || {
            for &(path, permissions) in SITES {
                for &permission in permissions {
                    let allowed: &[bool] = match permission {
                        PRECISE => &[false],
                        GLOBAL => &[true],
                        "fast" | "fast_math" | "allow_fast_math" => &[false, true],
                        _ => panic!("unrecognized fast-math policy in {path}"),
                    };
                    for &allow in allowed {
                        let options = crate::metal_backend::compile_options(allow);
                        assert_eq!(options.is_fast_math_enabled(), allow && enabled, "{path}");
                    }
                }
            }
        });
    }
}
