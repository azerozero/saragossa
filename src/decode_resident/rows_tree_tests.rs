//! Row-wise full-attn path under a verification tree (DFlash): attention
//! masked by ancestors (flash, 2-pass, NAX) and RoPE by depth, against a
//! f64 CPU oracle and, for a chain, bit for bit against the historical path.

use super::rows::RowsNax;
use super::tests::{bf16_round_to_f32, lease_with, pseudo, read_f32, try_state};
use super::*;
use crate::metal_backend::{commit_and_wait, install_verify_tree_scope, VerifyTree};
use std::rc::Rc;

const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;

fn gpu_state() -> Result<DecodeResidentState> {
    try_state()?.ok_or_else(|| InferError::Metal("no Metal device: GPU test not run".to_string()))
}

/// Tree given by its parents (topological order).
fn tree(parents: &[usize]) -> Result<Rc<VerifyTree>> {
    let mut depths = vec![0usize; parents.len()];
    let mut masks = vec![1u32; parents.len()];
    for row in 1..parents.len() {
        depths[row] = depths[parents[row]] + 1;
        masks[row] = masks[parents[row]] | (1 << row);
    }
    Ok(Rc::new(VerifyTree::new(parents, &depths, &masks)?))
}

/// Chains (9 and 16 rows), bushy trees and trees mixing deep
/// branches and leaves, up to the 16 rows of the journal (B = 15).
const TREES: [&[usize]; 5] = [
    &[0, 0, 1, 2, 3, 4, 5, 6, 7],
    &[0, 0, 0, 1, 1, 2, 3, 3, 5],
    &[0, 0, 1, 2, 1, 4, 0, 6, 3],
    &[0, 0, 0, 1, 1, 2, 3, 3, 5, 4, 6, 8, 9],
    &[0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
];

/// True for a chain (`parent = row − 1`): compared bit for bit with the
/// historical path.
fn is_chain(parents: &[usize]) -> bool {
    parents
        .iter()
        .enumerate()
        .skip(1)
        .all(|(row, &parent)| parent + 1 == row)
}

/// f64 oracle of row `row`: prefix `[0, context)` (query `q_prefix`)
/// then tree rows visible according to `mask` (query `q_tree`).
#[expect(
    clippy::too_many_arguments,
    reason = "CPU test oracle: explicit queries, K/V, mask and geometry"
)]
fn cpu_tree_row(
    q_prefix: &[f32],
    q_tree: &[f32],
    keys: &[f32],
    values: &[f32],
    head_dim: usize,
    context: usize,
    mask: u32,
    rows: usize,
) -> Vec<f64> {
    let kv_dim = KV_HEADS * head_dim;
    let gqa = Q_HEADS / KV_HEADS;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let visible: Vec<usize> = (0..context)
        .chain(
            (0..rows)
                .filter(|j| mask >> j & 1 == 1)
                .map(|j| context + j),
        )
        .collect();
    let mut out = vec![0.0_f64; Q_HEADS * head_dim];
    for qh in 0..Q_HEADS {
        let qs = qh * head_dim;
        let ks = (qh / gqa) * head_dim;
        let scores: Vec<f64> = visible
            .iter()
            .map(|&p| {
                let q = if p < context { q_prefix } else { q_tree };
                let k = &keys[p * kv_dim + ks..p * kv_dim + ks + head_dim];
                q[qs..qs + head_dim]
                    .iter()
                    .zip(k)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f64 = weights.iter().sum();
        for (&p, w) in visible.iter().zip(&weights) {
            let v = &values[p * kv_dim + ks..p * kv_dim + ks + head_dim];
            for (o, &x) in out[qs..qs + head_dim].iter_mut().zip(v) {
                *o += w / sum * f64::from(x);
            }
        }
    }
    out
}

/// GPU output, queries, K and V (rounded to bf16 if KV is bf16) of a case.
type CaseRun = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

struct Case {
    head_dim: usize,
    format: KvFormat,
    context: usize,
}

/// Runs the row-wise attention of `rows` rows under `tree` (or with no tree) and
/// returns the output; `nax` forces the tree NAX path (bf16 KV).
fn run_case(
    state: &DecodeResidentState,
    case: &Case,
    rows: usize,
    tree: Option<Rc<VerifyTree>>,
    group: Option<usize>,
    nax: bool,
) -> Result<CaseRun> {
    let Case {
        head_dim,
        format,
        context,
    } = *case;
    let total = context + rows;
    let q_dim = Q_HEADS * head_dim;
    let kv_dim = KV_HEADS * head_dim;
    // amplified q: peaked softmax, a wrongly counted masked key shows.
    let q: Vec<f32> = (0..rows * q_dim).map(|i| 30.0 * pseudo(7000 + i)).collect();
    let keys: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 3)).collect();
    let values: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 11)).collect();
    let mut kv =
        state.full_attention_format_for_test(total, Q_HEADS, KV_HEADS, head_dim, format)?;
    kv.seed(&keys, &values, total)?;
    let q_buf = lease_with(state, &q)?;
    let out = state.scratch().lease(rows * q_dim, GpuElement::F32)?;
    let kernels = state.rows_kernels()?;
    let nax_kernels = if nax {
        Some(
            RowsNax::compile(state.device(), head_dim, tree.is_some())?
                .ok_or_else(|| InferError::Metal("NAX unavailable".to_string()))?,
        )
    } else {
        None
    };
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    {
        let _scope = tree.map(install_verify_tree_scope);
        match &nax_kernels {
            Some(nax) => kv.encode_attention_rows_nax(
                encoder,
                nax,
                q_buf.tensor().buffer(),
                out.tensor().buffer(),
                rows,
            )?,
            None => kv.encode_attention_decode_rows_chunked(
                encoder,
                kernels,
                q_buf.tensor().buffer(),
                out.tensor().buffer(),
                rows,
                None,
                group,
            )?,
        }
    }
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;
    let round = |data: &[f32]| -> Vec<f32> {
        if format == KvFormat::Bf16 {
            data.iter().copied().map(bf16_round_to_f32).collect()
        } else {
            data.to_vec()
        }
    };
    Ok((read_f32(out.tensor()), q, round(&keys), round(&values)))
}

#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn full_attn_rows_tree_matches_cpu() -> Result<()> {
    let state = gpu_state()?;
    // Reduction orders differ from the naive f64 (fast exp, running max);
    // observed gap printed at the end of the test.
    const EPS: f64 = 1.0e-5;
    let mut worst = 0.0_f64;
    for head_dim in [128, 256] {
        for format in [KvFormat::F32, KvFormat::Bf16] {
            // Flash (short), 2-pass (≥ 2048) and change in the number of blocks.
            for context in [5, 40, 2100, 4220] {
                let case = Case {
                    head_dim,
                    format,
                    context,
                };
                for group in [None, Some(1), Some(3)] {
                    for parents in TREES {
                        let rows = parents.len();
                        let tree = tree(parents)?;
                        let masks = tree.masks().to_vec();
                        let (got, q, keys, values) =
                            run_case(&state, &case, rows, Some(tree), group, false)?;
                        let label = format!(
                            "d{head_dim} {format:?} context {context} group {group:?} tree {parents:?}"
                        );
                        assert!(got.iter().all(|v| v.is_finite()), "{label}: not finite");
                        if is_chain(parents) {
                            // Chain: bit for bit the historical path.
                            let (chain_ref, ..) =
                                run_case(&state, &case, rows, None, group, false)?;
                            let bits =
                                |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            assert_eq!(bits(&got), bits(&chain_ref), "{label}: chain");
                        }
                        let q_dim = Q_HEADS * head_dim;
                        let mut discriminant = 0.0_f64;
                        for (row, &mask) in masks.iter().enumerate() {
                            let range = row * q_dim..(row + 1) * q_dim;
                            let q_row = &q[range.clone()];
                            let expected = cpu_tree_row(
                                q_row, q_row, &keys, &values, head_dim, context, mask, rows,
                            );
                            let causal = cpu_tree_row(
                                q_row,
                                q_row,
                                &keys,
                                &values,
                                head_dim,
                                context,
                                (1u32 << (row + 1)) - 1,
                                rows,
                            );
                            for (i, (&g, &e)) in got[range].iter().zip(&expected).enumerate() {
                                let delta = (f64::from(g) - e).abs();
                                worst = worst.max(delta);
                                assert!(delta <= EPS, "{label} row {row} [{i}]: {g} vs {e}");
                            }
                            discriminant = expected
                                .iter()
                                .zip(&causal)
                                .map(|(a, b)| (a - b).abs())
                                .fold(discriminant, f64::max);
                        }
                        // The mask really changes the result outside a chain
                        // (short context: the tree rows weigh in).
                        if !is_chain(parents) && context < 100 {
                            assert!(discriminant > 100.0 * EPS, "{label}: mask has no effect");
                        }
                    }
                }
            }
        }
    }
    eprintln!("row-wise tree attention: max gap to the f64 oracle {worst:e}");
    Ok(())
}

#[test]
#[ignore = "synthetic NAX tree attention requires a local M5"]
fn full_attn_rows_tree_nax_matches_cpu() -> Result<()> {
    let state = gpu_state()?;
    // Prefix in bf16 Q (like `verify_rows_nax_matches_cpu_oracle`), diagonal
    // in f32 Q: oracle on the same inputs, accumulation gap only.
    const EPS: f64 = 1.0e-4;
    let mut worst = 0.0_f64;
    for head_dim in [128, 256] {
        for context in [2100, 4300] {
            let case = Case {
                head_dim,
                format: KvFormat::Bf16,
                context,
            };
            for parents in TREES {
                let rows = parents.len();
                let tree = tree(parents)?;
                let masks = tree.masks().to_vec();
                let (got, q, keys, values) = run_case(&state, &case, rows, Some(tree), None, true)?;
                let label = format!("NAX d{head_dim} context {context} tree {parents:?}");
                if is_chain(parents) {
                    let (chain_ref, ..) = run_case(&state, &case, rows, None, None, true)?;
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&got), bits(&chain_ref), "{label}: chain");
                }
                let q_dim = Q_HEADS * head_dim;
                let q_bf16: Vec<f32> = q.iter().copied().map(bf16_round_to_f32).collect();
                for (row, &mask) in masks.iter().enumerate() {
                    let range = row * q_dim..(row + 1) * q_dim;
                    let expected = cpu_tree_row(
                        &q_bf16[range.clone()],
                        &q[range.clone()],
                        &keys,
                        &values,
                        head_dim,
                        context,
                        mask,
                        rows,
                    );
                    for (i, (&g, &e)) in got[range].iter().zip(&expected).enumerate() {
                        let delta = (f64::from(g) - e).abs();
                        worst = worst.max(delta);
                        assert!(delta <= EPS, "{label} row {row} [{i}]: {g} vs {e}");
                    }
                }
            }
        }
    }
    eprintln!("tree NAX attention: max gap to the f64 oracle {worst:e}");
    Ok(())
}

/// Row-wise RoPE under a tree: row `r` rotates at `base + depth(r)`,
/// bit for bit the historical kernel launched row by row at that position.
#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_rows_tree_rotates_at_depth() -> Result<()> {
    let state = gpu_state()?;
    let frequencies =
        crate::metal_backend::rope::create_rope_frequencies(state.device(), 1.0e7, 64)?;
    let (heads, head_dim, max_rows, base) = (4usize, 256usize, 16usize, 4093usize);
    let width = heads * head_dim;
    let input: Vec<f32> = (0..max_rows * width).map(|i| pseudo(300 + i)).collect();
    let weight: Vec<f32> = (0..head_dim).map(|i| 1.0 + 0.1 * pseudo(i)).collect();
    let input_buf = lease_with(&state, &input)?;
    let weight_buf = lease_with(&state, &weight)?;
    let kernels = state.rows_kernels()?;
    let executor = crate::metal_backend::MetalExecutor::new()?;
    for parents in TREES {
        let rows = parents.len();
        let tree = tree(parents)?;
        let depths = tree.depths().to_vec();
        let got = state.scratch().lease(rows * width, GpuElement::F32)?;
        let expected = state.scratch().lease(rows * width, GpuElement::F32)?;
        let command_buffer = state.queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        {
            let _scope = install_verify_tree_scope(tree);
            state.encode_rms_norm_rope_decode_rows(
                encoder,
                kernels,
                input_buf.tensor().buffer(),
                0,
                width,
                Some(weight_buf.tensor().buffer()),
                got.tensor().buffer(),
                width,
                heads,
                head_dim,
                64,
                &frequencies,
                base,
                rows,
                1.0e-6,
            )?;
        }
        for (row, &depth) in depths.iter().enumerate() {
            // One row: output written at `row · width` via the input offset and
            // a zero output stride; the row is copied afterwards.
            let single = state.scratch().lease(width, GpuElement::F32)?;
            state.encode_rms_norm_rope_decode_rows(
                encoder,
                kernels,
                input_buf.tensor().buffer(),
                (row * width * 4) as u64,
                width,
                Some(weight_buf.tensor().buffer()),
                single.tensor().buffer(),
                width,
                heads,
                head_dim,
                64,
                &frequencies,
                base + depth as usize,
                1,
                1.0e-6,
            )?;
            executor.encode_copy_with_offsets(
                encoder,
                single.tensor().buffer(),
                0,
                expected.tensor().buffer(),
                (row * width * 4) as u64,
                width,
            )?;
        }
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(
            bits(read_f32(got.tensor())),
            bits(read_f32(expected.tensor())),
            "RoPE tree {parents:?}"
        );
    }
    Ok(())
}

/// KV compaction after a tree turn: path rows brought to the end
/// of the prefix (CPU oracle), length, adopted prefix intact, rejection of invalid
/// paths and of quantized KV; tree eligibility per format.
#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn compact_tree_rows_matches_cpu_and_refuses_invalid_paths() -> Result<()> {
    let state = gpu_state()?;
    let head_dim = 128;
    let kv_dim = KV_HEADS * head_dim;
    let (context, rows) = (6usize, 9usize);
    let total = context + rows;
    let keys: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 21)).collect();
    let values: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 77)).collect();
    for format in [KvFormat::F32, KvFormat::Bf16] {
        let round = |data: &[f32]| -> Vec<f32> {
            if format == KvFormat::Bf16 {
                data.iter().copied().map(bf16_round_to_f32).collect()
            } else {
                data.to_vec()
            }
        };
        let (keys_ref, values_ref) = (round(&keys), round(&values));
        let make = || -> Result<FullAttentionMetalState> {
            let mut kv = state.full_attention_format_for_test(
                total + 2,
                Q_HEADS,
                KV_HEADS,
                head_dim,
                format,
            )?;
            kv.seed(&keys, &values, total)?;
            Ok(kv)
        };
        assert!(make()?.verify_tree_supported(), "{format:?} eligible");
        // Leaf on the last physical row included ([0, 2, 8], [0..9]).
        let paths: [&[usize]; 6] = [
            &[0],
            &[0, 2, 3],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 5],
            &[0, 2, 8],
            &[0, 1, 4, 7, 8],
        ];
        for path in paths {
            let mut kv = make()?;
            kv.set_floor_for_test(context);
            kv.compact_tree_rows(context, path)?;
            assert_eq!(
                kv.len(),
                context + path.len(),
                "{format:?} {path:?}: length"
            );
            let (got_keys, got_values) = kv.read_rows(0, context + path.len())?;
            let source = (0..context).chain(path.iter().map(|&row| context + row));
            for (row, src) in source.enumerate() {
                let expect = |data: &[f32]| data[src * kv_dim..(src + 1) * kv_dim].to_vec();
                let range = row * kv_dim..(row + 1) * kv_dim;
                assert_eq!(
                    got_keys[range.clone()],
                    expect(&keys_ref)[..],
                    "{format:?} {path:?} K row {row}"
                );
                assert_eq!(
                    got_values[range],
                    expect(&values_ref)[..],
                    "{format:?} {path:?} V row {row}"
                );
            }
        }
        // Rejected: non-increasing path, outside the valid rows, below the adopted
        // prefix, not starting at the root.
        for (first, path) in [
            (context, &[0usize, 3, 2][..]),
            (context, &[0, 9][..]),
            (context, &[1, 2][..]),
            (context - 1, &[0, 1][..]),
        ] {
            let mut kv = make()?;
            kv.set_floor_for_test(context);
            assert!(
                kv.compact_tree_rows(first, path).is_err(),
                "{format:?} {first} {path:?}"
            );
            assert_eq!(kv.len(), total, "rejection has no effect");
        }
    }
    let mut quantized =
        state.full_attention_format_for_test(total, Q_HEADS, KV_HEADS, head_dim, KvFormat::Q8)?;
    quantized.seed(&keys, &values, total)?;
    assert!(!quantized.verify_tree_supported(), "Q8 rejected");
    assert!(quantized.compact_tree_rows(context, &[0, 2]).is_err());
    Ok(())
}

/// Row-wise attention of `rows` queries `q` on the KV `keys`/`values`
/// (`len` positions), under an optional `tree`, outside NAX.
#[expect(
    clippy::too_many_arguments,
    reason = "test case: explicit geometry, KV, queries and tree"
)]
fn run_attention_rows(
    state: &DecodeResidentState,
    head_dim: usize,
    format: KvFormat,
    keys: &[f32],
    values: &[f32],
    len: usize,
    q: &[f32],
    rows: usize,
    tree: Option<Rc<VerifyTree>>,
) -> Result<Vec<f32>> {
    let mut kv = state.full_attention_format_for_test(len, Q_HEADS, KV_HEADS, head_dim, format)?;
    kv.seed(keys, values, len)?;
    let q_buf = lease_with(state, q)?;
    let out = state
        .scratch()
        .lease(rows * Q_HEADS * head_dim, GpuElement::F32)?;
    let kernels = state.rows_kernels()?;
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    {
        let _scope = tree.map(install_verify_tree_scope);
        kv.encode_attention_decode_rows_chunked(
            encoder,
            kernels,
            q_buf.tensor().buffer(),
            out.tensor().buffer(),
            rows,
            None,
            None,
        )?;
    }
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;
    Ok(read_f32(out.tensor()))
}

/// Tree oracle O1: the row of a node, computed under the tree (KV of the
/// prefix then of all nodes, ancestor mask), must give the bits of
/// the same query as the last row of a chain whose KV only holds
/// the prefix then the node's path (what the AR step sees). Diagnostic:
/// prints the diverging nodes.
#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn full_attn_rows_tree_node_matches_path_chain_bits() -> Result<()> {
    let state = gpu_state()?;
    let mut report = Vec::new();
    for head_dim in [128, 256] {
        for format in [KvFormat::F32, KvFormat::Bf16] {
            for context in [5usize, 2100, 4220] {
                for parents in TREES {
                    let rows = parents.len();
                    let tree = tree(parents)?;
                    let kv_dim = KV_HEADS * head_dim;
                    let q_dim = Q_HEADS * head_dim;
                    let total = context + rows;
                    let keys: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 3)).collect();
                    let values: Vec<f32> = (0..total * kv_dim).map(|i| pseudo(i + 11)).collect();
                    let q: Vec<f32> = (0..rows * q_dim).map(|i| 30.0 * pseudo(7000 + i)).collect();
                    let got = run_attention_rows(
                        &state,
                        head_dim,
                        format,
                        &keys,
                        &values,
                        total,
                        &q,
                        rows,
                        Some(tree.clone()),
                    )?;
                    for node in 0..rows {
                        let mut path = vec![node];
                        while *path.last().expect("invariant: path is non-empty") != 0 {
                            let parent = parents[*path.last().expect("invariant: path")];
                            path.push(parent);
                        }
                        path.reverse();
                        let mut chain_keys = keys[..context * kv_dim].to_vec();
                        let mut chain_values = values[..context * kv_dim].to_vec();
                        let mut chain_q = Vec::new();
                        for &p in &path {
                            let at = (context + p) * kv_dim;
                            chain_keys.extend_from_slice(&keys[at..at + kv_dim]);
                            chain_values.extend_from_slice(&values[at..at + kv_dim]);
                            chain_q.extend_from_slice(&q[p * q_dim..(p + 1) * q_dim]);
                        }
                        let chain = run_attention_rows(
                            &state,
                            head_dim,
                            format,
                            &chain_keys,
                            &chain_values,
                            context + path.len(),
                            &chain_q,
                            path.len(),
                            None,
                        )?;
                        let last = (path.len() - 1) * q_dim;
                        let differing = got[node * q_dim..(node + 1) * q_dim]
                            .iter()
                            .zip(&chain[last..last + q_dim])
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        if differing > 0 && report.len() < 12 {
                            report.push(format!(
                                "d{head_dim} {format:?} context {context} tree {parents:?} node {node} (depth {}): {differing}/{q_dim}",
                                path.len() - 1
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(report.is_empty(), "tree ≠ path chain: {report:#?}");
    Ok(())
}
