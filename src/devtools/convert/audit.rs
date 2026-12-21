//! Per-input-column error audit (`--audit-report`) and "weights only"
//! signature of columns with abnormally small |w|.
//!
//! With an imatrix, the error of column j is `E[x_j²]·Σ_rows δ²`: a
//! column carrying more than [`HOT_SHARE`] of it is flagged (Mistral-7B v0.3,
//! `layers.1.mlp.down_proj`, column 7310: 89 % of the module error). Without an
//! imatrix, the signature is a column whose mean |w| is below
//! [`SMALL_RATIO`] times the median of the columns (7310: 0.07).

use serde::Serialize;

use super::imatrix::read_code;
use crate::quantization::bf16_value;

/// Share of a tensor's error above which a column is flagged.
pub(crate) const HOT_SHARE: f64 = 0.1;
/// "Small" column: mean |w| below this fraction of the median of the columns.
pub(crate) const SMALL_RATIO: f64 = 0.1;
/// Above this number of small columns, it is a dead subspace (q/k of
/// layers 0-1 of Mistral: ~1000 columns, `E[x²]` ≈ 1e-10), not an
/// isolated super-activation: no proxy importance.
const MAX_SMALL: usize = 16;
/// Minimum rows in a block for a stable per-column mean.
const MIN_ROWS: usize = 256;
/// Proxy importance of a small column without an imatrix (1 elsewhere): the fit
/// of its groups favors a reconstruction close to its near-zero weight.
const PROXY: f64 = 1.0e4;

fn abs_sums(data: &[f32], cols: usize, out: &mut [f64]) {
    for row in data.chunks_exact(cols) {
        for (sum, &value) in out.iter_mut().zip(row) {
            *sum += f64::from(value.abs());
        }
    }
}

/// Small columns `(column, mean |w| / median)`, from smallest to
/// largest; upper median of the per-column means.
pub(crate) fn small_columns(abs_sum: &[f64]) -> Vec<(usize, f64)> {
    let mut sorted = abs_sum.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    if median <= 0.0 {
        return Vec::new();
    }
    let mut small: Vec<(usize, f64)> = abs_sum
        .iter()
        .enumerate()
        .map(|(j, &sum)| (j, sum / median))
        .filter(|&(_, ratio)| ratio < SMALL_RATIO)
        .collect();
    small.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    small
}

/// Proxy importance of a `[rows, cols]` block without an imatrix: [`PROXY`] on
/// its small columns, 1 elsewhere; `None` with no small column, with a
/// dead subspace or too few rows (groups unchanged).
pub(crate) fn proxy_importance(data: &[f32], cols: usize) -> Option<Vec<f64>> {
    if data.len() / cols < MIN_ROWS {
        return None;
    }
    let mut sums = vec![0.0; cols];
    abs_sums(data, cols, &mut sums);
    let small = small_columns(&sums);
    if small.is_empty() || small.len() > MAX_SMALL {
        return None;
    }
    let mut weight = vec![1.0; cols];
    for (j, _) in small {
        weight[j] = PROXY;
    }
    Some(weight)
}

#[derive(Debug, Serialize)]
pub(crate) struct HotColumn {
    pub(crate) col: usize,
    pub(crate) share: f64,
    pub(crate) error: f64,
    /// `E[x²]` of the column (imatrix).
    pub(crate) importance: Option<f64>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SmallColumn {
    pub(crate) col: usize,
    /// Mean |w| of the column / median of the columns.
    pub(crate) ratio: f64,
}

/// Report entry for a tensor with at least one flagged column.
#[derive(Debug, Serialize)]
pub(crate) struct TensorAudit {
    pub(crate) tensor: String,
    pub(crate) bits: usize,
    /// Total error `Σ_j a_j·Σ δ²` (a = imatrix, otherwise 1).
    pub(crate) error: f64,
    pub(crate) hot_columns: Vec<HotColumn>,
    /// The [`MAX_SMALL`] smallest; `small_count` counts all of them.
    pub(crate) small_columns: Vec<SmallColumn>,
    pub(crate) small_count: usize,
}

/// Per-column accumulator of a tensor quantized block of rows by block of rows.
pub(crate) struct ColumnAudit {
    cols: usize,
    bits: usize,
    error: Vec<f64>,
    abs_sum: Vec<f64>,
}

impl ColumnAudit {
    pub(crate) fn new(cols: usize, bits: usize) -> Self {
        Self {
            cols,
            bits,
            error: vec![0.0; cols],
            abs_sum: vec![0.0; cols],
        }
    }

    /// Adds a `[rows, cols]` block `data` and its gs64 affine output.
    pub(crate) fn add(
        &mut self,
        data: &[f32],
        packed: &[u32],
        scales: &[u16],
        biases: &[u16],
        importance: Option<&[f64]>,
    ) {
        const GROUP: usize = 64;
        let words = 2 * self.bits;
        abs_sums(data, self.cols, &mut self.abs_sum);
        for (index, values) in data.chunks_exact(GROUP).enumerate() {
            let col0 = (index % (self.cols / GROUP)) * GROUP;
            let group = &packed[index * words..(index + 1) * words];
            let (s, b) = (bf16_value(scales[index]), bf16_value(biases[index]));
            for (lane, &value) in values.iter().enumerate() {
                let restored = read_code(group, lane, self.bits) as f32 * s + b;
                let j = col0 + lane;
                let a = importance.map_or(1.0, |w| w[j]);
                self.error[j] += a * f64::from(value - restored).powi(2);
            }
        }
    }

    /// Report entry, `None` if no column is flagged.
    pub(crate) fn finish(self, tensor: &str, importance: Option<&[f64]>) -> Option<TensorAudit> {
        let total: f64 = self.error.iter().sum();
        let hot_columns: Vec<HotColumn> = self
            .error
            .iter()
            .enumerate()
            .filter(|&(_, &e)| total > 0.0 && e / total > HOT_SHARE)
            .map(|(col, &error)| HotColumn {
                col,
                share: error / total,
                error,
                importance: importance.map(|w| w[col]),
            })
            .collect();
        let small = small_columns(&self.abs_sum);
        if hot_columns.is_empty() && small.is_empty() {
            return None;
        }
        Some(TensorAudit {
            tensor: tensor.to_string(),
            bits: self.bits,
            error: total,
            hot_columns,
            small_count: small.len(),
            small_columns: small
                .into_iter()
                .take(MAX_SMALL)
                .map(|(col, ratio)| SmallColumn { col, ratio })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::imatrix::quantize_affine_wls_bf16;
    use super::super::least_squares::quantize_affine_ls_bf16;
    use super::*;

    const ROWS: usize = 512;
    const COLS: usize = 256;
    /// Column with near-zero weights (Mistral super-activation, scaled down).
    const HOT: usize = 78;

    fn tensor() -> Vec<f32> {
        (0..ROWS * COLS)
            .map(|i| {
                let v = ((i as f32 * 0.37).sin() * 3.0).powi(3) * 0.01 + (i % 7) as f32 * 1.0e-4;
                if i % COLS == HOT {
                    v * 0.01
                } else {
                    v
                }
            })
            .collect()
    }

    fn importance() -> Vec<f64> {
        (0..COLS)
            .map(|j| if j == HOT { 2290.0 } else { 2.0e-5 })
            .collect()
    }

    type Out = (Vec<u32>, Vec<u16>, Vec<u16>);

    fn quantize(data: &[f32], weight: Option<&[f64]>, ls: bool) -> Out {
        let groups = data.len() / 64;
        let (mut p, mut s, mut b) = (vec![0; data.len() / 8], vec![0; groups], vec![0; groups]);
        if ls {
            quantize_affine_ls_bf16(data, COLS, 64, 4, &mut p, &mut s, &mut b)
        } else {
            quantize_affine_wls_bf16(data, COLS, 64, 4, weight, &mut p, &mut s, &mut b)
        }
        .expect("invariant: valid input");
        (p, s, b)
    }

    fn audit(data: &[f32], out: &Out, weight: Option<&[f64]>) -> (Vec<f64>, Option<TensorAudit>) {
        let mut columns = ColumnAudit::new(COLS, 4);
        // Two row blocks, like `write_shard`.
        let half = ROWS / 2;
        for (r, rows) in [(0, half), (half, half)] {
            let (g0, g1) = (r * COLS / 64, (r + rows) * COLS / 64);
            columns.add(
                &data[r * COLS..(r + rows) * COLS],
                &out.0[g0 * 8..g1 * 8],
                &out.1[g0..g1],
                &out.2[g0..g1],
                weight,
            );
        }
        let error = columns.error.clone();
        (error, columns.finish("t", weight))
    }

    /// With an imatrix, the near-zero column concentrates the weighted error of the
    /// unweighted fit and is flagged; the weights-only signature finds it too.
    #[test]
    fn audit_flags_hot_and_small_column() {
        let data = tensor();
        let weight = importance();
        let plain = quantize(&data, None, true);
        let (_, report) = audit(&data, &plain, Some(&weight));
        let report = report.expect("invariant: column flagged");
        assert_eq!(report.hot_columns.len(), 1, "{report:?}");
        assert_eq!(report.hot_columns[0].col, HOT);
        assert_eq!(report.hot_columns[0].importance, Some(2290.0));
        assert_eq!(report.small_count, 1, "{report:?}");
        assert_eq!(report.small_columns[0].col, HOT);
        let (_, unweighted) = audit(&data, &plain, None);
        let unweighted = unweighted.expect("invariant: weights-only signature");
        assert!(unweighted.hot_columns.is_empty());
        assert_eq!(unweighted.small_columns[0].col, HOT);
        // Ordinary tensor: nothing to report.
        let normal: Vec<f32> = (0..ROWS * COLS)
            .map(|i| ((i as f32 * 0.37).sin() * 3.0).powi(3))
            .collect();
        assert!(audit(&normal, &quantize(&normal, None, true), None)
            .1
            .is_none());
        assert!(proxy_importance(&normal, COLS).is_none());
    }

    #[test]
    fn imatrix_still_weights_columns_beyond_the_proxy_cutoff() {
        let mut data = tensor();
        // HOT and 15 zero columns still qualify for the uncalibrated proxy.
        for row in data.chunks_exact_mut(COLS) {
            row[..15].fill(0.0);
        }
        assert!(proxy_importance(&data, COLS).is_some());
        for row in data.chunks_exact_mut(COLS) {
            row[15] = 0.0;
        }
        assert!(proxy_importance(&data, COLS).is_none());

        let plain = quantize(&data, None, true);
        let (_, report) = audit(&data, &plain, Some(&importance()));
        let report = report.expect("invariant: calibrated column flagged");
        assert_eq!(report.small_count, 17);
        assert!(report.small_columns.iter().all(|c| c.col != HOT));
        assert_eq!(report.hot_columns.len(), 1);
        assert_eq!(report.hot_columns[0].col, HOT);
        assert_eq!(report.hot_columns[0].importance, Some(2290.0));
    }

    /// The zero-point grid reduces the weighted error of the hot column, with
    /// the imatrix as well as with the proxy importance of the weights-only signature.
    #[test]
    fn zero_grid_cuts_hot_column_error() {
        let data = tensor();
        let weight = importance();
        let (plain, _) = audit(&data, &quantize(&data, None, true), Some(&weight));
        let (fitted, _) = audit(&data, &quantize(&data, Some(&weight), false), Some(&weight));
        let proxy = proxy_importance(&data, COLS).expect("invariant: small column");
        assert_eq!(proxy.iter().filter(|&&a| a != 1.0).count(), 1);
        assert_eq!(proxy[HOT], PROXY);
        let (blind, _) = audit(&data, &quantize(&data, Some(&proxy), false), Some(&weight));
        let total = |e: &[f64]| e.iter().sum::<f64>();
        assert!(
            fitted[HOT] < plain[HOT] / 10.0,
            "{} {}",
            fitted[HOT],
            plain[HOT]
        );
        assert!(
            blind[HOT] < plain[HOT] / 10.0,
            "{} {}",
            blind[HOT],
            plain[HOT]
        );
        assert!(total(&fitted) < total(&plain) && total(&blind) < total(&plain));
        // Too few rows: no proxy importance.
        assert!(proxy_importance(&data[..COLS * 64], COLS).is_none());
    }
}
