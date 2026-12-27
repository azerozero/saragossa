//! Observe selected dispatches on the encoding thread. A section can use
//! several matmul families. Keep the union, even across a fused epilogue.

use serde_json::{json, Value};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

static SECTIONS: AtomicBool = AtomicBool::new(false);

pub(super) fn enable_sections() {
    SECTIONS.store(true, Ordering::Relaxed);
}

#[inline]
pub(crate) fn enabled() -> bool {
    SECTIONS.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum Encoding {
    #[default]
    Serial,
    Ahead,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Paths {
    matmul: u8,
    pub(crate) ple: Option<&'static str>,
    pub(crate) delta: Option<&'static str>,
    pub(crate) topk: Option<&'static str>,
    pub(crate) attention: Option<&'static str>,
    pub(crate) moe: Option<&'static str>,
    pub(crate) hc: Option<&'static str>,
    pub(crate) encode: Encoding,
}

const QMV: u8 = 1;
const SIMD: u8 = 2;
const NAX: u8 = 4;

thread_local! {
    static OPEN: Cell<Option<Paths>> = const { Cell::new(None) };
}

pub(crate) fn begin(encode: Encoding) {
    OPEN.set(Some(Paths {
        encode,
        ..Paths::default()
    }));
}

pub(crate) fn finish() -> Paths {
    OPEN.take().unwrap_or_default()
}

#[inline]
pub(crate) fn record(edit: impl FnOnce(&mut Paths)) {
    if !enabled() {
        return;
    }
    if let Some(mut paths) = OPEN.get() {
        edit(&mut paths);
        OPEN.set(Some(paths));
    }
}

// These labels come from trace_dispatch_path after the concrete pipeline
// has been chosen, including alignment, batch and device fallbacks.
#[inline]
pub(crate) fn dispatch(kernel: &str) {
    if super::metadata::observing() || OPEN.get().is_some() {
        observe_dispatch(kernel);
    }
}

#[cold]
fn observe_dispatch(kernel: &str) {
    let nax = kernel.starts_with("gemm_nax")
        || kernel.starts_with("qmm_na")
        || kernel.starts_with("qmm_skinny_");
    if nax {
        super::metadata::selected_nax();
    }
    record(|path| {
        if nax {
            path.matmul |= NAX;
        } else if kernel.contains("qmv")
            || kernel.starts_with("affine_gate_up_")
            || kernel.starts_with("affine_gather_gate_up_")
            || kernel.starts_with("affine_gather_down_weighted_")
            || kernel == "qwen4_dec_router_wide_f32"
        {
            path.matmul |= QMV;
        } else if kernel.contains("matmul_rhs") || kernel.contains("qmm") {
            path.matmul |= SIMD;
        }
        match kernel {
            "qwen4_dec_topk8_par_f32" | "topk_softmax_wide_f32" => path.topk = Some("parallel"),
            "topk8_softmax_256_f32" | "topk_softmax_f32" | "topk_softmax_serial_f32" => {
                path.topk = Some("single")
            }
            "topk_softmax_rows_f32" | "topk8_softmax_256_rows_f32" => path.topk = Some("rows"),
            _ => {}
        }
    });
}

impl Paths {
    pub(crate) fn qmv(&mut self) {
        self.matmul |= QMV;
    }

    pub(super) fn args(self, layer: Option<usize>, launches: u64, mode: &str) -> Value {
        let mut args = json!({"layer":layer, "launches":launches, "sampling_mode":mode,
                              "encode":match self.encode { Encoding::Serial => "serial", Encoding::Ahead => "ahead" }});
        for (key, value) in [
            ("ple", self.ple),
            ("delta", self.delta),
            ("moe", self.moe),
            ("topk", self.topk),
            ("attention", self.attention),
            ("hc", self.hc),
        ] {
            if let Some(value) = value {
                args[key] = json!(value);
            }
        }
        if self.matmul != 0 {
            args["matmul"] = json!(
                [
                    "",
                    "qmv",
                    "simd",
                    "qmv+simd",
                    "nax",
                    "qmv+nax",
                    "simd+nax",
                    "qmv+simd+nax"
                ][self.matmul as usize]
            );
        }
        args
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_observed_paths_belong_to_the_current_section() {
        record(|p| p.moe = Some("legacy7"));
        enable_sections();
        begin(Encoding::Serial);
        dispatch("affine_qmv_fast_aligned_u6_gs64_f32");
        dispatch("qmm_na_fused_tiled_u8_gs64");
        dispatch("topk8_softmax_256_f32");
        record(|p| p.qmv());
        let args = finish().args(Some(1), 4, "dispatch_boundary");
        assert_eq!(args["matmul"], "qmv+nax");
        assert_eq!(args["topk"], "single");
        assert_eq!(args["encode"], "serial");
        assert!(args.get("moe").is_none());
        enable_sections();
        begin(Encoding::Serial);
        dispatch("dense_matmul_rhs_t_f32");
        assert_eq!(finish().args(None, 1, "stage_boundary")["matmul"], "simd");
        enable_sections();
        begin(Encoding::Serial);
        assert!(finish()
            .args(None, 1, "stage_boundary")
            .get("matmul")
            .is_none());
    }
}
