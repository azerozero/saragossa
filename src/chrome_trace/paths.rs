//! Observe selected dispatches on the encoding thread. A section can use
//! several matmul families. Keep the union, even across a fused epilogue.

use serde_json::{json, Value};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

// Only active and legacy encoders reach this flag. Never inspect TLS
// without a live section sink or a pending first-use observation.
static OBSERVATIONS: AtomicU8 = AtomicU8::new(0);
const SECTIONS: u8 = 1;
const WATCH_NAX: u8 = 2;

pub(super) fn enable_sections() {
    OBSERVATIONS.fetch_or(SECTIONS, Ordering::Relaxed);
}

pub(super) fn watch_nax() {
    OBSERVATIONS.fetch_or(WATCH_NAX, Ordering::Relaxed);
}

pub(super) fn nax_seen() {
    OBSERVATIONS.fetch_and(!WATCH_NAX, Ordering::Relaxed);
}

#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(all(test, gpu_metal))]
    crate::metal_backend::observer::note_read();
    OBSERVATIONS.load(Ordering::Relaxed) & SECTIONS != 0
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum Encoding {
    #[default]
    Serial,
    Ahead,
}

// A selector records a typed choice at the successful branch. Labels are
// formatted once, after completion. A section may visit several branches.
macro_rules! choices {
    ($($key:literal => { $($variant:ident: $text:literal),+ }),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Choice { $($($variant,)+)+ }

        const LABELS: &[(&str, &[(Choice, &str)])] = &[
            $(($key, &[$((Choice::$variant, $text)),+]),)+
        ];
    }
}

choices! {
    "matmul" => { Qmv: "qmv", Simd: "simd", Nax: "nax" },
    "moe" => { Legacy: "legacy", Legacy7: "legacy7", Fused: "fused3", GenericRows: "generic rows",
               TopkRowsOnly: "rows top-k only", VerifyRows: "rows", Coop: "coop" },
    "topk" => { Single: "single", Parallel: "parallel", Grouped: "grouped", Rows: "rows",
                FusedTopk: "fused" },
    "ple" => { Gather: "gather", Dequantized: "dequantized" },
    "attention" => { Dense: "dense", Indexed: "indexed", GatherAttention: "gather",
                     Steel: "steel", DenseRows: "dense rows", IndexedRows: "indexed rows",
                     OnePass: "one-pass NAX" },
    "hc" => { CombineNorm: "combine/norm", Combine: "combine", Inject: "down/inject",
              SplitK: "split-k", Boundary: "boundary" },
    "delta" => { Sequential: "sequential capture", Dk128Bf16: "dk128 bf16", Dk128: "dk128",
                 Generic: "generic", Inverse: "inverse dk128" },
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Paths {
    bits: u64,
    encode: Encoding,
}

thread_local! {
    static OPEN: Cell<Option<Paths>> = const { Cell::new(None) };
}

pub(crate) fn begin(encode: Encoding, previous_moe: Option<Paths>) {
    // Shared and routed phases belong to the same selected driver.
    let bits = previous_moe.map_or(0, |p| p.bits & MOE_MASK);
    OPEN.set(Some(Paths { bits, encode }));
}

const MOE_MASK: u64 = Choice::Legacy.bit()
    | Choice::Legacy7.bit()
    | Choice::Fused.bit()
    | Choice::GenericRows.bit()
    | Choice::TopkRowsOnly.bit()
    | Choice::VerifyRows.bit()
    | Choice::Coop.bit();

pub(crate) fn finish() -> Paths {
    OPEN.take().unwrap_or_default()
}

impl Choice {
    const fn bit(self) -> u64 {
        1 << (self as u8)
    }

    #[inline]
    pub(crate) fn record(self) {
        #[cfg(all(test, gpu_metal))]
        crate::metal_backend::observer::note_read();
        let flags = OBSERVATIONS.load(Ordering::Relaxed);
        if flags & WATCH_NAX != 0 && matches!(self, Self::Nax | Self::OnePass) {
            super::metadata::selected_nax();
        }
        if flags & SECTIONS != 0 {
            self.add();
        }
    }

    #[cold]
    fn add(self) {
        if let Some(mut paths) = OPEN.get() {
            paths.bits |= self.bit();
            OPEN.set(Some(paths));
        }
    }
}

impl Paths {
    pub(crate) fn legacy_driver(self) -> Option<Choice> {
        match self.bits & MOE_MASK {
            bits if bits == Choice::Legacy7.bit() => Some(Choice::Legacy7),
            bits if bits == Choice::Legacy.bit() => Some(Choice::Legacy),
            _ => None,
        }
    }

    pub(crate) fn set_driver(&mut self, driver: Choice) {
        self.bits = (self.bits & !MOE_MASK) | driver.bit();
    }

    pub(crate) fn args(self, layer: Option<usize>, launches: u64, mode: &str) -> Value {
        let encode = match self.encode {
            Encoding::Serial => "serial",
            Encoding::Ahead => "ahead",
        };
        let mut args = json!({"layer":layer, "launches":launches, "sampling_mode":mode,
                              "encode":encode});
        for &(key, labels) in LABELS {
            let values: Vec<_> = labels
                .iter()
                .filter_map(|(choice, label)| (self.bits & choice.bit() != 0).then_some(*label))
                .collect();
            if !values.is_empty() {
                args[key] = json!(values.join("+"));
            }
        }
        args
    }
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn observe_moe<T>(run: impl FnOnce() -> T, expected: &str) -> T {
    enable_sections();
    begin(Encoding::Serial, None);
    let output = run();
    // The test passes no launch count to the selector.
    assert_eq!(finish().args(None, 0, "test")["moe"], expected);
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_dispatch_sites_record_typed_families() {
        // Check the pipeline dispatch sites, including dynamically selected
        // pipeline names. Helpers that only prepare inputs are outside this set.
        for source in [
            include_str!("../metal_backend/matmul.rs"),
            include_str!("../metal_backend/matmul_resident.rs"),
            include_str!("../metal_backend/matmul_weight.rs"),
            include_str!("../metal_backend/matmul_align64.rs"),
            include_str!("../metal_backend/matmul_linear.rs"),
            include_str!("../metal_backend/matmul_u8.rs"),
            include_str!("../metal_backend/matmul_encode.rs")
                .split("fn encode_dequant_qweight_to_bf16_t")
                .next()
                .unwrap(),
        ] {
            let mut observed = false;
            for (index, line) in source.lines().enumerate() {
                if line.contains("fn ") {
                    observed = false;
                }
                if ["Choice::Qmv", "Choice::Simd", "Choice::Nax"]
                    .iter()
                    .any(|v| line.contains(v))
                {
                    observed = true;
                }
                if line.contains("trace_dispatch_path(") {
                    assert!(
                        observed,
                        "unclassified matmul dispatch at {}: {line}",
                        index + 1
                    );
                }
            }
        }
    }

    #[test]
    fn only_observed_paths_belong_to_the_current_section() {
        enable_sections();
        Choice::Legacy.record();
        begin(Encoding::Ahead, None);
        for choice in [
            Choice::Qmv,
            Choice::Nax,
            Choice::Qmv,
            Choice::Single,
            Choice::Parallel,
        ] {
            choice.record();
        }
        let args = finish().args(Some(1), 4, "dispatch_boundary");
        assert_eq!(args["matmul"], "qmv+nax");
        assert_eq!(args["topk"], "single+parallel");
        assert_eq!(args["encode"], "ahead");
        assert!(args.get("moe").is_none());
        begin(Encoding::Serial, None);
        Choice::VerifyRows.record();
        Choice::Simd.record();
        let routed = finish();
        begin(Encoding::Serial, Some(routed));
        let shared = finish().args(None, 7, "stage_boundary");
        assert_eq!(shared["moe"], "rows");
        assert!(shared.get("matmul").is_none());
        begin(Encoding::Serial, None);
        Choice::Fused.record();
        assert_eq!(finish().args(None, 7, "stage_boundary")["moe"], "fused3");
        begin(Encoding::Ahead, None);
        Choice::Legacy7.record();
        let driver = finish().legacy_driver().unwrap();
        let mut phase = routed;
        phase.set_driver(driver);
        let args = phase.args(Some(0), 1, "stage_boundary");
        assert_eq!(args["moe"], "legacy7");
        assert_eq!(args["matmul"], "simd");
    }
}
