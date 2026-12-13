//! Card 20 S1. All device work is ignored. No normal test creates a Metal device.
//! S1 max_rel/rms_rel are max and RMS of |error|/sum|w*x|; ERR also prints the
//! original na_exact_error normalization. Suffixes :normal/:outlier100 identify
//! the two error inputs; their timing columns refer to the SAME timed cell.
//!
//! A timed repetition sweeps independent weight copies totaling >=128 MiB.
//! Each command buffer contains five complete sweeps, seven buffers form one
//! sample (median), and >=20 shuffled paired rounds form one cell. Time is
//! divided by 5*copies to report one quantize+GEMM(+bias). Small matrices cannot
//! meet the byte floor with only five individual GEMM dispatches.
//! Defaults: W4A8 + exact b u4, four gate shapes at M=1024,2048 and
//! both routed shapes at M=32,64. Set
//! SARAGOSSA_INT8_FULL=1 for u8 and M=256 dense cells too. SHAPES (NxK comma
//! list) and M (comma list), both prefixed SARAGOSSA_INT8_, narrow a pass.
//! C-a sibling na_int8_exact_error_and_cost defaults to both routed shapes at
//! M=32,64 and all four dense shapes at M=1024,2048, with exact-b, the S1 winner
//! and the two exact-scale variants. These C-a rates are information only.

use super::*;
use crate::metal_backend::{barriers, flags, na_int8 as cpu, pipelines};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

mod control;
mod dense_exact;
mod exact;

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const ROTATION_BYTES: usize = 128 * 1024 * 1024;
// A quiet NaN for float outputs and an unreachable dot value for core probes.
const CANARY: i32 = 0x7fc0_5a31;

struct Runtime {
    device: Device,
    queue: CommandQueue,
    int8: metal::Library,
    quant: ComputePipelineState,
    quant_g64: ComputePipelineState,
    bias: ComputePipelineState,
}

impl Runtime {
    fn new() -> TestResult<Self> {
        let device = Device::system_default().ok_or("S1 needs a Metal device")?;
        let int8 = pipelines::compile_library(
            &device,
            &format!(
                "{}{}",
                flags::nax_source_prelude(),
                include_str!("../na_int8.metal")
            ),
            false,
            "na_int8 S1",
        )?;
        let quant = pipelines::pipeline(&int8, &device, "na_int8_quant_act_gs64")?;
        let quant_g64 = pipelines::pipeline(&int8, &device, "na_int8_quant_rows_gs64")?;
        let bias = pipelines::pipeline(&int8, &device, "na_int8_add_bias_gs64")?;
        Ok(Self {
            queue: device.new_command_queue(),
            device,
            int8,
            quant,
            quant_g64,
            bias,
        })
    }

    fn once(&self, encode: impl FnOnce(&ComputeCommandEncoderRef)) -> TestResult {
        let cb = self.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        encode(guard.encoder());
        guard.end();
        commit_and_wait(cb)?;
        Ok(())
    }
}

enum Converted {
    U4(cpu::W4a8Weights),
    U8(cpu::W8a8Weights),
}

struct Fixture {
    n: usize,
    k: usize,
    bits: usize,
    packed: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
    dense: Vec<f64>,
    converted: Converted,
}

impl Fixture {
    fn synthetic(n: usize, k: usize, bits: usize) -> TestResult<Self> {
        let (packed, mut scales, biases, _) = na_exact_weight(n, k, bits, 64, 7);
        for (g, s) in scales.iter_mut().enumerate() {
            if g % 7 == 0 {
                *s = 0;
            } else if g % 3 == 0 {
                *s ^= 0x8000;
            }
        }
        let dense: Vec<f64> = (0..n * k)
            .map(|i| {
                f64::from(cpu::bf16(scales[i / 64])) * f64::from(cpu::code(&packed, i, bits))
                    + f64::from(cpu::bf16(biases[i / 64]))
            })
            .collect();
        let converted = if bits == 4 {
            Converted::U4(cpu::convert_u4_gs64_to_w4a8(
                &packed, &scales, &biases, n, k,
            )?)
        } else {
            Converted::U8(cpu::convert_u8_to_w8a8(
                &packed,
                &scales.iter().map(|&s| cpu::bf16(s)).collect::<Vec<_>>(),
                &biases.iter().map(|&b| cpu::bf16(b)).collect::<Vec<_>>(),
                n,
                k,
                64,
            )?)
        };
        Ok(Self {
            n,
            k,
            bits,
            packed,
            scales,
            biases,
            dense,
            converted,
        })
    }

    fn original_bytes(&self) -> usize {
        self.packed.len() * 4 + self.scales.len() * 4
    }

    fn u4_bytes(&self) -> usize {
        self.n * self.k / 2 + self.n * (self.k / 64) * 4
    }

    fn represented(&self, n: usize, j: usize) -> f64 {
        match &self.converted {
            Converted::U4(w) => w.represented(&self.biases, n, j),
            Converted::U8(w) => w.represented(n, j),
        }
    }
}

enum WeightBuffers {
    Exact {
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
    U4 {
        packed: Buffer,
        kg: Buffer,
        scales: Buffer,
        biases: Buffer,
        // Decode's original scales stay resident even though prefill does not read them.
        _decode_scales: Buffer,
    },
    U8 {
        values: Buffer,
        scales: Buffer,
    },
}

impl WeightBuffers {
    fn new(device: &Device, fixture: &Fixture, exact: bool) -> Self {
        let shared = |v: &[f32]| na_exact_shared(device, v);
        if exact {
            return Self::Exact {
                packed: na_exact_shared(device, &fixture.packed),
                scales: na_exact_shared(device, &fixture.scales),
                biases: na_exact_shared(device, &fixture.biases),
            };
        }
        match &fixture.converted {
            Converted::U4(w) => Self::U4 {
                packed: na_exact_shared(device, &w.packed),
                kg: na_exact_shared(device, &w.k),
                scales: shared(&w.scales),
                biases: na_exact_shared(device, &fixture.biases),
                _decode_scales: na_exact_shared(device, &fixture.scales),
            },
            Converted::U8(w) => Self::U8 {
                values: na_exact_shared(device, &w.values),
                scales: shared(&w.scales),
            },
        }
    }

    /// Only buffers actually read by the timed variant count for rotation.
    fn read_bytes(f: &Fixture, exact: bool) -> usize {
        if exact {
            return f.original_bytes();
        }
        match &f.converted {
            Converted::U4(w) => w.packed.len() * 4 + w.k.len() * 3 + w.scales.len() * 4,
            Converted::U8(w) => w.extra_bytes(),
        }
    }
}

struct Scratch {
    x: Buffer,
    q: Buffer,
    sa: Buffer,
    sa_g64: Buffer,
    sums: Buffer,
    pieces: Buffer,
    out: Buffer,
}

impl Scratch {
    fn new(device: &Device, x: &[f32], m: usize, n: usize, k: usize) -> Self {
        Self {
            x: na_exact_shared(device, x),
            q: na_exact_zeroed(device, m * k),
            sa: na_exact_zeroed(device, m * 4),
            sa_g64: na_exact_zeroed(device, m * (k / 64) * 4),
            sums: na_exact_zeroed(device, m * (k / 64) * 4),
            pieces: na_exact_zeroed(device, 2 * m * k * 2),
            out: na_exact_shared(device, &vec![CANARY; (m + 128) * n]),
        }
    }
}

#[derive(Clone, Copy)]
struct Tile {
    suffix: &'static str,
    bm: usize,
    bn: usize,
    threads: usize,
    separate: bool,
    bk: usize,
    device_a: bool,
}

const W4_TILES: [Tile; 9] = [
    Tile {
        suffix: "",
        bm: 64,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 64,
        device_a: false,
    },
    Tile {
        suffix: "_128x128",
        bm: 128,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 64,
        device_a: false,
    },
    Tile {
        suffix: "_64x64",
        bm: 64,
        bn: 64,
        threads: 128,
        separate: false,
        bk: 64,
        device_a: false,
    },
    Tile {
        suffix: "_separate_bias",
        bm: 64,
        bn: 128,
        threads: 256,
        separate: true,
        bk: 64,
        device_a: false,
    },
    Tile {
        suffix: "_device_a_bk64",
        bm: 64,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 64,
        device_a: true,
    },
    Tile {
        suffix: "_device_a_bk128",
        bm: 64,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 128,
        device_a: true,
    },
    Tile {
        suffix: "_device_a_bk128_vec4",
        bm: 64,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 128,
        device_a: true,
    },
    Tile {
        suffix: "_device_a_64x64_bk256",
        bm: 64,
        bn: 64,
        threads: 256,
        separate: false,
        bk: 256,
        device_a: true,
    },
    Tile {
        suffix: "_device_a_32x128_bk128",
        bm: 32,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 128,
        device_a: true,
    },
];

fn tiles(bits: usize) -> &'static [Tile] {
    if bits == 4 {
        &W4_TILES
    } else {
        &W4_TILES[..3]
    }
}

struct Variant {
    name: String,
    tile: Tile,
    gemm: ComputePipelineState,
    split: Option<ComputePipelineState>,
    exact_scales: bool,
    activation_g64: bool,
    weights: Vec<WeightBuffers>,
    times: Vec<f64>,
    errors: [(f64, f64); 2],
}

fn set_shape(enc: &ComputeCommandEncoderRef, slot: u64, m: usize, n: usize, k: usize) {
    // All shapes are frozen S1 sizes <=12288, validated before encoding.
    let mnk = [m as u32, n as u32, k as u32, 0];
    enc.set_bytes(slot, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
}

fn quantize(enc: &ComputeCommandEncoderRef, rt: &Runtime, s: &Scratch, m: usize, k: usize) {
    enc.set_compute_pipeline_state(&rt.quant);
    for (slot, b) in [&s.x, &s.q, &s.sa, &s.sums].into_iter().enumerate() {
        enc.set_buffer(slot as u64, Some(b), 0);
    }
    let mk = [m as u32, k as u32];
    enc.set_bytes(4, 8, mk.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
    barriers::memory_barrier_buffers(enc);
}

impl Variant {
    fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        rt: &Runtime,
        s: &Scratch,
        shape: [usize; 3],
        copy: usize,
    ) {
        self.prepare(enc, rt, s, shape);
        self.encode_gemm(enc, rt, s, shape, copy);
    }

    fn prepare(
        &self,
        enc: &ComputeCommandEncoderRef,
        rt: &Runtime,
        s: &Scratch,
        shape: [usize; 3],
    ) {
        let [m, _, k] = shape;
        let sa = if self.activation_g64 {
            &s.sa_g64
        } else {
            &s.sa
        };
        if let Some(split) = &self.split {
            enc.set_compute_pipeline_state(split);
            for (slot, b) in [&s.x, &s.pieces, &s.sums, &s.sa].into_iter().enumerate() {
                enc.set_buffer(slot as u64, Some(b), 0);
            }
            let mk = [m as u32, k as u32];
            enc.set_bytes(4, 8, mk.as_ptr().cast::<std::ffi::c_void>());
            enc.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
            barriers::memory_barrier_buffers(enc);
        } else if self.activation_g64 {
            enc.set_compute_pipeline_state(&rt.quant_g64);
            // Xtot uses the idle per-token sa buffer; it is separate from sa_g64.
            for (slot, b) in [&s.x, &s.q, sa, &s.sums, &s.sa, &s.q]
                .into_iter()
                .enumerate()
            {
                enc.set_buffer(slot as u64, Some(b), 0);
            }
            let dims = [m as u32, k as u32, 1, 0];
            enc.set_bytes(6, 16, dims.as_ptr().cast::<std::ffi::c_void>());
            enc.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
            barriers::memory_barrier_buffers(enc);
        } else {
            quantize(enc, rt, s, m, k);
        }
    }

    fn encode_gemm(
        &self,
        enc: &ComputeCommandEncoderRef,
        rt: &Runtime,
        s: &Scratch,
        shape: [usize; 3],
        copy: usize,
    ) {
        let [m, n, k] = shape;
        let sa = if self.activation_g64 {
            &s.sa_g64
        } else {
            &s.sa
        };
        enc.set_compute_pipeline_state(&self.gemm);
        match &self.weights[copy] {
            WeightBuffers::Exact {
                packed,
                scales,
                biases,
            } if self.exact_scales => {
                for (slot, b) in [&s.q, packed, scales, scales, biases, sa, &s.sums, &s.out]
                    .into_iter()
                    .enumerate()
                {
                    enc.set_buffer(slot as u64, Some(b), 0);
                }
                set_shape(enc, 8, m, n, k);
                enc.set_buffer(9, Some(&s.out), 0);
                enc.set_buffer(10, Some(&s.out), 0);
                enc.set_buffer(11, Some(&s.out), 0);
                self.dispatch(enc, m, n);
            }
            WeightBuffers::Exact {
                packed,
                scales,
                biases,
            } => {
                crate::metal_backend::na_exact::encode_na_exact_gemm(
                    enc,
                    &self.gemm,
                    [
                        (&s.pieces, 0),
                        (packed, 0),
                        (scales, 0),
                        (biases, 0),
                        (&s.out, 0),
                        (&s.sums, 0),
                        (&s.sa, 0),
                    ],
                    [m as u32, n as u32, k as u32],
                );
            }
            WeightBuffers::U4 {
                packed,
                kg,
                scales,
                biases,
                ..
            } => {
                for (slot, b) in [&s.q, packed, kg, scales, biases, sa, &s.sums, &s.out]
                    .into_iter()
                    .enumerate()
                {
                    enc.set_buffer(slot as u64, Some(b), 0);
                }
                set_shape(enc, 8, m, n, k);
                enc.set_buffer(9, Some(&s.out), 0);
                // Unused by the ungrouped specialization; valid bindings also
                // keep the S1 debug path compatible with the grouped ABI.
                enc.set_buffer(10, Some(&s.out), 0);
                enc.set_buffer(11, Some(&s.out), 0);
                self.dispatch(enc, m, n);
                if self.tile.separate {
                    barriers::memory_barrier_buffers(enc);
                    enc.set_compute_pipeline_state(&rt.bias);
                    for (slot, b) in [&s.out, biases, &s.sums, scales].into_iter().enumerate() {
                        enc.set_buffer(slot as u64, Some(b), 0);
                    }
                    set_shape(enc, 4, m, n, k);
                    enc.set_buffer(5, Some(kg), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new((m * n).div_ceil(256) as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
            }
            WeightBuffers::U8 { values, scales } => {
                for (slot, b) in [&s.q, values, scales, sa, &s.out].into_iter().enumerate() {
                    enc.set_buffer(slot as u64, Some(b), 0);
                }
                set_shape(enc, 5, m, n, k);
                enc.set_buffer(6, Some(&s.out), 0);
                self.dispatch(enc, m, n);
            }
        }
        // Scratch and output are reused by the next repetition/copy.
        barriers::memory_barrier_buffers(enc);
    }

    fn dispatch(&self, enc: &ComputeCommandEncoderRef, m: usize, n: usize) {
        enc.dispatch_thread_groups(
            MTLSize::new(
                n.div_ceil(self.tile.bn) as u64,
                m.div_ceil(self.tile.bm) as u64,
                1,
            ),
            MTLSize::new(self.tile.threads as u64, 1, 1),
        );
    }
}

#[allow(
    unsafe_code,
    reason = "bounded shared Metal read after command completion"
)]
fn read_shared<T: bytemuck::Pod>(buffer: &BufferRef, len: usize) -> TestResult<Vec<T>> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or("read size overflow")?;
    if std::mem::size_of::<T>() == 0
        || bytes > isize::MAX as usize
        || bytes as u64 > buffer.length()
        || buffer.contents().is_null()
    {
        return Err("invalid shared read range".into());
    }
    // SAFETY: the caller has waited for command completion; this shared Metal
    // allocation is live, non-null and at least bytes long. Read as u8 (alignment
    // one), then copy with pod_read_unaligned rather than requiring T alignment.
    let raw = unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u8>(), bytes) };
    Ok(raw
        .chunks_exact(std::mem::size_of::<T>())
        .map(bytemuck::pod_read_unaligned)
        .collect())
}

fn int8_variant(
    rt: &Runtime,
    f: &Fixture,
    tile: Tile,
    debug: bool,
    copies: usize,
) -> TestResult<Variant> {
    if f.bits == 4 && !f.k.is_multiple_of(tile.bk) {
        return Err(format!("K={} is not divisible by BK={}", f.k, tile.bk).into());
    }
    let stem = if f.bits == 4 {
        "gemm_nax_w4a8_gs64"
    } else {
        "gemm_nax_w8a8"
    };
    let name = format!("{stem}{}{}", tile.suffix, if debug { "_core" } else { "" });
    let gemm = pipelines::pipeline(&rt.int8, &rt.device, &name)?;
    if gemm.max_total_threads_per_threadgroup() < tile.threads as u64 {
        return Err(format!("{name}: compiled thread limit below {}", tile.threads).into());
    }
    let explicit_tg = if f.bits == 4 {
        (tile.bn + if tile.device_a { 0 } else { tile.bm }) * tile.bk
    } else {
        0
    };
    if gemm.static_threadgroup_memory_length() > rt.device.max_threadgroup_memory_length() {
        return Err(format!("{name}: compiled TG memory exceeds device limit").into());
    }
    // Runtime reports compiler-generated TG storage too; static source counts
    // alone do not prove absence of spills (inspect agx_stats separately).
    eprintln!(
        "KERNEL,{name},{},{},{},{},{explicit_tg},{}",
        tile.bm,
        tile.bn,
        tile.threads,
        gemm.static_threadgroup_memory_length(),
        tile.bk
    );
    Ok(Variant {
        name,
        // A core writes int32, so never launch the separate f32 epilogue on it.
        tile: Tile {
            separate: tile.separate && !debug,
            ..tile
        },
        gemm,
        split: None,
        exact_scales: false,
        activation_g64: false,
        weights: (0..copies)
            .map(|_| WeightBuffers::new(&rt.device, f, false))
            .collect(),
        times: Vec::new(),
        errors: [(0.0, 0.0); 2],
    })
}

fn g64_variant(
    rt: &Runtime,
    f: &Fixture,
    tile: Tile,
    debug: bool,
    copies: usize,
) -> TestResult<Variant> {
    let mut variant = if f.bits == 4 {
        exact::variant(rt, f, tile, debug, copies)?
    } else {
        int8_variant(rt, f, tile, debug, copies)?
    };
    variant.name = if f.bits == 4 {
        variant.name.replace("exact_gs64", "exact_g64")
    } else {
        format!("gemm_nax_w8a8_g64{}", if debug { "_core" } else { "" })
    };
    variant.gemm = pipelines::pipeline(&rt.int8, &rt.device, &variant.name)?;
    if variant.gemm.max_total_threads_per_threadgroup() < tile.threads as u64
        || variant.gemm.static_threadgroup_memory_length()
            > rt.device.max_threadgroup_memory_length()
    {
        return Err(format!("{}: compiled resource limits exceeded", variant.name).into());
    }
    variant.activation_g64 = true;
    eprintln!(
        "KERNEL_G64,{},compiled_tg={}",
        variant.name,
        variant.gemm.static_threadgroup_memory_length()
    );
    Ok(variant)
}

#[test]
#[ignore = "S1 integer validity, Metal; run under gpulock"]
fn na_int8_integer_core_matches_cpu() -> TestResult {
    let rt = Runtime::new()?;
    integer_validity(&rt)
}

fn integer_validity(rt: &Runtime) -> TestResult {
    // Both dimensions are ragged; stage sizes 64/128/256 all divide K.
    let (m, n, k) = (200, 136, 2048);
    let mut x = na_exact_input(m, k);
    x[..k].fill(0.0);
    // An exactly scaled row exercises positive and negative RNE ties.
    x[k..2 * k].fill(0.0);
    x[k..k + 7].copy_from_slice(&[127.0, -127.0, 0.5, 1.5, 2.5, -1.5, -2.5]);
    let q = cpu::quantize_activations(&x, m, k)?;
    for bits in [4, 8] {
        let f = Fixture::synthetic(n, k, bits)?;
        let weights: Vec<i8> = match &f.converted {
            Converted::U4(w) => (0..n * k).map(|i| w.integer(i / k, i % k)).collect(),
            Converted::U8(w) => w.values.clone(),
        };
        let reference = cpu::reference_integer_gemm(&q.values, &weights, m, n, k)?;
        for &tile in tiles(bits) {
            let v = int8_variant(rt, &f, tile, true, 1)?;
            let s = Scratch::new(&rt.device, &x, m, n, k);
            rt.once(|enc| v.encode(enc, rt, &s, [m, n, k], 0))?;
            assert_eq!(
                read_shared::<i8>(&s.q, m * k)?,
                q.values,
                "GPU RNE quantization"
            );
            assert_eq!(read_shared::<f32>(&s.sa, m)?, q.scales, "row scales");
            assert_eq!(
                read_shared::<f32>(&s.sums, m * (k / 64))?,
                q.sums,
                "original f32 group sums"
            );
            let got = read_shared::<i32>(&s.out, (m + 128) * n)?;
            for (i, (&a, &b)) in got[..m * n].iter().zip(&reference).enumerate() {
                assert_eq!(i64::from(a), b, "{} integer core at {i}", v.name);
            }
            assert!(
                got[m * n..].iter().all(|&v| v == CANARY),
                "{} overwrote rows >=M",
                v.name
            );
        }
        // Validate the actual f32 stores too, including the separate bias path.
        for &tile in tiles(bits) {
            let v = int8_variant(rt, &f, tile, false, 1)?;
            let s = Scratch::new(&rt.device, &x, m, n, k);
            rt.once(|enc| v.encode(enc, rt, &s, [m, n, k], 0))?;
            let got = read_shared::<f32>(&s.out, (m + 128) * n)?;
            for i in 0..m * n {
                let (row, col) = (i / n, i % n);
                let (scale, residual) = match &f.converted {
                    Converted::U4(w) => {
                        let mut bias = 0.0_f32;
                        for g in 0..k / 64 {
                            let sum = q.sums[row * (k / 64) + g];
                            let idx = col * (k / 64) + g;
                            let correction = (-w.scales[col]).mul_add(
                                f32::from(cpu::w4_zero(w.k[idx])),
                                cpu::bf16(f.biases[idx]),
                            );
                            bias = correction.mul_add(sum, bias);
                        }
                        (w.scales[col], bias)
                    }
                    Converted::U8(w) => (w.scales[col], 0.0),
                };
                let product = scale * q.scales[row];
                let expected = if tile.separate {
                    product * reference[i] as f32 + residual
                } else {
                    product.mul_add(reference[i] as f32, residual)
                };
                assert!(
                    (got[i] - expected).abs() <= 2e-6 * expected.abs().max(1.0),
                    "{} epilogue at {i}: {} vs {expected}",
                    v.name,
                    got[i]
                );
            }
            assert!(
                got[m * n..].iter().all(|v| v.to_bits() == CANARY as u32),
                "{} f32 canary",
                v.name
            );
        }
    }
    eprintln!("VALID,S1,integer_core_and_ragged_stores,pass");
    Ok(())
}

fn percentile(values: &[f64], fraction: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let p = (sorted.len() - 1) as f64 * fraction;
    let lo = p.floor() as usize;
    let hi = p.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo as f64)
}

fn shuffle(order: &mut [usize], seed: &mut u64) {
    for i in (1..order.len()).rev() {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        order.swap(i, ((*seed >> 32) as usize) % (i + 1));
    }
}

fn measure(
    rt: &Runtime,
    v: &Variant,
    s: &Scratch,
    shape: [usize; 3],
    gemm_only: bool,
) -> TestResult<f64> {
    let mut samples = Vec::with_capacity(7);
    for _ in 0..7 {
        // Reset and input preparation are outside the measured command buffer.
        control::reset_output(rt, &s.out)?;
        if gemm_only {
            rt.once(|enc| v.prepare(enc, rt, s, shape))?;
        }
        let cb = rt.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        for _ in 0..5 {
            for copy in 0..v.weights.len() {
                if gemm_only {
                    v.encode_gemm(guard.encoder(), rt, s, shape, copy);
                } else {
                    v.encode(guard.encoder(), rt, s, shape, copy);
                }
            }
        }
        guard.end();
        // Match na_exact_error_and_cost: wall clock from commit to wait, not
        // encoder CPU time or a different GPU timestamp unit.
        let start = std::time::Instant::now();
        commit_and_wait(cb)?;
        samples.push(start.elapsed().as_secs_f64() * 1e3 / (5 * v.weights.len()) as f64);
        control::written_output(&s.out, shape[0] * shape[1], &v.name)?;
    }
    Ok(percentile(&samples, 0.5))
}

fn normalized_error(out: &[f32], reference: &[f64], norms: &[f64]) -> TestResult<(f64, f64)> {
    let (mut max, mut sq) = (0.0_f64, 0.0);
    for ((&o, &r), &norm) in out.iter().zip(reference).zip(norms) {
        if !o.is_finite() {
            return Err("non-finite S1 output".into());
        }
        let d = (f64::from(o) - r).abs();
        let relative = if norm == 0.0 {
            if d == 0.0 {
                0.0
            } else {
                return Err("nonzero output for zero reference norm".into());
            }
        } else {
            d / norm
        };
        max = max.max(relative);
        sq += relative * relative;
    }
    Ok((max, (sq / out.len() as f64).sqrt()))
}

fn weight_error(
    n: usize,
    k: usize,
    original: impl Fn(usize, usize) -> f64,
    represented: impl Fn(usize, usize) -> f64,
) -> (f64, f64, f64) {
    let (mut max_abs, mut max_rel_chan, mut dsq, mut wsq) = (0.0_f64, 0.0_f64, 0.0, 0.0);
    for row in 0..n {
        let (mut row_max, mut row_error) = (0.0_f64, 0.0_f64);
        for j in 0..k {
            let w = original(row, j);
            let d = (represented(row, j) - w).abs();
            row_max = row_max.max(w.abs());
            row_error = row_error.max(d);
            dsq += d * d;
            wsq += w * w;
        }
        max_abs = max_abs.max(row_error);
        max_rel_chan = max_rel_chan.max(if row_max == 0.0 {
            0.0
        } else {
            row_error / row_max
        });
    }
    (
        max_abs,
        max_rel_chan,
        if wsq == 0.0 { 0.0 } else { (dsq / wsq).sqrt() },
    )
}

fn print_memory(v: &Variant, f: &Fixture) {
    let resident = if v.split.is_some() || v.exact_scales {
        f.original_bytes()
    } else {
        match &f.converted {
            Converted::U4(w) => w.resident_bytes(),
            Converted::U8(w) => f.original_bytes() + w.extra_bytes(),
        }
    };
    eprintln!(
        "MEM,{},{},{},{},{},{:.6}",
        v.name,
        f.n,
        f.k,
        resident,
        f.u4_bytes(),
        resident as f64 / f.u4_bytes() as f64
    );
    if let Converted::U8(w) = &f.converted {
        if v.split.is_none() {
            // Layer-local ratio is not the S2 <=8% amended full-model footprint gate.
            let extra = if v.exact_scales { 0 } else { w.extra_bytes() };
            eprintln!(
                "MEM_U8,{},{},{},{},{},{:.6}",
                v.name,
                f.n,
                f.k,
                extra,
                f.original_bytes(),
                extra as f64 / f.original_bytes() as f64
            );
        }
    }
}

const GATE_SHAPES: [(usize, usize); 4] = [(12288, 2048), (4096, 2048), (2048, 2048), (2048, 4096)];
const ROUTED_SHAPES: [(usize, usize); 2] = [(512, 2048), (2048, 512)];

#[derive(Debug, PartialEq)]
struct BenchSelection {
    bits: Vec<usize>,
    cells: Vec<(usize, usize, Vec<usize>)>,
}

impl BenchSelection {
    fn parse(full: Option<&str>, shapes: Option<&str>, rows: Option<&str>) -> TestResult<Self> {
        let full = match full {
            None | Some("0") => false,
            Some("1") => true,
            _ => return Err("SARAGOSSA_INT8_FULL must be 0 or 1".into()),
        };
        let mut selected = GATE_SHAPES.to_vec();
        selected.extend(ROUTED_SHAPES);
        if let Some(raw) = shapes {
            selected.clear();
            for entry in raw.split(',') {
                let (n, k) = entry
                    .trim()
                    .split_once('x')
                    .ok_or("SHAPES expects NxK,NxK")?;
                let pair = (n.parse::<usize>()?, k.parse::<usize>()?);
                if !(GATE_SHAPES.contains(&pair) || ROUTED_SHAPES.contains(&pair))
                    || selected.contains(&pair)
                {
                    return Err(format!("unsupported or duplicate S1 shape {entry}").into());
                }
                selected.push(pair);
            }
        }
        let selected_rows = rows
            .map(|raw| -> TestResult<Vec<usize>> {
                let mut rows = Vec::new();
                for entry in raw.split(',') {
                    let m = entry.trim().parse::<usize>()?;
                    if ![32, 64, 65, 128, 256, 1024, 2048].contains(&m) || rows.contains(&m) {
                        return Err(format!("unsupported or duplicate S1 M={entry}").into());
                    }
                    rows.push(m);
                }
                Ok(rows)
            })
            .transpose()?;
        let cells = selected
            .into_iter()
            .map(|(n, k)| {
                let rows = match &selected_rows {
                    Some(rows) => rows.clone(),
                    None if ROUTED_SHAPES.contains(&(n, k)) => vec![32, 64],
                    None if full => vec![1024, 2048, 256],
                    None => vec![1024, 2048],
                };
                (n, k, rows)
            })
            .collect();
        Ok(Self {
            bits: if full { vec![4, 8] } else { vec![4] },
            cells,
        })
    }

    fn from_env(exact_only: bool) -> TestResult<Self> {
        let read = |key| match crate::runtime_flags::qwen4_int8::test_env(key) {
            Ok(value) => Ok(Some(value)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(error) => Err(error),
        };
        let full = read("SARAGOSSA_INT8_FULL")?;
        let shapes = read("SARAGOSSA_INT8_SHAPES")?;
        let rows = read("SARAGOSSA_INT8_M")?;
        let mut selected = Self::parse(
            full.as_deref()
                .or(if exact_only { Some("1") } else { None }),
            shapes.as_deref(),
            rows.as_deref(),
        )?;
        if exact_only {
            selected.bits = vec![4];
            if rows.is_none() {
                for (n, k, rows) in &mut selected.cells {
                    if GATE_SHAPES.contains(&(*n, *k)) {
                        *rows = vec![1024, 2048];
                    }
                }
            }
        }
        Ok(selected)
    }
}

#[test]
fn na_int8_bench_selection() -> TestResult {
    let gate = BenchSelection::parse(None, None, None)?;
    assert_eq!(gate.bits, [4]);
    assert_eq!(gate.cells.len(), 6);
    assert!(gate.cells[..4]
        .iter()
        .all(|(_, _, rows)| rows == &[1024, 2048]));
    assert_eq!(
        gate.cells[4..],
        [(512, 2048, vec![32, 64]), (2048, 512, vec![32, 64])]
    );
    let routed = BenchSelection::parse(None, Some("512x2048,2048x512"), Some("32,64,65,128"))?;
    assert!(routed
        .cells
        .iter()
        .all(|(_, _, rows)| rows == &[32, 64, 65, 128]));
    let full = BenchSelection::parse(Some("1"), None, None)?;
    assert_eq!(full.bits, [4, 8]);
    assert_eq!(full.cells.len(), 6);
    assert_eq!(full.cells[0].2, [1024, 2048, 256]);
    assert_eq!(full.cells[4].2, [32, 64]);
    let split = BenchSelection::parse(None, Some("12288x2048,4096x2048"), Some("2048"))?;
    assert_eq!(
        split.cells,
        [(12288, 2048, vec![2048]), (4096, 2048, vec![2048])]
    );
    for shapes in ["", "2048", "2048x63", "2048x2048,2048x2048"] {
        assert!(BenchSelection::parse(None, Some(shapes), None).is_err());
    }
    for rows in ["", "0", "100000", "1024,1024"] {
        assert!(BenchSelection::parse(None, None, Some(rows)).is_err());
    }
    assert!(BenchSelection::parse(Some("yes"), None, None).is_err());
    Ok(())
}

#[test]
#[ignore = "S1 synthetic weight error before/after, CPU only; run under gpulock"]
fn na_int8_synthetic_weight_error() -> TestResult {
    for (n, k) in GATE_SHAPES {
        let f = Fixture::synthetic(n, k, 4)?;
        let Converted::U4(w) = &f.converted else {
            return Err("expected a W4A8 fixture".into());
        };
        // Iteration 1 uses the same global SSE-optimal S and k, but stores a
        // per-group z and f32 residual. Reconstruct that representation exactly.
        let before = weight_error(
            n,
            k,
            |r, j| f.dense[r * k + j],
            |r, j| {
                let g = r * (k / 64) + j / 64;
                let b = cpu::bf16(f.biases[g]);
                let z = (f64::from(b) / f64::from(w.scales[r]))
                    .round_ties_even()
                    .clamp(
                        f64::from(-128 - (15 * i32::from(w.k[g])).min(0)),
                        f64::from(127 - (15 * i32::from(w.k[g])).max(0)),
                    ) as i8;
                let residual = b - w.scales[r] * f32::from(z);
                let integer = i32::from(w.k[g]) * i32::from(cpu::code(&f.packed, r * k + j, 4))
                    + i32::from(z);
                f64::from(w.scales[r]) * f64::from(integer) + f64::from(residual)
            },
        );
        let after = weight_error(n, k, |r, j| f.dense[r * k + j], |r, j| f.represented(r, j));
        eprintln!(
            "WERR_BEFORE,synthetic_u4_{n}x{k},{:.9e},{:.9e},{:.9e}",
            before.0, before.1, before.2
        );
        eprintln!(
            "WERR_AFTER,synthetic_u4_{n}x{k},{:.9e},{:.9e},{:.9e}",
            after.0, after.1, after.2
        );
        let ratio = w.resident_bytes() as f64 / f.u4_bytes() as f64;
        eprintln!(
            "MEM_SYNTHETIC,{n},{k},{},{},{ratio:.9}",
            w.resident_bytes(),
            f.u4_bytes()
        );
        assert!(ratio <= 1.05);
        // Only the old residual rounding disappears; there is no new quantizer.
        assert!((after.2 - before.2).abs() <= 1e-7);
    }
    Ok(())
}

#[test]
#[ignore = "S1 interleaved error/cost microbench, Metal; run under gpulock"]
fn na_int8_error_and_cost() -> TestResult {
    error_and_cost(false, false, false)
}

#[test]
#[ignore = "C-a interleaved microbench, routed and dense information cells; run under gpulock"]
fn na_int8_exact_error_and_cost() -> TestResult {
    error_and_cost(true, false, false)
}

#[test]
#[ignore = "Amendment 8 interleaved C-a/dense g64 cost, information only; run under gpulock"]
fn na_int8_g64_error_and_cost() -> TestResult {
    error_and_cost(true, true, false)
}

#[test]
#[ignore = "S1 GEMM-only interleaved cost, includes routed shapes; run under gpulock"]
fn na_int8_gemm_only_cost() -> TestResult {
    error_and_cost(false, false, true)
}

fn error_and_cost(exact_only: bool, g64: bool, gemm_only: bool) -> TestResult {
    let start = std::time::Instant::now();
    let mut selection = BenchSelection::from_env(exact_only)?;
    if g64 {
        selection.bits = vec![4, 8];
    }
    let rounds = match crate::runtime_flags::qwen4_int8::test_env("SARAGOSSA_INT8_ROUNDS") {
        Ok(v) => v.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 20,
        Err(e) => return Err(e.into()),
    };
    if rounds < 20 {
        return Err("SARAGOSSA_INT8_ROUNDS must be >=20 (binding preregistration)".into());
    }
    let rt = Runtime::new()?;
    // Validity is mandatory before timing, even if the caller omits test (a).
    if !exact_only {
        integer_validity(&rt)?;
    }
    exact::integer_validity(&rt)?;
    if g64 {
        exact::g64_integer_validity(&rt)?;
        dense_exact::integer_validity(&rt)?;
    }
    let control = control::ExactControl::new(&rt)?;
    control::validate(&rt, &control)?;
    eprintln!("STAGE,{}", if gemm_only { "gemm" } else { "quantize+gemm" });
    let mut seed = 0x201a_8a64_2026_u64;
    for bits in selection.bits {
        for &(n, k, ref rows) in &selection.cells {
            let f = Fixture::synthetic(n, k, bits)?;
            let (wa, wr, ws) =
                weight_error(n, k, |r, j| f.dense[r * k + j], |r, j| f.represented(r, j));
            eprintln!("WERR,synthetic_u{bits}_{n}x{k},{wa:.9e},{wr:.9e},{ws:.9e}");
            // Same number of dispatches for every variant. Every pool has its
            // OWN allocations and >=128 MiB of bytes actually read, even u8.
            let min_bytes =
                WeightBuffers::read_bytes(&f, true).min(WeightBuffers::read_bytes(&f, false));
            let copies = ROTATION_BYTES.div_ceil(min_bytes);
            let mut variants = vec![control.variant(&rt, &f, copies)?];
            let selected_tiles = if exact_only && bits == 4 {
                &W4_TILES[6..7]
            } else if exact_only {
                &W4_TILES[..1]
            } else {
                tiles(bits)
            };
            for &tile in selected_tiles {
                variants.push(int8_variant(&rt, &f, tile, false, copies)?);
            }
            if bits == 4 {
                let w = exact::weights(&f);
                assert_eq!(w.weight_error(), 0.0);
                eprintln!("WERR,moe-exact_{n}x{k},0,0,0");
                for tile in exact::TILES {
                    variants.push(exact::variant(&rt, &f, tile, false, copies)?);
                }
            }
            if g64 {
                if bits == 4 {
                    for tile in exact::TILES {
                        variants.push(g64_variant(&rt, &f, tile, false, copies)?);
                    }
                } else {
                    variants.push(g64_variant(&rt, &f, W4_TILES[0], false, copies)?);
                    variants.push(dense_exact::variant(&rt, &f, false, copies)?);
                }
            }
            for v in &variants {
                print_memory(v, &f);
                eprintln!(
                    "ROT,{},{n},{k},{copies},{},5,7,{rounds}",
                    v.name,
                    copies * WeightBuffers::read_bytes(&f, v.split.is_some() || v.exact_scales)
                );
            }
            // M_err fixed at 128, both inputs, independent of the timed M.
            for (input, label) in ["normal", "outlier100"].into_iter().enumerate() {
                let mut x = na_exact_input(128, k);
                if input == 1 {
                    for row in x.chunks_exact_mut(k) {
                        for j in [3, k / 3, k - 5] {
                            row[j] *= 100.0;
                        }
                    }
                }
                let (reference, norms) = cpu::reference_f64_gemm(&x, &f.dense, 128, n, k)?;
                let scratch = Scratch::new(&rt.device, &x, 128, n, k);
                for v in &mut variants {
                    control::reset_output(&rt, &scratch.out)?;
                    rt.once(|enc| v.encode(enc, &rt, &scratch, [128, n, k], 0))?;
                    let got = control::written_output(&scratch.out, 128 * n, &v.name)?;
                    let raw = na_exact_error(&got, &reference);
                    v.errors[input] = normalized_error(&got, &reference, &norms)?;
                    eprintln!(
                        "ERR,u{bits},{},{label},128,{n},{k},{:.9e},{:.9e},{:.9e},{:.9e}",
                        v.name, raw.0, raw.1, v.errors[input].0, v.errors[input].1
                    );
                }
            }
            for &m in rows {
                eprintln!("TIME,{:.3}", start.elapsed().as_secs_f64());
                eprintln!("CELL,u{bits},{m},{n},{k}");
                let scratch = Scratch::new(&rt.device, &na_exact_input(m, k), m, n, k);
                for v in &mut variants {
                    v.times.clear();
                    // Warm every weight allocation and compile every pipeline
                    // before the randomized paired rounds, without recording it.
                    control::reset_output(&rt, &scratch.out)?;
                    rt.once(|enc| {
                        v.prepare(enc, &rt, &scratch, [m, n, k]);
                        for copy in 0..copies {
                            if gemm_only {
                                v.encode_gemm(enc, &rt, &scratch, [m, n, k], copy);
                            } else {
                                v.encode(enc, &rt, &scratch, [m, n, k], copy);
                            }
                        }
                    })?;
                    control::written_output(&scratch.out, m * n, &v.name)?;
                }
                let mut order: Vec<_> = (0..variants.len()).collect();
                for round in 0..rounds {
                    shuffle(&mut order, &mut seed);
                    for &index in &order {
                        let ms = measure(&rt, &variants[index], &scratch, [m, n, k], gemm_only)?;
                        if !ms.is_finite() || ms <= 0.0 {
                            return Err("invalid S1 timing".into());
                        }
                        variants[index].times.push(ms);
                        eprintln!(
                            "ROUND,u{bits},{},{m},{n},{k},{round},{ms:.9}",
                            variants[index].name
                        );
                    }
                }
                for v in &variants {
                    let ratios: Vec<_> = variants[0]
                        .times
                        .iter()
                        .zip(&v.times)
                        .map(|(b, x)| b / x)
                        .collect();
                    let ms = percentile(&v.times, 0.5);
                    let tflops = 2.0 * (m * n * k) as f64 / ms / 1e9;
                    for (input, label) in ["normal", "outlier100"].into_iter().enumerate() {
                        eprintln!("S1,u{bits},{}:{label},{m},{n},{k},{ms:.9},{tflops:.6},{:.6},{:.6},{:.6},{:.9e},{:.9e}", v.name, percentile(&ratios, 0.1), percentile(&ratios, 0.5), percentile(&ratios, 0.9), v.errors[input].0, v.errors[input].1);
                    }
                }
            }
        }
    }
    Ok(())
}

// Real-weight reading is deliberately range-based: never read a whole stacked
// expert tensor or shard merely to inspect expert zero. Reuse loader header and
// safetensor range/dtype checks, keeping companion tensors in separate shards.
struct ModelTensor {
    shape: Vec<usize>,
    dtype: safetensors::Dtype,
    data: Vec<u8>,
}

fn trunk_layer_projection(stem: &str) -> Option<&str> {
    let (layer, projection) = stem
        .strip_prefix("language_model.model.layers.")?
        .split_once('.')?;
    layer.parse::<usize>().ok()?;
    Some(projection)
}

/// Checkpoint-u8 weights actually passed to row-prefill GEMMs. See flash_next's
/// session/prefill.rs, attention.rs and hc.rs, not the CPU reference's linear
/// calls: qwen4_exp/forward.rs dequantizes weights for a different execution path.
fn prefill_u8_pattern(stem: &str, group_size: u64, words: usize) -> Option<String> {
    let projection = trunk_layer_projection(stem)?;
    if !crate::qwen_loader::qwen4_exp::prefill_int8_dense_projection(
        projection,
        group_size as usize,
        words,
    ) {
        return None;
    }
    Some(format!("language_model.model.layers.*.{projection}.weight"))
}

fn quantization_field(quant: &serde_json::Value, stem: &str, field: &str) -> TestResult<u64> {
    quant
        .get(stem)
        .and_then(|q| q.get(field))
        .or_else(|| quant.get(field))
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("missing quantization {field} for {stem}").into())
}

/// Default FlashNextWeights::load payloads, including its CPU keepalive copies.
/// Affine sources are dropped after upload; small dense sources kept by address
/// have one CPU and one Metal f32 copy. This counts bytes, not allocator/RSS
/// overhead, KV/state, scratch, or transient loading buffers.
fn default_resident_tensor_bytes(
    name: &str,
    tensor: &crate::qwen_loader::ShardTensorEntry,
    quant: &serde_json::Value,
    mtp: bool,
) -> TestResult<u64> {
    let loaded = trunk_layer_projection(name).is_some()
        || name.starts_with("language_model.model.hyper_connection_mixer.")
        || name.starts_with("language_model.lm_head.")
        || (mtp && name.starts_with("mtp."));
    if !loaded || name.contains(".ple_embedding.") {
        // Neither the embedding table nor vision is loaded by FlashNextWeights;
        // n-gram tables are read by row and their hash metadata is not a weight.
        return Ok(0);
    }
    let stem = [".weight", ".scales", ".biases"]
        .into_iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .unwrap_or(name);
    let keep_cpu = [
        ".mlp.gate",
        ".mlp.shared_expert_gate",
        ".linear_attn.in_proj_a",
        ".linear_attn.in_proj_b",
        ".linear_attn.conv1d",
        ".linear_attn.A_log",
        ".linear_attn.dt_bias",
        ".linear_attn.norm",
    ]
    .into_iter()
    .any(|suffix| stem.ends_with(suffix));
    let expanded = keep_cpu || stem.ends_with(".block_inject_weight");
    let metadata = name.ends_with(".scales") || name.ends_with(".biases");
    let payload = tensor.payload_len(name)? as u64;
    if metadata {
        // Affine metadata of an expanded projection is only a loading input.
        return Ok(if expanded { 0 } else { payload });
    }
    if tensor.dtype == safetensors::Dtype::U32 && !expanded {
        return Ok(payload);
    }
    let elements = if tensor.dtype == safetensors::Dtype::U32 {
        let bits = quantization_field(quant, stem, "bits")?;
        payload
            .checked_mul(8)
            .and_then(|bits_len| bits_len.checked_div(bits))
            .ok_or("expanded weight size overflow or zero bits")?
    } else {
        tensor.shape.iter().try_fold(1_u64, |n, &dim| {
            n.checked_mul(dim as u64)
                .ok_or("dense weight size overflow")
        })?
    };
    elements
        .checked_mul(if keep_cpu { 8 } else { 4 })
        .ok_or_else(|| "resident f32 weight size overflow".into())
}

#[test]
fn na_int8_prefill_memory_scope() -> TestResult {
    let prefix = "language_model.model.layers.0.";
    for projection in [
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "mlp.gate",
        "mlp.shared_expert_gate",
        "attn_hyper_connection.input_mix_weight_up",
    ] {
        assert_eq!(
            prefill_u8_pattern(&format!("{prefix}{projection}"), 64, 16),
            Some(format!("language_model.model.layers.*.{projection}.weight")),
        );
    }
    let down = format!("{prefix}attn_hyper_connection.input_mix_weight_down");
    assert!(prefill_u8_pattern(&down, 64, 32).is_none());
    assert!(prefill_u8_pattern(&down, 128, 32).is_some());
    for stem in [
        "language_model.model.embed_tokens".to_owned(),
        "language_model.model.hyper_connection_mixer.input_mix_weight_up".to_owned(),
        "language_model.lm_head".to_owned(),
        "mtp.layers.0.self_attn.q_proj".to_owned(),
        format!("{prefix}ple.key_proj"),
        format!("{prefix}mlp.switch_mlp.gate_proj"),
        format!("{prefix}attn_hyper_connection.block_inject_weight"),
    ] {
        assert!(prefill_u8_pattern(&stem, 64, 16).is_none(), "{stem}");
    }
    let tensor = crate::qwen_loader::ShardTensorEntry {
        dtype: safetensors::Dtype::U32,
        shape: vec![64, 16],
        data_offsets: [0, 4096],
    };
    let quant = serde_json::json!({"bits": 8, "group_size": 64});
    let bytes = |name: &str, mtp| default_resident_tensor_bytes(name, &tensor, &quant, mtp);
    assert_eq!(bytes("language_model.model.embed_tokens.weight", true)?, 0);
    assert_eq!(
        bytes(
            &format!("{prefix}ple.ple_embedding.ngram_embedding.shards.0.weight"),
            true
        )?,
        0
    );
    assert_eq!(
        bytes(&format!("{prefix}linear_attn.in_proj_qkv.weight"), true)?,
        4096
    );
    assert_eq!(bytes(&format!("{prefix}mlp.gate.weight"), true)?, 32768);
    assert_eq!(
        bytes(
            &format!("{prefix}attn_hyper_connection.block_inject_weight.weight"),
            true
        )?,
        16384
    );
    assert_eq!(bytes("mtp.fc_hidden.weight", false)?, 0);
    assert_eq!(bytes("mtp.fc_hidden.weight", true)?, 4096);
    let metadata = crate::qwen_loader::ShardTensorEntry {
        dtype: safetensors::Dtype::BF16,
        shape: vec![64, 1],
        data_offsets: [0, 128],
    };
    for (suffix, expected) in [
        ("linear_attn.in_proj_qkv.scales", 128),
        ("mlp.gate.scales", 0),
        ("attn_hyper_connection.hc_norm.weight", 256),
        ("linear_attn.norm.weight", 512),
    ] {
        assert_eq!(
            default_resident_tensor_bytes(&format!("{prefix}{suffix}"), &metadata, &quant, true)?,
            expected
        );
    }
    Ok(())
}

/// Header-only W8A8 inventory for the default row-prefill path. Report each
/// included name pattern and the default loader's resident weight denominator.
/// The optional measured footprint remains separate from this payload count.
fn model_memory_report(root: &Path, index: &serde_json::Value) -> TestResult {
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
    let quant = config
        .get("quantization")
        .or_else(|| config.get("quantization_config"))
        .ok_or("missing model quantization config")?;
    let model = crate::qwen_loader::qwen4_exp::Qwen4ExpConfig::from_json(&config)?;
    let entries = index["weight_map"]
        .as_object()
        .ok_or("missing weight_map")?;
    let mut headers = std::collections::BTreeMap::new();
    for shard in entries.values() {
        let name = shard.as_str().ok_or("non-string shard name")?;
        if !headers.contains_key(name) {
            headers.insert(
                name.to_owned(),
                crate::qwen_loader::read_shard_header(&root.join(name))?,
            );
        }
    }
    // The converted format keeps MTP in an unindexed sidecar; MLX indexes it.
    // Include it in the denominator when the default loader loads that head.
    let mut entries = entries.clone();
    if model.mtp_layers == 1 && !entries.keys().any(|name| name.starts_with("mtp.")) {
        let shard = "mtp.safetensors";
        let header = crate::qwen_loader::read_shard_header(&root.join(shard))?;
        for name in header.tensors.keys() {
            entries.insert(name.clone(), serde_json::Value::String(shard.into()));
        }
        headers.insert(shard.into(), header);
    }
    let (mut resident_bytes, mut extra_bytes) = (0_u64, 0_u64);
    let mut patterns = std::collections::BTreeMap::<String, u64>::new();
    let mut moe_patterns = std::collections::BTreeMap::<String, u64>::new();
    for (name, shard) in &entries {
        let header = headers
            .get(shard.as_str().ok_or("non-string shard name")?)
            .ok_or("missing cached header")?;
        let tensor = header
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing indexed tensor {name}"))?;
        resident_bytes = resident_bytes
            .checked_add(default_resident_tensor_bytes(
                name,
                tensor,
                quant,
                model.mtp_layers == 1,
            )?)
            .ok_or("resident weight total overflow")?;
        let Some(stem) = name.strip_suffix(".weight") else {
            continue;
        };
        if trunk_layer_projection(stem).is_none() || tensor.dtype != safetensors::Dtype::U32 {
            continue;
        }
        if let [experts, n, words] = tensor.shape.as_slice() {
            if quantization_field(quant, stem, "bits")? == 4
                && quantization_field(quant, stem, "group_size")? == 64
            {
                if let Some(projection) =
                    trunk_layer_projection(stem).filter(|p| p.starts_with("mlp.switch_mlp."))
                {
                    let bytes = experts
                        .checked_mul(*n)
                        .and_then(|v| v.checked_mul(words / 8 + 4))
                        .ok_or("W4A8 metadata overflow")?;
                    *moe_patterns
                        .entry(format!("language_model.model.layers.*.{projection}.weight"))
                        .or_default() += bytes as u64;
                }
            }
        }
        if quantization_field(quant, stem, "bits")? != 8 {
            continue;
        }
        let gs = quantization_field(quant, stem, "group_size")?;
        // Rank-three routed experts are not dense prefill GEMMs.
        let [n, words] = tensor.shape.as_slice() else {
            continue;
        };
        let Some(pattern) = prefill_u8_pattern(stem, gs, *words) else {
            continue;
        };
        let k = words.checked_mul(4).ok_or("u8 width overflow")?;
        // W8A8 supports GS64/128 and masks ragged N, including the scalar
        // shared gate and small DeltaNet a/b matrices (dense f32 by default).
        // No runtime flags are read for this inventory.
        if *n == 0
            || k == 0
            || !k.is_multiple_of(64)
            || !matches!(gs, 64 | 128)
            || !(k as u64).is_multiple_of(gs)
        {
            continue;
        }
        let bytes = n
            .checked_mul(k.checked_add(4).ok_or("u8 channel overflow")?)
            .ok_or("u8 copy size overflow")?;
        extra_bytes = extra_bytes
            .checked_add(bytes as u64)
            .ok_or("u8 total overflow")?;
        let subtotal = patterns.entry(pattern).or_default();
        *subtotal = subtotal
            .checked_add(bytes as u64)
            .ok_or("u8 pattern overflow")?;
    }
    // weights.rs also creates one f32 RoPE frequency table per full-attention
    // layer and, for the converted E4M3 n-grams, a 256-entry f32 lookup table.
    let full_layers = model
        .layer_kinds
        .iter()
        .filter(|kind| **kind == crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind::Full)
        .count()
        + model.mtp_layers;
    let rope_bytes = (full_layers as u64)
        .checked_mul((model.rotary_dim / 2) as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or("RoPE weight size overflow")?;
    let mlx = matches!(
        config["model_type"].as_str(),
        Some("qwen4_moe" | "qwen4_moe_text")
    );
    resident_bytes = resident_bytes
        .checked_add(rope_bytes)
        .and_then(|n| n.checked_add(if mlx { 0 } else { 256 * 4 }))
        .ok_or("resident weight total overflow")?;
    if patterns.is_empty() || resident_bytes == 0 {
        return Err("empty prefill u8 inventory or resident model".into());
    }
    let moe_total: u64 = moe_patterns.values().sum();
    for (pattern, bytes) in moe_patterns {
        eprintln!("MEM_MODEL_MOE,{pattern},{bytes}");
    }
    eprintln!("MEM_MODEL_MOE,total,{moe_total}");
    for (pattern, bytes) in patterns {
        eprintln!("MEM_MODEL,{pattern},{bytes}");
    }
    eprintln!("MEM_MODEL,total,{extra_bytes}");
    eprintln!("MEM_MODEL,default_resident_weight_bytes,{resident_bytes}");
    eprintln!(
        "MEM_MODEL_SCOPE,mtp.*,no trunk-prefill GEMM; resident weights count when configured"
    );
    eprintln!("MEM_MODEL_SCOPE,HC,up uses GEMM; u8 GS64 down uses split-K QMV; injection uses a dedicated kernel; final mixer is not run in row prefill");
    eprintln!(
        "MEM_MODEL_ESTIMATE,u8,{extra_bytes},{resident_bytes},{:.6}",
        100.0 * extra_bytes as f64 / resident_bytes as f64
    );
    match crate::runtime_flags::qwen4_int8::test_env("SARAGOSSA_INT8_DEFAULT_WEIGHT_BYTES") {
        Ok(raw) => {
            let measured = raw.parse::<u64>()?;
            if measured == 0 { return Err("SARAGOSSA_INT8_DEFAULT_WEIGHT_BYTES must be positive".into()); }
            eprintln!("MEM_MODEL_PROCESS,u8,{extra_bytes},{measured},{:.6}", 100.0 * extra_bytes as f64 / measured as f64);
        }
        Err(std::env::VarError::NotPresent) => eprintln!("MEM_MODEL_PROCESS,unmeasured,supply SARAGOSSA_INT8_DEFAULT_WEIGHT_BYTES from the default process to evaluate the 8-percent amended gate"),
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

fn read_model_tensor(
    root: &Path,
    index: &serde_json::Value,
    name: &str,
    expert0: bool,
) -> TestResult<ModelTensor> {
    let shard_name = index["weight_map"][name]
        .as_str()
        .ok_or_else(|| format!("missing index entry {name}"))?;
    let path = root.join(shard_name);
    let header = crate::qwen_loader::read_shard_header(&path)?;
    let entry = header
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let full_len = entry.payload_len(name)?;
    let mut shape = entry.shape.clone();
    let len = if expert0 {
        if shape.len() != 3 || shape[0] == 0 {
            return Err(format!("{name}: expected stacked [E,N,K], got {shape:?}").into());
        }
        let count = shape.remove(0);
        full_len / count
    } else {
        if shape.len() != 2 {
            return Err(format!("{name}: expected matrix, got {shape:?}").into());
        }
        full_len
    };
    let offset = header
        .data_start
        .checked_add(entry.data_offsets[0] as u64)
        .ok_or("tensor offset overflow")?;
    let mut file = std::fs::File::open(&header.path)?;
    crate::safetensor::check_file_range(&file, offset, full_len, name)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut data = vec![0; len];
    file.read_exact(&mut data)?;
    Ok(ModelTensor {
        shape,
        dtype: entry.dtype,
        data,
    })
}

#[test]
#[ignore = "S1 real model conversion error, CPU only but heavy; run under gpulock"]
fn na_int8_real_weight_error() -> TestResult {
    let Some(root) = crate::runtime_flags::qwen4_int8::test_env_os("SARAGOSSA_INT8_MODEL_DIR")
        .map(PathBuf::from)
    else {
        eprintln!("SKIP,na_int8_real_weight_error,SARAGOSSA_INT8_MODEL_DIR is unset");
        return Ok(());
    };
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("model.safetensors.index.json"))?)?;
    let map = index["weight_map"]
        .as_object()
        .ok_or("missing weight_map")?;
    model_memory_report(&root, &index)?;
    // Use full trunk names: suffix matching also selects mtp.layers.0.
    // Inspect all three expert-zero projections in both routed layers, plus
    // the two fixed dense u8 projections.
    let mut requests = Vec::new();
    for layer in [0, 39] {
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            requests.push((
                format!("language_model.model.layers.{layer}.mlp.switch_mlp.{projection}.weight"),
                4,
                true,
            ));
        }
    }
    requests.push((
        "language_model.model.layers.0.linear_attn.in_proj_qkv.weight".into(),
        8,
        false,
    ));
    requests.push((
        "language_model.model.layers.3.self_attn.q_proj.weight".into(),
        8,
        false,
    ));
    for (name, bits, expert) in requests {
        if !map.contains_key(&name) {
            return Err(format!("missing index entry {name}").into());
        }
        let stem = name
            .strip_suffix(".weight")
            .ok_or("weight suffix missing")?;
        let weight = read_model_tensor(&root, &index, &name, expert)?;
        let scales = read_model_tensor(&root, &index, &format!("{stem}.scales"), expert)?;
        let biases = read_model_tensor(&root, &index, &format!("{stem}.biases"), expert)?;
        if weight.dtype != safetensors::Dtype::U32 {
            return Err(format!("{name}: expected U32 codes").into());
        }
        let (n, k) = (
            weight.shape[0],
            weight.shape[1]
                .checked_mul(32 / bits)
                .ok_or("width overflow")?,
        );
        if scales.shape != biases.shape
            || scales.shape[0] != n
            || scales.shape[1] == 0
            || !k.is_multiple_of(scales.shape[1])
        {
            return Err(format!("{name}: invalid affine metadata shapes").into());
        }
        let gs = k / scales.shape[1];
        if (bits == 4 && gs != 64) || (bits == 8 && !matches!(gs, 64 | 128)) {
            return Err(format!("{name}: unexpected group size {gs}").into());
        }
        let packed: Vec<u32> = weight
            .data
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let ss = crate::safetensor::bytes_to_dense_f32(&scales.data, scales.dtype, "scales")?;
        let bb = crate::safetensor::bytes_to_dense_f32(&biases.data, biases.dtype, "biases")?;
        eprintln!(
            "SCALES,{name},{},{},{}",
            ss.iter().filter(|&&s| s < 0.0).count(),
            ss.iter().filter(|&&s| s == 0.0).count(),
            ss.len()
        );
        let original_biases: Vec<u16> = biases
            .data
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let converted = if bits == 4 {
            if scales.dtype != safetensors::Dtype::BF16 || biases.dtype != safetensors::Dtype::BF16
            {
                return Err("W4A8 expects original BF16 metadata".into());
            }
            let s: Vec<u16> = scales
                .data
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            let b: Vec<u16> = biases
                .data
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            Converted::U4(cpu::convert_u4_gs64_to_w4a8(&packed, &s, &b, n, k)?)
        } else {
            Converted::U8(cpu::convert_u8_to_w8a8(&packed, &ss, &bb, n, k, gs)?)
        };
        let (ma, mr, rms) = weight_error(
            n,
            k,
            |r, j| {
                f64::from(ss[r * (k / gs) + j / gs])
                    * f64::from(cpu::code(&packed, r * k + j, bits))
                    + f64::from(bb[r * (k / gs) + j / gs])
            },
            |r, j| match &converted {
                Converted::U4(w) => w.represented(&original_biases, r, j),
                Converted::U8(w) => w.represented(r, j),
            },
        );
        eprintln!(
            "WERR,{name}{},{ma:.9e},{mr:.9e},{rms:.9e}",
            if expert { "[expert=0]" } else { "" }
        );
    }
    Ok(())
}

#[test]
#[ignore = "Metal 64-bit row offset regression; GPU/CPU lock required"]
fn na_int8_row_offsets_cross_u32_boundary() -> TestResult {
    let rt = Runtime::new()?;
    let library = pipelines::compile_library(
        &rt.device,
        &format!(
            "{}{}\n{}",
            flags::nax_source_prelude(),
            include_str!("../na_int8.metal"),
            r#"
            kernel void int8_row_offset_probe(device ulong* out [[buffer(0)]],
                uint i [[thread_position_in_grid]]) {
              if (i < 3u) { out[i] = na_int8_row_offset(524287u + i, 8192u) + 8191ul; }
            }
        "#
        ),
        false,
        "int8 row offset probe",
    )?;
    let pipeline = pipelines::pipeline(&library, &rt.device, "int8_row_offset_probe")?;
    let output = na_exact_shared(&rt.device, &[0_u64; 3]);
    rt.once(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(&output), 0);
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(3, 1, 1));
    })?;
    assert_eq!(
        read_shared::<u64>(&output, 3)?,
        [4_294_967_295, 4_294_975_487, 4_294_983_679]
    );
    Ok(())
}
