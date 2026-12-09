# Voice isolation and cleanup

This document covers three models evaluated in November 2026:

| Model | Role | State in saragossa |
|---|---|---|
| DeepFilterNet3 | real-time denoising, 48 kHz | ported to Rust (CPU), PyTorch oracle, CLI `saragossa enhance`, `POST /v1/audio/enhance` |
| MossFormer2_SS_16K | two-speaker separation, 16 kHz | specification and measurements on the PyTorch reference (CPU and MPS); not ported yet |
| NVIDIA-NemotronLabs-RE-USE | universal restoration, offline | specification and cost estimate; not ported |

The measurements were taken on an M5 Max loaded by other work (average
load 35 to 55): the medians are reliable, the tails (p99) are
pessimistic.

## Licenses

- **DeepFilterNet3**: `Rikorose/DeepFilterNet` code and weights, dual license
  MIT or Apache-2.0 at your option. The Rust port in `src/denoise/` follows
  `libDF/src/lib.rs` and `df/deepfilternet3.py`. Redistributing the weights
  requires attaching one of the two licenses and the copyright notice
  ("Copyright (c) 2021 Hendrik Schröter").
- **MossFormer2_SS_16K**: `alibabasglab/MossFormer2_SS_16K` weights and
  ClearerVoice-Studio code under Apache-2.0. A redistribution must keep the
  license and flag the changes. The model also depends on
  `rotary-embedding-torch` (MIT) for the rotary positions.
- **RE-USE**: `nvidia/NVIDIA-NemotronLabs-RE-USE` under OpenMDW-1.1, commercial
  use allowed. Keep the license and the original notices on
  redistribution; the license terminates if an infringement action is brought
  against the model. Do not confuse with `nvidia/RE-USE` and `nvidia/Real-time_RE-USE`
  (NSCLv1, non-commercial).

## DeepFilterNet3

### Specification

All parameters come from `config.ini` of the official checkpoint
(`model_120.ckpt.best`, 2 167 954 floating-point parameters).

**Signal and STFT** (`libDF`):

- 48 kHz mono, FFT and window of 960 samples (20 ms), hop of 480 (10 ms);
- Vorbis window `w[n] = sin(π/2 · sin²(π(n + ½)/960))`, whose sum of
  squares is 1 at 50 % overlap;
- "real-time" STFT: frame `t` concatenates the 480 samples of the previous
  hop and those of hop `t`, with no centering. Analysis multiplies by
  `2H/N² = 1/960`; synthesis is an unnormalized iFFT, windowed then
  summed by overlap-add;
- 481 bins.

**Input features**, with `α = round(exp(−H/sr/τ), 3) = 0.99` (τ = 1 s):

- 32 ERB bands (widths `libDF::erb_fb`, at least two bins per band,
  checked against the checkpoint's `erb_fb` bank). For each band:
  mean power, `10·log10(p + 1e-10)`, then normalization by exponential
  mean `s ← α·s + (1 − α)·x`, `(x − s)/40`, initial state
  `linspace(−60, −90)`;
- first 96 complex bins, normalized by `x / sqrt(s)` with
  `s ← α·s + (1 − α)·|x|`, initial state `linspace(0.001, 0.0001)`.

**Network** (activations `[channel][frequency]` per frame, all
convolutions causal in time, BatchNorm folded in evaluation, `eps = 1e-5`):

| Block | Detail |
|---|---|
| `pad_feat` | the features enter two frames ahead: network step τ reads `feat[τ + 2]` |
| `erb_conv0` | 3×3 conv (time × frequency), 1 → 64, BN, ReLU |
| `erb_conv1..3` | depthwise 1×3 conv (frequency stride 2, 2, 1) + 1×1, BN, ReLU: 32 → 16 → 8 → 8 bins |
| `df_conv0` | 3×3 conv in 2 groups, 2 → 64 + 1×1, BN, ReLU, on 96 bins |
| `df_conv1` | depthwise 1×3 stride 2 + 1×1: 96 → 48 bins |
| `df_fc_emb` | grouped linear (32 groups) 3 072 → 512, ReLU, added to flattened `e3` `[F][C]` |
| `enc.emb_gru` | grouped linear 512 → 256 (16 groups, ReLU), GRU 256, linear 256 → 512 (ReLU) |
| `lsnr_fc` | `sigmoid(W·emb) · 50 − 15` (local SNR, not used for the output) |
| `erb_dec` | 2-layer GRU (same envelope), then U-Net: `convt3(conv3p(e3) + emb)`, `convt2(conv2p(e2) + ·)`, `convt1(conv1p(e1) + ·)`, `conv0_out(conv0p(e0) + ·)`; `convt1/2` are depthwise 1×3 stride 2 transposed convolutions (padding 1, output_padding 1) + 1×1; `conv0_out` ends with a sigmoid |
| mask | 32 ERB gains expanded to 481 bins by the 0/1 matrix `erb_inv_fb` |
| `df_dec` | grouped linear 512 → 256 (8 groups, ReLU), 2-layer GRU, plus `df_skip` (512 → 256); `tanh(df_out)` gives 96 × 10 values, to which `df_convp` is added (5×1 conv in 2 groups on `c0`, + 1×1, BN, ReLU) |
| deep filtering | for the first 96 bins: `Y[τ, f] = Σₙ X[τ − 2 + n, f] · C[n, τ, f]`, n = 0..4, complex product without conjugation |
| output | bins 96 to 480: `X[τ, f] · gain[f]`; bins 0 to 95: deep filter output |

The post-filter (`mask_pf`) is disabled in this configuration.

**Algorithmic latency.** An input hop `t` produces output frame
`τ = t − 2`, whose overlap-add yields the samples of hop `τ − 1`. The
input → output delay is therefore `N − H + 2H = 1 440` samples, that is **30 ms**,
plus the wait for the full hop (up to 10 ms): 40 ms in total, as stated
by the paper. Compute time adds to these 40 ms.

### Implementation

`src/denoise/`:

- `dsp.rs`: window, ERB widths, incremental STFT and iSTFT (rustfft),
  normalizations;
- `layers.rs`: per-frame causal 2D conv (grouped, frequency stride,
  transposed), grouped linear, PyTorch GRU, folded BatchNorm;
- `network.rs`: DFN3 graph;
- `mod.rs`: `DeepFilterNet3::load`, `enhance` (offline, no delay,
  equivalent of `df.enhance(pad=True)`) and `DfStream::process_hop` (real time,
  one 10 ms hop at a time);
- `stream.rs`: `DenoiseStream::new(&model)`, `push(&[f32])`, `finish()`;
- `wav.rs` and `resample.rs`: incremental WAV and polyphase filter.

The loader checks the shape of each weight, rejects an unknown tensor and
checks that the checkpoint's ERB bank matches the libDF widths.

Weight conversion (`weights_only=True` read, no checkpoint code
is executed):

```bash
python3 -I -B tools/voice/convert_dfn3.py \
  DeepFilterNet3/checkpoints/model_120.ckpt.best dfn3.safetensors
saragossa enhance --model dfn3.safetensors --input bruit.wav --output propre.wav
```

### Low-latency variant (DeepFilterNet3_ll, opt-in)

The same port loads `DeepFilterNet3_ll` (`Rikorose/DeepFilterNet`, MIT/Apache),
selected by the weights file: with no lookahead (`conv_lookahead` and
`df_lookahead` at 0), the delay drops from 30 to 10 ms (`DfStream::delay_samples`,
plus the hop while filling, so 20 ms instead of 40). The network is wider:
512 GRU instead of 256, three layers for the DF GRU, temporal kernel 2 on the
inner convolutions, 16 groups for `df_fc_emb`, i.e.
9.7 M parameters against 2.1 M. Only the single-core CPU path is ported:
`SARAGOSSA_DENOISE_GPU` returns an error and multi-core falls back to one
core. Standard DFN3 stays bit-identical (`cmp` on `long.wav`, 1 and
8 cores).

Only the ONNX export is published. `tools/voice/convert_dfn3_onnx.py` reads its
weights without running the graph (BatchNorm already folded, GRU put back in
PyTorch order) and stores `config.ini` in the safetensors metadata. Applied to
the standard DFN3 ONNX export, it gives back bit for bit the weights of the
PyTorch checkpoint (folded BatchNorm included).

```bash
python3 -I -B tools/voice/convert_dfn3_onnx.py DeepFilterNet3_ll_onnx/tmp/export dfn3_ll.safetensors
saragossa enhance --model dfn3_ll.safetensors --input bruit.wav --output propre.wav
```

onnxruntime oracle (`tools/voice/dfn3_onnx_ref.py`, ignored test
`denoise::tests::dfn3_ll_matches_onnxruntime`), on the features of the standard
golden, tolerances frozen before the first run (mask and coefficients
≤ 1e-3): mask 7.8e-7, coefficients 2.5e-6, LSNR 2.6e-5 dB. The script
reproduces the standard PyTorch golden to within 9e-7 from the standard ONNX export.

Quality, same 100 pairs as § Quality (mean SI-SDR):

| Input SNR | DFN3 | DFN3_ll | Gap |
|---|---|---|---|
| 0 dB | 10.63 dB | 10.17 dB | −0.46 dB |
| 5 dB | 13.36 dB | 13.03 dB | −0.33 dB |

The cost per hop has not yet been measured on a quiet machine; the network does
about 4.5 times more MACs in the GRUs.

### Continuous denoising

The input is averaged to mono then resampled to 48 kHz, with the same
polyphase FIR filter as the batch path. `DenoiseStream` keeps the GRU and
STFT states, the phase and the partial hop between calls. `push` returns the
available output; `finish` compensates the delay and returns exactly the end of
the signal. A second `finish` is empty; `push` after closing returns an error.
The DFN3 delay is 30 ms plus the buffering of one hop (up to 40 ms), to which
the FIR lookahead is added if the sample rate changes.

The five-minute limit is removed. Internal buffers do not depend on the
duration; the vector returned by `push` depends only on the chunk provided.
`enhance` remains a batch convenience that accumulates its output. The weights
are shared and each stream keeps its own state; no multi-core split
of a single stream is done.

The CLI reads 480 frames at a time and writes a mono float32 48 kHz WAV. `--input -`
and `--output -` use stdin/stdout. On a seekable output, it rewrites
the sizes at the end and switches to RF64/ds64 beyond 4 GiB. On a pipe,
the RIFF/data sizes are `0xffffffff` (unknown length, end at EOF).
The input accepts these streams, RIFF/RF64 files and 16/24/32-bit PCM or float32;
sample rates must stay between 8 and 192 kHz.

`saragossa serve --enhance-model dfn3.safetensors` exposes
`POST /v1/audio/enhance` in duplex:

- raw WAV body (`Content-Type: audio/wav`) or multipart with a `file` field;
  the other fields and the multipart headers are bounded together to 64 KiB;
- `Content-Length` framing with no duration cap, or `Transfer-Encoding: chunked`;
  their combination, duplicates and ambiguous encodings are rejected with 400;
- mono 16-bit PCM 48 kHz WAV response over chunked HTTP,
  with unknown WAV lengths. The first chunk contains the WAV header; the
  following ones contain the samples available, before the end of the upload;
- WAV header validated before loading the weights and before the 200: an invalid
  sample rate returns 400. An error after the 200 closes the connection without
  a terminal chunk, so that truncation is detectable;
- `SARAGOSSA_ENHANCE_IDLE_TIMEOUT_SECS`: maximum inactivity of each socket read
  or write, default 30 s;
- `SARAGOSSA_ENHANCE_MAX_STREAMS`: simultaneous streams, default 2; the next one
  receives 503 before the body is read. The reservation is released at the end or on error.

These settings are centralized in `runtime_flags.rs`. The global cap
`SARAGOSSA_SERVE_MAX_CONNECTIONS` also applies. Authentication and the
RAII reservation reuse the server facade. Like the STT sessions
([documentation](stt-streaming.md)), admission precedes the state change
and an error aborts the stream. The WAV validators are shared with STT.
The successive-request STT protocol does not allow duplex: DFN3 uses
connection-bound state, with no identifier and no eviction of an active stream.

There is no intermediate audio queue: each write must succeed before
the next read. Transport buffers are bounded (8 KiB per reader,
HTTP prefix of at most 1 KiB, multipart window of at most 74 bytes), the WAV
produces at most 480 samples per read and the FIR keeps only its
history. A duplex client must read the response while it sends; a
proxy must disable request and response buffering to preserve this
behavior. The other HTTP routes keep their existing framing.

```bash
curl --no-buffer -H 'Content-Type: audio/wav' \
  -H "Authorization: Bearer $SARAGOSSA_API_KEY" \
  -H 'Transfer-Encoding: chunked' --data-binary @bruit.wav \
  http://localhost:8080/v1/audio/enhance > propre.wav
```

The ordinary tests, with no downloaded weights, compare the synthetic model
bit for bit with the historical batch path (chunks of 1, 7, 480, 4 800 and
pseudo-random sizes), partial hops included. The FIR has its batch oracle.
A one-hour synthetic test uses the production adapter with a substituted
hop kernel: it checks the fixed buffer and the output debt,
without claiming to measure an hour of DFN3 inference. The TCP tests check
emission before the end of the upload, both HTTP framings, multipart, the 400,
the 503, backpressure and read/write inactivity.

### WebSocket

The `ws` feature (enabled by default, implying `serve` and `denoise`) exposes
`GET /v1/audio/enhance/ws?rate=16000&format=s16` on the same listener.
The RFC 6455 handshake requires HTTP/1.1, version 13 and a 16-byte key.
Binary messages carry little-endian mono PCM, `s16` or `f32`; the
response uses the same format at **48 kHz**. `rate` is mandatory (8–192 kHz).
Samples may cross message boundaries. NaNs, infinities
and truncated samples are rejected. Frames **and reassembled messages**
are limited to 16 KiB; exceeding it closes with 1009. Framing errors
close with 1002. Client masks, continuations, ping/pong and close are
checked; no compression extension is negotiated.

An **empty binary message** ends the input: the server flushes the FIR and DFN3,
returns the audio tail, an empty binary message, then close 1000. A client close
aborts processing and receives its echo; it does not replace the end of input.
Reading while sending is essential: the server writes before reading again,
with no audio queue. The stream limits (503 before upgrade), inactivity
timeouts and reservations are shared with the chunked path.

The browser does not allow adding `Authorization` to the WebSocket handshake.
The server therefore also accepts `bearer.<key>` in the subprotocols, and
returns the chosen subprotocol (`saragossa` if offered, otherwise the value
`bearer.<key>`, which the browser requires). A non-loopback `Origin` (other than
`http(s)://127.0.0.1`, `localhost`, `[::1]`, any port) receives 403 before
the upgrade, with or without a key. Each frame must arrive in full before the
inactivity timeout, and more than 32 pings/pongs without audio close the session (1008).
A PCM error after the upgrade closes with 1007 or 1011. The key must be a valid
HTTP token (for example a hexadecimal string). Outside the local loopback, put
the listener behind a TLS proxy (`wss://`) that preserves the upgrade.

```js
// pcmChunks yields Uint8Array chunks of mono s16le PCM, <= 16 KiB.
const ws = new WebSocket(
  "ws://localhost:8080/v1/audio/enhance/ws?rate=16000&format=s16",
  ["saragossa", `bearer.${apiKey}`],
);
ws.binaryType = "arraybuffer";
ws.onmessage = ({data}) => {
  if (data.byteLength) consumePcm48k(new Uint8Array(data));
};
await new Promise((resolve, reject) => {
  ws.onopen = resolve;
  ws.onerror = reject;
});
for await (const chunk of pcmChunks) {
  while (ws.bufferedAmount > 16384) {
    if (ws.readyState !== WebSocket.OPEN) throw new Error("stream closed");
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  ws.send(chunk);
}
ws.send(new Uint8Array()); // flush the delay before close
```

### HTTP/2 h2c

`--features h2` enables the optional async dependencies (outside `default`).
The dedicated listener is explicitly enabled by
`SARAGOSSA_ENHANCE_H2_ADDR=127.0.0.1:8082`; the HTTP/1 listener stays available.
Startup fails if the address is not loopback (127.0.0.0/8 or `[::1]`),
cannot be bound or if no API key
is configured. The listener accepts **prior knowledge h2c**, with no HTTP/1
upgrade and no built-in TLS. For a browser, a TLS proxy with ALPN `h2` must
terminate HTTPS and forward to this listener.

```bash
SARAGOSSA_ENHANCE_H2_ADDR=127.0.0.1:8082 \
  saragossa serve --port 8080 --enhance-model dfn3.safetensors
curl --http2-prior-knowledge --no-buffer \
  -H "Authorization: Bearer $SARAGOSSA_API_KEY" \
  --data-binary @mono.s16le \
  'http://localhost:8082/v1/audio/enhance/h2?rate=16000&format=s16' > propre.s16le
```

The request is a `POST`, the body and the response are raw PCM as with WS,
with no WAV prefix; the output is at 48 kHz. END_STREAM ends the input and flushes
the delay. Admission shares `SARAGOSSA_ENHANCE_MAX_STREAMS` with the other
transports and answers 503 before consuming the body. The DATA size and the
per-stream window are 16 KiB, the connection window 32 KiB; a frame
above the negotiated maximum produces FRAME_SIZE_ERROR. The received capacity
is returned only after the output is emitted, and sending waits for WINDOW_UPDATE.
One CPU worker per admitted stream communicates over two channels of capacity one: the
I/O of the other streams continues during the DFN3 computation. Reads, writes,
handshake and capacity waits are bounded by the enhance timeout; an error
after the headers resets the stream, without touching other requests.

**[Fetch](https://fetch.spec.whatwg.org/#dom-request-duplex) limit.** HTTP/2 duplex is tested with a native client that receives
before END_STREAM. The browser Fetch API generally requires
`duplex: "half"` for a ReadableStream body and exposes the response only after
the end of the upload: HTTP/2 does not lift this restriction. To receive sound
during a continuous browser capture, use WS or WebTransport. A Fetch
example is therefore not proof of browser duplex.

### WebTransport / HTTP/3

The `webtransport` feature is opt-in and outside `default`. It uses
[web-transport-quinn](https://github.com/moq-dev/web-transport), an
HTTP/3 WebTransport implementation on Quinn, and Rustls/ring. The certificate
is generated with rcgen. These recent optional dependencies require
Rust **1.88 or higher**; the default features keep their scope.

```bash
SARAGOSSA_ENHANCE_WEBTRANSPORT_ADDR=127.0.0.1:4433 \
  saragossa serve --port 8080 --enhance-model dfn3.safetensors
```

The UDP listener accepts one session per QUIC connection on
`/v1/audio/enhance/wt?rate=16000&format=s16&token=…`. The API key is sent
only in the encrypted CONNECT request; the application does not log the
URL. Do not log this query in a proxy. The same DFN3 admission
returns HTTP **503 before acceptance** when the shared cap is reached.
The global connection limit applies before the QUIC handshake (QUIC
refusal at this stage, since no HTTP request exists yet).

Each session accepts one reliable bidirectional stream. Each application
message is `u32le length + PCM`, limited to **16 KiB**; no allocation
proportional to an unvalidated length. A zero prefix followed by FIN
ends the input. The server returns the PCM at 48 kHz, then a zero prefix and
FIN. Datagrams are not used. The QUIC windows are bounded
(16 KiB per stream, 64 KiB per connection and for sending), and each response
is written before the next one is read. Backpressure and timeouts are
shared with the HTTP/2 worker. An oversized message, a partial end or
inactivity closes the stream with an error, with no success marker.

The self-signed **ECDSA P-256** certificate lives 13 days plus a 60-second
margin at the start (so under 14 days), stays in memory and is
renewed every 12 days. No key file is written. The authenticated HTTP
endpoint `GET /v1/audio/enhance/certificate` exposes the URL, the expiry
and `serverCertificateHashes` (SHA-256 of the DER, array of 32 bytes), with
`Cache-Control: no-store`. Fetch this information before each connection.

```js
const metadata = await fetch("/v1/audio/enhance/certificate", {
  headers: {Authorization: `Bearer ${apiKey}`},
}).then(r => {
  if (!r.ok) throw new Error(`certificate: ${r.status}`);
  return r.json();
});
const url = new URL(metadata.url);
url.search = new URLSearchParams({rate: "16000", format: "s16", token: apiKey});
const wt = new WebTransport(url, {
  serverCertificateHashes: metadata.serverCertificateHashes.map(h => ({
    algorithm: h.algorithm, value: Uint8Array.from(h.value),
  })),
});
await wt.ready;
const {readable, writable} = await wt.createBidirectionalStream();
const writer = writable.getWriter();
function packet(bytes) {
  if (bytes.length > 16384) throw new Error("PCM chunk too large");
  const out = new Uint8Array(4 + bytes.length);
  new DataView(out.buffer).setUint32(0, bytes.length, true);
  out.set(bytes, 4);
  return out;
}
// QUIC reads may split a prefix or group several messages.
const receiver = (async () => {
  const reader = readable.getReader();
  let pending = new Uint8Array();
  let finished = false;
  for (;;) {
    const {value, done} = await reader.read();
    if (done) {
      if (!finished || pending.length) throw new Error("truncated response");
      return;
    }
    const joined = new Uint8Array(pending.length + value.length);
    joined.set(pending); joined.set(value, pending.length); pending = joined;
    while (pending.length >= 4) {
      if (finished) throw new Error("data after end");
      const n = new DataView(pending.buffer, pending.byteOffset).getUint32(0, true);
      if (n > 16384) throw new Error("response frame too large");
      if (pending.length < 4 + n) break;
      const pcm = pending.slice(4, 4 + n);
      pending = pending.slice(4 + n);
      if (n === 0) finished = true;
      else consumePcm48k(pcm);
    }
  }
})();
const sender = (async () => {
  for await (const pcm of pcmChunks) await writer.write(packet(pcm));
  await writer.write(packet(new Uint8Array()));
  await writer.close();
})();
try { await Promise.all([sender, receiver]); }
finally { wt.close(); }
```

The example requires a secure browser context and a WebTransport
implementation with certificate pinning. `consumePcm48k` and `pcmChunks`
are the application's capture/playback functions. The ordinary tests
use real QUIC connections and check the certificate,
bit-exact duplex against the batch path, the 503, the bounds and inactivity; they
are not a compatibility test of all browsers.

### Reproducing the transport measurements

The ignored tests `ws_abba_latency`, `h2_abba_latency` and
`webtransport_abba_latency` alternate six ABBA blocks against chunked on
loopback, after warm-up. Each trial contains 64 hops and checks `load1 < 2`
before and after; otherwise the measurement fails and no aggregated result is published.
They distinguish the first response (handshake/headers), the first PCM after
the four priming hops, then the round trips per hop (p50 and p99).
For HTTP/2, the first response is measured at the availability of the headers
through the API; for WebTransport it includes TLS/QUIC/CONNECT. The WS/h2/WT outputs
are f32 in this bench, against s16 for the existing chunked WAV endpoint.

```bash
CARGO_BUILD_JOBS=4 taskpolicy -b cargo test --release \
  --no-default-features --features ws,h2,webtransport \
  --bin saragossa abba_latency -- --ignored --nocapture --test-threads=1
```

`SARAGOSSA_ABBA_BLOCKS=<n>` changes the number of blocks (6 by default) and the output
gives p50, p95 and p99. To compare HTTP/1 SSE and WebSocket against a server
already running, `python3 -I tools/bench_transports.py {sse,ws} -n 30` measures the
first byte, the first event or PCM and the per-frame latency (p50, p95).

No latency result under load is presented as a valid measurement.
Fidelity comparisons use synthetic recurrent weights
shared with the historical oracle, and need neither a download nor a GPU.

### Oracle

`tools/voice/dfn3_ref.py` builds the reference: the official PyTorch classes
(`Encoder`, `ErbDecoder`, `DfDecoder`, `DfNet`, `Conv2dNormAct`,
`SqueezedGRU_S`, `GroupedLinearEinsum`, `DF`…) are extracted as is
by AST from the `Rikorose/DeepFilterNet` repo, and the state dict is loaded with
`strict=True`. Since the `libdf` package (Rust/PyO3 extension) is not installed,
its features and its STFT are rewritten in numpy from `lib.rs`.

Tolerances frozen before the first comparison (test
`denoise::tests::dfn3_matches_pytorch_reference`, ignored without
`SARAGOSSA_DFN3_DIR`): features ≤ 1e-4 absolute, mask ≤ 1e-3, audio
≥ 60 dB SNR and ≤ 1e-3 absolute. Rationale: everything is f32, only the
order of the sums changes (eight accumulators against BLAS) over products of
3 072 terms and five recurrent GRUs over 300 frames; the expected error is on the
order of 1e-5 relative, whereas a weight layout error gives
−20 dB at best.

Result on 3 s of FLEURS speech + pink noise and hum at 5 dB:

| Quantity | Max gap |
|---|---|
| features | 5.7e-7 |
| ERB mask | 1.5e-6 |
| output audio | 6.0e-8 (SNR 134.6 dB against the reference) |

### Latency per 10 ms frame

| Path | Cost per 10 ms hop (p50) | Real-time factor |
|---|---|---|
| CPU, one thread, Rust port (`dfn3_hop_latency`) | 624 µs (p99 4.5 ms under load 55) | 0.062 |
| CPU, whole file via `saragossa enhance` (100 clips) | ≈ 500 µs | 0.050 |
| GPU, empty command buffer (commit + wait) | 15 µs | — |
| GPU, probe with 35 dependent kernels of the same shape as DFN3 (`dfn3_gpu_hop_latency_probe`) | 306 µs wall, of which 138 µs GPU time | 0.031 |

On GPU, the cost is therefore not zero. Each hop requires about 35 dependent
kernels in a command buffer, then a wait: we pay about 0.3 ms
wall, half of the CPU path. The probe does not compute the model: it
reproduces its dependency graph and its MACs (3.55 M per hop) with naive
matrix-vector products. It gives an order of magnitude, not a validated port.
In both cases, the perceived latency remains dominated by the 40 ms
algorithmic latency (30 ms of delay plus the hop being filled).
A GPU port would gain about 0.3 ms out of 40, and would compete with the LLM
for the Metal queue: the CPU remains the right choice.

### Quality

Corpus: 50 FLEURS clips (25 en, 25 fr), resampled to 48 kHz and mixed
with a deterministic synthetic noise (pink noise plus modulated 100 Hz
hum), at 0 and 5 dB SNR (`tools/voice/mix_noise.py`). Denoising by the
Rust CLI. No PESQ or DNSMOS script is available locally: the measure
kept is SI-SDR against the clean signal.

| Input SNR | Noisy SI-SDR | Denoised SI-SDR | Mean gain | Min gain |
|---|---|---|---|---|
| 0 dB | −0.01 dB | 10.63 dB | +10.64 dB | +4.15 dB |
| 5 dB | 5.00 dB | 13.36 dB | +8.36 dB | −0.24 dB |

WER of Whisper large-v3-turbo (mlx, forced language, temperature 0) before and
after denoising, on the same 100 clips. The WER of each clip is capped at 100 %,
because two denoised outputs trigger repetition loops
(« je ne sais pas… » ×40), which would otherwise dominate the raw mean.

| SNR | Language | Clean | Noisy | DFN3 denoised |
|---|---|---|---|---|
| 0 dB | en | 5.1 % | 21.2 % | 25.9 % |
| 0 dB | fr | 4.5 % | 48.1 % | 69.7 % |
| 5 dB | en | 5.1 % | 8.8 % | 12.5 % |
| 5 dB | fr | 4.5 % | 25.2 % | 35.4 % |

**DFN3 degrades Whisper's WER on this noise**, even though it gains 8 to
10 dB of SI-SDR. The medians go the same way: 24 % → 44 % at 0 dB,
9 % → 18 % at 5 dB. This is consistent with what we know about robust ASR:
Whisper is trained on noisy audio, and the masking artifacts
(attenuated consonants, cut ERB bands) bother it more than stationary
noise. French suffers more. DFN3 is therefore for human listening
and video calls, **not as preprocessing for `transcriptions`**.

## MossFormer2_SS_16K

### Specification

Reference code: `clearvoice/models/mossformer2_ss/` from ClearerVoice-Studio,
checkpoint `last_best_checkpoint.pt` (55 736 034 parameters, 1 099 tensors,
loaded with `strict=True`).

- **Encoder**: 1D conv 1 → 512, kernel 16, stride 8, no bias, ReLU:
  2 000 frames per second at 16 kHz.
- **MaskNet**: global LayerNorm ("ln" over channels and time), 1×1 conv
  512 → 512, plus a scaled sinusoidal embedding.
- **24 layers**, each composed of:
  1. `FLASH_ShareA_FFConvM`: one-step shift on half of the channels,
     `to_hidden` (ScaleNorm, linear 512 → 2 048, SiLU, `ConvModule`:
     depthwise conv with kernel 17 and residual) split into `v` and `u` of
     1 024; `to_qk` 512 → 128, then four-head `OffsetScale` (quadratic q and k,
     linear q and k); RoPE on 32 dimensions; quadratic attention
     over groups of 256 frames `relu(q·k / 256)²`, plus global linear
     attention `(k·v)/n`; `(att_u · v) · sigmoid(att_v · u)`, then
     `to_out` 1 024 → 512 and residual;
  2. `Gated_FSMN_Block_Dilated`: 1×1 conv 512 → 256 + PReLU, CLayerNorm,
     gated FSMN (`to_u` and `to_v` of 256, FSMN memory dilated as a 2D conv
     with kernel 39 and dense connections), CLayerNorm, 1×1 conv 256 → 512 and
     residual.
- Final LayerNorm, PReLU, 1×1 conv 512 → 1 024 (two speakers), `tanh · sigmoid`
  gate, 1×1 conv 512 → 512 and ReLU: two masks.
- **Decoder**: 1D transposed conv 512 → 1, kernel 16, stride 8.
- Official decoding (`decode.py`): one pass if the audio fits in
  `one_time_decode_length`, otherwise 2 s windows with a 1.5 s step and no
  speaker realignment between windows. The outputs are renormalized
  to the input RMS.

The model is non-causal: global linear attention and normalization over the
whole sequence. The cost is about 3.3 M MACs per frame and per layer,
or about 160 GMAC per second of audio (0.3 TFLOP).

### Reference and measurements

`tools/voice/moss_ref.py` loads the official code as is, with two
substitutes: `rotary_embedding_torch` is the file from the
lucidrains/rotary-embedding-torch repo, and `torchinfo.summary` is a no-op
stub. Decoding is done in one pass (12 pairs of 5 to 12 s), followed by RMS
renormalization.

Separation SI-SDR (best permutation) on FLEURS pairs
overlapped at 0 dB. Run on CPU with PyTorch, in one pass:

| Pairs | Mean SI-SDRi | Note |
|---|---|---|
| 6 × en + fr | 20.99 dB (20.24 to 22.01) | |
| 3 × en + en | 6.49 dB (−1.02, 8.80, 11.70) | pair 8 fails (−1 dB): speakers probably close |
| 3 × fr + fr | 16.97 dB (13.35 to 19.12) | |

Compute time of the PyTorch reference: on CPU, RTF of 1.24 to 1.48; on
GPU (MPS, f32, one pass, pair 3 of 11.8 s), **0.94 s, that is 80 ms of GPU per
second of audio (RTF 0.080)**, with the same SI-SDRi (20.76 dB) as on CPU.

Whisper large-v3-turbo WER per voice (capped at 100 % per clip). The
references are the full FLEURS sentences, whereas the mix is truncated
to the shortest clip: the "clean" WER therefore serves as a floor (14 %).

| Pairs | Truncated clean voice | Mix | Separated voice |
|---|---|---|---|
| en + fr | 16.9 % | 35.1 % | 18.3 % |
| en + en | 15.4 % | 63.9 % | 39.1 % |
| fr + fr | 8.4 % | 61.8 % | 17.4 % |
| all | 14.4 % | 49.0 % | 23.2 % |

Apart from the en + en failure (pair 8), separation brings the WER back near the floor.

### saragossa port

Not done yet. The port requires on GPU: the global LayerNorm, the ScaleNorm,
the 1D depthwise convolutions (kernel 17) and the dense dilated 2D ones (kernel 39),
the quadratic attention in groups of 256 with `relu²`, the global linear
attention, the partial RoPE on 32 dimensions, PReLU and the 1D transposed conv.
The GEMMs (512 ↔ 2 048, 1 024 → 512) represent more than 80 % of the MACs and
can reuse the f32/bf16 matmuls of `metal_backend`. Estimate: 5 to
8 days, with a layer-by-layer oracle against `moss_ref.py`.

## RE-USE (NVIDIA-NemotronLabs-RE-USE)

### Specification

Local files read without being executed: `config.json`, `models/*.py`,
`inference.py`; `model.safetensors` contains 9 607 747 f32 parameters.

- **Fixed-window STFT (SFI)**: `n_fft = 320 · sr / 8 000`, hop of 40 · sr/8 000
  and centered Hann window, that is a 40 ms window and 5 ms hop at any
  sample rate (1 920 and 240 at 48 kHz, F = 961 bins). Magnitude compressed by
  `log1p`, and phase as input;
- **DenseEncoder**: 1×1 conv 2 → 64, InstanceNorm2d and PReLU, DenseBlock of
  4 3×3 convs dilated in time (1, 2, 4, 8), with dense connections from 64 to 256
  channels, then a 1×3 conv with stride (4, 2): 50 frames per second and about F/2 bins;
- **30 TFMambaBlock**: bidirectional Mamba along the time axis for each bin,
  then along the frequency axis for each frame. Each Mamba has `d_model = 64`,
  `expand = 4` (`d_inner = 256`), `d_state = 16`, `d_conv = 4` and
  `dt_rank = 4`; the two directions are concatenated, projected (128 → 64) and
  normalized (LayerNorm), with a residual;
- magnitude and phase **decoders**: DenseBlock, two `SPConvTranspose2d`
  (sub-pixel ×2 in frequency and ×4 in time), 1×1 conv; the phase comes out through
  `atan2`. Reconstruction by iSTFT.

### Estimated cost

Per token (one time-frequency cell after the encoder), a Mamba costs about
71 k MACs (`in_proj` 32 k, `x_proj` 9 k, scan 12 k, `out_proj` 16 k). A
TFMambaBlock runs four of them, about 0.3 M MACs, and the 30 blocks
about 9 M MACs per token.

| sr | Tokens/s (50 frames × F/2) | Mamba | DenseBlocks | Total |
|---|---|---|---|---|
| 16 kHz | 50 × 161 ≈ 8 000 | ≈ 72 GMAC/s | ≈ 30 GMAC/s | ≈ 0.2 TFLOP/s of audio |
| 48 kHz | 50 × 481 ≈ 24 000 | ≈ 216 GMAC/s | ≈ 90 GMAC/s | ≈ 0.6 TFLOP/s of audio |

The selective scan is sequential along one axis, but parallel over
256 × 16 states and over the other axis (481 bins or frames); it therefore fits
on the GPU with the same chunked scheme as the gated delta net in
`linear_attention.rs`. At 2-5 effective f32 TFLOPS, the expected RTF is 0.1 to
0.3 at 48 kHz and 0.04 to 0.1 at 16 kHz (estimate to be measured). The model is
non-causal: offline only, in chunks for long files
(`inference_chunk.py`).

### State

No reference run: the code depends on `mamba_ssm` (CUDA kernels), absent
on macOS. An oracle would first need a reference Mamba scan in pure
PyTorch. Port estimate: 6 to 10 days (bidirectional GPU scan, dense 2D
convs, InstanceNorm, sub-pixel, iSTFT).

## Multi-core denoising (opt-in)

`SARAGOSSA_DENOISE_THREADS=N` (default 1: historical hop-by-hop path)
processes the stream in blocks of 256 frames (2.56 s). Only the GRUs carry state
from one frame to the next. The encoder (causal convolutions over known input
windows), the GRU input gates and the decoders therefore run
in parallel over all the frames of the block (`src/denoise/network/batch.rs`).
The GRU recurrence stays sequential, with the ERB and DF GRUs on one core
each. Each frame runs the same functions as the hop-by-hop path:
the output is bit-identical for any N. Processing remains streaming with
bounded memory; latency increases by one block.

Single-core profile (`sample`, 293 s of audio): convolutions 61 %, GRU 26 %
(of which about 40 % parallelizable input gates), resampling 3 %.
Measurements on `long.wav` (293 s, 18-core M-series, load < 2 at launch),
with output identical to single-core (`cmp`) for each N:

| N | 1 | 2 | 4 | 8 | 18 |
|---|---|---|---|---|---|
| time (s) | 13.0 | 7.4 | 4.9 | 3.8 | 3.2 |

The ceiling comes from the sequential GRUs. To reproduce:

```bash
for n in 1 2 8; do SARAGOSSA_DENOISE_THREADS=$n cargo run --release -- enhance \
  --model $SARAGOSSA_DFN3_DIR/dfn3.safetensors --input long.wav --output out_$n.wav; done
cmp out_1.wav out_2.wav && cmp out_1.wav out_8.wav
```

## Offline GPU (opt-in)

`SARAGOSSA_DENOISE_GPU=1 saragossa enhance …` computes the network in batch on
Metal (`src/denoise/gpu.rs`): convolutions and linears over all the frames
of a 4096-step chunk, and each GRU in a single persistent kernel (one
threadgroup of 768 threads, full time loop). STFT, features and
synthesis stay on CPU. The whole file is kept in memory.

The output is bit-identical to the CPU in the `Math::Common` variant
(`enhance_common`): each output is computed by one thread in the CPU summation
order, with no fast-math or FMA, and `exp`/`tanh`/sigmoid follow
`exact_math` on both sides. The GPU always uses this variant. The CPU keeps libm by default:
for an identical output between 1-thread CPU, multi-core and GPU, enable
`SARAGOSSA_DENOISE_COMMON=1` (measured cost: about 4 % more CPU time).
On `long.wav`, `cmp` with the flag: 1-thread CPU = N=2 = N=8 = GPU.

Measurements (M5 Max, 292.75 s clip, load 5 to 15, not publishable as a bench):

| Measure | Value |
|---|---|
| Persistent GRU loop | 11.4 µs/step (one or two sequences side by side) |
| GPU `enhance`, file | 1.9 s, of which 1.2 s of GPU network (1-thread CPU: 12.65 s, night of the 17th) |
| GPU vs common CPU | 14 052 096 samples bit-identical out of 14 052 096 |
| Common CPU vs libm | 11 269 333 samples different, SNR 135.0 dB, max gap 8.9e-7 |

```bash
SARAGOSSA_DFN3_DIR=… SARAGOSSA_DFN3_LONG_WAV=long.wav cargo test --release --lib \
  dfn3_gpu_long_file_bit_exact_and_speed -- --ignored --nocapture
```
