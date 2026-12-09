"""Latencies of the `saragossa serve` transports: time to first byte and per-frame latency.

Subcommands (stdlib only, server already running, nothing is started here):
  sse  streaming POST /v1/chat/completions: TTFB, first event, gap between events.
  ws   /v1/audio/enhance/ws: TTFB (101 handshake), first PCM frame, round trip per frame.
HTTP/2 and QUIC/WebTransport have no stdlib client: they are measured by the ignored
tests `h2_abba_latency` and `webtransport_abba_latency` (see docs/voice-isolation.md).
Result: one JSON line per metric, in milliseconds (p50, p95, n).
"""
import argparse
import base64
import http.client
import collections
import json
import math
import os
import socket
import struct
import sys
import threading
import time

HOP = 480  # f32 samples per frame, like the Rust ABBA bench
HOP_SECONDS = 0.030  # 480 samples at 16 kHz: real-time cadence


def load1():
    return os.getloadavg()[0]


def pct(values, p):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def report(transport, metric, values):
    print(json.dumps({
        "transport": transport, "metric": metric, "n": len(values),
        "p50_ms": round(pct(values, 50) * 1e3, 3), "p95_ms": round(pct(values, 95) * 1e3, 3),
    }))


def gate(max_load):
    # A measurement under load is not a measurement: fail outright, like the Rust benches.
    if load1() >= max_load:
        sys.exit(f"measurement cancelled: load1={load1():.2f} >= {max_load}")


def sse_trial(args):
    conn = http.client.HTTPConnection(args.host, args.port, timeout=120)
    body = {"messages": [{"role": "user", "content": args.prompt}], "stream": True,
            "max_tokens": args.max_tokens, "temperature": 0}
    if args.model:
        body["model"] = args.model
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
    resp = conn.getresponse()
    ttfb = time.perf_counter() - start
    if resp.status != 200:
        sys.exit(f"HTTP {resp.status}: {resp.read()[:200]!r}")
    first, gaps, last = None, [], None
    while True:
        line = resp.fp.readline()
        if not line or line.strip() == b"data: [DONE]":
            break
        if not line.startswith(b"data:"):
            continue
        now = time.perf_counter()
        if first is None:
            first = now - start
        else:
            gaps.append(now - last)
        last = now
    conn.close()
    return ttfb, first, gaps


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("connection closed")
        buf += chunk
    return buf


def ws_send(sock, opcode, payload, lock):
    mask = os.urandom(4)
    n = len(payload)
    head = bytes([0x80 | opcode])
    head += bytes([0x80 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n)
    with lock:
        sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))


def ws_recv(sock, lock):
    """Next data frame or Close; answers Pings."""
    while True:
        b0, b1 = recv_exact(sock, 2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", recv_exact(sock, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", recv_exact(sock, 8))[0]
        opcode, payload = b0 & 0x0F, recv_exact(sock, n)
        if opcode == 9:
            ws_send(sock, 10, payload, lock)
        elif opcode != 10:
            return opcode, payload


def ws_trial(args):
    sock = socket.create_connection((args.host, args.port), timeout=30)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    key = base64.b64encode(os.urandom(16)).decode()
    auth = f"Authorization: Bearer {args.api_key}\r\n" if args.api_key else ""
    req = (f"GET /v1/audio/enhance/ws?rate=16000&format=f32 HTTP/1.1\r\nHost: {args.host}:{args.port}\r\n"
           f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
           f"Sec-WebSocket-Version: 13\r\n{auth}\r\n")
    start = time.perf_counter()
    sock.sendall(req.encode())
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        head += sock.recv(1)
    ttfb = time.perf_counter() - start
    if b" 101 " not in head.split(b"\r\n")[0]:
        sys.exit(f"handshake refused: {head[:120]!r}")
    frame = b"".join(struct.pack("<f", 0.2 * math.sin(i * 0.03)) for i in range(HOP))
    lock = threading.Lock()
    sent = collections.deque()  # send times, matched FIFO to the outputs received

    def sender():
        t0 = time.perf_counter()
        for hop in range(args.frames):
            wait = t0 + hop * HOP_SECONDS - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            sent.append(time.perf_counter())
            ws_send(sock, 2, frame, lock)
        ws_send(sock, 8, struct.pack(">H", 1000), lock)

    first_pcm, hops = None, []
    t0 = time.perf_counter()
    thread = threading.Thread(target=sender)
    thread.start()
    while True:
        opcode, _ = ws_recv(sock, lock)
        if opcode == 8:
            break
        if opcode != 2:
            continue
        now = time.perf_counter()
        if first_pcm is None:
            first_pcm = now - t0
        # Outputs arrive with the denoiser's warm-up delay: the FIFO
        # gives the real latency of each frame, warm-up included.
        if sent:
            hops.append(now - sent.popleft())
    thread.join()
    sock.close()
    if first_pcm is None:
        sys.exit("no PCM output received")
    return ttfb, first_pcm, hops


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("transport", choices=["sse", "ws"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--api-key")
    ap.add_argument("-n", "--reps", type=int, default=20, help="repetitions (connections)")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-load", type=float, default=2.0)
    ap.add_argument("--frames", type=int, default=64, help="ws: frames per repetition")
    ap.add_argument("--model", help="sse: model name")
    ap.add_argument("--max-tokens", type=int, default=64, help="sse")
    ap.add_argument("--prompt", default="Compte de un à vingt.", help="sse")
    args = ap.parse_args()
    trial = sse_trial if args.transport == "sse" else ws_trial
    for _ in range(args.warmup):
        gate(args.max_load)
        trial(args)
    ttfb, first, per_frame = [], [], []
    for _ in range(args.reps):
        gate(args.max_load)
        a, b, c = trial(args)
        gate(args.max_load)
        ttfb.append(a)
        first.append(b)
        per_frame += c
    first_name = "first_event" if args.transport == "sse" else "first_pcm"
    report(args.transport, "ttfb", ttfb)
    report(args.transport, first_name, first)
    report(args.transport, "per_frame", per_frame)


if __name__ == "__main__":
    main()
