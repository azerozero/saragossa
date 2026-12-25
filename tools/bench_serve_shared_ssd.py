"""Measure first visible SSE text across sessions and a server restart.

Run under tools/gpulock.py with a local Qwen chat model. No downloads.
"""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=1800)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def wait_for(process, log, condition):
    deadline = time.monotonic() + 1800
    while process.poll() is None and time.monotonic() < deadline:
        if condition(log.read_text(errors="replace")):
            return
        time.sleep(0.2)
    raise RuntimeError(f"server exited or timed out, see {log}")


def published(text):
    if "prefix_ssd written " in text:
        return True
    for reason in ("prefix_ssd write_refused", "prefix_ssd skipped before_copy",
                   "prefix_ssd refused", "state_snapshot refused"):
        if reason in text:
            raise RuntimeError(f"{reason}, see the initial server log")
    return False


@contextmanager
def server(args, path, cache, log):
    env = os.environ.copy()
    for prefix in ("SARAGOSSA_", "RETI_"):
        for key in ("CONFIG", "RUST_STATE_SNAPSHOT", "SERVE_PREFIX_SSD_DIR"):
            env.pop(prefix + key, None)
    env.update(SARAGOSSA_SERVE_BATCH="0", SARAGOSSA_SERVE_PREFIX_CACHE="1",
               SARAGOSSA_SERVE_PREFIX_BLOCK_TOKENS="256")
    command = [
        str(args.binary.resolve()), "serve", "--backend", "metal", "--preload",
        "--speculation", "off", "--socket", str(path), "--model", f"bench={args.model.resolve()}",
        "--engines", str(args.engines), "--prefix-cache-ssd-dir", str(cache),
        "--prefix-cache-ssd-share", "bench", "--prefix-cache-ssd-gib", "32",
    ]
    with log.open("xb") as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=output)
        try:
            # The socket is bound after preload. Do not time model loading.
            def ready(_):
                conn = UnixHTTP(path)
                try:
                    conn.request("GET", "/health")
                    return conn.getresponse().status == 200
                except (FileNotFoundError, ConnectionRefusedError):
                    return False
                finally:
                    conn.close()
            wait_for(process, log, ready)
            yield process
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def measure(path, system, session):
    # More than one private block makes a full-prompt hit distinguishable.
    body = json.dumps({
        "model": "bench", "stream": True, "stream_options": {"include_usage": True},
        "temperature": 0, "max_tokens": 32, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Context:" + " example" * 300 +
             "\nIgnore the padding. Count from one to fifty in English."},
        ],
    }).encode()
    conn = UnixHTTP(path)
    first, timings, chunks = None, None, []
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json", "X-Saragossa-Session": session})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"chat HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError("SSE error, see server log")
            for choice in event["choices"]:
                text = choice["delta"].get("content")
                if text:
                    if first is None:
                        first = 1000 * (time.perf_counter() - start)
                    chunks.append(text)
            if "timings" in event:
                timings = event["timings"]
        else:
            raise RuntimeError("incomplete SSE stream")
    finally:
        conn.close()
    if first is None or timings is None:
        raise RuntimeError("missing visible text or final timings")
    return dict(timings, ttft_ms=round(first, 3), session=session,
                text_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest())


def run(args, length):
    # Qwen tokenizes each repeated ' pad' as one token. Validate the actual
    # block count from the manifest and the server instead of assuming it.
    system = "Follow the final instruction." + " pad" * length
    log = args.output / f"{length}-initial.log"
    restart_log = args.output / f"{length}-restart.log"
    with tempfile.TemporaryDirectory(dir=args.output) as cache, tempfile.TemporaryDirectory(
            dir="/tmp", prefix="ssd-") as sockets:
        path = Path(sockets) / "s"
        with server(args, path, cache, log) as process:
            cold = measure(path, system, "A")
            wait_for(process, log, published)
            manifests = list(Path(cache).glob("entry-*/manifest.json"))
            if len(manifests) != 1 or json.loads(manifests[0].read_bytes())["position"] != length:
                raise RuntimeError(f"expected exactly one {length}-token snapshot")
            warm = measure(path, system, "B")
        with server(args, path, cache, restart_log):
            restart = measure(path, system, "B")
        reports = [cold, warm, restart]
        for item in (warm, restart):
            item["ttft_reduction_pct"] = round(100 * (1 - item["ttft_ms"] / cold["ttft_ms"]), 2)
        result = dict(shared_tokens=length, engines=args.engines, cold=cold, warm=warm, restart=restart)
        (args.output / f"{length}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        if [r["reused_prefix_tokens"] for r in reports] != [0, length, length]:
            raise RuntimeError("unexpected reuse")
        if any(f"prefix_ssd hit tokens={length} " not in p.read_text(errors="replace")
               for p in (log, restart_log)):
            raise RuntimeError("missing disk hit")
        if cold["prompt_tokens"] <= length + 256 or len({
                (r["prompt_tokens"], r["generated_tokens"], r["text_sha256"]) for r in reports}) != 1:
            raise RuntimeError("unexpected prompt size or greedy output mismatch")
        return all(item["ttft_reduction_pct"] >= 50 for item in (warm, restart))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/saragossa"))
    parser.add_argument("--engines", type=int, choices=range(1, 17), default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.model / "config.json").is_file() or not args.binary.is_file():
        parser.error("local model directory and built server binary required")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    passed = [run(args, length) for length in (16384, 65536)]
    if not all(passed):
        raise SystemExit("reuse passed, TTFT reduction below the 50% target")


if __name__ == "__main__":
    main()
