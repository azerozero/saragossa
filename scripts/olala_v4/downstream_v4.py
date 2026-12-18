"""Run paired free generation with two sequential local saragossa serve processes.

    downstream_v4.py CORPUS SERVE_BINARY OUTPUT [--kl KL_REPORT]

The pilot estimates paired discordance. A sealed run requires passing KL
gates first. Only the graded answer and tool calls are retained.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import http.client
import math
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BOOT_SEED, DRAWS, LOSS, MODEL, arm_env, bootstrap, digest, encoded,
                    manifest, parse, require, seal, sha, unseal, verify_model)

KINDS = ("arithmetic", "extraction", "code", "tools")
REASONING_EFFORT = "medium"
MAX_TOKENS = 1024


def wire_request(request):
    """This pinned serve binary accepts medium only as the Olala template default."""
    require(REASONING_EFFORT == "medium" and
            request.get("chat_template_kwargs") == {"reasoning_effort": REASONING_EFFORT}
            and request["max_tokens"] == MAX_TOKENS and request["temperature"] == 0
            and request["seed"] == 0 and request["stream"] is False, "wrong generation protocol")
    return {k: v for k, v in request.items() if k != "chat_template_kwargs"}


def task(kind, rng):
    tools = []
    a, b, c = rng.sample(range(11, 100), 3)
    if kind == "arithmetic":
        text = f"Calculate ({a} + {b}) * {c}. Reply with only the integer."
        answer = str((a + b) * c)
    elif kind == "extraction":
        rows = [f"R{i}={rng.getrandbits(32):08X}" for i in range(6)]
        k = rng.randrange(len(rows))
        text = f"Return only the value of R{k} in this record.\n" + "\n".join(rows)
        answer = rows[k].split("=")[1]
    elif kind == "code":
        text = ("What does this Python program print? Return only the integer.\n"
                f"x = {a}\nfor n in [{b}, {c}]:\n    x = (2 * x + n) % 97\nprint(x)")
        answer = str((2 * ((2 * a + b) % 97) + c) % 97)
    else:
        item, count = f"P{rng.getrandbits(24):06X}", rng.randint(1, 50)
        # "Return only the tool call" made the model print the arguments as final text.
        text = f"Call reserve once for item {item}, quantity {count}."
        properties = {"item": {"type": "string"}, "quantity": {"type": "integer"}}
        tools = [{"type": "function", "function": {
            "name": "reserve", "description": "Reserve warehouse stock.",
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}}]
        answer = {"name": "reserve", "arguments": {"item": item, "quantity": count}}
    # Closing analysis alone did not prevent explanations in visible output.
    # Specify the answer form without giving the model a worked example.
    messages = []
    if not tools:
        form = ("exactly eight uppercase hexadecimal characters" if kind == "extraction"
                else "one decimal integer")
        messages.append(dict(role="developer", content=(
            f"Your final answer must be {form}. Omit labels, calculations, explanations "
            "and formatting. End the turn immediately after the value.")))
    messages.append(dict(role="user", content=text))
    request = dict(model="olala", messages=messages, temperature=0, seed=0,
                   max_tokens=MAX_TOKENS, stream=False,
                   chat_template_kwargs={"reasoning_effort": REASONING_EFFORT})
    if tools:
        request["tools"] = tools
    return dict(kind=kind, request=request, answer=answer)


def task_key(request):
    """Keep earlier pilots excluded across changes to the generation envelope."""
    return digest(encoded([m for m in request["messages"] if m["role"] == "user"]))


def make_tasks(n, seed, excluded):
    require(n >= 4 and n % 4 == 0, "unequal task strata")
    rng = random.Random(f"downstream-{seed}")
    tasks = {}
    seen = set(excluded)
    for i in range(n):
        kind = KINDS[i % 4]
        for _ in range(1000):
            t = task(kind, rng)
            key = task_key(t["request"])
            if key not in seen and digest(encoded(t["request"])) not in seen:
                seen.add(key)
                tasks[f"{kind}-{i // 4:05d}"] = t
                break
        else:
            raise ValueError(f"{kind} generator exhausted")
    return tasks


def visible(response):
    """The Olala server splits raw channel markers and XML before serialization."""
    require(response["model"] == "olala" and len(response["choices"]) == 1, "wrong generation")
    choice = response["choices"][0]
    message = choice["message"]
    require(message["role"] == "assistant" and
            choice["finish_reason"] in ("stop", "length", "tool_calls"), "bad response")
    content = message["content"]
    calls = message.get("tool_calls", [])
    require((content is None or isinstance(content, str)) and isinstance(calls, list),
            "invalid response channels")
    tokens = response["usage"]["completion_tokens"]
    require(type(tokens) is int and 0 <= tokens <= MAX_TOKENS, "bad completion token count")
    return dict(content=(content or "").strip(), calls=calls, finish=choice["finish_reason"],
                completion_tokens=tokens)


def grade(t, result):
    calls, text = result["calls"], result["content"]
    if t["kind"] != "tools":
        return result["finish"] == "stop" and not calls and text == t["answer"]
    if result["finish"] != "tool_calls" or len(calls) != 1 or text:
        return False
    try:
        call = calls[0]
        fn = call["function"]
        actual = dict(name=fn["name"], arguments=parse(fn["arguments"]))
        # Canonical JSON distinguishes true, 1, 1.0 and "1". Reject extra arguments.
        return (call["type"] == "function" and isinstance(call["id"], str)
                and bool(call["id"].strip()) and encoded(actual) == encoded(t["answer"]))
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


class LocalConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=600)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def complete(path, request):
    conn = LocalConnection(path)
    try:
        conn.request("POST", "/v1/chat/completions", encoded(wire_request(request)),
                     {"Content-Type": "application/json", "Connection": "close"})
        reply = conn.getresponse()
        require(reply.status == 200, f"generation failed: HTTP {reply.status}")
        return visible(parse(reply.read()))
    finally:
        conn.close()


@contextmanager
def serve(binary, model, arm):
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "v4.sock")
        cmd = [str(binary.resolve()), "serve", "--socket", path, "--backend", "metal",
               "--speculation", "off", "--model", f"olala={model.resolve()}"]
        proc = subprocess.Popen(cmd, env=arm_env(arm))
        try:
            deadline = time.monotonic() + 180
            while not Path(path).is_socket():
                require(proc.poll() is None and time.monotonic() < deadline, "server startup failed")
                time.sleep(0.1)
            yield lambda request: complete(path, request)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def diagnostics(names, scores, results, arm):
    finishes = Counter(results[arm][name]["finish"] for name in names)
    tokens = sorted(results[arm][name]["completion_tokens"] for name in names)
    n = len(names)
    require(all(type(t) is int and 0 <= t <= MAX_TOKENS for t in tokens), "bad saved usage")
    quantiles = {f"p{q}": tokens[math.ceil(q * n / 100) - 1] for q in (50, 95, 99)}
    return dict(n=n, correct=sum(scores[name][arm] for name in names),
                finishes=dict(finishes), length_rate=finishes["length"] / n,
                completion_tokens=dict(mean=sum(tokens) / n, max=tokens[-1], **quantiles))


def evaluate(tasks, results):
    scores, sample, groups = {}, [], []
    for name, t in sorted(tasks.items()):
        e, x = [grade(t, results[a][name]) for a in ("E", "X")]
        scores[name] = dict(E=e, X=x, kind=t["kind"])
        sample.append([e, x, e - x, e != x])
        groups.append(t["kind"])
    require(set(groups) == set(KINDS) and len({groups.count(k) for k in KINDS}) == 1,
            "incomplete downstream strata")
    (e, x, loss, discordance), upper = bootstrap(sample, groups)
    by_kind = {}
    for kind in KINDS:
        names = [name for name, t in tasks.items() if t["kind"] == kind]
        by_kind[kind] = {arm: diagnostics(names, scores, results, arm) for arm in ("E", "X")}
    return dict(tasks=scores, by_kind=by_kind, reasoning_effort=REASONING_EFFORT, max_tokens=MAX_TOKENS,
                accuracy_E=e, accuracy_X=x, loss=loss, loss_ub95=upper[2],
                discordance=discordance, downstream_pass=upper[2] <= LOSS,
                draws=DRAWS, bootstrap_seed=BOOT_SEED)


def run(args):
    m, key = manifest(args.corpus)
    require(m["split"] in ("pilot", "sealed"), "no downstream tasks for long development")
    require(sha(args.binary) == m["binaries"]["serve"], "wrong server binary")
    sealed = m["split"] == "sealed"
    if sealed:
        require(args.kl is not None, "sealed downstream requires passing KL report")
        from sequential_v4 import require_final
        require_final(args.kl, m, key)
    expected = {f"{kind}-{i:05d}": kind for kind in KINDS
                for i in range(len(m["tasks"]) // len(KINDS))}
    require(expected and {k: v["kind"] for k, v in m["tasks"].items()} == expected,
            "invalid task names or unbalanced tasks")
    for t in m["tasks"].values():
        wire_request(t["request"])
    verify_model(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in ("E", "X"):
        folder = args.out / arm
        folder.mkdir(exist_ok=True)
        results[arm] = {}
        with serve(args.binary, args.model, arm) as generate:
            for name, t in sorted(m["tasks"].items()):
                path = folder / (name + ".json")
                identity = dict(manifest_sha256=key, arm=arm, request_sha256=digest(encoded(t["request"])))
                if not path.exists():
                    seal(path, dict(**identity, result=generate(t["request"])))
                record = unseal(path)
                require(all(record[k] == v for k, v in identity.items()), f"wrong pair: {path}")
                results[arm][name] = record["result"]
    result = evaluate(m["tasks"], results)
    result.update(split=m["split"], manifest_sha256=key, kl_sha256=sha(args.kl) if sealed else None,
                  v4_pass=sealed and result["downstream_pass"])
    seal(args.out / "downstream.json", result)
    print(encoded({k: v for k, v in result.items() if k != "tasks"}).decode())
    return not sealed or result["v4_pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--kl", type=Path)
    sys.exit(0 if run(parser.parse_args()) else 1)
