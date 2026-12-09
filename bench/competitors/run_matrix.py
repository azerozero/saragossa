"""Scheduler of the competitor bench (stdlib only, except `freeze`).

  python3 -I run_matrix.py env RUN_DIR NAME        # versions, binaires, machine -> env-NAME.json
  python3 -I run_matrix.py plan RUN_DIR PHASE...   # draws and writes RUN_DIR/plan.json
  python3 -I run_matrix.py run RUN_DIR             # runs the plan, writes results.jsonl
  VENV_PY -I run_matrix.py freeze RUN_DIR          # selection rule -> matrix.frozen.json
  python3 -I -B run_matrix.py reuse-freeze RUN_DIR OLD_FREEZE

The randomization unit is the loaded configuration: in each block,
the order of the configurations is permuted, then all the prompts of a
configuration run in a row in a drawn order. The draw depends only on the
seed in `matrix.json`, published with the plan before any measurement.

Identifiers: `campaign` (sha of the plan), `run_seq` (n-th launch of
`run` on this directory), `attempt` (load of an entry) and `request_id`
(phase, block, configuration, prompt, seed, repetition). Resume: a
finished entry (`entry_done`) is not replayed; an interrupted entry
is replayed in full and its earlier lines are marked
`superseded`, which the analysis discards.

The GPU is exclusive: the campaign launcher takes the GPU lock before
`run` and releases it afterwards; this script launches only one engine at a time.
"""

import hashlib
import http.client
import json
import os
import pathlib
import random
import shutil
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import client  # noqa: E402
import memwatch  # noqa: E402
import sensors  # noqa: E402
from sensors import pmset, power_state, validate_power, thermal, wait_idle  # noqa: E402
from config import path as config_path, paths as config_paths, sanitize  # noqa: E402
from prompts import fnv1a64, is_4k  # noqa: E402  (stdlib seule au niveau module)
from results import read_results  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent

# Failure statuses of a configuration or a request, in addition to the client's.
UNSUPPORTED = "unsupported"
INVALID_CONFIG = "invalid_config"
LOAD_FAILED = "load_failed"
OOM = "oom"
CRASH = "crash"
SKIPPED = "skipped_after_failure"
OOM_MARKERS = ("out of memory", "outofmemory", "insufficient memory", "failed to allocate",
               "kiogpucommandbuffercallbackerroroutofmemory", "ressource mémoire")
REFUSED_BUSY = "refused_busy"
ADMISSION_MARKERS = ("budget mémoire des requêtes en cours", "file d'inférence pleine")
BIND_MARKERS = ("address already in use", "bind tcp", "failed to bind", "eaddrinuse")
JETSAM_DIR = pathlib.Path("/Library/Logs/DiagnosticReports")
MAX_ATTEMPTS = 3


def load_matrix(run_dir=None):
    """The run's frozen matrix if it exists (after `freeze`), otherwise the repository's."""
    frozen = pathlib.Path(run_dir) / "matrix.frozen.json" if run_dir else None
    path = frozen if frozen and frozen.exists() else HERE / "matrix.json"
    return json.loads(path.read_text()), path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(matrix, config_id, override=None):
    """Effective configuration: base, then each setting (`slots`), frozen or default.

    An unfrozen setting (`{}`) takes the first candidate of its family, the
    engine's documented default. `override` = (family, candidate) for the tuning.
    """
    base = matrix["configs"][config_id]
    args, env = list(base.get("args", [])), dict(base.get("env", {}))
    for slot, value in base.get("slots", {}).items():
        if override and override[0] == slot:
            value = override[1]
        elif not value:
            value = matrix["tuning"][slot]["candidates"][0]
        args += value.get("args", [])
        env.update(value.get("env", {}))
    return {"engine": base["engine"], "launch": base["launch"], "args": args, "env": env,
            "unsupported": base.get("unsupported")}


def tuning_entries(matrix):
    """(id, prompts, configuration) of each candidate in the tuning grid."""
    for family, spec in matrix["tuning"].items():
        for index, candidate in enumerate(spec["candidates"]):
            yield (f"tune:{family}:{index}", spec["prompts"],
                   resolve(matrix, spec["probe"], (family, candidate)))


def tuning_references(matrix):
    """AR references of the tuning: one per AR configuration cited by a speculative
    family (`reference`), over the union of the prompts of those families. Same
    nonces as the candidates: the greedy identity of each candidate is checked
    against it (analyze.pair_function)."""
    refs = {}
    for spec in matrix["tuning"].values():
        if spec.get("reference"):
            refs.setdefault(spec["reference"], set()).update(spec["prompts"])
    for config, prompts in sorted(refs.items()):
        yield (f"tune-ref:{config}", sorted(prompts), resolve(matrix, config))


def nonce(*parts):
    """16 digits derived from the seed and the observation key."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return f"{int(digest, 16) % 10**16:016d}"


def request_id(phase, block, config, prompt, seed, repeat):
    return f"{phase}|b{block}|{config}|{prompt}|s{seed}|r{repeat}"


def plan(run_dir, phases):
    matrix, matrix_path = load_matrix(run_dir)
    entries = []
    for phase in phases:
        spec = matrix["phases"].get(phase)
        if spec is None and phase == "eval-L-mlx":
            # A freeze from a previous night stays intact and usable in partial.
            spec = dict(matrix["phases"]["eval-L"],
                        configs=["sar-ar", "sar-mtp", "sar-dflash", "mlx-ar"])
        if spec is None:
            raise ValueError(f"phase inconnue : {phase}")
        prompt_sets = spec.get("prompt_sets")
        if prompt_sets is not None and len(prompt_sets) != spec["blocks"]:
            raise ValueError(f"{phase}: prompt_sets doit contenir {spec['blocks']} ensembles")
        ttft = spec.get("ttft_repeats")
        if ttft is not None:
            if (spec["sampling"] != "greedy" or spec["configs"] == "tuning"
                    or not set(ttft["configs"]) <= set(spec["configs"])
                    or any(not c.endswith("-ar") for c in ttft["configs"])
                    or type(ttft["n"]) is not int or ttft["n"] < 1
                    or type(ttft["max_tokens"]) is not int
                    or not 0 < ttft["max_tokens"] < matrix["max_tokens"]):
                raise ValueError(f"{phase}: ttft_repeats invalide")
        rng = random.Random(f"{matrix['seed']}:{phase}")
        cls = matrix["classes"][spec["class"]]
        seeds = spec.get("seeds", [None])
        # Identical requests reserved for diagnostics (validate): elsewhere, the
        # nonce changes at each measured repetition and is shared by the
        # paired configurations (same phase, block, prompt, seed, repetition).
        same = spec.get("identical_repeats", False)
        if spec["configs"] == "tuning":
            candidates = list(tuning_entries(matrix)) + list(tuning_references(matrix))
        else:
            candidates = [(c, spec.get("prompts", cls["prompts"]), resolve(matrix, c))
                          for c in spec["configs"]]
        for block in range(spec["blocks"]):
            rng.shuffle(candidates)
            for position, (config, prompts, config_spec) in enumerate(candidates):
                order = list(prompt_sets[block] if prompt_sets is not None else prompts)
                rng.shuffle(order)
                requests = [
                    {"prompt": p, "seed": s, "repeat": r,
                     "nonce": (nonce(matrix["seed"], phase, block, p) if same
                               else nonce(matrix["seed"], phase, block, p, s, r)),
                     "request_id": request_id(phase, block, config, p, s, r)}
                    for p in order for s in seeds for r in range(spec.get("repeats", 1))
                ]
                if ttft is not None and config in ttft["configs"]:
                    probes = [
                        {"prompt": p, "seed": s, "repeat": r, "ttft_only": True,
                         "max_tokens": ttft["max_tokens"],
                         "nonce": nonce(matrix["seed"], phase, block, p, s, r),
                         "request_id": request_id(phase, block, config, p, s, r)}
                        for p in order if is_4k(p) for s in seeds
                        for r in range(spec.get("repeats", 1),
                                       spec.get("repeats", 1) + ttft["n"])
                    ]
                    rng.shuffle(probes)
                    requests += probes
                warmup = {"prompt": cls["warmup"], "seed": seeds[0], "repeat": 0,
                          "nonce": nonce(matrix["seed"], phase, block, "warmup", config),
                          "request_id": request_id(phase, block, config, "warmup", None, 0)}
                if "warmup_max_tokens" in cls:
                    warmup["max_tokens"] = cls["warmup_max_tokens"]
                entries.append({"phase": phase, "block": block, "position": position,
                                "config": config, "config_spec": config_spec,
                                "class": spec["class"], "ctx": cls["ctx"],
                                "sampling": spec["sampling"], "warmup": warmup,
                                "requests": requests})
    out = {"seed": matrix["seed"], "phases": phases, "matrix": str(matrix_path.name),
           "matrix_sha256": sha256_file(matrix_path), "entries": entries,
           "requests": [r for e in entries for r in [e["warmup"], *e["requests"]]]}
    path = pathlib.Path(run_dir) / "plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1)
    path.write_text(text)
    # Named copy: `plan.json` is the current plan, each published plan is kept.
    (path.parent / f"plan-{'+'.join(phases)}.json").write_text(text)
    real = [e for e in entries if not e["config_spec"].get("unsupported")]
    n = sum(len(e["requests"]) for e in real)
    print(f"{len(real)} loads, {n} measured requests "
          f"(excluding {len(entries) - len(real)} unsupported entries), "
          f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")


def request_body(matrix, engine, sampling, content, seed, max_tokens=None):
    dialect = matrix["engines"][engine]
    params = dict(matrix["sampling"][sampling])
    body = {"model": dialect["model"], "messages": [{"role": "user", "content": content}],
            "stream": True, "max_tokens": max_tokens or matrix["max_tokens"],
            "stream_options": {"include_usage": True}}
    for key in dialect["send"]:
        if key in params:
            body[key] = params[key]
    body.update(dialect.get("extra", {}))
    if seed is not None and dialect.get("seed", True):
        body["seed"] = seed
    return body


def content_for(prompts, prompt_id, nonce_value):
    placeholder = prompts["nonce_line"].format(nonce="0" * 16)
    content = prompts["by_id"][prompt_id]["content"]
    return prompts["nonce_line"].format(nonce=nonce_value) + content[len(placeholder):]


def require_power(camp, **meta):
    state = power_state()
    camp.write({"kind": "power", "time": time.time(), **meta, **state})
    validate_power(state)
    return state


def cooldown(matrix, sampler=None):
    """Historical rest, or actual temperature after a floor, with a ceiling."""
    start = time.monotonic()
    time.sleep(matrix["cooldown_min_s"])
    rest = time.monotonic()
    state = thermal(sampler) if sampler is not None else thermal()
    sensor_mode = matrix.get("cooldown_mode", "fixed") == "sensor"
    while True:
        temperature = state.get("gpu_temp_c")
        if sensor_mode and temperature is not None:
            remaining = matrix["cooldown_max_s"] - (time.monotonic() - start)
            waiting = temperature > matrix.get("cooldown_target_gpu_c", 45)
        else:
            # Exact fallback to the historical wait: ceiling after the floor.
            sensor_mode = False
            remaining = matrix["cooldown_max_s"] - (time.monotonic() - rest)
            waiting = state["throttled"]
        if not waiting or remaining <= 0:
            break
        time.sleep(min(1, remaining) if sensor_mode else 15)
        state = thermal(sampler) if sampler is not None else thermal()
    state["waited_s"] = round(time.monotonic() - start, 1)
    return state


def port_free(port):
    """True if the port can be bound without SO_REUSEADDR (TIME_WAIT included)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def wait_port_free(port, timeout_s=180):
    deadline = time.monotonic() + timeout_s
    while not port_free(port):
        if time.monotonic() > deadline:
            return False
        time.sleep(2)
    return True


def engine_env(extra):
    """Controlled engine environment: nothing is inherited outside this list."""
    env = {key: os.environ[key] for key in ("PATH", "HOME", "TMPDIR", "USER")
           if key in os.environ}
    # No download is possible during a measurement.
    env.update({"LANG": "en_US.UTF-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    if "BENCH_ENV" in os.environ:
        env["BENCH_ENV"] = os.environ["BENCH_ENV"]
    # Paths already resolved by paths.sh: the launcher does not need local.env.
    env.update(config_paths())
    env.update(extra)
    return env


class Engine:
    """Engine process launched by this script, in its own process group."""

    def __init__(self, matrix, entry, log_path):
        config = entry["config_spec"]
        self.matrix = matrix
        self.engine = config["engine"]
        self.port = matrix["port"]
        # Arguments per engine context class (llmd memory fractions).
        class_args = matrix["engines"][self.engine].get("class_args", {}).get(entry["class"], [])
        self.argv = [str(HERE / config["launch"][0]), *config["launch"][1:],
                     str(self.port), str(entry["ctx"]), *config["args"], *class_args]
        self.env = engine_env(config["env"])
        self.log_path = log_path
        self.log = open(log_path, "xb")
        self.started = time.perf_counter_ns()
        self.started_wall = time.time()
        self.proc = subprocess.Popen(self.argv, env=self.env, stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)

    def alive(self):
        return self.proc.poll() is None

    def wait_ready(self, timeout_s):
        dialect = self.matrix["engines"][self.engine]
        paths = dialect["health"] if isinstance(dialect["health"], list) else [dialect["health"]]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.alive():
                return False
            for path in paths:
                try:
                    status, _ = client.http_json("127.0.0.1", self.port, "GET", path,
                                                 headers=dialect.get("headers"), timeout=5)
                    if status == 200:
                        return True
                except OSError:
                    pass
            time.sleep(1)
        return False

    def log_text(self):
        self.log.flush()
        return pathlib.Path(self.log_path).read_text(errors="replace")

    def jetsam_report(self):
        """JetsamEvent report posted after launch that cites this PID, if any."""
        for report in JETSAM_DIR.glob("JetsamEvent-*.ips"):
            try:
                if report.stat().st_mtime < self.started_wall:
                    continue
                if f'"pid" : {self.proc.pid},' in report.read_text(errors="replace"):
                    return str(report)
            except OSError:
                continue
        return None

    def failure_status(self):
        """OOM only on proof: log marker or jetsam report of the PID."""
        text = self.log_text().lower()
        if any(marker in text for marker in OOM_MARKERS) or self.jetsam_report():
            return OOM
        return CRASH

    def bind_failed(self):
        text = self.log_text().lower()
        return any(marker in text for marker in BIND_MARKERS)

    def stop(self):
        """SIGTERM to the group, SIGKILL after 30 s; true if the group is gone."""
        try:
            if self.alive():
                os.killpg(self.proc.pid, signal.SIGTERM)
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    try:
                        self.proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        return False
            # Possible children in the same group: SIGKILL, then verification.
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
                time.sleep(1)
                os.killpg(self.proc.pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
            return False
        finally:
            self.log.close()


def ingest_proof(matrix, engine, port, body, eng):
    """Input proof, outside timing; its nature is written in `kind`.

    - `log` (saragossa): ingested ids read from the request log;
    - `server_reconstruction` (llama.cpp): `/apply-template` then `/tokenize`
      on the loaded server, reconstruction of the chat path chain, not
      a reading of the request ids;
    - `offline` (mlx-lm, llmd): ids computed outside the engine, cross-checked
      against `usage.prompt_tokens`.
    """
    kind = matrix["engines"][engine]["ingest"]
    if kind == "log":
        lines = [line for line in eng.log_text().splitlines()
                 if "saragossa serve completion" in line]
        if not lines:
            return {"kind": "log", "error": "completion line missing"}
        fields = dict(item.split("=", 1) for item in lines[-1].split() if "=" in item)
        return {"kind": "log", **fields}
    if kind == "server_reconstruction":
        status, rendered = client.http_json("127.0.0.1", port, "POST", "/apply-template", {
            "messages": body["messages"],
            "chat_template_kwargs": {"enable_thinking": False}})
        if status != 200 or not isinstance(rendered, dict):
            return {"kind": kind, "error": f"/apply-template {status}"}
        status, tokens = client.http_json("127.0.0.1", port, "POST", "/tokenize", {
            "content": rendered["prompt"], "add_special": True, "parse_special": True})
        if status != 200 or not isinstance(tokens, dict):
            return {"kind": kind, "error": f"/tokenize {status}"}
        ids = tokens["tokens"]
        return {"kind": kind, "prompt_tokens": len(ids), "prompt_fnv1a64": fnv1a64(ids)}
    return {"kind": "offline"}


class Campaign:
    """Write context of a `run`: identifiers and result streams."""

    def __init__(self, run_dir, matrix, prompts, out, campaign, run_seq):
        self.run_dir = run_dir
        self.matrix = matrix
        self.prompts = prompts
        self.out = out
        self.campaign = campaign
        self.run_seq = run_seq
        self.sensors = None

    def write(self, line):
        if line.get("kind") in ("measure", "warmup"):
            line.setdefault("sensors", sensors.summarize([]))
        self.last = line
        self.out.write(json.dumps({"campaign": self.campaign, "run_seq": self.run_seq,
                                   **sanitize(line)}, ensure_ascii=False) + "\n")
        self.out.flush()


def run_request(camp, eng, entry, request, kind, meta):
    matrix = camp.matrix
    engine = eng.engine
    content = content_for(camp.prompts, request["prompt"], request["nonce"])
    body = request_body(matrix, engine, entry["sampling"], content, request["seed"],
                        request.get("max_tokens"))
    headers = matrix["engines"][engine].get("headers")
    before = memwatch.rusage(eng.proc.pid)
    with memwatch.Sampler(eng.proc.pid, matrix["memory_period_s"]) as sampler:
        record = client.chat_stream("127.0.0.1", eng.port, body, headers,
                                    deadline_s=matrix["deadline_s"])
    sensor_summary = (camp.sensors.snapshot(record["t0_ns"],
                                            record["t0_ns"] + record["t_end_ns"])
                      if getattr(camp, "sensors", None) is not None else sensors.summarize([]))
    after = memwatch.rusage(eng.proc.pid)
    if record["status"] in (client.CONNECTION_LOST, client.STREAM_INCOMPLETE,
                            client.STREAM_ERROR) and not eng.alive():
        record["status"] = eng.failure_status()
    if record["status"] == client.HTTP_ERROR and record.get("http_status") == 503:
        error_body = record.get("error_body", "")
        error_text = (error_body if isinstance(error_body, str)
                      else json.dumps(error_body, ensure_ascii=False)).lower()
        if any(m in error_text for m in ADMISSION_MARKERS):
            # Admission refusal (bytes in flight, full queue): not an out-of-memory condition.
            record["status"] = REFUSED_BUSY
        elif any(m in error_text for m in OOM_MARKERS):
            record["status"] = OOM
    t0 = record["t0_ns"]
    line = {
        "kind": kind, **meta, "engine": engine, **request,
        "body_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
        "body_params": {k: v for k, v in body.items() if k != "messages"},
        "memory": {"before": before, "after": after,
                   # Samples kept, in ns since the request's t0.
                   "samples": [(t - t0, v) for t, v in sampler.samples]},
        **record, "sensors": sensor_summary,
    }
    if record["status"] == client.OK:
        try:
            line["ingest"] = ingest_proof(matrix, engine, eng.port, body, eng)
        except (OSError, http.client.HTTPException) as error:
            line["ingest"] = {"kind": matrix["engines"][engine]["ingest"],
                              "error": f"{type(error).__name__}: {error}"}
    camp.write(line)
    print(f"  {kind:7} {request['prompt']:16} {record['status']:17} "
          f"{record['t_end_ns'] / 1e9:8.1f} s", flush=True)
    return record["status"]


def nonce_probe(camp, eng, entry, meta, measure_meta):
    """Per-load cache probe (llmd, without a reuse counter).

    Same document, two nonces: A is cold (document never sent to this
    load), B differs only by the nonce. If the cache reused the
    document beyond the nonce, B's TTFT would collapse; the probe passes if
    TTFT(B) ≥ 0.8 × TTFT(A). The document is not the warmup one.
    """
    warmup_doc = entry["warmup"]["prompt"]
    doc = "tune-prose4k-1" if warmup_doc != "tune-prose4k-1" else "tune-code4k-1"
    ttfts = []
    for index in range(2):
        request = {"prompt": doc, "seed": None, "repeat": index, "max_tokens": 1,
                   "nonce": nonce(camp.matrix["seed"], entry["phase"], entry["block"],
                                  "nonce-probe", entry["config"], index),
                   "request_id": request_id(entry["phase"], entry["block"], entry["config"],
                                            f"nonce-probe-{doc}", None, index)}
        require_power(camp, **meta)
        status = run_request(camp, eng, entry, request, "probe", measure_meta)
        if status != client.OK:
            camp.write({"kind": "nonce_probe", **meta, "status": status, "passed": None})
            return status
        line = camp.last
        ttft = next((e["t_ns"] for e in line["events"]
                     if e.get("content_chars", 0) + e.get("reasoning_chars", 0) > 0), None)
        ttfts.append(ttft if ttft is not None else line["t_end_ns"])
    ratio = ttfts[1] / ttfts[0]
    camp.write({"kind": "nonce_probe", **meta, "doc": doc, "ttft_ns": ttfts,
                "ratio": round(ratio, 3), "passed": ratio >= 0.8})
    return client.OK


def argmax_check(camp, eng, entry):
    """Effective greedy (llama.cpp, which exposes logprobs): each chosen token
    is the top-1 of its distribution. Non-streamed 64-token request, outside measurement."""
    request = entry["requests"][0]
    content = content_for(camp.prompts, request["prompt"], request["nonce"])
    body = request_body(camp.matrix, eng.engine, entry["sampling"], content, request["seed"])
    body.update({"stream": False, "max_tokens": 64, "logprobs": True, "top_logprobs": 1})
    body.pop("stream_options", None)
    status, resp = client.http_json("127.0.0.1", eng.port, "POST", "/v1/chat/completions", body)
    try:
        steps = resp["choices"][0]["logprobs"]["content"]
    except (KeyError, IndexError, TypeError):
        return {"http_status": status, "error": "logprobs absents"}
    non_argmax = [i for i, step in enumerate(steps)
                  if step.get("top_logprobs")
                  and step["logprob"] < step["top_logprobs"][0]["logprob"] - 1e-6]
    return {"http_status": status, "tokens": len(steps), "non_argmax": non_argmax[:10]}


def skip_rest(camp, meta, pending, cause):
    for request in pending:
        camp.write({"kind": "measure", **meta, **request, "status": SKIPPED, "cause": cause})


def entry_meta(entry, attempt=None):
    meta = {key: entry[key] for key in ("phase", "block", "position", "config", "class",
                                        "sampling")}
    meta["entry_key"] = entry_key(entry)
    if attempt is not None:
        meta["attempt"] = attempt
    return meta


def entry_key(entry):
    return f"{entry['phase']}|{entry['block']}|{entry['config']}"


class SurvivingEngine(SystemExit):
    """An engine whose disappearance is not confirmed stops the campaign."""


def run_entry(camp, entry):
    """True if the entry is final, false if the infrastructure forces a resume."""
    config = entry["config_spec"]
    if config.get("unsupported"):
        for request in entry["requests"]:
            camp.write({"kind": "measure", **entry_meta(entry), **request,
                        "status": UNSUPPORTED, "reason": config["unsupported"]})
        return True
    # Even an old interleaved plan protects all long generations.
    pending = sorted(entry["requests"], key=lambda r: bool(r.get("ttft_only")))
    for attempt in range(MAX_ATTEMPTS):
        meta = entry_meta(entry, attempt)
        state = cooldown(camp.matrix, camp.sensors)
        if not wait_port_free(camp.matrix["port"]):
            skip_rest(camp, meta, pending, "port_busy")
            return False
        name = (f"{entry['phase']}-b{entry['block']}-{entry['config']}"
                f"-r{camp.run_seq}-a{attempt}").replace(":", "_")
        busy = wait_idle(camp.matrix, camp.sensors)
        power = require_power(camp, **meta)
        eng = None
        status, retry, probe_failed = None, False, False
        try:
            eng = Engine(camp.matrix, entry, camp.run_dir / "logs" / f"{name}.log")
            ready = eng.wait_ready(camp.matrix["load_timeout_s"])
            load = {"kind": "load", "time": time.time(), **meta, "argv": eng.argv, "env": eng.env,
                    "thermal_before": state, "power": power, **busy, "ready": ready,
                    "load_s": round((time.perf_counter_ns() - eng.started) / 1e9, 2),
                    "system_memory": memwatch.system_memory(), "log": str(eng.log_path)}
            if not ready:
                if eng.bind_failed():
                    load["status"], retry = "bind_failed", True
                elif not eng.alive() and eng.proc.returncode in (2, 3):
                    load["status"] = INVALID_CONFIG
                else:
                    load["status"] = eng.failure_status() if not eng.alive() else LOAD_FAILED
                camp.write(load)
                status = load["status"]
            else:
                camp.write(load)
                print(f"[{entry['phase']} b{entry['block']} p{entry['position']}] "
                      f"{entry['config']} ready in {load['load_s']} s", flush=True)
                measure_meta = {**meta, "thermal_before_load": state["throttled"]}
                require_power(camp, **meta)
                status = run_request(camp, eng, entry, entry["warmup"], "warmup", measure_meta)
                if status == client.OK and camp.matrix["engines"][eng.engine].get("nonce_probe"):
                    status = nonce_probe(camp, eng, entry, meta, measure_meta)
                while pending and status == client.OK:
                    require_power(camp, **meta)
                    status = run_request(camp, eng, entry, pending[0], "measure", measure_meta)
                    probe_failed = bool(pending[0].get("ttft_only")) and status != client.OK
                    pending.pop(0)
                if entry["phase"] == "validate" and status == client.OK and eng.engine == "llama":
                    require_power(camp, **meta)
                    camp.write({"kind": "argmax_check", **meta, **argmax_check(camp, eng, entry)})
                    # Material to prove the nature of the /tokenize reconstruction.
                    camp.write({"kind": "slots_probe", **meta,
                                "slots": client.http_json("127.0.0.1", eng.port, "GET",
                                                          "/slots")})
                final = {"kind": "unload", "time": time.time(), **meta,
                         "rusage": memwatch.rusage(eng.proc.pid), "power": power_state(),
                         "thermal_after": thermal(camp.sensors)}
                # vmmap is slow: after the measurements, engine still loaded.
                if eng.alive():
                    final["file_backed"] = memwatch.file_backed(eng.proc.pid)
                camp.write(final)
                validate_power(final["power"])
        finally:
            if eng is not None:
                gone = eng.stop()
                camp.write({"kind": "stopped", "time": time.time(), **meta, "group_gone": gone})
                if not gone:
                    raise SurvivingEngine(f"engine {entry['config']} still alive: campaign stopped")
        if probe_failed:
            skip_rest(camp, meta, pending, status)
            return True
        if not pending:
            return True
        # A timeout censors its request, a bind failure is retried; the
        # engine is reloaded for the rest. Any other failure closes the entry.
        if status not in (client.TIMEOUT,) and not retry:
            skip_rest(camp, meta, pending, status)
            return True
    skip_rest(camp, entry_meta(entry), pending, "max_attempts")
    return not retry


def run(run_dir):
    """The collector is stopped on every exit, including SystemExit."""
    def interrupted(signum, frame):
        raise SystemExit("campaign interrupted by SIGTERM; resume possible")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        with sensors.Sampler(pathlib.Path(run_dir) / "sensors.jsonl") as sampler:
            _run(run_dir, sampler)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _run(run_dir, sampler):
    """Run the current plan; idempotent resume (see the module header)."""
    run_dir = pathlib.Path(run_dir)
    plan_path = run_dir / "plan.json"
    plan_data = json.loads(plan_path.read_text())
    if not plan_data["entries"]:
        raise SystemExit("empty plan: no entry to measure")
    # The matrix is the one used to draw the plan: a tuning plan resumed after the
    # freeze stays tied to matrix.json, not to matrix.frozen.json.
    matrix_path = (run_dir / plan_data["matrix"] if plan_data["matrix"] == "matrix.frozen.json"
                   else HERE / "matrix.json")
    matrix = json.loads(matrix_path.read_text())
    prompts_path = run_dir / "prompts" / "prompts.json"
    manifest = json.loads(prompts_path.read_text())
    manifest["by_id"] = {p["id"]: p for p in manifest["prompts"]}
    hashes = {"plan_sha256": sha256_file(plan_path), "prompts_sha256": sha256_file(prompts_path),
              "matrix_sha256": sha256_file(matrix_path)}
    if hashes["matrix_sha256"] != plan_data["matrix_sha256"]:
        raise SystemExit("matrix modified since the plan was drawn")
    (run_dir / "logs").mkdir(exist_ok=True)
    results = run_dir / "results.jsonl"
    done, seen, run_seq = set(), {}, 1
    phases = set(plan_data["phases"])
    if results.exists():
        for line in read_results(results, repair_tail=True):
            if line.get("kind") == "run_start":
                run_seq = max(run_seq, line["run_seq"] + 1)
                overlap = phases & set(line.get("phases", []))
                if overlap and line["plan_sha256"] != hashes["plan_sha256"]:
                    raise SystemExit(f"plan differs for {sorted(overlap)}: resume refused")
                if line["prompts_sha256"] != hashes["prompts_sha256"]:
                    raise SystemExit("prompts.json modified since a previous run")
            elif line.get("kind") == "entry_done":
                done.add(line["entry_key"])
            elif "entry_key" in line:
                seen.setdefault(line["entry_key"], set()).add(line["run_seq"])
    campaign = hashes["plan_sha256"][:12]
    with open(results, "a", encoding="utf-8") as out:
        camp = Campaign(run_dir, matrix, manifest, out, campaign, run_seq)
        camp.sensors = sampler
        require_power(camp)
        camp.write({"kind": "run_start", "time": time.time(), "phases": sorted(phases),
                    **hashes, "resumed_entries": len(done & {entry_key(e) for e in
                                                               plan_data["entries"]}),
                    "collector_overhead_us": memwatch.collector_overhead(os.getpid()),
                    "system_memory": memwatch.system_memory()})
        for entry in plan_data["entries"]:
            key = entry_key(entry)
            if key in done:
                continue
            require_power(camp, **entry_meta(entry))
            for old in sorted(seen.get(key, ())):
                camp.write({"kind": "superseded", "entry_key": key, "superseded_run_seq": old})
            if run_entry(camp, entry):
                require_power(camp, **entry_meta(entry))
                camp.write({"kind": "entry_done", "time": time.time(), "entry_key": key})
            else:
                raise SystemExit(f"infrastructure unavailable for {key}: "
                                 "campaign stopped, resume possible")

    # A resume that is already complete succeeds, but a night without any successful
    # long generation cannot be presented as an executed campaign.
    rows = read_results(results)
    replaced = {(r["entry_key"], r["superseded_run_seq"]) for r in rows
                if r.get("kind") == "superseded"}
    keys = {entry_key(e) for e in plan_data["entries"]}
    if not any(r.get("kind") == "measure" and r.get("status") == client.OK
               and not r.get("ttft_only") and r.get("entry_key") in keys
               and (r.get("entry_key"), r.get("run_seq")) not in replaced for r in rows):
        raise SystemExit("empty night: no successful long measurement")


def freeze(run_dir):
    """Apply the selection rule to the **admissible** measurements of the `tune` phase.

    Per family: a candidate is kept if, for each prompt of its family, it has
    all the admissible repetitions of the plan (proofs and, for a
    speculative one, greedy identity with the AR reference `tune-ref:*`) and at least
    one value of the metric (exact for throughput). Score = geometric mean, over these prompts, of the
    median of the metric; the best replaces the default (first candidate)
    only if it beats it by more than `tie_margin`. A family with no admissible
    candidate stops the freeze: no evaluation starts from an unmeasured setting.
    """
    import analyze  # tokenizer HF : venv MLX requis

    run_dir = pathlib.Path(run_dir)
    matrix = json.loads((HERE / "matrix.json").read_text())
    plan_data = json.loads((run_dir / "plan-tune.json").read_text())
    expected_reps = {}
    for entry in plan_data["entries"]:
        for request in entry["requests"]:
            if request.get("ttft_only"):
                continue
            key = (entry["config"], request["prompt"])
            expected_reps[key] = expected_reps.get(key, 0) + 1
    tune_rows = [r for r in analyze.load(run_dir)[0]
                 if r.get("phase") == "tune" and not r.get("ttft_only")]
    references = {(r["config"],) + analyze.request_key(r): r for r in tune_rows
                  if r["config"].startswith("tune-ref:")}
    rows = [r for r in tune_rows if r["config"].startswith("tune:")]
    values, admissible, only_identity = {}, {}, {}
    for row in rows:
        # Request excluded only by its greedy identity (status ok, all the
        # other proofs true): real divergence from the AR, not a defect.
        family = row["config"].split(":")[1]
        spec = matrix["tuning"][family]
        checks = row.get("proofs") or {}
        others_ok = all(checks.get(k) is True for k in
                        ("usage", "output", "prompt_tokens", "ids", "no_reuse"))
        m = row.get("m") or {}
        ref = references.get((f"tune-ref:{spec.get('reference')}",) + analyze.request_key(row))
        if (row.get("status") == client.OK and others_ok
                and checks.get("greedy_identity") is False
                and m.get("exact") is True and m.get("delivery_tok_s") is not None
                and ref is not None and ref.get("admissibility") == "admissible"):
            only_identity[row["config"]] = only_identity.get(row["config"], 0) + 1
        if row.get("admissibility") != "admissible":
            continue
        key = (row["config"], row["prompt"])
        admissible[key] = admissible.get(key, 0) + 1
        family = row["config"].split(":")[1]
        metric = matrix["tuning"][family]["metric"]
        m = row.get("m") or {}
        if m.get(metric) is None or (metric == "delivery_tok_s" and not m.get("exact")):
            continue
        values.setdefault(row["config"], {}).setdefault(row["prompt"], []).append(m[metric])
    report, failures = {}, []
    for family, spec in matrix["tuning"].items():
        lower = spec["metric"] != "delivery_tok_s"
        scores = {}
        for index in range(len(spec["candidates"])):
            config = f"tune:{family}:{index}"
            per_prompt = values.get(config, {})
            # All planned repetitions admissible (proofs and identity),
            # and at least one metric value per prompt.
            complete = all(admissible.get((config, p), 0) == expected_reps.get((config, p), -1)
                           and per_prompt.get(p) for p in spec["prompts"])
            if complete:
                scores[index] = analyze.geomean_of_medians(per_prompt)
        if not scores:
            # All candidates fully measured but diverging from the AR: the
            # tuning is impossible, not the measurement. The engine's documented
            # default is kept without tuning; in evaluation, each request
            # stays subject to greedy identity. Any other case stops the freeze.
            planned = {i: sum(n for (c, _), n in expected_reps.items()
                              if c == f"tune:{family}:{i}")
                       for i in range(len(spec["candidates"]))}
            divergent = all(only_identity.get(f"tune:{family}:{i}", 0) == planned[i] > 0
                            for i in planned)
            if not divergent:
                failures.append(family)
                report[family] = {"metric": spec["metric"], "scores": {}, "winner": None}
                continue
            report[family] = {"metric": spec["metric"], "scores": {}, "winner": 0,
                              "value": spec["candidates"][0], "default_admissible": False,
                              "reason": "no candidate identical to the AR: engine default "
                                        "kept without tuning"}
            for config in matrix["configs"].values():
                if family in config.get("slots", {}):
                    config["slots"][family] = spec["candidates"][0]
            continue
        best = (min if lower else max)(scores, key=scores.get)
        default = scores.get(0)
        winner = best
        if default is not None and abs(scores[best] / default - 1) <= matrix["tie_margin"]:
            winner = 0
        report[family] = {"metric": spec["metric"], "scores": scores, "winner": winner,
                          "value": spec["candidates"][winner],
                          "default_admissible": default is not None}
        for config in matrix["configs"].values():
            if family in config.get("slots", {}):
                config["slots"][family] = spec["candidates"][winner]
    (run_dir / "freeze.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if failures:
        raise SystemExit(f"freeze impossible, no admissible candidate : {failures}")
    (run_dir / "matrix.frozen.json").write_text(json.dumps(matrix, indent=1))


def reuse_freeze(run_dir, old_path):
    """Takes over only the slots written by freeze, on the current protocol."""
    old_path = pathlib.Path(old_path)
    raw = old_path.read_bytes()
    old = json.loads(raw)
    matrix = json.loads((HERE / "matrix.json").read_text())
    for name, config in old["configs"].items():
        slots = {family: value for family, value in config.get("slots", {}).items()
                 if family in old["tuning"]}
        if name not in matrix["configs"]:
            raise SystemExit(f"frozen configuration gone : {name}")
        for family, value in slots.items():
            if family not in matrix["configs"][name].get("slots", {}) or family not in matrix["tuning"]:
                raise SystemExit(f"frozen setting gone : {name}/{family}")
            if not value:
                raise SystemExit(f"unfrozen setting : {name}/{family}")
            matrix["configs"][name]["slots"][family] = value
    matrix["reuse_freeze_sha256"] = hashlib.sha256(raw).hexdigest()
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # An existing freeze may already be tied to a plan: never replace it.
    with (run_dir / "matrix.frozen.json").open("x") as out:
        out.write(json.dumps(matrix, indent=1))


def _reuse_freeze_check():
    import tempfile
    from unittest.mock import patch

    current, _ = load_matrix()
    old = json.loads(json.dumps(current))
    old["phases"] = {}
    old["cooldown_min_s"] = -1
    for config in old["configs"].values():
        config["args"] = ["old argument to ignore"]
        for family in config.get("slots", {}):
            config["slots"][family] = old["tuning"][family]["candidates"][-1]
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        source = root / "old.json"
        source.write_text(json.dumps(old))
        with patch.object(sys, "argv", ["run_matrix.py", "reuse-freeze", str(root / "new"), str(source)]):
            main()
        got = json.loads((root / "new/matrix.frozen.json").read_text())
        expected = json.loads(json.dumps(current))
        for name, config in old["configs"].items():
            if "slots" in config:
                expected["configs"][name]["slots"] = config["slots"]
        expected["reuse_freeze_sha256"] = sha256_file(source)
        assert got == expected and got["phases"]["eval-S"]["prompt_sets"]
        original = (root / "new/matrix.frozen.json").read_bytes()
        try:
            reuse_freeze(root / "new", source)
            raise AssertionError("existing freeze replaced")
        except FileExistsError:
            pass
        assert (root / "new/matrix.frozen.json").read_bytes() == original
        old["configs"]["disparue"] = {"slots": {"sar-mtp": {"env": {}}}}
        source.write_text(json.dumps(old))
        try:
            reuse_freeze(root / "refused", source)
            raise AssertionError("vanished configuration accepted")
        except SystemExit as error:
            assert "frozen configuration gone" in str(error)
        assert not (root / "refused").exists()


def capture(argv):
    try:
        out = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=60)
        # llama-server --version writes to stderr.
        return (out.stdout.strip() or out.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as error:
        return repr(error)


def binary(name_or_path):
    """Resolved path and sha256 of the binary actually executed."""
    found = shutil.which(str(name_or_path))
    if not found:
        return {"path": str(name_or_path), "missing": True}
    real = os.path.realpath(found)
    return {"path": real, "sha256": sha256_file(real)}


def environment(run_dir, name):
    venv = config_path("MLX_VENV")
    packages = sorted(p.name.removesuffix(".dist-info")
                      for p in (venv / "lib/python3.12/site-packages").glob("*.dist-info"))
    info = {
        "time": time.time(),
        "hw_model": capture(["sysctl", "-n", "hw.model"]),
        "cpu": capture(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memsize": capture(["sysctl", "-n", "hw.memsize"]),
        "sw_vers": capture(["sw_vers"]),
        "power": power_state(),
        "mlx_checkpoint": str(config_path("MLX_CKPT")),
        "thermal": thermal(),
        "macmon": capture(["macmon", "--version"]),
        "llama_server": capture(["llama-server", "--version"]),
        "brew": capture(["brew", "list", "--versions", "llama.cpp", "llmd"]),
        "binaries": {"llama-server": binary("llama-server"), "llmd": binary("llmd"),
                     "saragossa": binary(config_path("SARAGOSSA_BIN")),
                     "mlx_python": binary(venv / "bin/python")},
        "mlx_venv_packages": packages,
        "saragossa_commit": capture(["/usr/bin/git", "-C", str(HERE), "rev-parse", "HEAD"]),
        "saragossa_dirty": capture(["/usr/bin/git", "-C", str(HERE), "status", "--porcelain"]),
        "rustc": capture(["rustc", "--version"]),
        "engine_env_keys": sorted(engine_env({})),
        "system_memory": memwatch.system_memory(),
    }
    path = pathlib.Path(run_dir) / f"env-{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"{path} already exists: an environment is never overwritten")
    path.write_text(json.dumps(sanitize(info), indent=1))
    print(json.dumps(sanitize(info), indent=1))


def _self_check():
    import night_checks

    night_checks._self_check()
    _operations_check()
    _power_run_check()
    _orphan_check()
    _reuse_freeze_check()
    _thermal_check()
    _entry_check()
    _cli_check()
    _ingest_failure_check()
    _request_failure_check()
    _plan_check()
    a = nonce(1, "a", 0, "p", None, 0)
    assert a == nonce(1, "a", 0, "p", None, 0) and a != nonce(1, "a", 0, "p", None, 1)
    assert a != nonce(1, "a", 0, "p", 11, 0) and len(a) == 16 and a.isdigit()
    matrix, _ = load_matrix()
    for phase, spec in matrix["phases"].items():
        assert spec["class"] in matrix["classes"], phase
        for config in [] if spec["configs"] == "tuning" else spec["configs"]:
            assert config in matrix["configs"], (phase, config)
    for config_id, config in matrix["configs"].items():
        assert config["engine"] in matrix["engines"], config_id
        for slot in config.get("slots", {}):
            assert slot in matrix["tuning"], (config_id, slot)
    for family, spec in matrix["tuning"].items():
        assert family in matrix["configs"][spec["probe"]]["slots"], family
    spec = resolve(matrix, "llkm-mtp")
    assert spec["args"] == ["-b", "2048", "-ub", "512", "--spec-draft-n-max", "3"], spec
    spec = resolve(matrix, "sar-mtp", ("sar-mtp", {"env": {"SARAGOSSA_RUST_MTP_MAX_DRAFT": "3"}}))
    assert spec["env"] == {"SARAGOSSA_RUST_MTP_MAX_DRAFT": "3"}
    assert len(list(tuning_entries(matrix))) == sum(
        len(f["candidates"]) for f in matrix["tuning"].values())
    body = request_body(matrix, "mlx", "sampled", "x", 7)
    assert "seed" not in body and body["top_k"] == 20 and body["top_p"] == 1.0
    body = request_body(matrix, "saragossa", "greedy", "x", None)
    assert body["temperature"] == 0 and "seed" not in body
    env = engine_env({"X": "1"})
    assert env["X"] == "1" and env["HF_HUB_OFFLINE"] == "1"
    assert not set(env) - {"PATH", "HOME", "TMPDIR", "USER", "LANG", "HF_HUB_OFFLINE",
                           "TRANSFORMERS_OFFLINE", "BENCH_ENV", "X"} - set(config_paths())
    assert env["MODELS"] == config_paths()["MODELS"]
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        assert not port_free(busy.getsockname()[1])


def _thermal_check():
    """Optional sensors, real wait and recorded version, without a real process."""
    import contextlib
    import io
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    sensors._thermal_check()
    sensors._idle_check()
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds + 0.5

    with (patch.object(time, "monotonic", side_effect=lambda: clock[0]),
          patch.object(time, "sleep", side_effect=sleep) as pause,
          patch(__name__ + ".thermal", return_value={"throttled": False, "pressure": 4})):
        assert cooldown({"cooldown_min_s": 2, "cooldown_max_s": 30})["waited_s"] == 2.5
        pause.assert_called_once_with(2)
    with (tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()),
          patch(__name__ + ".config_path", return_value=pathlib.Path(tmp)),
          patch(__name__ + ".capture", side_effect=lambda argv: " ".join(argv)),
          patch(__name__ + ".power_state", return_value={"on_ac": True}),
          patch(__name__ + ".binary", return_value={}),
          patch(__name__ + ".engine_env", return_value={}),
          patch(__name__ + ".thermal", return_value={}),
          patch.object(memwatch, "system_memory", return_value={})):
        environment(tmp, "test")
        recorded = json.loads((pathlib.Path(tmp) / "env-test.json").read_text())
        assert recorded["macmon"] == "macmon --version"
        assert recorded["power"] == {"on_ac": True} and recorded["mlx_checkpoint"] == tmp


def _operations_check():
    """Clock, power, collector and shutdown tested without hardware or engine."""
    import contextlib
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    for mode in ("powermode", "lowpowermode"):
        for source, value, blocked in (("AC Power", "0", False), ("Battery Power", "0", True),
                                       ("AC Power", "1", True), ("AC Power", "2", False)):
            lines = []
            with patch.object(sensors, "pmset", side_effect=[(source, None), (f" {mode} {value}", None)]):
                try:
                    state = require_power(SimpleNamespace(write=lines.append))
                except SystemExit as error:
                    assert blocked and "can be resumed" in str(error)
                else:
                    assert not blocked and state["on_ac"]
            assert len(lines) == 1 and lines[0]["kind"] == "power"
    for error in (FileNotFoundError("pmset"), subprocess.TimeoutExpired("pmset", 3),
                  subprocess.CalledProcessError(1, "pmset")):
        with (patch.object(subprocess, "run", side_effect=error),
              patch.object(sensors, "soc_sensors", return_value={}),
              patch.object(sensors, "thermal_pressure", return_value=None)):
            assert thermal()["error"] and not thermal()["throttled"]
            state = require_power(SimpleNamespace(write=lambda row: None))
            assert state["on_ac"] is None and state["low_power"] is None and len(state["errors"]) == 2
    with patch.object(subprocess, "run", return_value=SimpleNamespace(stdout="")) as call:
        pmset("batt")
        assert call.call_args.kwargs["timeout"] == 3 and call.call_args.kwargs["check"]
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    with (patch.object(time, "monotonic", side_effect=lambda: clock[0]),
          patch.object(time, "sleep", side_effect=sleep)):
        with patch(__name__ + ".thermal", side_effect=[{"throttled": True}, {"throttled": False}]) as read:
            assert cooldown({"cooldown_min_s": 2, "cooldown_max_s": 30})["waited_s"] == 17
            assert read.call_count == 2
        for mode in ({}, {"cooldown_mode": "fixed"}):
            with patch(__name__ + ".thermal", return_value={"throttled": True, "gpu_temp_c": 20}):
                assert cooldown({"cooldown_min_s": 2, "cooldown_max_s": 5, **mode})["waited_s"] == 17
        matrix = {"cooldown_min_s": 2, "cooldown_max_s": 5,
                  "cooldown_mode": "sensor", "cooldown_target_gpu_c": 45}
        with patch(__name__ + ".thermal", side_effect=[{"throttled": False, "gpu_temp_c": t}
                                                      for t in (50, 46, 45)]):
            assert cooldown(matrix)["waited_s"] == 4
        matrix.pop("cooldown_target_gpu_c")
        with patch(__name__ + ".thermal", side_effect=[{"throttled": False, "gpu_temp_c": t}
                                                      for t in (46, 45)]):
            assert cooldown(matrix)["waited_s"] == 3
        with patch(__name__ + ".thermal", return_value={"throttled": False, "gpu_temp_c": 60}):
            assert cooldown(matrix)["waited_s"] == 5
        with patch(__name__ + ".thermal", return_value={"throttled": False, "gpu_temp_c": None}):
            assert cooldown(matrix)["waited_s"] == 2
    for error in (SystemExit("stop"), SurvivingEngine("survivor"), RuntimeError("failure")):
        manager = Mock(__enter__=Mock(return_value=None), __exit__=Mock(return_value=False))
        with patch.object(sensors, "Sampler", return_value=manager), patch(__name__ + "._run", side_effect=error):
            try:
                run("test")
            except type(error):
                pass
            else:
                raise AssertionError("exception swallowed")
        manager.__exit__.assert_called_once()
    manager = Mock(__enter__=Mock(return_value=None), __exit__=Mock(return_value=False))
    with (patch.object(sensors, "Sampler", return_value=manager),
          patch.object(signal, "signal", return_value="previous") as handler,
          patch(__name__ + "._run", side_effect=lambda *_: handler.call_args.args[1](signal.SIGTERM, None))):
        try:
            run("test")
            raise AssertionError("SIGTERM ignored")
        except SystemExit as error:
            assert "SIGTERM" in str(error)
    manager.__exit__.assert_called_once()
    assert handler.call_args.args == (signal.SIGTERM, "previous")
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp) / "plan.json").write_text('{"entries": []}')
        with patch.object(sensors, "Sampler", return_value=contextlib.nullcontext(None)):
            try:
                run(tmp)
                raise AssertionError("empty night accepted")
            except SystemExit as error:
                assert "empty plan" in str(error)


def _power_run_check():
    import contextlib
    import io
    import tempfile
    from unittest.mock import Mock, patch

    good = {"on_ac": True, "low_power": False}
    bad = {"on_ac": False, "low_power": True}
    for fail_at in range(7):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            matrix = {"port": 0, "load_timeout_s": 1, "engines": {"test": {}}}
            (root / "matrix.frozen.json").write_text(json.dumps(matrix))
            entries = [{"phase": "test", "block": 0, "position": i, "config": str(i),
                        "class": "S", "sampling": "greedy", "config_spec": {},
                        "warmup": {"prompt": "warm"}, "requests": [{"prompt": "long"}]}
                       for i in range(2)]
            (root / "plan.json").write_text(json.dumps({"matrix": "matrix.frozen.json",
                "phases": ["test"], "entries": entries,
                "matrix_sha256": sha256_file(root / "matrix.frozen.json")}))
            (root / "prompts").mkdir()
            (root / "prompts/prompts.json").write_text('{"prompts": []}')
            eng = Mock(argv=[], env={}, started=0, log_path="test.log", engine="test")
            eng.wait_ready.return_value = eng.alive.return_value = eng.stop.return_value = True

            def measure(camp, eng, entry, request, kind, meta):
                camp.write({"kind": kind, **meta, **request, "status": client.OK})
                return client.OK

            with (patch.object(sensors, "Sampler", return_value=contextlib.nullcontext(None)),
                  patch(__name__ + ".power_state", side_effect=[good]*fail_at + [bad] + [good]*20) as power,
                  patch(__name__ + ".Engine", return_value=eng) as engine,
                  patch(__name__ + ".cooldown", return_value={"throttled": False}),
                  patch(__name__ + ".thermal", return_value={}),
                  patch(__name__ + ".wait_port_free", return_value=True),
                  patch(__name__ + ".wait_idle", return_value={"busy_wait_s": 0, "machine_busy": False}),
                  patch(__name__ + ".run_request", side_effect=measure),
                  patch.object(memwatch, "collector_overhead", return_value=0),
                  patch.object(memwatch, "system_memory", return_value={}),
                  patch.object(memwatch, "rusage", return_value={}),
                  patch.object(memwatch, "file_backed", return_value={}),
                  contextlib.redirect_stdout(io.StringIO())):
                try:
                    run(root)
                    raise AssertionError("power ignored")
                except SystemExit as error:
                    assert "power" in str(error)
                first = read_results(root / "results.jsonl")
                assert not any(r["kind"] == "entry_done" for r in first)
                assert sum(r["kind"] == "load" for r in first) == int(fail_at >= 3)
                assert sum(r["kind"] == "warmup" for r in first) == int(fail_at >= 4)
                assert sum(r["kind"] == "measure" for r in first) == int(fail_at >= 5)
                assert engine.call_count == int(fail_at >= 3)
                assert eng.stop.call_count == engine.call_count
                power.side_effect = None
                power.return_value = good
                run(root)
                assert engine.call_count == 2 + int(fail_at >= 3)
                rows = read_results(root / "results.jsonl")
                assert sum(r["kind"] == "entry_done" for r in rows) == 2
                assert sum(r["kind"] == "measure" for r in rows) == 2 + int(fail_at >= 5)
                if fail_at >= 3:
                    key = entry_key(entries[0])
                    assert any(r["kind"] == "superseded" and r["entry_key"] == key
                               and r["superseded_run_seq"] == 1 for r in rows)
                    assert sum(r["kind"] == "warmup" and r["entry_key"] == key
                               and r["run_seq"] == 2 for r in rows) == 1


def _orphan_check():
    """Interruption as soon as the constructor returns, and construction failure."""
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    entry = {"phase": "test", "block": 0, "position": 0, "config": "test",
             "class": "S", "sampling": "greedy", "config_spec": {}, "requests": []}
    camp = SimpleNamespace(matrix={"port": 0, "load_timeout_s": 1}, sensors=None,
                           run_dir=pathlib.Path("."), run_seq=1, write=Mock())
    eng = Mock()
    eng.stop.return_value = True
    previous = sys.gettrace()

    def interrupt(frame, event, arg):
        if frame.f_code is run_entry.__code__ and event == "line" and frame.f_locals.get("eng") is eng:
            raise SystemExit("interruption after construction")
        return interrupt

    with (patch(__name__ + ".cooldown"), patch(__name__ + ".wait_idle"),
          patch(__name__ + ".wait_port_free", return_value=True),
          patch(__name__ + ".require_power"), patch(__name__ + ".Engine", return_value=eng) as factory):
        try:
            sys.settrace(interrupt)
            run_entry(camp, entry)
            raise AssertionError("interruption not exercised")
        except SystemExit as error:
            assert "interruption after construction" in str(error)
        finally:
            sys.settrace(previous)
        eng.stop.assert_called_once()
        factory.side_effect = OSError("construction impossible")
        try:
            run_entry(camp, entry)
            raise AssertionError("failed construction accepted")
        except OSError as error:
            assert str(error) == "construction impossible"
        eng.stop.assert_called_once()


def _entry_check():
    """Port failure replayed, final closures and timestamps, simulated engines."""
    import contextlib
    import io
    import tempfile
    from unittest.mock import Mock, patch

    for case in ("port_busy", "bind_failed", "ok", "load_failed", "timeout", "unsupported", "probe_error", "probe_timeout"):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            matrix = {"port": 0, "load_timeout_s": 1}
            (root / "matrix.frozen.json").write_text(json.dumps(matrix))
            request = {"prompt": "p"}
            entry = {"phase": "test", "block": 0, "position": 0, "config": "c",
                     "class": "S", "sampling": "greedy", "config_spec": {},
                     "warmup": request, "requests": [request, request]}
            if case in ("probe_error", "probe_timeout"):
                entry["requests"] = [{"prompt": "short", "ttft_only": True},
                                     {"prompt": "long1"}, {"prompt": "long2"},
                                     {"prompt": "short2", "ttft_only": True}]
            if case == "unsupported":
                entry["config_spec"]["unsupported"] = "indisponible"
            (root / "plan.json").write_text(json.dumps({
                "matrix": "matrix.frozen.json", "phases": ["test"], "entries": [entry],
                "matrix_sha256": sha256_file(root / "matrix.frozen.json")}))
            (root / "prompts").mkdir()
            (root / "prompts/prompts.json").write_text('{"prompts": []}')
            eng = Mock(argv=[], env={}, started=0, log_path="test.log", engine="test")
            eng.wait_ready.return_value = case in ("ok", "timeout", "probe_error", "probe_timeout")
            eng.bind_failed.return_value = case == "bind_failed"
            eng.stop.return_value = True
            eng.alive.return_value = True
            # The real measurements are replaced; neither Engine nor a subprocess is ever launched.
            matrix["engines"] = {"test": {}}
            measured = []

            def simulate(camp, engine, entry, request, kind, meta):
                status = (client.TIMEOUT if case == "timeout" or
                          (case == "probe_timeout" and request.get("ttft_only")) else
                          client.STREAM_ERROR if request.get("ttft_only") else client.OK)
                if kind == "measure":
                    measured.append(request["prompt"])
                camp.write({"kind": kind, **meta, **request, "status": status})
                return status

            with (patch.object(sensors, "Sampler", return_value=contextlib.nullcontext(None)),
                  patch(__name__ + ".power_state", return_value={"on_ac": True, "low_power": False}),
                  patch(__name__ + ".wait_idle", return_value={"busy_wait_s": 2, "machine_busy": False}),
                  patch(__name__ + ".Engine", return_value=eng) as engine,
                  patch(__name__ + ".cooldown", return_value={"throttled": False}),
                  patch(__name__ + ".thermal", return_value={}),
                  patch(__name__ + ".wait_port_free", return_value=case != "port_busy"),
                  patch(__name__ + ".run_request", side_effect=simulate),
                  patch.object(memwatch, "collector_overhead", return_value=0),
                  patch.object(memwatch, "system_memory", return_value={}),
                  patch.object(memwatch, "rusage", return_value={}),
                  patch.object(memwatch, "file_backed", return_value={}),
                  patch.object(time, "time", return_value=123.5),
                  contextlib.redirect_stdout(io.StringIO())):
                # Minimal matrix valid for this plan, independent of the repository's assertions.
                (root / "matrix.frozen.json").write_text(json.dumps(matrix))
                data = json.loads((root / "plan.json").read_text())
                data["matrix_sha256"] = sha256_file(root / "matrix.frozen.json")
                (root / "plan.json").write_text(json.dumps(data))
                def execute():
                    try:
                        run(root)
                    except SystemExit as error:
                        if case in ("port_busy", "bind_failed"):
                            assert "resume possible" in str(error)
                        else:
                            assert case in ("load_failed", "timeout", "unsupported") and "empty night" in str(error)
                    else:
                        assert case in ("ok", "probe_error", "probe_timeout")
                execute()
                first = list(read_results(root / "results.jsonl"))
                execute()
                lines = list(read_results(root / "results.jsonl"))
            retry = case in ("port_busy", "bind_failed")
            assert sum(r["kind"] == "entry_done" for r in lines) == (0 if retry else 1), case
            assert any(r["kind"] == "superseded" for r in lines) == retry, case
            if case == "port_busy":
                engine.assert_not_called()
            elif case == "bind_failed":
                assert engine.call_count == 2 * MAX_ATTEMPTS
            else:
                assert engine.call_count == (0 if case == "unsupported" else
                                             MAX_ATTEMPTS if case == "timeout" else 1)
            for row in first:
                if row["kind"] in ("load", "unload", "stopped", "entry_done"):
                    assert row["time"] == 123.5, row
            if case in ("probe_error", "probe_timeout"):
                assert measured == ["long1", "long2", "short"]
                assert [r["status"] for r in first if r["kind"] == "measure"] == [
                    client.OK, client.OK,
                    client.STREAM_ERROR if case == "probe_error" else client.TIMEOUT, SKIPPED]
            for row in first:
                if row["kind"] == "unload":
                    assert row["power"]["on_ac"]
                if row["kind"] == "load":
                    assert row["busy_wait_s"] == 2 and not row["machine_busy"]
                    assert row["power"]["on_ac"]
            if case == "ok":
                assert {r["kind"] for r in first} >= {"load", "unload", "stopped", "entry_done"}


def _cli_check():
    """The commands, resume included, run no self-test of the current matrix."""
    import contextlib
    import io
    from unittest.mock import patch

    for argv, target in ((["run", "test"], "run"), (["plan", "test", "eval-S"], "plan"),
                         (["freeze", "test"], "freeze"), (["env", "test", "nom"], "environment"),
                         ([], None)):
        with (patch.object(sys, "argv", ["run_matrix.py", *argv]),
              patch(__name__ + ".run") as run_mock,
              patch(__name__ + ".plan") as plan_mock,
              patch(__name__ + ".freeze") as freeze_mock,
              patch(__name__ + ".environment") as env_mock,
              patch(__name__ + "._self_check") as check,
              patch(__name__ + "._freeze_check") as freeze_check,
              patch(__name__ + "._freeze_missing_proof_check") as missing_check,
              contextlib.redirect_stdout(io.StringIO())):
            main()
        assert [c.call_count for c in (check, freeze_check, missing_check)] == [int(not argv)] * 3
        for name, call in (("run", run_mock), ("plan", plan_mock),
                           ("freeze", freeze_mock), ("environment", env_mock)):
            assert call.call_count == int(name == target)


def _ingest_failure_check():
    """An HTTP proof failure keeps the measurement and lets the next one through."""
    import contextlib
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    lines = []
    matrix, _ = load_matrix()
    matrix["engines"]["llama"]["ingest"] = "server_reconstruction"
    camp = SimpleNamespace(matrix=matrix, prompts={}, write=lines.append)
    eng = SimpleNamespace(engine="llama", proc=SimpleNamespace(pid=0), port=0)
    request = {"prompt": "p", "nonce": "n", "seed": None}
    record = {"status": client.OK, "t0_ns": 0, "t_end_ns": 1, "content": "done"}
    for error in (OSError("connexion perdue"), http.client.IncompleteRead(b"")):
        for endpoint in (0, 1):
            replies = [(200, {"prompt": "x"})] * endpoint + [error]
            with (patch(__name__ + ".content_for", return_value="x"),
                  patch.object(memwatch, "rusage", return_value={}),
                  patch.object(memwatch, "Sampler", side_effect=lambda *args: contextlib.nullcontext(
                      SimpleNamespace(samples=[]))),
                  patch.object(client, "chat_stream", side_effect=lambda *args, **kwargs: dict(record)),
                  patch.object(client, "http_json", side_effect=replies + [
                      (200, {"prompt": "x"}), (200, {"tokens": [1, 2]})]),
                  contextlib.redirect_stdout(io.StringIO())):
                for _ in range(2):
                    assert run_request(camp, eng, {"sampling": "greedy"}, request,
                                       "measure", {}) == client.OK
            assert lines[-2]["content"] == "done" and lines[-2]["status"] == client.OK
            assert lines[-2]["ingest"] == {"kind": "server_reconstruction",
                                           "error": f"{type(error).__name__}: {error}"}
            assert lines[-1]["ingest"]["prompt_tokens"] == 2


def _plan_check():
    """Disjoint plan, nonce pairing and historical plans unchanged."""
    import contextlib
    import io
    import tempfile

    from prompts import CHAT, DOCS

    matrix, _ = load_matrix()
    spec = matrix["phases"]["eval-S"]
    sets = spec["prompt_sets"]
    assert sets[0] == matrix["classes"]["S"]["prompts"]
    assert len(set(p for group in sets for p in group)) == 36
    known = set(CHAT) | {p for p, *_ in DOCS}
    for group in sets:
        assert len(group) == 12 and set(group) <= known
        assert sum(p.startswith("chat-") for p in group) == 6
        assert sum(p.startswith("code4k-") for p in group) == 3
        assert sum(p.startswith("prose4k-") for p in group) == 3
    # Fingerprints of the entries before the sets and TTFT probes were added.
    # The published matrix fingerprint changes, not the content of these entries.
    historical = {
        "validate": "e8e8191d673dfd4f1ad7ac57b8b7829fe622947d96048067a3ed3ea36acad245",
        "tune": "f27e730f3ac4989a2ef56580735f2b6e36d8f659788fb434470e0fd4f5b4d673",
        "eval-M": "0a11cf0290c56eb507decc266aff858ef1a9b03baece71b75ac6fee9af6b5516",
        "eval-L": "adbf03ca55a0e45863a334454e20585cf0961ee0069e4faf1512148eab5a41aa",
        "sampled-S": "7fe73e1fdd2c723fc3fcdd47b0503d6ef86b2e9bb78e343f1a6a3ab535e8a171",
    }
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        root = pathlib.Path(tmp)
        for phase, expected in historical.items():
            plan(root, [phase])
            entries = json.loads((root / "plan.json").read_text())["entries"]
            assert hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest() == expected
        plan(root, ["eval-S"])
        first = (root / "plan.json").read_bytes()
        plan(root, ["eval-S"])
        assert first == (root / "plan.json").read_bytes()
        entries = json.loads(first)["entries"]
        nonces = {}
        ids = set()
        for entry in entries:
            block = entry["block"]
            normal = [r for r in entry["requests"] if not r.get("ttft_only")]
            short = [r for r in entry["requests"] if r.get("ttft_only")]
            assert len(normal) == 12 and {r["prompt"] for r in normal} == set(sets[block])
            assert len(short) == (6 * spec["ttft_repeats"]["n"] if entry["config"] in spec["ttft_repeats"]["configs"] else 0)
            if short:
                for p in (p for p in sets[block] if is_4k(p)):
                    assert {r["repeat"] for r in short if r["prompt"] == p} == set(range(1, spec["ttft_repeats"]["n"] + 1))
                assert entry["requests"] == normal + short
                assert len({r["prompt"] for r in short[:6]}) > 1
            for r in entry["requests"]:
                assert r["request_id"] not in ids
                ids.add(r["request_id"])
                key = (block, r["prompt"], r["seed"], r["repeat"])
                assert nonces.setdefault(key, r["nonce"]) == r["nonce"]
                if r.get("ttft_only"):
                    assert is_4k(r["prompt"]) and r["max_tokens"] == 8
                    body = request_body(matrix, entry["config_spec"]["engine"],
                                        entry["sampling"], "x", r["seed"], r["max_tokens"])
                    assert body["max_tokens"] == 8
                else:
                    assert "max_tokens" not in r and r["repeat"] == 0
        assert len(set(nonces.values())) == len(nonces)
        # The absence of both fields also restores the old five-block eval-S.
        legacy = json.loads(json.dumps(matrix))
        legacy["phases"]["eval-S"].pop("prompt_sets")
        legacy["phases"]["eval-S"].pop("ttft_repeats")
        legacy["phases"]["eval-S"]["blocks"] = 5
        (root / "matrix.frozen.json").write_text(json.dumps(legacy))
        plan(root, ["eval-S"])
        old_entries = json.loads((root / "plan.json").read_text())["entries"]
        assert hashlib.sha256(json.dumps(old_entries, sort_keys=True).encode()).hexdigest() == (
            "8d90350db66f7cf7d0cdfdb436a8608fc7acc13a02cd862fa18157c23118dd88")
        legacy["classes"]["S"]["warmup_max_tokens"] = 17
        legacy["phases"].pop("eval-L-mlx")
        (root / "matrix.frozen.json").write_text(json.dumps(legacy))
        plan(root, ["eval-S", "eval-L-mlx"])
        new_entries = json.loads((root / "plan.json").read_text())["entries"]
        assert all(e["warmup"]["max_tokens"] == 17 for e in new_entries if e["phase"] == "eval-S")
        assert {e["config"] for e in new_entries if e["phase"] == "eval-L-mlx"} == {
            "sar-ar", "sar-mtp", "sar-dflash", "mlx-ar"}
        assert json.loads((root / "matrix.frozen.json").read_text()) == legacy
        # An inconsistent length is refused before any write of the plan.
        spec["prompt_sets"] = sets[:-1]
        (root / "matrix.frozen.json").write_text(json.dumps(matrix))
        last = (root / "plan.json").read_bytes()
        try:
            plan(root, ["eval-S"])
            raise AssertionError("inconsistent prompt_sets accepted")
        except ValueError as error:
            assert "prompt_sets" in str(error)
        assert last == (root / "plan.json").read_bytes()


def _request_failure_check():
    """An HTTP refusal keeps the request body and stays recordable."""
    import contextlib
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    body = {"model": "m", "messages": [], "seed": 7}
    lines = []
    camp = SimpleNamespace(matrix={"engines": {"saragossa": {}}, "memory_period_s": 1,
                                   "deadline_s": 1}, prompts={}, write=lines.append)
    eng = SimpleNamespace(engine="saragossa", proc=SimpleNamespace(pid=0), port=0)
    request = {"prompt": "p", "nonce": "n", "seed": 7}
    cases = [(503, "file d'inférence pleine", REFUSED_BUSY),
             (503, {"error": "out of memory"}, OOM),
             (503, None, client.HTTP_ERROR), (503, [], client.HTTP_ERROR),
             (500, "plain text", client.HTTP_ERROR)]
    for status, error_body, expected in cases:
        record = {"status": client.HTTP_ERROR, "http_status": status,
                  "error_body": error_body, "t0_ns": 0, "t_end_ns": 0}
        with (patch(__name__ + ".content_for", return_value="x"),
              patch(__name__ + ".request_body", return_value=body),
              patch.object(memwatch, "rusage", return_value={}),
              patch.object(memwatch, "Sampler", return_value=contextlib.nullcontext(
                  SimpleNamespace(samples=[]))),
              patch.object(client, "chat_stream", return_value=record),
              contextlib.redirect_stdout(io.StringIO())):
            assert run_request(camp, eng, {"sampling": "greedy"}, request, "measure", {}) == expected
        assert lines[-1]["body_params"] == {"model": "m", "seed": 7}
        assert lines[-1]["body_sha256"] == hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()).hexdigest()
        assert lines[-1]["error_body"] == error_body
    # Same measurement and proof path for a short probe: the marker
    # and the budget actually sent are kept in results.jsonl.
    matrix, _ = load_matrix()
    camp.matrix = matrix
    request.update(ttft_only=True, max_tokens=8)
    record = {"status": client.OK, "t0_ns": 0, "t_end_ns": 1}
    proof = {"kind": "log", "prompt_fnv1a64": "f", "reused_prefix_tokens": "0"}
    with (patch(__name__ + ".content_for", return_value="x"),
          patch.object(memwatch, "rusage", return_value={}),
          patch.object(memwatch, "Sampler", return_value=contextlib.nullcontext(
              SimpleNamespace(samples=[]))),
          patch.object(client, "chat_stream", return_value=record) as stream,
          patch(__name__ + ".ingest_proof", return_value=proof) as ingest,
          contextlib.redirect_stdout(io.StringIO())):
        assert run_request(camp, eng, {"sampling": "greedy"}, request, "measure", {}) == client.OK
    assert stream.call_args.args[2]["max_tokens"] == 8 and ingest.call_count == 1
    assert lines[-1]["ttft_only"] and lines[-1]["body_params"]["max_tokens"] == 8
    assert lines[-1]["ingest"] == proof
    camp.sensors = SimpleNamespace(snapshot=lambda start, end: {"bounds": [start, end]})
    record = {"status": client.OK, "t0_ns": 123, "t_end_ns": 456}
    with (patch(__name__ + ".content_for", return_value="x"),
          patch.object(memwatch, "rusage", return_value={}),
          patch.object(memwatch, "Sampler", return_value=contextlib.nullcontext(SimpleNamespace(samples=[]))),
          patch.object(client, "chat_stream", return_value=record),
          patch(__name__ + ".ingest_proof", return_value=proof),
          contextlib.redirect_stdout(io.StringIO())):
        for kind in ("measure", "warmup"):
            run_request(camp, eng, {"sampling": "greedy"}, request, kind, {})
            assert lines[-1]["sensors"] == {"bounds": [123, 579]}


def _freeze_check():
    """Freeze on synthetic data: candidate 2 beats the default and wins;
    candidate 1, which misses a repetition, is discarded; a family with no
    admissible candidate stops the freeze without writing a frozen matrix."""
    import contextlib
    import io
    import tempfile
    from unittest.mock import patch

    import analyze

    class Tok:
        def encode(self, text, add_special_tokens=False):
            class Out:
                ids = list(text)
            return Out()

    matrix, _ = load_matrix()
    prompts = matrix["tuning"]["sar-mtp"]["prompts"]

    def row(config, prompt, gap_ns, repeat):
        events = [{"t_ns": i * gap_ns, "content_chars": 1, "reasoning_chars": 0, "text": "x"}
                  for i in range(1, 11)]
        nonce_value = f"{repeat:016d}"
        return {"kind": "measure", "phase": "tune", "block": 0, "position": 0, "config": config,
                "prompt": prompt, "nonce": nonce_value, "seed": None, "repeat": repeat,
                "engine": "saragossa", "status": "ok", "events": events, "sampling": "greedy",
                "usage": {"completion_tokens": 10, "prompt_tokens": 5},
                "ingest": {"kind": "log", "prompt_fnv1a64": "f", "reused_prefix_tokens": "0"},
                "content": "x" * 10, "finish_reason": "length", "t0_wall": 0, "run_seq": 1,
                "entry_key": config}

    rows, plan_entries = [], []
    for index, gap in ((0, 100), (1, 50), (2, 40)):
        config = f"tune:sar-mtp:{index}"
        plan_entries.append({"config": config, "requests": [
            {"prompt": p, "repeat": r} for p in prompts for r in range(2)]})
        rows += [row(config, p, gap, r) for p in prompts for r in range(2)
                 if not (index == 1 and r == 1 and p == prompts[0])]
    # AR reference of the tuning: without it, no speculative candidate is admissible.
    rows += [row("tune-ref:sar-ar", p, 100, r) for p in prompts for r in range(2)]
    expected = {f"{p}|{r:016d}": {"prompt_tokens": 5, "fnv1a64": "f"}
                for p in prompts for r in range(2)}
    original = (analyze.tokenizer, analyze.load_matrix)
    eos_matrix = json.loads(json.dumps(matrix))
    eos_matrix["engines"]["saragossa"]["usage_counts_eos"] = False
    analyze.tokenizer = Tok
    analyze.load_matrix = lambda _run_dir: eos_matrix
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "prompts").mkdir()
            (root / "prompts" / "prompts.json").write_text(json.dumps(
                {"prompts": [{"id": p, "kind": "code"} for p in prompts]}))
            (root / "prompts" / "expected.json").write_text(json.dumps(expected))
            (root / "plan-tune.json").write_text(json.dumps({"entries": plan_entries}))
            (root / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    freeze(tmp)
                    raise AssertionError("freeze without an admissible candidate accepted")
                except SystemExit as error:
                    assert "no admissible candidate" in str(error)
            report = json.loads((root / "freeze.json").read_text())
            assert not (root / "matrix.frozen.json").exists()
            # Probes can neither complete the plan's repetitions nor
            # move the score, even if metrics were attached to them.
            loaded = analyze.load(root)
            short_rows = []
            for p in prompts:
                for r in range(2, 5):
                    plan_entries[0]["requests"].append({"prompt": p, "repeat": r, "ttft_only": True})
                    short_rows.append(dict(loaded[0][0], prompt=p, repeat=r, ttft_only=True,
                                           admissibility="admissible", m={"exact": True,
                                           "delivery_tok_s": 10**12, "ttft_s": 10**-12}))
            (root / "plan-tune.json").write_text(json.dumps({"entries": plan_entries}))
            with (patch.object(analyze, "load", return_value=(loaded[0] + short_rows, *loaded[1:])),
                  contextlib.redirect_stdout(io.StringIO())):
                try:
                    freeze(tmp)
                    raise AssertionError("probes completed an impossible freeze")
                except SystemExit as error:
                    assert "no admissible candidate" in str(error)
            assert json.loads((root / "freeze.json").read_text()) == report
    finally:
        analyze.tokenizer, analyze.load_matrix = original
    assert report["sar-mtp"]["winner"] == 2 and set(report["sar-mtp"]["scores"]) == {"0", "2"}
    assert report["llama-mtp"]["winner"] is None
    _freeze_divergent_check()


def _freeze_divergent_check():
    _freeze_identity_check("divergent")


def _freeze_missing_proof_check():
    for missing in ("reference", "reference_unverified", "identity", "exact_rate"):
        _freeze_identity_check(missing)


def _freeze_identity_check(case):
    """A family whose candidates, all fully measured, diverge from the AR
    keeps the default without stopping the freeze; the other families stay subject
    to the rule (here, missing data: stop)."""
    import contextlib
    import io
    import tempfile

    import analyze

    class Tok:
        def encode(self, text, add_special_tokens=False):
            class Out:
                ids = list(text)
            return Out()

    matrix, _ = load_matrix()
    family = "llama-dflash"
    spec = matrix["tuning"][family]

    def row(config, prompt, repeat, text):
        events = [{"t_ns": (i + 1) * 100, "content_chars": 1, "reasoning_chars": 0, "text": ch}
                  for i, ch in enumerate(text)]
        return {"kind": "measure", "phase": "tune", "block": 0, "position": 0, "config": config,
                "prompt": prompt, "nonce": f"{repeat:016d}", "seed": None, "repeat": repeat,
                "engine": "llama", "status": "ok", "events": events, "sampling": "greedy",
                "usage": {"completion_tokens": len(text), "prompt_tokens": 5},
                "ingest": {"kind": "server_reconstruction", "prompt_fnv1a64": "f"},
                "timings": {"cache_n": 0}, "content": text, "finish_reason": "length",
                "t0_wall": 0, "run_seq": 1, "entry_key": config}

    rows, entries = [], []
    for index in range(len(spec["candidates"])):
        config = f"tune:{family}:{index}"
        entries.append({"config": config, "requests": [{"prompt": p, "repeat": r}
                                                       for p in spec["prompts"] for r in range(2)]})
        rows += [row(config, p, r, "xyw") for p in spec["prompts"]
                 for r in range(2)]
    rows += [row(f"tune-ref:{spec['reference']}", p, r, "xyz") for p in spec["prompts"]
             for r in range(2)]
    if case == "reference":
        rows = [r for r in rows if not r["config"].startswith("tune-ref:")]
    elif case == "reference_unverified":
        for r in rows:
            if r["config"].startswith("tune-ref:"):
                r["ingest"] = {}
    elif case == "exact_rate":
        for r in rows:
            if r["config"].startswith("tune:"):
                r["usage"]["completion_tokens"] += 1
    expected = {f"{p}|{r:016d}": {"prompt_tokens": 5, "fnv1a64": "f"}
                for p in spec["prompts"] for r in range(2)}
    original = (analyze.tokenizer, analyze.load_matrix)
    eos_matrix = json.loads(json.dumps(matrix))
    eos_matrix["engines"]["llama"]["usage_counts_eos"] = True
    eos_matrix["engines"]["llama"].pop("injected_content_prefix", None)
    analyze.tokenizer = Tok
    analyze.load_matrix = lambda _run_dir: eos_matrix
    original_identity = analyze.apply_identity
    if case == "identity":
        def missing_identity(measures, pair_of):
            original_identity(measures, pair_of)
            for measure in measures:
                if measure["config"].startswith("tune:"):
                    measure["proofs"].pop("greedy_identity", None)
                    measure["admissibility"] = "unverified"
        analyze.apply_identity = missing_identity
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "prompts").mkdir()
            (root / "prompts" / "prompts.json").write_text(json.dumps(
                {"prompts": [{"id": p, "kind": "code"} for p in spec["prompts"]]}))
            (root / "prompts" / "expected.json").write_text(json.dumps(expected))
            (root / "plan-tune.json").write_text(json.dumps({"entries": entries}))
            (root / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    freeze(tmp)
                except SystemExit as error:
                    assert (family not in str(error)) == (case == "divergent"), error
            report = json.loads((root / "freeze.json").read_text())
    finally:
        analyze.tokenizer, analyze.load_matrix = original
        analyze.apply_identity = original_identity
    if case == "divergent":
        assert report[family]["winner"] == 0 and "reason" in report[family]
    else:
        assert report[family]["winner"] is None and "reason" not in report[family]


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "plan":
        plan(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) == 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "freeze":
        freeze(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "reuse-freeze":
        reuse_freeze(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "env":
        environment(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 1:
        _self_check()
        _freeze_check()
        _freeze_missing_proof_check()
        print("run_matrix: auto-test ok")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
