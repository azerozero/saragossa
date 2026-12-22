"""Bench paths, read from `paths.sh` (single source, local.env included)."""

import functools
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


@functools.lru_cache(maxsize=1)
def paths():
    script = 'source "$1"; for k in "${BENCH_PATH_KEYS[@]}"; do printf "%s=%s\\n" "$k" "${!k}"; done'
    out = subprocess.run(["bash", "-c", script, "bash", str(HERE / "paths.sh")],
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise SystemExit(f"paths.sh: {out.stderr.strip()}")
    return {key: value for key, _, value in
            (line.partition("=") for line in out.stdout.splitlines())}


def path(key):
    return pathlib.Path(paths()[key])


def map_strings(value, transform):
    """Include dictionary keys such as file names in weight manifests."""
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, (list, tuple)):
        return [map_strings(item, transform) for item in value]
    if isinstance(value, dict):
        return {map_strings(key, transform): map_strings(item, transform) for key, item in value.items()}
    return value


def sanitize(value, run_dir=None):
    """Hide local paths in published data, including run-local model names."""
    home = str(pathlib.Path.home())

    def replace(text):
        if run_dir is not None:
            text = text.replace(str(run_dir), "$RUN_DIR")
            text = text.replace(str(HERE.parents[1]), "$REPO")
        return text.replace(home, "~")

    return map_strings(value, replace)
