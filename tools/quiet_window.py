"""Hold new CPU jobs and pause selected quality campaigns until --restore."""

import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpulock  # noqa: E402


def publish(path, data):
    # Publish complete files without ever replacing another operator's pause.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def read_state(state):
    try:
        if not stat.S_ISREG(state.lstat().st_mode):
            raise ValueError
        record = json.loads(state.read_bytes())
        if (not isinstance(record, dict) or record.get("version") != 2
                or str(uuid.UUID(str(record["id"]))) != record["id"]
                or not isinstance(record["pid"], int) or record["pid"] <= 0
                or not isinstance(record["directories"], list)
                or not all(isinstance(d, str) and Path(d).is_absolute()
                           for d in record["directories"])):
            raise ValueError
        return record
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"unrecognized quiet state {state}, kept intact. "
                         "Inspect campaign pauses and move the state aside manually.") from error


def names(directory, token):
    # PAUSE belongs to the operator. Each window publishes an independent
    # marker and keeps a private hard link to prevent inode reuse.
    # Readers also honor the private directory throughout capture/recovery.
    return directory / f"PAUSE.quiet.{token}", directory / f"PAUSE.quiet.{token}.hold"


def retire(directory, token):
    marker, private = names(directory, token)
    pin, claimed = private / "pin", private / "claimed"
    signature = f"quiet_window {token}\n".encode()
    if not private.exists():
        return
    if private.is_symlink() or not private.is_dir():
        raise ValueError(f"unexpected quiet window directory: {private}")
    if not os.path.lexists(pin):
        private.rmdir()
        return
    original = pin.lstat()

    def owned(path):
        return (stat.S_ISREG(original.st_mode) and original.st_size == len(signature)
                and os.path.samestat(original, path.lstat()) and pin.read_bytes() == signature)

    if not os.path.lexists(claimed) and os.path.lexists(marker):
        if owned(marker):
            # Capture before deleting. A concurrent rename after the check
            # can only move a replacement into custody, never unlink it.
            os.rename(marker, claimed)
        else:
            print(f"Kept changed marker {marker}")
    if os.path.lexists(claimed):
        if owned(claimed):
            claimed.unlink()
            print(f"Removed {marker}")
        else:
            # No overwrite if another writer has already republished. Keep
            # both files and the CPU hold on conflict for manual recovery.
            os.link(claimed, marker, follow_symlinks=False)
            claimed.unlink()
            print(f"Kept replacement {marker}")
    pin.unlink()
    private.rmdir()


def restore(state):
    if not os.path.lexists(state):
        return
    record = read_state(state)
    for name in record["directories"]:
        retire(Path(name), record["id"])
    state.unlink()
    print("CPU queue open")


def prepare(state, paths):
    if os.path.lexists(state):
        raise ValueError("quiet window already active, use --report or --restore")
    directories = []
    for path in paths:
        path = path.expanduser()
        if path.name != "PAUSE" or not path.parent.is_dir():
            raise ValueError(f"expected a PAUSE path in an existing directory: {path}")
        directories.append(str(path.parent.resolve()))

    # Record intent before publication so a killed prepare can be restored.
    token = str(uuid.uuid4())
    record = dict(version=2, id=token, pid=os.getpid(), directories=list(dict.fromkeys(directories)))
    publish(state, json.dumps(record).encode())
    try:
        for name in record["directories"]:
            marker, private = names(Path(name), token)
            private.mkdir(mode=0o700)
            publish(private / "pin", f"quiet_window {token}\n".encode())
            os.link(private / "pin", marker)
            print(f"Created {marker}")
    except BaseException:
        restore(state)
        raise
    print("New CPU jobs held until --restore")


def probe(*cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE, timeout=5).strip()


def spotlight(path):
    if not path.is_dir():
        return "directory missing"
    if any(part.endswith(".noindex") for part in path.parts):
        return "under .noindex"
    # Volume status alone cannot tell us whether this particular tree is indexed.
    try:
        count = int(probe("mdfind", "-count", "-onlyin", str(path), 'kMDItemFSName == "*"'))
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unknown, check Spotlight Privacy"
    if count:
        return f"{count} indexed items, move build outputs under .noindex"
    return "no indexed items found (exclusion unconfirmed)"


def report(lock, targets):
    state = gpulock.quiet_path(lock)
    if os.path.lexists(state):
        try:
            record = read_state(state)
            print(f"CPU queue held by {state} (creator PID {record['pid']}, until --restore)")
        except (ValueError, OSError) as error:
            print(f"CPU queue held: {error}")
    else:
        print("CPU queue open")
    for kind, resource in (("CPU", gpulock.cpu_path(lock)), ("GPU", lock)):
        if resource.exists():
            owner = gpulock.metadata(resource)["owner"] or "unknown"
            print(f"{kind} lock present ({owner}), wait for release and check gpulock status")
    try:
        load = os.getloadavg()[0]
        print(f"load1 {load:.2f}", "— wait for load1 < 2" if load >= 2 else "")
    except OSError:
        print("load1 unknown, check uptime")
    try:
        processes = []
        raw = probe("ps", "-A", "-ww", "-o", "pid=,ppid=,%cpu=,comm=")
        for line in raw.splitlines():
            pid, parent, cpu, command = line.split(maxsplit=3)
            if int(pid) not in (0, os.getpid()) and int(parent) != os.getpid():
                processes.append((float(cpu.replace(",", ".")), int(pid), Path(command).name))
        if not processes:
            raise ValueError("empty process list")
        print("Top foreign processes (wait for each to fall to 50% CPU or below)")
        for cpu, pid, name in sorted(processes, reverse=True)[:5]:
            print(f"  {cpu:.1f}%  pid={pid}  {name}")
        firefox = any(name.lower() in ("firefox", "firefox-bin") for _, _, name in processes)
        print("Firefox running, quit manually before timing" if firefox else "Firefox not detected")
    except (OSError, ValueError, subprocess.SubprocessError):
        print("CPU processes and Firefox unknown, check Activity Monitor")
    for target in targets:
        path = target.expanduser().resolve()
        print(f"Spotlight {path}: {spotlight(path)}")
    print("Keep the timing gate enabled. No process or indexing settings were changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore", action="store_true", help="undo the current quiet window")
    mode.add_argument("--report", action="store_true", help="diagnostics only")
    parser.add_argument("--pause", type=Path, action="append", default=[], metavar="DIR/PAUSE",
                        help="for readers supporting independent PAUSE.quiet.* markers")
    parser.add_argument("--target", type=Path, action="append", help="directory to check for Spotlight")
    args = parser.parse_args()
    if args.pause and (args.restore or args.report):
        parser.error("--pause is only for opening a window")
    lock = gpulock.gpu_path()
    if not args.report:
        lock.parent.mkdir(parents=True, exist_ok=True)
        with gpulock.guard(lock):
            state = gpulock.quiet_path(lock)
            if args.restore:
                restore(state)
                return
            prepare(state, args.pause)
    report(lock, args.target or [Path(os.environ.get("CARGO_TARGET_DIR", "target"))])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"quiet_window: {error}")
