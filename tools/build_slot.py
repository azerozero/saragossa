"""Supervise a foreground build while holding its worktree's target lease."""

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zlib


def worktree_slot():
    git = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True)
    root = Path(os.fsdecode(git.stdout.rstrip(b"\n"))) if git.returncode == 0 else Path.cwd()
    return str(1 + zlib.crc32(os.fsencode(root.resolve())) % 4)


def supervise(command, target):
    child = None
    pending = None

    def forward(signum, _frame):
        nonlocal pending
        if child is None:
            pending = signum
        else:
            child.send_signal(signum)

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, forward)
    # Keep the existing process group for gpulock. Neither the command nor
    # daemonized descendants can close or prolong the supervisor's lease.
    try:
        child = subprocess.Popen(command, env=dict(os.environ, CARGO_TARGET_DIR=str(target)),
                                 close_fds=True)
    except (FileNotFoundError, PermissionError) as error:
        print(f"build_slot: {error}", file=sys.stderr)
        return 127 if isinstance(error, FileNotFoundError) else 126
    if pending:
        child.send_signal(pending)
    code = child.wait()
    return code if code >= 0 else 128 - code


def main(args):
    wait = args[:1] == ["--wait"]
    if wait:
        args = args[1:]
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        print("usage: tools/build_slot.sh [--wait] [--] command [args...]", file=sys.stderr)
        return 2
    slot = os.environ.get("BUILD_SLOT") or worktree_slot()
    if slot not in ("1", "2", "3", "4", "auto"):
        print("BUILD_SLOT must be 1..4 or auto", file=sys.stderr)
        return 2
    slots = ("1", "2", "3", "4") if slot == "auto" else (slot,)
    root = Path(os.environ.get("BUILD_SLOT_ROOT") or "~/workspace/cargo-target.noindex")
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    while True:
        for number in slots:
            # Sibling locks survive cargo clean. Never give the child this FD.
            path = root / f".slot-{number}.lock"
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "r+b") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                target = root / f"slot-{number}"
                if target.is_symlink():
                    raise ValueError(f"refusing symlinked slot: {target}")
                target.mkdir(exist_ok=True)
                return supervise(args, target)
        if not wait:
            print(f"No requested build slot is free under {root}", file=sys.stderr)
            return 75
        time.sleep(0.1)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError) as error:
        sys.exit(f"build_slot: {error}")
