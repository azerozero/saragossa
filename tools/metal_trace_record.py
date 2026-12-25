"""Supervise the Instruments launch service while the caller owns gpulock."""

import fcntl
import os
from pathlib import Path
import signal
import sys
import tempfile
import time


def launch(ticket, cwd, command):
    # Instruments may launch us outside gpulock's session. Register our own
    # group before exec. A delayed launch cannot pass a closed ticket.
    with Path(ticket).open("r+") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        if gate.read() != "ready":
            return 125
        if os.getpgrp() != os.getpid():
            os.setpgid(0, 0)
        gate.seek(0)
        gate.truncate()
        gate.write(str(os.getpid()))
    os.chdir(cwd)
    os.execvp(command[0], command)


def stop(ticket):
    with ticket.open("r+") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        group = gate.read()
        gate.seek(0)
        gate.truncate()
        gate.write("closed")
    if not group or group == "ready":
        return False
    # Include any workers left behind by a completed target. Never return
    # control to gpulock while the registered process group still exists.
    pgid = int(group)
    deadline = time.monotonic() + 2
    try:
        os.killpg(pgid, signal.SIGTERM)
        while True:
            time.sleep(0.05)
            os.killpg(pgid, signal.SIGKILL if time.monotonic() >= deadline else 0)
    except (ProcessLookupError, PermissionError):
        # NOTE: macOS answers EPERM when only unreaped zombies remain in the
        # group, so neither error leaves a member that can still use the GPU.
        return True


def record(template, limit, output, *command):
    if not os.environ.get("GPU_LOCK_HELD"):
        sys.exit("Metal recording requires gpulock")
    # Build these arguments inside gpulock, outside its command journal.
    options = []
    for key, value in os.environ.items():
        if key == "GPU_LOCK_HELD" or key.startswith("SARAGOSSA_"):
            options.extend(["--env", f"{key}={value}"])
    ticket = os.environ.pop("_METAL_TRACE_TICKET", None)
    if ticket is None:
        sys.exit("Metal recording must be started by tools/metal_trace.sh")
    args = ["xcrun", "xctrace", "record", "--template", template, "--time-limit", limit,
            "--output", output, "--target-stdout", "-", *options, "--launch", "--",
            sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--target",
            ticket, os.getcwd(), *command]
    os.execvp(args[0], args)


def locked_recording():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gpulock

    with tempfile.TemporaryDirectory() as folder:
        ticket = Path(folder) / "target"
        ticket.write_text("ready")
        os.environ["_METAL_TRACE_TICKET"] = str(ticket)
        launched = False

        def cleanup():
            nonlocal launched
            launched = stop(ticket)

        code = gpulock.main(after_child=cleanup)
        if not code and not launched:
            sys.exit("Instruments finished before the target registered")
        return code


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--target":
            sys.exit(launch(sys.argv[2], sys.argv[3], sys.argv[4:]))
        if sys.argv[1] == "--record":
            record(*sys.argv[2:])
        sys.exit(locked_recording())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Metal recording failed: {error}")
