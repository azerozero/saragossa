"""Supervise the Instruments launch service while the caller owns gpulock."""

import fcntl
import os
from pathlib import Path
import plistlib
import signal
import subprocess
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
        # NOTE: macOS answers EPERM when no member can be signalled, for
        # instance when only unreaped zombies remain in the group.
        return True


def shader_template(destination):
    """Make a private copy of Xcode's template for the lifetime of the lock."""
    developer = Path(subprocess.check_output(["xcode-select", "-p"], text=True).strip())
    source = (developer.parent / "Applications/Instruments.app/Contents/Packages"
              / "GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate")
    try:
        # This archive layout is Xcode-specific. Follow the run command's
        # references, never search and replace shared booleans or device IDs.
        archive = plistlib.loads(source.read_bytes())
        objects = archive["$objects"]
        command = objects[archive["$top"]["templateRunCommand"].data]
        controls = objects[command["_recordingControlState"].data]
        enabled = plistlib.UID(len(objects))
        objects.append(True)
        for field in ("state", "switchAttributes"):
            mapping = objects[controls[field].data]
            keys, values = mapping["NS.keys"], mapping["NS.objects"]
            names = [objects[key.data] for key in keys]
            if field == "switchAttributes" and "shaderprofiler" not in names:
                continue
            if len(keys) != len(values) or names.count("shaderprofiler") != 1:
                raise ValueError("missing or ambiguous Shader Timeline control")
            index = names.index("shaderprofiler")
            if type(objects[values[index].data]) is not bool:
                raise ValueError("unexpected Shader Timeline control type")
            values[index] = enabled
        data = plistlib.dumps(archive, fmt=plistlib.FMT_BINARY, sort_keys=False)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
            plistlib.InvalidFileException) as error:
        raise ValueError("Cannot configure the installed Metal System Trace template. "
                         "Use --shader-timeline=FILE.tracetemplate saved in Instruments.") from error
    with destination.open("xb") as stream:
        stream.write(data)
    return str(destination)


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
        sys.exit("Metal recording must be started by tools/metal_trace.sh or cargo xtask profile --metal")
    if template == "--shader-timeline":
        template = shader_template(Path(ticket).with_name("Shader Timeline.tracetemplate"))
        print("Requesting sampled Shader Timeline via an experimental template copy. "
              "Verify the result with xctrace_to_perfetto.py --shader-timeline.", file=sys.stderr)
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
        if sys.argv[1] == "--shader-template":
            shader_template(Path(sys.argv[2]))
            sys.exit(0)
        if sys.argv[1] == "--target":
            sys.exit(launch(sys.argv[2], sys.argv[3], sys.argv[4:]))
        if sys.argv[1] == "--record":
            record(*sys.argv[2:])
        sys.exit(locked_recording())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Metal recording failed: {error}")
