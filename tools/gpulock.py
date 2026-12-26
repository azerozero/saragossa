"""Verrou GPU coopératif, sans démon ni dépendance ; sans argument : auto-tests.

python3 -I -B tools/gpulock.py run --owner bench --prio 10 -- commande arguments
python3 -I -B tools/gpulock.py run --class cpu --min-available-mib 4096 -- cargo check
python3 -I -B tools/gpulock.py status   # release [--force] : confirmation au terminal
--class gpu (défaut) et speed sont exclusifs. Seul shared (test GPU)
accepte un travail CPU en parallèle. Un ticket speed bloque aussi les
nouvelles admissions CPU. status et release acceptent --class cpu.
GPU_LOCK choisit le chemin, sinon ~/.cache/saragossa/gpu.lock. Priorités 0..99,
FIFO à priorité égale, priorité stricte sans vieillissement (famine possible),
sans préemption ; --timeout borne seulement l'attente.
--allow-battery autorise les travaux CPU. Un verrou sans pid reste intouchable.
Le journal .log.jsonl et les archives .stale-* restent sur disque.

SIGTERM/SIGINT/SIGHUP sont transmis au groupe ; au deuxième signal, SIGKILL.
Le fichier holder reste verrouillé par le lanceur et hérité par l'enfant.
Après sa fermeture, un autre démarrage ou la mort de pid, child_pid et pgid
autorise la reprise. L'enfant attend leur publication avant exec. Les commandes doivent
rester dans ce groupe (pas de setsid/démonisation). Un PID réutilisé ou zombie
peut retarder la reprise ; --force est réservé à une intervention manuelle
et ne retire pas le ticket du tenant toujours vivant.
night.sh sonde à 60 s et ne participe pas à l'ordre des tickets.
"""

import argparse
import contextlib
import errno
import fcntl
import json
import math
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "bench/competitors"))
import sensors  # noqa: E402

SURVIVOR_GRACE = float(os.environ.get("_GPU_LOCK_SURVIVOR_GRACE", "30"))
SURVIVOR_TERM_GRACE = float(os.environ.get("_GPU_LOCK_SURVIVOR_TERM_GRACE", "10"))


def gpu_path():
    return pathlib.Path(os.environ.get("GPU_LOCK") or "~/.cache/saragossa/gpu.lock").expanduser().resolve()


def cpu_path(lock):
    return pathlib.Path(str(lock) + ".cpu")


def quiet_path(lock):
    return pathlib.Path(str(lock) + ".quiet")


def available_mib():
    """Admission estimate, including reclaimable pages, never a reservation."""
    if sys.platform == "darwin":
        raw = subprocess.check_output(["vm_stat"], text=True, timeout=3)
        size = re.search(r"page size of (\d+) bytes", raw)
        pages = dict(re.findall(r"^Pages (free|speculative|inactive|purgeable):\s+(\d+)\.?$", raw, re.M))
        if size and len(pages) == 4:
            return sum(map(int, pages.values())) * int(size[1]) // (1 << 20)
    else:
        raw = pathlib.Path("/proc/meminfo").read_text()
        match = re.search(r"^MemAvailable:\s+(\d+) kB$", raw, re.M)
        if match:
            return int(match[1]) // 1024
    raise ValueError("available memory unknown")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:  # Only ESRCH proves death; EPERM is not enough.
        return False
    except PermissionError:
        pass
    return True


def metadata(lock):
    def read(name):
        try:
            return (lock / name).read_text().strip()
        except FileNotFoundError:
            return ""
    info = {name: read(name) for name in
            ("owner", "pid", "child_pid", "pgid", "cmd", "since", "prio", "boot")}
    if job_class := read("class"):
        info["class"] = job_class
    return info


def boot_id():
    for key in ("kern.bootsessionuuid", "kern.boottime"):
        try:
            value = subprocess.run(["sysctl", "-n", key], capture_output=True,
                                   text=True, check=True, timeout=3).stdout.strip()
            if value:
                return key + ":" + value
        except (OSError, subprocess.SubprocessError):
            pass
    return ""


def held(path, marker=None):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ELOOP) or not path.is_file():
            return None
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return marker is None or os.read(fd, len(marker) + 1) == marker
        return False
    finally:
        os.close(fd)


def occupied(lock, info, boot=None):
    # Incomplete or foreign metadata: stay conservative.
    if not info["pid"].isdigit() or int(info["pid"]) <= 0:
        return True
    if held(lock / "holder"):
        return True
    if boot is None:
        boot = boot_id()
    # A change of sysctl source does not prove a reboot.
    if (boot and info["boot"].partition(":")[0] == boot.partition(":")[0]
            and info["boot"] != boot):
        return False
    for key in ("pid", "child_pid", "pgid"):
        value = info[key]
        if value and (not value.isdigit() or int(value) <= 0 or
                      alive(-int(value) if key == "pgid" else int(value))):
            return True
    return False


def exclusive_pending(lock):
    # The original ticket name and flock remain the source of truth. A dead
    # waiter cannot block the CPU queue, even before its file is collected.
    # Every live GPU ticket except a marked shared one reserves the machine,
    # including class-less tickets from older copies of this script.
    queue = pathlib.Path(str(lock) + ".queue")
    return any(held(path) and not held(path, b"shared\n") for path in queue.glob("*")
               if re.fullmatch(r"\d{2}-\d+-\d+", path.name))


def compatible(lock, job_class, boot):
    # Both queues make this decision under the original GPU mutation guard.
    if job_class == "shared":
        return True
    if job_class == "cpu" and (os.path.lexists(quiet_path(lock)) or exclusive_pending(lock)):
        return False
    other = lock if job_class == "cpu" else cpu_path(lock)
    if not other.exists():
        return True
    info = metadata(other)
    if job_class == "cpu" and info.get("class") == "shared":
        return True
    return not occupied(other, info, boot)


def publish_holder(directory, args, handles, boot):
    holder = handles.enter_context((directory / "holder").open("x"))
    fcntl.flock(holder, fcntl.LOCK_EX)
    if args.job_class != "gpu":
        (directory / "class").write_text(args.job_class + "\n")
    for key, value in dict(pid=os.getpid(), owner=args.owner, cmd=json.dumps(args.cmd),
                           since=time.time(), prio=args.prio, boot=boot).items():
        (directory / key).write_text(str(value) + "\n")
    return holder


@contextlib.contextmanager
def guard(lock, deadline=float("inf"), cancelled=lambda: False):
    # The rename alone does not protect against a delayed claimant targeting a new tenant.
    # This kernel lock only covers mutations and disappears even after SIGKILL.
    with open(str(lock) + ".guard", "a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if cancelled():
                    raise InterruptedError
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                time.sleep(min(2, remaining))
                if time.monotonic() >= deadline:
                    raise TimeoutError
        yield


def log(lock, event, args, start, acquired=None, code=None, **extra):
    now = time.monotonic()
    if args.job_class != "gpu":
        extra["class"] = args.job_class
    row = dict(ts=time.time(), event=event, owner=args.owner, pid=os.getpid(),
               prio=args.prio, cmd=args.cmd, wait_s=(acquired or now) - start,
               duration_s=now - acquired if acquired is not None else 0,
               exit_code=code, **extra)
    # Old audit readers treat every release in the GPU journal as a GPU run.
    journal = cpu_path(lock) if args.job_class == "cpu" else lock
    with open(str(journal) + ".log.jsonl", "ab", buffering=0) as handle:
        handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode())


def run(lock, args, *, after_child=None):
    resource = cpu_path(lock) if args.job_class == "cpu" else lock
    if args.job_class == "cpu" and (
            os.environ.get("CPU_LOCK_HELD") == str(resource) or
            (os.environ.get("GPU_LOCK_HELD") == str(lock) and lock.exists()
             and metadata(lock).get("class") != "shared")):
        print("gpulock: nested CPU job would wait for its parent", file=sys.stderr)
        return 2
    start, acquired, child, stopped = time.monotonic(), None, None, 0
    code, owned, ticket, cleanup_error = 1, None, None, None
    handles = contextlib.ExitStack()
    staging = None
    low_memory = False
    quiet_notice = False

    def expired():
        if low_memory:
            log(lock, "timeout_memory", args, start, code=75,
                available_mib=available, min_available_mib=args.min_available_mib)
            return 75
        log(lock, "timeout", args, start, code=124)
        return 124

    def send(signum):
        if child is not None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    def forward(signum, _frame):
        nonlocal stopped
        repeated = bool(stopped)
        stopped = signum
        send(signal.SIGKILL if repeated else signum)

    def power_allowed():
        power = sensors.power_state()
        if power["errors"] or power["on_ac"] is None or power["low_power"] is None:
            print("gpulock: alimentation inconnue, poursuite : " + json.dumps(power), file=sys.stderr)
        if not args.allow_battery:
            try:
                sensors.validate_power(power)
            except SystemExit as error:
                print(error, file=sys.stderr)
                log(lock, "refused_power", args, start, acquired, 3, power=power)
                return False
        return True

    previous = {s: signal.signal(s, forward)
                for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        if not power_allowed():
            code = 3
            return code
        queue = pathlib.Path(str(resource) + ".queue")
        ticket = queue / f"{args.prio:02d}-{time.time_ns()}-{os.getpid()}"
        with guard(lock, start + args.timeout, lambda: stopped):
            queue.mkdir(exist_ok=True)
            handle = handles.enter_context(ticket.open("x"))
            fcntl.flock(handle, fcntl.LOCK_EX)
            if args.job_class in ("speed", "shared"):
                handle.write(args.job_class + "\n")
                handle.flush()
        # Neither sysctl nor vm_stat may monopolize the common guard.
        boot = boot_id()
        first = True
        while not stopped:
            if not first and time.monotonic() - start >= args.timeout:
                return expired()
            first = False
            available = None
            if args.min_available_mib:
                try:
                    available = available_mib()
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            memory_wait = bool(args.min_available_mib and (
                available is None or available < args.min_available_mib))
            if memory_wait and not low_memory:
                print(f"gpulock: waiting for {args.min_available_mib} MiB, available: {available}",
                      file=sys.stderr)
            low_memory = memory_wait
            with guard(lock, start + args.timeout, lambda: stopped):
                if args.job_class == "cpu" and not quiet_notice and os.path.lexists(quiet_path(lock)):
                    print(f"gpulock: CPU queue held by {quiet_path(lock)}, "
                          "see quiet_window.py --report", file=sys.stderr)
                    quiet_notice = True
                tickets = [ticket.name]
                for path in queue.iterdir():
                    if path == ticket or not re.fullmatch(r"\d{2}-\d+-\d+", path.name):
                        continue
                    active = held(path)
                    if active:
                        tickets.append(path.name)
                    elif active is False:
                        path.unlink(missing_ok=True)
                if (ticket.name == min(tickets) and not low_memory
                        and compatible(lock, args.job_class, boot)):
                    if resource.exists():
                        info = metadata(resource)
                        if not occupied(resource, info, boot):
                            os.rename(resource, str(resource) + f".stale-{time.time_ns()}")
                            log(lock, "reclaim", args, start, previous=info)
                    if args.job_class == "cpu":
                        if not resource.exists():
                            # Publish complete metadata in one rename. A crash on
                            # either side leaves no PID-less public directory.
                            staging = pathlib.Path(tempfile.mkdtemp(
                                dir=resource.parent, prefix=resource.name + ".tmp-"))
                            holder = publish_holder(staging, args, handles, boot)
                            owned = staging.stat()
                            os.rename(staging, resource)
                    else:
                        # Legacy night.sh uses mkdir without the guard. Never
                        # rename over its directory, even when it is still empty.
                        try:
                            os.mkdir(resource)
                        except FileExistsError:
                            pass
                        else:
                            owned = resource.stat()
                            holder = publish_holder(resource, args, handles, boot)
                    if owned is not None:
                        acquired = time.monotonic()
                        log(lock, "acquire", args, start, acquired)
                        break
            remaining = args.timeout - (time.monotonic() - start)
            if remaining <= 0:
                return expired()
            # Retry a short memory wait before its deadline, too.
            time.sleep(min(0.25 if low_memory else 2, remaining))
        if stopped:
            code = 128 + stopped
            return code
        if not power_allowed():
            code = 3
            return code
        env = os.environ.copy()
        if args.job_class == "cpu":
            env.pop("GPU_LOCK_HELD", None)
            env["CPU_LOCK_HELD"] = str(resource)
        else:
            env["GPU_LOCK_HELD"] = str(lock.resolve())
        # Barrier pipe: if the launcher dies before publication, EOF forbids exec.
        reader, writer = os.pipe()
        try:
            child = subprocess.Popen([sys.executable, "-I", "-B", "-c",
                                      "import os,sys; f=int(sys.argv[1]); b=os.read(f,1); "
                                      "os.close(f); b == b'1' or sys.exit(125); "
                                      "os.execvp(sys.argv[2],sys.argv[2:])", str(reader), *args.cmd],
                                     pass_fds=(reader, holder.fileno()), start_new_session=True,
                                     env=env)
            with guard(lock):
                if metadata(resource)["pid"] != str(os.getpid()):
                    raise RuntimeError("verrou retiré avant lancement")
                (resource / "child_pid").write_text(f"{child.pid}\n")
                (resource / "pgid").write_text(f"{child.pid}\n")
                if not stopped:
                    os.write(writer, b"1")
        finally:
            os.close(reader)
            os.close(writer)
        if stopped:
            send(stopped)
        result = child.wait()
        code = result if result >= 0 else 128 - result
        return code
    except TimeoutError:
        return expired()
    except InterruptedError:
        return 128 + stopped
    finally:
        if child is not None:
            if child.poll() is None:
                send(signal.SIGTERM)
            child.wait()
            # A launch service can place the target outside the child's group.
            # Keep its cleanup in the lock holder even after a second signal.
            # A failing hook must not skip the survivor sweep or the release.
            if after_child is not None:
                try:
                    after_child()
                except Exception as exc:  # noqa: BLE001 - re-raised after release
                    cleanup_error = exc
            escalation = iter(((SURVIVOR_TERM_GRACE, signal.SIGTERM),
                               (float("inf"), signal.SIGKILL)))
            deadline = time.monotonic() + SURVIVOR_GRACE
            while alive(-child.pid):
                if time.monotonic() >= deadline:
                    delay, signum = next(escalation)
                    send(signum)
                    log(lock, "killed_survivors", args, start, acquired, code, signal=signum)
                    deadline = time.monotonic() + delay
                time.sleep(0.1)
            # A late signal during guard contention must never target a reused PGID.
            child = None
        if owned is not None:
            with guard(lock):
                try:
                    current = resource.stat()
                except FileNotFoundError:
                    current = None
                if current is not None and os.path.samestat(owned, current):
                    if staging is not None:
                        os.rename(resource, staging)
                    else:
                        shutil.rmtree(resource)
                    log(lock, "release", args, start, acquired, code)
        if staging is not None and staging.exists():
            shutil.rmtree(staging)
        if ticket is not None:
            ticket.unlink(missing_ok=True)
        handles.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if cleanup_error is not None:
            raise cleanup_error


def main(*, after_child=None):
    if len(sys.argv) == 1:
        import runpy
        runpy.run_path(str(pathlib.Path(__file__).with_name("gpulock_checks.py")), run_name="__main__")
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("run")
    job.add_argument("--class", dest="job_class", choices=("gpu", "shared", "speed", "cpu"), default="gpu")
    job.add_argument("--min-available-mib", type=int,
                     help="CPU only: wait for available memory (exit 75 on timeout)")
    job.add_argument("--owner", default="gpulock")
    job.add_argument("--prio", type=int, choices=range(100), default=50)
    job.add_argument("--allow-battery", action="store_true")
    job.add_argument("--timeout", type=float, default=float("inf"))
    job.add_argument("cmd", nargs=argparse.REMAINDER)
    status = sub.add_parser("status")
    release = sub.add_parser("release")
    release.add_argument("--force", action="store_true")
    for action in (status, release):
        action.add_argument("--class", dest="job_class", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()
    lock = gpu_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "run":
        if args.min_available_mib is not None and (
                args.min_available_mib < 0 or args.job_class != "cpu"):
            parser.error("--min-available-mib requires --class cpu and a nonnegative value")
        args.cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        if not args.cmd or math.isnan(args.timeout) or args.timeout < 0:
            parser.error("commande requise et timeout positif ou nul")
        return run(lock, args, after_child=after_child)
    resource = cpu_path(lock) if args.job_class == "cpu" else lock
    confirmed = None
    if args.action == "release" and args.force and resource.exists():
        with guard(lock):
            confirmed = metadata(resource)
        if not sys.stdin.isatty():
            print("gpulock: --force exige un terminal", file=sys.stderr)
            return 2
        print(f"Forcer la libération de {resource} ? Saisir OUI : ", end="", file=sys.stderr, flush=True)
        if sys.stdin.readline().strip() != "OUI":
            return 1
    with guard(lock):
        info = metadata(resource)
        if args.action == "status":
            state = ("libre" if not resource.exists() else "propriétaire inconnu" if not info["pid"]
                     else "occupé" if occupied(resource, info) else "orphelin")
            if args.job_class == "cpu":
                info["exclusive_pending"] = exclusive_pending(lock)
                info["gpu_class"] = metadata(lock).get("class", "gpu") if lock.exists() else None
            elif cpu_path(lock).exists():
                info["cpu"] = metadata(cpu_path(lock))
            if os.path.lexists(quiet_path(lock)):
                info["quiet"] = str(quiet_path(lock))
            print(json.dumps(dict(state=state, **info), ensure_ascii=False))
        elif resource.exists():
            if args.force:
                if info != confirmed:
                    print("gpulock: tenant changé depuis la confirmation", file=sys.stderr)
                    return 1
            elif occupied(resource, info):
                print("gpulock: tenant vivant ou inconnu, libération refusée", file=sys.stderr)
                return 1
            os.rename(resource, str(resource) + f".stale-{time.time_ns()}")
            args.job_class = info.get("class", args.job_class)
            args.owner, args.prio, args.cmd = info["owner"], info["prio"], info["cmd"]
            log(lock, "release", args, time.monotonic(), code=0, force=args.force, previous=info)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"gpulock: {error}", file=sys.stderr)
        raise SystemExit(1)
