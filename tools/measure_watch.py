"""Optional macOS measurements, outside the timed path. Python stdlib only."""

import argparse
import contextlib
import ctypes as C
import datetime
import json
import math
import os
import pathlib
import re
import resource
import signal
import struct
import subprocess
import sys
import threading
import time

WATCH_DIR = "~/.local/share/saragossa/watch"
U32, PTR = C.c_uint32, C.c_void_p


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


class IOKit:
    def __init__(self):
        self.io = C.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        self.cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        for name, result, args in (
            ("IOServiceMatching", PTR, (C.c_char_p,)),
            ("IOServiceGetMatchingServices", C.c_int, (U32, PTR, C.POINTER(U32))),
            ("IOServiceGetMatchingService", U32, (U32, PTR)),
            ("IOIteratorNext", U32, (U32,)),
            ("IOObjectRelease", C.c_int, (U32,)),
            ("IOObjectGetClass", C.c_int, (U32, C.c_char_p)),
            ("IORegistryEntryGetChildIterator", C.c_int, (U32, C.c_char_p, C.POINTER(U32))),
            ("IORegistryEntryGetRegistryEntryID", C.c_int, (U32, C.POINTER(C.c_uint64))),
            ("IORegistryEntryCreateCFProperty", PTR, (U32, PTR, PTR, U32)),
            ("IOServiceOpen", C.c_int, (U32, U32, U32, C.POINTER(U32))),
            ("IOServiceClose", C.c_int, (U32,)),
            ("IOConnectCallStructMethod", C.c_int,
             (U32, U32, PTR, C.c_size_t, PTR, C.POINTER(C.c_size_t))),
        ):
            bind(self.io, name, result, *args)
        for name, result, args in (
            ("CFRelease", None, (PTR,)),
            ("CFGetTypeID", C.c_ulong, (PTR,)),
            ("CFStringCreateWithCString", PTR, (PTR, C.c_char_p, U32)),
            ("CFStringGetCString", C.c_bool, (PTR, C.c_char_p, C.c_long, U32)),
            ("CFArrayGetCount", C.c_long, (PTR,)),
            ("CFArrayGetValueAtIndex", PTR, (PTR, C.c_long)),
            ("CFDictionaryGetValue", PTR, (PTR, PTR)),
            ("CFNumberGetValue", C.c_bool, (PTR, C.c_int, PTR)),
        ):
            bind(self.cf, name, result, *args)
        self.types = {name: bind(self.cf, "CF" + name + "GetTypeID", C.c_ulong)()
                      for name in ("String", "Array", "Dictionary", "Number")}

    def is_type(self, value, name):
        return value and self.cf.CFGetTypeID(value) == self.types[name]

    def matching(self, name):
        value = self.io.IOServiceMatching(name)
        if not value:
            raise OSError("IOServiceMatching failed")
        return value  # Consumed by IOServiceGetMatchingService(s).


def check(status):
    if status:
        raise OSError(f"IOKit status {status}")


def creator(text):
    match = re.fullmatch(r"pid (\d+),\s*(.*)", text)
    return (int(match[1]), match[2]) if match else (None, None)


class GPU:
    def __init__(self):
        self.kit, self.entries, self.keys = IOKit(), [], {}
        self.creators = {}
        io, cf = self.kit.io, self.kit.cf
        iterator = U32()
        try:
            for name in ("IOUserClientCreator", "AppUsage", "accumulatedGPUTime"):
                value = cf.CFStringCreateWithCString(None, name.encode(), 0x08000100)
                if not value:
                    raise OSError("CFString allocation failed")
                self.keys[name] = value
            check(io.IOServiceGetMatchingServices(0, self.kit.matching(b"IOAccelerator"),
                                                 C.byref(iterator)))
            while entry := io.IOIteratorNext(iterator):
                self.entries.append(entry)
            if not self.entries:
                raise OSError("no IOAccelerator")
        except Exception:
            self.close()
            raise
        finally:
            if iterator.value:
                io.IOObjectRelease(iterator)

    def close(self):
        for entry in self.entries:
            self.kit.io.IOObjectRelease(entry)
        for value in self.keys.values():
            self.kit.cf.CFRelease(value)
        self.entries, self.keys = [], {}

    def client(self, entry, ident):
        io, cf = self.kit.io, self.kit.cf
        if ident not in self.creators:
            name = C.create_string_buffer(128)
            check(io.IOObjectGetClass(entry, name))
            if name.value != b"AGXDeviceUserClient":
                self.creators[ident] = None
                return None
            owner = io.IORegistryEntryCreateCFProperty(entry, self.keys["IOUserClientCreator"], None, 0)
            try:
                text = C.create_string_buffer(4096)
                if not self.kit.is_type(owner, "String"):
                    return None
                if not cf.CFStringGetCString(owner, text, len(text), 0x08000100):
                    return None
                pid, name = creator(text.value.decode("utf-8", errors="replace"))
                if pid is None:
                    return None
                self.creators[ident] = pid, name
            finally:
                if owner:
                    cf.CFRelease(owner)
        if self.creators[ident] is None:
            return None
        pid, name = self.creators[ident]
        usage = io.IORegistryEntryCreateCFProperty(entry, self.keys["AppUsage"], None, 0)
        try:
            if not self.kit.is_type(usage, "Array"):
                return None
            counters = []
            for index in range(cf.CFArrayGetCount(usage)):
                item = cf.CFArrayGetValueAtIndex(usage, index)
                if not self.kit.is_type(item, "Dictionary"):
                    continue
                value = cf.CFDictionaryGetValue(item, self.keys["accumulatedGPUTime"])
                number = C.c_int64()
                if (self.kit.is_type(value, "Number") and
                        cf.CFNumberGetValue(value, 4, C.byref(number)) and number.value >= 0):
                    counters.append(number.value)
            return ((pid, ident), (name, sum(counters))) if counters else None
        finally:
            if usage:
                cf.CFRelease(usage)

    def read(self):
        io, result, seen = self.kit.io, {}, set()
        ident = C.c_uint64()
        for entry in self.entries:
            iterator = U32()
            try:
                check(io.IORegistryEntryGetChildIterator(entry, b"IOService", C.byref(iterator)))
                while child := io.IOIteratorNext(iterator):
                    try:
                        check(io.IORegistryEntryGetRegistryEntryID(child, C.byref(ident)))
                        seen.add(ident.value)
                        value = self.client(child, ident.value)
                        if value:
                            result[value[0]] = value[1]
                    finally:
                        io.IOObjectRelease(child)
            finally:
                if iterator.value:
                    io.IOObjectRelease(iterator)
        # Creator and class are immutable for a registry entry, not for a PID.
        self.creators = {key: value for key, value in self.creators.items() if key in seen}
        if not result:
            raise OSError("no GPU counters")
        return result


def parse_ioreg(text):
    result = {}
    for block in text.split("+-o ")[1:]:
        ident = re.search(r", id 0x([0-9a-fA-F]+)", block.splitlines()[0])
        owner = re.search(r'"IOUserClientCreator" = "([^"\n]*)"', block)
        counters = re.findall(r'"accumulatedGPUTime"=(\d+)', block)
        if ident and owner and counters:
            pid, name = creator(owner[1])
            if pid is not None:
                result[pid, int(ident[1], 16)] = name, sum(map(int, counters))
    if not result:
        raise OSError("no ioreg GPU counters")
    return result


class Ioreg:
    def read(self):
        out = subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "AGXDeviceUserClient",
                              "-d", "1", "-w0"], capture_output=True, text=True,
                             check=True, timeout=1)
        return parse_ioreg(out.stdout)

    def close(self):
        pass


class KeyData(C.Structure):
    _fields_ = [("key", U32), ("vers", C.c_uint16 * 3), ("p_limit", U32 * 4),
                ("data_size", U32), ("data_type", U32), ("data_attributes", C.c_ubyte * 4),
                ("result", C.c_ubyte), ("status", C.c_ubyte), ("data8", C.c_ubyte),
                ("data32", U32), ("bytes", C.c_ubyte * 32)]


class SMC:
    def __init__(self):
        self.kit, self.connect, self.gpu_keys = IOKit(), U32(), []
        if C.sizeof(KeyData) != 80:
            raise RuntimeError("SMC KeyData must be 80 bytes")
        io = self.kit.io
        service = io.IOServiceGetMatchingService(0, self.kit.matching(b"AppleSMC"))
        if not service:
            raise OSError("no AppleSMC")
        try:
            lib = C.CDLL("/usr/lib/libSystem.B.dylib")
            task = U32.in_dll(lib, "mach_task_self_").value
            check(io.IOServiceOpen(service, task, 0, C.byref(self.connect)))
            count_key = int.from_bytes(b"#KEY", "big")
            info = self.call(KeyData(key=count_key, data8=9))
            if not info or info.data_size != 4 or info.data_type != int.from_bytes(b"ui32", "big"):
                raise OSError("no SMC key count")
            raw = self.call(KeyData(key=count_key, data_size=4, data8=5))
            if not raw:
                raise OSError("unreadable SMC key count")
            count = int.from_bytes(bytes(raw.bytes[:4]), "big")
            if count > 65536:
                raise OSError("invalid SMC key count")
            self.power_key = int.from_bytes(b"PSTR", "big")
            self.request = KeyData(data_size=4, data8=5)
            self.has_power = self.is_float(self.power_key)
            for index in range(count):
                key = self.call(KeyData(data8=8, data32=index))
                if key and key.key.to_bytes(4, "big").startswith(b"Tg") and self.is_float(key.key):
                    self.gpu_keys.append(key.key)
        except Exception:
            self.close()
            raise
        finally:
            io.IOObjectRelease(service)

    def close(self):
        if self.connect.value:
            self.kit.io.IOServiceClose(self.connect)
            self.connect = U32()

    def call(self, request):
        result, size = KeyData(), C.c_size_t(80)
        check(self.kit.io.IOConnectCallStructMethod(self.connect, 2, C.byref(request), 80,
                                                  C.byref(result), C.byref(size)))
        if size.value != 80:
            raise OSError("short SMC response")
        return result if result.result == 0 else None

    def is_float(self, key):
        info = self.call(KeyData(key=key, data8=9))
        return bool(info and info.data_type == int.from_bytes(b"flt ", "big") and info.data_size == 4)

    def value(self, key):
        self.request.key = key
        raw = self.call(self.request)
        if raw is None:
            raise OSError("SMC read failed")
        value = struct.unpack_from("<f", raw.bytes)[0]
        if math.isfinite(value) and value > 0:
            return value
        return None

    def read(self):
        watts = self.value(self.power_key) if self.has_power else None
        temps = [value for key in self.gpu_keys if (value := self.value(key)) is not None]
        return watts, sum(temps) / len(temps) if temps else None


class Thermal:
    def __init__(self):
        self.lib, self.token = C.CDLL("/usr/lib/libSystem.B.dylib"), C.c_int()
        bind(self.lib, "notify_register_check", U32, C.c_char_p, C.POINTER(C.c_int))
        bind(self.lib, "notify_get_state", U32, C.c_int, C.POINTER(C.c_uint64))
        bind(self.lib, "notify_cancel", U32, C.c_int)
        check(self.lib.notify_register_check(b"com.apple.system.thermalpressurelevel",
                                            C.byref(self.token)))

    def read(self):
        value = C.c_uint64()
        check(self.lib.notify_get_state(self.token, C.byref(value)))
        return value.value

    def close(self):
        self.lib.notify_cancel(self.token)


class Memory:
    def __init__(self):
        self.lib = C.CDLL("/usr/lib/libSystem.B.dylib")
        bind(self.lib, "sysctlbyname", C.c_int, C.c_char_p, PTR, C.POINTER(C.c_size_t), PTR, C.c_size_t)

    def read(self):
        result = {}
        for field, key in (("pressure", b"kern.memorystatus_vm_pressure_level"),
                           ("free_pct", b"kern.memorystatus_level")):
            value, size = C.c_int(), C.c_size_t(C.sizeof(C.c_int))
            status = self.lib.sysctlbyname(key, C.byref(value), C.byref(size), None, 0)
            result[field] = value.value if status == 0 and size.value == C.sizeof(value) else None
        return result

    def close(self):
        pass


class OptionalSensor:
    """Close failed handles; retry once a minute without interrupting other sensors."""

    def __init__(self, factory, empty=None, instance=None):
        self.factory, self.empty, self.instance, self.retry_at = factory, empty, instance, 0

    def read(self):
        if self.instance is None and time.monotonic() < self.retry_at:
            return self.empty
        try:
            if self.instance is None:
                self.instance = self.factory()
            return self.instance.read()
        except Exception:
            self.close()
            self.retry_at = time.monotonic() + 60
            return self.empty

    def close(self):
        if self.instance is not None:
            with contextlib.suppress(Exception):
                self.instance.close()
            self.instance = None


def holder(lock):
    if not lock.is_dir():
        return None
    result = {}
    for key in ("owner", "prio", "pid", "child_pid", "pgid"):
        try:
            value = (lock / key).read_text().strip()
            result[key] = value if key == "owner" else int(value)
        except (OSError, ValueError):
            result[key] = None
    return result


def gpu_percent(previous, current, dt, owner, groups):
    if current is None:
        groups.clear()
        return None, None, None
    for key in list(groups):
        if key not in current:
            del groups[key]
    if previous is None or dt <= 0:
        return None, None, None
    foreign, held = {}, 0.0
    for key, (name, now) in current.items():
        delta = now - previous.get(key, (None, 0))[1]
        if delta <= 0:
            continue
        pid, _ = key
        pct = delta * 100 / (dt * 1e9)
        excluded = False
        if owner:
            if key not in groups:
                try:
                    groups[key] = os.getpgid(pid)
                except OSError:
                    pass  # Retry if the process is still visible next time.
            excluded = (pid in (owner["pid"], owner["child_pid"]) or
                        (owner["pgid"] is not None and groups.get(key) == owner["pgid"]))
        if excluded:
            held += pct
        else:
            item = foreign.setdefault(str(pid), {"name": name, "pct": 0.0})
            item["pct"] += pct
    return foreign, sum(item["pct"] for item in foreign.values()), held


class Front:
    def __init__(self, every, stop):
        self.value, self.thread = None, None
        if every:
            self.thread = threading.Thread(target=self.run, args=(every, stop), daemon=True)
            self.thread.start()

    def run(self, every, stop):
        def command(*args):
            return subprocess.run(["/usr/bin/lsappinfo", *args], capture_output=True,
                                  text=True, check=True, timeout=1).stdout.strip()
        while not stop.is_set():
            try:
                asn = command("front")
                name = command("info", "-only", "name", asn)
                match = (re.search(r'"name"\s*=\s*"(.*)"', name) or
                         re.match(r'^"(.*)"\s+ASN:', name))
                self.value = match[1] if match else None
            except Exception:
                self.value = None
            if stop.wait(every):
                break


class Watch:
    def __init__(self, args, stop):
        native = None
        try:
            native = GPU()
            self.previous = native.read()
            self.gpu_src = "iokit"
        except Exception:
            if native:
                native.close()
            self.previous, self.gpu_src, native = None, "ioreg", None
        self.gpu = OptionalSensor(GPU if native else Ioreg, instance=native)
        self.smc = OptionalSensor(SMC, (None, None))
        self.thermal = OptionalSensor(Thermal)
        self.memory = OptionalSensor(Memory, {"pressure": None, "free_pct": None})
        self.smc.read()
        self.thermal.read()
        self.memory.read()
        self.front = Front(args.front_every, stop)
        self.lock = pathlib.Path(os.environ.get("GPU_LOCK") or "~/.cache/saragossa/gpu.lock").expanduser()
        self.groups, self.cpu_at = {}, 0
        self.previous_holder = None
        # Date the baseline after startup enumeration, at the same point as later reads.
        self.previous = self.gpu.read()
        self.at = time.monotonic()
        self.interval = args.interval

    def header(self):
        return dict(kind="header", version=1, gpu_src=self.gpu_src,
                    smc=self.smc.instance is not None, pid=os.getpid(), interval=self.interval)

    def sample(self):
        current = self.gpu.read()
        now, mono = time.time(), time.monotonic()
        dt = mono - self.at
        try:
            owner = holder(self.lock)
        except OSError:
            owner = None
        if owner != self.previous_holder:
            self.groups.clear()
        self.previous_holder = owner
        gpu, foreign, held = gpu_percent(self.previous, current, dt, owner, self.groups)
        self.previous, self.at = current, mono
        try:
            load = list(os.getloadavg())
        except OSError:
            load = None
        watts, temp = self.smc.read()
        row = dict(kind="s", t=now, mono=mono, dt=dt, load=load, gpu=gpu,
                   gpu_foreign_pct=foreign, gpu_holder_pct=held, gpu_ok=gpu is not None,
                   holder=owner, thermal=self.thermal.read(), mem=self.memory.read(),
                   watts=watts, gpu_temp_c=temp, front=self.front.value)
        if mono >= self.cpu_at:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            row["self_cpu_s"] = usage.ru_utime + usage.ru_stime
            self.cpu_at = mono + 60
        return row

    def close(self):
        for sensor in (self.gpu, self.smc, self.thermal, self.memory):
            sensor.close()
        if self.front.thread:
            self.front.thread.join(timeout=2.1)


class Log:
    def __init__(self, directory, keep_days):
        self.directory, self.keep_days = directory, keep_days
        self.day, self.handle = None, None
        directory.mkdir(parents=True, exist_ok=True)

    def rotate(self, now, header):
        day = datetime.datetime.fromtimestamp(now).date()
        if day == self.day:
            return
        self.close()
        self.handle = (self.directory / f"watch-{day:%Y%m%d}.jsonl").open("a", encoding="utf-8")
        self.day = day
        self.write(header)
        cutoff = day - datetime.timedelta(days=self.keep_days)
        for path in self.directory.glob("watch-*.jsonl"):
            try:
                date = datetime.datetime.strptime(path.stem, "watch-%Y%m%d").date()
                if date < cutoff:
                    path.unlink()
            except (OSError, ValueError):
                pass

    def write(self, row):
        self.handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.handle.flush()

    def close(self):
        if self.handle:
            self.handle.close()
            self.handle = None


def selftest():
    from unittest.mock import Mock, call, patch

    before = {(7, 1): ("gone", 10**10), (7, 2): ("app", 10**9), (8, 3): ("held", 0)}
    after = {(7, 2): ("app", 3 * 10**9), (7, 4): ("new", 10**10), (8, 3): ("held", 10**9)}
    owner = dict(pid=8, child_pid=None, pgid=None)
    gpu, foreign, held = gpu_percent(before, after, 1, owner, {})
    assert foreign == 1200 and held == 100 and gpu["7"]["pct"] == 1200
    assert gpu_percent({}, after, 1, owner, {})[1:] == (1300, 100)
    assert gpu_percent(after, {(7, 2): ("app", 10**9)}, 1, None, {}) == ({}, 0, 0)
    assert gpu_percent(after, after, 1, None, {}) == ({}, 0, 0)
    assert gpu_percent(None, after, 1, owner, {}) == (None, None, None)
    groups = {(7, 2): 20}
    assert gpu_percent(after, None, 1, owner, groups) == (None, None, None) and not groups

    # A reused PID with a new registry entry must get a fresh process group.
    owner = dict(pid=8, child_pid=None, pgid=20)
    groups = {(7, 2): 20}
    fresh = {(7, 4): ("new", 10**9)}
    with patch.object(os, "getpgid", return_value=30) as getpgid:
        assert gpu_percent(before, fresh, 1, owner, groups)[1:] == (100, 0)
        assert groups == {(7, 4): 30}
        assert gpu_percent({}, fresh, 1, owner, groups)[1:] == (100, 0)
        getpgid.assert_called_once_with(7)
    gpu_percent(fresh, {}, 1, owner, groups)
    assert not groups

    # Keep the cache for the same holder, but refresh it on a holder handover.
    watch = Watch.__new__(Watch)
    watch.previous, watch.at, watch.cpu_at = fresh, 0, math.inf
    watch.groups, watch.previous_holder, watch.lock = {}, None, pathlib.Path("unused")
    watch.gpu = Mock()
    watch.gpu.read.side_effect = [{(7, 4): ("new", i * 10**9)} for i in (2, 3, 4)]
    watch.smc, watch.thermal, watch.memory, watch.front = Mock(), Mock(), Mock(), Mock(value=None)
    watch.smc.read.return_value = (None, None)
    watch.thermal.read.return_value = watch.memory.read.return_value = None
    with patch(__name__ + ".holder", side_effect=[owner, owner, dict(owner, pgid=30)]), \
            patch.object(time, "monotonic", side_effect=[1, 2, 3]), \
            patch.object(os, "getpgid", side_effect=[20, 30]) as getpgid:
        for _ in range(3):
            row = watch.sample()
            assert row["gpu_foreign_pct"] == 0 and row["gpu_holder_pct"] == 100
        assert getpgid.call_args_list == [call(7), call(7)]
    with contextlib.closing(GPU()) as native:
        first, second = native.read(), Ioreg().read()
    common = first.keys() & second.keys()
    overlap = len(common) / max(len(first), len(second))
    close = sum(abs(first[key][1] - second[key][1]) <= max(1e6, second[key][1] * .05)
                for key in common)
    ok = overlap >= .9 and bool(common) and close / len(common) >= .95
    print(json.dumps(dict(ok=ok, iokit_clients=len(first), ioreg_clients=len(second),
                          common=len(common), within_5pct_or_1ms=close)))
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--dir", default=WATCH_DIR)
    parser.add_argument("--keep-days", type=int, default=14)
    parser.add_argument("--front-every", type=float, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if (not math.isfinite(args.interval) or args.interval <= 0 or args.keep_days < 0 or
            not math.isfinite(args.front_every) or args.front_every < 0):
        parser.error("interval must be positive; keep-days and front-every must be nonnegative")
    if args.selftest:
        return selftest()
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    watch, log = Watch(args, stop), None
    try:
        if args.once:
            if not stop.wait(1):
                print(json.dumps(watch.sample(), ensure_ascii=False, allow_nan=False))
            return 0
        log = Log(pathlib.Path(args.dir).expanduser(), args.keep_days)
        log.rotate(time.time(), watch.header())
        while not stop.is_set():
            # Recompute the wall boundary after each read; missed ticks are not replayed.
            delay = args.interval - time.time() % args.interval
            if stop.wait(delay):
                break
            row = watch.sample()
            log.rotate(row["t"], watch.header())
            log.write(row)
    finally:
        stop.set()
        watch.close()
        if log:
            log.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"measure_watch: {error}", file=sys.stderr)
        raise SystemExit(1)
