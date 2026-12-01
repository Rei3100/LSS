"""Sample owner load on Windows and defer development starts on shared resources."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import math
import os
import re
import time


@dataclass(frozen=True)
class Resource:
    threshold: float
    unit: str


# Admission policy. Memory is a footprint; utilization and I/O are sampled rates.
RESOURCES = {
    "gpu": Resource(55, "%"),
    "gpu-memory": Resource(8, "GiB"),
    "cpu": Resource(45, "%"),
    "memory": Resource(70, "%"),
    "disk": Resource(64, "MiB/s"),
}
SAMPLE_INTERVAL = 1.0
SUSTAINED_SECONDS = 5.0
RATE_WINDOW = 0.25
WAIT_TIMEOUT = 60.0
DEVELOPMENT_NAMES = frozenset({
    "codex", "claude", "node", "cargo", "rustc", "rustdoc", "python", "pythonw",
    "pytest", "py", "git", "git-lfs", "cl", "link", "msbuild", "cmake", "ninja",
    "llama-server",
})
DEFERRED = 3
GPU_NEEDS = ("gpu", "gpu-memory")
GIB = 1024**3
GPU_INSTANCE = re.compile(r"pid_(\d+)_(.*)", re.IGNORECASE)

# English counter paths work on localized Windows through PdhAddEnglishCounterW.
COUNTERS = {
    "processes": ("Process(*)", {
        "IDProcess": "ID Process", "CreatingProcessID": "Creating Process ID",
        "ElapsedTime": "Elapsed Time", "PercentProcessorTime": "% Processor Time",
        "WorkingSetPrivate": "Working Set - Private", "IOReadBytesPersec": "IO Read Bytes/sec",
        "IOWriteBytesPersec": "IO Write Bytes/sec",
    }),
    "engines": ("GPU Engine(*)", {"UtilizationPercentage": "Utilization Percentage"}),
    "gpu_memory": ("GPU Process Memory(*)", {"DedicatedUsage": "Dedicated Usage",
                                           "SharedUsage": "Shared Usage"}),
    "disks": ("PhysicalDisk(*)", {"DiskReadBytesPersec": "Disk Read Bytes/sec",
                                 "DiskWriteBytesPersec": "Disk Write Bytes/sec"}),
}


class CounterValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]


class CounterItem(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("counter", CounterValue)]


def counter_values(pdh, handle):
    size, count = wintypes.DWORD(), wintypes.DWORD()
    flags = 0x00000200 | 0x00008000  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
    status = pdh.PdhGetFormattedCounterArrayW(handle, flags, ctypes.byref(size), ctypes.byref(count), None)
    if status & 0xFFFFFFFF != 0x800007D2:  # PDH_MORE_DATA
        return {}
    buffer = ctypes.create_string_buffer(size.value)
    if pdh.PdhGetFormattedCounterArrayW(handle, flags, ctypes.byref(size), ctypes.byref(count), buffer):
        return {}
    items = ctypes.cast(buffer, ctypes.POINTER(CounterItem))
    return {items[i].name: items[i].counter.value for i in range(count.value)
            if items[i].counter.status in (0, 1)}


def total_memory_kib():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (field, ctypes.c_uint64) for field in
            ("total", "available", "page", "available_page", "virtual", "available_virtual", "extended")
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return status.total // 1024
    return None


def read_counters(window):
    pdh = ctypes.WinDLL("pdh")
    query = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)):
        return {}
    try:
        handles = {}
        for group, (object_name, fields) in COUNTERS.items():
            for field, counter in fields.items():
                handle = ctypes.c_void_p()
                path = "\\" + object_name + "\\" + counter
                if not pdh.PdhAddEnglishCounterW(query, ctypes.c_wchar_p(path), 0, ctypes.byref(handle)):
                    handles[group, field] = handle
        if not handles or pdh.PdhCollectQueryData(query):
            return {}
        time.sleep(window)
        if pdh.PdhCollectQueryData(query):
            return {}
        rows = defaultdict(dict)
        for (group, field), handle in handles.items():
            for name, value in counter_values(pdh, handle).items():
                rows[group].setdefault(name, {"Name": name})[field] = value
        data = {group: list(instances.values()) for group, instances in rows.items()}
        data["processes"] = [row for row in data.get("processes", [])
                             if "IDProcess" in row and "CreatingProcessID" in row]
        data["system"] = [{"TotalVisibleMemorySize": total_memory_kib()}]
        return data
    finally:
        pdh.PdhCloseQuery(query)


def development_pids(processes):
    """Exclude named development processes and their descendants."""
    children = defaultdict(list)
    pending = [os.getpid()]
    ages = {row["IDProcess"]: row.get("ElapsedTime") for row in processes}
    for row in processes:
        pid = row["IDProcess"]
        parent = row["CreatingProcessID"]
        parent_age = ages.get(parent)
        age = ages[pid]
        # An older child retained the ID of a parent that Windows has reused.
        if parent_age is None or age is None or parent_age >= age:
            children[parent].append(pid)
        name = row["Name"].casefold().split("#", 1)[0].removesuffix(".exe")
        if name in DEVELOPMENT_NAMES:
            pending.append(pid)
    excluded = {0, 4}
    while pending:
        pid = pending.pop()
        if pid not in excluded:
            excluded.add(pid)
            pending.extend(children[pid])
    return excluded


def owner_load(data):
    """Aggregate attributable counters without reporting process names or IDs."""
    load = dict.fromkeys(RESOURCES)
    processes = data.get("processes")
    if not processes:
        return load
    excluded = development_pids(processes)
    owner = {row["IDProcess"]: row for row in processes if row["IDProcess"] not in excluded}
    development = [row for row in processes if row["IDProcess"] in excluded and row["IDProcess"] > 4]
    system = (data.get("system") or [{}])[0]
    measurements = {
        "cpu": lambda: min(100, sum(row["PercentProcessorTime"] for row in owner.values())
                           / (os.cpu_count() or 1)),
        "memory": lambda: min(100, 100 * sum(row["WorkingSetPrivate"] for row in owner.values())
                              / (system["TotalVisibleMemorySize"] * 1024)),
        "disk": lambda: disk_load(data.get("disks"), owner.values(), development),
        "gpu": lambda: gpu_load(data.get("engines"), owner, memory=False),
        "gpu-memory": lambda: gpu_load(data.get("gpu_memory"), owner, memory=True),
    }
    for resource, measure in measurements.items():
        try:
            load[resource] = measure()
        except (KeyError, TypeError, ZeroDivisionError):
            # One unavailable field must not hide other resources.
            continue
    return load


def disk_load(disks, owner, development):
    # Process I/O also includes devices and network. Bound each direction by
    # physical traffic remaining after allowing for development I/O.
    disk = next((row for row in disks or [] if row["Name"] == "_Total"), None)
    if disk is None:
        return None
    disk_bytes = 0
    for direction in ("Read", "Write"):
        counter = f"IO{direction}BytesPersec"
        remaining = disk[f"Disk{direction}BytesPersec"] - sum(row[counter] for row in development)
        disk_bytes += min(max(0, remaining), sum(row[counter] for row in owner))
    return disk_bytes / 1024**2


def gpu_load(instances, owner, *, memory):
    if instances is None:
        return None
    totals = defaultdict(int)
    for row in instances:
        match = GPU_INSTANCE.fullmatch(row["Name"])
        if not match or int(match[1]) not in owner:
            continue
        totals[match[2]] += (row["DedicatedUsage"] + row["SharedUsage"] if memory
                             else row["UtilizationPercentage"])
    # Parallel engines do not share a 100% budget.
    peak = max(totals.values(), default=0)
    return peak / GIB if memory else min(100, peak)


def sample_load(timeout=RATE_WINDOW):
    if os.name != "nt":
        return dict.fromkeys(RESOURCES)
    try:
        return owner_load(read_counters(min(RATE_WINDOW, timeout)))
    except OSError:
        return dict.fromkeys(RESOURCES)


def format_load(load):
    return ", ".join(f"{name}={value:.1f} {resource.unit}" if (value := load.get(name)) is not None
                     else f"{name}=UNKNOWN" for name, resource in RESOURCES.items())


def check(needs, *, wait=False, timeout=WAIT_TIMEOUT, report=print):
    """Return 3 for sustained contention, or 0 when the requested resources clear."""
    deadline = time.monotonic() + (timeout if wait else SUSTAINED_SECONDS + 2 * SAMPLE_INTERVAL)
    since = {}
    previous_conflicts = set()
    while (remaining := deadline - time.monotonic()) > 0:
        load = sample_load(remaining)
        now = time.monotonic()
        since = {name: since.get(name, now) for name in needs
                 if load.get(name) is not None and load[name] > RESOURCES[name].threshold}
        conflicts = {name for name, start in since.items() if now - start >= SUSTAINED_SECONDS}
        if conflicts and conflicts != previous_conflicts:
            report("Deferred: sustained owner load on " + ", ".join(sorted(conflicts))
                   + " (" + format_load(load) + ")")
        if conflicts and not wait:
            return DEFERRED
        if not since or (previous_conflicts and not conflicts):
            return 0
        previous_conflicts = conflicts
        time.sleep(max(0, min(SAMPLE_INTERVAL, deadline - time.monotonic())))
    if previous_conflicts:
        report("Deferred: timed out waiting for owner load to clear")
        return DEFERRED
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--needs", help="comma-separated resources: " + ", ".join(RESOURCES))
    parser.add_argument("--wait", action="store_true", help="wait for sustained contention to clear")
    parser.add_argument("--timeout", type=float, default=WAIT_TIMEOUT, help="maximum wait in seconds")
    args = parser.parse_args(argv)
    if args.needs is None:
        if args.wait:
            parser.error("--wait requires --needs")
        print("Owner load: " + format_load(sample_load()))
        return 0
    needs = tuple(name.strip() for name in args.needs.split(","))
    if any(name not in RESOURCES for name in needs):
        parser.error("--needs accepts " + ", ".join(RESOURCES))
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")
    return check(needs, wait=args.wait, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
