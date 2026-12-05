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
import json
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

try:
    from . import devenv_vars
    from .dev_state import dev_state_root
except ImportError:
    import devenv_vars
    from dev_state import dev_state_root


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
SUSTAINED_SECONDS = 12.0
RATE_WINDOW = 0.25
WAIT_TIMEOUT = 60.0
MAX_SAMPLE_GAP = 3 * SAMPLE_INTERVAL
DEFERRED = 3
GPU_NEEDS = ("gpu", "gpu-memory")
GIB = 1024**3
GPU_INSTANCE = re.compile(r"pid_(\d+)_(.*)", re.IGNORECASE)

# English counter paths work on localized Windows through PdhAddEnglishCounterW.
COUNTERS = {
    "processes": ("Process(*)", {
        "IDProcess": "ID Process", "CreatingProcessID": "Creating Process ID",
        "ElapsedTime": "Elapsed Time", "PercentProcessorTime": "% Processor Time",
        "WorkingSetPrivate": "Working Set - Private",
    }),
    "engines": ("GPU Engine(*)", {"UtilizationPercentage": "Utilization Percentage"}),
    "gpu_memory": ("GPU Process Memory(*)", {"DedicatedUsage": "Dedicated Usage"}),
    "adapter_memory": ("GPU Adapter Memory(*)", {"DedicatedUsage": "Dedicated Usage"}),
    "disks": ("PhysicalDisk(*)", {"DiskReadBytesPersec": "Disk Read Bytes/sec",
                                 "DiskWriteBytesPersec": "Disk Write Bytes/sec"}),
}


class CounterValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]


class CounterItem(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("counter", CounterValue)]


def counter_values(pdh, handle):
    """Instance values in array order; a value that could not be read is None.

    The array repeats an instance name for processes that share it (two `python` processes), so a
    caller keys instances by name and occurrence, never by name alone.
    """
    size, count = wintypes.DWORD(), wintypes.DWORD()
    flags = 0x00000200 | 0x00008000  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
    status = pdh.PdhGetFormattedCounterArrayW(handle, flags, ctypes.byref(size), ctypes.byref(count), None)
    if status & 0xFFFFFFFF != 0x800007D2:  # PDH_MORE_DATA
        return []
    buffer = ctypes.create_string_buffer(size.value)
    if pdh.PdhGetFormattedCounterArrayW(handle, flags, ctypes.byref(size), ctypes.byref(count), buffer):
        return []
    items = ctypes.cast(buffer, ctypes.POINTER(CounterItem))
    return [(items[i].name, items[i].counter.value if items[i].counter.status in (0, 1) else None)
            for i in range(count.value)]


def instance_rows(values_by_field):
    """Join per-field instance arrays into rows, matching repeated names by their occurrence."""
    rows = {}
    for field, values in values_by_field.items():
        seen = defaultdict(int)
        for name, value in values:
            key = (name, seen[name])
            seen[name] += 1
            row = rows.setdefault(key, {"Name": name})
            if value is not None:
                row[field] = value
    return list(rows.values())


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


def total_cuda_vram_bytes():
    """Read the CUDA adapter's dedicated capacity from the Windows display mappings."""
    import winreg

    machine = winreg.HKEY_LOCAL_MACHINE
    prefix = "\\registry\\machine\\"
    capacities = set()
    try:
        with winreg.OpenKey(machine, r"HARDWARE\DEVICEMAP\VIDEO") as devices:
            _, mappings, _ = winreg.QueryInfoKey(devices)
            for index in range(mappings):
                _, path, _ = winreg.EnumValue(devices, index)
                if not isinstance(path, str) or not path.casefold().startswith(prefix):
                    continue
                try:
                    adapter = winreg.OpenKey(machine, path[len(prefix):])
                except FileNotFoundError:
                    continue
                with adapter:
                    try:
                        pci_id, _ = winreg.QueryValueEx(adapter, "MatchingDeviceId")
                    except FileNotFoundError:
                        continue  # Virtual displays can lack a PCI ID.
                    if not isinstance(pci_id, str) or not pci_id.casefold().startswith(r"pci\ven_10de&"):
                        continue
                    capacity, kind = winreg.QueryValueEx(adapter, "HardwareInformation.qwMemorySize")
                    if kind != winreg.REG_QWORD or capacity <= 0:
                        return None
                    capacities.add(capacity)
    except OSError:
        return None
    # Multiple display mappings for an adapter can report the same capacity.
    return capacities.pop() if len(capacities) == 1 else None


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
        started = time.monotonic()
        before = job_storage()
        time.sleep(window)
        after = job_storage()
        if pdh.PdhCollectQueryData(query):
            return {}
        elapsed = time.monotonic() - started
        fields = defaultdict(dict)
        for (group, field), handle in handles.items():
            fields[group][field] = counter_values(pdh, handle)
        data = {group: instance_rows(values) for group, values in fields.items()}
        data["processes"] = [row for row in data.get("processes", [])
                             if "IDProcess" in row]
        data["system"] = [{"TotalVisibleMemorySize": total_memory_kib(),
                           "TotalDedicatedVideoMemory": total_cuda_vram_bytes()}]
        data["development_disk"] = storage_rates(before, after, elapsed)
        return data
    finally:
        pdh.PdhCloseQuery(query)


def state_directory():
    private = devenv_vars.get("PRIVATE_ROOT")
    if private and Path(private).is_absolute() and not devenv_vars.contains("DEV_STATE"):
        return Path(private) / "run" / "restart" / "pc-load"
    return dev_state_root() / "pc-load"


def write_state(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_state(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def registered_job(name, *, storage=False):
    return registered_work("job", {"name": name, "storage": storage})


def retain_job(name, *, storage=False):
    write_state(state_directory() / f"job-{uuid4().hex}.json",
                {"name": name, "storage": storage, "retained": True})


def registered_process():
    try:
        from .process_state import identity
    except ImportError:
        from process_state import identity
    return registered_work("process", identity())


@contextmanager
def registered_work(kind, value):
    try:
        path = state_directory() / f"{kind}-{uuid4().hex}.json"
        write_state(path, value)
    except (OSError, ValueError):
        # Missing attribution is conservative: those processes count as owner load.
        yield
        return
    try:
        yield
    finally:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def registered_jobs():
    try:
        from .strata_process_job import job_members
    except ImportError:
        from strata_process_job import job_members

    for path in state_directory().glob("job-*.json"):
        registration = read_state(path)
        if isinstance(registration, dict) and isinstance(registration.get("name"), str):
            name = registration["name"]
            if registration.get("retained") is True and not job_members(name):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            yield name, registration.get("storage") is True


def job_storage():
    try:
        from .strata_process_job import inspect_job
    except ImportError:
        from strata_process_job import inspect_job
    jobs = {}
    for name, accounted in registered_jobs():
        if not accounted:
            continue
        members, totals = inspect_job(name, storage=True)
        if totals is not None:
            jobs[name] = (set(members), totals)
    return jobs


def storage_rates(before, after, elapsed):
    """Use only matched, non-overlapping Job storage deltas."""
    if elapsed <= 0:
        return (0.0, 0.0)
    jobs = before.keys() & after.keys()
    members = {name: before[name][0] | after[name][0] for name in jobs}
    measured = set()
    totals = [0, 0]
    # A nested Job shares its processes with the containing Job. Prefer the
    # enclosing accounting and never subtract the same disk bytes twice.
    for name in sorted(jobs, key=lambda key: (-len(members[key]), key)):
        if not members[name] or measured & members[name]:
            continue
        delta = [end - start for start, end in zip(before[name][1], after[name][1])]
        if any(value < 0 for value in delta):
            continue
        measured.update(members[name])
        for index, value in enumerate(delta):
            totals[index] += value
    return tuple(total / elapsed for total in totals)


def development_pids(processes=()):
    """Read the current membership of launcher-owned Windows Jobs."""
    try:
        from .strata_process_job import job_members
    except ImportError:
        from strata_process_job import job_members
    excluded = {0, 4, os.getpid()}
    for name, _ in registered_jobs():
        excluded.update(job_members(name))
    try:
        from .process_state import observe
    except ImportError:
        from process_state import observe
    children = defaultdict(list)
    ages = {row["IDProcess"]: row.get("ElapsedTime") for row in processes}
    for row in processes:
        parent, age = row.get("CreatingProcessID"), row.get("ElapsedTime")
        parent_age = ages.get(parent)
        if age is not None and parent_age is not None and age <= parent_age:
            children[parent].append(row["IDProcess"])
    for path in state_directory().glob("process-*.json"):
        root = read_state(path)
        if not isinstance(root, dict) or observe(root) != "RUNNING":
            continue
        pending = [root["pid"]]
        seen = set()
        while pending:
            pid = pending.pop()
            if pid not in seen:
                seen.add(pid)
                pending.extend(children[pid])
        excluded.update(seen)
    return excluded


class Load(dict):
    def __init__(self):
        super().__init__(dict.fromkeys(RESOURCES))
        self.incomplete = set()
        self.total_memory_bytes = 0
        self.total_vram_gib = None
        self.adapter_vram_bytes = None
        self.used_vram_gib = None
        self.trial_vram_credit_gib = 0
        self.video_decode = None
        self.gpu_3d = None


def owner_load(data, *, own_pids=None, vram_baseline=None):
    """Aggregate known owner counters and retain incomplete lower bounds."""
    load = Load()
    processes = data.get("processes") or []
    excluded = data.get("development", {0, 4, os.getpid()})
    owner = {row["IDProcess"]: row for row in processes if row["IDProcess"] not in excluded}
    system = (data.get("system") or [{}])[0]
    load.total_memory_bytes = (system.get("TotalVisibleMemorySize") or 0) * 1024
    capacity = system.get("TotalDedicatedVideoMemory")
    if capacity is not None and math.isfinite(capacity) and capacity > 0:
        load.total_vram_gib = capacity / GIB
    load.adapter_vram_bytes = adapter_vram_usage(data.get("adapter_memory"))
    if load.adapter_vram_bytes is not None:
        # Capacity has no counter name. Use the busiest adapter for headroom.
        load.used_vram_gib = max(load.adapter_vram_bytes.values()) / GIB
    if own_pids is not None:
        load.trial_vram_credit_gib = trial_vram_credit(
            load.adapter_vram_bytes, data.get("gpu_memory"), own_pids, vram_baseline)

    for resource, field, denominator in (
        ("cpu", "PercentProcessorTime", os.cpu_count() or 1),
        ("memory", "WorkingSetPrivate", load.total_memory_bytes / 100),
    ):
        values = [row[field] for row in owner.values() if row.get(field) is not None]
        if denominator and processes and (values or not owner):
            load[resource] = min(100, sum(values) / denominator)
        if processes and len(values) < len(owner):
            load.incomplete.add(resource)

    load["disk"], incomplete = disk_load(data.get("disks"), data.get("development_disk", (0, 0)))
    if incomplete:
        load.incomplete.add("disk")
    for resource, group in (("gpu", "engines"), ("gpu-memory", "gpu_memory")):
        if processes:
            load[resource], incomplete = gpu_load(data.get(group), owner, memory=resource == "gpu-memory",
                                                  adapters=data.get("adapter_memory"))
            if incomplete:
                load.incomplete.add(resource)
    engines = data.get("engines")
    if processes and engines:
        # The desktop compositor draws every window, so its 3D work repeats what the apps already show.
        compositor = {row["IDProcess"] for row in processes if str(row.get("Name", "")).lower() == "dwm"}
        for attribute, suffix in (("video_decode", "_engtype_videodecode"), ("gpu_3d", "_engtype_3d")):
            rows = [row for row in engines if row["Name"].lower().endswith(suffix)]
            skip = excluded | compositor if attribute == "gpu_3d" else excluded
            value, incomplete = gpu_load(rows, {pid: row for pid, row in owner.items() if pid not in skip},
                                         memory=False, excluded=skip)
            if incomplete:
                load.incomplete.add(attribute)
            if not incomplete or value:
                setattr(load, attribute, value)
    return load


def disk_load(disks, development_rates):
    # Subtract only bytes the Windows storage stack attributes to a Job.
    # Unattributed physical traffic remains part of the measured load.
    disk = next((row for row in disks or [] if row["Name"] == "_Total"), None)
    if disk is None:
        return None, False
    values = [max(0, disk[field] - rate)
              for field, rate in zip(("DiskReadBytesPersec", "DiskWriteBytesPersec"), development_rates)
              if disk.get(field) is not None]
    return (sum(values) / 1024**2 if values else None), len(values) != 2


def gpu_load(instances, owner, *, memory, adapters=None, excluded=None):
    """Owner GPU engine peak (%) or dedicated memory (GiB) on the busiest adapter.

    Per-process dedicated memory includes allocations shared between processes, so the sum can count
    one allocation several times. An adapter's owner memory is therefore at most what the adapter
    holds beyond development's dedicated memory. Without the adapter reading, or with a development
    row unreadable, the sum is only an upper bound: that adapter's owner memory is unknown, never a
    reason to defer, and the reading is incomplete. Shared GPU memory is system memory, not GPU memory.
    """
    if instances is None:
        return None, False
    totals = defaultdict(int)
    development = defaultdict(int)
    unreadable = set()
    incomplete = False
    field = "DedicatedUsage" if memory else "UtilizationPercentage"
    for row in instances:
        match = GPU_INSTANCE.fullmatch(row["Name"])
        if not match:
            if excluded is not None:
                incomplete = True
            continue
        pid = int(match[1])
        value = row.get(field)
        if value is not None and (not math.isfinite(value) or value < 0):
            value = None
        # For media checks, a PID absent from the process sample could have
        # started between the two counters. Count it unless it is excluded.
        is_owner = pid in owner if excluded is None else pid not in excluded
        if not is_owner:
            if memory and value is None:
                unreadable.add(match[2])
            elif memory:
                development[match[2]] += value
            continue
        if value is None:
            incomplete = True
        else:
            totals[match[2]] += value
    if memory:
        used = {row["Name"]: row["DedicatedUsage"] for row in adapters or [] if row.get("DedicatedUsage") is not None}
        unknown = {adapter for adapter in totals if adapter not in used or adapter in unreadable}
        if unknown:
            incomplete = True
        totals = {adapter: min(total, max(0, used[adapter] - development[adapter]))
                  for adapter, total in totals.items() if adapter not in unknown}
        if unknown and not totals:
            return None, incomplete
    # Parallel engines do not share a 100% budget.
    peak = max(totals.values(), default=0)
    return (peak / GIB if memory else min(100, peak)), incomplete


def adapter_vram_usage(adapters):
    used = {}
    for row in adapters or ():
        name, value = row["Name"], row.get("DedicatedUsage")
        if name in used or value is None or not math.isfinite(value) or value < 0:
            return None
        used[name] = value
    return used or None


def trial_vram_credit(adapters, processes, own_pids, baseline):
    """Bound the model's already resident usage for the remaining allocation budget."""
    if adapters is None or baseline is None or baseline.keys() != adapters.keys() or not processes:
        return None
    largest = defaultdict(int)
    for row in processes:
        match = GPU_INSTANCE.fullmatch(row["Name"])
        if not match:
            return None
        pid, adapter = match.groups()
        if int(pid) not in own_pids:
            continue
        value = row.get("DedicatedUsage")
        if adapter not in adapters or value is None or not math.isfinite(value) or value < 0:
            return None
        largest[adapter] = max(largest[adapter], value)
    # A shared allocation may appear in several process rows. Credit at most
    # one trial process per adapter, bounded by the observed adapter increase.
    peak_after_credit = max(used - min(max(0, used - baseline[adapter]), largest[adapter])
                            for adapter, used in adapters.items())
    return (max(adapters.values()) - peak_after_credit) / GIB


def sample_load(timeout=RATE_WINDOW, *, own_job=None, vram_baseline=None):
    if os.name != "nt":
        return dict.fromkeys(RESOURCES)
    try:
        data = read_counters(min(RATE_WINDOW, timeout))
        data["development"] = development_pids(data.get("processes", ()))
        own_pids = None
        if own_job is not None:
            own_pids = set(own_job.members())
            data["development"].update(own_pids)
        return owner_load(data, own_pids=own_pids, vram_baseline=vram_baseline)
    except (OSError, ValueError, RuntimeError):
        return dict.fromkeys(RESOURCES)


def format_load(load):
    return ", ".join(f"{name}={value:.1f} {resource.unit}" if (value := load.get(name)) is not None
                     else f"{name}=UNKNOWN" for name, resource in RESOURCES.items())


def observation(load, now, previous):
    timestamp = previous.get("at", -1)
    recent = 0 <= now - timestamp <= MAX_SAMPLE_GAP
    prior = previous.get("since", {}) if recent else {}
    return {"at": now, "since": {
        name: prior.get(name, now)
        for name, resource in RESOURCES.items()
        if load.get(name) is not None and load[name] > resource.threshold
    }}


def history_path():
    return state_directory() / "owner-load.json"


def saved_observation():
    try:
        return read_state(history_path()) or {}
    except (OSError, ValueError):
        return {}


def publish_observation(current):
    if os.name == "nt":
        try:
            if saved_observation().get("at", -1) <= current["at"]:
                write_state(history_path(), current)
        except OSError:
            pass


def observe_load():
    load = sample_load()
    publish_observation(observation(load, time.monotonic(), saved_observation()))
    return load


def check(needs, *, wait=False, timeout=WAIT_TIMEOUT, report=print, once=False):
    """Check sustained contention, using a fresh sample to confirm cached history.

    With `once`, a single sample decides: sustained load defers, anything else admits. A caller
    holding a shared lock uses it so that the check cannot keep the lock while load alternates.
    """
    deadline = time.monotonic() + timeout if wait else math.inf
    previous = saved_observation()
    previous_conflicts = set()
    retried = set()
    while (remaining := deadline - time.monotonic()) > 0:
        load = sample_load(remaining)
        now = time.monotonic()
        current = observation(load, now, previous)
        publish_observation(current)
        previous = current
        high = set(needs) & current["since"].keys()
        conflicts = {name for name in high if now - current["since"][name] >= SUSTAINED_SECONDS}
        if conflicts and conflicts != previous_conflicts:
            report("Deferred: sustained owner load on " + ", ".join(sorted(conflicts))
                   + " (" + format_load(load) + ")")
        if conflicts and not wait:
            return DEFERRED
        if once:
            return 0
        incomplete = (set(needs) & getattr(load, "incomplete", set())) - high
        pending = high | (incomplete - retried)
        retried = incomplete
        if not pending:
            return 0
        previous_conflicts = conflicts
        time.sleep(max(0, min(SAMPLE_INTERVAL, deadline - time.monotonic())))
    report("Deferred: timed out waiting for owner load to clear")
    return DEFERRED


def parse_needs(value):
    needs = tuple(name.strip() for name in value.split(","))
    if any(name not in RESOURCES for name in needs):
        raise argparse.ArgumentTypeError("expected resources from " + ", ".join(RESOURCES))
    return needs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--needs", type=parse_needs, help="comma-separated resources: " + ", ".join(RESOURCES))
    parser.add_argument("--wait", action="store_true", help="wait for sustained contention to clear")
    parser.add_argument("--timeout", type=float, default=WAIT_TIMEOUT, help="maximum wait in seconds")
    args = parser.parse_args(argv)
    if args.needs is None:
        if args.wait:
            parser.error("--wait requires --needs")
        print("Owner load: " + format_load(observe_load()))
        return 0
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")
    return check(args.needs, wait=args.wait, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
