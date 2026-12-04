"""Windows Job ownership for a hidden, bounded subprocess tree."""
import ctypes
from contextlib import contextmanager
from ctypes import wintypes
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
import time
import uuid

try:
    from . import dev_launch, devenv_vars
except ImportError:
    import dev_launch
    import devenv_vars

JOB_ENV = "LSS_OWNED_PROCESS_JOB"   # former name; read through devenv_vars "OWNED_PROCESS_JOB"
STORAGE_JOB_ENV = "LSS_DEV_STORAGE_JOB"   # former names; read and written through devenv_vars
WATCH_TIMEOUT_ENV = "LSS_IN_PROCESS_JOB_WATCH_TIMEOUT_SECONDS"
_STORAGE_JOB = "DEV_STORAGE_JOB"
_WATCH_TIMEOUT = "IN_PROCESS_JOB_WATCH_TIMEOUT_SECONDS"
DEFAULT_WATCH_TIMEOUT = 86400
JOB_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x0020
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class JobPriorityError(OSError):
    pass


class _Basic(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                ("flags", wintypes.DWORD), ("min_working", ctypes.c_size_t),
                ("max_working", ctypes.c_size_t), ("active_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                ("scheduling", wintypes.DWORD)]


class _Extended(ctypes.Structure):
    _fields_ = [("basic", _Basic), ("io", ctypes.c_uint64 * 6),
                ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


# Windows storage-stack accounting for a Job (used by HCS for storage stats).
JOB_IO_ATTRIBUTION = 42


class _IoStats(ctypes.Structure):
    _fields_ = [("count", ctypes.c_size_t), ("queue_time", ctypes.c_uint64),
                ("service_time", ctypes.c_uint64), ("size", ctypes.c_uint64)]


class _IoAttribution(ctypes.Structure):
    _fields_ = [("control", wintypes.DWORD), ("read", _IoStats), ("write", _IoStats)]


def storage_accounting_job(kernel, handle, name):
    # Windows can account for nested Jobs in the containing Job. Enabling
    # accounting again on the inner Job prevents nested assignment.
    parent = devenv_vars.get(_STORAGE_JOB)
    if parent and os.getpid() in job_members(parent):
        return parent
    info = _IoAttribution()
    info.control = 1  # JOBOBJECT_IO_ATTRIBUTION_CONTROL_ENABLE
    if kernel.SetInformationJobObject(handle, JOB_IO_ATTRIBUTION, ctypes.byref(info), ctypes.sizeof(info)):
        return name
    return None


def storage_job_environment(env, name):
    result = dict(os.environ if env is None else env)
    if name is not None:
        devenv_vars.set_both(result, _STORAGE_JOB, name)
    else:
        devenv_vars.pop_both(result, _STORAGE_JOB)
    return result


class OwnedProcessJob:
    """Own one hidden process tree; descendants cannot request job breakaway.

    Methods raise on containment or signalling errors. A closed job cannot be reused.
    """
    def __init__(self, *, kill_on_close=True):
        if os.name != "nt":
            raise OSError("Windows Job Objects are required")
        self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        self._nt = ctypes.WinDLL("ntdll")
        k = self._k
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.SetInformationJobObject.restype = wintypes.BOOL
        k.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        k.QueryInformationJobObject.restype = wintypes.BOOL
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.AssignProcessToJobObject.restype = wintypes.BOOL
        k.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
        k.IsProcessInJob.restype = wintypes.BOOL
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.SetPriorityClass.restype = wintypes.BOOL
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.TerminateJobObject.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.CloseHandle.restype = wintypes.BOOL
        for name in ("NtSuspendProcess", "NtResumeProcess"):
            fn = getattr(self._nt, name)
            fn.argtypes = [wintypes.HANDLE]
            fn.restype = ctypes.c_long
        self._set_process_info = getattr(self._nt, "NtSetInformationProcess", None)
        if self._set_process_info is not None:
            self._set_process_info.argtypes = [wintypes.HANDLE, wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG]
            self._set_process_info.restype = ctypes.c_long
        self.name = "Local\\LSS-Owned-" + uuid.uuid4().hex
        ctypes.set_last_error(0)
        self._handle = k.CreateJobObjectW(None, self.name)
        creation_error = ctypes.get_last_error()
        if self._handle and creation_error == 183:  # ERROR_ALREADY_EXISTS
            k.CloseHandle(self._handle)
            self._handle = None
            raise RuntimeError("Owned Job name collision")
        self._started = False
        self._kill_on_close = kill_on_close
        self._priority_limited = False
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        if not self._set_limits():
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)
        self.storage_job = storage_accounting_job(k, self._handle, self.name)

    def _set_limits(self, priority=None):
        info = _Extended()
        if self._kill_on_close:
            info.basic.flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if priority is not None:
            info.basic.flags |= JOB_OBJECT_LIMIT_PRIORITY_CLASS
            info.basic.priority = priority
        return self._k.SetInformationJobObject(self._handle, JOB_EXTENDED_LIMIT_INFORMATION,
                                               ctypes.byref(info), ctypes.sizeof(info))

    def _require_open(self):
        if not self._handle:
            raise RuntimeError("Job is closed")

    @property
    def priority_limited(self):
        return self._priority_limited

    def set_light_priority(self):
        """Lower the current members if Windows did not accept the Job priority limit."""
        if self._priority_limited:
            return
        for pid in self.members():
            handle = self._k.OpenProcess(0x0200 | 0x1000, False, pid)  # SET_INFORMATION | QUERY_LIMITED_INFORMATION
            if handle:
                try:
                    contained = wintypes.BOOL()
                    if self._k.IsProcessInJob(handle, self._handle, ctypes.byref(contained)) and contained.value:
                        self._light_priority(handle)
                finally:
                    self._k.CloseHandle(handle)

    def _light_priority(self, handle):
        applied = self._k.SetPriorityClass(handle, dev_launch.CPU.priority)
        self._lower_io_priority(handle)
        return applied

    def _lower_io_priority(self, handle):
        if self._set_process_info is not None:
            io_low = wintypes.ULONG(1)  # IoPriorityLow, below the default IoPriorityNormal
            self._set_process_info(handle, 33, ctypes.byref(io_low), ctypes.sizeof(io_low))  # ProcessIoPriority

    def start(self, command, env=None, cwd=None, stdout=None, stderr=None, *, stdin=subprocess.DEVNULL,
              light_priority=False, allow_priority_fallback=False):
        self._require_open()
        if self._started:
            raise RuntimeError("Job already started")
        self._started = True
        if light_priority:
            self._priority_limited = bool(self._set_limits(dev_launch.CPU.priority))
            if not self._priority_limited:
                error = ctypes.get_last_error()
                logging.getLogger("idle-local-ai-runner").warning(
                    "Windows rejected the Job priority limit (error %d); %s", error,
                    "using per-process priority" if allow_priority_fallback else "worker start blocked")
                if not allow_priority_fallback:
                    raise JobPriorityError("Windows rejected the Job priority limit")
        child_env = storage_job_environment(env, self.storage_job)
        devenv_vars.set_both(child_env, "OWNED_PROCESS_JOB", self.name)
        child = subprocess.Popen(command, env=child_env, cwd=cwd, stdin=stdin, stdout=stdout, stderr=stderr,
                                 creationflags=0x00000004 | dev_launch.creation_flags())
        try:
            if not self._k.AssignProcessToJobObject(self._handle, int(child._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            contained = wintypes.BOOL()
            if not self._k.IsProcessInJob(int(child._handle), self._handle, ctypes.byref(contained)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not contained.value:
                raise RuntimeError("Started process is not contained in Job")
            if light_priority:
                if self._priority_limited:
                    self._lower_io_priority(int(child._handle))
                elif not self._light_priority(int(child._handle)):
                    raise JobPriorityError("Windows rejected the worker priority")
            status = self._nt.NtResumeProcess(int(child._handle))
            if status < 0:
                raise OSError(f"NtResumeProcess failed: 0x{status & 0xffffffff:08x}")
            return child
        except BaseException:
            child.kill()
            child.wait()
            self.close()
            raise

    def members(self):
        self._require_open()
        return _members(self._k, self._handle)

    def signal(self, pids, resume):
        self._require_open()
        operation = self._nt.NtResumeProcess if resume else self._nt.NtSuspendProcess
        for pid in pids:
            # A handle pins identity across the membership check and signal.
            handle = self._k.OpenProcess(0x0800 | 0x1000, False, pid)
            if not handle:
                error = ctypes.get_last_error()
                if error == 87:  # process exited since enumeration
                    continue
                raise ctypes.WinError(error)
            try:
                contained = wintypes.BOOL()
                if not self._k.IsProcessInJob(handle, self._handle, ctypes.byref(contained)):
                    raise ctypes.WinError(ctypes.get_last_error())
                if not contained.value:
                    raise PermissionError(f"PID {pid} is not in the owned Job")
                status = operation(handle)
                # Membership can race normal CLI exit. This handle still pins
                # the correct identity; an exiting process needs no signal.
                if status < 0 and status & 0xffffffff != 0xc000010a:  # STATUS_PROCESS_IS_TERMINATING
                    raise OSError(f"Process signal failed: 0x{status & 0xffffffff:08x}")
            finally:
                self._k.CloseHandle(handle)

    def terminate(self):
        self._require_open()
        if not self._k.TerminateJobObject(self._handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self._handle:
            try:
                # Explicit termination also handles inherited handles for owned subprocess jobs.
                if self._kill_on_close:
                    self.terminate()
            finally:
                handle, self._handle = self._handle, None
                self._k.CloseHandle(handle)


def _start_job_watcher(name, timeout):
    # Run the base interpreter directly so Popen tracks the watcher itself.
    executable = getattr(sys, "_base_executable", None) or sys.executable
    # A hidden console can leave a console host in the Job for the watcher's lifetime.
    detached = 0x00000008  # DETACHED_PROCESS
    watcher = subprocess.Popen(
        [executable, "-B", str(Path(__file__).resolve()), name, str(timeout)],
        creationflags=detached | dev_launch.CPU.priority, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    ready = []
    with watcher.stdout:
        reader = Thread(target=lambda: ready.append(watcher.stdout.readline()))
        reader.start()
        try:
            reader.join(timeout=5)
            if not ready or ready[0].rstrip(b"\r\n") != b"ready":
                raise RuntimeError(f"Job watcher did not open {name}")
        except BaseException:
            watcher.kill()
            watcher.wait()
            reader.join()
            raise
    return watcher


@contextmanager
def in_process_job():
    """Track the current interpreter and descendants that outlive it."""
    from . import pc_state

    timeout = float(devenv_vars.get(_WATCH_TIMEOUT) or DEFAULT_WATCH_TIMEOUT)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{devenv_vars.label(_WATCH_TIMEOUT)} must be a finite positive number")
    job = OwnedProcessJob(kill_on_close=False)
    previous = devenv_vars.get(_STORAGE_JOB)
    try:
        job._k.GetCurrentProcess.restype = wintypes.HANDLE
        if not job._k.AssignProcessToJobObject(job._handle, job._k.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
        _start_job_watcher(job.name, timeout)
        pc_state.retain_job(job.name, storage=job.storage_job == job.name)
        if job.storage_job is not None:
            devenv_vars.set_both(os.environ, _STORAGE_JOB, job.storage_job)
        yield
    finally:
        if previous is None:
            devenv_vars.pop_both(os.environ, _STORAGE_JOB)
        else:
            devenv_vars.set_both(os.environ, _STORAGE_JOB, previous)
        job.close()


def _members(kernel, handle):
    capacity = 16
    while True:
        class ProcessList(ctypes.Structure):
            _fields_ = [("assigned", wintypes.DWORD), ("count", wintypes.DWORD),
                        ("pids", ctypes.c_size_t * capacity)]
        info = ProcessList()
        if kernel.QueryInformationJobObject(handle, 3, ctypes.byref(info), ctypes.sizeof(info), None):
            return [int(info.pids[i]) for i in range(info.count)]
        error = ctypes.get_last_error()
        if error != 234:  # ERROR_MORE_DATA
            raise ctypes.WinError(error)
        capacity = max(capacity * 2, info.assigned + 1)
        if capacity > 1_000_000:
            raise RuntimeError("Job process list exceeded safety limit")


def _open_job_for_query(name):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenJobObjectW.restype = wintypes.HANDLE
    kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                wintypes.DWORD, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel, kernel.OpenJobObjectW(0x0004, False, name)  # JOB_OBJECT_QUERY


def inspect_job(name, *, storage=False):
    """Read live Job membership and optionally its local storage byte counts."""
    if os.name != "nt" or not name.startswith(("Local\\LSS-Owned-", "Local\\LSS-Storage-")):
        return [], None
    kernel, handle = _open_job_for_query(name)
    if not handle:
        return [], None
    try:
        members = _members(kernel, handle)
        info = _IoAttribution()
        if storage and kernel.QueryInformationJobObject(handle, JOB_IO_ATTRIBUTION,
                                                        ctypes.byref(info), ctypes.sizeof(info), None):
            return members, (info.read.size, info.write.size)
        return members, None
    except OSError:
        return [], None
    finally:
        kernel.CloseHandle(handle)


def job_members(name):
    return inspect_job(name)[0]


def _process_running(pid):
    import _winapi

    try:
        handle = _winapi.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
    except OSError as exc:
        return exc.winerror != 87  # ERROR_INVALID_PARAMETER: PID has exited
    try:
        return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
    finally:
        _winapi.CloseHandle(handle)


def _watch_job(name, timeout):
    kernel, handle = _open_job_for_query(name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        deadline = time.monotonic() + timeout
        pid = os.getpid()
        if pid not in _members(kernel, handle):
            raise RuntimeError(f"Watcher is outside its Job: {name}")
        print("ready", flush=True)
        while True:
            remaining = deadline - time.monotonic()
            # Open handles can keep exited processes in the Job's PID list.
            if remaining <= 0 or not any(
                    member != pid and _process_running(member) for member in _members(kernel, handle)):
                break
            time.sleep(min(0.25, remaining))
    finally:
        kernel.CloseHandle(handle)


if __name__ == "__main__":
    _watch_job(sys.argv[1], float(sys.argv[2]))
