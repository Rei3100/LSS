"""Start the app on an unswitched Windows desktop and own its process tree."""

import ctypes as c
import os
import subprocess
from ctypes import wintypes as w
from pathlib import Path
from uuid import uuid4


class StartupInfo(c.Structure):
    _fields_ = [
        ("size", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR),
        ("title", w.LPWSTR), ("x", w.DWORD), ("y", w.DWORD),
        ("width", w.DWORD), ("height", w.DWORD), ("columns", w.DWORD),
        ("rows", w.DWORD), ("fill", w.DWORD), ("flags", w.DWORD),
        ("show", w.WORD), ("reserved_size", w.WORD), ("reserved_bytes", c.c_void_p),
        ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE),
    ]


class ProcessInfo(c.Structure):
    _fields_ = [
        ("process", w.HANDLE), ("thread", w.HANDLE),
        ("pid", w.DWORD), ("tid", w.DWORD),
    ]


def bind(dll, name, result, *args):
    function = getattr(dll, name)
    function.restype = result
    function.argtypes = args
    return function


def elevated() -> bool:
    """True when this process runs with an elevated (administrator) token."""
    advapi = c.WinDLL("advapi32", use_last_error=True)
    kernel = c.WinDLL("kernel32", use_last_error=True)
    current = bind(kernel, "GetCurrentProcess", w.HANDLE)
    open_token = bind(advapi, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD, c.POINTER(w.HANDLE))
    information = bind(advapi, "GetTokenInformation", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD,
                       c.POINTER(w.DWORD))
    close = bind(kernel, "CloseHandle", w.BOOL, w.HANDLE)
    token = w.HANDLE()
    checked(open_token(current(), 0x0008, c.byref(token)))   # TOKEN_QUERY
    try:
        value, size = w.DWORD(), w.DWORD()
        checked(information(token, 20, c.byref(value), c.sizeof(value), c.byref(size)))   # TokenElevation
        return bool(value.value)
    finally:
        close(token)


ELEVATED_REFUSAL = ("The app cannot be checked from an elevated session: WebView2 refuses to create its window "
                    "on a separate desktop from an elevated process (HRESULT 0x80070578). Run the check from a "
                    "standard user session, for example through a scheduled task with the Limited run level.")


def checked(value):
    if not value:
        raise c.WinError(c.get_last_error())
    return value


class HiddenDesktop:
    def __init__(self):
        user = c.WinDLL("user32", use_last_error=True)
        kernel = c.WinDLL("kernel32", use_last_error=True)
        self.create_desktop = bind(user, "CreateDesktopW", w.HANDLE, w.LPCWSTR, w.LPCWSTR,
                                   c.c_void_p, w.DWORD, w.DWORD, c.c_void_p)
        self.close_desktop = bind(user, "CloseDesktop", w.BOOL, w.HANDLE)
        self.create_job = bind(kernel, "CreateJobObjectW", w.HANDLE, c.c_void_p, w.LPCWSTR)
        self.assign_job = bind(kernel, "AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
        self.terminate_job = bind(kernel, "TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)
        self.terminate_process = bind(kernel, "TerminateProcess", w.BOOL, w.HANDLE, w.UINT)
        self.wait = bind(kernel, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
        self.close_handle = bind(kernel, "CloseHandle", w.BOOL, w.HANDLE)
        self.resume = bind(kernel, "ResumeThread", w.DWORD, w.HANDLE)
        self.create_process = bind(
            kernel, "CreateProcessW", w.BOOL, w.LPCWSTR, w.LPWSTR, c.c_void_p,
            c.c_void_p, w.BOOL, w.DWORD, c.c_void_p, w.LPCWSTR,
            c.POINTER(StartupInfo), c.POINTER(ProcessInfo),
        )
        self.desktop = self.job = None
        self.process = ProcessInfo()
        self.assigned = False

    def launch(self, executable: Path, environment: dict[str, str], *, arguments=()):
        if elevated():
            raise RuntimeError(ELEVATED_REFUSAL)
        name = f"audio-next-acceptance-{uuid4().hex}"
        self.desktop = checked(self.create_desktop(name, None, None, 0, 0x10000000, None))
        self.job = checked(self.create_job(None, None))
        startup = StartupInfo(size=c.sizeof(StartupInfo), desktop=name, flags=1, show=4)
        entries = sorted(environment.items(), key=lambda item: item[0].upper())
        block = c.create_unicode_buffer("".join(f"{key}={value}\0" for key, value in entries) + "\0")
        command = c.create_unicode_buffer(subprocess.list2cmdline([os.fspath(executable), *arguments]))
        # CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW.
        checked(self.create_process(str(executable), command, None, None, False, 0x08000404,
                                    block, str(executable.parent), c.byref(startup), c.byref(self.process)))
        checked(self.assign_job(self.job, self.process.process))
        self.assigned = True
        if self.resume(self.process.thread) == 0xFFFFFFFF:
            raise c.WinError(c.get_last_error())

    def exited(self) -> bool:
        return bool(self.process.process and self.wait(self.process.process, 0) == 0)

    def close(self):
        try:
            if self.assigned:
                checked(self.terminate_job(self.job, 1))
            elif self.process.process and not self.exited():
                checked(self.terminate_process(self.process.process, 1))
            if self.process.process and self.wait(self.process.process, 10000) != 0:
                raise RuntimeError("Timed out waiting for the app process to exit")
        finally:
            for handle in (self.process.thread, self.process.process, self.job):
                if handle:
                    self.close_handle(handle)
            if self.desktop:
                checked(self.close_desktop(self.desktop))
