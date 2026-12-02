"""Serialize CUDA device use between development jobs and product workers in one Windows session.

This is the development environment's copy of the lease. The mutex name is a
machine-wide agreement: the product's worker takes the same name, so a
development GPU job and a product run never use the device at the same time.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import logging
import os
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol


MUTEX_NAME = "Local\\LSS-CUDA-Device-{index}-v1"


class GpuLeaseUnavailableError(RuntimeError):
    """Exclusive GPU ownership cannot be guaranteed, so the work must not start."""


def _kernel32():
    if os.name != "nt":
        raise GpuLeaseUnavailableError("Exclusive GPU ownership needs Windows")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    api.CreateMutexW.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.ReleaseMutex.argtypes = [wintypes.HANDLE]
    api.ReleaseMutex.restype = wintypes.BOOL
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    return api


def _failure(operation: str) -> GpuLeaseUnavailableError:
    return GpuLeaseUnavailableError(
        f"Cannot confirm exclusive GPU ownership: operation={operation}, "
        f"winerror={ctypes.get_last_error()}"
    )


class GpuLease:
    def __init__(self, api, handle, *, abandoned: bool):
        self._api = api
        self._handle = handle
        self._owner_thread = threading.get_ident()
        self.abandoned = abandoned

    def close(self) -> None:
        if self._handle is None:
            return
        if threading.get_ident() != self._owner_thread:
            raise GpuLeaseUnavailableError("The GPU lease must be released by the thread that acquired it")
        handle, self._handle = self._handle, None
        # Release on the owning thread; Windows also recovers the mutex if that thread ends abnormally.
        try:
            if not self._api.ReleaseMutex(handle):
                logging.getLogger(__name__).error(json.dumps({
                    "event": "gpu_lease_release_failed", "winerror": ctypes.get_last_error(),
                }))
        finally:
            if not self._api.CloseHandle(handle):
                logging.getLogger(__name__).error(json.dumps({
                    "event": "gpu_lease_handle_close_failed", "winerror": ctypes.get_last_error(),
                }))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LeaseProvider(Protocol):
    def acquire(self, device_index: int, *, on_wait: Callable[[], None],
                checkpoint: Callable[[], None]) -> AbstractContextManager:
        ...


class NoOpLease:
    def acquire(self, device_index: int, *, on_wait, checkpoint):
        checkpoint()
        return nullcontext()


class WindowsMutexLease:
    def acquire(self, device_index: int, *, on_wait, checkpoint) -> GpuLease:
        checkpoint()
        api = _kernel32()
        handle = api.CreateMutexW(None, False, MUTEX_NAME.format(index=device_index))
        if not handle:
            raise _failure("CreateMutexW")
        try:
            state = api.WaitForSingleObject(handle, 0)
            if state == 0x102:
                on_wait()
                while state == 0x102:
                    checkpoint()
                    state = api.WaitForSingleObject(handle, 100)
            if state not in {0, 0x80}:
                raise _failure("WaitForSingleObject")
            return GpuLease(api, handle, abandoned=state == 0x80)
        except BaseException:
            api.CloseHandle(handle)
            raise
