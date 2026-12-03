"""Query Windows for processes using files or directories in a worktree."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import ctypes
from ctypes import wintypes
from itertools import islice
import os
from pathlib import Path
import stat
import struct
import sys


def named_streams(data):
    # FILE_STREAM_INFORMATION has a 24-byte header followed by a UTF-16 name.
    while data:
        next_offset, name_bytes = struct.unpack_from("<II", data)
        end = 24 + name_bytes
        if end > len(data) or (next_offset and not end <= next_offset < len(data)):
            raise ValueError("Invalid stream information")
        name = data[24:end].decode("utf-16-le")
        if not name.startswith(":") or not name.endswith(":$DATA"):
            raise ValueError("Invalid data stream name")
        if name != "::$DATA":
            yield name
        if not next_offset:
            return
        data = data[next_offset:]


def child_paths(root):
    directories = [root]
    while directories:
        with os.scandir(directories.pop()) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise OSError("Worktree contains a reparse point")
                if stat.S_ISDIR(info.st_mode):
                    directories.append(entry.path)
                yield entry.path


def worktree_has_open_paths(root):
    if os.name != "nt" or not root.is_absolute():
        raise OSError("Windows process path inspection is unavailable")

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_path = kernel.CreateFileW
    open_path.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    open_path.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.GetDriveTypeW.argtypes = (wintypes.LPCWSTR,)
    kernel.GetDriveTypeW.restype = wintypes.UINT
    query = ctypes.WinDLL("ntdll").NtQueryInformationFile
    query.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.LPVOID, wintypes.ULONG, wintypes.ULONG)
    query.restype = wintypes.LONG

    drive_fixed = 3
    if kernel.GetDriveTypeW(root.anchor) != drive_fixed:
        raise OSError("Process path inspection requires a local fixed drive")

    invalid_handle = ctypes.c_void_p(-1).value
    share_all = 7  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    open_existing = 3
    open_directory_or_link = 0x02200000  # FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
    file_stream_information = 22
    file_process_ids_using_file_information = 47
    scanner_pid = os.getpid()
    word_size = ctypes.sizeof(ctypes.c_size_t)
    # IO_STATUS_BLOCK and FILE_PROCESS_IDS_USING_FILE_INFORMATION both contain pointer-sized fields.
    def query_file(handle, buffer, information_class):
        io_status = (ctypes.c_size_t * 2)()
        capacity = ctypes.sizeof(buffer)
        status = query(handle, io_status, buffer, capacity, information_class)
        if status or io_status[1] > capacity:
            raise OSError(f"Could not inspect path (NTSTATUS {status & 0xffffffff:#010x})")
        return io_status[1]

    def inspect(path, *, list_streams):
        # Zero desired access lets us query a path even when another handle denies read sharing.
        handle = open_path("\\\\?\\" + path, 0, share_all, None, open_existing, open_directory_or_link, None)
        if handle == invalid_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            pids = (ctypes.c_size_t * 256)()
            reported = query_file(handle, pids, file_process_ids_using_file_information)
            count = wintypes.ULONG.from_buffer(pids).value
            if reported < (count + 1) * word_size:
                raise ValueError("Incomplete process ID list")
            # Only this subprocess's own inspection handles are incidental.
            if any(pid != scanner_pid for pid in pids[1:count + 1]):
                return True, b""
            if list_streams:
                streams = ctypes.create_string_buffer(4096)
                length = query_file(handle, streams, file_stream_information)
                return False, streams.raw[:length]
            return False, b""
        finally:
            kernel.CloseHandle(handle)

    def in_use(path):
        used, streams = inspect(path, list_streams=True)
        return used or any(inspect(path + suffix, list_streams=False)[0] for suffix in named_streams(streams))

    if root.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("Worktree is a reparse point")
    # Windows holds an open directory handle for a process's current directory on a fixed drive.
    if in_use(str(root)):
        return True
    # A small batch overlaps filesystem calls and bounds the work after a match.
    with closing(child_paths(root)) as paths, ThreadPoolExecutor(max_workers=8) as pool:
        while batch := list(islice(paths, 32)):
            if any(pool.map(in_use, batch)):
                return True
    return False


if __name__ == "__main__":
    print("in_use" if worktree_has_open_paths(Path(sys.argv[1])) else "clear")
