"""Read atomic JSON snapshots with a short, share-delete Windows read handle.

Import is inert. The Windows handle permits READ|WRITE|DELETE sharing, so an
publisher may rename/delete the open file. Native os.replace can still reject
an open destination on Windows, so close immediately after ReadFile and before
JSON parsing. Caller bounded retries cover residual read/write collisions.
No retry, polling, writes or background threads are started here.
"""
from __future__ import annotations

from functools import lru_cache
import json
import os


@lru_cache(maxsize=1)
def _windows_file_api():
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    api.CloseHandle.restype = wintypes.BOOL
    api.ReadFile.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
    api.ReadFile.restype = wintypes.BOOL
    return api


def read_json_shared(path, *, encoding="utf-8"):
    """Return one complete JSON file using a Unicode, share-delete read handle.

    Like json.load, this raises on missing/unreadable files or invalid JSON;
    publication/retry policy belongs to the caller. The handle is closed on
    both success and parser failure. Non-Windows uses its normal open semantics.
    """
    path = os.fspath(path)
    if os.name != "nt":
        with open(path, "rb") as stream:
            data = stream.read()
    else:
        import ctypes
        from ctypes import wintypes

        api = _windows_file_api()
        handle = api.CreateFileW(os.fsdecode(path), 0x80000000, 0x1 | 0x2 | 0x4,
                                 None, 3, 0x80, None)  # READ; SHARE_READ|WRITE|DELETE; OPEN_EXISTING
        if handle is None or handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        blocks = []
        try:
            buffer = ctypes.create_string_buffer(65536)
            count = wintypes.DWORD()
            while True:
                if not api.ReadFile(handle, buffer, len(buffer), ctypes.byref(count), None):
                    raise ctypes.WinError(ctypes.get_last_error())
                if count.value:
                    blocks.append(buffer.raw[:count.value])
                if count.value < len(buffer):
                    break
        finally:
            api.CloseHandle(handle)
        data = b"".join(blocks)
    return json.loads(data.decode(encoding))
