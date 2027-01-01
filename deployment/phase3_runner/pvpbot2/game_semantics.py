"""Read-only checks for an explicitly enabled, fingerprinted game mechanism.

Import performs no I/O. Verification never installs, starts, stops, injects into,
or sends input to a process. File hashes are on-disk hashes; the module check
establishes loaded paths, not an in-memory code hash or semantic proof by itself.
"""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time


PROFILE_SCHEMA = "pvpbot2_verified_game_semantics_v1"
VERIFICATION_SCHEMA = "pvpbot2_game_semantics_verification_v1"


class GameSemanticsError(RuntimeError):
    pass


def _path_key(path):
    return os.path.normcase(str(Path(path).resolve()))


def _stream_sha256(path):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise GameSemanticsError(f"File changed during fingerprint check: {path}")
    return digest.hexdigest(), after.st_size


def _running_game_modules():
    """One unambiguous eldenring.exe, queried with read-only Windows access."""
    if os.name != "nt":
        raise GameSemanticsError("Loaded DLL verification requires Windows")

    class ProcessEntry(ctypes.Structure):
        _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32),
                    ("th32ProcessID", ctypes.c_uint32), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
                    ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_int32),
                    ("dwFlags", ctypes.c_uint32), ("szExeFile", ctypes.c_wchar * 260)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.restype = ctypes.c_int
    for name in ("Process32FirstW", "Process32NextW"):
        function = getattr(kernel, name)
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessEntry)]
        function.restype = ctypes.c_int
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if snapshot in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    pids = []
    try:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(entry)
        present = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while present:
            if entry.szExeFile.casefold() == "eldenring.exe" and entry.cntThreads > 0:
                pids.append(int(entry.th32ProcessID))
            present = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() not in (0, 18):  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(snapshot)
    if len(pids) != 1:
        raise GameSemanticsError(f"Expected one running eldenring.exe; found {len(pids)}")
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    process = kernel.OpenProcess(0x0400 | 0x0010, False, pids[0])  # QUERY_INFORMATION | VM_READ
    if not process:
        raise ctypes.WinError(ctypes.get_last_error())
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.EnumProcessModulesEx.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
                                         ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
    psapi.EnumProcessModulesEx.restype = ctypes.c_int
    psapi.GetModuleFileNameExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    psapi.GetModuleFileNameExW.restype = ctypes.c_uint32

    def module_path(module):
        buffer = ctypes.create_unicode_buffer(32768)
        count = psapi.GetModuleFileNameExW(process, module, buffer, len(buffer))
        if not count:
            raise ctypes.WinError(ctypes.get_last_error())
        if count >= len(buffer) - 1:
            raise GameSemanticsError("Loaded module path was truncated")
        return buffer.value

    try:
        executable = module_path(None)
        if Path(executable).name.casefold() != "eldenring.exe":
            raise GameSemanticsError("Game process identity changed during module query")
        capacity = 256
        while True:
            modules = (ctypes.c_void_p * capacity)()
            needed = ctypes.c_uint32()
            if not psapi.EnumProcessModulesEx(process, modules, ctypes.sizeof(modules), ctypes.byref(needed), 3):
                raise ctypes.WinError(ctypes.get_last_error())
            if needed.value <= ctypes.sizeof(modules):
                break
            capacity = (needed.value + ctypes.sizeof(ctypes.c_void_p) - 1) // ctypes.sizeof(ctypes.c_void_p)
            if capacity > 32768:
                raise GameSemanticsError("Unexpectedly large game module set")
        paths = [module_path(modules[index]) for index in range(needed.value // ctypes.sizeof(ctypes.c_void_p))]
        return {"pid": pids[0], "executable_path": executable, "module_paths": paths}
    finally:
        kernel.CloseHandle(process)


def verify_game_semantics(root, *, manual_duel=False) -> dict:
    """Check configs/local/game_semantics.json without changing any state.

    Missing/disabled profiles return enabled=False. An enabled profile must
    provide this module's PROFILE_SCHEMA, a nonempty mechanism_id, and files
    with path/sha256/require_loaded (strict Boolean). Relative paths use root.
    All enabled mismatches raise GameSemanticsError; no partial verification is
    returned as enabled. The manifest is a whitelist and contains no credentials.
    """
    began = time.perf_counter()
    root = Path(root).resolve()
    profile_path = root / "configs/local/game_semantics.json"
    manifest = {"schema": VERIFICATION_SCHEMA, "enabled": False, "verified": False,
                "mechanism_id": None, "profile_path": str(profile_path),
                "checked_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "current_host_only",
                "files": [], "loaded_game": None}
    if not globals().get("active_profile"):
        return {**manifest, "reason": "profile_missing", "seconds": time.perf_counter() - began}
    try:
        raw = json.dumps(active_profile).encode("utf-8")
        profile = json.loads(raw.decode("utf-8-sig"))
        manifest["profile_sha256"] = hashlib.sha256(raw).hexdigest()
        if not isinstance(profile, dict) or type(profile.get("enabled", False)) is not bool:
            raise GameSemanticsError("Profile enabled must be a Boolean")
        if not profile.get("enabled", False):
            return {**manifest, "reason": "profile_disabled", "seconds": time.perf_counter() - began}
        if profile.get("schema") != PROFILE_SCHEMA:
            raise GameSemanticsError("Unsupported game semantics profile schema")
        mechanism_id = profile.get("mechanism_id")
        if not isinstance(mechanism_id, str) or not mechanism_id.strip():
            raise GameSemanticsError("Enabled profile needs a nonempty mechanism_id")
        files = profile.get("files")
        if not isinstance(files, list) or not files:
            raise GameSemanticsError("Enabled profile needs a nonempty files list")
        seen = set()
        for item in files:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"].strip():
                raise GameSemanticsError("Each fingerprint needs a nonempty path")
            if type(item.get("require_loaded")) is not bool:
                raise GameSemanticsError("Each require_loaded must be an explicit Boolean")
            expected = item.get("sha256")
            if not isinstance(expected, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
                raise GameSemanticsError("Each fingerprint needs a 64-character SHA256")
            path = Path(item["path"])
            path = (path if path.is_absolute() else root / path).resolve(strict=True)
            if not path.is_file():
                raise GameSemanticsError(f"Fingerprint is not a regular file: {path}")
            key = _path_key(path)
            if key in seen:
                raise GameSemanticsError(f"Duplicate fingerprint path: {path}")
            seen.add(key)
            if item["require_loaded"] and path.suffix.casefold() != ".dll":
                raise GameSemanticsError(f"require_loaded is supported for DLL files: {path}")
            actual, size = _stream_sha256(path)
            if actual != expected.lower():
                raise GameSemanticsError(f"SHA256 mismatch: {path}")
            manifest["files"].append({"path": str(path), "sha256": actual, "size_bytes": size,
                                      "require_loaded": item["require_loaded"], "loaded_module_path": None})
        required = [item for item in manifest["files"] if item["require_loaded"]]
        if required:
            game = _running_game_modules()
            loaded = {_path_key(path): path for path in game["module_paths"]}
            for item in required:
                key = _path_key(item["path"])
                if key not in loaded:
                    raise GameSemanticsError(f"Required DLL is not loaded in eldenring.exe: {item['path']}")
                item["loaded_module_path"] = loaded[key]
            manifest["loaded_game"] = {"pid": game["pid"], "executable_path": game["executable_path"],
                                       "module_count": len(game["module_paths"]), "required_dll_count": len(required)}
            from . import practice_pool
            if manual_duel or (root/practice_pool.SELECTOR).is_file():
                import psutil
                verifier=practice_pool.verify_duel_pool if manual_duel else practice_pool.verify
                manifest["pool_edition"]=verifier(root,psutil.Process(game["pid"]).create_time())
        manifest.update(enabled=True, verified=True, mechanism_id=mechanism_id,
                        reason="all_configured_fingerprints_and_required_loaded_paths_verified",
                        measurement="on_disk_sha256_and_current_process_module_paths_not_memory_image_hash",
                        seconds=time.perf_counter() - began)
        return manifest
    except GameSemanticsError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise GameSemanticsError(f"Game semantics verification failed: {type(error).__name__}: {error}") from error
