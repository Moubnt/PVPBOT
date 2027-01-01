"""Immutable, credential-excluding source archives from an existing hash list.

Import is inert and standard-library only. This copies exact source bytes, not
models, frame tables, local pairing configuration, or a running process image.
Historical hashes cannot recreate missing/edited historical source files.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import zipfile


SCHEMA = "pvpbot2_source_snapshot_v1"
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
EXACT_CONFIG_PATHS = frozenset(("requirements-lock.txt", "configs/actions/base_actions.toml"))


class SourceSnapshotError(RuntimeError):
    def __init__(self, message, *, report):
        super().__init__(message)
        self.report = report


def _fail(reason, **details):
    raise SourceSnapshotError(reason, report=dict(complete=False, reason=reason, **details))


def _relative(value):
    if not isinstance(value, str) or not value:
        _fail("source_path_must_be_nonempty_relative_POSIX")
    parts = value.split("/")
    if any(part in ("", ".", "..") or part != part.rstrip(" .")
           or any(char in part for char in '\\:"<>|?*\0') for part in parts):
        _fail("noncanonical_source_path", path=value)
    if any(re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part, re.I)
           for part in parts):
        _fail("reserved_windows_source_path", path=value)
    allowed = (value in EXACT_CONFIG_PATHS
               or len(parts) == 2 and parts[0] in ("pvpbot2", "scripts") and parts[-1].endswith(".py")
               or len(parts) >= 2 and parts[0] == "pvpbot" and parts[-1].endswith(".py"))
    if not allowed:
        _fail("source_outside_code_requirements_actions_allowlist", path=value)
    return value


def _manifest(hashes):
    if not isinstance(hashes, Mapping) or not hashes or len(hashes) > 4096:
        _fail("source_manifest_must_be_nonempty_bounded_mapping")
    result, seen = {}, set()
    for relative, digest in hashes.items():
        relative = _relative(relative)
        if relative.casefold() in seen:
            _fail("case_aliased_source_paths", path=relative)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            _fail("invalid_expected_source_sha256", path=relative)
        seen.add(relative.casefold())
        result[relative] = digest.lower()
    return dict(sorted(result.items()))


def _verified_bytes(root, relative, expected, limit):
    path = root.joinpath(*relative.split("/"))
    try:
        resolved = path.resolve(strict=True)
        if resolved != path or not resolved.is_relative_to(root) or not stat.S_ISREG(path.stat().st_mode):
            _fail("source_alias_or_nonregular_file", path=relative)
        if path.stat().st_size > limit:
            _fail("source_file_exceeds_size_bound", path=relative, max_bytes=limit)
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError as exc:
        _fail("source_unavailable_cannot_reconstruct_historical_bytes_from_hash",
              path=relative, error=repr(exc), expected_sha256=expected)
    if len(data) > limit:
        _fail("source_file_exceeds_size_bound", path=relative, max_bytes=limit)
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        _fail("source_changed_cannot_reconstruct_historical_bytes_from_hash",
              path=relative, expected_sha256=expected, actual_sha256=actual)
    # Archive this verified byte object, never re-open the live file to copy it.
    return data


def save_source_snapshot(root, target, source_manifest_hashes, *,
                         max_file_bytes=MAX_FILE_BYTES, max_total_bytes=MAX_TOTAL_BYTES):
    """Create a NEW target directory containing source.zip and manifest.json.

    All source paths and hashes are checked before reserving target. The archive
    uses stored (uncompressed) entries for low CPU load and deterministic bytes.
    It contains only the supplied allowlisted paths. The supplied hash manifest
    is authoritative: omitted/new files are not silently added to an old run.

    Existing targets, including empty directories and dangling symlinks, fail.
    Destination files use exclusive creation. A write failure may leave an
    incomplete directory for diagnosis; without a complete, valid manifest it
    is not a completed snapshot and must never be overwritten/reused.
    """
    root = Path(root).resolve(strict=True)
    target = Path(target)
    if not target.is_absolute():
        target = root / target
    if os.path.lexists(target):
        raise FileExistsError(f"Refusing to replace source snapshot: {target}")
    target = target.resolve()
    if (type(max_file_bytes) is not int or max_file_bytes <= 0
            or type(max_total_bytes) is not int or max_total_bytes <= 0):
        _fail("snapshot_size_bounds_must_be_positive_integers")
    hashes = _manifest(source_manifest_hashes)
    captured, total = {}, 0
    for relative, expected in hashes.items():
        data = _verified_bytes(root, relative, expected, min(max_file_bytes, max_total_bytes - total))
        captured[relative] = data
        total += len(data)
        if total > max_total_bytes:
            _fail("source_total_exceeds_size_bound", max_bytes=max_total_bytes)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)  # Only one cooperating writer can reserve it.
    archive_path = target / "source.zip"
    try:
        with archive_path.open("xb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
                for relative, data in captured.items():
                    info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, data)
            stream.flush()
            os.fsync(stream.fileno())
        with archive_path.open("rb") as stream:
            archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        with zipfile.ZipFile(archive_path) as archive:
            if archive.namelist() != list(hashes):
                _fail("written_archive_paths_mismatch", target=str(target))
            for relative, expected in hashes.items():
                if hashlib.sha256(archive.read(relative)).hexdigest() != expected:
                    _fail("written_archive_content_mismatch", path=relative, target=str(target))
        canonical_hashes = json.dumps(hashes, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest = dict(schema=SCHEMA, complete=True, created_utc=datetime.now(timezone.utc).isoformat(),
            source_root=str(root), file_count=len(hashes), source_bytes=total,
            source_manifest_sha256=hashlib.sha256(canonical_hashes).hexdigest(),
            source_manifest_hashes=hashes,
            archive=dict(file="source.zip", sha256=archive_hash, bytes=archive_path.stat().st_size,
                         compression="stored"),
            files=[dict(path=relative, sha256=hashes[relative], bytes=len(data))
                   for relative, data in captured.items()],
            scope="exact supplied source hashes; excludes local credentials, frame tables, models and runtime memory",
            restore_entry="verify archive hash and member hashes; unpack into a new code directory; reconnect external runtime assets separately")
        payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        with (target / "manifest.json").open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        return dict(target=str(target), archive_path=str(archive_path), manifest_path=str(target / "manifest.json"),
                    archive_sha256=archive_hash, manifest_sha256=hashlib.sha256(payload).hexdigest(),
                    **manifest)
    except SourceSnapshotError:
        raise
    except Exception as exc:
        _fail("source_snapshot_write_failed_incomplete_target_retained", target=str(target), error=repr(exc))
