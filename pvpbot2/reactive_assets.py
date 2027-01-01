"""Explicit D/F asset sync using the existing paired-node file protocol.

Import performs no file reads, RPC imports, discovery or network operations.
Call only before starting a reactive worker on an already authenticated node;
P0/A callers need not import or invoke this optional ~93 MB asset path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


VERSION = "1.17"
DATA_REL = "data/frame_data"
MANIFEST_REL = f"{DATA_REL}/{VERSION}/manifest.json"
CODE_PATHS = ("pvpbot2/frozen_opponents.py", "pvpbot2/random_mobile_opponent.py", "pvpbot2/frame_data.py",
              "pvpbot2/roll_counter_candidate.py", "pvpbot2/roll_counter_worker.py",
              "pvpbot2/roll_primitive.py", "pvpbot2/trajectory.py", "pvpbot2/frame_wait_cost.py",
              "pvpbot2/guard_break_cost.py", "pvpbot2/tactic_confirmation.py")
MAX_FILE_BYTES = 64 * 1024 * 1024


class ReactiveAssetSyncError(RuntimeError):
    """A stopped sync; ``evidence`` retains any completed uploads for recovery."""

    def __init__(self, message, evidence=None):
        super().__init__(message)
        self.evidence = evidence


def _relative(value):
    if not isinstance(value, str) or not value:
        raise ValueError("asset path must be a nonempty relative POSIX path")
    parts = value.split("/")
    if any(part in {"", ".", ".."} or part != part.rstrip(" .")
           or any(character in part for character in '\\:"<>|?*\0') for part in parts):
        raise ValueError(f"noncanonical or escaping asset path: {value!r}")
    return value


def _checked_path(root, relative):
    relative = _relative(relative)
    expected = root.joinpath(*relative.split("/"))
    resolved = expected.resolve(strict=True)
    # Reject symlink/junction aliases even when they target another file inside
    # the project: these exact source names must stay in their intended trees.
    if resolved != expected or not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"asset path is not the expected regular file: {relative}")
    return resolved


def _sha(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError("asset SHA256 must contain exactly 64 hex characters")
    return value.lower()


def _inspect(root, relative, expected_hash=None, expected_size=None):
    path = _checked_path(root, relative)
    stat = path.stat()
    if stat.st_size > MAX_FILE_BYTES:
        raise ValueError(f"asset exceeds existing 64 MiB file protocol limit: {relative}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"asset changed while hashing: {relative}")
    actual = digest.hexdigest()
    if expected_hash is not None and actual != _sha(expected_hash):
        raise ValueError(f"manifest SHA256 mismatch: {relative}")
    if expected_size is not None and (type(expected_size) is not int or expected_size != stat.st_size):
        raise ValueError(f"manifest byte count mismatch: {relative}")
    return dict(path=relative, size=stat.st_size, local_sha256=actual)


def _local_assets(root):
    manifest_path = _checked_path(root, MANIFEST_REL)
    if manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError("frame manifest is unexpectedly large")
    data = manifest_path.read_bytes()
    manifest = json.loads(data)
    if not isinstance(manifest, dict) or manifest.get("schema") != "pvpbot2_frame_snapshot_v1" or manifest.get("version") != VERSION:
        raise ValueError("expected the versioned 1.17 frame manifest")
    sources, catalog, legacy = manifest.get("sources"), manifest.get("catalog"), manifest.get("legacy_reuse")
    if (not isinstance(sources, list) or not sources or len(sources) > 1000
            or not isinstance(catalog, dict) or not isinstance(legacy, list)):
        raise ValueError("invalid frame manifest records")
    rows = []
    seen = {path.casefold() for path in (*CODE_PATHS, MANIFEST_REL)}

    def record(prefix, metadata):
        if not isinstance(metadata, dict):
            raise ValueError("frame source record must be an object")
        relative = prefix + "/" + _relative(metadata.get("file"))
        if relative.casefold() in seen:
            raise ValueError(f"duplicate asset destination: {relative}")
        seen.add(relative.casefold())
        rows.append(_inspect(root, relative, _sha(metadata.get("sha256")), metadata.get("bytes")))

    for source in sources:
        record(f"{DATA_REL}/{VERSION}", source)
    # FrameData.load directly opens these two in addition to manifest.sources.
    if not {f"{DATA_REL}/{VERSION}/animations.json".casefold(),
            f"{DATA_REL}/{VERSION}/EquipParamWeapon.json".casefold()}.issubset(seen):
        raise ValueError("manifest must hash animations.json and EquipParamWeapon.json")
    record(f"{DATA_REL}/{VERSION}", catalog)
    for item in legacy:
        if not isinstance(item, dict):
            raise ValueError("invalid legacy record")
        _relative(item.get("file"))
    parsers = [item for item in legacy if item["file"] == "legacy/frame_data.py"]
    if len(parsers) != 1:
        raise ValueError("exactly one legacy/frame_data.py hash is required")
    record(DATA_REL, parsers[0])
    code = [_inspect(root, relative) for relative in CODE_PATHS]
    # Manifest is last so a partial transfer cannot publish a new complete
    # snapshot descriptor before all its required bytes were acknowledged.
    return code + rows + [_inspect(root, MANIFEST_REL, hashlib.sha256(data).hexdigest())]


def _remote_manifest(rpc_call, host, config, paths):
    response = rpc_call(host, config, "manifest", {"paths": paths}, timeout_s=120.0)
    result = response.get("manifest") if isinstance(response, dict) else None
    if not isinstance(result, dict) or not set(result).issubset(paths):
        raise ValueError("invalid remote asset manifest")
    normalized = {}
    for relative, row in result.items():
        if not isinstance(row, dict) or type(row.get("size")) is not int or row["size"] < 0:
            raise ValueError(f"invalid remote asset record: {relative}")
        normalized[relative] = {"sha256": _sha(row.get("sha256")), "size": row["size"]}
    return normalized


def sync_reactive_assets(root, host, config, *, rpc_call=None, push_file=None):
    """Hash/preflight exact assets, skip matches and verify every changed file.

    ``host/config`` must come from the already identity-checked paired node.
    No credentials/config files are read, copied, generated or changed here.
    Optional injected functions have the existing remote client signatures and
    allow entirely offline tests. Default push_file uses write_file with 120s.
    Returned evidence contains hashes/paths/sizes only, never config secrets.
    """
    root = Path(root).resolve(strict=True)
    assets = _local_assets(root)  # all validation precedes even importing RPC
    if rpc_call is None or push_file is None:
        from pvpbot.remote.client import rpc as default_rpc, push_file as default_push
        rpc_call = default_rpc if rpc_call is None else rpc_call
        push_file = default_push if push_file is None else push_file
    paths = [row["path"] for row in assets]
    evidence = dict(schema="pvpbot2_reactive_assets_sync_v1", frame_version=VERSION,
        local_manifest_sha256=assets[-1]["local_sha256"], files=[], uploaded_files=0,
        matched_files=0, uploaded_bytes=0, local_bytes=sum(row["size"] for row in assets), complete=False)
    try:
        before = _remote_manifest(rpc_call, host, config, paths)
        for local in assets:
            # Also recheck skipped files: an edit during the RPC must not make
            # an old local digest appear to prove the current bytes are synced.
            _inspect(root, local["path"], local["local_sha256"], local["size"])
            previous = before.get(local["path"])
            matched = previous == {"sha256": local["local_sha256"], "size": local["size"]}
            row = {**local, "remote_before_sha256": None if previous is None else previous["sha256"],
                   "remote_before_size": None if previous is None else previous["size"],
                   "action": "matched" if matched else "uploaded"}
            if matched:
                evidence["matched_files"] += 1
            else:
                ack = push_file(root, host, config, _checked_path(root, local["path"]))
                if (not isinstance(ack, dict) or ack.get("path") != local["path"]
                        or type(ack.get("size")) is not int or ack["size"] != local["size"]
                        or _sha(ack.get("sha256")) != local["local_sha256"]):
                    raise ValueError(f"upload acknowledgement mismatch: {local['path']}")
                row["upload_ack_sha256"] = ack["sha256"].lower()
                evidence["uploaded_files"] += 1
                evidence["uploaded_bytes"] += local["size"]
            evidence["files"].append(row)
        after = (_remote_manifest(rpc_call, host, config, paths) if evidence["uploaded_files"] else before)
        for row in evidence["files"]:
            remote = after.get(row["path"])
            row["remote_after_sha256"] = None if remote is None else remote["sha256"]
            row["verified"] = remote == {"sha256": row["local_sha256"], "size": row["size"]}
            if not row["verified"]:
                raise ValueError(f"final remote manifest mismatch: {row['path']}")
        evidence["complete"] = True
        return evidence
    except Exception as exc:
        raise ReactiveAssetSyncError(str(exc), evidence) from exc
