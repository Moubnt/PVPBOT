from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import ipaddress
import json
import os
import secrets
import socket
import tempfile
import time
from typing import Any, Iterable


SERVICE_NAME = "pvpbot-dual-node"
LINK_SCHEMA = 1
PROTOCOL_VERSION = 1
DEFAULT_RPC_PORT = 47651
DEFAULT_DISCOVERY_PORT = 47652
MAX_RPC_BYTES = 96 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024

LOCAL_CONFIG_RELATIVE = Path("configs/local/dual_machine_link.json")
LOCAL_PEER_RELATIVE = Path("configs/local/dual_machine_peer.json")

DEFAULT_SYNC_ROOTS = (
    "pvpbot",
    "scripts",
    "configs",
    "docs",
)
DEFAULT_ROOT_SUFFIXES = (
    ".bat",
    ".md",
    ".toml",
    ".json",
    ".txt",
    ".docx",
)
SYNC_EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".venv",
        "env",
        "__pycache__",
        "models",
        "runs",
        "replay",
        "demos",
        "captures",
        "handoff_sync",
        "doc_backups",
        ".dual_node_trash",
        "local",
    }
)
REMOTE_WRITE_PROTECTED_PARTS = frozenset({".git", ".venv", "env"})


@dataclass(frozen=True)
class LinkConfig:
    token: str
    node_id: str
    node_name: str
    rpc_port: int = DEFAULT_RPC_PORT
    discovery_port: int = DEFAULT_DISCOVERY_PORT

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": LINK_SCHEMA,
            "token": self.token,
            "node_id": self.node_id,
            "node_name": self.node_name,
            "rpc_port": self.rpc_port,
            "discovery_port": self.discovery_port,
        }


def project_root_from_file(path: Path) -> Path:
    return path.resolve().parents[2]


def config_path(project_root: Path) -> Path:
    return project_root / LOCAL_CONFIG_RELATIVE


def load_link_config(project_root: Path) -> LinkConfig:
    path = config_path(project_root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("schema", 0)) != LINK_SCHEMA:
        raise RuntimeError(f"unsupported dual-machine config schema: {payload.get('schema')}")
    token = str(payload.get("token", "")).strip()
    if len(token) < 32:
        raise RuntimeError(f"invalid dual-machine token in {path}")
    return LinkConfig(
        token=token,
        node_id=str(payload.get("node_id", "node")).strip() or "node",
        node_name=str(payload.get("node_name", socket.gethostname())).strip()
        or socket.gethostname(),
        rpc_port=int(payload.get("rpc_port", DEFAULT_RPC_PORT)),
        discovery_port=int(payload.get("discovery_port", DEFAULT_DISCOVERY_PORT)),
    )


def ensure_link_config(project_root: Path, *, node_name: str | None = None) -> LinkConfig:
    path = config_path(project_root)
    if path.exists():
        existing = load_link_config(project_root)
        if node_name and existing.node_name != node_name:
            existing = LinkConfig(
                token=existing.token,
                node_id=secrets.token_hex(8),
                node_name=node_name,
                rpc_port=existing.rpc_port,
                discovery_port=existing.discovery_port,
            )
            atomic_write_bytes(
                path,
                (json.dumps(existing.to_dict(), indent=2, ensure_ascii=False) + "\n").encode(
                    "utf-8"
                ),
            )
        return existing
    config = LinkConfig(
        token=secrets.token_hex(32),
        node_id=secrets.token_hex(8),
        node_name=node_name or socket.gethostname(),
    )
    atomic_write_bytes(
        path,
        (json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    return config


def resolve_project_path(
    project_root: Path,
    relative: str | Path,
    *,
    for_write: bool = False,
) -> Path:
    raw = Path(str(relative).replace("\\", "/"))
    if raw.is_absolute() or raw.drive:
        raise ValueError("remote paths must be relative to the project root")
    root = project_root.resolve()
    resolved = (root / raw).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("path escapes the project root") from exc
    if for_write:
        parts = {part.lower() for part in resolved.relative_to(root).parts}
        if parts & REMOTE_WRITE_PROTECTED_PARTS:
            raise PermissionError("remote writes to runtime or VCS directories are blocked")
        if resolved == config_path(root).resolve():
            raise PermissionError("the active link token cannot be overwritten remotely")
    return resolved


def relative_posix(project_root: Path, path: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def is_private_client(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local)


def iter_safe_sync_files(project_root: Path) -> Iterable[Path]:
    root = project_root.resolve()
    yielded: set[Path] = set()
    for relative_root in DEFAULT_SYNC_ROOTS:
        base = root / relative_root
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if any(part.lower() in SYNC_EXCLUDED_PARTS for part in relative.parts):
                continue
            yielded.add(path)
            yield path
    for path in root.iterdir():
        if not path.is_file() or path.suffix.lower() not in DEFAULT_ROOT_SUFFIXES:
            continue
        if path.name.startswith("~$"):
            continue
        if path not in yielded:
            yield path


def file_manifest(project_root: Path, paths: Iterable[Path]) -> dict[str, dict[str, object]]:
    manifest: dict[str, dict[str, object]] = {}
    for path in paths:
        stat = path.stat()
        manifest[relative_posix(project_root, path)] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256_file(path),
        }
    return manifest


def discovery_payload(config: LinkConfig, project_root: Path) -> dict[str, object]:
    return {
        "service": SERVICE_NAME,
        "protocol": PROTOCOL_VERSION,
        "node_id": config.node_id,
        "node_name": config.node_name,
        "hostname": socket.gethostname(),
        "rpc_port": config.rpc_port,
        "project_root": str(project_root),
        "sent_at": time.time(),
    }
