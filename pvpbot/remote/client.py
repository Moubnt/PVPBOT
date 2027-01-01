from __future__ import annotations

from pathlib import Path
import base64
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from .protocol import (
    DEFAULT_ROOT_SUFFIXES,
    DEFAULT_SYNC_ROOTS,
    DEFAULT_DISCOVERY_PORT,
    SERVICE_NAME,
    SYNC_EXCLUDED_PARTS,
    LinkConfig,
    file_manifest,
    iter_safe_sync_files,
    relative_posix,
    sha256_bytes,
)


class RemoteError(RuntimeError):
    pass


_RPC_OPENERS = threading.local()


def _private_http_opener():
    """Private HTTP transport, without repeated Windows TLS-store discovery.

    build_opener installs an unused HTTPS handler and takes about 50ms on the
    current host. Rebuilding it every status poll blocked unrelated sampling.
    Keep one explicit HTTP-only opener per calling thread; no proxy/redirect
    handler can forward the pairing header to another destination.
    """
    if not hasattr(_RPC_OPENERS, 'opener'):
        opener = urllib.request.OpenerDirector()
        opener.add_handler(urllib.request.HTTPHandler())
        opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
        opener.add_handler(urllib.request.HTTPErrorProcessor())
        _RPC_OPENERS.opener = opener
    return _RPC_OPENERS.opener


def require_remote_control_capabilities(
    host: str, config: LinkConfig
) -> dict[str, Any]:
    """Refuse to launch actors through an old fail-open remote node."""

    # The preflight inventory includes retired workers on long-lived nodes.
    # Match Partner's startup allowance. Runtime lease deadlines are separate.
    status = rpc(host, config, "status", {}, timeout_s=30.0)
    capabilities = status.get("capabilities")
    required = (
        "control_lease_v1",
        "idempotent_start_v1",
        "graceful_stop_v1",
        "explicit_revoke_after_exit_v1",
        "exact_process_filter_v1",
    )
    if not isinstance(capabilities, dict) or any(
        capabilities.get(name) is not True for name in required
    ):
        raise RemoteError(
            "remote node lacks fail-closed control capabilities; restart the "
            "partner-machine node before launching any actor"
        )
    return status


class RemoteProcessLeaseRenewer:
    """Renew one remote actor lease until its controller scope ends."""

    def __init__(
        self,
        host: str,
        config: LinkConfig,
        process_row: dict[str, Any],
    ) -> None:
        self.host = host
        self.config = config
        self.process_id = str(process_row["process_id"])
        self.lease_id = str(process_row.get("lease_id") or "")
        self.ttl_s = float(process_row.get("lease_ttl_s") or 0.0)
        if not self.lease_id or self.ttl_s <= 0.0:
            raise ValueError("remote process row does not contain a control lease")
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_error: BaseException | None = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(
            target=self._run,
            name=f"RemoteLeaseRenewer-{self.process_id}",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=max(1.0, self.ttl_s))
        self.thread = None

    def raise_if_failed(self) -> None:
        if self.last_error is not None:
            raise RemoteError(
                f"remote control lease renewal failed: {self.last_error}"
            ) from self.last_error

    def _run(self) -> None:
        interval_s = max(0.2, min(1.0, self.ttl_s / 3.0))
        retry_interval_s = max(0.05, min(0.2, self.ttl_s / 10.0))
        next_wait_s = interval_s
        last_success_at = time.monotonic()
        while not self.stop_event.wait(next_wait_s):
            try:
                result = rpc(
                    self.host,
                    self.config,
                    "renew_process_lease",
                    {
                        "process_id": self.process_id,
                        "lease_id": self.lease_id,
                    },
                    timeout_s=max(0.5, min(5.0, self.ttl_s / 2.0)),
                )
                if result.get("lease_renewed") is not True:
                    raise RemoteError(
                        f"remote process {self.process_id} rejected lease renewal"
                )
                last_success_at = time.monotonic()
                self.last_error = None
                next_wait_s = interval_s
            except BaseException as exc:
                # One transient RPC timeout must not permanently stop renewal
                # while the actor's last confirmed lease is still live. Keep
                # retrying inside the TTL; the actor watchdog remains the
                # fail-closed authority if connectivity is truly lost.
                if time.monotonic() - last_success_at >= self.ttl_s:
                    self.last_error = exc
                    return
                next_wait_s = retry_interval_s


def discover_nodes(*, port: int = DEFAULT_DISCOVERY_PORT, timeout_s: float = 3.0) -> list[dict[str, Any]]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("", port))
    sock.settimeout(0.25)
    found: dict[tuple[str, int], dict[str, Any]] = {}
    deadline = time.monotonic() + max(0.2, timeout_s)
    try:
        while time.monotonic() < deadline:
            try:
                data, address = sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                payload = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if payload.get("service") != SERVICE_NAME:
                continue
            host = address[0]
            rpc_port = int(payload.get("rpc_port", 0))
            payload["host"] = host
            found[(host, rpc_port)] = payload
    finally:
        sock.close()
    return sorted(found.values(), key=lambda row: (str(row.get("node_name")), str(row.get("host"))))


def rpc(
    host: str,
    config: LinkConfig,
    action: str,
    params: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    body = json.dumps({"action": action, "params": params or {}}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"http://{host}:{config.rpc_port}/rpc",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "X-PVPbot-Token": config.token,
        },
    )
    # Never route authenticated private-LAN RPC through the user's accelerator
    # or system HTTP proxy.  urllib otherwise honors HTTP_PROXY and can turn a
    # healthy local node into a misleading 502 response.
    opener = _private_http_opener()
    try:
        with opener.open(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RemoteError(f"remote HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RemoteError(f"cannot reach {host}:{config.rpc_port}: {exc}") from exc
    if not payload.get("ok"):
        raise RemoteError(str(payload.get("error", "remote RPC failed")))
    result = payload.get("result", {})
    if not isinstance(result, dict):
        raise RemoteError("remote returned an invalid result")
    return result


def push_file(project_root: Path, host: str, config: LinkConfig, path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return rpc(
        host,
        config,
        "write_file",
        {
            "path": relative_posix(project_root, path),
            "sha256": sha256_bytes(data),
            "content_b64": base64.b64encode(data).decode("ascii"),
        },
        timeout_s=120.0,
    )


def pull_file(
    project_root: Path,
    host: str,
    config: LinkConfig,
    relative: str,
    destination: Path | None = None,
) -> Path:
    result = rpc(host, config, "read_file", {"path": relative}, timeout_s=120.0)
    data = base64.b64decode(str(result["content_b64"]), validate=True)
    expected = str(result["sha256"])
    if sha256_bytes(data) != expected:
        raise RemoteError("downloaded file sha256 mismatch")
    target = destination or (project_root / relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.remote.tmp")
    temp.write_bytes(data)
    temp.replace(target)
    return target


def sync_safe_project(
    project_root: Path,
    host: str,
    config: LinkConfig,
    *,
    exact: bool = False,
) -> dict[str, Any]:
    paths = list(iter_safe_sync_files(project_root))
    local = file_manifest(project_root, paths)
    remote = rpc(host, config, "manifest", {"paths": list(local)}, timeout_s=120.0).get(
        "manifest", {}
    )
    changed = [
        path
        for path in paths
        if not isinstance(remote, dict)
        or remote.get(relative_posix(project_root, path), {}).get("sha256")
        != local[relative_posix(project_root, path)]["sha256"]
    ]
    uploaded: list[dict[str, Any]] = []
    for path in changed:
        uploaded.append(push_file(project_root, host, config, path))
    quarantined: list[dict[str, Any]] = []
    if exact:
        local_paths = set(local)
        remote_paths = _remote_safe_file_paths(host, config)
        for relative in sorted(remote_paths - local_paths):
            quarantined.append(rpc(host, config, "quarantine", {"path": relative}))
    return {
        "local_files": len(paths),
        "changed_files": len(changed),
        "uploaded": uploaded,
        "exact": exact,
        "quarantined": quarantined,
    }


def _remote_safe_file_paths(host: str, config: LinkConfig) -> set[str]:
    rows: list[dict[str, Any]] = []
    for relative_root in DEFAULT_SYNC_ROOTS:
        result = rpc(
            host,
            config,
            "list",
            {"path": relative_root, "recursive": True, "max_entries": 20000},
            timeout_s=120.0,
        )
        rows.extend(result.get("entries", []))
    root_rows = rpc(
        host,
        config,
        "list",
        {"path": ".", "recursive": False, "max_entries": 5000},
    ).get("entries", [])
    rows.extend(root_rows)

    safe: set[str] = set()
    for row in rows:
        if bool(row.get("is_dir")):
            continue
        relative = str(row.get("path", "")).replace("\\", "/")
        path = Path(relative)
        parts = tuple(part.lower() for part in path.parts)
        if any(part in SYNC_EXCLUDED_PARTS for part in parts):
            continue
        if len(path.parts) == 1:
            if path.name.startswith("~$") or path.suffix.lower() not in DEFAULT_ROOT_SUFFIXES:
                continue
        elif path.parts[0].lower() not in DEFAULT_SYNC_ROOTS:
            continue
        safe.add(relative)
    return safe
