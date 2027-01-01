from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable
import uuid


CONTROL_LEASE_FILE_ENV = "PVPBOT_CONTROL_LEASE_FILE"
CONTROL_LEASE_ID_ENV = "PVPBOT_CONTROL_LEASE_ID"
CONTROL_LEASE_TTL_ENV = "PVPBOT_CONTROL_LEASE_TTL_S"


def write_control_lease(
    path: Path,
    *,
    lease_id: str,
    ttl_s: float,
    revoked: bool = False,
) -> None:
    """Atomically publish a local child-visible control lease."""

    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    monotonic_now = time.monotonic()
    payload = {
        "schema": "pvpbot_control_lease_v1",
        "lease_id": str(lease_id),
        "renewed_at": now,
        "expires_at": 0.0 if revoked else now + max(0.1, float(ttl_s)),
        "renewed_monotonic": monotonic_now,
        "expires_monotonic": (
            0.0 if revoked else monotonic_now + max(0.1, float(ttl_s))
        ),
        "revoked": bool(revoked),
    }
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    )
    temporary.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    # Antivirus/indexing and a concurrent reader can briefly hold the target
    # on Windows.  A single sharing violation must not kill the renewer thread,
    # but a persistent failure must still surface so the actor's original TTL
    # can fail closed.  Keep the retry budget far below the normal lease TTL.
    retry_delays_s = (0.01, 0.02, 0.04, 0.08)
    try:
        for delay_s in (*retry_delays_s, None):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if delay_s is None:
                    raise
                time.sleep(delay_s)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


@dataclass(frozen=True)
class ControlLease:
    path: Path
    lease_id: str
    ttl_s: float

    @classmethod
    def from_environment(cls) -> ControlLease | None:
        raw_path = os.environ.get(CONTROL_LEASE_FILE_ENV, "").strip()
        lease_id = os.environ.get(CONTROL_LEASE_ID_ENV, "").strip()
        raw_ttl = os.environ.get(CONTROL_LEASE_TTL_ENV, "").strip()
        if not raw_path and not lease_id and not raw_ttl:
            return None
        if not raw_path or not lease_id or not raw_ttl:
            raise RuntimeError("incomplete PVPbot control lease environment")
        ttl_s = float(raw_ttl)
        if not math.isfinite(ttl_s) or ttl_s <= 0.0:
            raise RuntimeError("control lease TTL must be positive")
        return cls(path=Path(raw_path), lease_id=lease_id, ttl_s=ttl_s)

    def status(self) -> tuple[bool, str, float | None]:
        result = self.read_status()
        return result.valid, result.reason, result.age_s

    def read_status(self, *, clock: Callable[[], float] | None = None) -> LeaseReadStatus:
        """Read actual stored expiry; distinguish sharing races from corrupt JSON."""
        clock = clock or time.monotonic
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return LeaseReadStatus(False, "lease_file_missing", transient_read_error=True)
        except PermissionError:
            return LeaseReadStatus(False, "lease_file_temporarily_unreadable", transient_read_error=True)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return LeaseReadStatus(False, "lease_file_invalid")
        if not isinstance(payload, dict) or payload.get("schema") != "pvpbot_control_lease_v1":
            return LeaseReadStatus(False, "lease_file_invalid")
        if str(payload.get("lease_id", "")) != self.lease_id:
            return LeaseReadStatus(False, "lease_id_mismatch")
        if not isinstance(payload.get("revoked"), bool):
            return LeaseReadStatus(False, "lease_file_invalid")
        if payload["revoked"]:
            return LeaseReadStatus(False, "lease_revoked")
        try:
            expires_monotonic = float(payload["expires_monotonic"])
            renewed_monotonic = float(payload["renewed_monotonic"])
        except (KeyError, TypeError, ValueError):
            return LeaseReadStatus(False, "lease_expiry_invalid")
        if (any(isinstance(payload[key], bool) for key in ("expires_monotonic", "renewed_monotonic"))
                or not math.isfinite(expires_monotonic) or not math.isfinite(renewed_monotonic)
                or renewed_monotonic < 0 or expires_monotonic < renewed_monotonic):
            return LeaseReadStatus(False, "lease_expiry_invalid")
        # Check after reading. A slow filesystem operation must not return a
        # lease that already expired while its contents were being read.
        monotonic_now = clock()
        age_s = max(0.0, monotonic_now - renewed_monotonic)
        if monotonic_now >= expires_monotonic:
            return LeaseReadStatus(False, "lease_expired", age_s, expires_monotonic, renewed_monotonic)
        return LeaseReadStatus(True, "lease_valid", age_s, expires_monotonic, renewed_monotonic)


@dataclass(frozen=True)
class LeaseReadStatus:
    valid: bool
    reason: str
    age_s: float | None = None
    expires_monotonic: float | None = None
    renewed_monotonic: float | None = None
    transient_read_error: bool = False


class ControlLeaseReadGuard:
    """At most 100ms of unreadability, bounded by the last authentic expiry.

    Only PermissionError/FileNotFoundError qualify. First-read failures and
    parsed revocation, wrong ID, expiry or JSON errors fail closed immediately.
    No TTL is added to the clock here: cached expiry comes only from the file.
    """

    def __init__(self, lease: ControlLease, *, grace_s: float = .1,
                 clock: Callable[[], float] = time.monotonic):
        if not math.isfinite(grace_s) or not 0 < grace_s <= .1:
            raise ValueError("lease read grace must be positive and at most 0.1 seconds")
        self.lease, self.grace_s, self.clock = lease, grace_s, clock
        self._lock = threading.RLock()
        self._cached: LeaseReadStatus | None = None
        self._failed_since: float | None = None
        self._diagnostic: dict = {"valid": False, "reason": "lease_not_read", "cached": False,
                                  "transient_read_failures": 0, "cached_acceptances": 0}
        # Only status() authorizes input. Telemetry must never join the lock
        # that serializes those file reads with the watchdog. Publish one
        # immutable, completed record and an independent in-flight marker.
        self._telemetry_lock = threading.Lock()
        self._completed_read = dict(self._diagnostic)
        self._active_read = None
        self._max_read_s = 0.

    def status(self) -> tuple[bool, str, float | None]:
        with self._lock:
            started = self.clock()
            with self._telemetry_lock:
                self._active_read = started
            try:
                read = self.lease.read_status(clock=self.clock)
            except BaseException:
                with self._telemetry_lock:
                    self._active_read = None
                    self._completed_read = dict(self._completed_read, valid=False,
                                                reason="lease_read_exception", cached=False)
                raise
            now = self.clock()
            self._max_read_s = max(self._max_read_s, now - started)
            if read.valid and now >= read.expires_monotonic:
                read = LeaseReadStatus(False, "lease_expired", read.age_s,
                                       read.expires_monotonic, read.renewed_monotonic)
            used_cache = False
            original = read
            if read.valid:
                self._cached, self._failed_since = read, None
                self._diagnostic["last_authenticated_expires_monotonic"] = read.expires_monotonic
            elif not read.transient_read_error:
                # A later sharing error must not resurrect an explicitly
                # revoked, expired, mismatched or corrupt lease.
                self._cached, self._failed_since = None, None
            else:
                self._diagnostic["transient_read_failures"] += 1
                if self._failed_since is None:
                    self._failed_since = started
                cached = self._cached
                if cached is not None:
                    age = max(0.0, now - cached.renewed_monotonic)
                    if now >= cached.expires_monotonic:
                        read = LeaseReadStatus(False, "lease_expired", age,
                                               cached.expires_monotonic, cached.renewed_monotonic)
                        self._cached = None
                    elif now >= self._failed_since + self.grace_s:
                        read = LeaseReadStatus(False, "lease_read_failure_window_exceeded", age,
                                               cached.expires_monotonic, cached.renewed_monotonic)
                        self._cached = None
                    else:
                        read = LeaseReadStatus(True, "lease_valid_cached_after_transient_read", age,
                                               cached.expires_monotonic, cached.renewed_monotonic)
                        used_cache = True
                        self._diagnostic["cached_acceptances"] += 1
            expires = read.expires_monotonic
            deadline = (min(expires, self._failed_since + self.grace_s)
                        if expires is not None and self._failed_since is not None else expires)
            self._diagnostic.update(valid=read.valid, reason=read.reason, cached=used_cache,
                observed_at=now, actual_expires_monotonic=expires,
                renewed_monotonic=read.renewed_monotonic, cached_read_deadline_monotonic=deadline,
                read_failure_started_monotonic=self._failed_since,
                last_read_reason=original.reason, grace_s=self.grace_s)
            with self._telemetry_lock:
                self._completed_read = dict(self._diagnostic, last_read_s=now - started,
                                            max_read_s=self._max_read_s)
                self._active_read = None
            return read.valid, read.reason, read.age_s

    def snapshot(self) -> dict:
        """Last completed observation only. Never used for granting control."""
        with self._telemetry_lock:
            return dict(self._completed_read, read_started_monotonic=self._active_read)


class ControlLeaseWatchdog:
    """Fail closed inside the actor when its controller stops renewing."""

    def __init__(
        self,
        lease: ControlLease,
        *,
        release_inputs: Callable[[], None],
        request_stop: Callable[[], None],
        report: Callable[[str, dict[str, object]], None],
    ) -> None:
        self.lease = lease
        self.release_inputs = release_inputs
        self.request_stop = request_stop
        self.report = report
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(
            target=self._run,
            name="PVPbotControlLeaseWatchdog",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.thread = None

    def _run(self) -> None:
        poll_s = min(0.25, max(0.05, self.lease.ttl_s / 4.0))
        last_readable_at = time.monotonic()
        transient_read_failures = {
            "lease_file_missing",
            "lease_file_invalid",
            "lease_expiry_invalid",
        }
        while not self.stop_event.wait(poll_s):
            valid, reason, age_s = self.lease.status()
            if valid:
                last_readable_at = time.monotonic()
                continue
            if (
                reason in transient_read_failures
                and time.monotonic() - last_readable_at < self.lease.ttl_s
            ):
                # On Windows, replacing the JSON lease can briefly expose a
                # missing/unreadable path to a concurrent reader.  Keep the
                # original fail-closed TTL, but do not treat one replacement
                # race as an immediate controller death.
                continue
            errors: list[str] = []
            try:
                self.request_stop()
            except Exception as exc:
                errors.append(f"request_stop:{type(exc).__name__}")
            try:
                self.release_inputs()
            except Exception as exc:
                errors.append(f"release_inputs:{type(exc).__name__}")
            try:
                self.report(
                    "control_lease_expired",
                    {
                        "reason": reason,
                        "lease_id": self.lease.lease_id,
                        "last_renew_age_s": (
                            round(age_s, 4) if age_s is not None else None
                        ),
                        "safety_errors": errors,
                    },
                )
            except Exception:
                pass
            return


class ControlLeaseRenewer:
    """Keep a local actor lease alive for the lifetime of its controller."""

    def __init__(self, path: Path, *, lease_id: str, ttl_s: float) -> None:
        self.path = path
        self.lease_id = str(lease_id)
        self.ttl_s = max(0.1, float(ttl_s))
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None:
            return
        write_control_lease(
            self.path,
            lease_id=self.lease_id,
            ttl_s=self.ttl_s,
        )
        self.thread = threading.Thread(
            target=self._run,
            name="PVPbotControlLeaseRenewer",
            daemon=True,
        )
        self.thread.start()

    def stop(self, *, revoke: bool = False) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.thread = None
        if revoke:
            write_control_lease(
                self.path,
                lease_id=self.lease_id,
                ttl_s=self.ttl_s,
                revoked=True,
            )

    def _run(self) -> None:
        interval_s = max(0.05, self.ttl_s / 3.0)
        retry_interval_s = max(0.05, min(0.25, self.ttl_s / 10.0))
        next_wait_s = interval_s
        while not self.stop_event.wait(next_wait_s):
            try:
                write_control_lease(
                    self.path,
                    lease_id=self.lease_id,
                    ttl_s=self.ttl_s,
                )
                next_wait_s = interval_s
            except PermissionError:
                # ``write_control_lease`` already performs a bounded burst of
                # replace retries.  If a scanner keeps the Windows target open
                # for longer than that burst, keep the renewer alive and retry
                # inside the original TTL.  A persistent failure still expires
                # the last published lease and therefore remains fail closed.
                next_wait_s = retry_interval_s
