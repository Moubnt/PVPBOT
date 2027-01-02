"""Nonblocking policy submission with one local key scheduler and fail-closed stop.

Importing this module sends no input and creates no threads/mutexes. Production
construction explicitly uses LegacyInputBackend and a Windows named mutex.
The old ActionExecutor.execute() and its blocking sleeps are never called.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import heapq
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable, Protocol

from .tactic_actions import (ATTACK_TACTICS, FULL_TACTIC_SCHEMA, HOLD_TACTICS,
                            LEGACY_TACTICS, LEGACY_TACTIC_SCHEMA, RELEASE_TACTICS,
                            SPACE_PULSE_TACTICS, TACTICS, TACTIC_KEYS, Tactic,
                            RESOURCE_TACTICS, RESOURCE_TACTIC_SCHEMA)


DIRECTIONS = ((), ("w",), ("a",), ("s",), ("d",), ("w", "a"),
              ("s", "a"), ("s", "d"), ("d", "w"))
SPRINT = ("keep", "hold", "release")
SCRIPT_KEYS = frozenset(("heavy", "jump", "crouch", "guard"))
TWO_HAND_LEFT = "two_hand_left"
TWO_HAND_RIGHT = "two_hand_right"
TWO_HAND_CHORDS = frozenset((TWO_HAND_LEFT, TWO_HAND_RIGHT))
SCRIPT_MAX_HEAVY_HOLD_S = 2.0
TWO_HAND_LEFT_DEFAULT_LEAD_S = 0.010
TWO_HAND_LEFT_MAX_LEAD_S = 0.050
GUARD_ROLL_WALK_VERSION = "observed_guard_sprint_to_walk_roll_v1"
GUARD_ROLL_WALK_VERSION_V2 = "observed_guard_sprint_to_walk_roll_v2"
GUARD_ROLL_WALK_TIMEOUT_S = .250
# 068: a 34ms pulse in the first observed walk source was ignored. 069:
# 60ms survived that observed run-to-walk transition in both isolated repeats.
# This changes only the opted-in Guard/Sprint Roll, never other taps.
GUARD_ROLL_WALK_MIN_TAP_S = .060
GUARD_ROLL_WALK_MAX_AGE_S = .075
GUARD_ROLL_WALK_IDS = frozenset((10020110, 10020111, 10020112, 10020113))
GUARD_ROLL_SOURCE_IDS = GUARD_ROLL_WALK_IDS | {10020210}
GUARD_ROLL_LAYER_IDS = frozenset((10019000, 10019001, 10019002))
_MUTEX_REGISTRY_LOCK = threading.Lock()
_PROCESS_MUTEX_NAMES: set[str] = set()


class ControlBusyError(RuntimeError):
    pass


class WindowsControlMutex:
    """Cross-process/cross-session exclusivity for cooperating input workers.

    Global scope is mandatory by default; access denied is a failure, never a
    silent fallback to Local. Acquire and close on the same thread because a
    Windows mutex is thread-owned. External/manual input cannot be excluded.
    """

    def __init__(self, name: str = "Global\\PVPBOT2_GAME_INPUT_V1") -> None:
        if os.name != "nt":
            raise OSError("Windows named mutex requires Windows")
        if not name.startswith("Global\\"):
            raise ValueError("production control mutex must have Global scope")
        from ctypes import wintypes

        self.name = name
        self._api = ctypes.WinDLL("kernel32", use_last_error=True)
        self._api.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
        self._api.CreateMutexW.restype = wintypes.HANDLE
        self._api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self._api.WaitForSingleObject.restype = wintypes.DWORD
        self._api.ReleaseMutex.argtypes = (wintypes.HANDLE,)
        self._api.ReleaseMutex.restype = wintypes.BOOL
        self._api.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._api.CloseHandle.restype = wintypes.BOOL
        self._handle = None
        self._owner_thread: int | None = None
        self.abandoned = False

    def acquire(self) -> None:
        if self._handle is not None:
            raise RuntimeError("mutex is already acquired")
        with _MUTEX_REGISTRY_LOCK:
            if self.name in _PROCESS_MUTEX_NAMES:
                raise ControlBusyError(f"another local controller owns {self.name}")
            # Windows allows recursive acquisition by the same thread. Reserve
            # locally as well so two runtimes created by one caller are refused.
            _PROCESS_MUTEX_NAMES.add(self.name)
        try:
            self._acquire_os_mutex()
        except BaseException:
            with _MUTEX_REGISTRY_LOCK:
                _PROCESS_MUTEX_NAMES.discard(self.name)
            raise

    def _acquire_os_mutex(self) -> None:
        handle = self._api.CreateMutexW(None, False, self.name)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        outcome = self._api.WaitForSingleObject(handle, 0)
        if outcome not in (0, 0x80):  # WAIT_OBJECT_0 or WAIT_ABANDONED
            error = ctypes.get_last_error()
            self._api.CloseHandle(handle)
            if outcome == 0x102:
                raise ControlBusyError(f"another controller owns {self.name}")
            raise ctypes.WinError(error)
        self._handle, self._owner_thread = handle, threading.get_ident()
        self.abandoned = outcome == 0x80

    def close(self) -> None:
        if self._handle is None:
            return
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("release named mutex from its acquiring thread")
        handle = self._handle
        if not self._api.ReleaseMutex(handle):
            raise ctypes.WinError(ctypes.get_last_error())
        self._api.CloseHandle(handle)
        self._handle, self._owner_thread = None, None
        with _MUTEX_REGISTRY_LOCK:
            _PROCESS_MUTEX_NAMES.discard(self.name)


class InputBackend(Protocol):
    @property
    def held(self) -> frozenset[str]: ...
    def press(self, key: str) -> None: ...
    def release(self, key: str) -> None: ...
    def release_all(self) -> None: ...
    def disable(self) -> None: ...
    def enable(self) -> None: ...


class LegacyInputBackend:
    """Thin adapter around copied, reviewed physical key primitives."""

    def __init__(self, executor: object) -> None:
        self.executor = executor

    @classmethod
    def from_toml(cls, path: Path) -> "LegacyInputBackend":
        from pvpbot.input.action_executor import ActionExecutor
        return cls(ActionExecutor.from_toml(path))

    @property
    def held(self) -> frozenset[str]:
        with self.executor._input_lock:
            return frozenset(self.executor.held_logical)

    @property
    def enabled(self) -> bool:
        with self.executor._input_lock:
            return self.executor._inputs_permitted

    def press(self, key: str) -> None:
        self.executor._press_logical(key)

    def release(self, key: str) -> None:
        self.executor._release_logical(key)

    def release_all(self) -> None:
        from pvpbot.input.action_executor import LOGICAL_KEYS
        errors = []
        with self.executor._input_lock:
            for key in LOGICAL_KEYS:
                try:
                    self.executor._release_logical(key)
                except Exception as exc:
                    errors.append(f"{key}:{type(exc).__name__}:{exc}")
        if errors:
            raise RuntimeError("some physical releases failed: " + "; ".join(errors))

    def disable(self) -> None:
        with self.executor._input_lock:
            self.executor._inputs_permitted = False
            self.release_all()

    def enable(self) -> None:
        self.executor.enable_inputs()


@dataclass(frozen=True)
class ActionRequest:
    request_id: str
    direction: int = 0
    sprint: int = 0
    tactic: int = 0
    policy_version: str = "unversioned"
    sampled_log_prob: float | None = None
    guard_roll_walk_source: dict | None = None
    guard_reset_light_source: dict | None = None
    stop_light_source: dict | None = None

    def validate(self, tactic_count: int = len(LEGACY_TACTICS)) -> None:
        if not self.request_id or not self.policy_version:
            raise ValueError("request and policy identifiers are required")
        if tactic_count not in (len(LEGACY_TACTICS), len(TACTICS), len(RESOURCE_TACTICS)):
            raise ValueError("unsupported tactic schema size")
        for value, count in ((self.direction, 9), (self.sprint, 3), (self.tactic, tactic_count)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < count:
                raise ValueError("invalid direction/sprint/tactic index")
        source = self.guard_roll_walk_source
        if source is not None:
            if (self.tactic != Tactic.ROLL or not isinstance(source, dict)
                    or set(source) != {'version', 'actor_id', 'sequence', 'sampled_at',
                                       'body_animation_id', 'guard_animation_id'}
                    or source.get('version') not in (GUARD_ROLL_WALK_VERSION, GUARD_ROLL_WALK_VERSION_V2)
                    or type(source.get('actor_id')) is not int or source['actor_id'] <= 0
                    or type(source.get('sequence')) is not int or source['sequence'] < 0
                    or isinstance(source.get('sampled_at'), bool)
                    or not isinstance(source.get('sampled_at'), (int, float))
                    or not math.isfinite(source['sampled_at'])
                    or source.get('body_animation_id') not in GUARD_ROLL_SOURCE_IDS
                    or source.get('guard_animation_id') not in GUARD_ROLL_LAYER_IDS):
                raise ValueError('invalid observed Guard sprint-to-walk Roll source')
        if self.guard_reset_light_source is not None:
            from .guard_reset_execution import validate_source
            validate_source(self.guard_reset_light_source)
            if (self.tactic != Tactic.LIGHT or self.direction != self.guard_reset_light_source.get('direction',1)
                    or self.sprint not in (0,1)
                    or self.guard_roll_walk_source is not None
                    or self.guard_reset_light_source['guard_request_id']==self.request_id):
                raise ValueError('Guard reset requires matching Light direction and independent Guard hold')
        if self.stop_light_source is not None:
            from .stop_light_execution import validate_source
            validate_source(self.stop_light_source)
            if ((self.direction, self.sprint, self.tactic) != (0, 0, Tactic.LIGHT)
                    or self.guard_roll_walk_source is not None or self.guard_reset_light_source is not None):
                raise ValueError('neutral-stop Light requires only direction None, Sprint Keep and Light')


@dataclass(frozen=True)
class ScriptKeyRequest:
    """A bounded physical-key request for a local scripted opponent only.

    This is deliberately separate from :class:`ActionRequest`: it does not
    encode a learner action, probability, direction, or observation field.
    ``jump``, ``crouch`` and ``guard`` are scheduler taps. ``heavy`` may be held for a
    finite per-request duration so a scripted opponent can expose charge
    animations without a caller sleeping or creating another input thread.
    ``two_hand_left`` is physical E then left mouse button; ``two_hand_right``
    is physical E then right mouse button (logical ``guard``).  These names
    describe the physical mouse button, not a weapon-hand claim.
    """

    request_id: str
    key: str
    duration_s: float | None = None
    lead_s: float | None = None

    def effective_duration_s(self, tap_s: float) -> float:
        return tap_s if self.duration_s is None else float(self.duration_s)

    def validate(self, tap_s: float) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("script request identifier is required")
        if self.key not in SCRIPT_KEYS | TWO_HAND_CHORDS:
            raise ValueError("unsupported scripted key")
        if self.key in TWO_HAND_CHORDS:
            if self.duration_s is not None:
                raise ValueError(f"{self.key} uses the runtime mouse tap, not duration_s")
            lead = self.effective_lead_s()
            if not math.isfinite(lead) or not 0 <= lead <= TWO_HAND_LEFT_MAX_LEAD_S:
                raise ValueError(f"{self.key} lead must be finite and within 50 ms")
            return
        if self.lead_s is not None:
            raise ValueError("lead_s is only supported by two_hand_left/two_hand_right")
        if self.duration_s is not None and (isinstance(self.duration_s, bool)
                                            or not isinstance(self.duration_s, (int, float))):
            raise ValueError("script duration must be numeric or omitted")
        duration = self.effective_duration_s(tap_s)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("script duration must be finite and positive")
        if self.key == "heavy":
            if duration > SCRIPT_MAX_HEAVY_HOLD_S:
                raise ValueError("scripted heavy hold exceeds two seconds")
        elif duration > tap_s:
            raise ValueError("scripted jump/crouch/guard must be a tap")

    def effective_lead_s(self) -> float:
        return TWO_HAND_LEFT_DEFAULT_LEAD_S if self.lead_s is None else float(self.lead_s)


class InputRuntime:
    """submit() queues original samples; pulsed keys never sleep on that thread.

    Call heartbeat() at every reliable fixed-clock observation (submit also
    heartbeats). A bad lease or missed heartbeat cancels all queued presses,
    disables the backend and releases keys. ``close`` must be called by the
    same thread that started the runtime so the named mutex can be released.
    Call drain_audit() regularly and persist it alongside sampled actions.
    """

    def __init__(
        self, backend: InputBackend, *, exclusive_lock: object | None = None,
        tap_s: float = 0.030, retap_gap_s: float = 0.010,
        heartbeat_timeout_s: float = 0.250, max_queue_age_s: float = 0.100,
        lease_status: Callable[[], tuple[bool, str, float | None]] | None = None,
        emergency_release: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        full_tactics: bool = False,
        resource_tactics: bool = False,
    ) -> None:
        for value in (tap_s, heartbeat_timeout_s, max_queue_age_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("timings must be finite and positive")
        if not math.isfinite(retap_gap_s) or retap_gap_s < 0:
            raise ValueError("retap gap must be finite and nonnegative")
        self.backend = backend
        if not isinstance(full_tactics, bool):
            raise ValueError("full_tactics must be an explicit boolean")
        self.tactic_count = len(TACTICS) if full_tactics else len(LEGACY_TACTICS)
        self.tactic_schema = FULL_TACTIC_SCHEMA if full_tactics else LEGACY_TACTIC_SCHEMA
        if resource_tactics:
            if not full_tactics:
                raise ValueError('resource actions require full tactics')
            self.tactic_count = len(RESOURCE_TACTICS)
            self.tactic_schema = RESOURCE_TACTIC_SCHEMA
        self.exclusive_lock = exclusive_lock if exclusive_lock is not None else WindowsControlMutex()
        self.tap_s, self.retap_gap_s = tap_s, retap_gap_s
        self.heartbeat_timeout_s, self.max_queue_age_s = heartbeat_timeout_s, max_queue_age_s
        self.lease_status, self.clock = lease_status, clock
        self.emergency_release = emergency_release
        self._cv = threading.Condition()
        self._state_lock = threading.RLock()
        # Frozen human capture only. The input scheduler remains the sole
        # writer, even while the OS mouse call is waiting for a reply.
        self._return_light = None
        self.observe_mouse_dispatch = False
        self._mouse_dispatch_view = None
        self._drain_release = None
        self._drain_work = None
        self._drain_deadline = None
        self._mouse_cleanup = None
        self._frozen_policy_thread = None
        self._closing = threading.Event()
        self._queue: deque[tuple[ActionRequest | ScriptKeyRequest, float, int]] = deque()
        self._tactic_epoch = 0
        # Press events carry their request-specific release duration. Releases
        # retain None, so all keys still use this one queue and scheduler.
        self._scheduled: list[tuple[float, int, str, str, str, float | None]] = []
        self._pending: dict[str, str] = {}
        self._space_pulse_kind: str | None = None
        self._guard_roll_walk: dict | None = None
        self._guard_roll_results: deque[dict] = deque()
        from .guard_reset_execution import GuardResetExecution
        self._guard_reset_execution = GuardResetExecution(self)
        from .stop_light_execution import StopLightExecution
        self._stop_light_execution = StopLightExecution(self)
        # Persistent holds are distinct from finite pulses. They survive None
        # without blocking other tactical categories, and end on release/stop.
        self._held_tactics: dict[str, str] = {}
        self._two_hand_left_request_id: str | None = None
        self._two_hand_right_request_id: str | None = None
        self._blue_flask_request_id: str | None = None
        self._audit: list[dict] = []
        self._schedule_seq = 0
        self._event_seq = 0
        self._last_heartbeat = clock()
        self._halt = threading.Event()
        self._enabled = False
        self._started = False
        self._thread: threading.Thread | None = None
        self._watchdog: threading.Thread | None = None
        self._lock_acquired = False
        self.fault_reason: str | None = None

    def _emit(self, event: str, **payload: object) -> None:
        with self._cv:
            self._event_seq += 1
            self._audit.append({"event_seq": self._event_seq, "monotonic": self.clock(),
                                "event": event, **payload})

    def drain_audit(self) -> list[dict]:
        with self._cv:
            records, self._audit = self._audit, []
            return records

    def _lease_ok(self) -> tuple[bool, str]:
        if self.lease_status is None:
            return True, "local_heartbeat_only"
        valid, reason, _age = self.lease_status()
        return bool(valid), str(reason)

    def start(self) -> None:
        if self._started:
            raise RuntimeError("runtime cannot be started twice")
        self.exclusive_lock.acquire()
        self._lock_acquired = True
        try:
            valid, reason = self._lease_ok()
            if not valid:
                raise RuntimeError(f"invalid initial control lease: {reason}")
            self.backend.disable()  # release even if a former process left stale physical keys
            if self.emergency_release is not None:
                self.emergency_release()  # maintenance has additional keys such as Q/2/3
            self.backend.enable()
            self._enabled, self._started = True, True
            self._last_heartbeat = self.clock()
            self._emit("runtime_started", abandoned_mutex=bool(getattr(self.exclusive_lock, "abandoned", False)),
                       tactic_schema=self.tactic_schema, tactic_count=self.tactic_count)
            self._thread = threading.Thread(target=self._run, name="PVPBOT2InputScheduler", daemon=True)
            self._watchdog = threading.Thread(target=self._watch, name="PVPBOT2InputWatchdog", daemon=True)
            self._thread.start()
            self._watchdog.start()
        except BaseException:
            self._halt.set()
            try:
                self.backend.disable()
            finally:
                self.exclusive_lock.close()
                self._lock_acquired = False
            raise

    def heartbeat(self) -> None:
        with self._cv:
            self._last_heartbeat = self.clock()

    def submit(self, request: ActionRequest) -> None:
        request.validate(self.tactic_count)
        if self._closing.is_set():
            raise RuntimeError("policy input is disabled")
        if request.guard_roll_walk_source is not None:
            request = replace(request, guard_roll_walk_source=deepcopy(request.guard_roll_walk_source))
        if request.guard_reset_light_source is not None:
            from .guard_reset_execution import DIRECTIONAL_VERSION
            if (request.guard_reset_light_source['version']==DIRECTIONAL_VERSION
                    and self._guard_reset_execution.allow_directional is not True):
                raise ValueError('directional Guard reset is disabled')
            request = replace(request, guard_reset_light_source=deepcopy(request.guard_reset_light_source))
        if request.stop_light_source is not None:
            request = replace(request, stop_light_source=deepcopy(request.stop_light_source))
        # Reserve the already sampled stop-Light before queue dispatch, so the
        # next sampling mask cannot reopen movement in the queue/33ms gap.
        # Only ordinary requests can queue while an unrelated OS call is
        # outstanding. Stop-Light reservation requires exclusive state.
        access = (self._state_lock if request.stop_light_source is not None
                  else self._policy_access())
        with access:
            self._stop_light_execution.before_action(request)
            if request.stop_light_source is not None:
                reason = self._stop_light_execution.proof_reason(request.stop_light_source, initial=True)
                if reason:
                    if not self._started or self._halt.is_set() or not self._enabled:
                        raise RuntimeError('policy input is disabled')
                    self._emit('action_sampled', request=asdict(request))
                    self._stop_light_execution.reject(request, reason)
                    return
            with self._cv:
                if not self._started or self._closing.is_set() or self._halt.is_set() or not self._enabled:
                    raise RuntimeError("policy input is disabled")
                if self._two_hand_left_request_id is not None or self._two_hand_right_request_id is not None:
                    raise RuntimeError("two_hand chord is exclusively using the input scheduler")
                if self._blue_flask_request_id is not None and request.tactic:
                    raise RuntimeError('blue flask chord cannot overlap another tactical request')
                if request.tactic == Tactic.BLUE_FLASK:
                    if any(isinstance(q[0], ActionRequest) and q[0].tactic for q in self._queue):
                        raise RuntimeError('blue flask cannot queue behind a tactical request')
                    self._blue_flask_request_id = request.request_id
                if request.stop_light_source is not None:
                    self._stop_light_execution.reserve(request)
                now = self.clock()
                self._queue.append((request, now, self._tactic_epoch))
                self._last_heartbeat = now
                self._emit("action_sampled", request=asdict(request))
                self._cv.notify_all()

    def submit_script_key(self, request: ScriptKeyRequest) -> None:
        """Queue a bounded script-only key pulse on the owned scheduler.

        The same lease, heartbeat, queue-age, pending-key and stop handling as
        policy requests applies. This method never changes learner action
        labels or policy observations.
        """
        request.validate(self.tap_s)
        with self._cv:
            if not self._started or self._closing.is_set() or self._halt.is_set() or not self._enabled:
                raise RuntimeError("policy input is disabled")
            if self._two_hand_left_request_id is not None or self._two_hand_right_request_id is not None:
                raise RuntimeError("two_hand chord is exclusively using the input scheduler")
            if self._blue_flask_request_id is not None:
                raise RuntimeError('blue flask chord is exclusively using tactical keys')
            if request.key in TWO_HAND_CHORDS:
                if any(isinstance(queued[0], ActionRequest) for queued in self._queue):
                    raise RuntimeError(f"{request.key} cannot queue behind a policy action")
                trigger = "light" if request.key == TWO_HAND_LEFT else "guard"
                if any(key in self._pending or key in self.backend.held for key in ("e", trigger)):
                    raise RuntimeError(f"{request.key} conflicts with an active e/{trigger} input")
                if request.key == TWO_HAND_LEFT:
                    self._two_hand_left_request_id = request.request_id
                else:
                    self._two_hand_right_request_id = request.request_id
            now = self.clock()
            self._queue.append((request, now, self._tactic_epoch))
            self._last_heartbeat = now
            if request.key == TWO_HAND_LEFT:
                self._emit("two_hand_left_submitted", request=asdict(request), lead_s=request.effective_lead_s(),
                           light_tap_s=self.tap_s, exclusive_scheduler=True)
            elif request.key == TWO_HAND_RIGHT:
                self._emit("two_hand_right_submitted", request=asdict(request), lead_s=request.effective_lead_s(),
                           physical_trigger="mouse_right", trigger_logical_key="guard", tap_s=self.tap_s,
                           exclusive_scheduler=True)
            else:
                self._emit("script_key_submitted", request=asdict(request),
                           effective_duration_s=request.effective_duration_s(self.tap_s))
            self._cv.notify_all()

    def _key(self, operation: str, key: str, request_id: str) -> None:
        if operation == "press" and (not self._enabled or self._halt.is_set() or self._closing.is_set()):
            return
        track = (self.observe_mouse_dispatch and key in ("light", "guard")
                 and self._enabled and not self._halt.is_set() and not self.fault_reason)
        if track:
            # Include the actual pending pulse and last confirmed holds. Never
            # announce a successful press/release before the backend returns.
            view = self.snapshot()
            view["dispatch_in_flight"] = dict(key=key, operation=operation,
                                              request_id=request_id, started_at=self.clock())
            with self._cv:
                self._mouse_dispatch_view = view
        key_started_at = self.clock()
        try:
            if operation == "press":
                self.backend.press(key)
            else:
                self.backend.release(key)
        finally:
            if track:
                with self._cv:
                    self._mouse_dispatch_view = None
        self._emit("key_event", operation=operation, key=key, request_id=request_id,
                   key_started_at=key_started_at, backend_call_seconds=self.clock()-key_started_at,
                   held_after=sorted(self.backend.held))

    def _schedule(self, when: float, operation: str, key: str, request_id: str,
                  *, release_after_s: float | None = None) -> None:
        with self._cv:
            self._schedule_seq += 1
            heapq.heappush(self._scheduled, (when, self._schedule_seq, operation, key, request_id,
                                              release_after_s))
            self._cv.notify_all()

    def _pulse(self, key: str, request_id: str, *, retap: bool = False) -> None:
        if key in self._pending:
            self._emit("tactic_not_resubmitted", request_id=request_id,
                       pending_request_id=self._pending[key], key=key)
            return
        self._pending[key] = request_id
        self._held_tactics.pop(key, None)
        if key in self.backend.held:
            self._key("release", key, request_id)
            retap = True
        if retap and self.retap_gap_s > 0:
            self._schedule(self.clock() + self.retap_gap_s, "press", key, request_id,
                           release_after_s=self.tap_s)
        else:
            self._key("press", key, request_id)
            self._schedule(self.clock() + self.tap_s, "release", key, request_id)

    def _cancel_key_schedule(self, key: str, request_id: str, reason: str) -> None:
        """Invalidate all old events before a hold/release replaces a pulse.

        This also removes a delayed re-press, so a release can never be undone
        by an old tap later becoming due. The single scheduler/state lock owns
        dispatch; clearing the pending owner protects a previously popped event.
        """
        if key in ('light','guard','space') and self._guard_reset_execution.wait is not None:
            self._guard_reset_execution.cancel(reason)
        if self._stop_light_execution.wait is not None:
            self._stop_light_execution.cancel(reason)
        if key == 'space' and self._guard_roll_walk is not None:
            wait, self._guard_roll_walk = self._guard_roll_walk, None
            self._guard_roll_result('guard_roll_walk_cancelled', status='cancelled', request_id=wait['request_id'],
                       cancelled_by=request_id, reason=reason,
                       version=wait['source']['version'], sampled_action_unchanged=True,
                       space_released_at=wait['space_released_at'],
                       no_roll_animation_claimed=True)
        previous = self._pending.pop(key, None)
        if self._mouse_cleanup is not None and self._mouse_cleanup["key"] == key:
            self._mouse_cleanup = None
        with self._cv:
            cancelled = [event for event in self._scheduled if event[3] == key]
            self._scheduled = [event for event in self._scheduled if event[3] != key]
            heapq.heapify(self._scheduled)
        if previous is not None or cancelled:
            self._emit("key_schedule_cancelled", key=key, request_id=request_id,
                       previous_request_id=previous, reason=reason,
                       cancelled_operations=[event[2] for event in cancelled])

    def _guard_roll_result(self, event: str, **payload) -> None:
        """One-shot backend notification, independent of audit persistence."""
        self._guard_roll_results.append(dict(event=event, monotonic=self.clock(), **deepcopy(payload)))
        self._emit(event, **payload)

    def _cancel_guard_roll_walk(self, reason: str) -> dict | None:
        wait = self._guard_roll_walk
        if wait is None:
            return None
        request_id = wait['request_id']
        self._cancel_key_schedule('space', request_id, reason)
        self._space_pulse_kind = None
        return dict(request_id=request_id, status='cancelled', reason=reason)

    def _begin_guard_roll_walk(self, request: ActionRequest, space_released_at: float, *, already_up=False) -> None:
        source = request.guard_roll_walk_source
        self._pending['space'] = request.request_id
        self._space_pulse_kind = 'roll'
        self._guard_roll_walk = dict(request_id=request.request_id, source=deepcopy(source),
            tactic_epoch=self._tactic_epoch, space_released_at=space_released_at,
            space_reference_kind='already_up_verified_at_dispatch' if already_up else 'physical_keyup',
            original_direction=request.direction,
            deadline=space_released_at+GUARD_ROLL_WALK_TIMEOUT_S,
            last_sequence=source['sequence'], last_sampled_at=source['sampled_at'], ready=None)
        self._schedule(space_released_at+GUARD_ROLL_WALK_TIMEOUT_S,
                       'guard_roll_walk_timeout', 'space', request.request_id)
        self._emit('guard_roll_walk_wait_started', request_id=request.request_id,
                   version=source['version'], source=deepcopy(source),
                   space_released_at=space_released_at,
                   space_reference_kind=self._guard_roll_walk['space_reference_kind'],
                   deadline=space_released_at+GUARD_ROLL_WALK_TIMEOUT_S,
                   held_after=sorted(self.backend.held), sampled_action_unchanged=True)

    def observe_guard_roll_walk(self, row: dict, *, control_available: bool) -> dict | None:
        """Advance from this real source or deliver a one-shot async result.

        Only ``status=cancelled`` settles an unexecuted original request.
        ``pulse_started`` still requires the usual actual Roll confirmation.
        """
        with self._policy_access() as view:
            if self._guard_roll_results:
                return self._guard_roll_results.popleft()
            if view is not None:
                # _policy_access never exposes a live guarded walk.
                return None
            result = self._observe_guard_roll_walk(row, control_available=control_available)
            if self._guard_roll_results:
                return self._guard_roll_results.popleft()
            return result

    def _observe_guard_roll_walk(self, row: dict, *, control_available: bool) -> dict | None:
        """Offer one actual local observation to the *existing* key scheduler.

        This call never presses a key. A same-actor, post-keyup walking sample
        can schedule the second half of the original Roll; no new policy action
        or fresh timeout is created. Call the normal hurt cleanup first.
        """
        from .tactic_confirmation import _clock, _finite
        with self._state_lock:
            wait = self._guard_roll_walk
            if wait is None:
                return None
            if (not self._enabled or self._halt.is_set() or not control_available
                    or wait['tactic_epoch'] != self._tactic_epoch):
                return self._cancel_guard_roll_walk('control_or_epoch_changed')
            if self.clock() >= wait['deadline']:
                return self._cancel_guard_roll_walk('observed_walk_deadline_expired')
            sequence, now = row.get('sequence'), row.get('read_ended')
            slots, inp = row.get('slots', ()), row.get('input', {})
            if (row.get('external_gap') or len(slots) != 2 or type(sequence) is not int
                    or not _finite(now) or inp.get('enabled') is not True
                    or not 0 <= self.clock()-now <= GUARD_ROLL_WALK_MAX_AGE_S):
                return self._cancel_guard_roll_walk('unreliable_walk_observation')
            # A duplicate source is never reused as the post-release proof.
            if sequence <= wait['last_sequence']:
                return dict(request_id=wait['request_id'], status='waiting', reason='old_observation_ignored')
            if (sequence != wait['last_sequence']+1
                    or not 0 < now-wait['last_sampled_at'] <= GUARD_ROLL_WALK_MAX_AGE_S):
                return self._cancel_guard_roll_walk('walk_observation_gap')
            for slot in slots:
                stamp = slot.get('sample_ended')
                if (slot.get('valid') is not True or not _finite(slot.get('hp')) or slot['hp'] <= 0
                        or slot.get('death_animation') is True or slot.get('self_death_animation') is True
                        or not _finite(stamp) or not 0 <= now-stamp <= GUARD_ROLL_WALK_MAX_AGE_S):
                    return self._cancel_guard_roll_walk('invalid_or_dead_actor')
            own = slots[0]
            clock = _clock(own, now)
            if own.get('local_id') != wait['source']['actor_id']:
                return self._cancel_guard_roll_walk('actor_changed')
            if clock is None or own.get('animation_speed') != 1.:
                # 093: one ring read=write race between two reliable WALK +
                # GuardRelease sources. Keep the existing request idle, never
                # extrapolate a clock or extend its original 250ms deadline.
                errors = own.get('read_errors', {})
                held = inp.get('held')
                previous = wait.get('last_reliable_walk')
                physical = set(self.backend.held) & {'w','a','s','d','guard','space'}
                if (wait['source']['version'] == GUARD_ROLL_WALK_VERSION_V2
                        and wait['ready'] is None and not wait.get('ring_clock_wait_used')
                        and previous is not None and previous['companion_id'] == 10019002
                        and own.get('hp') == previous['hp'] and own.get('animation_speed') == 1.
                        and own.get('animation_clock_observed') is False
                        and own.get('animation_clock_status') == 'unavailable'
                        and isinstance(errors, dict) and set(errors) == {'animation_clock'}
                        and isinstance(errors['animation_clock'], str)
                        and re.search(r'animation clock ring indices are inconsistent: read=(\d+), write=\1$',
                                      errors['animation_clock'])
                        and isinstance(held, (tuple, list)) and all(isinstance(k, str) for k in held)
                        and (set(held) & {'w','a','s','d'}) == set(DIRECTIONS[wait['original_direction']])
                        and physical == set(held) & {'w','a','s','d','guard','space'}
                        and 'space' not in physical):
                    wait['last_sequence'], wait['last_sampled_at'] = sequence, now
                    wait['ring_clock_wait_used'] = True
                    wait['ring_clock_recovery_pending'] = True
                    self._emit('guard_roll_walk_clock_retry', request_id=wait['request_id'],
                               version=wait['source']['version'], sequence=sequence,
                               sampled_at=now, deadline=wait['deadline'], no_key_issued=True)
                    return dict(request_id=wait['request_id'], status='waiting',
                                reason='single_ring_clock_read_retry')
                return self._cancel_guard_roll_walk('unknown_walk_clock')
            if wait.get('ring_clock_recovery_pending'):
                previous = wait['last_reliable_walk']
                if (own['hp'] != previous['hp']
                        or now-previous['sampled_at'] > GUARD_ROLL_WALK_MAX_AGE_S):
                    return self._cancel_guard_roll_walk('ring_clock_recovery_unreliable')
                wait['ring_clock_recovery_pending'] = False
            if clock['animation_id'] not in GUARD_ROLL_SOURCE_IDS:
                return self._cancel_guard_roll_walk('left_verified_locomotion_before_pulse')
            wait['last_sequence'], wait['last_sampled_at'] = sequence, now
            companion = own.get('animation_clock_companion')
            if companion is not None and (not isinstance(companion, dict)
                    or companion.get('animation_id') not in GUARD_ROLL_LAYER_IDS
                    or not _finite(companion.get('elapsed_seconds'))
                    or not _finite(companion.get('duration_seconds'))
                    or not 0 <= companion['elapsed_seconds'] < companion['duration_seconds']):
                return self._cancel_guard_roll_walk('unverified_walk_companion')
            wait['last_reliable_walk'] = dict(hp=own['hp'], sampled_at=now,
                companion_id=companion['animation_id'] if companion else None)
            held = inp.get('held')
            if not isinstance(held, (tuple, list)) or not all(isinstance(k, str) for k in held):
                return self._cancel_guard_roll_walk('held_state_unknown')
            if (wait['source']['version'] == GUARD_ROLL_WALK_VERSION_V2
                    and (set(held) & {'w','a','s','d'}) != set(DIRECTIONS[wait['original_direction']])):
                return self._cancel_guard_roll_walk('guarded_roll_direction_changed')
            reason = None
            if clock['sample_ended'] <= wait['space_released_at']:
                reason = 'observation_not_after_physical_keyup'
            elif companion and companion['animation_id'] == 10019002:
                reason = 'Guard_release_layer_still_present'
            elif clock['animation_id'] not in GUARD_ROLL_WALK_IDS:
                reason = 'walking_not_observed_yet'
            elif 'space' in held or 'space' in self.backend.held:
                reason = 'Space_not_observed_up'
            elif not (set(held) & {'w','a','s','d'}):
                reason = 'walking_direction_not_held'
            if reason:
                if wait['ready'] is not None:
                    return self._cancel_guard_roll_walk('queued_walk_proof_invalidated:'+reason)
                return dict(request_id=wait['request_id'], status='waiting', reason=reason)
            physical = set(self.backend.held) & {'w','a','s','d','guard','space'}
            if physical != set(held) & {'w','a','s','d','guard','space'}:
                return self._cancel_guard_roll_walk('physical_state_differs_from_walk_observation')
            if wait['ready'] is not None:
                return dict(request_id=wait['request_id'], status='ready_queued')
            wait['ready'] = dict(sequence=sequence, sampled_at=now, clock=clock,
                                 companion=deepcopy(companion), held=sorted(physical))
            self._schedule(self.clock(), 'guard_roll_walk_press', 'space', wait['request_id'])
            self._emit('guard_roll_walk_ready', request_id=wait['request_id'],
                       version=wait['source']['version'], proof=deepcopy(wait['ready']))
            return dict(request_id=wait['request_id'], status='ready_queued')

    def _hold_tactic(self, key: str, request_id: str) -> None:
        self._cancel_key_schedule(key, request_id, "persistent_hold")
        already_held = key in self.backend.held
        if not already_held:
            self._key("press", key, request_id)
        self._held_tactics[key] = request_id
        self._emit("tactic_hold", request_id=request_id, key=key,
                   already_held=already_held, held_after=sorted(self.backend.held))

    def observe_guard_reset_source(self, row: dict, *, control_available: bool, consume_result: bool=True) -> dict | None:
        """Feed a real observation and return one queued result; never invent a Light."""
        with self._policy_access():
            return self._guard_reset_execution.observe(row,control_available,consume_result=consume_result)

    def drain_guard_reset_results(self, *, observed_at: float) -> list[dict]:
        """Deliver execution facts already known by this policy observation.

        The execution observer never consumes this queue and never advances the
        policy clock. Later facts remain queued for the next ordinary frame.
        """
        if not math.isfinite(observed_at):raise ValueError('invalid execution result cutoff')
        with self._policy_access():
            queue=self._guard_reset_execution.results
            result=[]
            while queue and queue[0]['monotonic']<=observed_at:
                result.append(queue.popleft())
            return result

    def observe_stop_light_observation(self, row: dict, *, control_available: bool) -> dict | None:
        """Supply a real policy or fast observation without consuming results."""
        with self._policy_access():
            return self._stop_light_execution.observe(row, control_available)

    def drain_stop_light_results(self, *, observed_at: float) -> list[dict]:
        if not math.isfinite(observed_at):
            raise ValueError('invalid execution result cutoff')
        with self._policy_access():
            queue, result = self._stop_light_execution.results, []
            while queue and queue[0]['monotonic'] <= observed_at:
                result.append(queue.popleft())
            return result

    def _release_tactic(self, key: str, request_id: str, *, reason: str = "explicit_release") -> None:
        self._cancel_key_schedule(key, request_id, reason)
        previous = self._held_tactics.pop(key, None)
        self._key("release", key, request_id)
        self._emit("tactic_release", request_id=request_id, key=key, reason=reason,
                   previous_hold_request_id=previous, held_after=sorted(self.backend.held))

    def _can_schedule_mouse_cleanup(self, key: str) -> bool:
        """Under _state_lock, only detach a stand-alone physical mouse release."""
        return (self.observe_mouse_dispatch and self._frozen_policy_thread is threading.current_thread()
                and self._thread is not None and self._thread.is_alive()
                and self._enabled and not self._closing.is_set() and not self._halt.is_set()
                and key in ("guard", "light") and key in self.backend.held
                and not (self._pending.keys() - {key})
                and self._guard_roll_walk is None and self._guard_reset_execution.wait is None
                and self._stop_light_execution.wait is None and self._stop_light_execution.commitment is None
                and not (self._two_hand_left_request_id or self._two_hand_right_request_id
                         or self._blue_flask_request_id))

    def _schedule_mouse_cleanup(self, key, request_id, reason, *, interrupt=None):
        # Previous pulses have already been retired under _state_lock. A due
        # release runs ahead of subsequent policy requests on the one scheduler.
        self._mouse_cleanup = dict(key=key, request_id=request_id, reason=reason,
                                   owner=self._held_tactics.get(key), interrupt=deepcopy(interrupt))
        self._pending[key] = request_id
        self._schedule(self.clock(), "mouse_cleanup", key, request_id)
        self._emit("tactic_release_queued", request_id=request_id, key=key, reason=reason,
                   previous_hold_request_id=self._held_tactics.get(key), held=sorted(self.backend.held))

    def _dispatch_mouse_cleanup(self, key, request_id):
        cleanup = self._mouse_cleanup
        if (cleanup is None or cleanup["key"] != key or cleanup["request_id"] != request_id
                or self._held_tactics.get(key) != cleanup["owner"]):
            raise RuntimeError("mouse_cleanup_owner_mismatch")
        self._key("release", key, request_id)
        if key in self.backend.held:
            raise RuntimeError("mouse_cleanup_key_still_held")
        self._pending.pop(key)
        self._held_tactics.pop(key, None)
        self._mouse_cleanup = None
        self._emit("tactic_release", request_id=request_id, key=key, reason=cleanup["reason"],
                   previous_hold_request_id=cleanup["owner"], held_after=sorted(self.backend.held))
        if cleanup["interrupt"] is not None:
            self._emit("hurt_tactics_released", **cleanup["interrupt"], retired_keys=[key],
                       completed_at=self.clock(), input_after=self.snapshot())

    def release_owned_guard(self, guard_owner: str, *, request_id: str) -> dict:
        """Finish a reset option after its Roll; never retire a newer owner."""
        with self._state_lock:
            if not self._enabled or self._held_tactics.get('guard')!=guard_owner:
                return dict(released=False,reason='stopped_or_different_Guard_owner')
            if self._can_schedule_mouse_cleanup("guard"):
                if self._mouse_cleanup is None:
                    self._schedule_mouse_cleanup("guard", request_id, "reset_option_Roll_completed_or_timed_out")
                return dict(released=False, release_pending=True, request_id=self._mouse_cleanup["request_id"],
                            held_after=sorted(self.backend.held))
            self._release_tactic('guard',request_id,reason='reset_option_Roll_completed_or_timed_out')
            return dict(released=True,held_after=sorted(self.backend.held))

    def interrupt_tactics(self, request_id: str, *, observed_at: float) -> dict:
        """Atomically retire old tactics after a caller-proved new hurt edge.

        This is environment input cleanup, never a policy action or a changed
        sampled label. Held movement and ordinary Sprint survive. A scheduled
        Roll/charge-evade pulse is tactical and must not re-press Space later.
        The epoch also rejects a queue item popped just before this lock.
        """
        if (not isinstance(request_id, str) or not request_id
                or not math.isfinite(observed_at)):
            raise ValueError('hurt cleanup requires an identity and finite observation time')
        with self._state_lock:
            before = self.snapshot()
            if not before['enabled']:
                return dict(applied=False, reason='stop_or_maintenance_has_priority',
                            observed_at=observed_at, input_after=before)
            try:
                with self._cv:
                    self._tactic_epoch += 1
                    queued = [queued[0].request_id for queued in self._queue]
                    self._queue.clear()
                    self._cv.notify_all()
                keys = {'light', 'heavy', 'skill', 'guard', 'jump', 'crouch'}
                if 'space' in self._pending:
                    keys.add('space')
                if self._two_hand_left_request_id or self._two_hand_right_request_id or self._blue_flask_request_id:
                    keys.add('e')
                    keys.add('item4')
                affected = sorted(key for key in keys if key in self.backend.held
                                  or key in self._pending or key in self._held_tactics)
                defer = len(affected) == 1 and self._can_schedule_mouse_cleanup(affected[0])
                for key in sorted(keys):
                    if key in affected and not defer:
                        self._release_tactic(key, request_id, reason='observed_hurt_interrupt')
                    else:
                        self._cancel_key_schedule(key, request_id, 'observed_hurt_interrupt')
                if 'space' in keys:
                    self._space_pulse_kind = None
                self._two_hand_left_request_id = self._two_hand_right_request_id = None
                self._blue_flask_request_id = None
                if defer:
                    # Retire queued/popped actions and delayed re-presses now.
                    # Report actual held keys until the scheduler acknowledges
                    # the release. Never emit a completed cleanup on admission.
                    info = dict(applied=True, reason="observed_hurt_interrupt",
                                observed_at=observed_at, request_id=request_id, input_before=before,
                                cancelled_queued_request_ids=queued, tactic_epoch=self._tactic_epoch,
                                preserved_movement_keys=sorted(set(before["held"]) & {"w","a","s","d","space"}))
                    self._schedule_mouse_cleanup(affected[0], request_id, info["reason"], interrupt=info)
                    return dict(info, completed_at=None, input_after=self.snapshot(), retired_keys=[],
                                release_pending=True)
                after = self.snapshot()
                proof = dict(applied=True, reason='observed_hurt_interrupt',
                    observed_at=observed_at, completed_at=self.clock(), request_id=request_id,
                    input_before=before, input_after=after, retired_keys=affected,
                    cancelled_queued_request_ids=queued, tactic_epoch=self._tactic_epoch,
                    preserved_movement_keys=sorted(set(after['held']) & {'w','a','s','d','space'}))
                self._emit('hurt_tactics_released', **proof)
                return proof
            except BaseException:
                self._fail_closed('hurt_tactic_release_failed')
                raise

    def _script_pulse(self, request: ScriptKeyRequest) -> None:
        """Use the policy pulse's pending map, with a bounded own duration."""
        key, request_id = request.key, request.request_id
        if key in self._pending:
            self._emit("script_key_not_resubmitted", request_id=request_id,
                       pending_request_id=self._pending[key], key=key)
            return
        self._pending[key] = request_id
        duration = request.effective_duration_s(self.tap_s)
        self._held_tactics.pop(key, None)
        if key in self.backend.held:
            self._key("release", key, request_id)
            if self.retap_gap_s > 0:
                self._schedule(self.clock() + self.retap_gap_s, "press", key, request_id,
                               release_after_s=duration)
                return
        self._key("press", key, request_id)
        self._schedule(self.clock() + duration, "release", key, request_id)

    def _two_hand_left(self, request: ScriptKeyRequest) -> None:
        """Schedule E -> light tap -> E release on this one owned scheduler."""
        request_id = request.request_id
        if self._two_hand_left_request_id != request_id:
            raise RuntimeError("two_hand_left exclusive ownership mismatch")
        if any(key in self._pending or key in self.backend.held for key in ("e", "light")):
            self._two_hand_left_request_id = None
            self._emit("two_hand_left_conflict", request_id=request_id, held=sorted(self.backend.held),
                       pending=dict(self._pending))
            return
        self._pending["e"] = request_id
        self._pending["light"] = request_id
        self._key("press", "e", request_id)
        self._schedule(self.clock() + request.effective_lead_s(), "press", "light", request_id,
                       release_after_s=self.tap_s)
        self._emit("two_hand_left_dispatched", request_id=request_id, lead_s=request.effective_lead_s(),
                   light_tap_s=self.tap_s, held_after=sorted(self.backend.held), pending=dict(self._pending))

    def _two_hand_right(self, request: ScriptKeyRequest) -> None:
        """Schedule physical E -> right mouse button tap -> E release."""
        request_id = request.request_id
        if self._two_hand_right_request_id != request_id:
            raise RuntimeError("two_hand_right exclusive ownership mismatch")
        if any(key in self._pending or key in self.backend.held for key in ("e", "guard")):
            self._two_hand_right_request_id = None
            self._emit("two_hand_right_conflict", request_id=request_id, held=sorted(self.backend.held),
                       pending=dict(self._pending))
            return
        self._pending["e"] = request_id
        self._pending["guard"] = request_id
        self._key("press", "e", request_id)
        self._schedule(self.clock() + request.effective_lead_s(), "press", "guard", request_id,
                       release_after_s=self.tap_s)
        self._emit("two_hand_right_dispatched", request_id=request_id, lead_s=request.effective_lead_s(),
                   physical_trigger="mouse_right", trigger_logical_key="guard", tap_s=self.tap_s,
                   held_after=sorted(self.backend.held), pending=dict(self._pending))

    def cancel_blue_flask(self, request_id: str, *, reason: str) -> None:
        """Retire only this interrupted item chord; never synthesize a retry."""
        with self._state_lock:
            if self._blue_flask_request_id != request_id:return
            with self._cv:
                self._queue=deque(item for item in self._queue
                                  if item[0].request_id != request_id)
            for key in ('item4','e'):
                self._release_tactic(key,request_id,reason=reason)
            self._blue_flask_request_id=None
            self._emit('blue_flask_cancelled',request_id=request_id,reason=reason,
                       held_after=sorted(self.backend.held),pending=dict(self._pending))

    def _blue_flask(self, request: ActionRequest) -> None:
        request_id = request.request_id
        if self._blue_flask_request_id != request_id:
            raise RuntimeError('blue flask chord ownership mismatch')
        # E plus a mouse input would change weapon grip. Retire both held and
        # scheduled tactical keys before E; all events retain this action ID.
        for key in ('light','heavy','skill','guard','jump','crouch','e','item4'):
            self._release_tactic(key, request_id, reason='blue_flask_chord_arbitration')
        self._pending['e'] = self._pending['item4'] = request_id
        self._key('press', 'e', request_id)
        self._schedule(self.clock()+.010, 'press', 'item4', request_id)
        self._emit('blue_flask_dispatched', request_id=request_id, lead_s=.010,
                   tap_s=self.tap_s, animation_confirmation='required_upstream')

    def _return_light_tick(self, request_id):
        # The game can still report Run on the first frame after WASD-up.
        # Preserve the new direction and one sampled Light, never retry a pulse.
        from .stop_light_execution import (MAX_PROOF_AGE_S, MAX_STOP_PREFIX_S,
            STOP_RECHECK_S, NEUTRAL_STOP_S, TRANSITION_LIGHT_CANCEL_S)
        saved=self._return_light
        if saved is None or saved[0]!=request_id or self._pending.get("light")!=request_id:
            return
        _,started,epoch,actor,heading=saved
        now=self.clock()
        proof=self._stop_light_execution.latest or {}
        reason=None
        if (self._halt.is_set() or epoch!=self._tactic_epoch or
                self.backend.held!=heading or set(self._pending)!={"light"}):
            reason="changed_controls"
        elif now-started>=MAX_STOP_PREFIX_S:
            reason="expired"
        elif (proof.get("kind")!="allowed" or proof.get("actor_id")!=actor
                or proof.get("hurt_tail") or not 0<=now-proof["oldest_slot_at"]<=MAX_PROOF_AGE_S):
            reason="invalid_or_stale"
        if reason:
            self._return_light=None
            self._pending.pop("light",None)
            self._emit("run_return_light_cancelled",request_id=request_id,reason=reason)
            return
        body=proof["body_animation_id"]
        phase=proof["clock"]["elapsed_s"]
        if (proof["sampled_at"]-started>=NEUTRAL_STOP_S and
            (body==10020210 or (body in (10026020,10026030)
                              and phase+NEUTRAL_STOP_S>=TRANSITION_LIGHT_CANCEL_S))):
            self._return_light=None
            self._key("press","light",request_id)
            self._schedule(self.clock()+self.tap_s,"release","light",request_id)
            self._emit("run_return_light_fired",request_id=request_id,body=body)
        else:
            self._schedule(now+STOP_RECHECK_S,"return_light","light",request_id)

    def _apply(self, request: ActionRequest, queued_at: float, tactic_epoch: int) -> None:
        with self._state_lock:
            if not self._enabled or self._halt.is_set():
                return
            if tactic_epoch != self._tactic_epoch:
                if (self._stop_light_execution.commitment is not None
                        and self._stop_light_execution.commitment['request_id'] == request.request_id):
                    self._stop_light_execution.cancel('queued_action_cancelled_by_hurt')
                self._emit('queued_action_cancelled_by_hurt', request_id=request.request_id,
                           queued_tactic_epoch=tactic_epoch, current_tactic_epoch=self._tactic_epoch,
                           sampled_action_unchanged=asdict(request))
                return
            if self.clock() - queued_at > self.max_queue_age_s:
                self._fail_closed("stale_input_queue")
                return
            self._stop_light_execution.before_action(request)
            if request.stop_light_source is not None:
                self._stop_light_execution.begin(request, tactic_epoch)
                self._emit('action_dispatched', request_id=request.request_id,
                    queue_delay_s=self.clock()-queued_at, held_after=sorted(self.backend.held),
                    pending=dict(self._pending), stop_light_deferred=True)
                return
            if request.guard_reset_light_source is not None:
                self._guard_reset_execution.begin(request,tactic_epoch)
                self._emit('action_dispatched',request_id=request.request_id,
                    queue_delay_s=self.clock()-queued_at,held_after=sorted(self.backend.held),
                    pending=dict(self._pending),guard_reset_light_deferred=True)
                return
            self._guard_reset_execution.before_action(request)
            wait = self._guard_roll_walk
            if (wait is not None and wait['source']['version'] == GUARD_ROLL_WALK_VERSION_V2
                    and request.direction != wait['original_direction']):
                self._cancel_guard_roll_walk('sampled_direction_changed_before_guarded_roll')
            charge_evade = request.tactic == Tactic.CHARGE_EVADE
            space_pulse = request.tactic in SPACE_PULSE_TACTICS
            rolling_pulse = "space" in self._pending
            was_running = space_pulse and not rolling_pulse and "space" in self.backend.held
            guarded_wait = request.guard_roll_walk_source is not None and not rolling_pulse
            already_up_guarded = False
            if guarded_wait:
                source = request.guard_roll_walk_source
                already_up_guarded = (source['version'] == GUARD_ROLL_WALK_VERSION_V2
                    and source['guard_animation_id'] == 10019002 and 'space' not in self.backend.held)
                if ((not was_running and not already_up_guarded) or not request.direction
                        or not set(self.backend.held) & {'w','a','s','d'}
                        or not 0 <= self.clock()-source['sampled_at'] <= GUARD_ROLL_WALK_MAX_AGE_S):
                    self._guard_roll_result('guard_roll_walk_cancelled', status='cancelled', request_id=request.request_id,
                               version=source['version'], reason='initial_source_or_physical_state_changed',
                               sampled_action_unchanged=True, no_roll_animation_claimed=True)
                    return
            # Preserve verified ordering: release run before reversing direction.
            if was_running:
                self._key("release", "space", request.request_id)
                space_released_at = self.clock()
            elif already_up_guarded:
                # No physical release is invented: this is the local instant
                # at which the already-up condition is verified by this owner.
                space_released_at = self.clock()
            target = frozenset(DIRECTIONS[request.direction])
            proof=self._stop_light_execution.latest or {}
            return_light=(request.tactic==Tactic.LIGHT and target and request.sprint==0
                and self.backend.held=={"space"} and not self._pending
                and proof.get("kind")=="allowed" and proof.get("body_animation_id")==10020210
                and not proof.get("hurt_tail") and 0<=self.clock()-proof["sampled_at"]<=.025)
            for key in ("w", "a", "s", "d"):
                if key in self.backend.held and key not in target:
                    self._key("release", key, request.request_id)
            for key in DIRECTIONS[request.direction]:
                if key not in self.backend.held:
                    self._key("press", key, request.request_id)
            if space_pulse or rolling_pulse:
                if request.sprint != 0:
                    self._emit("sprint_arbitrated", request_id=request.request_id,
                               sampled_sprint=SPRINT[request.sprint],
                               result=("replaced_by_charge_evade" if charge_evade or (
                                   rolling_pulse and self._space_pulse_kind == "charge_evade")
                                   else "replaced_by_roll"))
            elif request.sprint == 1 and "space" not in self.backend.held:
                if target:
                    self._key("press", "space", request.request_id)
                else:
                    # Starting Space while stationary is a backstep in the
                    # measured game, not a run request. Preserve the sampled
                    # action/probability and log the mechanical deferral.
                    # Already-held Space and all releases remain untouched.
                    self._emit("sprint_arbitrated", request_id=request.request_id,
                               sampled_sprint=SPRINT[request.sprint], result="deferred_without_direction")
            elif request.sprint == 2:
                self._key("release", "space", request.request_id)
            if request.tactic == Tactic.BLUE_FLASK:
                self._blue_flask(request)
            elif request.tactic:
                if request.tactic in ATTACK_TACTICS and (
                        "guard" in self.backend.held or "guard" in self._pending):
                    # Legality comes from the action-specific animation cancel
                    # gate upstream; this is only physical key arbitration.
                    self._release_tactic("guard", request.request_id, reason="attack_releases_guard")
                key = TACTIC_KEYS[request.tactic]
                if request.tactic in HOLD_TACTICS:
                    self._hold_tactic(key, request.request_id)
                elif request.tactic in RELEASE_TACTICS:
                    self._release_tactic(key, request.request_id)
                else:
                    if charge_evade:
                        self._emit("charge_evade_requested", request_id=request.request_id,
                                   held_charge_keys=sorted(set(self.backend.held) & {"heavy", "skill"}),
                                   released_running_space=bool(was_running),
                                   animation_confirmation="required_upstream",
                                   ordinary_roll_request=False)
                    if space_pulse and not rolling_pulse:
                        self._space_pulse_kind = "charge_evade" if charge_evade else "roll"
                    if guarded_wait:
                        self._begin_guard_roll_walk(request, space_released_at, already_up=already_up_guarded)
                    else:
                        if return_light:
                            self._pending["light"]=request.request_id
                            start=self.clock()
                            self._return_light=(request.request_id,start,tactic_epoch,
                                                proof["actor_id"],frozenset(self.backend.held))
                            self._schedule(start+.010,"return_light","light",request.request_id)
                            self._emit("run_return_light_scheduled",request_id=request.request_id)
                        else:
                            self._pulse(key, request.request_id, retap=bool(was_running))
            self._emit("action_dispatched", request_id=request.request_id,
                       queue_delay_s=self.clock() - queued_at,
                       held_after=sorted(self.backend.held), pending=dict(self._pending))

    def _apply_script_key(self, request: ScriptKeyRequest, queued_at: float, tactic_epoch: int) -> None:
        with self._state_lock:
            if not self._enabled or self._halt.is_set():
                return
            if tactic_epoch != self._tactic_epoch:
                self._emit('queued_script_cancelled_by_hurt', request_id=request.request_id,
                           queued_tactic_epoch=tactic_epoch, current_tactic_epoch=self._tactic_epoch)
                return
            if self.clock() - queued_at > self.max_queue_age_s:
                self._fail_closed("stale_input_queue")
                return
            self._stop_light_execution.cancel('script_key_conflict')
            if request.key == TWO_HAND_LEFT:
                self._two_hand_left(request)
                return
            if request.key == TWO_HAND_RIGHT:
                self._two_hand_right(request)
                return
            self._script_pulse(request)
            self._emit("script_key_dispatched", request_id=request.request_id, key=request.key,
                       duration_s=request.effective_duration_s(self.tap_s),
                       queue_delay_s=self.clock() - queued_at,
                       held_after=sorted(self.backend.held), pending=dict(self._pending))

    def _run(self) -> None:
        try:
            while not self._halt.is_set():
                scheduled = None
                request = None
                precise_wait = None
                release = None
                with self._cv:
                    now = self.clock()
                    if self._drain_work is not None:
                        release, self._drain_work = self._drain_work, None
                    elif self._scheduled and self._scheduled[0][0] <= now:
                        scheduled = heapq.heappop(self._scheduled)
                    elif self._queue:
                        request = self._queue.popleft()
                    else:
                        if self._scheduled:
                            # Windows Condition timed waits measured about15ms
                            # for a3ms deadline on this host (090). Sleep uses
                            # Python's high-resolution wait; never hold the CV
                            # or input lock, and recheck input/stop within1ms.
                            precise_wait = min(.001,max(0.,self._scheduled[0][0]-now))
                        else:
                            self._cv.wait(.025)
                            continue
                if release is not None:
                    self._dispatch_drain_release(*release)
                    continue
                if precise_wait is not None:
                    time.sleep(precise_wait)
                    continue
                if request is not None:
                    queued_request, queued_at, tactic_epoch = request
                    if isinstance(queued_request, ActionRequest):
                        self._apply(queued_request, queued_at, tactic_epoch)
                    else:
                        self._apply_script_key(queued_request, queued_at, tactic_epoch)
                elif scheduled is not None:
                    planned, _, operation, key, request_id, release_after_s = scheduled
                    with self._state_lock:
                        if self._pending.get(key) != request_id or not self._enabled:
                            continue
                        if operation=="return_light":
                            self._return_light_tick(request_id)
                            continue
                        if operation.startswith('stop_light_'):
                            self._stop_light_execution.scheduled(operation, request_id)
                            continue
                        if operation.startswith('guard_reset_'):
                            self._guard_reset_execution.scheduled(operation,request_id)
                            continue
                        if operation == 'guard_roll_walk_timeout':
                            if self._guard_roll_walk is not None:
                                self._cancel_guard_roll_walk('observed_walk_deadline_expired')
                            continue
                        if operation == 'guard_roll_walk_press':
                            wait = self._guard_roll_walk
                            if wait is None or wait['request_id'] != request_id:
                                continue
                            ready = wait['ready']
                            valid_lease, lease_reason = self._lease_ok()
                            if not valid_lease:
                                self._fail_closed(f'control_lease_invalid:{lease_reason}')
                                continue
                            if (wait['tactic_epoch'] != self._tactic_epoch or ready is None
                                    or self.clock() >= wait['deadline']
                                    or not 0 <= self.clock()-ready['sampled_at'] <= GUARD_ROLL_WALK_MAX_AGE_S
                                    or sorted(set(self.backend.held) & {'w','a','s','d','guard','space'}) != ready['held']):
                                self._cancel_guard_roll_walk('walk_proof_changed_before_scheduled_pulse')
                                continue
                            self._guard_roll_walk = None
                            self._key('press', 'space', request_id)
                            pulse_s = max(self.tap_s, GUARD_ROLL_WALK_MIN_TAP_S)
                            self._schedule(self.clock()+pulse_s, 'release', 'space', request_id)
                            self._guard_roll_result('guard_roll_walk_pulse_started', status='pulse_started', request_id=request_id,
                                       version=wait['source']['version'], proof=ready,
                                       space_released_at=wait['space_released_at'],
                                       space_reference_kind=wait['space_reference_kind'],
                                       pulse_s=pulse_s,
                                       held_after=sorted(self.backend.held), sampled_action_unchanged=True)
                            continue
                        if self.clock() - planned > self.max_queue_age_s:
                            self._fail_closed("input_pulse_deadline_missed")
                            continue
                        if operation == "mouse_cleanup":
                            self._dispatch_mouse_cleanup(key, request_id)
                            continue
                        self._key(operation, key, request_id)
                        self._emit("pulse_timing", request_id=request_id, key=key,
                                   operation=operation, planned_monotonic=planned,
                                   lateness_s=self.clock() - planned)
                        if operation == "press":
                            self._schedule(self.clock() + (self.tap_s if release_after_s is None else release_after_s),
                                           "release", key, request_id)
                        elif key == 'item4' and self._blue_flask_request_id == request_id:
                            self._pending.pop('item4', None)
                            self._schedule(self.clock(), 'release', 'e', request_id)
                        elif key == 'e' and self._blue_flask_request_id == request_id:
                            self._pending.pop('e', None)
                            self._blue_flask_request_id = None
                            self._emit('blue_flask_chord_complete', request_id=request_id,
                                       held_after=sorted(self.backend.held), pending=dict(self._pending))
                        elif key == "light" and self._two_hand_left_request_id == request_id:
                            self._pending.pop("light", None)
                            self._schedule(self.clock(), "release", "e", request_id)
                        elif key == "e" and self._two_hand_left_request_id == request_id:
                            self._pending.pop("e", None)
                            self._two_hand_left_request_id = None
                            self._emit("two_hand_left_complete", request_id=request_id,
                                       held_after=sorted(self.backend.held), pending=dict(self._pending))
                        elif key == "guard" and self._two_hand_right_request_id == request_id:
                            self._pending.pop("guard", None)
                            self._schedule(self.clock(), "release", "e", request_id)
                        elif key == "e" and self._two_hand_right_request_id == request_id:
                            self._pending.pop("e", None)
                            self._two_hand_right_request_id = None
                            self._emit("two_hand_right_complete", request_id=request_id,
                                       physical_trigger="mouse_right", trigger_logical_key="guard",
                                       held_after=sorted(self.backend.held), pending=dict(self._pending))
                        else:
                            self._pending.pop(key, None)
                            if key == "space":
                                self._space_pulse_kind = None
        except BaseException as exc:
            self._fail_closed(f"input_scheduler_error:{type(exc).__name__}:{exc}")

    def _watch(self) -> None:
        while not self._halt.wait(min(0.025, self.heartbeat_timeout_s / 4)):
            with self._cv:
                age = self.clock() - self._last_heartbeat
                release_deadline = self._drain_deadline
            if release_deadline is not None and self.clock() >= release_deadline:
                self._fail_closed("death_release_timeout")
                return
            if age >= self.heartbeat_timeout_s:
                self._fail_closed("input_heartbeat_expired")
                return
            try:
                valid, reason = self._lease_ok()
            except BaseException as exc:
                valid, reason = False, f"lease_read_error:{type(exc).__name__}"
            if not valid:
                self._fail_closed(f"control_lease_invalid:{reason}")
                return

    def _fail_closed(self, reason: str) -> None:
        # A watchdog/stop request might be waiting for an OS call to return.
        # Close admission before waiting for the writer to release the keys.
        self._closing.set()
        with self._state_lock:
            if self._halt.is_set():
                return
            self.fault_reason = reason
            self._enabled = False
            self._halt.set()
            self._guard_reset_execution.cancel(reason)
            self._stop_light_execution.cancel(reason)
            self._cancel_guard_roll_walk(reason)
            with self._cv:
                self._queue.clear()
                self._scheduled.clear()
                self._drain_work = self._drain_release = self._drain_deadline = None
                self._cv.notify_all()
            self._pending.clear()
            self._mouse_cleanup = None
            self._space_pulse_kind = None
            self._held_tactics.clear()
            self._two_hand_left_request_id = None
            self._two_hand_right_request_id = None
            self._blue_flask_request_id = None
            errors: list[str] = []
            if not self._lock_acquired:
                self._emit("input_stopped_without_ownership", reason=reason)
                return
            try:
                self.backend.disable()
            except BaseException as exc:
                errors.append(f"disable:{type(exc).__name__}:{exc}")
                try:
                    self.backend.release_all()
                except BaseException as release_exc:
                    errors.append(f"release:{type(release_exc).__name__}:{release_exc}")
            if self.emergency_release is not None:
                try:
                    self.emergency_release()
                except BaseException as exc:
                    errors.append(f"emergency_release:{type(exc).__name__}:{exc}")
            self._emit("input_stopped", reason=reason, held_after=sorted(self.backend.held), errors=errors)

    def _revoke_policy(self, reason: str) -> None:
        """Caller holds _state_lock. Revoke before the first physical release."""
        self._enabled = False
        self._guard_reset_execution.cancel(reason)
        self._stop_light_execution.cancel(reason)
        self._cancel_guard_roll_walk(reason)
        with self._cv:
            self._queue.clear()
            self._scheduled.clear()
        self._pending.clear()
        self._mouse_cleanup = None
        self._space_pulse_kind = None
        self._held_tactics.clear()
        self._two_hand_left_request_id = None
        self._two_hand_right_request_id = None
        self._blue_flask_request_id = None

    def pause_policy(self, reason: str = "maintenance") -> None:
        """Caller may now hand off to maintenance; continue sampling/heartbeat."""
        with self._state_lock:
            if self._halt.is_set() or not self._started or self._drain_deadline is not None:
                raise RuntimeError("faulted or releasing runtime cannot transfer control")
            self._revoke_policy(reason)
            self.backend.disable()
            self._emit("policy_paused", reason=reason, held_after=sorted(self.backend.held))

    def begin_drain_release(self, reason, disable_maintenance, finish):
        """Revoke synchronously; the sole scheduler performs both full sweeps."""
        with self._state_lock:
            if (not self.observe_mouse_dispatch or self._frozen_policy_thread is not threading.current_thread()
                    or self._thread is None or not self._thread.is_alive() or not self._lock_acquired
                    or not self._enabled or self._closing.is_set() or self._halt.is_set() or self.fault_reason
                    or self._drain_deadline is not None):
                return False
            held = sorted(self.backend.held)
            # Existing Guard/Light cancellation can itself require a physical
            # release. Do not split that operation across owners.
            if self._guard_reset_execution.wait is not None and 'light' in held:
                return False
            self._revoke_policy(reason)
            with self._cv:
                self._drain_release = dict(reason=reason, started_at=self.clock(),
                                           stage='policy', last_confirmed_held=held)
                self._drain_deadline = self._drain_release['started_at'] + self.heartbeat_timeout_s
                self._emit('death_release_requested', **self._drain_release)
                self._drain_work = (reason, disable_maintenance, finish)
                self._cv.notify_all()
            return True

    def _dispatch_drain_release(self, reason, disable_maintenance, finish):
        # Neither runtime lock spans an OS release. F10 remains an independent
        # emergency path. Both physical backends serialize their own sweeps.
        self.backend.disable()
        with self._state_lock:
            if self._halt.is_set() or self._closing.is_set():
                return
            held = sorted(self.backend.held)
            self._emit("policy_paused", reason=reason, held_after=held)
            if held:
                raise RuntimeError('death_release_policy_still_held')
            self._drain_release = dict(self._drain_release, stage='maintenance', last_confirmed_held=[])
        disable_maintenance()
        with self._state_lock:
            if self._halt.is_set() or self._closing.is_set():
                return
            self._drain_release = None
        finish()

    def confirm_drain_release(self, seq):
        """A clean hardware receipt must be consumed before any new owner."""
        with self._state_lock:
            if (self._drain_deadline is None or self.clock() >= self._drain_deadline
                    or seq is None or self.paused_release_seq() != seq):
                raise RuntimeError('death_release_receipt_invalid')
            with self._cv:
                self._drain_deadline = None

    def maintenance_call(self, callback):
        """Serialize a short permission handoff against watchdog release.

        Never wrap a whole reset/lock loop: this guard is only for enabling
        the gated maintenance executor or checking paused ownership. Never run
        Windows focus operations here: they can block observation and release.
        """
        with self._state_lock:
            if self._halt.is_set() or not self._started or self._enabled or self._drain_deadline is not None:
                raise RuntimeError("maintenance requires a live paused input owner")
            return callback()

    def _paused_and_clear(self) -> bool:
        """Caller holds _state_lock. Follow the normal state -> queue lock order."""
        with self._cv:
            busy = bool(self._queue or self._scheduled or self._mouse_dispatch_view is not None)
        return not (self._enabled or busy or self._drain_release is not None
                    or self._pending or self.backend.held or self._held_tactics
                    or self._space_pulse_kind or self._guard_roll_walk is not None
                    or self._two_hand_left_request_id or self._two_hand_right_request_id
                    or self._blue_flask_request_id or self._mouse_cleanup is not None
                    or self._guard_reset_execution.wait is not None
                    or self._stop_light_execution.wait is not None
                    or self._stop_light_execution.commitment is not None or self.fault_reason)

    def paused_release_seq(self) -> int | None:
        """Identify an unchanged, live pause without enabling or emitting inputs."""
        with self._state_lock:
            if (not self._started or not self._lock_acquired or self._closing.is_set()
                    or self._halt.is_set() or not self._paused_and_clear()
                    or getattr(self.backend, 'enabled', None) is not False
                    or self.clock() - self._last_heartbeat >= self.heartbeat_timeout_s
                    or not self._lease_ok()[0]):
                return None
            with self._cv:
                return self._event_seq

    def resume_policy(self, *, verified_arm=False) -> None:
        with self._state_lock:
            if (self._closing.is_set() or self._halt.is_set() or self.fault_reason or not self._started
                    or self._drain_deadline is not None):
                raise RuntimeError("faulted or unstarted runtime cannot resume")
            valid, reason = self._lease_ok()
            if not valid:
                self._fail_closed(f"control_lease_invalid:{reason}")
                raise RuntimeError("invalid lease")
            if verified_arm:
                # Same paused runtime, while the handoff lock is held. Never
                # mask a new command, pending pulse, guard, failure or halt.
                if not self._paused_and_clear():
                    raise RuntimeError('control_changed_before_quiet_arm')
            else:
                self.backend.release_all()
            self.backend.enable()
            self._frozen_policy_thread = (threading.current_thread()
                                          if self.observe_mouse_dispatch else None)
            self.heartbeat()
            self._enabled = True
            self._emit("policy_resumed", verified_arm=verified_arm,
                       observe_mouse_dispatch=self.observe_mouse_dispatch)

    def try_execution_pending(self) -> bool | None:
        """Check for optional between-tick reads without waiting on a key dispatch.

        None means the input owner is updating its state. Only the auxiliary
        reader may skip that poll. The primary read must always be recorded.
        """
        if not self._state_lock.acquire(blocking=False):
            return None
        try:
            return bool(self._enabled and not self._halt.is_set() and not self.fault_reason
                        and (self._guard_reset_execution.wait is not None
                             or self._stop_light_execution.wait is not None
                             or (self._return_light is not None and
                                 self._pending.get("light")==self._return_light[0])))
        finally:
            self._state_lock.release()

    @staticmethod
    def _policy_can_share_dispatch(view: dict) -> bool:
        """Only an acknowledged stop-Light followed by its own key-up is passive."""
        if any(view[name] is not None for name in (
                "guard_roll_walk", "guard_reset_light", "stop_light_pending")):
            return False
        commitment = view["stop_light_commitment"]
        if commitment is None:
            return True
        call = view["dispatch_in_flight"]
        # During press the wait is already gone but the commitment is still
        # waiting. Never let the observer retire it before the writer commits.
        return (commitment.get("stage") == "fired" and commitment.get("light_pressed") is True
                and call["key"] == "light" and call["operation"] == "release"
                and commitment.get("request_id") == call["request_id"]
                and view["pending"] == {"light": call["request_id"]} and "light" in view["held"])

    @contextmanager
    def _policy_access(self, *, primary=False):
        """Read on the sampler, or advance a backend-free observer on the policy thread.

        A writer owns _state_lock across the OS call. It publishes the
        pre-call state and must reacquire _cv before any more state changes.
        While it is outside _cv, the main policy thread can update observation
        history, drain existing receipts and queue a normal command. It cannot
        operate on active multi-part key sequences or touch the backend.
        """
        if not self.observe_mouse_dispatch or (
                not primary and self._frozen_policy_thread is not threading.current_thread()):
            with self._state_lock:
                yield None
            return
        began = time.perf_counter()
        while not self._state_lock.acquire(blocking=False):
            with self._cv:
                view = self._mouse_dispatch_view
                if self._closing.is_set() or self._halt.is_set() or self.fault_reason:
                    break
                if view is not None:
                    if not primary and not self._policy_can_share_dispatch(view):
                        break
                    try:
                        yield view
                    finally:
                        # A real animation, timeout or sampled Roll can end a
                        # fired commitment during key-up. Publish that fact
                        # under _cv without touching the backend or taking the
                        # writer lock. Held/pending still await its actual reply.
                        if not primary and self._stop_light_execution.commitment is None:
                            view["stop_light_commitment"] = None
                    return
            if time.perf_counter() - began > .003:
                break
            # A request can acquire the writer lock just before publishing
            # its view. Yield to that writer without holding the condition.
            time.sleep(.0002)
        else:
            try:
                yield None
            finally:
                self._state_lock.release()
            return
        with self._state_lock:
            yield None

    def combat_input_snapshot(self) -> dict:
        """The primary sampler can see the last confirmed holds and a pending call."""
        began = time.perf_counter()
        with self._policy_access(primary=True) as view:
            observed = time.perf_counter()
            state = deepcopy(view) if view is not None else self.snapshot()
        timing = dict(started_at=began, lock_acquired_at=None if view is not None else observed,
                      completed_at=time.perf_counter(), lock_wait_s=observed-began)
        if view is not None:
            timing["in_flight_observed_at"] = observed
        state["snapshot_timing"] = timing
        return state

    def snapshot(self, *, include_timing=False) -> dict:
        began=time.perf_counter() if include_timing else None
        with (self._state_lock if include_timing else self._policy_access()) as view:
            if not include_timing and view is not None:
                return deepcopy(view)
            acquired=time.perf_counter() if include_timing else None
            release = self._drain_release
            held = sorted(self.backend.held) if release is None else list(release['last_confirmed_held'])
            result={"enabled": self._enabled and not self._halt.is_set(),
                    "fault_reason": self.fault_reason, "held": held,
                    "pending": dict(self._pending), "held_tactics": dict(self._held_tactics),
                    "guard_roll_walk": deepcopy(self._guard_roll_walk),
                    "guard_reset_light": deepcopy(self._guard_reset_execution.wait),
                    "stop_light_pending": deepcopy(self._stop_light_execution.wait),
                    "stop_light_commitment": deepcopy(self._stop_light_execution.commitment),
                    "tactic_schema": self.tactic_schema, "tactic_count": self.tactic_count}
            if release is not None:
                result['release_in_flight'] = deepcopy(release)
                result['held_observed'] = release['stage'] == 'maintenance'
            if self._mouse_cleanup is not None:
                result["pending_release"] = {self._mouse_cleanup["key"]: self._mouse_cleanup["request_id"]}
            if include_timing:
                result['snapshot_timing']=dict(started_at=began,lock_acquired_at=acquired,
                    completed_at=time.perf_counter(),lock_wait_s=acquired-began)
            return result

    def request_stop(self, reason: str = "requested_stop") -> None:
        """Disable/release now, retaining mutex until maintenance also exits.

        Safe to call from a worker thread. The acquiring thread must join any
        external maintenance workers before calling close() to release mutex.
        """
        self._fail_closed(reason)

    def close(self, reason: str = "requested_stop") -> None:
        self._fail_closed(reason)
        for thread in (self._thread, self._watchdog):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        if any(t is not None and t.is_alive() for t in (self._thread, self._watchdog)):
            raise RuntimeError("input thread did not stop; retaining exclusive control mutex")
        if self._lock_acquired:
            self.exclusive_lock.close()
            self._lock_acquired = False

    def stop(self, reason: str = "requested_stop") -> None:
        self.close(reason)
