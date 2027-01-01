"""V2223 for a *separate* local actor. No game reader, hotkeys or OS input.

The host supplies trustworthy agent-perspective observations and an isolated
second-actor sink. A callback reports a logical edge at the scheduler, never
proof that the game consumed it or that an animation occurred.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import secrets
import threading
import time
import uuid

from .duel_assist import PERIOD, Stopped, check_spacing, load_agent
from .frozen_model_opponent import LifecycleObservation
from .input_runtime import InputRuntime


MAX_AGE = .075
ISOLATED_MAP_PAIR = "isolated_map_pair"
EdgeSink = Callable[[str, bool, float], None]


class VirtualDuelError(RuntimeError):
    """End this duel. In particular, do not silently retry a failed sink."""


class _VirtualLock:
    """Only serialize this virtual actor. Never acquire the desktop mutex."""

    def __init__(self):
        self._lock = threading.Lock()

    def acquire(self):
        if not self._lock.acquire(blocking=False):
            raise VirtualDuelError("virtual actor already busy")

    def close(self):
        self._lock.release()


class VirtualInputBackend:
    """Deliver only actual logical state changes, including scheduled releases.

    on_edge(key, pressed, at) runs on the input scheduler or releasing thread.
    It must enqueue promptly, never re-enter the duelist, and raise on failure.
    A failed press may already have reached the sink, so it still needs a release.
    """

    def __init__(self, on_edge: EdgeSink, *, can_press=lambda: True):
        if not callable(on_edge):
            raise TypeError("a dedicated second-actor edge sink is required")
        self._sink = on_edge
        self._can_press = can_press
        self._held = set()
        self._enabled = False
        self._lock = threading.RLock()

    @property
    def held(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._held)

    def enable(self):
        with self._lock:
            if self._held:
                raise VirtualDuelError("unreleased virtual keys")
            self._enabled = True

    def disable(self):
        with self._lock:
            self._enabled = False
            self.release_all()

    def press(self, key):
        with self._lock:
            if not self._enabled or not self._can_press():
                raise VirtualDuelError("virtual input disabled")
            if key not in self._held:
                self._held.add(key)
                self._sink(key, True, time.perf_counter())

    def release(self, key):
        with self._lock:
            if key in self._held:
                self._sink(key, False, time.perf_counter())
                self._held.remove(key)

    def release_all(self):
        with self._lock:
            errors = []
            for key in sorted(self._held):
                try:
                    self.release(key)
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise VirtualDuelError("virtual key release not confirmed") from errors[0]


def _pair(slots):
    """Check the two real actors. Never mirror the human's lock onto the bot."""
    if not isinstance(slots, Sequence) or len(slots) != 2:
        raise VirtualDuelError("expected [agent, human]")
    now = time.perf_counter()
    for i, row in enumerate(slots):
        if (not isinstance(row, Mapping) or type(row.get("slot")) is not int or row["slot"] != i
                or type(row.get("local_id")) is not int or not 0 < row["local_id"] < (1 << 64) - 1):
            raise VirtualDuelError("invalid actor identity")
        errors = row.get("read_errors") or {}
        if (row.get("valid") is not True or type(row.get("hp")) is not int
                or type(row.get("max_hp")) is not int or not 0 < row["hp"] <= row["max_hp"]
                or any(k in errors for k in ("hp", "max_hp", "local_id", "character_pointer"))
                or 60502 in (row.get("animation_a"), row.get("animation_b"),
                            row.get("animation_internal_id"))):
            raise VirtualDuelError("invalid or dead actor")
        start, end = row.get("sample_started"), row.get("sample_ended")
        if (not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end))
                or not now - MAX_AGE <= start <= end <= now):
            raise VirtualDuelError("stale or missing actor sample")
    agent, human = slots
    ids = agent["local_id"], human["local_id"]
    if ids[0] == ids[1]:
        raise VirtualDuelError("duplicate actor identity")
    if "target_binding" in agent or "virtual_target_id" in agent:
        # The isolated map reader certifies an exclusive pair, with the host
        # as source slot 0. Keep any observed lock (or lack of one) unchanged.
        if (agent.get("target_binding") != ISOLATED_MAP_PAIR
                or type(agent.get("virtual_target_id")) is not int
                or agent["virtual_target_id"] != ids[1]
                or any(type(s.get("source_slot")) is not int or s["source_slot"] != 1-i
                       for i, s in enumerate(slots))
                or (agent.get("lock_target_observed") is True and agent.get("locked") is True
                    and agent.get("lock_target_handle") != ids[1])):
            raise VirtualDuelError("invalid isolated map binding")
        return ids
    if (agent.get("lock_target_observed") is not True
            or agent.get("locked") is not True or "lock_target_handle" in (agent.get("read_errors") or {})
            or type(agent.get("lock_target_handle")) is not int or agent["lock_target_handle"] != ids[1]):
        raise VirtualDuelError("missing or wrong agent lock")
    return ids


class VirtualDuelist:
    """Construct before sampling. start binds a pair without issuing actions.

    Call observe once per fresh 30 Hz frame, including the first frame. Slots
    use live_io's 0/1 layout and perf_counter timestamps. Always stop on exit,
    even after a scheduler error. stop surfaces asynchronous delivery failures.
    The optional agent is for offline dependency injection, not a game reader.
    """

    def __init__(self, on_edge: EdgeSink, *, agent=None):
        self._keys = VirtualInputBackend(on_edge, can_press=lambda: self._lease()[0])
        self._agent = load_agent() if agent is None else agent
        self._ownership = _VirtualLock()
        self._access = threading.RLock()
        self._cancel = threading.Event()
        self._runtime = None

    @property
    def active(self) -> bool:
        runtime = self._runtime
        return runtime is not None and not self._cancel.is_set() and not runtime.fault_reason

    @property
    def held(self) -> frozenset[str]:
        return self._keys.held

    def _lease(self):
        if self._cancel.is_set():
            return False, "virtual_stop", None
        ok = time.perf_counter() <= self._expires
        return ok, "ok" if ok else "virtual_observation_expired", None

    def start(self, slots, *, seed: int | None = None) -> None:
        with self._access:
            if self._runtime is not None or self.held:
                raise VirtualDuelError("stop the previous virtual session first")
            self._ids = _pair(slots)
            self._binding = slots[0].get("target_binding")
            self._cancel.clear()
            self._expires = min(s["sample_started"] for s in slots) + MAX_AGE
            self._initial = tuple(s["sample_ended"] for s in slots)
            self._previous = None
            self._seq = 0
            self._stats = {}
            runtime = InputRuntime(
                self._keys, exclusive_lock=self._ownership, retap_gap_s=.020, full_tactics=True,
                resource_tactics=bool(self._agent.backend.full_tactic_manager.resource_tactics),
                lease_status=self._lease, heartbeat_timeout_s=MAX_AGE, max_queue_age_s=MAX_AGE)
            self._agent.bind(runtime, lambda record: None)
            self._agent.reset(uuid.uuid4().hex, seed=secrets.randbits(31) if seed is None else seed,
                              identities=self._ids, equipment=None)
            runtime.start()
            self._runtime = runtime

    def observe(self, slots) -> bool:
        """True means submitted to the virtual scheduler, not consumed in game."""
        with self._access:
            if self._runtime is None:
                raise VirtualDuelError("virtual duel not started")
            try:
                return self._observe(slots, self._runtime)
            except BaseException:
                self.stop()
                raise

    def _observe(self, slots, runtime):
        if _pair(slots) != self._ids or slots[0].get("target_binding") != self._binding:
            raise VirtualDuelError("actor changed")
        stamps = tuple(s["sample_ended"] for s in slots)
        if not self._previous and any(t < first for t, first in zip(stamps, self._initial)):
            raise VirtualDuelError("sample predates start")
        if self._previous and any(t <= prev for t, prev in zip(stamps, self._previous)):
            raise VirtualDuelError("repeated actor sample")
        begin, end = min(s["sample_started"] for s in slots), max(stamps)
        try:
            check_spacing(self._agent, slots, end, self._seq, self._stats)
        except Stopped as exc:
            raise VirtualDuelError(str(exc)) from exc
        self._expires = begin + MAX_AGE
        runtime.heartbeat()
        state = runtime.snapshot(include_timing=True)
        if not self.active or not state["enabled"]:
            raise VirtualDuelError(state["fault_reason"] or "virtual runtime disabled")
        state.update(control_owner="policy", maintenance_held=[])
        interval = end - max(self._previous) if self._previous else None
        row = dict(sequence=self._seq, monotonic=begin, read_ended=end, wall_time=time.time(),
                   slots=[dict(s) for s in slots], input=state, mode="opponent", external_gap=False,
                   interval_s=interval, deadline_lateness_s=max(0., (interval or 0) - PERIOD),
                   missed_slots=0)
        runtime.observe_guard_reset_source(row, control_available=True, consume_result=False)
        runtime.observe_stop_light_observation(row, control_available=True)
        self._agent.observe(row, round_id=self._agent.round_id, lifecycle=LifecycleObservation(end))
        intent = self._agent.prepare(now=time.perf_counter(), deterministic=False, blocked=False)
        if intent.get("release_required") or not self._lease()[0] or not self.active:
            raise VirtualDuelError("virtual decision expired or cancelled")
        if intent.get("request"):
            self._agent.submit()
        self._seq += 1
        self._previous = stamps
        runtime.drain_audit()
        return bool(intent.get("request"))

    def stop(self) -> None:
        """Cancel pending edges and synchronously release this actor's held keys."""
        self._cancel.set()
        with self._access:
            runtime = self._runtime
            if runtime is None:
                self._keys.disable()
                return
            runtime.close("virtual_stop")
            self._runtime = None
            if self.held:
                raise VirtualDuelError("virtual key release not confirmed")
            if runtime.fault_reason not in (None, "virtual_stop", "control_lease_invalid:virtual_stop"):
                raise VirtualDuelError(runtime.fault_reason)
