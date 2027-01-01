"""Pure, opt-in Roll -> rear sprint turn -> walk. No attack or key dispatch.

The owner supplies every consecutive local sample and arbitrates preemption
before dispatch. A request is emitted once. On abort, the owner must resume
normal arbitration/cleanup, never infer a Space release from a missing action.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import cos, hypot, radians

from .guarded_roll import WALK_IDS
from .tactic_confirmation import _clock, _finite, _new_instance


ROLL_IDS = frozenset((27110, 27111, 27112, 27113))
RUN_ID = 10020210
REAR_KEYS = {3: frozenset("s"), 6: frozenset("sa"), 7: frozenset("sd")}
ENTRY_MIN_S, ENTRY_MAX_S = .18, .47
MIN_HOLD_S, MAX_HOLD_S = .45, .90
MAX_SAMPLE_S = .075
ACK_S = .075
WALK_DELAY_S, CHOICE_TIMEOUT_S = .09, .25


@dataclass(frozen=True)
class TurnResult:
    status: str
    phase: str
    reason: str
    action: tuple[int, int, int] | None = None


def _angle_cosine(x, z, dx, dz):
    length = hypot(x, z) * hypot(dx, dz)
    if not _finite(length) or length < 1e-6:
        return None
    return (x * dx + z * dz) / length


def _invalid(row, now):
    if (not isinstance(row, Mapping) or row.get("external_gap") or row.get("missed_slots")
            or type(row.get("sequence")) is not int or row["sequence"] < 0
            or not _finite(now) or not _finite(row.get("read_ended"))
            or not 0 <= now - row["read_ended"] <= MAX_SAMPLE_S):
        return "invalid_sample"
    slots = row.get("slots")
    if not isinstance(slots, (tuple, list)) or len(slots) != 2:
        return "invalid_slots"
    for slot in slots:
        if (not isinstance(slot, Mapping) or slot.get("valid") is not True
                or type(slot.get("local_id")) is not int or slot["local_id"] <= 0
                or not _finite(slot.get("hp")) or slot["hp"] <= 0
                or slot.get("death_animation") or slot.get("self_death_animation")
                or not _finite(slot.get("sample_ended"))
                or not 0 <= now - slot["sample_ended"] <= MAX_SAMPLE_S
                or slot["sample_ended"] > row["read_ended"]
                or not all(_finite(slot.get(k)) for k in ("position_x", "position_z"))):
            return "invalid_actor"
    own, foe = slots
    if (own["local_id"] == foe["local_id"] or own.get("locked") is not True
            or own.get("lock_target_observed") is not True
            or own.get("lock_target_handle") != foe["local_id"]):
        return "lost_target"
    if (own.get("animation_speed") != 1. or own.get("animation_clock_companion") is not None
            or own.get("read_errors") or _clock(own, now) is None
            or not _finite(own.get("facing_x")) or not _finite(own.get("facing_z"))
            or hypot(own["facing_x"], own["facing_z"]) < 1e-6):
        return "invalid_motion"
    state = row.get("input")
    if (not isinstance(state, Mapping) or state.get("enabled") is not True
            or state.get("control_owner", "policy") != "policy"
            or any(state.get(k) for k in ("fault_reason", "pending", "held_tactics",
                   "maintenance_held", "guard_roll_walk", "guard_reset_light",
                   "stop_light_pending", "stop_light_commitment"))):
        return "control_conflict"
    held = state.get("held")
    if (not isinstance(held, (tuple, list)) or
            any(k not in ("w", "a", "s", "d", "space") for k in held)
            or {"w", "s"} <= set(held) or {"a", "d"} <= set(held)):
        return "key_conflict"
    return None


class RollTurnSequence:
    """One selected technique. Times are local monotonic seconds.

    For a pre-held sprint the caller must have tracked a new non-pulse hold
    in this same roll, without a gap. No inherited pre-roll sprint is valid.
    A terminal 'choice' signals a free ordinary decision, not a Light request.
    """

    def __init__(self):
        self.phase = "idle"
        self.direction = None

    @property
    def active(self):
        return self.phase in ("rolling", "landing", "braking")

    def abort(self, reason="preempted"):
        previous = self.phase
        self.phase = "aborted"
        return TurnResult("aborted", previous, reason)

    def _observe(self, row, now, control_available):
        if control_available is not True:
            return "no_control"
        reason = _invalid(row, now)
        if reason:
            return reason
        slots = row["slots"]
        ids = tuple(slot["local_id"] for slot in slots)
        stamps = tuple(slot["sample_ended"] for slot in slots)
        if self.active:
            if ids != self._ids:
                return "identity_changed"
            if (row["sequence"] != self._seq + 1 or now <= self._now
                    or not 0 < row["read_ended"] - self._t <= MAX_SAMPLE_S
                    or any(not 0 < t - last <= MAX_SAMPLE_S
                           for t, last in zip(stamps, self._stamps))):
                return "sample_gap"
        self._ids, self._stamps = ids, stamps
        self._seq, self._now, self._t = row["sequence"], now, row["read_ended"]
        self._held = frozenset(row["input"]["held"])
        return None

    def start(self, row, direction, *, now, control_available, can_press, held_since=None):
        if self.active:
            return self.abort("already_active")
        if type(direction) is not int or direction not in REAR_KEYS:
            return self.abort("invalid_direction")
        reason = self._observe(row, now, control_available)
        if reason:
            return self.abort(reason)
        own = row["slots"][0]
        clock = _clock(own, now)
        if (clock["animation_id"] not in ROLL_IDS
                or not ENTRY_MIN_S <= clock["elapsed_s"] <= ENTRY_MAX_S):
            return self.abort("outside_roll_window")
        reuse = "space" in self._held
        if reuse:
            if (not _finite(held_since)
                    or not clock["sample_ended"] - clock["elapsed_s"] < held_since <= self._t):
                return self.abort("unproven_hold")
        elif can_press is not True or held_since is not None:
            return self.abort("press_unavailable")
        self.direction = direction
        self._requested = now
        self._held_since = held_since
        self._clear_since = None
        self._initial_facing = own["facing_x"], own["facing_z"]
        self._roll_clock = clock
        self.phase = "rolling"
        return TurnResult("request", self.phase, "reuse_sprint" if reuse else "press_sprint",
                          (direction, 0 if reuse else 1, 0))

    def step(self, row, *, now, control_available, light_allowed, preempted=False):
        if not self.active:
            return self.abort("inactive")
        if preempted:
            return self.abort()
        reason = self._observe(row, now, control_available)
        if reason:
            return self.abort(reason)
        own, foe = row["slots"]
        clock = _clock(own, now)
        animation = clock["animation_id"]
        if self.phase == "braking":
            return self._brake(animation, light_allowed)
        if now - self._requested > MAX_HOLD_S or (
                self._held_since is not None and now - self._held_since > MAX_HOLD_S):
            return self.abort("sprint_timeout")
        if animation in ROLL_IDS:
            if self.phase != "rolling" or _new_instance(self._roll_clock, clock):
                return self.abort("unexpected_roll")
            self._roll_clock = clock
        elif animation == RUN_ID or animation in WALK_IDS:
            self.phase = "landing"
        else:
            return self.abort("interrupted")
        if self._held != REAR_KEYS[self.direction] | {"space"}:
            if (self._held_since is None and "space" not in self._held
                    and self.phase == "rolling" and now - self._requested <= ACK_S):
                return TurnResult("continue", self.phase, "await_press")
            return self.abort("sprint_lost")
        if self._held_since is None:
            if self.phase != "rolling" or now - self._requested > ACK_S:
                return self.abort("press_timeout")
            self._held_since = self._t
        if animation != RUN_ID or self._t - self._held_since < MIN_HOLD_S:
            return TurnResult("continue", self.phase, "await_sustained_run")
        facing = own["facing_x"], own["facing_z"]
        away = _angle_cosine(*facing, foe["position_x"] - own["position_x"],
                             foe["position_z"] - own["position_z"])
        turn = _angle_cosine(*facing, *self._initial_facing)
        if away is None or turn is None or away > cos(radians(105)) or turn > cos(radians(90)):
            return TurnResult("continue", self.phase, "await_turn")
        self.phase = "braking"
        self._released = now
        return TurnResult("request", self.phase, "release_after_turn", (self.direction, 2, 0))

    def _brake(self, animation, light_allowed):
        if animation in ROLL_IDS:
            return self.abort("unexpected_roll")
        if animation not in WALK_IDS and animation != RUN_ID:
            return self.abort("interrupted")
        if self._now - self._released > CHOICE_TIMEOUT_S:
            return self.abort("choice_timeout")
        if self._held - {"space"} != REAR_KEYS[self.direction]:
            return self.abort("direction_lost")
        if "space" in self._held:
            if self._clear_since is not None or self._now - self._released > ACK_S:
                return self.abort("release_failed")
            return TurnResult("continue", self.phase, "await_release")
        if self._clear_since is None:
            if self._now - self._released > ACK_S:
                return self.abort("release_timeout")
            self._clear_since = self._t
        # At 30 Hz the first observed key-up can lag the release by a sample.
        if (animation in WALK_IDS and self._t - self._released >= WALK_DELAY_S
                and self._t - self._clear_since >= .055 and light_allowed is True):
            self.phase = "choice"
            return TurnResult("choice", self.phase, "walk_confirmed")
        return TurnResult("continue", self.phase, "await_walk_window")
