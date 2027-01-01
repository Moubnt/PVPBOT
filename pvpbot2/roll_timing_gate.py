"""Source-frame-only Roll timing eligibility; no input, network, or game control.

The caller combines this conservative timing result with its existing mechanical
Roll mask.  It describes frame-data timing, not hitboxes, range, projectiles,
or a promise that a Roll input will be accepted by the game.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from numbers import Integral, Real
from typing import Any, Mapping


VERSION = "roll_timing_gate_v2"
MAX_SOURCE_AGE_S = .075
ROLL_FAMILY_IDS = (27110, 27111, 27112, 27113)
REMOTE_BULLET_POST_SPAWN_COVERAGE_S = 1.0
REMOTE_IFRAME_OVERLAP_VERSION = "predicted_iframe_remote_spawn_overlap_v2"
LONG_ATTACK_CONTACT_VERSION = "long_attack_contains_iframe_v1"
THRUST_JUMP_CONTACT_VERSION = "twohand_thrust_jump_first_contact_v1"
# Exact 1.17 two-handed thrust attack intervals (TAE frames at 30 Hz).
# Only the airborne attacks observed in the paired human captures qualify.
_THRUST_JUMPS = {27033030: (10,20), 27033050: (12,20),
                 27033230: (15,31), 27033250: (15,31)}
GUARDED_ROLL_TRANSITION_VERSION = "observed_guard_sprint_to_walk_roll_v1"
GUARDED_ROLL_TRANSITION_VERSION_V2 = "observed_guard_sprint_to_walk_roll_v2"
GUARDED_ROLL_WAIT_DEADLINE_S = .250
# 1.17 table entries whose users include Claws of Night (22500000/22690000)
# and whose activeFrames contain Bullet. They are candidates only: the table
# alone does not establish a one-second remote threat for every listed move.
CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS = (
    254030210, 254030500, 254030505, 254030510, 254030515,
    254030700, 254030950, 254030955, 254031230, 254031270,
    254032210, 254032500, 254032505, 254032510, 254032515,
    254032700, 254032950, 254032955, 254033230, 254033270,
    254039100, 254039110,
)
_CLOCK_ERROR_FIELDS = frozenset(("animation_clock", "animation_internal_id",
                                 "animation_elapsed_seconds", "animation_duration_seconds",
                                 "animation_speed", "sample_ended"))


def _finite(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _bounds(name: str, value: Any, *, nonnegative: bool = False) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2 or not all(_finite(item) for item in value):
        raise ValueError(f"{name} must be a finite (lower, upper) pair")
    lower, upper = float(value[0]), float(value[1])
    if lower > upper or (nonnegative and lower < 0):
        raise ValueError(f"{name} bounds are invalid")
    return lower, upper


@dataclass(frozen=True)
class LocomotionDodgeFallback:
    """A narrow, separately evidenced substitute for a missing static cancel."""

    animation_id: int
    evidence_sha256: str
    standing_latency_bounds_s: tuple[float, float]

    def __post_init__(self):
        if not isinstance(self.animation_id, Integral) or isinstance(self.animation_id, bool) or self.animation_id <= 0:
            raise ValueError("locomotion fallback animation_id must be a positive integer")
        digest = self.evidence_sha256
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("locomotion fallback evidence_sha256 must be a lowercase SHA-256 digest")
        object.__setattr__(self, "standing_latency_bounds_s",
                           _bounds("locomotion fallback standing_latency_bounds_s", self.standing_latency_bounds_s,
                                   nonnegative=True))


@dataclass(frozen=True)
class RemoteBulletCoverage:
    """An explicitly verified remote-animation post-spawn timing proxy.

    `post_spawn_coverage_s` is not a projectile lifetime or collision claim.
    It is consumed by :class:`RemoteBulletGate`, never by the stateless
    mandatory-iframe coverage calculation.
    """

    animation_id: int
    post_spawn_coverage_s: float = REMOTE_BULLET_POST_SPAWN_COVERAGE_S

    def __post_init__(self):
        if not isinstance(self.animation_id, Integral) or isinstance(self.animation_id, bool) or self.animation_id <= 0:
            raise ValueError("remote bullet coverage animation_id must be a positive integer")
        if not _finite(self.post_spawn_coverage_s) or self.post_spawn_coverage_s <= 0:
            raise ValueError("remote bullet post_spawn_coverage_s must be finite and positive")
        object.__setattr__(self, "animation_id", int(self.animation_id))
        object.__setattr__(self, "post_spawn_coverage_s", float(self.post_spawn_coverage_s))


_DEFAULT_REMOTE_BULLET_COVERAGES: tuple[RemoteBulletCoverage, ...] = ()


@dataclass(frozen=True)
class RollTimingConfig:
    """Calibrated time bounds and static-table selection for the pure gate."""

    input_delay_bounds_s: tuple[float, float] = (.04, .11)
    # The 12 observed pre-cancel records appeared 15.856–33.688 ms after
    # cancel, but their attribution is not unique.  Keep a wider provisional
    # calibration interval until an input-to-animation receipt exists.
    cancel_open_delay_bounds_s: tuple[float, float] = (0., .05)
    dodge_cancel_window: str = "regular"
    roll_animation_ids: tuple[int, ...] = ROLL_FAMILY_IDS
    source_max_age_s: float = MAX_SOURCE_AGE_S
    locomotion_dodge_fallbacks: tuple[LocomotionDodgeFallback, ...] = ()
    # Everything uses its Bullet creation interval itself as a close-range
    # Attack proxy unless an explicitly configured, individually validated
    # remote animation is deferred to RemoteBulletGate.
    remote_bullet_coverages: tuple[RemoteBulletCoverage, ...] = _DEFAULT_REMOTE_BULLET_COVERAGES
    remote_bullet_timing_version: str | None = None
    long_attack_contact_version: str | None = None
    # Optional, provisional transition calibration: two observed Guard+Space
    # releases reached Roll at about 199 ms. This is not a broad calibration.
    guarded_roll_transition_version: str | None = None
    guarded_roll_onset_bounds_s: tuple[float, float] = (.14, .28)
    jump_contact_version: str | None = None

    def __post_init__(self):
        if self.jump_contact_version not in (None, THRUST_JUMP_CONTACT_VERSION):
            raise ValueError("unknown jump contact timing version")
        if self.remote_bullet_timing_version not in (None, REMOTE_IFRAME_OVERLAP_VERSION):
            raise ValueError("unknown remote bullet timing version")
        if self.long_attack_contact_version not in (None, LONG_ATTACK_CONTACT_VERSION):
            raise ValueError("unknown long attack contact version")
        object.__setattr__(self, "input_delay_bounds_s", _bounds("input_delay_bounds_s", self.input_delay_bounds_s,
                                                                  nonnegative=True))
        object.__setattr__(self, "cancel_open_delay_bounds_s", _bounds("cancel_open_delay_bounds_s",
                                                                        self.cancel_open_delay_bounds_s,
                                                                        nonnegative=True))
        if self.guarded_roll_transition_version not in (None, GUARDED_ROLL_TRANSITION_VERSION,
                                                       GUARDED_ROLL_TRANSITION_VERSION_V2):
            raise ValueError("unknown guarded_roll_transition_version")
        guarded_bounds = _bounds("guarded_roll_onset_bounds_s", self.guarded_roll_onset_bounds_s,
                                 nonnegative=True)
        if guarded_bounds[0] <= 0:
            raise ValueError("guarded_roll_onset_bounds_s must be positive")
        object.__setattr__(self, "guarded_roll_onset_bounds_s", guarded_bounds)
        if self.dodge_cancel_window not in ("regular", "light_equip_load"):
            raise ValueError("dodge_cancel_window must be regular or light_equip_load")
        ids = self.roll_animation_ids
        if (not isinstance(ids, (tuple, list)) or not ids
                or any(not isinstance(item, Integral) or isinstance(item, bool) or item <= 0 for item in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("roll_animation_ids must be a nonempty list/tuple of unique positive IDs")
        object.__setattr__(self, "roll_animation_ids", tuple(int(item) for item in ids))
        if not _finite(self.source_max_age_s) or not 0 < self.source_max_age_s <= MAX_SOURCE_AGE_S:
            raise ValueError("source_max_age_s must be finite and in (0,.075]")
        raw_fallbacks = self.locomotion_dodge_fallbacks
        if not isinstance(raw_fallbacks, (tuple, list)):
            raise ValueError("locomotion_dodge_fallbacks must be a list or tuple")
        fallbacks = []
        for fallback in raw_fallbacks:
            if isinstance(fallback, Mapping):
                fallback = LocomotionDodgeFallback(**dict(fallback))
            if not isinstance(fallback, LocomotionDodgeFallback):
                raise ValueError("locomotion_dodge_fallbacks entries must be LocomotionDodgeFallback")
            fallbacks.append(fallback)
        if len({fallback.animation_id for fallback in fallbacks}) != len(fallbacks):
            raise ValueError("locomotion_dodge_fallback animation IDs must be unique")
        object.__setattr__(self, "locomotion_dodge_fallbacks", tuple(fallbacks))
        raw_coverages = self.remote_bullet_coverages
        if not isinstance(raw_coverages, (tuple, list)):
            raise ValueError("remote_bullet_coverages must be a list or tuple")
        coverages = []
        for coverage in raw_coverages:
            if isinstance(coverage, Mapping):
                coverage = RemoteBulletCoverage(**dict(coverage))
            if not isinstance(coverage, RemoteBulletCoverage):
                raise ValueError("remote_bullet_coverages entries must be RemoteBulletCoverage")
            coverages.append(coverage)
        if len({coverage.animation_id for coverage in coverages}) != len(coverages):
            raise ValueError("remote_bullet_coverage animation IDs must be unique")
        object.__setattr__(self, "remote_bullet_coverages", tuple(coverages))


def _config(config: RollTimingConfig | Mapping[str, Any] | None) -> RollTimingConfig:
    if config is None:
        return RollTimingConfig()
    if isinstance(config, RollTimingConfig):
        return config
    if isinstance(config, Mapping):
        allowed = {field.name for field in RollTimingConfig.__dataclass_fields__.values()}
        unknown = set(config) - allowed
        if unknown:
            raise ValueError("unknown RollTimingConfig fields: " + ", ".join(sorted(unknown)))
        return RollTimingConfig(**dict(config))
    raise TypeError("config must be RollTimingConfig, mapping, or None")


def _clock(slot: Any, now: float, max_age_s: float) -> tuple[dict | None, str | None]:
    if not isinstance(slot, Mapping):
        return None, "slot_malformed"
    errors = slot.get("read_errors")
    if errors is not None and not isinstance(errors, Mapping):
        return None, "clock_read_errors_malformed"
    if isinstance(errors, Mapping) and _CLOCK_ERROR_FIELDS.intersection(errors):
        return None, "clock_read_error"
    identity = slot.get("animation_internal_id")
    phase, duration, speed, stamp = (slot.get(field) for field in
                                     ("animation_elapsed_seconds", "animation_duration_seconds",
                                      "animation_speed", "sample_ended"))
    if slot.get("valid") is not True or slot.get("animation_clock_observed") is not True:
        return None, "clock_not_observed"
    if not isinstance(identity, Integral) or isinstance(identity, bool) or identity < 0:
        return None, "clock_animation_id_invalid"
    if slot.get("animation_clock_status") not in (None, "observed"):
        return None, "clock_status_not_observed"
    if not all(_finite(value) for value in (phase, duration, speed, stamp)) or duration <= 0 or speed <= 0:
        return None, "clock_time_or_speed_invalid"
    if not 0 <= phase < duration:
        return None, "clock_phase_outside_duration"
    age = now - stamp
    if not 0 <= age <= max_age_s:
        return None, "clock_stale_or_future"
    return {"animation_id": int(identity), "phase_s": float(phase), "duration_s": float(duration),
            "speed": float(speed), "sample_ended": float(stamp), "age_s": float(age)}, None


def _describe(frames: Any, animation_id: int) -> tuple[dict | None, str | None]:
    if frames is None or not hasattr(frames, "describe"):
        return None, "frame_data_unavailable"
    try:
        desc = frames.describe(animation_id, None)
    except Exception as error:  # Table adapter errors are unknown mechanics, never an open gate.
        return None, "frame_data_describe_failed:" + type(error).__name__
    return desc if isinstance(desc, dict) else None, None if isinstance(desc, dict) else "frame_data_description_malformed"


def _absolute_window(clock: dict, start_s: float, end_s: float) -> dict:
    return {"relative_start_s": start_s, "relative_end_s": end_s,
            "start_at": clock["sample_ended"] + (start_s - clock["phase_s"]) / clock["speed"],
            "end_at": clock["sample_ended"] + (end_s - clock["phase_s"]) / clock["speed"]}


def _static_windows(desc: dict, key: str, *, kind: str | None = None, mandatory: bool = False) -> tuple[list[dict] | None, str | None]:
    if not desc.get("animation_known"):
        return None, "frame_animation_unknown"
    known_key = "iframes_known" if key == "iframes" else "attacks_known"
    if not desc.get(known_key):
        return None, key + "_track_unknown"
    if any(desc.get(name) for name in ("truncated", key + "_overflow", key + "_windows_truncated")):
        return None, key + "_windows_incomplete"
    raw = desc.get(key)
    if not isinstance(raw, list):
        return None, key + "_windows_malformed"
    windows = []
    for item in raw:
        if not isinstance(item, Mapping):
            return None, key + "_windows_malformed"
        start, end = item.get("start_seconds"), item.get("end_seconds")
        if not _finite(start) or not _finite(end) or not 0 <= start < end:
            return None, key + "_windows_malformed"
        if kind is not None and str(item.get("kind", "")).casefold() != kind.casefold():
            return None, key + "_windows_malformed"
        if mandatory and item.get("optional") is not False:
            continue
        windows.append({"start_seconds": float(start), "end_seconds": float(end),
                        **({"optional": item.get("optional")} if key == "iframes" else {})})
    return windows, None


def _dodge_cancel(desc: dict, selection: str) -> tuple[dict | None, str | None]:
    if not desc.get("animation_known"):
        return None, "self_animation_unknown"
    if not desc.get("cancels_known"):
        return None, "self_cancel_track_unknown"
    if any(desc.get(name) for name in ("truncated", "cancels_overflow", "cancel_windows_truncated")):
        return None, "self_cancel_windows_incomplete"
    cancels = desc.get("cancels")
    if not isinstance(cancels, list):
        return None, "self_cancel_windows_malformed"
    matches = []
    for cancel in cancels:
        if not isinstance(cancel, Mapping) or str(cancel.get("kind", "")).casefold() != "dodge":
            continue
        window = cancel.get(selection)
        if not isinstance(window, Mapping):
            continue
        start, end = window.get("start_seconds"), window.get("end_seconds")
        if not _finite(start) or not _finite(end) or not 0 <= start < end:
            return None, "self_dodge_cancel_window_malformed"
        matches.append({"start_seconds": float(start), "end_seconds": float(end), "selection": selection})
    if not matches:
        return None, "self_dodge_cancel_window_unavailable"
    # Multiple table entries are not merged into a guessed continuous window.
    return min(matches, key=lambda window: (window["start_seconds"], window["end_seconds"])), None


def _locomotion_fallback(config: RollTimingConfig, animation_id: int, static_reason: str) -> LocomotionDodgeFallback | None:
    """Fallback is deliberately impossible for unknown/hurt animations."""
    if static_reason not in ("self_cancel_track_unknown", "self_dodge_cancel_window_unavailable"):
        return None
    return next((item for item in config.locomotion_dodge_fallbacks if item.animation_id == animation_id), None)


def _intersect(left: list[dict], right: list[dict]) -> list[dict]:
    result = []
    for a in left:
        for b in right:
            start, end = max(a["start_seconds"], b["start_seconds"]), min(a["end_seconds"], b["end_seconds"])
            if start < end:
                result.append({"start_seconds": start, "end_seconds": end})
    return result


def _family_mandatory_iframes(frames: Any, ids: tuple[int, ...]) -> tuple[list[dict] | None, list[dict], str | None]:
    common = None
    members = []
    for animation_id in ids:
        desc, reason = _describe(frames, animation_id)
        if reason:
            return None, members, "roll_" + reason
        windows, reason = _static_windows(desc, "iframes", mandatory=True)
        if reason:
            return None, members, "roll_" + reason
        if not windows:
            return None, members, "roll_mandatory_iframe_missing"
        members.append({"animation_id": animation_id, "table_id": desc.get("table_id"), "mandatory_iframes": windows})
        common = windows if common is None else _intersect(common, windows)
        if not common:
            return None, members, "roll_family_mandatory_iframe_intersection_empty"
    return common, members, None


def _current_mandatory_iframes(frames: Any, clock: dict, now: float) -> tuple[list[dict], str | None]:
    """Known active self iframes only; an absent track never becomes a safety claim."""
    desc, reason = _describe(frames, clock["animation_id"])
    if reason:
        return [], reason
    # A current iframe can block a redundant request only when the table
    # positively supplies that track.  Missing track is not used as a claim of
    # safety or no-safety; the new Roll calculation remains independently valid.
    if not desc.get("animation_known") or not desc.get("iframes_known"):
        return [], None
    windows, reason = _static_windows(desc, "iframes", mandatory=True)
    if reason:
        return [], reason
    absolute = [_absolute_window(clock, item["start_seconds"], item["end_seconds"]) for item in windows]
    return [window for window in absolute if window["start_at"] <= now < window["end_at"]], None


def _base_result(config: RollTimingConfig, now: float | None) -> dict:
    return {
        "version": VERSION, "allowed": False, "reason": "uninitialized", "source_at": now,
        "config": asdict(config), "requires_outer_mechanical_mask": True,
        "self_clock": None, "enemy_clock": None, "self_dodge_cancel": None,
        "self_timing_source": None,
        "guarded_roll_source": None, "guarded_roll_onset_bounds_s": None,
        "roll_family_members": [], "roll_family_mandatory_iframe_intersection": [],
        "predicted_roll_onset_bounds": None, "predicted_mandatory_iframe_guarantee_bounds": [],
        "current_mandatory_iframe_bounds": [], "target_attack_windows": [],
        "target_bullet_windows": [], "target_threat_windows": [],
        "limitations": [
            "Static frame timing only; no hitbox, distance, facing, collision, or guaranteed input acceptance.",
            "Optional Roll iframes are excluded from the family guarantee.",
            "A default Bullet is only a close-range proxy for its static creation window; it is not a projectile collision claim.",
            "Configured remote Bullet animations are intentionally deferred to RemoteBulletGate: its one-second receipt timer is not a mandatory-iframe coverage target.",
            "No locomotion cancel fallback is assumed when the current animation lacks a static Dodge-cancel track.",
        ],
    }


@dataclass
class RemoteBulletGate:
    """Pure, receipt-based eligibility for explicit remote Bullet exceptions.

    A timer begins only when a fresh source row places the remote enemy clock
    inside a static Bullet creation window.  The same static window in the
    same observed animation instance is consumed once, so repeated 50 ms
    observations cannot extend the timer.  No future creation window and no
    inferred projectile lifetime can open this gate.
    """

    config: RollTimingConfig | Mapping[str, Any] | None = None
    _cfg: RollTimingConfig = field(init=False, repr=False)
    _active_until_at: float | None = field(default=None, init=False, repr=False)
    _last_trigger: dict | None = field(default=None, init=False, repr=False)
    _last_animation_id: int | None = field(default=None, init=False, repr=False)
    _last_phase_s: float | None = field(default=None, init=False, repr=False)
    _last_sample_at: float | None = field(default=None, init=False, repr=False)
    _seen_spawn_windows: set[tuple[int, float, float]] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self):
        self._cfg = _config(self.config)

    def reset(self) -> None:
        """Forget one closed/evaluated stream without issuing any control."""
        self._active_until_at = None
        self._last_trigger = None
        self._last_animation_id = None
        self._last_phase_s = None
        self._last_sample_at = None
        self._seen_spawn_windows.clear()
        self._remote_overlap_receipts = []
        self._remote_overlap_previous = None

    def _result(self, now: float | None) -> dict:
        return {
            "version": "remote_bullet_observed_spawn_gate_v1",
            "allowed": False,
            "reason": "uninitialized",
            "source_at": now,
            "config": asdict(self._cfg),
            "requires_outer_mechanical_mask": True,
            "enemy_clock": None,
            "new_observed_spawn_events": [],
            "active_until_at": self._active_until_at,
            "last_trigger": self._last_trigger,
            "limitations": [
                "A timer starts at the receipt time of a currently observed static Bullet creation window, never at a predicted future window.",
                "The timer is a configured remote-threat proxy, not a projectile position, collision, or lifetime measurement.",
                "This pure gate does not override pending-input, source-quality, or other mechanical masks.",
            ],
        }

    def _advance_instance(self, clock: dict) -> None:
        """Reset per-instance consumption only on a reliable identity/phase reset."""
        prior_id, prior_phase, prior_stamp = self._last_animation_id, self._last_phase_s, self._last_sample_at
        changed_identity = prior_id is not None and clock["animation_id"] != prior_id
        phase_restarted = (prior_id == clock["animation_id"] and prior_phase is not None and prior_stamp is not None
                           and clock["sample_ended"] > prior_stamp
                           and clock["phase_s"] + .05 < prior_phase)
        if changed_identity or phase_restarted:
            self._seen_spawn_windows.clear()
        if prior_stamp is None or clock["sample_ended"] >= prior_stamp:
            self._last_animation_id = clock["animation_id"]
            self._last_phase_s = clock["phase_s"]
            self._last_sample_at = clock["sample_ended"]

    def observe(self, frames: Any, source_row: Mapping[str, Any], now: float, *, timing_proof=None) -> dict:
        """Consume one current source row without looking ahead or controlling input."""
        if self._cfg.remote_bullet_timing_version == REMOTE_IFRAME_OVERLAP_VERSION:
            from .remote_projectile_gate import observe_remote_overlap
            return observe_remote_overlap(self, frames, source_row, now, timing_proof=timing_proof)
        result = self._result(now if _finite(now) else None)

        def closed(reason: str) -> dict:
            result["reason"] = reason
            return result

        if not _finite(now):
            return closed("source_now_invalid")
        now = float(now)
        if not isinstance(source_row, Mapping):
            return closed("source_row_malformed")
        if source_row.get("external_gap") is not False:
            return closed("source_gap_or_unknown")
        slots = source_row.get("slots")
        if not isinstance(slots, (list, tuple)) or len(slots) != 2:
            return closed("source_requires_exact_self_enemy_slots")
        enemy_clock, reason = _clock(slots[1], now, self._cfg.source_max_age_s)
        if reason:
            return closed("enemy_" + reason)
        result["enemy_clock"] = enemy_clock
        self._advance_instance(enemy_clock)

        coverage = {item.animation_id: item.post_spawn_coverage_s for item in self._cfg.remote_bullet_coverages}
        post_spawn_s = coverage.get(enemy_clock["animation_id"])
        if post_spawn_s is not None:
            desc, reason = _describe(frames, enemy_clock["animation_id"])
            if reason:
                result["remote_spawn_status"] = "unknown:" + reason
            elif not desc.get("animation_known") or not desc.get("attacks_known"):
                result["remote_spawn_status"] = "unknown:bullet_spawn_track_unknown"
            else:
                # Request this phase specifically: only `active_now is True`
                # proves that creation is observable in this source row.
                try:
                    phase_desc = frames.describe(enemy_clock["animation_id"], enemy_clock["phase_s"])
                except Exception as error:
                    phase_desc = None
                    result["remote_spawn_status"] = "unknown:frame_data_describe_failed:" + type(error).__name__
                raw = phase_desc.get("bullet_spawn_windows") if isinstance(phase_desc, Mapping) else None
                if raw is None and "remote_spawn_status" not in result:
                    result["remote_spawn_status"] = "unknown:bullet_spawn_windows_malformed"
                elif isinstance(raw, list):
                    for item in raw:
                        if not isinstance(item, Mapping) or item.get("active_now") is not True:
                            continue
                        start, end = item.get("start_seconds"), item.get("end_seconds")
                        if not _finite(start) or not _finite(end) or not 0 <= start < end:
                            result["remote_spawn_status"] = "unknown:bullet_spawn_window_malformed"
                            continue
                        key = (enemy_clock["animation_id"], float(start), float(end))
                        if key in self._seen_spawn_windows:
                            continue
                        self._seen_spawn_windows.add(key)
                        trigger = {
                            "animation_id": enemy_clock["animation_id"],
                            "table_id": phase_desc.get("table_id"),
                            "source_receipt_at": enemy_clock["sample_ended"],
                            "source_phase_s": enemy_clock["phase_s"],
                            "bullet_start_seconds": float(start),
                            "bullet_end_seconds": float(end),
                            "post_spawn_coverage_s": post_spawn_s,
                        }
                        trigger["open_until_at"] = trigger["source_receipt_at"] + post_spawn_s
                        self._active_until_at = max(self._active_until_at or float("-inf"), trigger["open_until_at"])
                        self._last_trigger = trigger
                        result["new_observed_spawn_events"].append(trigger)
                    if "remote_spawn_status" not in result:
                        result["remote_spawn_status"] = "observed_active_window" if result["new_observed_spawn_events"] else "no_new_active_window"
        else:
            result["remote_spawn_status"] = "enemy_animation_not_configured_remote"

        result["active_until_at"] = self._active_until_at
        result["last_trigger"] = self._last_trigger
        if self._active_until_at is not None and now < self._active_until_at:
            result.update(allowed=True,
                          reason=("new_observed_remote_bullet_spawn_proxy" if result["new_observed_spawn_events"]
                                  else "prior_observed_remote_bullet_spawn_proxy_still_open"))
            return result
        return closed("no_active_observed_remote_bullet_spawn_proxy")


def evaluate_roll_timing(frames: Any, source_row: Mapping[str, Any], now: float,
                         config: RollTimingConfig | Mapping[str, Any] | None = None) -> dict:
    """Evaluate one source observation without looking at a later row.

    Each enemy Attack segment and default-nearby Bullet proxy is considered independently.
    The function opens when at least one unfinished target is completely
    covered by the common, mandatory predicted Roll iframe for every
    calibrated onset in its interval, and is not already covered by a current
    known mandatory iframe.
    """
    cfg = _config(config)
    result = _base_result(cfg, now if _finite(now) else None)

    def closed(reason: str) -> dict:
        result["reason"] = reason
        return result

    if not _finite(now):
        return closed("source_now_invalid")
    now = float(now)
    if not isinstance(source_row, Mapping):
        return closed("source_row_malformed")
    if source_row.get("external_gap") is not False:
        return closed("source_gap_or_unknown")
    slots = source_row.get("slots")
    if not isinstance(slots, (list, tuple)) or len(slots) != 2:
        return closed("source_requires_exact_self_enemy_slots")
    self_clock, reason = _clock(slots[0], now, cfg.source_max_age_s)
    if reason:
        return closed("self_" + reason)
    enemy_clock, reason = _clock(slots[1], now, cfg.source_max_age_s)
    if reason:
        return closed("enemy_" + reason)
    result["self_clock"], result["enemy_clock"] = self_clock, enemy_clock

    guarded_source = None
    if cfg.guarded_roll_transition_version is not None:
        # The shared helper owns the narrow observed Guard/body/key proof.
        # Disabled configurations do not import it or alter their old timing.
        from .guarded_roll import guarded_roll_source
        guarded_source = guarded_roll_source(source_row, now, cfg.guarded_roll_transition_version)
        if guarded_source is not None:
            if (not isinstance(guarded_source, Mapping)
                    or guarded_source.get("version") != cfg.guarded_roll_transition_version):
                return closed("guarded_roll_source_version_mismatch")
            result["guarded_roll_source"] = dict(guarded_source)
            result["guarded_roll_onset_bounds_s"] = list(cfg.guarded_roll_onset_bounds_s)
            result["limitations"].append(
                "Guard+sprint-to-walk Roll onset bounds are provisional from two observed transitions, not broadly calibrated.")
            if cfg.guarded_roll_transition_version == GUARDED_ROLL_TRANSITION_VERSION_V2:
                result['guarded_roll_wait_deadline_s'] = GUARDED_ROLL_WAIT_DEADLINE_S
                result['limitations'].append(
                    '089 Space-already-up coverage still waits for actual WALK with GuardRelease absent; '
                    'onset bounds describe a provisional normal-transition calibration, not immediate acceptance. '
                    'The separate 250ms wait deadline cancels an unknown request; it is not an onset-distribution bound.')

    self_desc, reason = _describe(frames, self_clock["animation_id"])
    if reason:
        return closed("self_" + reason)
    cancel, reason = _dodge_cancel(self_desc, cfg.dodge_cancel_window)
    fallback = _locomotion_fallback(cfg, self_clock["animation_id"], reason) if reason else None
    if reason and fallback is None:
        return closed(reason)
    cancel_absolute = None
    if fallback is not None:
        result.update(self_timing_source="explicit_locomotion_fallback",
                      self_dodge_cancel={"source": "explicit_locomotion_fallback",
                                         "animation_id": fallback.animation_id,
                                         "evidence_sha256": fallback.evidence_sha256,
                                         "standing_latency_bounds_s": list(fallback.standing_latency_bounds_s),
                                         "replaced_static_reason": reason})
    else:
        cancel_absolute = _absolute_window(self_clock, cancel["start_seconds"], cancel["end_seconds"])
        result.update(self_timing_source="static_dodge_cancel",
                      self_dodge_cancel={**cancel, **cancel_absolute})

    common, members, reason = _family_mandatory_iframes(frames, cfg.roll_animation_ids)
    result["roll_family_members"] = members
    if reason:
        return closed(reason)
    result["roll_family_mandatory_iframe_intersection"] = common
    input_min, input_max = cfg.input_delay_bounds_s
    cancel_delay_min, cancel_delay_max = cfg.cancel_open_delay_bounds_s
    if fallback is not None:
        onset_min, onset_max = now + fallback.standing_latency_bounds_s[0], now + fallback.standing_latency_bounds_s[1]
        onset_basis = {"from_explicit_locomotion_fallback_standing_latency_bounds_s":
                       list(fallback.standing_latency_bounds_s)}
    else:
        onset_min = max(now + input_min, cancel_absolute["start_at"] + cancel_delay_min)
        onset_max = max(now + input_max, cancel_absolute["start_at"] + cancel_delay_max)
        onset_basis = {"from_input_delay_bounds_s": list(cfg.input_delay_bounds_s),
                       "from_cancel_open_delay_bounds_s": list(cfg.cancel_open_delay_bounds_s)}
    if guarded_source is not None:
        # Combine constraints after BOTH timing branches: the normal short
        # locomotion latency must not hide the release/walk transition, and a
        # later static cancel (or evidenced fallback) must still be respected.
        onset_min = max(onset_min, now + cfg.guarded_roll_onset_bounds_s[0])
        onset_max = max(onset_max, now + cfg.guarded_roll_onset_bounds_s[1])
        onset_basis["from_guarded_roll_onset_bounds_s"] = list(cfg.guarded_roll_onset_bounds_s)
    if onset_min > onset_max:
        return closed("predicted_roll_onset_bounds_invalid")
    result["predicted_roll_onset_bounds"] = {"earliest_at": onset_min, "latest_at": onset_max, **onset_basis}
    if cancel_absolute is not None and onset_max >= cancel_absolute["end_at"]:
        return closed("self_dodge_cancel_ends_before_latest_predicted_onset")
    guaranteed = []
    for window in common:
        start_at, end_at = onset_max + window["start_seconds"], onset_min + window["end_seconds"]
        if start_at < end_at:
            guaranteed.append({**window, "guaranteed_start_at": start_at, "guaranteed_end_at": end_at})
    result["predicted_mandatory_iframe_guarantee_bounds"] = guaranteed
    if not guaranteed:
        return closed("predicted_mandatory_iframe_guarantee_empty")
    current, reason = _current_mandatory_iframes(frames, self_clock, now)
    if reason:
        return closed("self_current_" + reason)
    result["current_mandatory_iframe_bounds"] = current

    enemy_desc, reason = _describe(frames, enemy_clock["animation_id"])
    if reason:
        return closed("enemy_" + reason)
    attacks, reason = _static_windows(enemy_desc, "attack_windows", kind="Attack")
    if reason:
        return closed("enemy_" + reason)
    bullets, bullet_reason = _static_windows(enemy_desc, "bullet_spawn_windows", kind="Bullet")
    if bullet_reason:
        # The native FrameData adapter always supplies this list. A legacy
        # adapter without it can still use independently verified Attacks, but
        # cannot turn an absent Bullet track into a no-threat assertion.
        result["enemy_bullet_windows_status"] = "unknown:" + bullet_reason
        bullets = []
    if not attacks and not bullets:
        if bullet_reason:
            return closed("enemy_" + bullet_reason)
        return closed("enemy_attack_and_bullet_windows_empty")
    remote_coverage = {item.animation_id: item.post_spawn_coverage_s for item in cfg.remote_bullet_coverages}

    def append_target(window: dict, *, target_kind: str, timing_semantics: str,
                      post_spawn_coverage_s: float | None = None) -> None:
        end_s = window["end_seconds"]
        if post_spawn_coverage_s is not None:
            end_s += post_spawn_coverage_s
        absolute = _absolute_window(enemy_clock, window["start_seconds"], end_s)
        if absolute["end_at"] <= now:
            return
        remaining_start = max(now, absolute["start_at"])
        currently_covered = any(window["start_at"] <= remaining_start and window["end_at"] >= absolute["end_at"]
                                for window in current)
        predicted_covered = any(window["guaranteed_start_at"] <= remaining_start
                                and window["guaranteed_end_at"] >= absolute["end_at"] for window in guaranteed)
        long_contact = bool(cfg.long_attack_contact_version == LONG_ATTACK_CONTACT_VERSION
            and window["end_seconds"]-window["start_seconds"] >
                max(w["end_seconds"]-w["start_seconds"] for w in common))
        if long_contact:
            # User300: invert containment for hitboxes longer than a Roll's
            # invulnerability. The predicted invulnerable interval must fit
            # inside the attack; displacement and later re-contact are risks.
            currently_covered = any(w["start_at"] <= now < w["end_at"] for w in current)
            predicted_covered = any(remaining_start <= w["guaranteed_start_at"]
                                    and w["guaranteed_end_at"] <= absolute["end_at"] for w in guaranteed)
        target = {**window, "end_seconds": end_s, **absolute, "target_kind": target_kind,
                  "timing_semantics": timing_semantics, "remaining_start_at": remaining_start,
                  "currently_covered_by_known_mandatory_iframe": currently_covered,
                  "predicted_guaranteed_coverage": predicted_covered,
                  "eligible_target": bool(predicted_covered and not currently_covered)}
        if long_contact:
            target.update(timing_semantics=LONG_ATTACK_CONTACT_VERSION,
                whole_segment_coverage=False, remaining_active_hitbox_risk=True)
        span=_THRUST_JUMPS.get(enemy_clock["animation_id"])
        if (cfg.jump_contact_version == THRUST_JUMP_CONTACT_VERSION and span is not None
                and target_kind=="Attack" and abs(window["start_seconds"]-span[0]/30)<1e-6
                and abs(end_s-span[1]/30)<1e-6):
            # The opening contact may precede the static window on the observer's
            # clock. Cover its observed uncertainty band with mandatory iframes.
            # This offers an earlier choice only; later contact remains possible.
            contact=_absolute_window(enemy_clock,(span[0]-2)/30,(span[0]+4)/30)
            protected=any(w["start_at"] <= now < w["end_at"] for w in current)
            early=not protected and now<contact["start_at"] and any(
                w["guaranteed_start_at"]<=contact["start_at"] and
                w["guaranteed_end_at"]>=contact["end_at"] for w in guaranteed)
            target.update(first_contact=contact,first_contact_allowed=early)
            if early and not target["eligible_target"]:
                target.update(timing_semantics=THRUST_JUMP_CONTACT_VERSION,
                              eligible_target=True,whole_segment_coverage=False,
                              remaining_active_hitbox_risk=True)
        if post_spawn_coverage_s is not None:
            target["post_spawn_coverage_s"] = post_spawn_coverage_s
        result["target_threat_windows"].append(target)
        result["target_attack_windows" if target_kind == "Attack" else "target_bullet_windows"].append(target)

    for attack in attacks:
        append_target(attack, target_kind="Attack", timing_semantics="static_attack_window")
    for bullet in bullets:
        coverage_s = remote_coverage.get(enemy_clock["animation_id"])
        if coverage_s is not None:
            result.setdefault("deferred_remote_bullet_spawn_windows", []).append(
                {**bullet, "timing_semantics": "requires_stateful_observed_spawn_gate",
                 "post_spawn_coverage_s": coverage_s})
            continue
        append_target(bullet, target_kind="Bullet",
                      timing_semantics="default_nearby_spawn_window_proxy")
    targets = result["target_threat_windows"]
    if not targets:
        if result.get("deferred_remote_bullet_spawn_windows"):
            return closed("remote_bullet_requires_stateful_observed_spawn_gate")
        if attacks and not bullets:
            return closed("enemy_attack_windows_expired")
        if bullets and not attacks:
            return closed("enemy_bullet_windows_expired")
        return closed("enemy_attack_and_bullet_windows_expired")
    eligible = [window for window in targets if window["eligible_target"]]
    if eligible:
        attack_eligible = [window for window in eligible if window["target_kind"] == "Attack"]
        result.update(allowed=True,
                      reason=("predicted_mandatory_iframe_covers_jump_first_contact"
                              if any(w.get("timing_semantics")==THRUST_JUMP_CONTACT_VERSION for w in eligible) else
                              "long_attack_contains_predicted_mandatory_iframe"
                              if any(w.get('timing_semantics') == LONG_ATTACK_CONTACT_VERSION for w in eligible) else
                              "predicted_mandatory_iframe_covers_uncovered_enemy_attack_segment"
                              if attack_eligible else
                              "predicted_mandatory_iframe_covers_uncovered_enemy_bullet_proxy"),
                      eligible_target_attack_windows=attack_eligible,
                      eligible_target_bullet_windows=[window for window in eligible if window["target_kind"] == "Bullet"],
                      eligible_target_threat_windows=eligible)
        return result
    if any(window["currently_covered_by_known_mandatory_iframe"] for window in targets):
        if result["target_attack_windows"]:
            return closed("current_mandatory_iframe_already_covers_remaining_enemy_attack_segments")
        return closed("current_mandatory_iframe_already_covers_remaining_enemy_bullet_proxies")
    if result["target_attack_windows"]:
        return closed("predicted_mandatory_iframe_does_not_cover_remaining_enemy_attack_segments")
    return closed("predicted_mandatory_iframe_does_not_cover_remaining_enemy_bullet_proxies")
