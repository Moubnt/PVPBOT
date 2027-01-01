from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
from typing import Any, Mapping


# Elden Ring renders at 60 FPS, but the TAE timeline exposed by the frame-data
# explorer uses 30 timeline frames per second. Live V5 roll and light-attack
# captures independently aligned 0-13 i-frames and 13-17 attack frames at 30Hz.
GAME_RENDER_RATE_HZ = 60.0
TAE_FRAME_RATE_HZ = 30.0
DODGE_CANCEL_KIND = "Dodge"
BLOCK_CANCEL_KIND = "Block"
# One 50 ms XiaoCi observation interval spans 1.5 TAE frames.  The separate
# stopped-run input audit measured an actionable locomotion roll request to a
# realized roll animation at <=58.57 ms, so V5 uses a conservative 60 ms
# (1.8 TAE-frame) onset budget.  Buffered requests made before another
# animation's cancel point are deliberately excluded from this physical delay.
V5_OBSERVATION_INTERVAL_TAE_FRAMES = 1.5
V5_ACTIONABLE_ROLL_ONSET_BUDGET_TAE_FRAMES = 1.8
# The public table has no cancel rows for these ordinary locomotion states,
# while bounded live probes proved that event inputs (including dodge) are
# accepted from them.  Keep the exception next to the shared cancel helper so
# observation and runtime legality cannot silently disagree.
MEASURED_EVENT_OPEN_LOCOMOTION_IDS = frozenset(
    {
        10_020_110,
        10_020_111,
        10_020_112,
        10_020_113,
        10_020_210,
    }
)
# Equipment/posture variants keep the same terminal locomotion action type
# while changing the higher animation digits (for example 10020110 becomes
# 10320110 after the crouch/run posture hand-off).  The public table omits
# conventional cancel rows for both variants.  Treat only the five live-proved
# movement tails as the same mechanical family; this does not include pivots,
# jumps, landings or crouch transitions.
MEASURED_EVENT_OPEN_LOCOMOTION_TAILS = frozenset(
    {20_110, 20_111, 20_112, 20_113, 20_210}
)


def is_measured_event_open_locomotion_animation_id(animation_id: int) -> bool:
    """Return whether an ID is one of the proved actionable locomotion tails."""

    value = abs(int(animation_id))
    return bool(
        value in MEASURED_EVENT_OPEN_LOCOMOTION_IDS
        or value % 100_000 in MEASURED_EVENT_OPEN_LOCOMOTION_TAILS
    )
# The recorded 14-module course repeatedly realizes jumping R1/R2 by pressing
# the attack during these physical jump states.  The public TAE rows do not
# label that state-machine transition as a conventional cancel, so treating
# the missing row as "attack forbidden" silently removes all jumping attacks
# from V5.  Keep this a narrow attack-only mechanical fact; it does not open
# roll, item use, another jump, or any tactical runtime preference.
MEASURED_JUMP_ATTACK_OPEN_IDS = frozenset(
    {
        10_202_000,
        10_202_010,
        10_202_011,
        10_202_012,
        10_202_013,
        10_202_020,
        10_202_021,
        10_202_022,
        10_202_023,
        10_202_030,
    }
)
# Kept only for early V5 import compatibility. New code should say TAE explicitly.
GAME_FRAME_RATE_HZ = TAE_FRAME_RATE_HZ
MODEL_ANIMATION_DIGITS = 9
_FRAME_TABLE_ID = re.compile(r"^a(?P<family>\d{3})_(?P<action>\d{6})$")


@dataclass(frozen=True)
class AnimationIdentity:
    """One lossless bridge between the frame table and the live model ID."""

    family: int
    action_type: int

    def __post_init__(self) -> None:
        if not 0 <= int(self.family) <= 999:
            raise ValueError("animation family must fit exactly three digits")
        if not 0 <= int(self.action_type) <= 999_999:
            raise ValueError("animation action type must fit exactly six digits")

    @property
    def zero_padded(self) -> str:
        return f"{int(self.family):03d}{int(self.action_type):06d}"

    @property
    def model_id(self) -> int:
        return int(self.zero_padded)

    @property
    def frame_table_id(self) -> str:
        return f"a{int(self.family):03d}_{int(self.action_type):06d}"

    @classmethod
    def from_frame_table_id(cls, value: str) -> AnimationIdentity:
        match = _FRAME_TABLE_ID.fullmatch(str(value))
        if match is None:
            raise ValueError(f"invalid frame-table animation id: {value!r}")
        return cls(
            family=int(match.group("family")),
            action_type=int(match.group("action")),
        )

    @classmethod
    def from_model_id(cls, value: int) -> AnimationIdentity:
        candidate = abs(int(value))
        if candidate >= 10**MODEL_ANIMATION_DIGITS:
            raise ValueError("model animation id exceeds the nine-digit contract")
        padded = f"{candidate:0{MODEL_ANIMATION_DIGITS}d}"
        return cls(
            family=int(padded[:3]),
            action_type=int(padded[3:]),
        )


@dataclass(frozen=True)
class FrameInterval:
    """Raw frame-table interval with an inclusive start and exclusive end."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if int(self.start) < 0:
            raise ValueError("frame interval start cannot be negative")
        if int(self.end) < int(self.start):
            raise ValueError("frame interval end precedes its start")

    @property
    def duration_frames(self) -> int:
        return int(self.end) - int(self.start)

    @property
    def duration_seconds(self) -> float:
        return self.duration_frames / TAE_FRAME_RATE_HZ

    def contains(self, frame: float) -> bool:
        return float(self.start) <= float(frame) < float(self.end)

    def overlaps(self, lower_frame: float, upper_frame: float) -> bool:
        if float(upper_frame) < float(lower_frame):
            raise ValueError("frame uncertainty interval is reversed")
        return float(lower_frame) < float(self.end) and float(upper_frame) >= float(
            self.start
        )

    def shifted_seconds(self, animation_started_at: float) -> TimeInterval:
        return TimeInterval(
            start=float(animation_started_at) + (float(self.start) / TAE_FRAME_RATE_HZ),
            end=float(animation_started_at) + (float(self.end) / TAE_FRAME_RATE_HZ),
        )

    @classmethod
    def from_site_range(cls, value: object) -> FrameInterval:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"frame-table range must contain two values: {value!r}")
        return cls(start=int(value[0]), end=int(value[1]))


@dataclass(frozen=True)
class TimeInterval:
    """A half-open real-time interval used to align two different animations."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if float(self.end) < float(self.start):
            raise ValueError("time interval end precedes its start")

    def contains_interval(self, other: TimeInterval, *, tolerance_s: float = 0.0) -> bool:
        tolerance = max(0.0, float(tolerance_s))
        return (
            float(self.start) - tolerance <= float(other.start)
            and float(self.end) + tolerance >= float(other.end)
        )


@dataclass(frozen=True)
class CancelWindow:
    kind: str
    regular: FrameInterval | None
    light_equip_load: FrameInterval | None


@dataclass(frozen=True)
class BulletProfile:
    """Static projectile priors attached to one Bullet creation event.

    These values describe the object created by the animation event.  They do
    not prove its live position, direction, wall clearance or eventual hit.
    """

    resolved: bool
    identifiers: tuple[int, ...] = ()
    life_min_s: float = 0.0
    life_max_s: float = 0.0
    distance_min_m: float = 0.0
    distance_max_m: float = 0.0
    initial_speed_min_mps: float = 0.0
    initial_speed_max_mps: float = 0.0
    max_speed_min_mps: float = 0.0
    max_speed_max_mps: float = 0.0
    hit_radius_min_m: float = 0.0
    hit_radius_max_m: float = 0.0
    count_min: float = 0.0
    count_max: float = 0.0
    homing_angle_min_deg: float = 0.0
    homing_angle_max_deg: float = 0.0
    follow_types: tuple[int, ...] = ()
    child_identifiers: tuple[int, ...] = ()


@dataclass(frozen=True)
class ActiveFrameWindow:
    kind: str
    interval: FrameInterval
    poise_damage_min: float = 0.0
    poise_damage_max: float = 0.0
    poise_damage_known: bool = False
    damage_levels: tuple[int, ...] = ()
    bullet_profile: BulletProfile | None = None


@dataclass(frozen=True)
class ToughnessProfile:
    """One raw ToughnessParam row, not a fabricated effective-poise total."""

    identifier: int
    resolved: bool
    correction_rate: float = 0.0
    minimum_poise: float = 0.0
    ignore_multiplier_for_minimum: bool = False
    armour_contribution_multiplier: float = 0.0
    incoming_poise_damage_multiplier: float = 0.0
    incoming_damage_multiplier: float = 0.0
    sp_effect_id: int = 0


@dataclass(frozen=True)
class ActionPoiseWindow:
    """One frame-exact HyperArmour or infinite-poise SuperArmour interval."""

    interval: FrameInterval
    mode: str
    profile: ToughnessProfile | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"hyperarmour", "superarmour"}:
            raise ValueError(f"unsupported action-poise mode: {self.mode!r}")
        if self.mode == "superarmour" and self.profile is not None:
            raise ValueError("SuperArmour cannot carry a finite ToughnessParam")
        if self.mode == "hyperarmour" and self.profile is None:
            raise ValueError("HyperArmour requires a ToughnessParam identity")


@dataclass(frozen=True)
class ActionPoiseState:
    """Trusted action-poise facts at one animation phase.

    Endure is deliberately supplied separately because it is a persistent
    SpEffect, not a ``hyperArmour`` event on every animation performed while
    the buff remains active. ``passive_poise_read_trusted`` prevents the live
    toughness-module value (for example the measured 111 during Flame Spear)
    from masquerading as the action's complete effective poise.
    """

    timing_known: bool
    hyperarmour_active: bool
    superarmour_active: bool
    endure_observed: bool
    endure_active: bool
    passive_poise_read_trusted: bool
    profile_known: bool
    correction_rate: float
    minimum_poise: float
    ignore_multiplier_for_minimum: bool
    armour_contribution_multiplier: float
    incoming_poise_damage_multiplier: float
    incoming_damage_multiplier: float
    weapon_innate_poise_known: bool
    weapon_innate_poise: float
    weapon_poise_contribution: float


@dataclass(frozen=True)
class DodgeCancelState:
    """One shared answer for the model clock and the physical legal gate.

    ``timing_known`` distinguishes a real zero countdown from a missing cancel
    schedule.  ``open_now`` distinguishes the interval after the cancel start
    from both a future cancel and a stale phase beyond the table interval.
    """

    frames_until_open: float
    timing_known: bool
    open_now: bool


# The payload is identical for every frame-table cancel kind.  Keep the old
# public name for compatibility while making the shared meaning explicit.
CancelTimingState = DodgeCancelState


@dataclass(frozen=True)
class AttackTimingState:
    """Exact damage-window facts for one trusted animation phase.

    The two countdowns have different jobs. ``frames_until_active`` tells the
    policy when the next/current hitbox begins. ``frames_until_damage_end``
    reaches the exclusive end of the final current-or-future Attack window, so
    a multi-hit animation cannot be mistaken for recovery during an internal
    gap. ``recovery_lock_frames`` is the measured gap from that final damage
    frame to the regular-load Dodge cancel opening.

    Binary facts keep every zero unambiguous: an unknown clock, a harmless
    animation, an attack before startup, active hitboxes, and true recovery are
    never represented by the same state.
    """

    frames_until_active: float
    frames_until_damage_end: float
    recovery_lock_frames: float
    poise_damage_min: float
    poise_damage_max: float
    timing_known: bool
    active_now: bool
    sequence_remaining: bool
    between_hits_now: bool
    poise_damage_known: bool


@dataclass(frozen=True)
class ReactionRollTimingState:
    """Frame-exact reaction window for one current or future damage interval.

    The safe press interval is derived from the enemy attack window, the
    mandatory roll iframes and a measured request-to-roll-animation delay.  It
    is intentionally phase-local: a zero-frame continuation may be predictable
    from its predecessor even though it is not reactable from the continuation
    animation's own first observed frame.
    """

    timing_known: bool
    attack_window_start: float
    attack_window_end: float
    safe_press_start_frame: float
    safe_press_end_frame: float
    press_now_safe: bool
    wait_for_safe_window: bool
    too_late_for_reaction: bool
    reactable_from_animation_onset: bool
    requires_predecessor_prediction: bool
    requires_contact_prediction: bool


@dataclass(frozen=True)
class BulletTimingState:
    """Frame-exact Bullet creation plus a conservative phase-local forecast.

    A Bullet TAE interval is the creation window, not the projectile's whole
    damaging lifetime. ``inflight_forecast`` only says that a resolved Bullet
    could still exist according to its static lifetime while the source
    animation remains observable.  It is never treated as a confirmed hitbox.
    """

    frames_until_spawn: float
    spawn_window_remaining_frames: float
    inflight_remaining_s: float
    poise_damage_min: float
    poise_damage_max: float
    life_max_s: float
    distance_max_m: float
    travel_budget_max_m: float
    initial_speed_max_mps: float
    max_speed_max_mps: float
    hit_radius_max_m: float
    count_max: float
    homing_angle_max_deg: float
    timing_known: bool
    spawn_now: bool
    sequence_remaining: bool
    inflight_forecast: bool
    params_known: bool
    poise_damage_known: bool
    has_child: bool


@dataclass(frozen=True)
class AnimationFrameData:
    identity: AnimationIdentity
    name: str
    labels: tuple[str, ...]
    categories: tuple[str, ...]
    weapon_ids: tuple[int, ...]
    active_frames: tuple[ActiveFrameWindow, ...]
    action_poise_windows: tuple[ActionPoiseWindow, ...]
    iframes: tuple[FrameInterval, ...]
    optional_iframe_indices: frozenset[int]
    cancels: tuple[CancelWindow, ...]

    @property
    def mandatory_iframes(self) -> tuple[FrameInterval, ...]:
        return tuple(
            interval
            for index, interval in enumerate(self.iframes)
            if index not in self.optional_iframe_indices
        )

    @property
    def optional_iframes(self) -> tuple[FrameInterval, ...]:
        return tuple(
            interval
            for index, interval in enumerate(self.iframes)
            if index in self.optional_iframe_indices
        )

    def cancel(self, kind: str) -> CancelWindow | None:
        wanted = str(kind).casefold()
        return next(
            (item for item in self.cancels if item.kind.casefold() == wanted),
            None,
        )

    def earliest_cancel_frame(
        self,
        kind: str,
        *,
        light_equip_load: bool = False,
    ) -> int | None:
        window = self.cancel(kind)
        if window is None:
            return None
        interval = (
            window.light_equip_load
            if light_equip_load and window.light_equip_load is not None
            else window.regular
        )
        return None if interval is None else int(interval.start)

    def permits_cancel(
        self,
        kind: str,
        *,
        animation_frame: float,
        light_equip_load: bool = False,
    ) -> bool:
        window = self.cancel(kind)
        if window is None:
            return False
        interval = (
            window.light_equip_load
            if light_equip_load and window.light_equip_load is not None
            else window.regular
        )
        return interval is not None and interval.contains(animation_frame)

    def active_time_intervals(
        self,
        *,
        animation_started_at: float,
        kind: str | None = "Attack",
    ) -> tuple[TimeInterval, ...]:
        wanted = None if kind is None else str(kind).casefold()
        return tuple(
            item.interval.shifted_seconds(animation_started_at)
            for item in self.active_frames
            if wanted is None or item.kind.casefold() == wanted
        )

    def iframe_time_intervals(
        self,
        *,
        animation_started_at: float,
        include_optional: bool = False,
    ) -> tuple[TimeInterval, ...]:
        intervals = self.iframes if include_optional else self.mandatory_iframes
        return tuple(
            interval.shifted_seconds(animation_started_at) for interval in intervals
        )

    @classmethod
    def from_site_entry(
        cls,
        frame_table_id: str,
        entry: Mapping[str, Any],
    ) -> AnimationFrameData:
        identity = AnimationIdentity.from_frame_table_id(frame_table_id)
        events = entry.get("events") or {}
        if not isinstance(events, Mapping):
            raise ValueError("frame-table events must be an object")

        active_frames: list[ActiveFrameWindow] = []
        for item in events.get("activeFrames") or ():
            if not isinstance(item, Mapping):
                raise ValueError("active-frame item must be an object")
            attack_data = item.get("attackData") or {}
            if not isinstance(attack_data, Mapping):
                raise ValueError("active-frame attack data must be an object")
            poise_min = attack_data.get("poiseDamageFlatMin")
            poise_max = attack_data.get("poiseDamageFlatMax")
            poise_known = bool(
                attack_data.get("allSourceKeysResolved", False)
                and poise_min is not None
                and poise_max is not None
            )
            raw_bullet = item.get("bulletData") or {}
            if not isinstance(raw_bullet, Mapping):
                raise ValueError("active-frame Bullet data must be an object")
            bullet_profile = None
            if str(item.get("type") or "").casefold() == "bullet":
                resolved = bool(raw_bullet.get("allSourceIdsResolved", False))
                bullet_profile = BulletProfile(
                    resolved=resolved,
                    identifiers=tuple(
                        sorted(int(value) for value in raw_bullet.get("sourceIds", ()))
                    ),
                    life_min_s=_resolved_bullet_float(
                        raw_bullet, "lifeMin", resolved=resolved
                    ),
                    life_max_s=_resolved_bullet_float(
                        raw_bullet, "lifeMax", resolved=resolved
                    ),
                    distance_min_m=_resolved_bullet_float(
                        raw_bullet, "distanceMin", resolved=resolved
                    ),
                    distance_max_m=_resolved_bullet_float(
                        raw_bullet, "distanceMax", resolved=resolved
                    ),
                    initial_speed_min_mps=_resolved_bullet_float(
                        raw_bullet, "initialSpeedMin", resolved=resolved
                    ),
                    initial_speed_max_mps=_resolved_bullet_float(
                        raw_bullet, "initialSpeedMax", resolved=resolved
                    ),
                    max_speed_min_mps=_resolved_bullet_float(
                        raw_bullet, "maxSpeedMin", resolved=resolved
                    ),
                    max_speed_max_mps=_resolved_bullet_float(
                        raw_bullet, "maxSpeedMax", resolved=resolved
                    ),
                    hit_radius_min_m=_resolved_bullet_float(
                        raw_bullet, "hitRadiusMin", resolved=resolved
                    ),
                    hit_radius_max_m=_resolved_bullet_float(
                        raw_bullet, "hitRadiusMax", resolved=resolved
                    ),
                    count_min=_resolved_bullet_float(
                        raw_bullet, "countMin", resolved=resolved
                    ),
                    count_max=_resolved_bullet_float(
                        raw_bullet, "countMax", resolved=resolved
                    ),
                    homing_angle_min_deg=_resolved_bullet_float(
                        raw_bullet, "homingAngleMin", resolved=resolved
                    ),
                    homing_angle_max_deg=_resolved_bullet_float(
                        raw_bullet, "homingAngleMax", resolved=resolved
                    ),
                    follow_types=tuple(
                        sorted(int(value) for value in raw_bullet.get("followTypes", ()))
                    ),
                    child_identifiers=tuple(
                        sorted(
                            int(value)
                            for value in raw_bullet.get("childBulletIds", ())
                        )
                    ),
                )
            active_frames.append(
                ActiveFrameWindow(
                    kind=str(item.get("type") or "Unknown"),
                    interval=FrameInterval.from_site_range(item.get("range")),
                    poise_damage_min=(0.0 if poise_min is None else float(poise_min)),
                    poise_damage_max=(0.0 if poise_max is None else float(poise_max)),
                    poise_damage_known=poise_known,
                    damage_levels=tuple(
                        sorted(
                            int(value)
                            for value in attack_data.get("damageLevels", ())
                        )
                    ),
                    bullet_profile=bullet_profile,
                )
            )

        action_poise_windows: list[ActionPoiseWindow] = []
        for item in events.get("hyperArmour") or ():
            if not isinstance(item, Mapping):
                raise ValueError("action-poise item must be an object")
            interval = FrameInterval.from_site_range(item.get("range"))
            if item.get("super") is True:
                action_poise_windows.append(
                    ActionPoiseWindow(interval=interval, mode="superarmour")
                )
                continue
            if item.get("id") is None:
                raise ValueError(
                    "action-poise item is neither SuperArmour nor parameterized"
                )
            toughness = item.get("toughnessData") or {}
            if not isinstance(toughness, Mapping):
                raise ValueError("ToughnessParam data must be an object")
            resolved = bool(toughness.get("resolved", False))
            action_poise_windows.append(
                ActionPoiseWindow(
                    interval=interval,
                    mode="hyperarmour",
                    profile=ToughnessProfile(
                        identifier=int(item["id"]),
                        resolved=resolved,
                        correction_rate=_resolved_float(
                            toughness, "correctionRate", resolved=resolved
                        ),
                        minimum_poise=_resolved_float(
                            toughness, "minToughness", resolved=resolved
                        ),
                        ignore_multiplier_for_minimum=bool(
                            toughness.get(
                                "ignoreMultiplierForMinimumToughness", False
                            )
                        ),
                        armour_contribution_multiplier=_resolved_float(
                            toughness,
                            "armourContributionMultiplier",
                            resolved=resolved,
                        ),
                        incoming_poise_damage_multiplier=_resolved_float(
                            toughness,
                            "incomingPoiseDamageMultiplier",
                            resolved=resolved,
                        ),
                        incoming_damage_multiplier=_resolved_float(
                            toughness,
                            "incomingDamageMultiplier",
                            resolved=resolved,
                        ),
                        sp_effect_id=int(toughness.get("spEffectId") or 0),
                    ),
                )
            )

        iframes = tuple(
            FrameInterval.from_site_range(value)
            for value in (events.get("iframes") or ())
        )
        optional_indices = frozenset(
            int(item["index"])
            for item in (events.get("optionalIframes") or ())
            if isinstance(item, Mapping) and "index" in item
        )
        if any(index < 0 or index >= len(iframes) for index in optional_indices):
            raise ValueError("optional iframe index is outside the iframe list")

        cancels: list[CancelWindow] = []
        for item in events.get("cancels") or ():
            if not isinstance(item, Mapping):
                raise ValueError("cancel item must be an object")
            ranges = item.get("range") or {}
            if not isinstance(ranges, Mapping):
                raise ValueError("cancel ranges must be an object")
            regular = (
                FrameInterval.from_site_range(ranges["Regular"])
                if "Regular" in ranges
                else None
            )
            light = (
                FrameInterval.from_site_range(ranges["LightEquipLoad"])
                if "LightEquipLoad" in ranges
                else None
            )
            cancels.append(
                CancelWindow(
                    kind=str(item.get("type") or "Unknown"),
                    regular=regular,
                    light_equip_load=light,
                )
            )

        weapon_ids = tuple(
            sorted(
                {
                    int(item["id"])
                    for item in (entry.get("users") or ())
                    if isinstance(item, Mapping)
                    and item.get("type") == "Weapon"
                    and item.get("id") is not None
                }
            )
        )
        return cls(
            identity=identity,
            name=str(entry.get("name") or ""),
            labels=tuple(str(value) for value in (entry.get("labels") or ())),
            categories=tuple(
                str(value) for value in (entry.get("categories") or ())
            ),
            weapon_ids=weapon_ids,
            active_frames=tuple(active_frames),
            action_poise_windows=tuple(action_poise_windows),
            iframes=iframes,
            optional_iframe_indices=optional_indices,
            cancels=tuple(cancels),
        )


def _resolved_float(
    values: Mapping[str, Any],
    key: str,
    *,
    resolved: bool,
) -> float:
    value = values.get(key)
    if resolved and value is None:
        raise ValueError(f"resolved ToughnessParam is missing {key}")
    return 0.0 if value is None else float(value)


def _resolved_bullet_float(
    values: Mapping[str, Any],
    key: str,
    *,
    resolved: bool,
) -> float:
    value = values.get(key)
    if resolved and value is None:
        raise ValueError(f"resolved Bullet is missing {key}")
    return 0.0 if value is None else float(value)


def dodge_cancel_state(
    animation: AnimationFrameData | None,
    *,
    animation_frame: float | None,
) -> DodgeCancelState:
    """Resolve the exact regular-load Dodge window without inventing a phase.

    Idle and the narrow live-proved locomotion set are mechanically open even
    though their table rows are incomplete.  Every other animation requires a
    trusted phase and a real Dodge row.  A missing row is not encoded as an
    apparently-open zero countdown.
    """

    if animation is None:
        return DodgeCancelState(0.0, False, False)
    if (
        animation.name.casefold() == "idle"
        or is_measured_event_open_locomotion_animation_id(
            animation.identity.model_id
        )
    ):
        return DodgeCancelState(0.0, True, True)
    if animation_frame is None:
        return DodgeCancelState(0.0, False, False)
    window = animation.cancel(DODGE_CANCEL_KIND)
    interval = None if window is None else window.regular
    if interval is None:
        return DodgeCancelState(0.0, False, False)
    frame = float(animation_frame)
    return DodgeCancelState(
        frames_until_open=max(0.0, float(interval.start) - frame),
        timing_known=True,
        open_now=interval.contains(frame),
    )


def block_cancel_state(
    animation: AnimationFrameData | None,
    *,
    animation_frame: float | None,
) -> CancelTimingState:
    """Resolve the exact regular-load Block cancel window.

    Unlike Dodge, this is not a generic actionability flag.  It specifically
    describes when the current animation can be cancelled by Block, which is
    the non-buffered timing needed by the light-reset chain.  Missing table or
    phase evidence therefore stays unknown/closed instead of borrowing the
    locomotion exception used by Dodge.
    """

    if animation is None or animation_frame is None:
        return CancelTimingState(0.0, False, False)
    window = animation.cancel(BLOCK_CANCEL_KIND)
    interval = None if window is None else window.regular
    if interval is None:
        return CancelTimingState(0.0, False, False)
    frame = float(animation_frame)
    return CancelTimingState(
        frames_until_open=max(0.0, float(interval.start) - frame),
        timing_known=True,
        open_now=interval.contains(frame),
    )


def attack_timing_state(
    animation: AnimationFrameData | None,
    *,
    animation_frame: float | None,
) -> AttackTimingState:
    """Resolve current/future Attack windows without treating zero as truth.

    Only active-frame rows whose type is exactly ``Attack`` are combat damage
    windows. A trusted table row with no such windows is known harmless. An
    unknown animation or untrusted phase withholds every timing fact.
    """

    unknown = AttackTimingState(
        0.0, 0.0, 0.0, 0.0, 0.0, False, False, False, False, False
    )
    if animation is None or animation_frame is None:
        return unknown
    frame = float(animation_frame)
    windows = tuple(
        item.interval
        for item in animation.active_frames
        if item.kind.casefold() == "attack"
    )
    if not windows:
        return AttackTimingState(
            0.0, 0.0, 0.0, 0.0, 0.0, True, False, False, False, False
        )

    active_now = any(interval.contains(frame) for interval in windows)
    remaining = tuple(interval for interval in windows if float(interval.end) > frame)
    sequence_remaining = bool(remaining)
    past_damage = any(float(interval.end) <= frame for interval in windows)
    future_damage = any(float(interval.start) > frame for interval in windows)
    between_hits_now = bool(not active_now and past_damage and future_damage)
    if active_now:
        frames_until_active = 0.0
    else:
        future_starts = [
            float(interval.start) - frame
            for interval in windows
            if float(interval.start) > frame
        ]
        frames_until_active = min(future_starts, default=0.0)
    frames_until_damage_end = (
        max(float(interval.end) for interval in remaining) - frame
        if remaining
        else 0.0
    )
    dodge = animation.cancel(DODGE_CANCEL_KIND)
    dodge_interval = None if dodge is None else dodge.regular
    recovery_lock_frames = (
        0.0
        if dodge_interval is None
        else max(
            0.0,
            float(dodge_interval.start)
            - max(float(interval.end) for interval in windows),
        )
    )
    attack_windows = tuple(
        item for item in animation.active_frames if item.kind.casefold() == "attack"
    )
    if active_now:
        relevant = tuple(item for item in attack_windows if item.interval.contains(frame))
    else:
        future_start = min(
            (
                float(item.interval.start)
                for item in attack_windows
                if float(item.interval.start) > frame
            ),
            default=None,
        )
        relevant = (
            ()
            if future_start is None
            else tuple(
                item
                for item in attack_windows
                if float(item.interval.start) == future_start
            )
        )
    poise_damage_known = bool(
        relevant and all(item.poise_damage_known for item in relevant)
    )
    poise_damage_min = (
        min(item.poise_damage_min for item in relevant)
        if poise_damage_known
        else 0.0
    )
    poise_damage_max = (
        max(item.poise_damage_max for item in relevant)
        if poise_damage_known
        else 0.0
    )
    return AttackTimingState(
        frames_until_active=max(0.0, frames_until_active),
        frames_until_damage_end=max(0.0, frames_until_damage_end),
        recovery_lock_frames=recovery_lock_frames,
        poise_damage_min=poise_damage_min,
        poise_damage_max=poise_damage_max,
        timing_known=True,
        active_now=active_now,
        sequence_remaining=sequence_remaining,
        between_hits_now=between_hits_now,
        poise_damage_known=poise_damage_known,
    )


def reaction_roll_timing_state(
    attack: AnimationFrameData | None,
    *,
    attack_animation_frame: float | None,
    dodge: AnimationFrameData | None,
    roll_onset_delay_frames: float = V5_ACTIONABLE_ROLL_ONSET_BUDGET_TAE_FRAMES,
    observation_interval_frames: float = V5_OBSERVATION_INTERVAL_TAE_FRAMES,
) -> ReactionRollTimingState:
    """Compute when a roll press can cover the next whole damage window.

    If the enemy window is ``[A, B)``, the mandatory dodge iframe is
    ``[I0, I1)`` and the measured input-to-animation delay is ``d``, a press at
    enemy frame ``p`` is safe exactly when::

        B - d - I1 <= p <= A - d - I0

    Optional talisman/effect iframes are intentionally ignored.  A result that
    is not reactable from this animation's first 50 ms observation may still
    be predictable from a preceding animation; callers must not relabel that
    case as a late reaction roll.
    """

    unknown = ReactionRollTimingState(
        False, 0.0, 0.0, 0.0, 0.0, False, False, False, False, False, False
    )
    if attack is None or dodge is None or attack_animation_frame is None:
        return unknown
    delay = float(roll_onset_delay_frames)
    observation = float(observation_interval_frames)
    if delay < 0.0 or observation < 0.0:
        raise ValueError("reaction-roll timing budgets cannot be negative")
    phase = float(attack_animation_frame)
    attack_windows = sorted(
        (
            item.interval
            for item in attack.active_frames
            if item.kind.casefold() == "attack" and float(item.interval.end) > phase
        ),
        key=lambda item: (item.start, item.end),
    )
    if not attack_windows or not dodge.mandatory_iframes:
        return unknown
    window = attack_windows[0]
    safe_intervals = tuple(
        (float(window.end) - delay - float(iframe.end),
         float(window.start) - delay - float(iframe.start))
        for iframe in dodge.mandatory_iframes
        if (
            float(window.end) - delay - float(iframe.end)
            <= float(window.start) - delay - float(iframe.start)
        )
    )
    if not safe_intervals:
        return ReactionRollTimingState(
            True,
            float(window.start),
            float(window.end),
            0.0,
            0.0,
            False,
            False,
            True,
            False,
            False,
            True,
        )
    containing = tuple(
        item for item in safe_intervals if item[0] <= phase <= item[1]
    )
    future = tuple(item for item in safe_intervals if phase < item[0])
    if containing:
        safe_start, safe_end = max(containing, key=lambda item: item[1])
    elif future:
        safe_start, safe_end = min(future, key=lambda item: item[0])
    else:
        safe_start, safe_end = max(safe_intervals, key=lambda item: item[1])
    reactable = bool(max(item[1] for item in safe_intervals) >= observation)
    press_now_safe = bool(safe_start <= phase <= safe_end)
    wait_for_safe_window = bool(not press_now_safe and phase < safe_start)
    too_late = bool(not press_now_safe and not wait_for_safe_window)
    return ReactionRollTimingState(
        timing_known=True,
        attack_window_start=float(window.start),
        attack_window_end=float(window.end),
        safe_press_start_frame=float(safe_start),
        safe_press_end_frame=float(safe_end),
        press_now_safe=press_now_safe,
        wait_for_safe_window=wait_for_safe_window,
        too_late_for_reaction=too_late,
        reactable_from_animation_onset=reactable,
        requires_predecessor_prediction=not reactable,
        requires_contact_prediction=False,
    )


def bullet_timing_state(
    animation: AnimationFrameData | None,
    *,
    animation_frame: float | None,
) -> BulletTimingState:
    """Resolve Bullet creation without confusing it with melee active frames."""

    unknown = BulletTimingState(
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    if animation is None or animation_frame is None:
        return unknown
    frame = float(animation_frame)
    windows = tuple(
        item for item in animation.active_frames if item.kind.casefold() == "bullet"
    )
    if not windows:
        return BulletTimingState(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        )

    active = tuple(item for item in windows if item.interval.contains(frame))
    future = tuple(item for item in windows if float(item.interval.start) > frame)
    sequence_remaining = bool(active or future)
    if active:
        timing_relevant = active
        frames_until_spawn = 0.0
    elif future:
        next_start = min(float(item.interval.start) for item in future)
        timing_relevant = tuple(
            item for item in future if float(item.interval.start) == next_start
        )
        frames_until_spawn = max(0.0, next_start - frame)
    else:
        timing_relevant = ()
        frames_until_spawn = 0.0
    spawn_window_remaining = (
        max(float(item.interval.end) for item in (*active, *future)) - frame
        if sequence_remaining
        else 0.0
    )

    inflight = tuple(
        item
        for item in windows
        if item.bullet_profile is not None
        and item.bullet_profile.resolved
        and frame >= float(item.interval.start)
        and (frame - float(item.interval.start)) / TAE_FRAME_RATE_HZ
        < item.bullet_profile.life_max_s
    )
    inflight_remaining = max(
        (
            item.bullet_profile.life_max_s
            - (frame - float(item.interval.start)) / TAE_FRAME_RATE_HZ
            for item in inflight
            if item.bullet_profile is not None
        ),
        default=0.0,
    )
    relevant = timing_relevant or inflight
    profiles = tuple(
        item.bullet_profile
        for item in relevant
        if item.bullet_profile is not None
    )
    params_known = bool(profiles and all(profile.resolved for profile in profiles))
    poise_known = bool(
        relevant and all(item.poise_damage_known for item in relevant)
    )
    return BulletTimingState(
        frames_until_spawn=frames_until_spawn,
        spawn_window_remaining_frames=max(0.0, spawn_window_remaining),
        inflight_remaining_s=max(0.0, inflight_remaining),
        poise_damage_min=(
            min(item.poise_damage_min for item in relevant) if poise_known else 0.0
        ),
        poise_damage_max=(
            max(item.poise_damage_max for item in relevant) if poise_known else 0.0
        ),
        life_max_s=(
            max(profile.life_max_s for profile in profiles) if params_known else 0.0
        ),
        distance_max_m=(
            max(profile.distance_max_m for profile in profiles)
            if params_known
            else 0.0
        ),
        travel_budget_max_m=(
            max(
                min(
                    max(0.0, profile.distance_max_m),
                    max(
                        0.0,
                        profile.initial_speed_max_mps,
                        profile.max_speed_max_mps,
                    )
                    * max(0.0, profile.life_max_s),
                )
                for profile in profiles
            )
            if params_known
            else 0.0
        ),
        initial_speed_max_mps=(
            max(profile.initial_speed_max_mps for profile in profiles)
            if params_known
            else 0.0
        ),
        max_speed_max_mps=(
            max(profile.max_speed_max_mps for profile in profiles)
            if params_known
            else 0.0
        ),
        hit_radius_max_m=(
            max(profile.hit_radius_max_m for profile in profiles)
            if params_known
            else 0.0
        ),
        count_max=(
            max(profile.count_max for profile in profiles) if params_known else 0.0
        ),
        homing_angle_max_deg=(
            max(profile.homing_angle_max_deg for profile in profiles)
            if params_known
            else 0.0
        ),
        timing_known=True,
        spawn_now=bool(active),
        sequence_remaining=sequence_remaining,
        inflight_forecast=bool(inflight),
        params_known=params_known,
        poise_damage_known=poise_known,
        has_child=bool(
            profiles and any(profile.child_identifiers for profile in profiles)
        ),
    )


def action_poise_state(
    animation: AnimationFrameData | None,
    *,
    animation_frame: float | None,
    endure_observed: bool,
    endure_active: bool,
    weapon_innate_poise: float | None = None,
) -> ActionPoiseState:
    """Resolve frame poise and the independent Endure SpEffect conservatively."""

    timing_known = animation is not None and animation_frame is not None
    active: tuple[ActionPoiseWindow, ...] = ()
    if timing_known:
        active = tuple(
            item
            for item in animation.action_poise_windows
            if item.interval.contains(float(animation_frame))
        )
    hyper = tuple(item for item in active if item.mode == "hyperarmour")
    super_armour = any(item.mode == "superarmour" for item in active)
    profiles = tuple(
        item.profile for item in hyper if item.profile is not None
    )
    profile_known = bool(profiles and all(item.resolved for item in profiles))
    profile = profiles[0] if len(profiles) == 1 and profile_known else None
    observed = bool(endure_observed)
    endured = bool(endure_active) if observed else False
    passive_trusted = bool(
        timing_known and observed and not active and not endured
    )
    weapon_known = weapon_innate_poise is not None
    weapon_value = 0.0 if weapon_innate_poise is None else float(weapon_innate_poise)
    contribution = (
        weapon_value * profile.correction_rate
        if profile is not None and weapon_known
        else 0.0
    )
    return ActionPoiseState(
        timing_known=timing_known,
        hyperarmour_active=bool(hyper),
        superarmour_active=super_armour,
        endure_observed=observed,
        endure_active=endured,
        passive_poise_read_trusted=passive_trusted,
        profile_known=profile is not None,
        correction_rate=0.0 if profile is None else profile.correction_rate,
        minimum_poise=0.0 if profile is None else profile.minimum_poise,
        ignore_multiplier_for_minimum=(
            False if profile is None else profile.ignore_multiplier_for_minimum
        ),
        armour_contribution_multiplier=(
            0.0 if profile is None else profile.armour_contribution_multiplier
        ),
        incoming_poise_damage_multiplier=(
            0.0 if profile is None else profile.incoming_poise_damage_multiplier
        ),
        incoming_damage_multiplier=(
            0.0 if profile is None else profile.incoming_damage_multiplier
        ),
        weapon_innate_poise_known=weapon_known,
        weapon_innate_poise=weapon_value,
        weapon_poise_contribution=contribution,
    )


@dataclass(frozen=True)
class FrameDataCatalog:
    version: str
    source_url: str
    source_sha256: str
    attacks_source_url: str
    attacks_source_sha256: str
    entries: Mapping[str, AnimationFrameData]
    toughness_source_url: str = ""
    toughness_source_sha256: str = ""
    weapons_source_url: str = ""
    weapons_source_sha256: str = ""
    bullets_source_url: str = ""
    bullets_source_sha256: str = ""
    weapon_poise: Mapping[int, float] | None = None

    def lookup(self, model_animation_id: int) -> AnimationFrameData | None:
        identity = AnimationIdentity.from_model_id(model_animation_id)
        return self.entries.get(identity.frame_table_id)

    def lookup_weapon_innate_poise(self, weapon_id: int | None) -> float | None:
        if weapon_id is None or self.weapon_poise is None:
            return None
        return self.weapon_poise.get(int(weapon_id))

    @classmethod
    def from_compact_json(cls, path: str | Path) -> FrameDataCatalog:
        source = Path(path)
        if source.suffix.casefold() == ".gz":
            with gzip.open(source, "rt", encoding="utf-8") as stream:
                payload = json.load(stream)
        else:
            payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.get("schema") not in {
            "pvpbot_v5_frame_catalog_v1",
            "pvpbot_v5_frame_catalog_v2",
            "pvpbot_v5_frame_catalog_v3",
            "pvpbot_v5_frame_catalog_v4",
            "pvpbot_v5_frame_catalog_v5",
        }:
            raise ValueError("unsupported V5 frame-data catalog schema")
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, Mapping):
            raise ValueError("V5 frame-data catalog entries must be an object")
        entries = {
            str(key): AnimationFrameData.from_site_entry(str(key), value)
            for key, value in raw_entries.items()
        }
        raw_weapon_poise = payload.get("weapon_poise") or {}
        if not isinstance(raw_weapon_poise, Mapping):
            raise ValueError("V5 weapon-poise catalog must be an object")
        weapon_poise: dict[int, float] = {}
        for key, value in raw_weapon_poise.items():
            if not isinstance(value, Mapping) or value.get("innatePoise") is None:
                raise ValueError("V5 weapon-poise entry is malformed")
            weapon_poise[int(key)] = float(value["innatePoise"])
        return cls(
            version=str(payload.get("version") or ""),
            source_url=str(payload.get("source_url") or ""),
            source_sha256=str(payload.get("source_sha256") or ""),
            attacks_source_url=str(payload.get("attacks_source_url") or ""),
            attacks_source_sha256=str(payload.get("attacks_source_sha256") or ""),
            entries=entries,
            toughness_source_url=str(payload.get("toughness_source_url") or ""),
            toughness_source_sha256=str(
                payload.get("toughness_source_sha256") or ""
            ),
            weapons_source_url=str(payload.get("weapons_source_url") or ""),
            weapons_source_sha256=str(
                payload.get("weapons_source_sha256") or ""
            ),
            bullets_source_url=str(payload.get("bullets_source_url") or ""),
            bullets_source_sha256=str(
                payload.get("bullets_source_sha256") or ""
            ),
            weapon_poise=weapon_poise,
        )


def attack_active_frames_fully_iframed(
    *,
    attack: AnimationFrameData,
    attack_animation_started_at: float,
    dodge: AnimationFrameData,
    dodge_animation_started_at: float,
    include_optional_iframes: bool = False,
    timing_tolerance_s: float = 0.0,
) -> bool:
    """Return whether realized dodge iframes cover every realized attack window.

    This deliberately aligns two real animation onsets.  A keyboard request time
    cannot stand in for the dodge animation onset because buffered input may be
    accepted substantially earlier than the actual dodge.
    """

    attack_windows = attack.active_time_intervals(
        animation_started_at=attack_animation_started_at,
        kind="Attack",
    )
    if not attack_windows:
        return False
    iframe_windows = _merge_time_intervals(
        dodge.iframe_time_intervals(
            animation_started_at=dodge_animation_started_at,
            include_optional=include_optional_iframes,
        )
    )
    if not iframe_windows:
        return False
    return all(
        any(
            iframe.contains_interval(
                active,
                tolerance_s=timing_tolerance_s,
            )
            for iframe in iframe_windows
        )
        for active in attack_windows
    )


def _merge_time_intervals(
    intervals: tuple[TimeInterval, ...],
) -> tuple[TimeInterval, ...]:
    if not intervals:
        return ()
    ordered = sorted(intervals, key=lambda item: (item.start, item.end))
    merged: list[TimeInterval] = [ordered[0]]
    for item in ordered[1:]:
        previous = merged[-1]
        if float(item.start) <= float(previous.end) + 1e-12:
            merged[-1] = TimeInterval(
                start=previous.start,
                end=max(previous.end, item.end),
            )
        else:
            merged.append(item)
    return tuple(merged)
