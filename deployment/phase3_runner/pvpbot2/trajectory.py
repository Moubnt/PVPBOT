"""Continuous observed HP ledger. No reward-owner matching, GAE or optimizer.

The caller samples an action from the previous frame, executes it, then passes
the next real frame. Final damage precedes the resolved death boundary. The
opt-in D mode preserves original-life tail damage until a controlled proof.
An interruption creates an untrainable diagnostic record, never a zero-reward
50 ms substitute. Reset observations are kept outside the learning trajectory.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import json
import math
import time
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping

from .async_line_writer import BoundedLineWriter, LineWriterError

LIVE_MODES = frozenset(("combat", "maintenance_live"))
RESET_MODES = frozenset(("reset", "refresh", "positioning", "inactive"))
DEATH_ANIMATION_ID = 60502
HP_MICRO_MAX_GAP_S = .02
HP_ACTORS = ("self", "enemy")
DEATH_CLOCK_QUANTUM_S = 1 / 30
PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM = "denmaps_1.7.0-beta19_20260916_death60502_remaining_hp_v2_floor1"
SAME_WINDOW_REFILL_CLOCK_BRIDGE_VERSION = "same-window-full-refill-one-unavailable-clock-v1"
SAME_WINDOW_FLOOR_CLOCK_BRIDGE_VERSION = "same-window-floor-one-unavailable-clock-v1"
ZERO_PHASE_DEATH_BRACKET_VERSION = "same-window-zero-phase-death-observed-bracket-v1"
FLOOR_ONE_DEATH_PENDING_VERSION = "verified_floor_one_death_pending_next_micro_detection"
POSITIVE_HP_REFILL_PENDING_VERSION = "verified_positive_hp_refill_ahead_pending_next_micro_detection"


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def json_safe(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


class TrajectoryError(RuntimeError):
    pass


def observed_animation_clock(slot: Mapping[str, Any]) -> dict:
    """Keep the actual internal-clock measurement, independently of A/B lag."""
    return {"observed": slot.get("animation_clock_observed") is True,
            "animation_a": slot.get("animation_a"), "animation_b": slot.get("animation_b"),
            "animation_a_observed": (isinstance(slot.get("animation_a"), Integral)
                                     and not isinstance(slot.get("animation_a"), bool)
                                     and "animation_a" not in (slot.get("read_errors") or {})),
            "internal_id": slot.get("animation_internal_id"),
            "elapsed_s": slot.get("animation_elapsed_seconds"),
            "duration_s": slot.get("animation_duration_seconds"),
            "speed": slot.get("animation_speed"),
            "status": slot.get("animation_clock_status"),
            "source": slot.get("animation_clock_source"),
            "read_started": slot.get("read_started", slot.get("sample_started")),
            "sampled_at": slot.get("sample_ended", slot.get("read_ended"))}


def reliable_animation_clock(clock, frame_at: float, *, max_age_s: float = .1) -> bool:
    if not isinstance(clock, dict) or clock.get("observed") is not True:
        return False
    internal = clock.get("internal_id")
    elapsed, duration, stamp = (clock.get(key) for key in ("elapsed_s", "duration_s", "sampled_at"))
    return bool(isinstance(internal, Integral) and not isinstance(internal, bool) and internal >= 0
                and clock.get("status") in (None, "observed")
                and finite(elapsed) and finite(duration) and 0 <= elapsed < duration
                and finite(stamp) and finite(frame_at) and 0 <= frame_at - stamp <= max_age_s)


def self_turn_stumble_onset_proof(before, after, animation_ids: tuple[int, ...]) -> dict | None:
    """Return adjacent, reliable self-clock evidence for one configured onset.

    A/B is deliberately absent from the decision: a single internal animation
    clock identifies one actual instance.  An unavailable predecessor is not
    bridged, so a sparse prefix cannot manufacture an onset.
    """
    if not (before.valid and after.valid and not before.external_gap and not after.external_gap
            and before.mode == after.mode == "combat"):
        return None
    previous, current = before.self_animation_clock, after.self_animation_clock
    if not (reliable_animation_clock(previous, before.sampled_at)
            and reliable_animation_clock(current, after.sampled_at)):
        return None
    previous_id, current_id = previous["internal_id"], current["internal_id"]
    if current_id not in animation_ids:
        return None
    if current_id != previous_id:
        onset_kind = "animation_id_entry"
    elif current["elapsed_s"] < previous["elapsed_s"]:
        onset_kind = "same_id_phase_reset"
    else:
        return None
    return {
        "version": "self_reliable_internal_turn_stumble_onset_v1",
        "actor": "self",
        "onset_kind": onset_kind,
        "animation_id": int(current_id),
        "before": {
            "sample_id": before.sample_id,
            "sampled_at": before.sampled_at,
            "internal_id": int(previous_id),
            "elapsed_s": previous["elapsed_s"],
            "duration_s": previous["duration_s"],
            "source": previous.get("source"),
        },
        "after": {
            "sample_id": after.sample_id,
            "sampled_at": after.sampled_at,
            "internal_id": int(current_id),
            "elapsed_s": current["elapsed_s"],
            "duration_s": current["duration_s"],
            "source": current.get("source"),
        },
    }


@dataclass(frozen=True)
class CombatFrame:
    sample_id: str
    episode_id: str
    sampled_at: float
    self_hp: float | None
    enemy_hp: float | None
    self_max_hp: float | None
    enemy_max_hp: float | None
    valid: bool = True
    mode: str = "combat"
    self_death_animation: bool = False
    enemy_death_animation: bool = False
    external_gap: bool = False
    observation_ref: str | None = None
    self_identity: int | None = None
    enemy_identity: int | None = None
    hp_micro: dict | None = None
    raw_full_hp: tuple[float | None, float | None] | None = None
    raw_full_max_hp: tuple[float | None, float | None] | None = None
    self_animation_clock: dict | None = None
    enemy_animation_clock: dict | None = None
    self_guard_break_context: dict | None = None

    def __post_init__(self):
        if self.self_guard_break_context is not None:
            object.__setattr__(self, "self_guard_break_context", deepcopy(self.self_guard_break_context))
        if self.hp_micro is not None:
            object.__setattr__(self, "hp_micro", deepcopy(self.hp_micro))
        for actor in HP_ACTORS:
            field = actor + "_animation_clock"
            if getattr(self, field) is not None:
                object.__setattr__(self, field, deepcopy(getattr(self, field)))

    @property
    def hp_valid(self) -> bool:
        return bool(self.valid and self.sample_id and self.episode_id and finite(self.sampled_at)
                    and all(finite(hp) and finite(maximum) and maximum > 0 and hp <= maximum
                            for hp, maximum in ((self.self_hp, self.self_max_hp), (self.enemy_hp, self.enemy_max_hp))))

    @property
    def dead(self) -> tuple[bool, bool]:
        micro_dead = (False, False)
        if self.hp_micro is not None:
            _events, micro_dead, reason, _keys = micro_hp_events(None, self, scope="combat")
            if reason is not None:
                micro_dead = (False, False)
        return (bool(micro_dead[0] or self.self_death_animation or (finite(self.self_hp) and self.self_hp <= 0)),
                bool(micro_dead[1] or self.enemy_death_animation or (finite(self.enemy_hp) and self.enemy_hp <= 0)))

    @classmethod
    def from_sample(cls, sample: Mapping[str, Any], *, episode_id: str, sample_id: str | None = None,
                    mode: str, observation_ref: str | None = None, max_slot_age_s: float = .1):
        """Adapt LiveSampler rows; ambiguous generic 'maintenance' is rejected.

        The caller must distinguish reliable living maintenance_live from reset
        or positioning. Death uses actual A or a reliable observed internal
        clock, which can lead A/B. B alone does not confirm death.
        """
        if mode not in LIVE_MODES | RESET_MODES:
            raise ValueError("explicit combat/maintenance_live/reset/refresh/positioning/inactive mode required")
        slots = sample.get("slots", [])
        if len(slots) != 2:
            raise ValueError("exactly local self/opponent slots required")
        end = sample.get("read_ended", sample.get("read_end", sample.get("monotonic")))
        valid = finite(end)
        for slot in slots:
            stamp = slot.get("sample_ended", slot.get("read_ended"))
            valid = valid and slot.get("valid") is True and finite(stamp) and 0 <= end - stamp <= max_slot_age_s

        clocks = tuple(observed_animation_clock(slot) for slot in slots)

        def death(slot, clock):
            return (slot.get("animation_a") == DEATH_ANIMATION_ID or
                    (reliable_animation_clock(clock, end, max_age_s=max_slot_age_s)
                     and clock["internal_id"] == DEATH_ANIMATION_ID))

        raw_hp = tuple(slot.get("hp") for slot in slots)
        raw_max = tuple(slot.get("max_hp") for slot in slots)
        micro = sample.get("hp_micro") if "hp_micro" in sample else None
        hp, maxima = raw_hp, raw_max
        if "hp_micro" in sample and micro is not None:
            # Never substitute ordinary endpoints for malformed/incomplete
            # micro telemetry. Its independent reader can legitimately differ
            # from the older per-slot values in the structured observation.
            micro = micro if isinstance(micro, dict) else {"complete": False, "reason": "malformed_hp_micro"}
            anchors = micro.get("end", {})
            anchors = anchors if isinstance(anchors, dict) else {}
            hp = tuple(anchors.get(actor, {}).get("hp") if isinstance(anchors.get(actor), dict) else None for actor in HP_ACTORS)
            maxima = tuple(anchors.get(actor, {}).get("max_hp") if isinstance(anchors.get(actor), dict) else None for actor in HP_ACTORS)
        from .guard_break_cost import capture_context as guard_break_context
        return cls(sample_id or f"{episode_id}:{sample.get('sequence', end)}", episode_id, end,
                   hp[0], hp[1], maxima[0], maxima[1], bool(valid), mode,
                   death(slots[0], clocks[0]), death(slots[1], clocks[1]), sample.get("external_gap") is True, observation_ref,
                   slots[0].get("local_id"), slots[1].get("local_id"), micro, raw_hp, raw_max, clocks[0], clocks[1],
                   guard_break_context(sample))


@dataclass(frozen=True)
class SampledAction:
    action_id: str
    from_sample_id: str
    sampled_at: float
    sampled_action: tuple[int, ...] | int
    log_probability: float
    actual_mask: tuple[bool, ...]
    policy_version: str | int
    action_dimensions: tuple[int, ...] = (9, 3, 4)
    none_indices: tuple[int, ...] = (0, 0, 0)
    key_log_refs: tuple[str, ...] = ()
    value_estimate: float | None = None

    def __post_init__(self):
        # Copy array/list inputs so downstream arbitration cannot mutate the
        # sampled labels, probabilities or saved masks after the fact.
        raw_action = (self.sampled_action,) if isinstance(self.sampled_action, Integral) else tuple(self.sampled_action)
        if any(not isinstance(v, Integral) or isinstance(v, bool) for v in raw_action):
            raise ValueError("sampled categorical choices must be integers, not rounded floats")
        action = tuple(int(v) for v in raw_action)
        object.__setattr__(self, "sampled_action", action)
        object.__setattr__(self, "actual_mask", tuple(bool(v) for v in self.actual_mask))
        object.__setattr__(self, "action_dimensions", tuple(self.action_dimensions))
        object.__setattr__(self, "none_indices", tuple(self.none_indices))
        object.__setattr__(self, "key_log_refs", tuple(self.key_log_refs))
        if not self.action_id or not self.from_sample_id or not finite(self.sampled_at) or not finite(self.log_probability):
            raise ValueError("action identity, sampling time and finite log probability required")
        if self.log_probability > 1e-6:
            raise ValueError("sampled action log probability cannot be positive")
        dimensions = self.action_dimensions
        if not dimensions or any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0 for n in dimensions):
            raise ValueError("positive action dimensions required")
        if len(action) != len(dimensions) or len(self.none_indices) != len(dimensions) or len(self.actual_mask) != sum(dimensions):
            raise ValueError("action/mask dimensions mismatch")
        offset = 0
        for chosen, none, size in zip(action, self.none_indices, dimensions):
            if not 0 <= chosen < size or not 0 <= none < size or not self.actual_mask[offset + chosen]:
                raise ValueError("sampled action must be permitted by its actual saved mask")
            offset += size

    @property
    def maintenance_none_only(self) -> bool:
        offset = 0
        for chosen, none, size in zip(self.sampled_action, self.none_indices, self.action_dimensions):
            allowed = self.actual_mask[offset:offset + size]
            if chosen != none or sum(allowed) != 1 or not allowed[none]:
                return False
            offset += size
        return True


@dataclass(frozen=True)
class RewardConfig:
    damage_dealt_weight: float = 1.0
    damage_taken_weight: float = 1.0
    normalize_by_max_hp: bool = True
    win_bonus: float = 0.0
    loss_bonus: float = 0.0
    simultaneous_death_bonus: float = 0.0
    verified_mod_terminal_settlement: bool = False
    mechanism_id: str | None = None
    # Optional request cost in the same units as the normalized/raw HP reward.
    # Never inferred from iframe overlap, animation outcome, distance or healing.
    roll_request_cost: float = 0.0
    # Opt-in cost for a verified, actual self animation onset.  The caller
    # supplies exact IDs from a separately verified live probe; no IDs are
    # inferred from A/B or embedded in this generic ledger.
    turn_stumble_onset_cost: float = 0.0
    turn_stumble_animation_ids: tuple[int, ...] = ()
    frame_wait_cost_per_second: float = 0.0
    rolling_roll_request_cost: float = 0.0
    rolling_roll_request_cost_scope: str = "any_rolling"
    far_distance_cost_hp_per_second: float = 0.0
    attack_whiff_cost_hp: float = 0.0
    damage_reward_shaping: dict | None = None
    guard_break_cost_hp: float = 0.0
    spacing_band_cost_hp_per_second: float = 0.0
    spacing_band_lower_m: float = 4.0
    spacing_band_upper_m: float = 4.5
    spacing_band_ramp_m: float = 1.5

    def __post_init__(self):
        from .damage_reward_shaping import validate as validate_damage_shaping
        validate_damage_shaping(self.damage_reward_shaping)
        from .guard_break_cost import validate_coefficient as validate_guard_break_cost
        validate_guard_break_cost(self.guard_break_cost_hp)
        from .combat_preferences import CombatPreferenceConfig
        CombatPreferenceConfig(spacing_band_cost_per_second=self.spacing_band_cost_hp_per_second,
            spacing_band_lower_m=self.spacing_band_lower_m, spacing_band_upper_m=self.spacing_band_upper_m,
            spacing_band_ramp_m=self.spacing_band_ramp_m)
        if any(not finite(getattr(self, field)) for field in
               ("damage_dealt_weight", "damage_taken_weight", "win_bonus", "loss_bonus", "simultaneous_death_bonus")):
            raise ValueError("reward weights must be finite")
        if self.damage_dealt_weight < 0 or self.damage_taken_weight < 0:
            raise ValueError("damage weights must be nonnegative; taken damage is subtracted")
        if not finite(self.roll_request_cost) or not 0 <= self.roll_request_cost <= .05:
            raise ValueError("roll_request_cost must be finite and in [0,.05]")
        for name in ('far_distance_cost_hp_per_second','attack_whiff_cost_hp'):
            if not finite(getattr(self,name)) or getattr(self,name)<0:
                raise ValueError(name+' must be finite and nonnegative')
        from .frame_wait_cost import validate_coefficient
        validate_coefficient(self.frame_wait_cost_per_second)
        from .rolling_roll_request_cost import (validate_coefficient as validate_rolling_roll_coefficient,
                                                validate_scope_name as validate_rolling_roll_scope_name)
        validate_rolling_roll_coefficient(self.rolling_roll_request_cost)
        validate_rolling_roll_scope_name(self.rolling_roll_request_cost_scope)
        if not finite(self.turn_stumble_onset_cost) or not 0 <= self.turn_stumble_onset_cost <= 1:
            raise ValueError("turn_stumble_onset_cost must be finite and in [0,1]")
        ids = self.turn_stumble_animation_ids
        if not isinstance(ids, tuple) or any(not isinstance(value, Integral) or isinstance(value, bool) or value <= 0
                                             for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("turn_stumble_animation_ids must be a tuple of unique positive animation IDs")
        if self.turn_stumble_onset_cost and not ids:
            raise ValueError("turn_stumble_onset_cost requires verified nonempty turn_stumble_animation_ids")
        if not isinstance(self.verified_mod_terminal_settlement, bool):
            raise ValueError("verified_mod_terminal_settlement must be an explicit boolean")
        if self.mechanism_id is not None and (not isinstance(self.mechanism_id, str) or not self.mechanism_id.strip()):
            raise ValueError("mechanism_id must be a nonempty identifier when supplied")
        if self.verified_mod_terminal_settlement and self.mechanism_id is None:
            raise ValueError("verified mod terminal settlement requires an explicit mechanism_id")


@dataclass(frozen=True)
class DeathBoundaryConfig:
    """Opt-in delayed final adjudication; max_tail_s is a fault bound."""
    mode: str = "first_death"
    max_tail_s: float = 20.0
    threat_coverage_id: str | None = None

    def __post_init__(self):
        if self.mode not in ("first_death", "drain_original_lives"):
            raise ValueError("unknown death boundary mode")
        if not finite(self.max_tail_s) or self.max_tail_s <= 0:
            raise ValueError("max_tail_s must be finite and positive")
        if self.threat_coverage_id is not None and (not isinstance(self.threat_coverage_id, str) or not self.threat_coverage_id.strip()):
            raise ValueError("threat_coverage_id must be a nonempty identifier")
        if self.mode == "drain_original_lives" and self.threat_coverage_id is None:
            raise ValueError("drain_original_lives requires explicit threat_coverage_id")


@dataclass(frozen=True)
class DrainProof:
    """References to already observed, same-round control/exit evidence.

    The caller owns physical verification and receipt timing. This transport-
    free ledger checks exact episode/frame ownership and required references.
    A node's quiet proof covers disabled inputs, actual release, cancellation
    of pending requests, and disabled maintenance; it is not a status claim.
    """
    proof_id: str
    episode_id: str
    observed_through: float
    input_quiet_proofs: dict[str, str]
    death_complete_proofs: dict[str, str]
    threat_coverage_id: str
    threat_clear_proof_id: str
    sample_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "input_quiet_proofs", deepcopy(self.input_quiet_proofs))
        object.__setattr__(self, "death_complete_proofs", deepcopy(self.death_complete_proofs))


@dataclass(frozen=True)
class HPEvent:
    actor: str
    kind: str  # damage or healing; no animation/decision owner inference
    amount: float
    max_hp: float
    interval_start: float
    interval_end: float
    scope: str  # combat, unassigned_gap, reset
    source: str = "control_endpoints"
    identity: int | None = None
    event_sequence: int | None = None
    proof: dict | None = None


@dataclass(frozen=True)
class FrozenHumanMiss:
    """A sampled proposal denied before dispatch. The HP edge is still observed."""
    action_id: str
    source_sequence: int
    next_sequence: int
    read_ended: float
    checked_at: float
    actual_request_submitted: bool = False

    def matches(self, before, after, action, max_gap_s):
        return (self.actual_request_submitted is False and self.action_id == action.action_id
                and self.next_sequence == self.source_sequence + 1
                and before.sample_id == f'{before.episode_id}:{self.source_sequence}'
                and after.sample_id == f'{before.episode_id}:{self.next_sequence}'
                and before.mode == after.mode == 'combat'
                and finite(self.read_ended) and self.read_ended == after.sampled_at
                and finite(self.checked_at) and 0 <= self.checked_at - self.read_ended <= max_gap_s
                and before.sampled_at <= action.sampled_at <= self.checked_at)


@dataclass(frozen=True)
class Transition:
    transition_id: str
    before: CombatFrame
    after: CombatFrame
    action: SampledAction
    hp_events: tuple[HPEvent, ...]
    reward: float | None
    trainable: bool
    terminated: bool = False
    truncated: bool = False
    boundary_kind: str | None = None
    interruption_reason: str | None = None
    outcome: str | None = None
    terminal_hp_incomplete: bool = False
    terminal_hp_pending: tuple[bool, bool] = (False, False)
    terminal_hp_pending_proofs: dict[str, dict] | None = None
    dead_latched: tuple[bool, bool] = (False, False)
    newly_dead: tuple[bool, bool] = (False, False)
    boundary_pending: str | None = None
    round_phase: str = "combat"
    effective_original_life_hp: tuple[float | None, float | None] | None = None
    drain_proof_id: str | None = None
    drain_proof: DrainProof | None = None
    reward_before_roll_request_cost: float | None = None
    roll_request_cost_applied: float = 0.0
    reward_before_rolling_roll_request_cost: float | None = None
    rolling_roll_request_cost_applied: float = 0.0
    rolling_roll_request_cost_proof: dict | None = None
    reward_before_turn_stumble_onset_cost: float | None = None
    turn_stumble_onset_cost_applied: float = 0.0
    turn_stumble_onset_proof: dict | None = None
    reward_before_guard_break_cost: float | None = None
    guard_break_cost_applied: float = 0.0
    guard_break_equivalent_hp: float = 0.0
    guard_break_onset_proof: dict | None = None
    reward_before_frame_wait_cost: float | None = None
    frame_wait_cost_applied: float = 0.0
    frame_wait_cost_proof: dict | None = None
    reward_before_combat_preference_cost: float | None = None
    combat_preference_cost_applied: float = 0.0
    combat_preference_audit: tuple[dict, ...] = ()
    damage_reward_shaping_adjustment: float = 0.0
    damage_reward_shaping_audit: tuple[dict, ...] = ()
    frozen_human_miss: FrozenHumanMiss | None = None
    frozen_human_jitter: dict | None = None

    @property
    def elapsed_s(self):
        return self.after.sampled_at - self.before.sampled_at if finite(self.after.sampled_at) and finite(self.before.sampled_at) else None

    def to_dict(self):
        record = asdict(self)
        if self.frozen_human_miss is None:
            del record['frozen_human_miss']
        if self.frozen_human_jitter is None:
            del record['frozen_human_jitter']
        return record


def hp_events(before: CombatFrame, after: CombatFrame, *, scope: str) -> tuple[HPEvent, ...]:
    """Observed endpoint losses/gains, once per edge; healing is never damage."""
    if not before.hp_valid or not after.hp_valid:
        return ()
    events = []
    for actor in ("self", "enemy"):
        old = max(0.0, getattr(before, actor + "_hp"))
        new = max(0.0, getattr(after, actor + "_hp"))
        if old != new:
            events.append(HPEvent(actor, "damage" if old > new else "healing", abs(old - new),
                                  getattr(before, actor + "_max_hp"), before.sampled_at, after.sampled_at, scope))
    return tuple(events)


def _micro_anchor_error(frame: CombatFrame, actor: str, anchor, boundary, *, endpoint=False):
    if not isinstance(anchor, dict) or anchor.get("valid") is not True:
        return "hp_micro_invalid_anchor"
    identity = anchor.get("identity")
    if (not isinstance(identity, Integral) or isinstance(identity, bool)
            or identity != getattr(frame, actor + "_identity")):
        return "hp_micro_identity_mismatch"
    hp, maximum, at = (anchor.get(key) for key in ("hp", "max_hp", "at"))
    if not (finite(hp) and finite(maximum) and 0 <= hp <= maximum and maximum > 0
            and maximum == getattr(frame, actor + "_max_hp")):
        return "hp_micro_invalid_hp_or_maximum"
    if not finite(at) or not finite(boundary) or not 0 <= boundary - at <= HP_MICRO_MAX_GAP_S + 1e-9:
        return "hp_micro_stale_or_future_anchor"
    if endpoint and hp != getattr(frame, actor + "_hp"):
        return "hp_micro_endpoint_mismatch"
    return None


def micro_baseline_error(frame: CombatFrame):
    """A new episode needs a fresh micro end anchor, not a pre-episode window."""
    data = frame.hp_micro
    if data is None:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("end"), dict):
        return "hp_micro_missing_end_anchor"
    if data.get("source_error"):
        return "hp_micro_source_failed"
    identities = (frame.self_identity, frame.enemy_identity)
    if (any(not isinstance(value, Integral) or isinstance(value, bool) or not 0 < value < 2**64 - 1 for value in identities)
            or identities[0] == identities[1]):
        return "hp_micro_invalid_pair_identity"
    if not isinstance(data.get("stream_id"), str) or not data["stream_id"]:
        return "hp_micro_missing_stream_identity"
    if (not finite(data.get("through_at")) or abs(data["through_at"] - frame.sampled_at) > 1e-9
            or not finite(data.get("watermark_at")) or data["watermark_at"] <= frame.sampled_at):
        return "hp_micro_unpublished_endpoint"
    for actor in HP_ACTORS:
        reason = _micro_anchor_error(frame, actor, data["end"].get(actor), frame.sampled_at, endpoint=True)
        if reason:
            return reason
    return None


def micro_hp_events(before: CombatFrame | None, after: CombatFrame, *, scope: str):
    """Validate an owned (from, through] micro window; never repair missing HP.

    For dead-property inspection, before=None still checks this window's entire
    local chain. The recorder also checks exact continuity with the prior end.
    Returns events, observed-zero flags, error, and globally deduplicable keys.
    """
    def reject(reason):
        return (), (False, False), reason, ()

    data = after.hp_micro
    if not isinstance(data, dict):
        return reject("hp_micro_missing_window")
    if data.get("complete") is not True:
        return reject("hp_micro_incomplete_window")
    reason = micro_baseline_error(after)
    if reason:
        return reject(reason)
    begin, end = data.get("from_at"), data.get("through_at")
    if not finite(begin) or not finite(end) or not begin < end:
        return reject("hp_micro_invalid_interval")
    if before is not None:
        if abs(begin - before.sampled_at) > 1e-9:
            return reject("hp_micro_interval_does_not_follow_previous_frame")
        if before.hp_micro is None or micro_baseline_error(before):
            return reject("hp_micro_missing_previous_anchor")
        if data["stream_id"] != before.hp_micro.get("stream_id"):
            return reject("hp_micro_stream_changed")
    gap = data.get("max_gap_s")
    limit = data.get("max_gap_limit_s")
    if (not finite(gap) or not finite(limit) or not 0 < limit <= HP_MICRO_MAX_GAP_S
            or not 0 <= gap <= limit + 1e-9):
        return reject("hp_micro_sampling_gap")
    if data.get("source_error") or data.get("invalid_ranges") or data.get("reasons"):
        return reject("hp_micro_conflicting_complete_claim")
    start = data.get("start")
    if not isinstance(start, dict) or not isinstance(data.get("events"), list):
        return reject("hp_micro_malformed_window")
    current, maxima, identities, actor_times = {}, {}, {}, {}
    for actor in HP_ACTORS:
        anchor = start.get(actor)
        reason = _micro_anchor_error(after, actor, anchor, begin)
        if reason:
            return reject(reason)
        if before is not None:
            previous = before.hp_micro["end"][actor]
            if any(anchor.get(key) != previous.get(key) for key in ("hp", "max_hp", "identity", "at", "sample_sequence")):
                return reject("hp_micro_start_does_not_match_previous_end")
        current[actor], maxima[actor], identities[actor], actor_times[actor] = (
            anchor["hp"], anchor["max_hp"], anchor["identity"], anchor["at"])
    events, keys, zero_actors = [], [], set()
    seen_times = set()
    previous_event_at, previous_event_seq = begin, -1
    for event in data["events"]:
        if not isinstance(event, dict):
            return reject("hp_micro_malformed_event")
        actor, at, seq = event.get("actor"), event.get("at"), event.get("event_seq")
        if actor not in HP_ACTORS:
            return reject("hp_micro_unknown_actor")
        if not finite(at) or not begin < at <= end or at < previous_event_at or at <= actor_times[actor]:
            return reject("hp_micro_event_outside_interval_or_order")
        if (actor, at) in seen_times or not isinstance(seq, Integral) or isinstance(seq, bool) or seq <= previous_event_seq:
            return reject("hp_micro_duplicate_or_unordered_event")
        if event.get("identity") != identities[actor] or event.get("max_hp") != maxima[actor]:
            return reject("hp_micro_event_identity_or_maximum_changed")
        old, new = event.get("old"), event.get("new")
        if not (finite(old) and finite(new) and 0 <= old <= maxima[actor] and 0 <= new <= maxima[actor]
                and old != new and old == current[actor]):
            return reject("hp_micro_broken_hp_chain")
        prior_at = event.get("previous_sample_at")
        if (not finite(prior_at) or not actor_times[actor] <= prior_at < at
                or at - prior_at > limit + 1e-9 or event.get("reliable_interval") is not True):
            return reject("hp_micro_unreliable_event_interval")
        kind = "damage" if old > new else "healing"
        if event.get("kind", kind) != kind:
            return reject("hp_micro_event_kind_mismatch")
        # An automatic heal/new-life hit after this actor's observed zero does
        # not belong to its previous life. Preserve it as untrained evidence.
        event_scope = "post_terminal" if actor in zero_actors and scope == "combat" else scope
        events.append(HPEvent(actor, kind, abs(old - new), maxima[actor], prior_at, at,
                              event_scope, "hp_micro", identities[actor], int(seq)))
        if new == 0:
            zero_actors.add(actor)
        current[actor], actor_times[actor] = new, at
        previous_event_at, previous_event_seq = at, int(seq)
        seen_times.add((actor, at))
        keys.append((data["stream_id"], int(seq)))
    for actor in HP_ACTORS:
        endpoint = data["end"][actor]
        if current[actor] != endpoint["hp"] or actor_times[actor] > endpoint["at"]:
            return reject("hp_micro_events_do_not_reach_end_anchor")
    return tuple(events), tuple(actor in zero_actors for actor in HP_ACTORS), None, tuple(keys)


def _floor_refill_after_one_unavailable_clock(before: CombatFrame, after: CombatFrame, actor: str,
                                             previous: Transition | None, penultimate: Transition | None,
                                             config: RewardConfig, max_gap_s: float):
    """One exact measured-clock gap, never a search through arbitrary history.

    The refill transition and its one intervening HP-only transition must have
    already been recorded as trainable. This does not interpolate that missing
    clock or revisit either transition's reward. A real HP/identity/time gap is
    still an external fault; only the current reliable new death can settle 1.
    """
    if (config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
            or previous is None or penultimate is None):
        return None
    missing = getattr(before, actor+"_animation_clock")
    if (not isinstance(missing, dict) or missing.get("observed") is not False
            or missing.get("status") != "unavailable" or missing.get("internal_id") is not None
            or missing.get("elapsed_s") is not None or missing.get("duration_s") is not None):
        return None
    index = HP_ACTORS.index(actor)
    if any(not t.trainable or t.boundary_kind is not None or t.terminated or t.truncated
           or t.terminal_hp_incomplete or t.dead_latched[index] for t in (penultimate, previous)):
        return None
    if (previous.after != before or penultimate.after != previous.before
            or previous.action.policy_version != penultimate.action.policy_version):
        return None
    origin, refilled = penultimate.before, penultimate.after
    frames = (origin, refilled, before, after)
    if any(not f.hp_valid or f.mode != "combat" or f.external_gap or f.episode_id != after.episode_id for f in frames):
        return None
    for left, right in zip(frames, frames[1:]):
        if (not 0 < right.sampled_at-left.sampled_at <= max_gap_s
                or micro_hp_events(left, right, scope="combat")[2] is not None):
            return None
    if any(f.dead[index] for f in frames[:-1]):
        return None
    raw = refilled.hp_micro["events"]
    if (len(raw) != 2 or any(e["actor"] != actor for e in raw)
            or not raw[0]["old"] > 1 or raw[0]["new"] != 1
            or raw[1]["old"] != 1 or raw[1]["new"] != raw[1]["max_hp"]
            or before.hp_micro["events"] or after.hp_micro["events"]
            or any(getattr(f, actor+"_hp") != raw[1]["max_hp"] for f in frames[1:])):
        return None
    anchor, current = (getattr(f, actor+"_animation_clock") for f in (refilled, after))
    # An observed but inconsistent, stale, restarted, or different animation
    # does not qualify as the single missing clock. A/B cannot enable this path.
    if (not reliable_animation_clock(anchor, refilled.sampled_at)
            or anchor["internal_id"] == DEATH_ANIMATION_ID or anchor.get("speed") != 1.0
            or missing.get("speed") != 1.0 or not finite(missing.get("sampled_at"))
            or not 0 <= before.sampled_at-missing["sampled_at"] <= .1
            or not reliable_animation_clock(current, after.sampled_at)
            or current["internal_id"] != DEATH_ANIMATION_ID or current.get("speed") != 1.0
            or not anchor["sampled_at"] < missing["sampled_at"] < current["sampled_at"]):
        return None
    edge = raw[1]
    duration = after.sampled_at-before.sampled_at
    bridge_duration = before.sampled_at-refilled.sampled_at
    onset = current["sampled_at"]-current["elapsed_s"]
    late_allowance = duration + DEATH_CLOCK_QUANTUM_S
    age_limit = bridge_duration + duration + DEATH_CLOCK_QUANTUM_S
    # Keep the existing current-window phase and refill-to-onset quantum
    # bounds. Only the observation-delay bound accounts for the one actual
    # intervening interval; it is not a longer global timeout or guessed phase.
    if (current["elapsed_s"] > duration + DEATH_CLOCK_QUANTUM_S + 1e-9
            or not 0 <= current["sampled_at"]-edge["at"] <= age_limit + 1e-9
            or not edge["previous_sample_at"]-DEATH_CLOCK_QUANTUM_S-1e-9 <= onset <= edge["at"]+late_allowance+1e-9
            or onset < anchor["sampled_at"]-DEATH_CLOCK_QUANTUM_S-1e-9):
        return None
    proof = dict(measurement="verified_mod_effective_remaining_hp", mechanism_id=config.mechanism_id,
        variant="death_floor_one_refilled_before_one_unavailable_clock",
        measurement_scope="original_life_terminal_adjustment_not_raw_HP_chain",
        death_onset_evidence="internal_clock_edge_with_one_explicit_unavailable_sample",
        observed_onset_interval=[anchor["sampled_at"], current["sampled_at"]], observed_zero=False,
        stream_id=after.hp_micro["stream_id"],
        settlement_id=f"{after.episode_id}:{after.hp_micro['stream_id']}:{edge['event_seq']}:{actor}",
        raw_micro_event=deepcopy(edge), before_clock=deepcopy(anchor), after_clock=deepcopy(current),
        unavailable_clock=deepcopy(missing), unavailable_clock_interpolated=False,
        from_at=before.sampled_at, through_at=after.sampled_at, onset_estimate_at=onset,
        clock_quantum_s=DEATH_CLOCK_QUANTUM_S, onset_late_allowance_s=late_allowance,
        observed_death_delay_after_refill_s=current["sampled_at"]-edge["at"], refill_age_limit_s=age_limit,
        control_interval_s=duration, intervening_control_interval_s=bridge_duration,
        evidence_from_at=origin.sampled_at, evidence_through_at=before.sampled_at,
        previously_recorded_transition=penultimate.transition_id,
        intervening_recorded_transition=previous.transition_id,
        evidence_sample_ids=[f.sample_id for f in frames],
        evidence_observation_refs=[f.observation_ref for f in frames],
        prior_raw_events=deepcopy(raw), prior_observation_ref=refilled.observation_ref,
        unavailable_observation_ref=before.observation_ref,
        observed_damage_already_recorded=True, prior_raw_healing_unchanged=True,
        raw_before_hp=getattr(before, actor+"_hp"), raw_after_hp=getattr(after, actor+"_hp"),
        logical_old=1, logical_new=0, original_life_remaining=1)
    return HPEvent(actor, "damage", 1, edge["max_hp"], before.sampled_at, after.sampled_at,
                   "combat", "terminal_settlement", edge["identity"], edge["event_seq"], proof)


def _full_refill_before_two_unavailable_clocks(before: CombatFrame, after: CombatFrame, actor: str,
                                             previous: Transition | None, penultimate: Transition | None,
                                             config: RewardConfig, max_gap_s: float):
    """Settle one exact consumed refill, with two explicit missing clocks.

    The reliable death onset must coincide with the original micro refill
    bracket. This is an original-life adjustment, not a sampled zero, reward
    for healing, phase repair, or a search through earlier transitions.
    """
    if (config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
            or previous is None or penultimate is None):
        return None
    index = HP_ACTORS.index(actor)
    if any(not t.trainable or t.boundary_kind is not None or t.terminated or t.truncated
           or t.terminal_hp_incomplete or any(t.terminal_hp_pending) or t.dead_latched[index]
           for t in (penultimate, previous)):
        return None
    if (previous.after != before or penultimate.after != previous.before
            or previous.action.policy_version != penultimate.action.policy_version):
        return None
    origin, refilled = penultimate.before, penultimate.after
    frames = (origin, refilled, before, after)
    if any(not f.hp_valid or f.mode != "combat" or f.external_gap or f.episode_id != after.episode_id
           for f in frames) or any(f.dead[index] for f in frames[:-1]):
        return None
    for transition in (penultimate, previous):
        if (transition.action.from_sample_id != transition.before.sample_id
                or not transition.before.sampled_at <= transition.action.sampled_at <= transition.after.sampled_at):
            return None
    for left, right in zip(frames, frames[1:]):
        if (not 0 < right.sampled_at-left.sampled_at <= min(max_gap_s, .075)
                or micro_hp_events(left, right, scope="combat")[2] is not None):
            return None
    raw = refilled.hp_micro["events"]
    if (len(raw) != 1 or raw[0]["actor"] != actor
            or not 0 < raw[0]["old"] < raw[0]["new"] == raw[0]["max_hp"]
            or before.hp_micro["events"] or after.hp_micro["events"]
            or any(getattr(f, actor+"_hp") != raw[0]["max_hp"] for f in frames[1:])):
        return None
    anchor, current = (getattr(f, actor+"_animation_clock") for f in (origin, after))
    missing = [getattr(f, actor+"_animation_clock") for f in (refilled, before)]
    if (not reliable_animation_clock(anchor, origin.sampled_at)
            or anchor["internal_id"] == DEATH_ANIMATION_ID or anchor.get("speed") != 1.0
            or not reliable_animation_clock(current, after.sampled_at)
            or current["internal_id"] != DEATH_ANIMATION_ID or current.get("speed") != 1.0):
        return None
    for frame, clock in zip((refilled, before), missing):
        if (not isinstance(clock, dict) or clock.get("observed") is not False
                or clock.get("status") != "unavailable" or clock.get("internal_id") is not None
                or clock.get("elapsed_s") is not None or clock.get("duration_s") is not None
                or clock.get("speed") != 1.0 or not finite(clock.get("sampled_at"))
                or not 0 <= frame.sampled_at-clock["sampled_at"] <= .1):
            return None
    if not anchor["sampled_at"] < missing[0]["sampled_at"] < missing[1]["sampled_at"] < current["sampled_at"]:
        return None
    edge = raw[0]
    onset = current["sampled_at"]-current["elapsed_s"]
    evidence_span = after.sampled_at-origin.sampled_at
    age_limit = evidence_span + DEATH_CLOCK_QUANTUM_S
    if (current["elapsed_s"] > age_limit + 1e-9
            or not 0 <= current["sampled_at"]-edge["at"] <= age_limit + 1e-9
            or not edge["previous_sample_at"]-DEATH_CLOCK_QUANTUM_S-1e-9 <= onset <= edge["at"]+DEATH_CLOCK_QUANTUM_S+1e-9
            or onset < anchor["sampled_at"]-DEATH_CLOCK_QUANTUM_S-1e-9):
        return None
    proof = dict(measurement="verified_mod_effective_remaining_hp", mechanism_id=config.mechanism_id,
        variant="full_refill_before_two_explicit_unavailable_clocks",
        measurement_scope="original_life_terminal_adjustment_not_raw_HP_chain",
        death_onset_evidence="internal_clock_edge_with_two_explicit_unavailable_samples",
        observed_onset_interval=[anchor["sampled_at"], current["sampled_at"]], observed_zero=False,
        stream_id=after.hp_micro["stream_id"],
        settlement_id=f"{after.episode_id}:{after.hp_micro['stream_id']}:{edge['event_seq']}:{actor}",
        raw_micro_event=deepcopy(edge), before_clock=deepcopy(anchor), after_clock=deepcopy(current),
        unavailable_clocks=deepcopy(missing), unavailable_clock_interpolated=False,
        from_at=before.sampled_at, through_at=after.sampled_at, onset_estimate_at=onset,
        clock_quantum_s=DEATH_CLOCK_QUANTUM_S, onset_late_allowance_s=DEATH_CLOCK_QUANTUM_S,
        observed_death_delay_after_refill_s=current["sampled_at"]-edge["at"], refill_age_limit_s=age_limit,
        evidence_from_at=origin.sampled_at, evidence_through_at=before.sampled_at,
        previously_recorded_transition=penultimate.transition_id, intervening_recorded_transition=previous.transition_id,
        evidence_sample_ids=[f.sample_id for f in frames], evidence_observation_refs=[f.observation_ref for f in frames],
        prior_raw_healing_unchanged=True, prior_hp_rewards_unchanged=True,
        raw_before_hp=getattr(before, actor+"_hp"), raw_after_hp=getattr(after, actor+"_hp"),
        logical_old=edge["old"], logical_new=0, original_life_remaining=edge["old"])
    return HPEvent(actor, "damage", edge["old"], edge["max_hp"], before.sampled_at, after.sampled_at,
                   "combat", "terminal_settlement", edge["identity"], edge["event_seq"], proof)


def _same_window_refill_after_one_unavailable_clock(before: CombatFrame, after: CombatFrame, actor: str,
                                                   previous: Transition | None, config: RewardConfig,
                                                   max_gap_s: float):
    """Use one consumed non-death anchor without repairing the missing clock.

    This only adds onset evidence to the existing same-window full-refill or
    measured floor-one mechanism. No HP event is borrowed from history or
    measured twice; a floor endpoint alone does not identify death.
    """
    if config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM or previous is None:
        return None
    missing = getattr(before, actor + "_animation_clock")
    if (not isinstance(missing, dict) or missing.get("observed") is not False
            or missing.get("status") != "unavailable" or missing.get("internal_id") is not None
            or missing.get("elapsed_s") is not None or missing.get("duration_s") is not None
            or missing.get("speed") != 1.0):
        return None
    index = HP_ACTORS.index(actor)
    if (not previous.trainable or previous.boundary_kind is not None or previous.terminated or previous.truncated
            or previous.terminal_hp_incomplete or any(previous.terminal_hp_pending)
            or previous.dead_latched[index] or previous.after != before):
        return None
    origin = previous.before
    frames = (origin, before, after)
    if any(not f.hp_valid or f.mode != "combat" or f.external_gap or f.episode_id != after.episode_id for f in frames):
        return None
    if previous.action.from_sample_id != origin.sample_id or not origin.sampled_at <= previous.action.sampled_at <= before.sampled_at:
        return None
    for left, right in zip(frames, frames[1:]):
        if (not 0 < right.sampled_at - left.sampled_at <= min(max_gap_s, .075)
                or micro_hp_events(left, right, scope="combat")[2] is not None):
            return None
    if (origin.dead[index] or before.dead[index]
            or any(e["actor"] == actor for e in before.hp_micro["events"])):
        return None
    actor_edges = [e for e in after.hp_micro["events"] if e["actor"] == actor]
    heals = [e for e in actor_edges if e["new"] > e["old"]]
    full_refill = (len(heals) == 1 and 0 < heals[0]["old"] < heals[0]["new"] == heals[0]["max_hp"])
    floor_one = (not heals and actor_edges and actor_edges[-1]["old"] > 1
                 and actor_edges[-1]["new"] == 1 and getattr(after, actor + "_hp") == 1)
    if not full_refill and not floor_one:
        return None
    anchor, current = (getattr(f, actor + "_animation_clock") for f in (origin, after))
    if (not reliable_animation_clock(anchor, origin.sampled_at) or anchor["internal_id"] == DEATH_ANIMATION_ID
            or anchor.get("speed") != 1.0 or not reliable_animation_clock(current, after.sampled_at)
            or current["internal_id"] != DEATH_ANIMATION_ID or current.get("speed") != 1.0
            or not finite(missing.get("sampled_at"))
            or not 0 <= before.sampled_at - missing["sampled_at"] <= .1
            or not anchor["sampled_at"] < missing["sampled_at"] < current["sampled_at"]):
        return None
    duration = after.sampled_at - before.sampled_at
    if (current["elapsed_s"] > duration + DEATH_CLOCK_QUANTUM_S + 1e-9
            or current["sampled_at"] - current["elapsed_s"] < anchor["sampled_at"] - DEATH_CLOCK_QUANTUM_S - 1e-9):
        return None
    return dict(clock_evidence_version=(SAME_WINDOW_FLOOR_CLOCK_BRIDGE_VERSION if floor_one
                                      else SAME_WINDOW_REFILL_CLOCK_BRIDGE_VERSION),
        death_onset_evidence="internal_clock_edge_with_one_explicit_unavailable_sample",
        observed_onset_interval=[anchor["sampled_at"], current["sampled_at"]],
        prior_known_clock=deepcopy(anchor), unavailable_clock=deepcopy(missing),
        unavailable_clock_interpolated=False, previously_recorded_transition=previous.transition_id,
        evidence_sample_ids=[f.sample_id for f in frames],
        evidence_observation_refs=[f.observation_ref for f in frames],
        preceding_control_interval_s=before.sampled_at-origin.sampled_at,
        control_interval_s=duration, prior_hp_events_reused=False)


def verified_terminal_settlements(before: CombatFrame, after: CombatFrame, events: tuple[HPEvent, ...],
                                 observed_zero: tuple[bool, bool], config: RewardConfig,
                                 *, previous_transition: Transition | None = None,
                                 penultimate_transition: Transition | None = None,
                                 max_gap_s: float = .1,
                                 eligible_actors: tuple[bool, bool] = (True, True)):
    """Measure remaining life under an explicitly verified mod mechanism.

    Call only after full micro-window validation and deduplication. This does
    not claim a sampled zero or estimate the attack's total damage. Raw edges
    remain in after.hp_micro; logical events split a verified terminal refill
    into remaining-HP loss and full reset healing, preserving conservation.
    """
    settled = [False, False]
    if (not config.verified_mod_terminal_settlement or before.mode != "combat" or after.mode != "combat"
            or not isinstance(after.hp_micro, dict)):
        return events, tuple(settled)
    replacements, carried_settlements = {}, []
    raw_events = after.hp_micro["events"]
    prior_dead = before.dead
    duration = after.sampled_at - before.sampled_at
    for index, actor in enumerate(HP_ACTORS):
        if not eligible_actors[index] or observed_zero[index] or prior_dead[index]:
            continue
        bridged = _floor_refill_after_one_unavailable_clock(before, after, actor, previous_transition,
                                                           penultimate_transition, config, max_gap_s)
        if bridged is not None:
            carried_settlements.append(bridged)
            settled[index] = True
            continue
        delayed_refill = _full_refill_before_two_unavailable_clocks(
            before, after, actor, previous_transition, penultimate_transition, config, max_gap_s)
        if delayed_refill is not None:
            carried_settlements.append(delayed_refill)
            settled[index] = True
            continue
        prior_clock, clock = (getattr(frame, actor + "_animation_clock") for frame in (before, after))
        new_internal = (reliable_animation_clock(prior_clock, before.sampled_at)
                and reliable_animation_clock(clock, after.sampled_at)
                and prior_clock["internal_id"] != DEATH_ANIMATION_ID
                and clock["internal_id"] == DEATH_ANIMATION_ID
                # Only the currently verified 1x animation clock is enabled.
                and finite(prior_clock.get("speed")) and prior_clock["speed"] == 1.0
                and finite(clock.get("speed")) and clock["speed"] == 1.0
                and clock["sampled_at"] > prior_clock["sampled_at"]
                and clock["elapsed_s"] <= duration + DEATH_CLOCK_QUANTUM_S + 1e-9)
        new_public_a = (isinstance(prior_clock, dict) and isinstance(clock, dict)
                and prior_clock.get("animation_a_observed") is True and clock.get("animation_a_observed") is True
                and prior_clock.get("animation_a") != DEATH_ANIMATION_ID and clock.get("animation_a") == DEATH_ANIMATION_ID
                and all(finite(value.get("sampled_at")) and 0 <= frame.sampled_at - value["sampled_at"] <= .1
                        for frame, value in ((before, prior_clock), (after, clock)))
                and clock["sampled_at"] > prior_clock["sampled_at"])
        clock_bridge = None
        if not new_internal and not new_public_a:
            clock_bridge = _same_window_refill_after_one_unavailable_clock(
                before, after, actor, previous_transition, config, max_gap_s)
            new_internal = clock_bridge is not None
        if not new_internal and not new_public_a:
            continue
        # Multiple healing edges make the source ambiguous. Ordinary healing,
        # partial refills and all maintenance modes cannot use this mechanism.
        actor_edges = [edge for edge in raw_events if edge["actor"] == actor]
        heals = [edge for edge in actor_edges if edge["new"] > edge["old"]]
        if len(heals) == 1 and 0 < heals[0]["old"] < heals[0]["new"] == heals[0]["max_hp"]:
            edge, variant = heals[0], "same_window_full_refill"
        elif (not heals and actor_edges and actor_edges[-1]["old"] > 1 and actor_edges[-1]["new"] == 1
              and getattr(after, actor + "_hp") == 1):
            # This verified mod can expose a terminal floor of one before
            # auto-refilling in the next control window. Real death onset,
            # plus this window's actual loss to one, is required; HP1 alone
            # never identifies death. Keep the observed loss and settle 1.
            edge, variant = actor_edges[-1], "death_floor_one"
        elif (not actor_edges and getattr(before, actor + "_hp") == getattr(after, actor + "_hp") == 1
              and previous_transition is not None and previous_transition.trainable
              and previous_transition.after.sample_id == before.sample_id
              and previous_transition.after.episode_id == before.episode_id
              and previous_transition.before.mode == "combat"
              and previous_transition.boundary_kind is None
              and isinstance(before.hp_micro, dict)):
            prior_edges = [edge for edge in before.hp_micro.get("events", []) if edge["actor"] == actor]
            if (not prior_edges or any(edge["new"] > edge["old"] for edge in prior_edges)
                    or not prior_edges[-1]["old"] > 1 or prior_edges[-1]["new"] != 1):
                continue
            edge, variant = prior_edges[-1], "death_floor_one_previous_window"
        elif (new_internal and not raw_events
              and config.mechanism_id == PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
              and getattr(before, actor + "_hp") == getattr(after, actor + "_hp") == getattr(after, actor + "_max_hp")
              and previous_transition is not None and previous_transition.trainable
              and previous_transition.after.sample_id == before.sample_id
              and previous_transition.after.episode_id == before.episode_id
              and previous_transition.before.mode == "combat"
              and previous_transition.boundary_kind is None
              and not previous_transition.dead_latched[index]
              and isinstance(before.hp_micro, dict)):
            # One complete, already recorded interval can contain floor1 and
            # the mod refill before the reliable internal death clock arrives.
            # This exact path settles the remaining ORIGINAL life now. It does
            # not rewrite the earlier damage/heal or fabricate a sampled zero.
            prior_edges = before.hp_micro.get("events", [])
            if (len(prior_edges) != 2 or any(e.get("actor") != actor for e in prior_edges)
                    or not prior_edges[0].get("old", 0) > 1 or prior_edges[0].get("new") != 1
                    or prior_edges[1].get("old") != 1
                    or prior_edges[1].get("new") != prior_edges[1].get("max_hp")
                    or micro_hp_events(previous_transition.before, before, scope="combat")[2] is not None):
                continue
            edge, variant = prior_edges[1], "death_floor_one_refilled_previous_window"
        else:
            continue
        onset = clock["sampled_at"] - clock["elapsed_s"] if new_internal else None
        carried = variant in ("death_floor_one_previous_window", "death_floor_one_refilled_previous_window")
        late_allowance = DEATH_CLOCK_QUANTUM_S + (duration if carried else 0)
        # A newly observed clock at exactly zero has not advanced. Its read
        # time is not a measured onset time: the actual nondeath -> death
        # observation bracket is the available evidence. Admit only a single
        # verified-mod full-refill edge wholly inside that same bracket.
        # Never extend this to a progressed/unknown clock or a prior window.
        zero_phase_bracket = bool(
            new_internal and clock_bridge is None
            and config.mechanism_id == PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
            and variant == "same_window_full_refill" and clock["elapsed_s"] == 0.
            and 0 < duration <= max_gap_s
            and before.sampled_at <= edge["previous_sample_at"] < edge["at"] <= after.sampled_at
            and prior_clock["sampled_at"] <= edge["previous_sample_at"]
            and edge["at"] <= clock["sampled_at"])
        if (variant == "death_floor_one_refilled_previous_window"
                and not 0 <= clock["sampled_at"] - edge["at"] <= duration + DEATH_CLOCK_QUANTUM_S + 1e-9):
            continue
        if new_internal and not zero_phase_bracket and not edge["previous_sample_at"] - DEATH_CLOCK_QUANTUM_S - 1e-9 <= onset <= edge["at"] + late_allowance + 1e-9:
            new_internal, onset = False, None
        if not new_internal and (not new_public_a or carried):
            continue  # Public A confirms only events inside its current window.
        proof = {"measurement": "verified_mod_effective_remaining_hp", "mechanism_id": config.mechanism_id,
                 "variant": variant,
                 "death_onset_evidence": "internal_clock_edge" if new_internal else "public_animation_a_edge",
                 "observed_onset_interval": [prior_clock["sampled_at"], clock["sampled_at"]],
                 "observed_zero": False, "stream_id": after.hp_micro["stream_id"],
                 "settlement_id": f"{before.episode_id}:{after.hp_micro['stream_id']}:{edge['event_seq']}:{actor}",
                 "raw_micro_event": deepcopy(edge), "before_clock": deepcopy(prior_clock), "after_clock": deepcopy(clock),
                 "from_at": before.sampled_at, "through_at": after.sampled_at,
                 "onset_estimate_at": onset, "clock_quantum_s": DEATH_CLOCK_QUANTUM_S,
                 "onset_late_allowance_s": late_allowance}
        if zero_phase_bracket:
            proof.update(death_onset_evidence="new_zero_phase_internal_clock_observed_bracket",
                         clock_evidence_version=ZERO_PHASE_DEATH_BRACKET_VERSION,
                         onset_estimate_at=None, phase_reconstructed=False,
                         refill_detection_bracket=[edge["previous_sample_at"], edge["at"]],
                         zero_phase_read_time_is_not_exact_onset=True)
        if clock_bridge is not None:
            proof.update(clock_bridge)  # before_clock stays the actual unavailable observation.
        if carried:
            proof.update(evidence_from_at=before.hp_micro["from_at"], evidence_through_at=before.sampled_at,
                         previously_recorded_transition=previous_transition.transition_id,
                         observed_damage_already_recorded=True, logical_old=1, logical_new=0)
            if variant == "death_floor_one_refilled_previous_window":
                proof.update(measurement_scope="original_life_terminal_adjustment_not_raw_HP_chain",
                    prior_raw_events=deepcopy(before.hp_micro["events"]),
                    prior_observation_ref=before.observation_ref,
                    raw_before_hp=getattr(before, actor + "_hp"), raw_after_hp=getattr(after, actor + "_hp"),
                    prior_raw_healing_unchanged=True, original_life_remaining=1,
                    observed_death_delay_after_refill_s=clock["sampled_at"]-edge["at"])
            carried_settlements.append(HPEvent(actor, "damage", 1, edge["max_hp"], before.sampled_at, after.sampled_at,
                                              "combat", "terminal_settlement", edge["identity"], edge["event_seq"], proof))
        else:
            replacements[(actor, edge["event_seq"])] = proof
        settled[index] = True
    logical, settled_actors = [], set()
    for event in events:
        proof = replacements.get((event.actor, event.event_sequence))
        if proof is not None:
            raw = proof["raw_micro_event"]
            if proof["variant"] == "death_floor_one":
                logical.append(event)
                logical.append(replace(event, kind="damage", amount=1, scope="combat", source="terminal_settlement",
                                       interval_start=event.interval_end, interval_end=after.sampled_at,
                                       proof={**proof, "logical_old": 1, "logical_new": 0}))
            else:
                logical.append(replace(event, kind="damage", amount=raw["old"], scope="combat", source="terminal_settlement",
                                       proof={**proof, "logical_old": raw["old"], "logical_new": 0}))
                logical.append(replace(event, kind="healing", amount=raw["max_hp"], scope="post_terminal",
                                       source="terminal_reset_settlement",
                                       proof={**proof, "logical_old": 0, "logical_new": raw["max_hp"]}))
            settled_actors.add(event.actor)
        elif event.actor in settled_actors:
            logical.append(replace(event, scope="post_terminal"))
        else:
            logical.append(event)
    return tuple(logical + carried_settlements), tuple(settled)


_MIRROR_REFILL_CHECK = "enemy_direct_refill_wait_one_death_clock_v1"


def _enemy_refill_pending(previous, before, after, action, config, max_gap_s):
    """Only the bound mirror mod and an already recorded single refill qualify.

    A displaced HP read cannot, by itself, establish a death. Even a matching
    first 60502 only starts a one-window check with policy input disabled.
    """
    if (not config.verified_mod_terminal_settlement or config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
            or previous is None or not previous.trainable or previous.terminal_hp_incomplete
            or previous.terminated or previous.truncated or previous.boundary_kind or previous.boundary_pending
            or any(previous.dead_latched) or any(previous.terminal_hp_pending) or previous.after != before
            or previous.action.policy_version != action.policy_version or previous.round_phase != "combat"):
        return None
    origin = previous.before
    frames = origin, before, after
    q = DEATH_CLOCK_QUANTUM_S
    if (not previous.action.from_sample_id == origin.sample_id
            or not origin.sampled_at <= previous.action.sampled_at <= before.sampled_at
            or len({f.sample_id for f in frames}) != 3
            or any(not f.hp_valid or f.mode != "combat" or f.external_gap or f.episode_id != after.episode_id
                   or not f.raw_full_hp or tuple(f.raw_full_hp) != (f.self_hp, f.enemy_hp)
                   or not f.raw_full_max_hp or tuple(f.raw_full_max_hp) != (f.self_max_hp, f.enemy_max_hp)
                   for f in frames)
            or any(origin.dead) or any(before.dead) or after.dead != (False, True)
            or not all(q/2 <= b.sampled_at-a.sampled_at <= min(max_gap_s, 1.5*q)
                       for a,b in ((origin,before), (before,after)))):
        return None
    prior, _, error, _ = micro_hp_events(origin, before, scope="combat")
    if (error or len(prior) != 1 or previous.hp_events != prior
            or micro_hp_events(before, after, scope="combat")[2] is not None or after.hp_micro["events"]):
        return None
    edge = before.hp_micro["events"][0]
    if (edge["actor"] != "enemy" or edge.get("kind") != "healing"
            or not 1 < origin.enemy_hp == edge["old"] < edge["new"] == before.enemy_hp == after.enemy_hp == after.enemy_max_hp):
        return None
    a, b, c = (f.enemy_animation_clock for f in frames)
    if (not reliable_animation_clock(a, origin.sampled_at, max_age_s=q/2)
            or not reliable_animation_clock(c, after.sampled_at, max_age_s=q/2)
            or a["internal_id"] not in (27032000, 27032010, 27032300)
            or c["internal_id"] != DEATH_ANIMATION_ID or c["duration_s"] != 6.
            or not isinstance(b, dict) or not finite(b.get("sampled_at"))
            or not 0 <= before.sampled_at-b["sampled_at"] <= q/2
            or any(not finite(k.get("speed")) or k["speed"] != 1. for k in (a,b,c))
            or any(k.get("animation_a") == DEATH_ANIMATION_ID or k.get("animation_b") == DEATH_ANIMATION_ID
                   for k in (a,b))
            or not finite(b.get("read_started"))
            or not origin.sampled_at <= edge["previous_sample_at"] < edge["at"] <= b["read_started"]
                   <= b["sampled_at"] < c["sampled_at"] <= edge["at"]+2*q
            or b["sampled_at"] - edge["at"] > q):
        return None
    if (b.get("observed") is False and b.get("status") == "unavailable"
            and all(b.get(k) is None for k in ("internal_id", "elapsed_s", "duration_s"))):
        onset = c["sampled_at"]-c["elapsed_s"]
        if not edge["previous_sample_at"] <= onset <= edge["at"]:
            return None
        evidence = "one_unavailable_clock_onset_in_refill_interval"
    elif (reliable_animation_clock(b, before.sampled_at, max_age_s=q/2)
          and b["internal_id"] == 10000000 and b["duration_s"] == 3.
          and b["elapsed_s"] <= q/2 + 1e-5 and c["elapsed_s"] <= q/2 + 1e-5):
        # A zero-phase read is not a physical start timestamp. Require the
        # short idle and death to occur while the same thrust light is advancing.
        own = [f.self_animation_clock for f in frames]
        if (any(not reliable_animation_clock(k, f.sampled_at, max_age_s=q/2)
                or not finite(k.get("speed")) or k["speed"] != 1. for k, f in zip(own, frames))
                or own[0]["internal_id"] not in (27032000,27032010,27032030)
                or len({k["internal_id"] for k in own}) != 1
                or not 12*q <= own[0]["elapsed_s"] < own[1]["elapsed_s"] < own[2]["elapsed_s"] <= 17*q
                or not edge["previous_sample_at"]-q/2 <= b["sampled_at"]-b["elapsed_s"] <= edge["at"]+q/2):
            return None
        onset = None
        evidence = "brief_idle_then_death_during_continuous_light"
    else:
        return None
    return dict(variant=_MIRROR_REFILL_CHECK, actor="enemy", episode_id=after.episode_id, sample_id=after.sample_id,
        observed_at=after.sampled_at, identity=after.enemy_identity, max_hp=after.enemy_max_hp,
        unsettled_original_hp=edge["old"], raw_micro_event=deepcopy(edge), stream_id=after.hp_micro["stream_id"],
        previously_recorded_transition=previous.transition_id, evidence_sample_ids=[f.sample_id for f in frames],
        death_onset_evidence=evidence, onset_estimate_at=onset, anchor_clock=deepcopy(a),
        refill_clock=deepcopy(b), death_clock=deepcopy(c), reward_assigned=False, max_following_windows=1)


def pending_terminal_hp_evidence(before: CombatFrame, after: CombatFrame, actor: str,
                                 config: RewardConfig | None = None):
    """A fresh death/HP read can precede its complete micro-window detection.

    This records an already observed death, not damage or a micro-sampled zero.
    Only D uses the one-next-window pending state. An explicit read interval
    after the micro anchor (or overlapping it for verified unchanged HP1)
    is required; missing timestamps fail closed.
    """
    index=HP_ACTORS.index(actor)
    if (before.mode != "combat" or after.mode != "combat" or before.dead[index]
            or not isinstance(after.hp_micro, dict) or not isinstance(before.hp_micro, dict)
            or not after.raw_full_hp or not after.raw_full_max_hp
            or any(e["actor"] == actor for e in after.hp_micro["events"])):
        return None
    prior,clock=(getattr(f, actor+"_animation_clock") for f in (before,after))
    anchor=after.hp_micro["end"][actor]
    raw_hp = after.raw_full_hp[index]
    raw_max = after.raw_full_max_hp[index]
    ordinary_terminal_read = raw_hp in (0, 1) and anchor["hp"] > raw_hp
    verified_refill_ahead = (config is not None and config.verified_mod_terminal_settlement
        and config.mechanism_id == PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
        and 0 < anchor["hp"] == getattr(before, actor + "_hp") < anchor["max_hp"]
        and raw_hp == raw_max == anchor["max_hp"])
    # A reliable new death clock can lead both the public A/B IDs and the
    # refill while the verified mod still exposes HP1 in BOTH readers. That
    # is evidence of death, not an observed last-point loss. Wait one window
    # for an actual zero/refill edge; never settle from this floor alone.
    verified_floor_death = (config is not None and config.verified_mod_terminal_settlement
        and config.mechanism_id == PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
        and anchor["hp"] == getattr(before, actor + "_hp") == raw_hp == 1)
    # With unchanged HP1 there is no damage edge to order within the read.
    # A micro anchor inside a fresh death-clock read is sufficient to WAIT,
    # never to award the last point. Ordinary HP-change evidence stays strict.
    floor_read_overlap = (verified_floor_death and isinstance(clock,dict)
        and finite(clock.get("read_started")) and finite(clock.get("sampled_at"))
        and before.sampled_at < clock["read_started"] <= anchor["at"] <= clock["sampled_at"])
    if (not reliable_animation_clock(prior,before.sampled_at)
            or not reliable_animation_clock(clock,after.sampled_at)
            or prior["internal_id"] == DEATH_ANIMATION_ID or clock["internal_id"] != DEATH_ANIMATION_ID
            or not finite(prior.get("speed")) or not finite(clock.get("speed"))
            or prior.get("speed") != 1. or clock.get("speed") != 1.
            or clock["sampled_at"] <= prior["sampled_at"]
            or clock["elapsed_s"] > after.sampled_at-before.sampled_at+DEATH_CLOCK_QUANTUM_S
            or not finite(clock.get("read_started"))
            or not ((anchor["at"] < clock["read_started"] or floor_read_overlap)
                    and clock["read_started"] <= clock["sampled_at"] <= after.sampled_at)
            or not (ordinary_terminal_read or verified_refill_ahead or verified_floor_death)
            or raw_max != anchor["max_hp"]
            or getattr(before,actor+"_hp") != anchor["hp"]):
        return None
    variant = (POSITIVE_HP_REFILL_PENDING_VERSION
               if verified_refill_ahead and anchor["hp"] != 1 else
               "verified_floor_one_refill_ahead_pending_next_micro_detection"
               if verified_refill_ahead else FLOOR_ONE_DEATH_PENDING_VERSION
               if verified_floor_death else "observed_death_pending_next_micro_detection")
    return dict(measurement=variant, variant=variant, actor=actor,
        episode_id=after.episode_id,sample_id=after.sample_id,observed_at=after.sampled_at,
        observation_ref=after.observation_ref,stream_id=after.hp_micro["stream_id"],
        identity=anchor["identity"],max_hp=anchor["max_hp"],unsettled_original_hp=anchor["hp"],
        raw_full_hp=raw_hp,raw_read_started=clock["read_started"],
        raw_read_ended=clock["sampled_at"],micro_end_anchor=deepcopy(anchor),
        prior_clock=deepcopy(prior),death_clock=deepcopy(clock),
        observed_zero=False,micro_zero_observed=False,
        ordinary_hp_zero_observed=after.raw_full_hp[index]==0,
        reward_assigned=False,max_following_windows=1)


def advance_floor_pending_to_observed_refill(before: CombatFrame, after: CombatFrame,
                                            actor: str, pending: dict, config: RewardConfig):
    """One evidence progression: death/HP1 -> raw full refill -> micro edge.

    Called only after validated continuity and missing_terminal_edge. Unchanged
    HP1 alone cannot extend the wait. The next window must bracket this newly
    observed full refill; it cannot advance again or assign reward early.
    """
    if (pending.get("variant") != FLOOR_ONE_DEATH_PENDING_VERSION
            or not config.verified_mod_terminal_settlement
            or config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM):
        return None
    index=HP_ACTORS.index(actor)
    clock=getattr(after,actor+"_animation_clock")
    anchor=after.hp_micro["end"][actor]
    if (not after.raw_full_hp or not after.raw_full_max_hp
            or after.raw_full_hp[index] != anchor["max_hp"]
            or after.raw_full_max_hp[index] != anchor["max_hp"]
            or anchor["hp"] != 1 or getattr(after,actor+"_hp") != 1
            or not reliable_animation_clock(clock,after.sampled_at)
            or not finite(clock.get("read_started"))
            or not before.sampled_at < anchor["at"] < clock["read_started"]
                <= clock["sampled_at"] <= after.sampled_at):
        return None
    return dict(pending,variant="verified_floor_one_refill_ahead_pending_next_micro_detection",
        measurement="verified_floor_one_refill_ahead_pending_next_micro_detection",
        sample_id=after.sample_id,observed_at=after.sampled_at,observation_ref=after.observation_ref,
        raw_full_hp=after.raw_full_hp[index],raw_read_started=clock["read_started"],
        raw_read_ended=clock["sampled_at"],micro_end_anchor=deepcopy(anchor),
        prior_floor_pending=deepcopy(pending),refill_clock=deepcopy(clock),
        reward_assigned=False,max_following_windows=1)


def settle_pending_terminal_hp(before: CombatFrame, after: CombatFrame, events: tuple[HPEvent,...],
                              actor: str, pending: dict, config: RewardConfig, *, max_gap_s: float):
    """Settle only newly received events; no earlier transition is rewritten."""
    def reject(reason):return events,False,"terminal_hp_pending_"+reason
    prior_refill = pending.get("variant") == _MIRROR_REFILL_CHECK
    if (pending.get("sample_id") != before.sample_id or pending.get("episode_id") != before.episode_id
            or before.episode_id != after.episode_id or before.mode != "combat" or after.mode != "combat"
            or not 0 < after.sampled_at-pending["observed_at"] <= max_gap_s
            or after.hp_micro["stream_id"] != pending["stream_id"]
            or any(getattr(f,actor+"_identity") != pending["identity"]
                   or getattr(f,actor+"_max_hp") != pending["max_hp"] for f in (before,after))
            or getattr(before,actor+"_hp") != pending["max_hp" if prior_refill else "unsettled_original_hp"]):
        return reject("source_or_age_mismatch")
    if prior_refill:
        c, d = before.enemy_animation_clock, after.enemy_animation_clock
        q = DEATH_CLOCK_QUANTUM_S
        edge = pending["raw_micro_event"]
        if (actor != "enemy" or not config.verified_mod_terminal_settlement
                or config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM
                or c != pending["death_clock"] or after.hp_micro["events"] or events
                or after.dead != (False,True) or after.enemy_hp != pending["max_hp"]
                or not after.raw_full_hp or tuple(after.raw_full_hp) != (after.self_hp, after.enemy_hp)
                or not after.raw_full_max_hp or tuple(after.raw_full_max_hp) != (after.self_max_hp, after.enemy_max_hp)
                or not reliable_animation_clock(d, after.sampled_at, max_age_s=q/2)
                or d["internal_id"] != DEATH_ANIMATION_ID or d["duration_s"] != c["duration_s"]
                or not finite(d.get("speed")) or d["speed"] != 1.
                or not q/2 <= d["sampled_at"]-c["sampled_at"] <= 1.5*q
                or not 0 < d["elapsed_s"]-c["elapsed_s"] <= 2*q
                or abs(d["elapsed_s"]-c["elapsed_s"] - (d["sampled_at"]-c["sampled_at"])) > q/2):
            return reject("unconfirmed_direct_refill")
        proof = dict(variant="confirmed_prior_enemy_direct_refill", mechanism_id=config.mechanism_id,
            measurement="verified_mod_effective_remaining_hp", observed_zero=False,
            measurement_scope="original_life_terminal_adjustment_not_raw_HP_chain",
            pending_evidence=deepcopy(pending), confirmed_clock=deepcopy(d),
            prior_raw_healing_unchanged=True, prior_hp_rewards_unchanged=True,
            settlement_id=f"{before.episode_id}:{pending['stream_id']}:{edge['event_seq']}:enemy",
            logical_old=edge["old"], logical_new=0, original_life_remaining=edge["old"])
        damage = HPEvent(actor, "damage", edge["old"], edge["max_hp"], before.sampled_at,
                         after.sampled_at, "combat", "terminal_settlement", edge["identity"], edge["event_seq"], proof)
        return (damage,), True, None
    raw=[e for e in after.hp_micro["events"] if e["actor"] == actor]
    if not raw:return reject("missing_terminal_edge")
    first=raw[0]
    floor_death_pending = pending.get("variant") == FLOOR_ONE_DEATH_PENDING_VERSION
    positive_refill_pending = pending.get("variant") == POSITIVE_HP_REFILL_PENDING_VERSION
    if floor_death_pending or positive_refill_pending or pending.get("variant") == "verified_floor_one_refill_ahead_pending_next_micro_detection":
        if (not config.verified_mod_terminal_settlement
                or config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM):
            return reject("floor_requires_verified_mechanism")
        if floor_death_pending:
            # Here the full reader still observed one, so the terminal HP
            # edge must be detected AFTER that read. Complete micro-chain
            # validation already permits intervening unchanged HP1 samples.
            bracketed = (pending["raw_full_hp"] == 1
                and first["previous_sample_at"] >= pending["micro_end_anchor"]["at"]
                and first["at"] > pending["raw_read_ended"])
        else:
            bracketed = (first["previous_sample_at"] == pending["micro_end_anchor"]["at"]
                and first["previous_sample_at"] <= pending["raw_read_started"]
                    <= pending["raw_read_ended"] <= first["at"])
        remaining = pending["unsettled_original_hp"] if positive_refill_pending else 1
        if first["old"] != remaining or not bracketed:
            return reject("unbracketed_refill_after_floor_one")
        if first["new"] == 0:
            # An actual micro zero is authoritative and needs no logical point.
            return events,True,None
        if (len(raw) != 1 or first["new"] != pending["max_hp"]
                or first.get("kind") != "healing"):
            return reject("ambiguous_refill_after_floor_one")
        proof=dict(measurement="verified_mod_effective_remaining_hp",mechanism_id=config.mechanism_id,
            variant=("pending_death_full_refill_after_micro_positive_hp" if positive_refill_pending
                     else "pending_death_full_refill_after_micro_floor_one"),
            death_onset_evidence="previous_observed_internal_clock_edge",
            pending_evidence=deepcopy(pending),raw_refill_event=deepcopy(first),
            from_at=before.sampled_at,through_at=after.sampled_at,observed_zero=False,
            logical_old=remaining,logical_new=0,original_life_remaining=remaining,
            measurement_scope="original_life_adjustment_not_raw_HP_chain",
            raw_healing_amount_and_source_unchanged=True,
            settlement_id=f"{before.episode_id}:{after.hp_micro['stream_id']}:{first['event_seq']}:{actor}:pending_refill")
        logical=[];appended=False
        for event in events:
            if event.actor == actor and event.event_sequence == first["event_seq"]:
                logical.append(HPEvent(actor,"damage",remaining,pending["max_hp"],event.interval_start,event.interval_end,
                    "combat","terminal_settlement",pending["identity"],first["event_seq"],proof))
                logical.append(replace(event,amount=pending["max_hp"],scope="post_terminal",
                                       source="terminal_reset_settlement",proof=proof))
                appended=True
            else:
                logical.append(event)
        if not appended:return reject("refill_event_missing")
        return tuple(logical),True,None
    # The newer full read is bracketed by the last old micro observation and
    # the actual next detection. Do not treat an arbitrarily later hit as this
    # already observed terminal edge.
    if (first["old"] != pending["unsettled_original_hp"] or first["new"] >= first["old"]
            or not first["previous_sample_at"] <= pending["raw_read_started"]
                   <= pending["raw_read_ended"] <= first["at"]):
        return reject("unbracketed_terminal_edge")
    # A first new micro HP above the already observed raw terminal HP would
    # contradict the read ordering. Do not infer an original-life chain through
    # that intermediate value. Ordinary zero requires an actual micro zero.
    if first["new"] not in (0,pending["raw_full_hp"]):
        return reject("contradictory_first_terminal_HP")
    terminal=first
    if terminal["new"] == 0:
        # The normal parser already excludes new-life events after real zero.
        return events,True,None
    # A later actual zero supersedes an effective-floor adjustment. Never add
    # a logical last point when the current window already measured that point.
    following=raw[1:]
    if following and following[0]["old"]==1 and following[0]["new"]==0:
        return events,True,None
    if (not config.verified_mod_terminal_settlement
            or config.mechanism_id != PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM):
        return reject("floor_requires_verified_mechanism")
    refill=following[0] if following else None
    if refill is not None and not (refill["old"]==1 and refill["new"]==pending["max_hp"]):
        return reject("ambiguous_floor_followup")
    if refill is None and getattr(after,actor+"_hp") != 1:
        return reject("floor_endpoint_mismatch")
    proof=dict(measurement="verified_mod_effective_remaining_hp",mechanism_id=config.mechanism_id,
        variant="pending_death_before_micro_terminal_edge",death_onset_evidence="previous_observed_internal_clock_edge",
        pending_evidence=deepcopy(pending),raw_terminal_event=deepcopy(terminal),raw_refill_event=deepcopy(refill),
        from_at=before.sampled_at,through_at=after.sampled_at,observed_zero=False,
        logical_old=1,logical_new=0,original_life_remaining=1,
        measurement_scope="original_life_adjustment_not_raw_HP_chain",
        raw_healing_amount_and_source_unchanged=True,
        settlement_id=f"{before.episode_id}:{after.hp_micro['stream_id']}:{terminal['event_seq']}:{actor}:pending")
    logical=[];appended=False
    for event in events:
        if event.actor != actor:
            logical.append(event);continue
        if event.event_sequence == terminal["event_seq"]:
            logical.append(event)
            logical.append(HPEvent(actor,"damage",1,pending["max_hp"],event.interval_end,event.interval_end,
                "combat","terminal_settlement",pending["identity"],terminal["event_seq"],proof))
            appended=True
        elif appended:
            logical.append(replace(event,scope="post_terminal"))
        else:logical.append(event)
    if not appended:return reject("terminal_event_missing")
    return tuple(logical),True,None


def short_miss_pair(first, second, start, end):
    """Only two contiguous, actually unsent proposals in <=80ms, both barely late."""
    return (first.next_sequence == second.source_sequence
            and 0 < end-start <= .080
            and all(p.actual_request_submitted is False
                    and 0 <= p.checked_at-p.read_ended <= .004 for p in (first, second)))


HUMAN_DROP_V2 = "drop_unsubmitted_adjacent_30hz_v2"
HUMAN_DROP_PERIOD = 1 / 30


def human_drop_v2_limits():
    """Clock limits for discarded proposals only. Never extend a dispatch window."""
    return dict(max_late_s=HUMAN_DROP_PERIOD, max_start_to_check_s=3 * HUMAN_DROP_PERIOD)


def human_drop_v2_pair(first, second, start, end):
    """Both decisions expired at the next fresh row, before any key submission.

    The age limit includes all decision and handoff work, through the second
    cancellation check. The old short_miss_pair contract remains versioned.
    """
    return (finite(start) and finite(end)
            and all(isinstance(p, FrozenHumanMiss)
                    and type(p.source_sequence) is int and p.source_sequence >= 0
                    and type(p.next_sequence) is int and p.next_sequence == p.source_sequence + 1
                    and p.actual_request_submitted is False
                    and finite(p.read_ended) and finite(p.checked_at)
                    and 0 <= p.checked_at-p.read_ended <= HUMAN_DROP_PERIOD
                    for p in (first, second))
            and first.action_id != second.action_id
            and first.next_sequence == second.source_sequence
            and start < first.read_ended <= first.checked_at < second.read_ended == end
            and second.checked_at-start <= 3 * HUMAN_DROP_PERIOD)


class TrajectoryRecorder:
    def __init__(self, *, reward: RewardConfig | None = None, max_gap_s: float = .1,
                 output: str | Path | None = None, death_boundary: DeathBoundaryConfig | None = None,
                 frozen_human_handoff: bool = False, allow_short_miss_pair: bool = False,
                 frozen_human_pair_v2: bool = False):
        if not finite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("max_gap_s must be finite and positive")
        self.reward_config = reward or RewardConfig()
        self.death_boundary = death_boundary or DeathBoundaryConfig()
        if not isinstance(self.death_boundary, DeathBoundaryConfig):
            raise TypeError("death_boundary must be DeathBoundaryConfig")
        self.max_gap_s = max_gap_s
        self.frozen_human_handoff = frozen_human_handoff is True
        self.allow_short_miss_pair = self.frozen_human_handoff and allow_short_miss_pair is True
        self.frozen_human_pair_v2 = self.allow_short_miss_pair and frozen_human_pair_v2 is True
        self.output = Path(output) if output is not None else None
        self.current: CombatFrame | None = None
        self.policy_version = None
        self.closed = True
        self.transitions: list[Transition] = []
        self.maintenance_records: list[dict] = []
        self._episodes: set[str] = set()
        self._actions: set[str] = set()
        self._micro_events_seen: set[tuple[str, int]] = set()
        self._micro_last_sequence: dict[str, int] = {}
        self._maintenance_previous: CombatFrame | None = None
        self.dead_latched = (False, False)
        self.boundary_pending: str | None = None
        self.first_death_at: float | None = None
        self.first_death_sample_id: str | None = None
        self._pending_terminal_hp: dict[str,dict] = {}
        # Explicit live opt-in only.  Offline/unit callers retain synchronous
        # append semantics and construction never starts an IO thread.
        self._async_writer: BoundedLineWriter | None = None
        self._async_enqueue_sequence = 0
        self._async_enqueue_at = -math.inf
        self.async_writer_close_evidence = None
        self.last_write_timing = None

    @property
    def draining(self) -> bool:
        return self.death_boundary.mode == "drain_original_lives" and self.boundary_pending == "death" and not self.closed

    @property
    def original_life_active(self) -> tuple[bool, bool]:
        return tuple(not dead or actor in self._pending_terminal_hp for actor,dead in zip(HP_ACTORS,self.dead_latched))

    @property
    def terminal_hp_pending(self) -> tuple[bool,bool]:
        return tuple(actor in self._pending_terminal_hp for actor in HP_ACTORS)

    def _drain_proof_error(self, proof, after, dead_latched):
        def identifier(value):
            return isinstance(value, str) and bool(value.strip())

        if not isinstance(proof, DrainProof):
            return "invalid_drain_proof_type"
        if not identifier(proof.proof_id) or proof.episode_id != after.episode_id:
            return "drain_proof_episode_or_identity_mismatch"
        if (not finite(proof.observed_through) or abs(proof.observed_through - after.sampled_at) > 1e-9
                or proof.sample_id is not None and proof.sample_id != after.sample_id):
            return "drain_proof_not_current_observation"
        if (not isinstance(proof.input_quiet_proofs, dict) or len(proof.input_quiet_proofs) != 2
                or not all(identifier(key) and identifier(value) for key, value in proof.input_quiet_proofs.items())):
            return "drain_proof_missing_paired_input_quiet"
        required = {actor for actor, dead in zip(HP_ACTORS, dead_latched) if dead}
        if (not isinstance(proof.death_complete_proofs, dict) or set(proof.death_complete_proofs) != required
                or not all(identifier(value) for value in proof.death_complete_proofs.values())):
            return "drain_proof_death_instances_incomplete"
        if (proof.threat_coverage_id != self.death_boundary.threat_coverage_id
                or not identifier(proof.threat_clear_proof_id)):
            return "drain_proof_threat_coverage_incomplete"
        return None

    def start_async_writer(self, *, max_records=1024, max_bytes=8*1024*1024,
                           flush_interval_s=.1):
        """Explicitly move subsequent transition writes to a bounded append writer."""
        if self.output is None:
            raise TrajectoryError("async writer requires an output path")
        if self._async_writer is not None:
            raise TrajectoryError("async transition writer already started")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        writer = BoundedLineWriter(self.output, max_records=max_records, max_bytes=max_bytes,
                                   flush_interval_s=flush_interval_s, flush_each=True,
                                   opener=lambda: self.output.open("a", encoding="utf-8", newline="\n", buffering=65536))
        writer.start()
        self._async_writer = writer
        return writer.snapshot()

    def _async_clock(self):
        now=time.perf_counter()
        if now <= self._async_enqueue_at:
            now=math.nextafter(self._async_enqueue_at, math.inf)
        self._async_enqueue_at=now
        return now

    def flush_async_writer(self, *, timeout=2.):
        if self._async_writer is None:
            return None
        return self._async_writer.flush_barrier(timeout=timeout)

    def close_async_writer(self, *, timeout=2.):
        if self._async_writer is None:
            return None
        writer, self._async_writer = self._async_writer, None
        try:
            evidence=writer.close(timeout=timeout)
        except BaseException as exc:
            evidence=writer.snapshot()
            evidence["close_error"]=repr(exc)
            self.async_writer_close_evidence=evidence
            raise
        self.async_writer_close_evidence=evidence
        return evidence

    def _write(self, record):
        timing = dict(event=record.get("event"), started_at=time.perf_counter(), output_enabled=self.output is not None)
        try:
            if self.output is None:
                timing["mode"] = "disabled"
                return
            timing["serialize_started_at"] = time.perf_counter()
            line=json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False) + "\n"
            timing["serialize_completed_at"] = time.perf_counter()
            if self._async_writer is not None:
                timing["mode"] = "async_enqueue"
                timing["enqueue_started_at"] = time.perf_counter()
                self._async_writer.check()
                self._async_writer.enqueue(line, sequence=self._async_enqueue_sequence,
                                           observed_at=self._async_clock())
                self._async_enqueue_sequence += 1
                timing["enqueue_completed_at"] = time.perf_counter()
                return
            timing["mode"] = "sync_append"
            timing["mkdir_started_at"] = time.perf_counter()
            self.output.parent.mkdir(parents=True, exist_ok=True)
            timing["mkdir_completed_at"] = time.perf_counter()
            timing["open_write_flush_started_at"] = time.perf_counter()
            with self.output.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
            timing["open_write_flush_completed_at"] = time.perf_counter()
        finally:
            timing["completed_at"] = time.perf_counter()
            self.last_write_timing = timing

    def begin_episode(self, frame: CombatFrame, *, policy_version: str | int):
        if not self.closed:
            raise TrajectoryError("close the previous live trajectory before beginning another")
        if frame.episode_id in self._episodes:
            raise TrajectoryError("episode identity must not be reused across recovery/reset")
        if not frame.hp_valid or frame.mode not in LIVE_MODES or any(frame.dead) or frame.external_gap:
            raise TrajectoryError("a fresh, valid, living combat baseline is required")
        micro_error = micro_baseline_error(frame)
        if micro_error:
            raise TrajectoryError(micro_error)
        self.current, self.policy_version, self.closed = frame, policy_version, False
        self._combat_preference_state = None
        self._damage_preferences = None
        self.dead_latched, self.boundary_pending = (False, False), None
        self.first_death_at, self.first_death_sample_id = None, None
        self._pending_terminal_hp = {}
        self._episodes.add(frame.episode_id)
        self._maintenance_previous = None
        self._write({"event": "episode_baseline", "frame": asdict(frame), "policy_version": policy_version,
                     "reward_config": asdict(self.reward_config), "death_boundary_config": asdict(self.death_boundary)})

    def record(self, action: SampledAction, after: CombatFrame, *, boundary: str | None = None,
               time_limit_is_terminal: bool = False,
               drain_proof: DrainProof | None = None, frame_wait_cost_proof: dict | None = None,
               rolling_roll_request_cost_proof: dict | None = None,
               rolling_roll_request_cost_cancelled_by_notice=False,
               rolling_roll_request_cost_frames=None, combat_preference_context=None,
               frozen_human_miss: FrozenHumanMiss | None = None,
               frozen_human_jitter: dict | None = None) -> Transition:
        """Record one edge; boundary may be time_limit/trial_complete only.

        External faults return trainable=False/reward=None and close the stream.
        A verified no-dispatch edge during frozen human play keeps its observed
        evaluation score but never qualifies as an action for learning.
        Adapt them to the backend's ExternalInterruption, not a fake done step.
        The returned final record must be persisted before the caller resets.
        D first death keeps the stream open with unique-None action masks;
        final outcome/bonus requires a proof owned by the current observation.
        A finite settled task may explicitly terminate at its time limit, but
        only with an accepted original-life drain proof. Ordinary time limits
        retain their existing truncation/bootstrap contract by default.
        """
        if action.action_id in self._actions:
            raise TrajectoryError("action already recorded; cannot award the edge twice")
        if self.closed or self.current is None:
            raise TrajectoryError("no active baseline; begin a new episode after the boundary")
        if boundary not in (None, "time_limit", "trial_complete"):
            raise ValueError("boundary must be time_limit or trial_complete; death is observed")
        if type(time_limit_is_terminal) is not bool:
            raise ValueError("time_limit_is_terminal must be boolean")
        if time_limit_is_terminal and (boundary != "time_limit" or self.death_boundary.mode != "drain_original_lives"):
            raise ValueError("terminal time limit requires time_limit and original-life drain mode")
        before = self.current
        if self.reward_config.frame_wait_cost_per_second:
            from .frame_wait_cost import validate_proof
            frame_wait_cost_proof = validate_proof(frame_wait_cost_proof, action=action, before=before,
                coefficient=self.reward_config.frame_wait_cost_per_second)
        elif frame_wait_cost_proof is not None:
            raise ValueError("frame wait proof supplied while preference cost is disabled")
        if self.reward_config.rolling_roll_request_cost:
            from .rolling_roll_request_cost import validate_proof as validate_rolling_roll_proof
            rolling_roll_request_cost_proof = validate_rolling_roll_proof(rolling_roll_request_cost_proof,
                action=action, before=before, coefficient=self.reward_config.rolling_roll_request_cost,
                scope=self.reward_config.rolling_roll_request_cost_scope,
                frames=rolling_roll_request_cost_frames,
                cancelled_by_notice=rolling_roll_request_cost_cancelled_by_notice)
        elif rolling_roll_request_cost_proof is not None:
            raise ValueError("rolling Roll proof supplied while preference cost is disabled")
        elif rolling_roll_request_cost_cancelled_by_notice:
            raise ValueError("rolling Roll cancellation evidence supplied while preference cost is disabled")
        drain_mode = self.death_boundary.mode == "drain_original_lives"
        was_draining = self.draining
        original_active = self.original_life_active if drain_mode else (True, True)
        reason = None
        if action.from_sample_id != before.sample_id:
            reason = "action_does_not_follow_current_sample"
        elif action.policy_version != self.policy_version:
            reason = "policy_version_changed_inside_episode"
        elif after.episode_id != before.episode_id:
            reason = "episode_identity_changed"
        elif not after.hp_valid:
            reason = "invalid_observation"
        elif after.sample_id == before.sample_id or after.sampled_at <= before.sampled_at:
            reason = "nonincreasing_observation"
        elif after.external_gap or (after.sampled_at - before.sampled_at > self.max_gap_s
                                    and frozen_human_jitter is None):
            reason = "observation_gap"
        elif frozen_human_jitter is not None and not self._valid_human_jitter(before, after, frozen_human_jitter):
            reason = "invalid_or_repeated_frozen_human_jitter"
        elif frozen_human_miss is not None and (
                not self.frozen_human_handoff or was_draining
                or not isinstance(frozen_human_miss, FrozenHumanMiss)
                or not frozen_human_miss.matches(before, after, action, self.max_gap_s)
                or not self._safe_miss_sequence(before, after, frozen_human_miss, frozen_human_jitter)):
            reason = "invalid_or_consecutive_frozen_human_miss"
        elif frozen_human_miss is None and not before.sampled_at <= action.sampled_at <= after.sampled_at:
            reason = "action_outside_observed_interval"
        elif after.mode not in LIVE_MODES:
            reason = "reset_started_before_combat_boundary"
        elif (before.self_max_hp, before.enemy_max_hp) != (after.self_max_hp, after.enemy_max_hp):
            reason = "max_hp_configuration_changed"
        elif before.mode == "maintenance_live" and not action.maintenance_none_only:
            reason = "maintenance_requires_saved_unique_none_mask"
        elif was_draining and after.mode != "combat":
            reason = "death_drain_requires_combat_observation"
        elif was_draining and (not action.maintenance_none_only or action.none_indices != (0, 0, 0)
                               or action.sampled_action != (0, 0, 0)):
            reason = "death_drain_requires_saved_unique_none_mask"
        elif was_draining and abs(action.log_probability) > 1e-6:
            reason = "death_drain_unique_none_probability_mismatch"
        elif drain_proof is not None and not drain_mode:
            reason = "drain_proof_requires_drain_mode"
        micro_dead, micro_keys = (False, False), ()
        if after.hp_micro is not None:
            events, micro_dead, micro_error, micro_keys = micro_hp_events(before, after, scope="unassigned_gap" if reason else "combat")
            if micro_error is None and any(key in self._micro_events_seen or key[1] <= self._micro_last_sequence.get(key[0], -1)
                                           for key in micro_keys):
                micro_error = "hp_micro_event_reused"
            if micro_error is not None:
                events, micro_dead, micro_keys = (), (False, False), ()
                if reason is None:
                    reason = micro_error
        elif before.hp_micro is not None:
            events = ()
            if reason is None:
                reason = "hp_micro_stream_disappeared"
        else:
            events = hp_events(before, after, scope="unassigned_gap" if reason else "combat")
        settled_dead = (False, False)
        pending_hp=deepcopy(self._pending_terminal_hp)
        pending_error=False
        pending_settled=[False,False]
        if reason is None and pending_hp:
            for i,actor in enumerate(HP_ACTORS):
                if actor not in pending_hp:continue
                events,settled,error=settle_pending_terminal_hp(before,after,events,actor,pending_hp[actor],
                    self.reward_config,max_gap_s=self.max_gap_s)
                if error == "terminal_hp_pending_missing_terminal_edge":
                    advanced=advance_floor_pending_to_observed_refill(before,after,actor,
                        pending_hp[actor],self.reward_config)
                    if advanced is not None:
                        pending_hp[actor]=advanced
                        continue
                if error is not None:
                    reason=error;pending_error=True;break
                pending_settled[i]=settled
                del pending_hp[actor]
        if reason is None:
            events, settled_dead = verified_terminal_settlements(before, after, events, micro_dead, self.reward_config,
                                                                 previous_transition=self.transitions[-1] if self.transitions else None,
                                                                 penultimate_transition=self.transitions[-2] if len(self.transitions) >= 2 else None,
                                                                 max_gap_s=self.max_gap_s,
                                                                 eligible_actors=tuple(active and not settled for active,settled in zip(original_active,pending_settled)))
            settled_dead=tuple(a or b for a,b in zip(settled_dead,pending_settled))
        if drain_mode:
            # Keep validating and recording the raw chain after death, but
            # that actor's new life never re-enters this round's HP reward.
            events = tuple(replace(event, scope="post_terminal")
                           if not original_active[HP_ACTORS.index(event.actor)] and event.scope == "combat" else event
                           for event in events)
        observed_death = after.dead if reason is None else (False, False)
        newly_dead = tuple(observed and active and (not drain_mode or not old)
                           for observed,active,old in zip(observed_death,original_active,self.dead_latched))
        dead_latched = tuple(old or new for old, new in zip(self.dead_latched, newly_dead))
        first_death_at = self.first_death_at
        if any(newly_dead) and first_death_at is None:
            first_death_at = after.sampled_at
        # Default: hidden terminal HP is unknown. A separately configured and
        # evidenced mod mechanism may settle only that life's remaining HP.
        unmeasured = tuple(active and getattr(after, actor + "_death_animation")
                         and finite(getattr(after, actor + "_hp")) and getattr(after, actor + "_hp") > 0
                         and not (zero or settled)
                         for actor, active, zero, settled in zip(HP_ACTORS, original_active, micro_dead, settled_dead))
        if drain_mode and reason is None:
            for actor,unresolved in zip(HP_ACTORS,unmeasured):
                if unresolved and actor not in self._pending_terminal_hp:
                    evidence=pending_terminal_hp_evidence(before,after,actor,self.reward_config)
                    if evidence is None and actor == "enemy" and not was_draining and self.transitions:
                        evidence = _enemy_refill_pending(self.transitions[-1], before, after, action,
                                                         self.reward_config, self.max_gap_s)
                    if evidence is not None:pending_hp[actor]=evidence
        incomplete=pending_error or any(value and actor not in pending_hp for actor,value in zip(HP_ACTORS,unmeasured))
        accepted_proof = None
        if drain_mode:
            if incomplete and reason is None:
                reason = "terminal_hp_incomplete"
            if time_limit_is_terminal and drain_proof is None and reason is None:
                reason = "terminal_time_limit_requires_drain_proof"
            if (reason is None and first_death_at is not None
                    and after.sampled_at - first_death_at > self.death_boundary.max_tail_s):
                reason = "death_drain_timeout"
            if reason is None and drain_proof is not None:
                reason = ("drain_proof_before_terminal_HP_settlement" if pending_hp else
                          self._drain_proof_error(drain_proof, after, dead_latched)
                          if any(dead_latched) or boundary == "time_limit" else "drain_proof_without_observed_death")
                if reason is None:
                    accepted_proof = deepcopy(drain_proof)
            kind = ("external_interrupt" if reason else ("death" if any(dead_latched) else "time_limit") if accepted_proof is not None
                    else None if any(dead_latched) else boundary)
            death = dead_latched if kind == "death" else (False, False)
        else:
            death = observed_death
            kind = "external_interrupt" if reason else "death" if any(death) else boundary
        outcome = ("simultaneous_death" if all(death) else "loss" if death[0] else "win" if death[1] else None)
        reward = None
        if reason is None:
            config = self.reward_config
            reward = sum((event.amount / event.max_hp if config.normalize_by_max_hp else event.amount)
                         * (config.damage_dealt_weight if event.actor == "enemy" else -config.damage_taken_weight)
                         for event in events if event.kind == "damage" and event.scope == "combat")
            if outcome:
                reward += {"win": config.win_bonus, "loss": config.loss_bonus,
                           "simultaneous_death": config.simultaneous_death_bonus}[outcome]
        # Preserve first_death compatibility: physical terminal diagnostics
        # still say death even when its hidden last HP makes it untrainable.
        if incomplete and reason is None:
            reason = "terminal_hp_incomplete"
            reward = None  # Physical death is real, but its complete HP edge was not observed.
        reward_before_turn_stumble_onset_cost = reward
        turn_stumble_onset_cost_applied = 0.0
        turn_stumble_onset_proof = None
        if reason is None and self.reward_config.turn_stumble_onset_cost:
            turn_stumble_onset_proof = self_turn_stumble_onset_proof(
                before, after, self.reward_config.turn_stumble_animation_ids)
            if turn_stumble_onset_proof is not None:
                turn_stumble_onset_cost_applied = self.reward_config.turn_stumble_onset_cost
                reward -= turn_stumble_onset_cost_applied
        reward_before_guard_break_cost = reward
        guard_break_cost_applied = guard_break_equivalent_hp = 0.0
        guard_break_onset_proof = None
        if reason is None and not was_draining and self.reward_config.guard_break_cost_hp:
            from .guard_break_cost import onset_proof as guard_break_proof
            guard_break_onset_proof = guard_break_proof(before, after,
                cost_hp=self.reward_config.guard_break_cost_hp,
                normalize_by_max_hp=self.reward_config.normalize_by_max_hp)
            if guard_break_onset_proof is not None:
                guard_break_cost_applied = guard_break_onset_proof['cost']
                guard_break_equivalent_hp = guard_break_onset_proof['cost_hp']
                reward -= guard_break_cost_applied
        reward_before_roll_request_cost = reward
        roll_request_cost_applied = 0.0
        if (reason is None and frozen_human_miss is None and before.mode == after.mode == "combat"
                and action.sampled_action[2] == 1):
            roll_request_cost_applied = self.reward_config.roll_request_cost
            if roll_request_cost_applied:
                reward -= roll_request_cost_applied
        reward_before_rolling_roll_request_cost = reward
        rolling_roll_request_cost_applied = 0.0
        if (reason is None and frozen_human_miss is None and before.mode == after.mode == "combat" and not was_draining
                and rolling_roll_request_cost_proof is not None):
            rolling_roll_request_cost_applied = rolling_roll_request_cost_proof["cost"]
            reward -= rolling_roll_request_cost_applied
        reward_before_frame_wait_cost = reward
        frame_wait_cost_applied = 0.0
        if (reason is None and frozen_human_miss is None and before.mode == after.mode == "combat" and not was_draining
                and frame_wait_cost_proof is not None):
            frame_wait_cost_applied = frame_wait_cost_proof["cost"]
            reward -= frame_wait_cost_applied
        reward_before_combat_preference_cost = reward
        combat_preference_cost_applied, combat_preference_audit = 0., ()
        if (self.reward_config.far_distance_cost_hp_per_second or self.reward_config.attack_whiff_cost_hp
                or self.reward_config.spacing_band_cost_hp_per_second):
            from .combat_preference_context import evaluate
            preference = evaluate(getattr(self, '_combat_preference_state', None), combat_preference_context,
                before=before, after=after, events=events, config=self.reward_config,
                reliable=reason is None and not incomplete, terminal=any(dead_latched) or bool(outcome))
            self._combat_preference_state = preference.state
            hp_scale = before.self_max_hp if self.reward_config.normalize_by_max_hp else 1.
            combat_preference_audit = tuple({**item, 'equivalent_self_HP': -item['cost']*hp_scale}
                                           for item in preference.audit_dicts())
            if reason is None:
                combat_preference_cost_applied = -preference.cost
                reward += preference.cost
        damage_adjustment, damage_audit = 0., ()
        if self.reward_config.damage_reward_shaping is not None:
            from .damage_reward_shaping import DamagePreferences
            if not combat_preference_context or 'frames' not in combat_preference_context:
                raise ValueError('damage preferences require the bound frame table')
            if self._damage_preferences is None:
                self._damage_preferences = DamagePreferences(self.reward_config.damage_reward_shaping,
                                                              combat_preference_context['frames'])
            damage_adjustment, damage_audit = self._damage_preferences.advance(
                before, after, events, self.reward_config, reliable=reason is None and not incomplete,
                terminal=any(dead_latched) or kind is not None)
            if reason is None:
                reward += damage_adjustment
        pending = "death" if drain_mode and any(dead_latched) and kind != "death" else None
        finite_task_terminated = kind == "time_limit" and time_limit_is_terminal and accepted_proof is not None
        transition = Transition(f"{before.episode_id}:{len(self.transitions)}", before, after, action, events, reward,
                                reason is None and frozen_human_miss is None and frozen_human_jitter is None,
                                frozen_human_miss=frozen_human_miss,
                                frozen_human_jitter=frozen_human_jitter,
                                terminated=kind == "death" or finite_task_terminated,
                                truncated=kind in ("time_limit", "trial_complete", "external_interrupt") and not finite_task_terminated,
                                boundary_kind=kind, interruption_reason=reason, outcome=outcome, terminal_hp_incomplete=incomplete,
                                terminal_hp_pending=tuple(actor in pending_hp for actor in HP_ACTORS),
                                terminal_hp_pending_proofs=deepcopy(pending_hp) or None,
                                dead_latched=dead_latched, newly_dead=newly_dead, boundary_pending=pending,
                                round_phase="closed" if kind is not None else "death_draining" if pending else "combat",
                                effective_original_life_hp=tuple(pending_hp[actor]["unsettled_original_hp"] if actor in pending_hp
                                                                 else 0 if dead else getattr(after, actor + "_hp")
                                                                 for actor, dead in zip(HP_ACTORS, dead_latched)),
                                drain_proof_id=None if accepted_proof is None else accepted_proof.proof_id,
                                drain_proof=accepted_proof,
                                reward_before_roll_request_cost=reward_before_roll_request_cost,
                                roll_request_cost_applied=roll_request_cost_applied,
                                reward_before_rolling_roll_request_cost=reward_before_rolling_roll_request_cost,
                                rolling_roll_request_cost_applied=rolling_roll_request_cost_applied,
                                rolling_roll_request_cost_proof=rolling_roll_request_cost_proof,
                                reward_before_turn_stumble_onset_cost=reward_before_turn_stumble_onset_cost,
                                turn_stumble_onset_cost_applied=turn_stumble_onset_cost_applied,
                                turn_stumble_onset_proof=turn_stumble_onset_proof,
                                reward_before_guard_break_cost=reward_before_guard_break_cost,
                                guard_break_cost_applied=guard_break_cost_applied,
                                guard_break_equivalent_hp=guard_break_equivalent_hp,
                                guard_break_onset_proof=guard_break_onset_proof,
                                reward_before_frame_wait_cost=reward_before_frame_wait_cost,
                                frame_wait_cost_applied=frame_wait_cost_applied,
                                frame_wait_cost_proof=frame_wait_cost_proof,
                                reward_before_combat_preference_cost=reward_before_combat_preference_cost,
                                combat_preference_cost_applied=combat_preference_cost_applied,
                                combat_preference_audit=combat_preference_audit,
                                damage_reward_shaping_adjustment=damage_adjustment,
                                damage_reward_shaping_audit=damage_audit)
        self._write({"event": "transition", **transition.to_dict()})
        self.transitions.append(transition)
        self._actions.add(action.action_id)
        self._micro_events_seen.update(micro_keys)
        for stream, sequence in micro_keys:
            self._micro_last_sequence[stream] = max(sequence, self._micro_last_sequence.get(stream, -1))
        self.current, self.closed = after, kind is not None
        self.dead_latched, self.boundary_pending = dead_latched, pending
        self._pending_terminal_hp=pending_hp
        if self.first_death_at is None and first_death_at is not None:
            self.first_death_at, self.first_death_sample_id = first_death_at, after.sample_id
        if self.closed:
            self._maintenance_previous = after
        return transition

    def _safe_miss_sequence(self, before, after, miss, jitter):
        if self.frozen_human_pair_v2 and (
                miss.checked_at-miss.read_ended > HUMAN_DROP_PERIOD
                or (after.hp_micro or {}).get('complete') is not True):
            return False
        if not self.transitions or self.transitions[-1].after.sample_id != before.sample_id:
            return True
        last = self.transitions[-1]
        if last.frozen_human_miss is None:
            return True
        if (not self.allow_short_miss_pair or jitter or last.frozen_human_jitter
                or last.interruption_reason or last.trainable or last.reward is None
                or not all((f.hp_micro or {}).get('complete') is True for f in (before, after))
                or (len(self.transitions) >= 2
                    and self.transitions[-2].after.sample_id == last.before.sample_id
                    and self.transitions[-2].frozen_human_miss is not None)):
            return False
        check = human_drop_v2_pair if self.frozen_human_pair_v2 else short_miss_pair
        return check(last.frozen_human_miss, miss, last.before.sampled_at, after.sampled_at)

    def _valid_human_jitter(self, before, after, mark):
        if (not self.frozen_human_handoff or self.draining or not isinstance(mark, dict)
                or mark.get('trainable') is not False or mark.get('limit_s') != self.max_gap_s
                or not (after.hp_micro or {}).get('complete')
                or before.mode != 'combat' or after.mode != 'combat'
                or type(mark.get('source')) is not int or mark.get('target') != mark['source']+1
                or before.sample_id != f"{before.episode_id}:{mark['source']}"
                or after.sample_id != f"{after.episode_id}:{mark['target']}"
                or self.transitions and self.transitions[-1].after.sample_id == before.sample_id
                and self.transitions[-1].frozen_human_jitter is not None):
            return False
        a,b=mark.get('start_s'),mark.get('read_s')
        return (finite(a) and finite(b) and b == after.sampled_at-before.sampled_at
                and min(a,b)>0 and self.max_gap_s < max(a,b) <= self.max_gap_s*4/3+1e-9)

    def observe_reset(self, frame: CombatFrame):
        """Keep reset healing/positioning evidence outside policy rewards."""
        if not self.closed:
            raise TrajectoryError("settle final live edge before recording reset observations")
        if frame.mode not in RESET_MODES:
            raise ValueError("observe_reset requires an explicit noncombat reset/refresh/positioning/inactive mode")
        previous = self._maintenance_previous
        events = hp_events(previous, frame, scope="reset") if previous is not None else ()
        record = {"event": "reset_observation", "frame": asdict(frame), "hp_events": [asdict(e) for e in events],
                  "reward": None, "trainable": False}
        self._write(record)
        self.maintenance_records.append(record)
        self._maintenance_previous = frame
        return record
