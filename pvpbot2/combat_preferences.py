"""Pure, conservative combat-preference evidence for a PVP transition.

This module owns neither game input nor the HP ledger.  A caller supplies
already-validated local samples, continuous HP damage events, a frame table,
and confirmed Light-to-actual-animation bindings.  The returned costs are
separate preference evidence suitable for an existing transition reward/audit.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Protocol


ORDINARY_LIGHT_IDS = frozenset(range(27032000, 27032051, 10)) | {
    27032300, 27032200, 27032210, 27032310, 27032400,
}
CRITICAL_OR_AMBIGUOUS_LIGHT_IDS = frozenset((26031710, 26031719, 27031710, 27031719))
VERIFIED_ROLL_IDS = frozenset((27110, 27111, 27112, 27113))
# Frozen240 047: 23 observed air -> landing -> recovery chains.  These are
# same-decision continuations, not permission to follow arbitrary ID changes.
JUMP_HEAVY_AIR_IDS = frozenset((27033230, 27033240, 27033250))
JUMP_HEAVY_LANDING_ID = 27033270
JUMP_HEAVY_RECOVERY_ID = 27033271
JUMP_HEAVY_SUCCESSOR_VERSION = 'observed-2h-jump-heavy-landing-047-v1'
JUMP_HEAVY_SUCCESSOR_EVIDENCE = 'runs/analysis/full_tactics_001/jump_heavy_047_clarification.json'
JUMP_HEAVY_CATALOG_SHA256 = '9b9fb9cfe69a639518a23796405cefe6202eaeac32d239eefd68f982f856c638'
NEAR_BULLET_WHIFF_VERSION = 'verified_flame_spear_000_001_v1'
NEAR_BULLET_IDS = frozenset((884040000, 884040001))


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class CombatPreferenceConfig:
    far_distance_m: float = 8.0
    far_cost_per_second: float = 50.0
    whiff_cost: float = 50.0
    settlement_grace_s: float = 0.25
    confirmation_bind_timeout_s: float = 0.35
    max_contiguous_dt_s: float = 0.075
    light_animation_ids: frozenset[int] = ORDINARY_LIGHT_IDS
    # This path is opt-in and bound to actual observed attack-result IDs. It
    # must not contain a charge body merely because its input was accepted.
    verified_attack_animation_ids: frozenset[int] = frozenset()
    critical_or_ambiguous_light_ids: frozenset[int] = CRITICAL_OR_AMBIGUOUS_LIGHT_IDS
    verified_roll_animation_ids: frozenset[int] = VERIFIED_ROLL_IDS
    near_bullet_whiff_version: str | None = None
    spacing_band_cost_per_second: float = 0.0
    spacing_band_lower_m: float = 4.0
    spacing_band_upper_m: float = 4.5
    spacing_band_ramp_m: float = 1.5

    def __post_init__(self) -> None:
        for name in ("far_distance_m", "settlement_grace_s", "confirmation_bind_timeout_s", "max_contiguous_dt_s"):
            value = getattr(self, name)
            if not _finite(value) or float(value) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("far_cost_per_second", "whiff_cost", "spacing_band_cost_per_second"):
            value = getattr(self, name)
            if not _finite(value) or float(value) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (not all(_finite(v) for v in (self.spacing_band_lower_m, self.spacing_band_upper_m, self.spacing_band_ramp_m))
                or not 0 < self.spacing_band_lower_m < self.spacing_band_upper_m
                or self.spacing_band_ramp_m <= 0):
            raise ValueError('spacing band needs finite positive ordered bounds and ramp')
        if self.light_animation_ids & self.critical_or_ambiguous_light_ids:
            raise ValueError("ordinary and critical Light animation families must not overlap")
        if (not isinstance(self.verified_attack_animation_ids, frozenset)
                or any(type(value) is not int or value <= 0 for value in self.verified_attack_animation_ids)):
            raise ValueError("verified attack animation IDs must be an explicit frozenset of positive integers")
        if self.verified_attack_animation_ids & self.critical_or_ambiguous_light_ids:
            raise ValueError("verified attacks must exclude critical or ambiguous animations")
        if self.near_bullet_whiff_version not in (None, NEAR_BULLET_WHIFF_VERSION):
            raise ValueError('unknown near-Bullet whiff contract')


@dataclass(frozen=True)
class SlotSnapshot:
    valid: bool
    position_x: float | None
    position_z: float | None
    animation_id: int | None
    phase_s: float | None
    duration_s: float | None
    # Position/identity freshness can remain reliable when the animation
    # internal clock is unavailable.  Far-distance accounting intentionally
    # uses the former; whiff evidence requires the latter.
    clock_reliable: bool = True

    def clock_ok(self) -> bool:
        return (self.valid and self.clock_reliable and isinstance(self.animation_id, int) and not isinstance(self.animation_id, bool)
                and _finite(self.phase_s) and _finite(self.duration_s) and 0 <= float(self.phase_s) < float(self.duration_s))


@dataclass(frozen=True)
class PreferenceSample:
    at: float
    own: SlotSnapshot
    enemy: SlotSnapshot
    mode: str = "combat"
    hp_complete: bool = False
    external_gap: bool = False
    maintenance_active: bool = False
    terminal_or_reset: bool = False
    enemy_hp: float | None = None


@dataclass(frozen=True)
class ContinuousDamageEvent:
    actor: str
    kind: str
    scope: str
    interval_start: float
    interval_end: float
    amount: float


@dataclass(frozen=True)
class ConfirmedLight:
    """A confirmed Light action bound to its observed result animation.

    ``actual_animation_id`` must come from confirmation ``result_clock`` (or
    its equivalent actual observation), never an expected candidate ID.
    """
    action_id: str
    actual_animation_id: int
    confirmed_at: float


@dataclass(frozen=True)
class ConfirmedAttack(ConfirmedLight):
    """A full-tactic decision bound to its actual damage-producing animation.

    The manager emits this for a release result or observed full-charge attack
    window, never just for holding the key or entering a charging pose.
    """


class FrameDescriptions(Protocol):
    def describe(self, animation_id: int, phase_seconds: float | None = None) -> dict[str, Any]: ...


@dataclass(frozen=True)
class _AttackWindow:
    start_s: float
    end_s: float
    absolute_start_at: float
    absolute_end_at: float
    seen_active: bool = False
    completed: bool = False


@dataclass(frozen=True)
class _PendingWhiff:
    action_id: str
    animation_id: int
    windows: tuple[_AttackWindow, ...]
    threat_completed_at: float | None = None
    enemy_damage_observed: bool = False
    kind: str = "light_whiff"
    initial_animation_id: int | None = None
    observed_animation_ids: tuple[int, ...] = ()
    successor_contract: str | None = None
    near_bullet: _NearBullet | None = None
    ambiguous_refill: bool = False


@dataclass(frozen=True)
class _NearBullet:
    spawn_start_s: float
    spawn_end_s: float
    lifetime_game_s: float
    remaining_game_s: float = 0.
    spawn_observed: bool = False
    spawn_completed: bool = False
    source_finished: bool = False
    settlement_remaining_game_s: float | None = None


@dataclass(frozen=True)
class _PreferenceEdge:
    before: PreferenceSample
    after: PreferenceSample
    damage_events: tuple[ContinuousDamageEvent, ...]


@dataclass(frozen=True)
class PreferenceState:
    pending_confirmations: tuple[ConfirmedLight, ...] = ()
    pending_whiffs: tuple[_PendingWhiff, ...] = ()
    resolved_action_ids: frozenset[str] = frozenset()
    # An observed confirmation is delivered after the preceding ledger edge
    # was already settled. Keep that one edge as evidence, never reward replay.
    previous_edge: _PreferenceEdge | None = None

    @property
    def pending_whiff(self) -> _PendingWhiff | None:
        """Read-only compatibility view for single-instance callers."""
        return self.pending_whiffs[0] if len(self.pending_whiffs) == 1 else None


@dataclass(frozen=True)
class PreferenceEvidence:
    kind: str
    status: str
    reason: str
    cost: float = 0.0
    decision_action_id: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def audit_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "status": self.status, "reason": self.reason, "cost": self.cost,
                "decision_action_id": self.decision_action_id, **self.detail}


@dataclass(frozen=True)
class PreferenceResult:
    state: PreferenceState
    cost: float
    evidence: tuple[PreferenceEvidence, ...]

    def audit_dicts(self) -> list[dict[str, Any]]:
        return [item.audit_dict() for item in self.evidence]


def _edge_reason(before: PreferenceSample, after: PreferenceSample, config: CombatPreferenceConfig, *, require_clock: bool = True) -> str | None:
    if not (_finite(before.at) and _finite(after.at) and 0 < after.at - before.at <= config.max_contiguous_dt_s):
        return "noncontinuous_or_invalid_dt"
    for sample in (before, after):
        if sample.mode != "combat": return "noncombat"
        if sample.maintenance_active: return "maintenance_active"
        if sample.external_gap: return "external_gap"
        if sample.terminal_or_reset: return "terminal_or_reset"
        if not sample.hp_complete: return "hp_not_complete"
        if not sample.own.valid or not sample.enemy.valid: return "unreliable_slot"
        if require_clock and (not sample.own.clock_ok() or not sample.enemy.clock_ok()):
            return "unreliable_animation_clock"
    return None


def _distance(sample: PreferenceSample) -> float | None:
    if not sample.own.valid or not sample.enemy.valid:
        return None
    values = (sample.own.position_x, sample.own.position_z, sample.enemy.position_x, sample.enemy.position_z)
    if not all(_finite(value) for value in values):
        return None
    return math.hypot(float(values[0]) - float(values[2]), float(values[1]) - float(values[3]))


def _damage_for_enemy(events: tuple[ContinuousDamageEvent, ...], start: float, end: float) -> tuple[bool, bool]:
    """Return (enemy damage seen, malformed/relevant-untrusted event seen)."""
    seen = malformed = False
    for event in events:
        if not (_finite(event.interval_start) and _finite(event.interval_end) and event.interval_start <= event.interval_end):
            malformed = True; continue
        if event.interval_end < start or event.interval_start > end:
            continue
        if event.actor == "enemy" and event.kind == "damage" and event.scope == "combat":
            if not _finite(event.amount) or event.amount <= 0:
                malformed = True
            else:
                seen = True
    return seen, malformed


def _ordinary_confirmation(item: ConfirmedLight, config: CombatPreferenceConfig) -> str | None:
    if (not isinstance(item.action_id, str) or not item.action_id
            or type(item.actual_animation_id) is not int or not _finite(item.confirmed_at)):
        return "malformed_confirmed_light"
    if item.actual_animation_id in config.critical_or_ambiguous_light_ids:
        return "critical_or_ambiguous_light_animation"
    if isinstance(item, ConfirmedAttack):
        if item.actual_animation_id not in config.verified_attack_animation_ids:
            return "confirmed_animation_not_in_verified_attack_family"
    elif item.actual_animation_id not in config.light_animation_ids:
        return "confirmed_animation_not_in_ordinary_light_family"
    return None


def _make_pending(item: ConfirmedLight, sample: PreferenceSample, frames: FrameDescriptions,
                  before: PreferenceSample, config: CombatPreferenceConfig) -> tuple[_PendingWhiff | None, str | None]:
    if sample.own.animation_id != item.actual_animation_id or sample.at + 1e-9 < item.confirmed_at:
        return None, "confirmed_animation_not_yet_observed"
    full_attack = isinstance(item, ConfirmedAttack)
    # Full-track lookup prevents a late charge confirmation from silently
    # dropping a previous damage window which describe(id, phase) omits.
    description = frames.describe(item.actual_animation_id, None if full_attack else sample.own.phase_s)
    near = None
    if (full_attack and config.near_bullet_whiff_version is not None
            and item.actual_animation_id in NEAR_BULLET_IDS):
        near = _near_bullet_contract(frames, item.actual_animation_id, description)
        if near is None:
            return None, 'near_bullet_static_contract_mismatch'
    if full_attack and (description.get("bullet_spawn_windows") or description.get("bullet_spawn_history")
                        or description.get("other_event_windows") or "Bullet" in description.get("labels", [])) and near is None:
        return None, "residual_attack_effect_track_not_verified_for_whiff"
    if not (description.get("animation_known") and description.get("attacks_known")):
        return None, "ordinary_light_attack_track_unknown"
    windows = []
    for item_window in description.get("attack_windows") or []:
        start, end = item_window.get("start_seconds"), item_window.get("end_seconds")
        if _finite(start) and _finite(end) and 0 <= float(start) < float(end):
            start_s, end_s = float(start), float(end)
            # The caller's reliable unit-speed internal clock is the sole
            # basis for this one conversion.  Once bound, later transitions
            # never reinterpret these windows through a new own animation.
            absolute_start = sample.at + start_s - float(sample.own.phase_s)
            absolute_end = sample.at + end_s - float(sample.own.phase_s)
            active = absolute_start <= sample.at < absolute_end
            windows.append(_AttackWindow(start_s, end_s, absolute_start, absolute_end, seen_active=active))
        elif full_attack:
            return None, "actual_attack_window_malformed"
    if not windows:
        return None, "no_actual_light_attack_window_observed"
    if full_attack and min(window.absolute_start_at for window in windows) < before.at - 1e-9:
        # The binding transition contains all reliable HP/iframe evidence we
        # can attribute conservatively. Earlier windows could already have hit.
        return None, "attack_started_before_complete_confirmation_edge"
    return _PendingWhiff(item.action_id, item.actual_animation_id, tuple(windows),
                         kind="attack_whiff" if full_attack else "light_whiff",
                         initial_animation_id=item.actual_animation_id,
                         observed_animation_ids=(item.actual_animation_id,), near_bullet=near), None


def _near_bullet_contract(frames, identity, description):
    """Exact existing finite parameter certificate, never all Bullet tracks."""
    from .emitted_effect_drain import SOURCE_PARAMETERS
    bound = SOURCE_PARAMETERS.get(identity)
    manifest = getattr(frames, 'manifest', {})
    if (bound is None or manifest.get('version') != '1.17'
            or manifest.get('catalog', {}).get('sha256') != JUMP_HEAVY_CATALOG_SHA256
            or description.get('version') != '1.17' or not description.get('animation_known')
            or not description.get('attacks_known') or description.get('other_event_windows')
            or description.get('bullet_spawn_history')):
        return None
    attack = (50/30, 55/30) if identity == 884040000 else (7/30, 12/30)
    if [(w.get('start_seconds'), w.get('end_seconds')) for w in description.get('attack_windows', ())] != [attack]:
        return None
    bullets = description.get('bullet_spawn_windows') or ()
    if len(bullets) != 1:
        return None
    row = bullets[0]; parameters = row.get('parameters') or {}
    if ((row.get('start_seconds'), row.get('end_seconds')) != bound['spawn_windows_s'][0]
            or parameters.get('resolved') is not True
            or parameters.get('identifiers') not in ([bound['bullet_id']], (bound['bullet_id'],))
            or parameters.get('child_identifiers') not in ([], ())
            or parameters.get('life_min_s') != bound['life_game_s']
            or parameters.get('life_max_s') != bound['life_game_s']):
        return None
    return _NearBullet(*bound['spawn_windows_s'][0], bound['life_game_s'])


def _near_clock_progress(before, after):
    """Reuse emitted-effect drain's conservative common game-clock assumption."""
    dt = after.at-before.at
    deltas = [min(float(b.phase_s)-float(a.phase_s), dt)
              for a, b in ((before.own, after.own), (before.enemy, after.enemy))
              if a.animation_id == b.animation_id and abs(a.duration_s-b.duration_s) <= 1e-4
              and 0 <= b.phase_s-a.phase_s <= dt+1/30+.005]
    return max(deltas, default=0.)


def _advance_near_bullet(pending, before, after, frames, events, config):
    """Track an observed Skill branch; HP remains owned solely by its ledger."""
    def evidence(status, reason, **kwargs):
        return _whiff_evidence('attack_whiff', status, reason, decision_action_id=pending.action_id,
            detail=dict(near_bullet_whiff_version=NEAR_BULLET_WHIFF_VERSION,
                initial_animation_id=pending.initial_animation_id,
                observed_animation_ids=list(pending.observed_animation_ids),
                bullet_remaining_game_s=pending.near_bullet.remaining_game_s,
                lifetime_basis='finite_flame_spear_emitted_effect_drain_v3_parameter_life',
                clock_assumption='observed_unit_speed_animation_progress_shares_effect_simulation_clock',
                damage_owner_inferred=False, projectile_absence_directly_observed=False), **kwargs)
    reason = _edge_reason(before, after, config)
    if reason:
        return None, evidence('unknown', reason)
    damage, malformed = _damage_for_enemy(events, before.at, after.at)
    if malformed:
        return None, evidence('unknown', 'malformed_continuous_damage_event')
    pending = replace(pending, enemy_damage_observed=pending.enemy_damage_observed or damage)
    # Any reliable enemy damage conservatively excludes this whiff; this is
    # neither unique attribution nor an additional positive HP reward.
    if pending.enemy_damage_observed:
        return None, evidence('damage_observed', 'enemy_combat_damage_observed_during_attack_or_settlement')
    near = pending.near_bullet
    progress = _near_clock_progress(before, after)
    was_alive = near.remaining_game_s > 0
    near = replace(near, remaining_game_s=max(0., near.remaining_game_s-progress))
    same = after.own.animation_id == pending.animation_id
    if not near.source_finished and not same:
        # 072's five actual release branches: startup .6333-.6501 -> new
        # 001 at 0-.0334. Include one control/TAE quantization margin only.
        valid_successor = (pending.animation_id == 884040000 and after.own.animation_id == 884040001
            and pending.observed_animation_ids == (884040000,)
            and before.own.animation_id == 884040000 and .60 <= before.own.phase_s <= .70
            and 0 <= after.own.phase_s <= .075 and not near.spawn_observed)
        if not valid_successor:
            return None, evidence('unknown', 'near_bullet_source_interrupted_or_successor_unverified')
        description = frames.describe(884040001, None)
        near = _near_bullet_contract(frames, 884040001, description)
        if near is None:
            return None, evidence('unknown', 'near_bullet_successor_static_contract_mismatch')
        phase = after.own.phase_s
        windows = tuple(_AttackWindow(w['start_seconds'], w['end_seconds'],
            after.at+w['start_seconds']-phase, after.at+w['end_seconds']-phase)
            for w in description['attack_windows'])
        pending = replace(pending, animation_id=884040001, windows=windows,
            observed_animation_ids=(884040000, 884040001), near_bullet=near)
        same = True
    if not near.source_finished:
        phase = after.own.phase_s
        previous_phase = before.own.phase_s if before.own.animation_id == pending.animation_id else None
        if previous_phase is not None and (phase + .025 < previous_phase
                or abs(before.own.duration_s-after.own.duration_s) > 1e-4
                or phase-previous_phase > after.at-before.at+1/30+.005):
            return None, evidence('unknown', 'near_bullet_source_clock_restart_or_jump')
        windows = tuple(replace(w,
            absolute_start_at=after.at+w.start_s-phase, absolute_end_at=after.at+w.end_s-phase,
            seen_active=w.seen_active or w.start_s <= phase < w.end_s,
            completed=w.completed or phase >= w.end_s) for w in pending.windows)
        pending = replace(pending, windows=windows)
        if any(w.completed and not w.seen_active for w in windows):
            return None, evidence('unknown', 'near_bullet_attack_window_not_observed_active')
        crossed_spawn = (previous_phase is not None and previous_phase <= near.spawn_end_s
                         and phase >= near.spawn_start_s)
        if crossed_spawn:
            # Re-arm through spawn completion, as in the existing effect
            # drain; do not assume first emission time or infer its position.
            near = replace(near, remaining_game_s=near.lifetime_game_s, spawn_observed=True)
        near = replace(near, spawn_completed=near.spawn_completed or phase >= near.spawn_end_s)
        near = replace(near, source_finished=all(w.completed for w in windows)
            and near.spawn_observed and near.spawn_completed)
    pending = replace(pending, near_bullet=near)
    # A possible residual near Bullet is conservatively evaded whenever an
    # actual mandatory iframe overlaps this reliable observed interval.
    windows = pending.windows
    if was_alive or near.remaining_game_s > 0:
        windows += (_AttackWindow(0., after.at-before.at, before.at, after.at, seen_active=True),)
    checked = replace(pending, windows=windows)
    if any(w.seen_active for w in windows):
        for endpoint in (before, after):
            evaded, reason = _enemy_roll_overlap(endpoint, checked, frames, config)
            if reason:
                return None, evidence('unknown', reason)
            if evaded:
                return None, evidence('evaded', 'enemy_verified_iframe_overlapped_attack_or_possible_near_bullet')
    if not near.source_finished or near.remaining_game_s > 1e-9:
        return pending, evidence('pending', 'waiting_for_observed_attack_and_near_bullet_game_time')
    if near.settlement_remaining_game_s is None:
        near = replace(near, settlement_remaining_game_s=config.settlement_grace_s)
    else:
        near = replace(near, settlement_remaining_game_s=max(0., near.settlement_remaining_game_s-progress))
    pending = replace(pending, near_bullet=near)
    if near.settlement_remaining_game_s > 1e-9:
        return pending, evidence('pending', 'waiting_for_continuous_HP_and_game_time_settlement')
    return None, evidence('whiff', 'observed_attack_and_finite_near_bullet_settled_without_damage_or_iframe_overlap',
                          cost=-config.whiff_cost)


def _whiff_evidence(kind: str, status: str, reason: str, **kwargs) -> PreferenceEvidence:
    if kind == "attack_whiff":
        reason = reason.replace("actual_light_attack", "actual_attack").replace("light", "attack")
    return PreferenceEvidence(kind, status, reason, **kwargs)


def _enemy_roll_overlap(sample: PreferenceSample, pending: _PendingWhiff, frames: FrameDescriptions,
                        config: CombatPreferenceConfig) -> tuple[bool, str | None]:
    """Use only internal Roll-family clock plus mandatory frame-table iframes."""
    enemy = sample.enemy
    if enemy.animation_id in config.verified_roll_animation_ids:
        # Ask for the complete track.  ``FrameData.describe(id, phase)``
        # intentionally omits already-past windows, but a current own attack
        # can still overlap an iframe which started just before this sample.
        description = frames.describe(enemy.animation_id, None)
        if not (description.get("animation_known") and description.get("iframes_known")):
            return False, "enemy_roll_iframe_track_unknown"
        mandatory = [row for row in description.get("iframes") or [] if row.get("optional") is False]
        if not mandatory:
            return False, "enemy_roll_has_no_verified_mandatory_iframe"
        for iframe in mandatory:
            start, end = iframe.get("start_seconds"), iframe.get("end_seconds")
            if not (_finite(start) and _finite(end) and start < end):
                return False, "enemy_roll_iframe_window_malformed"
            iframe_start = sample.at + float(start) - float(enemy.phase_s)
            iframe_end = sample.at + float(end) - float(enemy.phase_s)
            for attack in pending.windows:
                if not attack.seen_active:
                    continue
                if iframe_start < attack.absolute_end_at and attack.absolute_start_at < iframe_end:
                    return True, None
        return False, None
    description = frames.describe(enemy.animation_id, enemy.phase_s)
    if not description.get("animation_known"):
        return False, "enemy_animation_unknown_cannot_exclude_roll"
    if "Dodge" in (description.get("labels") or []):
        return False, "enemy_dodge_outside_verified_roll_family"
    return False, None


def _follow_jump_heavy_successor(pending: _PendingWhiff, before: PreferenceSample, after: PreferenceSample,
                               frames: FrameDescriptions) -> tuple[_PendingWhiff | None, str]:
    """Bind only an actually observed finite continuation to its own clock.

    Air windows beyond this observed branch change no longer describe the
    executed strike. Damage/iframe evidence already seen is never cleared.
    Landing is not predicted at initial confirmation or from elapsed wall time.
    """
    source, target = pending.animation_id, after.own.animation_id
    air_to_landing = (source in JUMP_HEAVY_AIR_IDS and target == JUMP_HEAVY_LANDING_ID
                      and pending.observed_animation_ids == (source,))
    landing_to_recovery = (source == JUMP_HEAVY_LANDING_ID and target == JUMP_HEAVY_RECOVERY_ID
                          and pending.successor_contract == JUMP_HEAVY_SUCCESSOR_VERSION)
    if (pending.kind != 'attack_whiff' or pending.initial_animation_id not in JUMP_HEAVY_AIR_IDS
            or before.own.animation_id != source or not (air_to_landing or landing_to_recovery)):
        return None, 'actual_light_interrupted_before_all_attack_windows_completed'
    manifest = getattr(frames,'manifest',{})
    if (manifest.get('version') != '1.17'
            or manifest.get('catalog',{}).get('sha256') != JUMP_HEAVY_CATALOG_SHA256):
        return None, 'jump_heavy_successor_frame_contract_unknown'
    description = frames.describe(target,None)
    if (not description.get('animation_known') or description.get('version') != '1.17'
            or description.get('bullet_spawn_windows') or description.get('bullet_spawn_history')
            or description.get('other_event_windows')):
        return None, 'jump_heavy_successor_attack_track_unknown'
    rows = description.get('attack_windows') or []
    if air_to_landing:
        # Require this exact downloaded landing track, and a phase-preserving
        # layer transition (one 30Hz/60Hz observation quantization tolerance).
        if (not description.get('attacks_known') or len(rows) != 1
                or rows[0].get('start_seconds') != 14/30 or rows[0].get('end_seconds') != 17/30
                or float(after.own.phase_s) + .025 < float(before.own.phase_s)):
            return None, 'jump_heavy_landing_track_or_phase_unverified'
        start,end = float(rows[0]['start_seconds']),float(rows[0]['end_seconds'])
        phase = float(after.own.phase_s)
        # A first observation after the complete landing window is not proof
        # that it was reliably observed active.
        if phase >= end:
            return None, 'jump_heavy_landing_attack_window_not_observed_active'
        windows = (_AttackWindow(start,end,after.at+start-phase,after.at+end-phase,
                                seen_active=start <= phase < end),)
    else:
        # 33271 resets its own clock and contains no Attack. Use the already
        # observed 33270 window, never interpret recovery phase as attack phase.
        if (description.get('attacks_known') or rows
                or not all(w.seen_active and after.at >= w.absolute_end_at for w in pending.windows)):
            return None, 'jump_heavy_recovery_before_observed_landing_window_complete'
        windows = pending.windows
    return replace(pending,animation_id=target,windows=windows,
        observed_animation_ids=pending.observed_animation_ids+(target,),
        successor_contract=JUMP_HEAVY_SUCCESSOR_VERSION), 'verified_jump_heavy_successor_observed'


def _possible_hidden_hit(before: PreferenceSample, after: PreferenceSample) -> bool:
    """A new hit reaction and net HP rise can hide damage within one host interval.

    Never infer the amount or a successful hit. Only veto a negative whiff label.
    """
    return (before.enemy.clock_ok() and after.enemy.clock_ok()
            and after.enemy.animation_id in (5000, 5001, 5002, 5104, 5204, 5234)
            and before.enemy.animation_id != after.enemy.animation_id
            and _finite(before.enemy_hp) and _finite(after.enemy_hp)
            and 0 < before.enemy_hp < after.enemy_hp)


def _advance_pending(pending: _PendingWhiff, before: PreferenceSample, after: PreferenceSample, frames: FrameDescriptions,
                     events: tuple[ContinuousDamageEvent, ...], config: CombatPreferenceConfig) -> tuple[_PendingWhiff | None, PreferenceEvidence | None]:
    if pending.near_bullet is not None:
        return _advance_near_bullet(pending, before, after, frames, events, config)
    def evidence(status, reason, **kwargs):
        detail = kwargs.pop('detail',{})
        if pending.successor_contract is not None:
            detail = {**detail,'successor_contract':pending.successor_contract,
                'initial_animation_id':pending.initial_animation_id,
                'observed_animation_ids':list(pending.observed_animation_ids),
                'actual_attack_windows':[{'animation_id':JUMP_HEAVY_LANDING_ID,
                    'start_s':w.start_s,'end_s':w.end_s,'absolute_start_at':w.absolute_start_at,
                    'absolute_end_at':w.absolute_end_at} for w in pending.windows]}
        return _whiff_evidence(pending.kind,status,reason,decision_action_id=pending.action_id,detail=detail,**kwargs)
    reason = _edge_reason(before, after, config)
    if reason:
        return None, evidence("unknown", reason)
    damage, malformed = _damage_for_enemy(events, before.at, after.at)
    if malformed:
        return None, evidence("unknown", "malformed_continuous_damage_event")
    pending = replace(pending, enemy_damage_observed=pending.enemy_damage_observed or damage)
    if (pending.kind == "light_whiff" and pending.animation_id == 27032000
            and not pending.ambiguous_refill and not pending.enemy_damage_observed
            and any(w.absolute_start_at <= after.at for w in pending.windows)
            and _possible_hidden_hit(before, after)):
        pending = replace(pending, ambiguous_refill=True)
    if pending.threat_completed_at is None:
        if after.own.animation_id != pending.animation_id:
            successor,reason = _follow_jump_heavy_successor(pending,before,after,frames)
            if successor is None:
                return None, evidence("unknown",reason)
            pending = successor
        if (before.own.animation_id == pending.animation_id
                and float(after.own.phase_s) + .025 < float(before.own.phase_s)):
            return None, evidence("unknown", "actual_light_same_id_restarted_before_all_attack_windows_completed")
        windows = []
        for item in pending.windows:
            active = item.seen_active or (item.absolute_start_at <= after.at < item.absolute_end_at)
            completed = item.completed or after.at >= item.absolute_end_at
            windows.append(replace(item, seen_active=active, completed=completed))
        pending = replace(pending, windows=tuple(windows))
        # Check the actual enemy Roll clock on every observed active attack
        # row. A later recovery row alone cannot faithfully reconstruct an
        # earlier opponent iframe.
        if any(item.seen_active for item in pending.windows):
            for endpoint in ((before, after) if pending.kind == "attack_whiff" else (after,)):
                evaded, iframe_reason = _enemy_roll_overlap(endpoint, pending, frames, config)
                if iframe_reason:
                    return None, evidence("unknown", iframe_reason)
                if evaded:
                    return None, evidence("evaded", "enemy_verified_mandatory_roll_iframe_overlapped_attack_window")
        if not all(item.seen_active for item in pending.windows):
            # A configured window never visibly entered its active phase.
            if any(item.completed and not item.seen_active for item in pending.windows):
                return None, evidence("unknown", "actual_light_attack_window_not_observed_active")
            return pending, evidence("pending", "waiting_for_actual_attack_window")
        if not all(item.completed for item in pending.windows):
            return pending, evidence("pending", "waiting_for_actual_attack_windows_to_complete")
        pending = replace(pending, threat_completed_at=after.at)
    evaded, iframe_reason = _enemy_roll_overlap(after, pending, frames, config)
    if iframe_reason:
        return None, evidence("unknown", iframe_reason)
    if evaded:
        return None, evidence("evaded", "enemy_verified_mandatory_roll_iframe_overlapped_attack_window")
    if pending.enemy_damage_observed:
        return None, evidence("damage_observed", "enemy_combat_damage_observed_during_attack_or_settlement")
    if after.at - pending.threat_completed_at + 1e-9 < config.settlement_grace_s:
        return pending, evidence("pending", "waiting_for_continuous_HP_settlement",
                                            detail={"remaining_settlement_s": config.settlement_grace_s - (after.at - pending.threat_completed_at)})
    if pending.ambiguous_refill:
        return None, evidence("unknown", "enemy_hp_rise_with_new_hit_reaction")
    return None, evidence("whiff", "all_actual_attack_windows_completed_without_enemy_damage_or_roll_iframe_overlap",
                                    cost=-config.whiff_cost)


def _far_evidence(before: PreferenceSample, after: PreferenceSample, config: CombatPreferenceConfig) -> PreferenceEvidence | None:
    if not config.far_cost_per_second:
        return None
    reason = _edge_reason(before, after, config, require_clock=False)
    if reason:
        return PreferenceEvidence("far_distance", "unknown", reason)
    first, second = _distance(before), _distance(after)
    if first is None or second is None:
        return PreferenceEvidence("far_distance", "unknown", "position_unavailable")
    if first <= config.far_distance_m or second <= config.far_distance_m:
        return None
    dt = after.at - before.at
    return PreferenceEvidence("far_distance", "charged", "reliable_combat_interval_both_endpoints_far",
        cost=-config.far_cost_per_second * dt,
        detail={"dt_s": dt, "distance_before_m": first, "distance_after_m": second,
                "equivalent_self_HP": config.far_cost_per_second * dt})


def _spacing_band_evidence(before, after, config):
    """A small opt-in occupancy cost, never a hit/safety label or movement macro.

    Integrate a bounded piecewise-linear rate along the two measured endpoint
    distances. No reward is paid for entering/staying in the band. Maintenance,
    reset, terminal tails and unreliable intervals use the existing exclusions.
    """
    if not config.spacing_band_cost_per_second:
        return None
    reason = _edge_reason(before, after, config, require_clock=False)
    if reason:
        return PreferenceEvidence('spacing_band', 'unknown', reason)
    first, second = _distance(before), _distance(after)
    if first is None or second is None:
        return PreferenceEvidence('spacing_band', 'unknown', 'position_unavailable')
    low, high, ramp = config.spacing_band_lower_m, config.spacing_band_upper_m, config.spacing_band_ramp_m
    def rate(distance):
        return min(1., max(low-distance, distance-high, 0.) / ramp)
    cuts = [0., 1.]
    if first != second:
        cuts += [(point-first)/(second-first) for point in (low-ramp, low, high, high+ramp)
                 if min(first, second) < point < max(first, second)]
    cuts.sort()
    mean_rate = sum((b-a)*.5*(rate(first+(second-first)*a)+rate(first+(second-first)*b))
                    for a,b in zip(cuts, cuts[1:]))
    dt = after.at-before.at
    return PreferenceEvidence('spacing_band', 'charged' if mean_rate else 'inside_band',
        'bounded_distance_occupancy_preference_not_safety_or_skill_reward',
        cost=-config.spacing_band_cost_per_second*dt*mean_rate,
        detail=dict(dt_s=dt, distance_before_m=first, distance_after_m=second,
                    mean_rate_fraction=mean_rate, band_m=[low, high], ramp_m=ramp))


def _finish_many(evidence: list[PreferenceEvidence], resolved: set[str], item: PreferenceEvidence) -> None:
    evidence.append(item)
    if item.status != "pending" and item.decision_action_id:
        resolved.add(item.decision_action_id)


def _binding_edge(pending: _PendingWhiff, action_id: str, before: PreferenceSample, after: PreferenceSample,
                  frames: FrameDescriptions, events: tuple[ContinuousDamageEvent, ...],
                  config: CombatPreferenceConfig) -> tuple[_PendingWhiff | None, PreferenceEvidence]:
    damage, malformed = _damage_for_enemy(events, before.at, after.at)
    if malformed:
        return None, _whiff_evidence(pending.kind, "unknown", "malformed_continuous_damage_event", decision_action_id=action_id)
    if damage:
        pending = replace(pending, enemy_damage_observed=True)
    if any(window.seen_active for window in pending.windows):
        for endpoint in ((before, after) if pending.kind == "attack_whiff" else (after,)):
            evaded, iframe_reason = _enemy_roll_overlap(endpoint, pending, frames, config)
            if iframe_reason:
                return None, _whiff_evidence(pending.kind, "unknown", iframe_reason, decision_action_id=action_id)
            if evaded:
                return None, _whiff_evidence(pending.kind, "evaded", "enemy_verified_mandatory_roll_iframe_overlapped_attack_window", decision_action_id=action_id)
    return pending, _whiff_evidence(pending.kind, "pending", "confirmed_light_bound_to_actual_animation_instance",
                                       decision_action_id=action_id, detail={"actual_animation_id": pending.animation_id})


def advance_preferences(state: PreferenceState, before: PreferenceSample, after: PreferenceSample, frames: FrameDescriptions,
                        damage_events: tuple[ContinuousDamageEvent, ...] = (), confirmed_lights: tuple[ConfirmedLight, ...] = (),
                        config: CombatPreferenceConfig = CombatPreferenceConfig(), *,
                        confirmed_attacks: tuple[ConfirmedAttack, ...] = ()) -> PreferenceResult:
    """Advance confirmed actual attack instances and charge far distance once."""
    events = tuple(damage_events)
    far = _far_evidence(before, after, config)
    evidence: list[PreferenceEvidence] = [] if far is None else [far]
    band = _spacing_band_evidence(before, after, config)
    if band is not None:
        evidence.append(band)
    resolved = set(state.resolved_action_ids)
    active: list[_PendingWhiff] = []
    for pending in state.pending_whiffs:
        next_pending, item = _advance_pending(pending, before, after, frames, events, config)
        if item is not None:
            _finish_many(evidence, resolved, item)
        if next_pending is not None:
            active.append(next_pending)
    queue: list[ConfirmedLight] = []
    pending_ids, queued_ids = {item.action_id for item in active}, set()
    whiff_reason = _edge_reason(before, after, config, require_clock=True)
    for confirmed in tuple(state.pending_confirmations) + tuple(confirmed_lights) + tuple(confirmed_attacks):
        action_id = confirmed.action_id
        kind = "attack_whiff" if isinstance(confirmed, ConfirmedAttack) else "light_whiff"
        if action_id in resolved or action_id in pending_ids or action_id in queued_ids:
            evidence.append(_whiff_evidence(kind, "unknown", "duplicate_or_already_resolved_light_action_id", decision_action_id=action_id)); continue
        invalid = _ordinary_confirmation(confirmed, config)
        if invalid:
            _finish_many(evidence, resolved, _whiff_evidence(kind, "unknown", invalid, decision_action_id=action_id)); continue
        if whiff_reason:
            _finish_many(evidence, resolved, _whiff_evidence(kind, "unknown", whiff_reason, decision_action_id=action_id)); continue
        binding_before, binding_after, binding_events = before, after, events
        replay_observation_edge = False
        previous = state.previous_edge
        if (isinstance(confirmed, ConfirmedAttack) and previous is not None
                and abs(confirmed.confirmed_at - before.at) <= 1e-8
                and previous.after == before
                and _edge_reason(previous.before, previous.after, config) is None):
            # The confirmation arrived from observing the source of this edge.
            # Bind to that exact source clock, including its already-recorded
            # damage/iframe evidence, then advance normally to the new target.
            binding_before, binding_after = previous.before, previous.after
            binding_events = previous.damage_events
            replay_observation_edge = True
        created, reason = _make_pending(confirmed, binding_after, frames, binding_before, config)
        if created is None:
            if reason == "confirmed_animation_not_yet_observed" and after.at - confirmed.confirmed_at <= config.confirmation_bind_timeout_s:
                queue.append(confirmed); queued_ids.add(action_id)
            else:
                final_reason = "confirmed_light_actual_animation_not_observed" if reason == "confirmed_animation_not_yet_observed" else str(reason)
                _finish_many(evidence, resolved, _whiff_evidence(kind, "unknown", final_reason, decision_action_id=action_id))
            continue
        if any(created.animation_id == item.animation_id and created.windows == item.windows for item in active):
            _finish_many(evidence, resolved, _whiff_evidence(kind, "unknown", "another_light_instance_already_pending", decision_action_id=action_id)); continue
        created, item = _binding_edge(created, action_id, binding_before, binding_after, frames, binding_events, config)
        _finish_many(evidence, resolved, item)
        if created is not None and replay_observation_edge:
            created, item = _advance_pending(created, before, after, frames, events, config)
            if item is not None:
                _finish_many(evidence, resolved, item)
        if created is not None:
            active.append(created); pending_ids.add(action_id)
    return PreferenceResult(PreferenceState(tuple(queue), tuple(active), frozenset(resolved),
                                            _PreferenceEdge(before, after, events)),
                            sum(item.cost for item in evidence), tuple(evidence))
