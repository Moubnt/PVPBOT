"""Opt-in frame-wait preference, not a hit predictor or execution rule.

Pure source-snapshot helpers; no input, network, live read or model dependency.
"""
from copy import deepcopy
import math
from numbers import Real

VERSION = "frame_wait_preference_cost_v1"
WAIT_SECONDS = .30
MAX_COST = .02
IDLE = 10000000  # Verified self standing-idle context, never an enemy move rule.
MAX_SOURCE_AGE_S = .075
_SLOT_FIELDS = ("valid", "sample_ended", "animation_clock_observed", "animation_internal_id",
                "animation_elapsed_seconds", "animation_duration_seconds", "animation_speed",
                "animation_clock_status", "animation_a", "animation_b", "read_errors")


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def validate_coefficient(value):
    if not _finite(value) or value < 0:
        raise ValueError("frame_wait_cost_per_second must be finite and nonnegative")
    return float(value)


def validate_scope(value, *, stage, control_profile, reward_objective):
    value = validate_coefficient(value)
    if value and (stage != "D_pvp" or control_profile != "roll_defense"
                  or reward_objective != "profile_default"):
        raise ValueError("frame_wait_cost_per_second requires D_pvp roll_defense profile_default")
    return value


def configuration(coefficient):
    return dict(version=VERSION, coefficient_per_second=validate_coefficient(coefficient),
                enabled=bool(coefficient), wait_seconds=WAIT_SECONDS, max_cost=MAX_COST,
                formula="min(max_cost, coefficient_per_second * max(0, earliest_time_to_start - wait_seconds))",
                source="exact_current_s_t_internal_direct_Attack_complete_table_windows",
                interpretation="explicit_wait_preference_not_hit_safety_or_future_damage_prediction",
                changes_action_mask=False, iframe_overlap_bonus=0.)


def capture_source(row, *, sample_id, control_available, primitive_pending):
    """Copy only fields already read for this exact observation, never latest()."""
    slots = row.get("slots") or []
    return dict(source_sample_id=sample_id, source_at=row.get("read_ended"),
                mode=row.get("mode"), external_gap=row.get("external_gap"),
                control_available=bool(control_available), primitive_pending=bool(primitive_pending),
                input=deepcopy(row.get("input")),
                slots=[deepcopy({k: slot.get(k) for k in _SLOT_FIELDS}) for slot in slots])


def _reliable_clock(slot, now):
    phase, duration, stamp = (slot.get(k) for k in
                             ("animation_elapsed_seconds", "animation_duration_seconds", "sample_ended"))
    errors = slot.get("read_errors") or {}
    return bool(slot.get("valid") is True and slot.get("animation_clock_observed") is True
                and type(slot.get("animation_internal_id")) is int
                and slot["animation_internal_id"] >= 0
                and slot.get("animation_clock_status") in (None, "observed")
                and not any(k in errors for k in ("animation_clock", "animation_internal_id"))
                and _finite(phase) and _finite(duration) and 0 <= phase < duration
                and _finite(stamp) and _finite(now) and 0 <= now-stamp <= MAX_SOURCE_AGE_S
                and _finite(slot.get("animation_speed")) and slot.get("animation_speed") == 1.)


def preference_proof(frames, source, *, action_id, from_sample_id, sampled_at, sampled_action, coefficient):
    """One auditable cost decision. An unknown or ineligible source costs zero."""
    coefficient = validate_coefficient(coefficient)
    result = dict(version=VERSION, action_id=action_id, source_sample_id=from_sample_id,
                  source_at=None, sampled_at=sampled_at, sampled_action=list(sampled_action),
                  coefficient_per_second=coefficient, wait_seconds=WAIT_SECONDS, max_cost=MAX_COST,
                  eligible=False, reason="disabled", cost=0., earliest_time_to_start=None,
                  attack_windows=[], frame_data_version=getattr(frames, "version", None),
                  frame_catalog_sha256=(getattr(frames, "manifest", {}).get("catalog") or {}).get("sha256"))
    if not coefficient:
        return result
    if not isinstance(source, dict) or source.get("source_sample_id") != from_sample_id:
        raise ValueError("frame wait source does not match current policy sample")
    result.update(source_at=source.get("source_at"))

    def skip(reason):
        result["reason"] = reason
        return result

    if list(sampled_action) != [0, 0, 1]:
        return skip("not_pure_defense_roll_request")
    result["source"] = deepcopy(source)
    now = source.get("source_at")
    if (not _finite(now) or not _finite(sampled_at) or not 0 <= sampled_at-now <= MAX_SOURCE_AGE_S
            or source.get("external_gap") is not False):
        return skip("source_not_fresh_continuous")
    if source.get("mode") != "combat" or not source.get("control_available"):
        return skip("maintenance_or_control_unavailable")
    state = source.get("input") or {}
    if state.get("enabled") is not True or state.get("fault_reason"):
        return skip("input_not_enabled")
    if source.get("primitive_pending") or state.get("pending") != {}:
        return skip("pending_input")
    if state.get("held") != []:
        return skip("held_input")
    slots = source.get("slots") or []
    if len(slots) != 2:
        return skip("missing_pair")
    own, enemy = slots
    if not _reliable_clock(own, now):
        return skip("self_clock_unknown")
    if (any(own.get(k) != IDLE for k in ("animation_internal_id", "animation_a", "animation_b"))
            or any(k in (own.get("read_errors") or {}) for k in ("animation_a", "animation_b"))):
        return skip("self_not_standing_idle")
    if not _reliable_clock(enemy, now):
        return skip("enemy_clock_unknown")
    phase = enemy["animation_elapsed_seconds"]
    result.update(enemy_internal_id=enemy["animation_internal_id"], enemy_phase_seconds=phase)
    # Read the entire table track, not the observation encoder's bounded slots.
    desc = frames.describe(enemy["animation_internal_id"], None)
    if not desc.get("animation_known") or not desc.get("attacks_known"):
        return skip("direct_attack_track_unknown")
    if any(desc.get(k) for k in ("attack_overflow", "attack_windows_truncated", "truncated")):
        return skip("direct_attack_windows_incomplete")
    raw = desc.get("attack_windows")
    if not isinstance(raw, list):
        return skip("direct_attack_windows_incomplete")
    windows = []
    for window in raw:
        if not isinstance(window, dict):
            return skip("direct_attack_windows_incomplete")
        start, end = window.get("start_seconds"), window.get("end_seconds")
        if (str(window.get("kind", "")).casefold() != "attack" or not _finite(start)
                or not _finite(end) or not 0 <= start < end):
            return skip("direct_attack_windows_incomplete")
        if end > phase:
            windows.append(dict(start_seconds=start, end_seconds=end,
                                time_to_start=start-phase, time_to_end=end-phase))
    result.update(attack_windows=windows, full_direct_attack_window_count=len(raw),
                  remaining_direct_attack_window_count=len(windows), table_id=desc.get("table_id"))
    if not windows:
        return skip("no_unfinished_direct_attack_window")
    earliest = min(w["time_to_start"] for w in windows)
    cost = min(MAX_COST, coefficient * max(0., earliest-WAIT_SECONDS))
    result.update(eligible=True, earliest_time_to_start=earliest, cost=cost,
                  reason="wait_preference_cost" if cost else "within_wait_preference_window")
    return result


def validate_proof(proof, *, action, before, coefficient):
    """Reject wrong-edge/altered proofs at the one authoritative reward ledger."""
    if (not isinstance(proof, dict) or proof.get("version") != VERSION
            or proof.get("action_id") != action.action_id
            or proof.get("source_sample_id") != before.sample_id
            or proof.get("source_at") != before.sampled_at
            or proof.get("sampled_at") != action.sampled_at
            or proof.get("sampled_action") != list(action.sampled_action)
            or proof.get("coefficient_per_second") != coefficient
            or proof.get("wait_seconds") != WAIT_SECONDS or proof.get("max_cost") != MAX_COST
            or not isinstance(proof.get("reason"), str)
            or type(proof.get("eligible")) is not bool or not _finite(proof.get("cost"))):
        raise ValueError("frame wait proof does not match action/source/configuration")
    expected = 0.
    if proof["eligible"]:
        earliest = proof.get("earliest_time_to_start")
        if not _finite(earliest) or list(action.sampled_action) != [0, 0, 1]:
            raise ValueError("invalid eligible frame wait proof")
        expected = min(MAX_COST, coefficient*max(0., earliest-WAIT_SECONDS))
    if proof["cost"] != expected:
        raise ValueError("frame wait proof cost does not match formula")
    return deepcopy(proof)
