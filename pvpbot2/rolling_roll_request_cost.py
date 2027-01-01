"""Opt-in cost for requesting Roll while an observed self Roll is still playing.

This is source-snapshot reward bookkeeping only.  It neither changes an action
mask nor claims that an input was accepted or buffered by the game.
"""
from copy import deepcopy
import math
from numbers import Real


VERSION = "rolling_roll_request_cost_v3"
MAX_COST = .05
MAX_SOURCE_AGE_S = .075
DEFAULT_SCOPE = "any_rolling"
ENDED_CURRENT_ATTACK_WINDOWS_SCOPE = "ended_current_attack_windows"
CURRENT_IFRAME_COVERS_ATTACK_SCOPE = "current_iframe_covers_attack"
SCOPES = frozenset((DEFAULT_SCOPE, ENDED_CURRENT_ATTACK_WINDOWS_SCOPE,
                   CURRENT_IFRAME_COVERS_ATTACK_SCOPE))
IFRAME_COVERAGE_MARGIN_S = 1 / 30
# The common 1.17 table family recorded in defense_semantic_policy.py.  Keep
# the provenance in every proof so a later frame-data change cannot be silent.
ROLL_FAMILY_SOURCE = {
    "file": "data/frame_data/1.17/animations.json",
    "sha256": "02d6fe03f9530989db61b585197c009aa492d4c53685a2898b7fca89850111b6",
    "catalog_sha256": "9b9fb9cfe69a639518a23796405cefe6202eaeac32d239eefd68f982f856c638",
    "table_animation_ids": [27110, 27111, 27112, 27113],
}
ROLL_FAMILY_IDS = frozenset(ROLL_FAMILY_SOURCE["table_animation_ids"])
_SLOT_FIELDS = ("valid", "sample_ended", "animation_clock_observed", "animation_internal_id",
                "animation_elapsed_seconds", "animation_duration_seconds", "animation_speed",
                "animation_clock_status", "animation_a", "animation_b", "read_errors")


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def validate_coefficient(value):
    if not _finite(value) or not 0 <= value <= MAX_COST:
        raise ValueError("rolling_roll_request_cost must be finite and in [0,.05]")
    return float(value)


def validate_scope_name(scope):
    if scope not in SCOPES:
        raise ValueError("rolling_roll_request_cost_scope must be any_rolling, ended_current_attack_windows, or current_iframe_covers_attack")
    return scope


def validate_scope(value, *, stage, control_profile, reward_objective, scope=DEFAULT_SCOPE):
    value = validate_coefficient(value)
    scope = validate_scope_name(scope)
    if (value or scope != DEFAULT_SCOPE) and (stage != "D_pvp" or control_profile != "roll_defense"
                  or reward_objective != "profile_default"):
        raise ValueError("rolling_roll_request_cost requires D_pvp roll_defense profile_default")
    return value


def configuration(coefficient, *, scope=DEFAULT_SCOPE):
    return dict(version=VERSION, coefficient=validate_coefficient(coefficient),
                scope=validate_scope_name(scope), enabled=bool(coefficient),
                source="exact_current_s_t_self_internal_clock",
                roll_family_source=deepcopy(ROLL_FAMILY_SOURCE),
                interpretation="additional_request_cost_not_input_acceptance_buffer_or_enemy_chain_label",
                ended_current_attack_windows_interpretation=(
                    "only_current_source_enemy_internal_Attack_table_windows_are_ended;_not_a_general_safety_claim"),
                current_iframe_covers_attack_interpretation=(
                    "only_current_source_mandatory_self_iframe_covers_remaining_current_enemy_internal_Attack_windows_with_1_30s_margin;_not_a_safety_or_hit_label"),
                changes_action_mask=False, max_cost=MAX_COST)


def capture_source(row, *, sample_id, control_available):
    """Copy only the source row that produced this policy sample."""
    return dict(source_sample_id=sample_id, source_at=row.get("read_ended"), mode=row.get("mode"),
                external_gap=row.get("external_gap"), control_available=bool(control_available),
                input=deepcopy(row.get("input")),
                slots=[deepcopy({key: slot.get(key) for key in _SLOT_FIELDS})
                       for slot in (row.get("slots") or [])])


def _reliable_self_clock(slot, now):
    phase, duration, stamp = (slot.get(key) for key in
                              ("animation_elapsed_seconds", "animation_duration_seconds", "sample_ended"))
    errors = slot.get("read_errors") or {}
    return (slot.get("valid") is True and slot.get("animation_clock_observed") is True
            and type(slot.get("animation_internal_id")) is int
            and slot["animation_internal_id"] in ROLL_FAMILY_IDS
            and slot.get("animation_clock_status") in (None, "observed")
            and not any(key in errors for key in ("animation_clock", "animation_internal_id"))
            and _finite(phase) and _finite(duration) and 0 <= phase < duration
            and _finite(stamp) and _finite(now) and 0 <= now - stamp <= MAX_SOURCE_AGE_S
            and _finite(slot.get("animation_speed")) and slot.get("animation_speed") == 1.)


def _reliable_enemy_clock(slot, now):
    phase, duration, stamp = (slot.get(key) for key in
                              ("animation_elapsed_seconds", "animation_duration_seconds", "sample_ended"))
    errors = slot.get("read_errors") or {}
    return (slot.get("valid") is True and slot.get("animation_clock_observed") is True
            and type(slot.get("animation_internal_id")) is int
            and slot["animation_internal_id"] >= 0
            and slot.get("animation_clock_status") in (None, "observed")
            and not any(key in errors for key in ("animation_clock", "animation_internal_id"))
            and _finite(phase) and _finite(duration) and 0 <= phase < duration
            and _finite(stamp) and _finite(now) and 0 <= now - stamp <= MAX_SOURCE_AGE_S
            and _finite(slot.get("animation_speed")) and slot.get("animation_speed") == 1.)


def _complete_attack_windows(frames, enemy, now, result):
    """Return complete static Attack windows or an explicit source-only skip reason."""
    if not _reliable_enemy_clock(enemy, now):
        return None, "enemy_clock_unknown_or_unreliable"
    phase = enemy["animation_elapsed_seconds"]
    result.update(enemy_clock_reliable=True, enemy_internal_id=enemy["animation_internal_id"],
                  enemy_phase_seconds=phase)
    if frames is None or not hasattr(frames, "describe"):
        return None, "enemy_frame_data_unavailable"
    desc = frames.describe(enemy["animation_internal_id"], None)
    result.update(frame_data_version=getattr(frames, "version", None),
                  frame_catalog_sha256=(getattr(frames, "manifest", {}).get("catalog") or {}).get("sha256"),
                  enemy_table_id=desc.get("table_id"))
    if not desc.get("animation_known") or not desc.get("attacks_known"):
        return None, "enemy_attack_track_unknown"
    if any(desc.get(key) for key in ("attack_overflow", "attack_windows_truncated", "truncated")):
        return None, "enemy_attack_windows_incomplete"
    raw = desc.get("attack_windows")
    if not isinstance(raw, list):
        return None, "enemy_attack_windows_incomplete"
    windows = []
    for window in raw:
        if not isinstance(window, dict):
            return None, "enemy_attack_windows_incomplete"
        start, end = window.get("start_seconds"), window.get("end_seconds")
        if (str(window.get("kind", "")).casefold() != "attack" or not _finite(start)
                or not _finite(end) or not 0 <= start < end):
            return None, "enemy_attack_windows_incomplete"
        windows.append(dict(start_seconds=start, end_seconds=end))
    result["full_attack_windows"] = windows
    result["attack_windows_complete"] = True
    if not windows:
        return None, "enemy_attack_windows_empty"
    return windows, None


def _current_iframe_covers_remaining_attack_windows(frames, own, enemy, source_at, result):
    """Use each local slot timestamp to compare source-only windows on one clock."""
    if frames is None or not hasattr(frames, "describe"):
        return "self_iframe_frame_data_unavailable"
    own_desc = frames.describe(own["animation_internal_id"], None)
    result.update(self_iframes_known=bool(own_desc.get("iframes_known")),
                  self_iframe_table_id=own_desc.get("table_id"),
                  self_frame_data_version=getattr(frames, "version", None))
    if not own_desc.get("animation_known") or not own_desc.get("iframes_known"):
        return "self_iframe_track_unknown"
    if any(own_desc.get(key) for key in ("iframe_overflow", "iframe_windows_truncated", "truncated")):
        return "self_iframe_windows_incomplete"
    raw_iframes = own_desc.get("iframes")
    if not isinstance(raw_iframes, list):
        return "self_iframe_windows_incomplete"
    all_iframes = []
    for window in raw_iframes:
        if not isinstance(window, dict):
            return "self_iframe_windows_incomplete"
        start, end = window.get("start_seconds"), window.get("end_seconds")
        optional = window.get("optional")
        if not _finite(start) or not _finite(end) or not 0 <= start < end or type(optional) is not bool:
            return "self_iframe_windows_incomplete"
        all_iframes.append(dict(start_seconds=start, end_seconds=end, optional=optional))
    result["full_self_iframes"] = all_iframes
    result["self_iframe_windows_complete"] = True
    own_stamp = own["sample_ended"]
    enemy_stamp = enemy["sample_ended"]
    own_phase = own["animation_elapsed_seconds"]
    enemy_phase = enemy["animation_elapsed_seconds"]
    result.update(self_phase_seconds=own_phase, self_sample_ended=own_stamp,
                  enemy_sample_ended=enemy_stamp, source_clock_reference_at=source_at,
                  iframe_coverage_margin_seconds=IFRAME_COVERAGE_MARGIN_S)
    current = []
    for window in all_iframes:
        start_at = own_stamp + window["start_seconds"] - own_phase
        end_at = own_stamp + window["end_seconds"] - own_phase
        if start_at <= source_at < end_at:
            current.append({**window, "start_at": start_at, "end_at": end_at})
    result["self_current_iframes"] = current
    mandatory = [window for window in current if not window["optional"]]
    if not mandatory:
        return "self_current_iframe_optional_only" if current else "self_current_mandatory_iframe_not_active"
    remaining = []
    for window in result["full_attack_windows"]:
        start_at = enemy_stamp + window["start_seconds"] - enemy_phase
        end_at = enemy_stamp + window["end_seconds"] - enemy_phase
        if end_at > source_at:
            remaining.append({**window, "remaining_start_at": max(start_at, source_at),
                              "end_at": end_at})
    result["remaining_attack_windows_at_source"] = remaining
    if not remaining:
        return "no_remaining_enemy_attack_window_at_source"
    for iframe in mandatory:
        if all(iframe["start_at"] + IFRAME_COVERAGE_MARGIN_S < window["remaining_start_at"]
               and iframe["end_at"] - IFRAME_COVERAGE_MARGIN_S > window["end_at"]
               for window in remaining):
            result["covering_current_mandatory_iframe"] = iframe
            return None
    return "self_current_iframe_does_not_cover_all_remaining_enemy_attack_windows"


def preference_proof(source, *, action_id, from_sample_id, sampled_at, sampled_action, coefficient,
                     scope=DEFAULT_SCOPE, frames=None):
    """Build one auditable decision from s_t, never from the following row."""
    coefficient = validate_coefficient(coefficient)
    scope = validate_scope_name(scope)
    result = dict(version=VERSION, action_id=action_id, source_sample_id=from_sample_id,
                  source_at=None, sampled_at=sampled_at, sampled_action=list(sampled_action),
                  coefficient=coefficient, eligible=False, reason="disabled", cost=0.,
                  scope=scope, roll_family_source=deepcopy(ROLL_FAMILY_SOURCE),
                  enemy_clock_reliable=False, enemy_internal_id=None, enemy_phase_seconds=None,
                  full_attack_windows=[], attack_windows_complete=False,
                  self_iframes_known=False, self_iframe_windows_complete=False,
                  full_self_iframes=[], self_current_iframes=[],
                  iframe_coverage_margin_seconds=IFRAME_COVERAGE_MARGIN_S,
                  frame_data_version=getattr(frames, "version", None),
                  frame_catalog_sha256=(getattr(frames, "manifest", {}).get("catalog") or {}).get("sha256"))
    if not coefficient:
        return result
    if not isinstance(source, dict) or source.get("source_sample_id") != from_sample_id:
        raise ValueError("rolling Roll source does not match current policy sample")
    # Every enabled decision, including a normal None or an ineligible skip,
    # retains its exact source so the ledger can recompute it rather than trust
    # a zero-cost label supplied by a caller.
    result.update(source_at=source.get("source_at"), source=deepcopy(source))

    def skip(reason):
        result["reason"] = reason
        return result

    if list(sampled_action) != [0, 0, 1]:
        return skip("not_roll_request")
    now = source.get("source_at")
    if (not _finite(now) or not _finite(sampled_at) or not 0 <= sampled_at - now <= MAX_SOURCE_AGE_S
            or source.get("external_gap") is not False):
        return skip("source_not_fresh_continuous")
    if source.get("mode") != "combat" or not source.get("control_available"):
        return skip("maintenance_or_control_unavailable")
    state = source.get("input") or {}
    if state.get("enabled") is not True or state.get("fault_reason"):
        return skip("input_not_enabled")
    slots = source.get("slots") or []
    if len(slots) != 2:
        return skip("missing_pair")
    own, enemy = slots
    if not _reliable_self_clock(own, now):
        return skip("self_roll_clock_unknown_or_ended")
    # A/B can lag or disagree with the observed internal playback clock.  The
    # clock is the only truth used here; record the channels for audit only.
    result.update(source=deepcopy(source), self_internal_id=own["animation_internal_id"],
                  self_elapsed_seconds=own["animation_elapsed_seconds"],
                  self_duration_seconds=own["animation_duration_seconds"],
                  self_animation_a=own.get("animation_a"), self_animation_b=own.get("animation_b"),
                  a_b_used_for_membership=False)
    if scope in (ENDED_CURRENT_ATTACK_WINDOWS_SCOPE, CURRENT_IFRAME_COVERS_ATTACK_SCOPE):
        windows, reason = _complete_attack_windows(frames, enemy, now, result)
        if reason:
            return skip(reason)
        if all(window["end_seconds"] < enemy["animation_elapsed_seconds"] for window in windows):
            result["ended_current_internal_attack_windows"] = True
            result["reason"] = "self_roll_still_playing_after_current_internal_attack_windows"
        elif scope == ENDED_CURRENT_ATTACK_WINDOWS_SCOPE:
            return skip("current_or_future_enemy_attack_window")
        else:
            reason = _current_iframe_covers_remaining_attack_windows(frames, own, enemy, now, result)
            if reason:
                return skip(reason)
            result["current_mandatory_iframe_covers_remaining_attack_windows"] = True
            result["reason"] = "self_roll_still_playing_current_iframe_covers_remaining_enemy_attack_windows"
    else:
        result["reason"] = "self_roll_still_playing"
    result.update(eligible=True, cost=coefficient)
    return result


def cancelled(proof):
    """Preserve source audit while removing a cost for an unexecuted sample."""
    result = deepcopy(proof)
    result.update(eligible=False, cost=0., reason="sampled_request_cancelled_by_notice")
    return result


def validate_proof(proof, *, action, before, coefficient, scope=DEFAULT_SCOPE, frames=None,
                   cancelled_by_notice=False):
    if (not isinstance(proof, dict) or proof.get("version") != VERSION
            or proof.get("action_id") != action.action_id
            or proof.get("source_sample_id") != before.sample_id
            or proof.get("source_at") != before.sampled_at
            or proof.get("sampled_at") != action.sampled_at
            or proof.get("sampled_action") != list(action.sampled_action)
            or proof.get("coefficient") != coefficient or proof.get("scope") != validate_scope_name(scope)
            or proof.get("roll_family_source") != ROLL_FAMILY_SOURCE
            or type(proof.get("eligible")) is not bool or not _finite(proof.get("cost"))):
        raise ValueError("rolling Roll proof does not match action/source/configuration")
    if type(cancelled_by_notice) is not bool:
        raise ValueError("rolling Roll cancellation evidence must be boolean")
    expected = preference_proof(proof.get("source"), action_id=action.action_id,
        from_sample_id=before.sample_id, sampled_at=action.sampled_at,
        sampled_action=action.sampled_action, coefficient=coefficient, scope=scope, frames=frames)
    if cancelled_by_notice:
        expected = cancelled(expected)
    if proof != expected:
        raise ValueError("rolling Roll proof does not match source observation")
    return deepcopy(proof)
