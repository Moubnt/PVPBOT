"""Two evidence-bound public-10029108 lifecycle hiatus contracts.

This reviewer only decides whether an already recorded missing-clock interval
may remain in the trajectory.  It never reconstructs an internal animation or
phase, reopens a decision mask, or infers attack, damage, or terminal state.
"""
from __future__ import annotations

from collections.abc import Mapping
import math


VERSION = "guardbreak058_public29108_hiatus_v1"
EVIDENCE = "runs/analysis/full_tactics_001/guardbreak058_public29108_hiatus_audit/fixture.json"
EVIDENCE_SHA256 = "1bb5fff96a48b28562e53f5816307b28306417f321fb3d38c102489cb2e83451"
FRAME_MANIFEST = "data/frame_data/1.17/manifest.json"
FRAME_MANIFEST_SHA256 = "f1e51055427c56c24309f0a4b6030787e03783045ca0e91fcadb81154931b044"

BODY_11 = 10020111
BODY_12 = 10020112
BODY_13 = 10020113
PUBLIC_RECOVERY = 10029108
NO_FP_SKILL = 884040006

METHOD_BODY = "body20111_to_body20112_public29108_single_hiatus_phase_unknown"
METHOD_NO_FP = "settled_no_fp_skill006_to_body20111_public20113_two_hiatus_phase_unknown"
MAX_EDGE_S = .075
MAX_BODY_SPAN_S = .151
MAX_NO_FP_SPAN_S = .201
NO_FP_MOVE_OPEN_S = 44 / 30


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _result(accepted, reason=None, method=None, **details):
    return dict(
        version=VERSION,
        accepted=accepted,
        method=method if accepted else None,
        reason=reason,
        evidence=EVIDENCE,
        evidence_sha256=EVIDENCE_SHA256,
        frame_manifest=FRAME_MANIFEST,
        frame_manifest_sha256=FRAME_MANIFEST_SHA256,
        phase_reconstructed=False,
        public_AB_used_as_internal_clock=False,
        missing_row_decision_masks_reopened=False,
        attack_completion_inferred=False,
        terminal_or_hp_completion_inferred=False,
        damage_owner_inferred=False,
        recorded_hp_micro_events_retained=True,
        **details,
    )


def _static_contract(describe, identities):
    try:
        descriptions = {identity: describe(identity) for identity in identities}
    except (KeyError, TypeError, ValueError):
        return False, "static_description_missing"
    if any(not isinstance(desc, Mapping) or desc.get("version") != "1.17"
           or desc.get("animation_known") is not True
           for desc in descriptions.values()):
        return False, "static_description_contract_mismatch"
    names = {
        BODY_11: "a010_020111",
        BODY_12: "a010_020112",
        BODY_13: "a010_020113",
        PUBLIC_RECOVERY: "a010_029108",
        NO_FP_SKILL: "Flame Spear (Lacking FP)",
    }
    if any(descriptions[identity].get("name") != names[identity]
           for identity in identities):
        return False, "static_identity_name_changed"
    for identity in identities - {NO_FP_SKILL}:
        desc = descriptions[identity]
        if (desc.get("attack_windows") or desc.get("bullet_spawn_windows")
                or desc.get("other_event_windows")):
            return False, "static_public_or_body_event_tracks_changed"
    if NO_FP_SKILL in identities:
        desc = descriptions[NO_FP_SKILL]
        attack = [(window.get("start_tae"), window.get("end_tae"))
                  for window in desc.get("attack_windows", ())]
        move = [window.get("regular", {}).get("start_seconds")
                for window in desc.get("cancels", ()) if window.get("kind") == "Move"]
        if (attack != [(7, 12)] or desc.get("bullet_spawn_windows")
                or desc.get("other_event_windows") or len(move) != 1
                or not _finite(move[0]) or abs(move[0] - NO_FP_MOVE_OPEN_S) > 1e-9):
            return False, "no_fp_skill_static_window_contract_changed"
    return True, None


def _has_exact_raw_pair_error(slot, head, companion):
    error = slot.get("animation_clock_pair_error")
    return (isinstance(error, str)
            and f"head={head}, companion={companion}" in error
            and "two-entry pair is unverified" in error)


def review_public29108_clock_scope(record, after, *, describe):
    """Return a finite lifecycle proof while preserving every unknown clock."""
    if not isinstance(record, Mapping) or not isinstance(after, Mapping) or not callable(describe):
        return _result(False, "malformed_record_or_description_provider")
    before, missing = record.get("before"), record.get("missing")
    if not isinstance(before, Mapping) or not isinstance(missing, list) or not missing:
        return _result(False, "requires_prior_and_missing_rows")
    rows = [before, *missing, after]
    if any(not isinstance(row, Mapping) or not isinstance(row.get("slot"), Mapping)
           for row in rows):
        return _result(False, "malformed_scope_observation")
    if record.get("actor") not in ("self", "enemy"):
        return _result(False, "unknown_actor_role")
    slots = [row["slot"] for row in rows]
    if any(row.get("mode") != "combat" or row.get("external_gap") is not False
           or row.get("hp_micro_complete") is not True or slot.get("valid") is not True
           for row, slot in zip(rows, slots)):
        return _result(False, "requires_combat_complete_hp_valid_slots_no_gap")
    actors = [slot.get("local_id") for slot in slots]
    if any(type(actor) is not int for actor in actors) or len(set(actors)) != 1:
        return _result(False, "actor_identity_changed_or_unknown")
    times = [row.get("at") for row in rows]
    sequences = [row.get("sequence") for row in rows]
    if any(not _finite(at) for at in times) or any(type(seq) is not int for seq in sequences):
        return _result(False, "invalid_observation_time_or_sequence")
    if (any(right != left + 1 for left, right in zip(sequences, sequences[1:]))
            or any(not 0 < right - left <= MAX_EDGE_S
                   for left, right in zip(times, times[1:]))):
        return _result(False, "noncontinuous_control_rows")
    if any(not _finite(slot.get("sample_ended"))
           or not -.005 <= row["at"] - slot["sample_ended"] <= MAX_EDGE_S
           for row, slot in zip(rows, slots)):
        return _result(False, "stale_or_invalid_slot")
    if any(not _finite(slot.get("animation_speed"))
           or abs(slot["animation_speed"] - 1.) > 1e-4 for slot in slots):
        return _result(False, "nonunit_or_unknown_animation_speed")
    for index, (row, slot) in enumerate(zip(rows, slots)):
        start, through = row.get("hp_micro_from_at"), row.get("hp_micro_through_at")
        if (not _finite(slot.get("hp")) or slot["hp"] < 0
                or not _finite(slot.get("max_hp")) or slot["max_hp"] <= 0
                or not _finite(start) or not _finite(through) or start > row["at"]
                or through + 1e-6 < row["at"]
                or (index and start > rows[index - 1]["at"] + 1e-6)):
            return _result(False, "incomplete_hp_interval_coverage")
        events = row.get("hp_micro_events")
        if (not isinstance(events, list) or any(not isinstance(event, Mapping)
                or event.get("reliable_interval") is not True for event in events)):
            return _result(False, "unreliable_hp_micro_event")
    for slot in (slots[0], slots[-1]):
        identity = slot.get("animation_internal_id")
        phase, duration = slot.get("animation_elapsed_seconds"), slot.get("animation_duration_seconds")
        if (slot.get("animation_clock_observed") is not True or type(identity) is not int
                or not _finite(phase) or not _finite(duration) or duration <= 0
                or not 0 <= phase <= duration):
            return _result(False, "unreliable_endpoint_internal_clock")
    if any(slot.get("animation_clock_observed") is not False
           or slot.get("animation_internal_id") is not None
           or slot.get("animation_elapsed_seconds") is not None
           or slot.get("animation_duration_seconds") is not None
           for slot in slots[1:-1]):
        return _result(False, "missing_rows_must_keep_unknown_internal_phase")

    endpoint_ids = (slots[0]["animation_internal_id"], slots[-1]["animation_internal_id"])
    public_pairs = [(slot.get("animation_a"), slot.get("animation_b")) for slot in slots]
    span = times[-1] - times[0]
    body_pattern = (len(missing) == 1 and endpoint_ids == (BODY_11, BODY_12)
                    and public_pairs == [(PUBLIC_RECOVERY, PUBLIC_RECOVERY),
                                         (PUBLIC_RECOVERY, PUBLIC_RECOVERY),
                                         (BODY_11, PUBLIC_RECOVERY)]
                    and span <= MAX_BODY_SPAN_S
                    and _has_exact_raw_pair_error(slots[1], BODY_12, PUBLIC_RECOVERY)
                    and all(abs(slot["animation_duration_seconds"] - .8) <= 1e-4
                            for slot in (slots[0], slots[-1])))
    if body_pattern:
        ok, reason = _static_contract(describe, {BODY_11, BODY_12, PUBLIC_RECOVERY})
        if not ok:
            return _result(False, reason)
        return _result(True, method=METHOD_BODY, actor=record["actor"],
                       observation_sequences=sequences, missing_rows=1,
                       total_span_s=span, endpoint_internal_ids=list(endpoint_ids))

    no_fp_pattern = (len(missing) == 2 and endpoint_ids == (NO_FP_SKILL, BODY_11)
                     and public_pairs == [(NO_FP_SKILL, NO_FP_SKILL),
                                          (NO_FP_SKILL, BODY_13),
                                          (NO_FP_SKILL, BODY_13),
                                          (NO_FP_SKILL, BODY_11)]
                     and span <= MAX_NO_FP_SPAN_S
                     and all(_has_exact_raw_pair_error(slot, BODY_13, PUBLIC_RECOVERY)
                             for slot in slots[1:-1])
                     and slots[0]["animation_elapsed_seconds"] + 1e-6 >= NO_FP_MOVE_OPEN_S
                     and abs(slots[0]["animation_duration_seconds"] - 2.5) <= 1e-4
                     and abs(slots[-1]["animation_duration_seconds"] - .8) <= 1e-4)
    if no_fp_pattern:
        ok, reason = _static_contract(describe, {NO_FP_SKILL, BODY_11, BODY_13})
        if not ok:
            return _result(False, reason)
        return _result(True, method=METHOD_NO_FP, actor=record["actor"],
                       observation_sequences=sequences, missing_rows=2,
                       total_span_s=span, required_first_phase_s=NO_FP_MOVE_OPEN_S,
                       endpoint_internal_ids=list(endpoint_ids), emitted_settled_before_gap=True)
    return _result(False, "outside_two_evidence_bound_public29108_patterns",
                   endpoint_internal_ids=list(endpoint_ids), public_pairs=public_pairs,
                   missing_rows=len(missing), total_span_s=span)
