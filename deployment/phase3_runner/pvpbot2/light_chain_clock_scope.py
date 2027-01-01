"""Narrow proof for three reviewed f27 R1 clock holes; no phase reconstruction."""
from __future__ import annotations

import math
from typing import Any, Callable

VERSION = "f27_r1_blend_hurt_residue_or_fourth_r1_forward_roll_scope_v2"
METHOD_BLEND = "f27_r1_public_blend_three_row_phase_unknown"
METHOD_RESIDUE = "f27_r1_same_instance_public_hurt_residue_three_row_phase_unknown"
METHOD_FOURTH_R1_ROLL = "f27_fourth_r1_forward_roll_three_row_phase_unknown"
R1_IDS = frozenset((27032000, 27032010, 27032020))
MAX_MISSING_ROWS = 3
MAX_SPAN_S = .21
MAX_SOURCE_AGE_S = .075
EVIDENCE = "runs/analysis/symmetric_combat_001/light_advance006_scope_fix/evidence.json"
EVIDENCE_SHA256 = "6a886c31d21fdfabebbf3ba4c9037c60127a41ccb10160a21f281870623ca54c"
ACTUAL_RECORDS = "runs/analysis/symmetric_combat_001/light_advance006_scope_fix/actual_records.json"
ACTUAL_RECORDS_SHA256 = "00892aed5e831c3ced645844f66bccf27f0d73c3da3b8b7273bdbdd7ca347eb1"

def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def _slot(item: dict[str, Any]) -> dict[str, Any]:
    return item.get("slot") if isinstance(item.get("slot"), dict) else {}

def _safe_direct_r1(describe: Callable[[int], dict[str, Any]], identity: int) -> bool:
    value = describe(identity)
    return bool(value.get("animation_known") and value.get("attacks_known") and value.get("attack_windows")
                and not value.get("bullet_spawn_windows") and not value.get("other_event_windows"))

def review_light_chain_clock_scope(record: dict[str, Any], after: dict[str, Any], *,
                                   describe: Callable[[int], dict[str, Any]]) -> dict[str, Any]:
    """Accept only the three supplied three-row f27 R1 hiatus shapes.

    This does not fill a missing phase, infer attack completion, or settle HP.
    ``describe`` is injected by the caller, so the module performs no IO.
    """
    before = record.get("before") if isinstance(record, dict) else None
    missing = record.get("missing") if isinstance(record, dict) else None
    if not isinstance(before, dict) or not isinstance(after, dict) or not isinstance(missing, list): return _reject("malformed_record")
    if len(missing) != MAX_MISSING_ROWS: return _reject("requires_exactly_three_missing_rows")
    if not callable(describe): return _reject("missing_frame_description_provider")
    all_rows = [before, *missing, after]; slots = [_slot(item) for item in all_rows]; times = [item.get("at") for item in all_rows]
    if (any(not isinstance(item, dict) or item.get("mode") != "combat" or item.get("external_gap") is True or item.get("hp_micro_complete") is not True for item in all_rows) or any(slot.get("valid") is not True for slot in slots)): return _reject("requires_combat_no_external_gap_complete_hp_and_valid_slots")
    identities = [slot.get("local_id") for slot in slots]
    if any(type(identity) is not int for identity in identities) or len(set(identities)) != 1: return _reject("identity_changed_or_unknown")
    if any(not _finite(value) for value in times) or any(b <= a for a, b in zip(times, times[1:])): return _reject("invalid_or_nonmonotonic_endpoints")
    if times[-1] - times[0] > MAX_SPAN_S: return _reject("hole_span_exceeds_reviewed_bound")
    if any(item.get("sequence") != before.get("sequence") + index for index, item in enumerate(all_rows)): return _reject("noncontiguous_sequence")
    if any(not _finite(slot.get("sample_ended")) or not 0 <= item["at"] - slot["sample_ended"] <= MAX_SOURCE_AGE_S for item, slot in zip(all_rows, slots)): return _reject("stale_or_invalid_slot_endpoint")
    if any(slot.get("animation_speed") != 1.0 for slot in slots): return _reject("nonunit_or_unknown_animation_speed")
    before_id, after_id = slots[0].get("animation_internal_id"), slots[-1].get("animation_internal_id")
    if (slots[0].get("animation_clock_observed") is not True or slots[-1].get("animation_clock_observed") is not True or type(before_id) is not int or type(after_id) is not int): return _reject("unreliable_clock_endpoint")
    if any(slot.get("animation_clock_observed") is not False or slot.get("animation_internal_id") is not None or slot.get("animation_elapsed_seconds") is not None for slot in slots[1:-1]): return _reject("missing_rows_must_remain_unresolved")
    public = [set((slot.get("animation_a"), slot.get("animation_b"))) for slot in slots]
    if any(None in values for values in public): return _reject("unknown_public_animation_channel")
    if before_id == 27032030 and after_id == 27110:
        return _review_fourth_r1_roll(slots, times, describe)
    safe_ids = set().union(*public, {before_id, after_id}) & R1_IDS
    if not safe_ids or any(not _safe_direct_r1(describe, value) for value in safe_ids): return _reject("frame_catalog_has_bullet_residual_or_unknown_r1_track")
    if before_id == 27032010 and after_id == 27032020 and all(values <= {27032010, 27032020} for values in public): return _accept(METHOD_BLEND, before_id, after_id)
    if (before_id == after_id == 27032000 and all(values <= {5002, 27032000} for values in public)
            and 5002 in public[0] and 5002 in public[1] and all(5002 not in values for values in public[2:])
            and public[-1] == {27032000}):
        hurt = describe(5002)
        if not (hurt.get("animation_known") and not hurt.get("bullet_spawn_windows") and not hurt.get("other_event_windows")): return _reject("hurt_residue_has_bullet_or_other_effect")
        return _accept(METHOD_RESIDUE, before_id, after_id)
    return _reject("not_one_of_three_reviewed_f27_r1_shapes")


def _review_fourth_r1_roll(slots, times, describe):
    """The 006 capture's exact R1-4 -> forward-roll public handover only.

    Both IDs already belong to the outer verified finite scope. Roll effects
    remain that scope's responsibility; empty attack windows are not a claim
    that every property of the roll is known. Missing phases stay unknown.
    """
    expected = [(27032030, 27032030)] * 3 + [(27032030, 27110)] * 2
    if [(s.get("animation_a"), s.get("animation_b")) for s in slots] != expected:
        return _reject("fourth_r1_roll_public_handover_not_reviewed")
    if any(s.get("animation_duration_seconds") is not None for s in slots[1:-1]):
        return _reject("fourth_r1_roll_missing_clock_must_remain_unresolved")
    if any(b - a > .075 for a, b in zip(times, times[1:])):
        return _reject("fourth_r1_roll_noncontinuous_control_rows")
    for slot in (slots[0], slots[-1]):
        phase, duration = slot.get("animation_elapsed_seconds"), slot.get("animation_duration_seconds")
        if not (_finite(phase) and _finite(duration) and 0 <= phase < duration):
            return _reject("fourth_r1_roll_unreliable_endpoint_phase")
    if abs(slots[0]["animation_elapsed_seconds"] - 21 / 30) > 1e-4:
        return _reject("fourth_r1_roll_source_outside_reviewed_cancel_boundary")
    if slots[-1]["animation_elapsed_seconds"] > times[-1] - times[0] + 1 / 30:
        return _reject("fourth_r1_roll_endpoint_predates_bounded_handover")
    source, target = describe(27032030), describe(27110)
    if not (_safe_direct_r1(describe, 27032030)
            and source.get("version") == target.get("version") == "1.17"
            and source.get("table_id") == "a027_032030"
            and target.get("table_id") == "a000_027110"
            and target.get("animation_known") and target.get("labels") == ["Dodge"]
            and not target.get("attack_windows") and not target.get("bullet_spawn_windows")
            and not target.get("other_event_windows")):
        return _reject("fourth_r1_roll_catalog_scope_not_reviewed")
    attack_ranges = [(w.get("start_tae"), w.get("end_tae")) for w in source["attack_windows"]]
    dodge_ranges = [(w.get("regular") or {}).get("start_tae") for w in source.get("cancels", [])
                    if w.get("kind") == "Dodge"]
    if attack_ranges != [(12, 15)] or dodge_ranges != [21]:
        return _reject("fourth_r1_roll_static_windows_changed")
    return _accept(METHOD_FOURTH_R1_ROLL, 27032030, 27110)

def _accept(method: str, before_id: int, after_id: int) -> dict[str, Any]:
    return {"version": VERSION, "accepted": True, "method": method, "reason": None, "endpoint_internal_ids": [before_id, after_id], "phase_reconstructed": False, "attack_completion_inferred": False, "terminal_or_hp_completion_inferred": False}

def _reject(reason: str) -> dict[str, Any]:
    return {"version": VERSION, "accepted": False, "method": None, "reason": reason, "phase_reconstructed": False, "attack_completion_inferred": False, "terminal_or_hp_completion_inferred": False}
