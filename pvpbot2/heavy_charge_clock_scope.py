"""Finite f27 first-heavy charge/release lifecycle scope; no repaired clocks."""
from __future__ import annotations

from collections.abc import Mapping
import math


VERSION = "f27_first_heavy_pre_attack_charge_release_hiatus_v1"
METHOD = "public_f27_first_heavy_charge_release_pre_attack_hiatus_phase_unknown"
SOURCE_ID, RELEASE_ID = 27032500, 27032505
MAX_MISSING_ROWS, MAX_SPAN_S, MAX_EDGE_S = 3, .205, .075
PHASE_MARGIN_S = 1 / 30  # A full TAE tick, without reconstructing any phase.
EVIDENCE = "runs/analysis/full_tactics_001/heavy_clock_gap_001/lifecycle_scope_proof.json"
EVIDENCE_SHA256 = "c0b5cabce2b4c66acb90edfada79314d46ab8c0a36a7bd9fbaeab82d401d0237"
STATIC_ATTACK_WINDOWS = {SOURCE_ID: ((32, 36),), RELEASE_ID: ((9, 12),)}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _result(accepted, reason=None, **details):
    return dict(version=VERSION, accepted=accepted, method=METHOD if accepted else None,
        reason=reason, evidence=EVIDENCE, evidence_sha256=EVIDENCE_SHA256,
        phase_reconstructed=False, attack_completion_inferred=False,
        action_completion_inferred=False, damage_owner_inferred=False,
        terminal_or_hp_completion_inferred=False, idle_or_death_completion_inferred=False,
        damage_or_safety_predicted=False, missing_row_decision_masks_reopened=False, **details)


def review_heavy_charge_clock_scope(record, after, *, describe):
    """Scope only this exact finite charge -> release pair before its Attack.

    The caller binds the existing current-mod direct-melee certificate and this
    report before device start. ``describe`` is a cached static table lookup.
    No row, HP reward, action request or missing phase is modified here.
    """
    if not isinstance(record, Mapping) or not isinstance(after, Mapping) or not callable(describe):
        return _result(False, "malformed_record_or_description_provider")
    before, missing = record.get("before"), record.get("missing")
    if (not isinstance(before, Mapping) or not isinstance(missing, list)
            or not 1 <= len(missing) <= MAX_MISSING_ROWS):
        return _result(False, "requires_one_to_three_missing_rows")
    rows = [before, *missing, after]
    if any(not isinstance(r, Mapping) or not isinstance(r.get("slot"), Mapping) for r in rows):
        return _result(False, "malformed_scope_observation")
    slots = [r["slot"] for r in rows]
    if record.get("actor") not in ("self", "enemy"):
        return _result(False, "unknown_actor_role")
    if any(r.get("mode") != "combat" or r.get("external_gap") is not False
           or r.get("hp_micro_complete") is not True or s.get("valid") is not True
           for r, s in zip(rows, slots)):
        return _result(False, "requires_valid_combat_complete_hp_and_no_gap")
    actor_ids = [s.get("local_id") for s in slots]
    if any(type(i) is not int or i < 0 for i in actor_ids) or len(set(actor_ids)) != 1:
        return _result(False, "actor_changed_or_unknown")
    times, sequences = [r.get("at") for r in rows], [r.get("sequence") for r in rows]
    if (any(not _finite(t) for t in times) or any(type(i) is not int for i in sequences)
            or any(b != a + 1 for a, b in zip(sequences, sequences[1:]))
            or any(not 0 < b - a <= MAX_EDGE_S for a, b in zip(times, times[1:]))):
        return _result(False, "noncontinuous_control_rows")
    span = times[-1] - times[0]
    if not 0 < span <= MAX_SPAN_S:
        return _result(False, "hiatus_exceeds_total_span_bound")
    for index, (r, s) in enumerate(zip(rows, slots)):
        stamp, speed = s.get("sample_ended"), s.get("animation_speed")
        if (not _finite(stamp) or not -.005 <= r["at"] - stamp <= MAX_EDGE_S
                or not _finite(speed) or abs(speed - 1.) > 1e-4):
            return _result(False, "stale_or_nonunit_clock_source")
        start, through = r.get("hp_micro_from_at"), r.get("hp_micro_through_at")
        if (not _finite(start) or not _finite(through) or start > r["at"]
                or through + 1e-6 < r["at"] or (index and start > times[index - 1] + 1e-6)
                or not _finite(s.get("hp")) or s["hp"] < 0
                or not _finite(s.get("max_hp")) or s["max_hp"] <= 0):
            return _result(False, "incomplete_hp_interval_coverage")
        events = r.get("hp_micro_events")
        if (not isinstance(events, list) or any(not isinstance(e, Mapping)
                or e.get("reliable_interval") is not True for e in events)):
            return _result(False, "unreliable_hp_micro_event")
    for expected, slot in ((SOURCE_ID, slots[0]), (RELEASE_ID, slots[-1])):
        phase, duration = slot.get("animation_elapsed_seconds"), slot.get("animation_duration_seconds")
        if (slot.get("animation_clock_observed") is not True
                or slot.get("animation_internal_id") != expected
                or not _finite(phase) or not _finite(duration) or not 0 <= phase < duration):
            return _result(False, "requires_reliable_exact_charge_release_endpoints")
    if any(s.get("animation_clock_observed") is not False
           or s.get("animation_internal_id") is not None
           or s.get("animation_elapsed_seconds") is not None
           or s.get("animation_duration_seconds") is not None for s in slots[1:-1]):
        return _result(False, "missing_internal_clocks_must_remain_unknown")
    if any(slots[0].get(key) != SOURCE_ID for key in ("animation_a", "animation_b")):
        return _result(False, "source_public_channels_not_charge")
    public = [s.get(key) for s in slots[1:] for key in ("animation_a", "animation_b")]
    if (any(type(i) is not int or i not in (SOURCE_ID, RELEASE_ID) for i in public)
            or RELEASE_ID not in (slots[-1].get("animation_a"), slots[-1].get("animation_b"))):
        return _result(False, "public_identity_outside_exact_charge_release_pair")
    attack_starts = {}
    for identity, expected in STATIC_ATTACK_WINDOWS.items():
        try:
            desc = describe(identity)
        except (KeyError, TypeError, ValueError):
            return _result(False, "static_description_missing")
        if (not isinstance(desc, Mapping) or desc.get("version") != "1.17"
                or desc.get("table_id") != f"a027_{identity % 1000000:06d}"
                or desc.get("animation_known") is not True or desc.get("attacks_known") is not True
                or not isinstance(desc.get("labels"), list) or "Attack" not in desc["labels"]
                or any(not isinstance(desc.get(k), list) or desc[k]
                       for k in ("bullet_spawn_windows", "other_event_windows"))):
            return _result(False, "static_direct_melee_scope_changed_or_emitting")
        windows = desc.get("attack_windows")
        if (not isinstance(windows, list) or len(windows) != len(expected)
                or any(not isinstance(w, Mapping) or w.get("kind") != "Attack"
                       or (w.get("start_tae"), w.get("end_tae")) != pair
                       or not _finite(w.get("start_seconds")) or not _finite(w.get("end_seconds"))
                       or abs(w["start_seconds"] - pair[0] / 30) > 1e-9
                       or abs(w["end_seconds"] - pair[1] / 30) > 1e-9
                       for w, pair in zip(windows, expected))):
            return _result(False, "certified_attack_windows_changed")
        attack_starts[identity] = min(w["start_seconds"] for w in windows)
    # Each slot may precede the grouped row's timestamp. Include that measured
    # source age; freshness alone must not silently discard up to 75 ms.
    clock_support_span = times[-1] - slots[0]["sample_ended"]
    source_upper = slots[0]["animation_elapsed_seconds"] + clock_support_span + PHASE_MARGIN_S
    earliest_release_upper = clock_support_span + PHASE_MARGIN_S
    release_phase = slots[-1]["animation_elapsed_seconds"]
    release_observation_upper = release_phase + max(0., times[-1] - slots[-1]["sample_ended"]) + PHASE_MARGIN_S
    if (source_upper >= attack_starts[SOURCE_ID]
            or earliest_release_upper >= attack_starts[RELEASE_ID]
            or release_observation_upper >= attack_starts[RELEASE_ID]
            or release_phase > earliest_release_upper):
        return _result(False, "pre_attack_envelope_not_proven")
    return _result(True, actor=record["actor"], missing_rows=len(missing), total_span_s=span,
        observation_sequences=sequences, endpoint_internal_ids=[SOURCE_ID, RELEASE_ID],
        source_phase_upper_bound_s=source_upper, release_phase_upper_bound_s=earliest_release_upper,
        source_clock_support_span_s=clock_support_span,
        source_first_attack_s=attack_starts[SOURCE_ID], release_first_attack_s=attack_starts[RELEASE_ID],
        phase_margin_s=PHASE_MARGIN_S, boundary_scope_only=True)
