"""Finite Guard/locomotion clock-hiatus scope, without phase reconstruction.

Only the currently certified two-hand light-weapon Guard and f10 locomotion
IDs are admitted. No input mapping, action completion, idle, death, damage
owner or missing animation clock can be inferred from this proof.
"""
from __future__ import annotations

from collections.abc import Mapping
import math


VERSION = "finite_f10_guard_nonattacking_clock_hiatus_v1"
METHOD = "public_guard_f10_nonattacking_lifecycle_hiatus_phase_unknown"
EVIDENCE = "runs/analysis/full_tactics_001/guard_clock_hiatus_audit_001.json"
EVIDENCE_SHA256 = "b9c2f3d9519f31dd6aaef63d75b511241832116b9037c4ac98cf24be89bbc4e8"
MAX_MISSING_ROWS = 2
MAX_SPAN_S = .151
MAX_EDGE_S = .075
GUARD_IDS = frozenset((10000100, 10019000, 10019001, 10019002,
                       10019100, 10023100, 10023200))
# Literal finite IDs from the existing current-configuration nonemitting
# certificate. No numeric family/prefix test grants additional permission.
LOCOMOTION_IDS = frozenset((
    10000000,
    10020000, 10020001, 10020002, 10020003,
    10020010, 10020011, 10020012, 10020013,
    10020020, 10020021, 10020022, 10020023,
    10020100, 10020101, 10020102, 10020103,
    10020110, 10020111, 10020112, 10020113,
    10020120, 10020121, 10020122, 10020123,
    10020200, 10020210, 10020220,
    10022100, 10022101, 10022102, 10022103,
    10022200, 10026020, 10026030, 10026250,
))
ALLOWED_IDS = GUARD_IDS | LOCOMOTION_IDS


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _result(accepted, reason=None, **details):
    return dict(version=VERSION, accepted=accepted, method=METHOD if accepted else None,
                reason=reason, evidence=EVIDENCE, evidence_sha256=EVIDENCE_SHA256,
                phase_reconstructed=False, action_completion_inferred=False,
                attack_completion_inferred=False, damage_owner_inferred=False,
                idle_or_death_completion_inferred=False,
                terminal_or_hp_completion_inferred=False,
                missing_row_decision_masks_reopened=False, **details)


def review_guard_clock_scope(record, after, *, describe):
    """Return lifecycle-scope evidence only; ``describe`` performs cached lookup.

    Input is the existing FullPVPBackend._scope_observation representation.
    The caller binds EVIDENCE before device start and retains all ordinary
    missing-clock masks and HP/terminal checks. This function performs no IO.
    """
    if not isinstance(record, Mapping) or not isinstance(after, Mapping) or not callable(describe):
        return _result(False, "malformed_record_or_description_provider")
    before, missing = record.get("before"), record.get("missing")
    if (not isinstance(before, Mapping) or not isinstance(missing, list)
            or not 1 <= len(missing) <= MAX_MISSING_ROWS):
        return _result(False, "requires_one_or_two_missing_rows")
    rows = [before, *missing, after]
    if any(not isinstance(r, Mapping) or not isinstance(r.get("slot"), Mapping) for r in rows):
        return _result(False, "malformed_scope_observation")
    if record.get("actor") not in ("self", "enemy"):
        return _result(False, "unknown_actor_role")
    slots = [r["slot"] for r in rows]
    if any(r.get("mode") != "combat" or r.get("external_gap") is not False
           or r.get("hp_micro_complete") is not True or s.get("valid") is not True
           for r, s in zip(rows, slots)):
        return _result(False, "requires_combat_complete_hp_valid_slots_no_gap")
    identities = [s.get("local_id") for s in slots]
    if any(type(i) is not int or i < 0 for i in identities) or len(set(identities)) != 1:
        return _result(False, "actor_identity_changed_or_unknown")
    times = [r.get("at") for r in rows]
    if any(not _finite(t) for t in times):
        return _result(False, "invalid_observation_time")
    if not 0 < times[-1] - times[0] <= MAX_SPAN_S:
        return _result(False, "total_span_exceeds_reviewed_bound")
    sequences = [r.get("sequence") for r in rows]
    if (any(type(s) is not int for s in sequences)
            or any(b != a + 1 for a, b in zip(sequences, sequences[1:]))
            or any(not 0 < b - a <= MAX_EDGE_S for a, b in zip(times, times[1:]))):
        return _result(False, "noncontinuous_control_rows")
    if any(not _finite(s.get("sample_ended"))
           or not -.005 <= r["at"] - s["sample_ended"] <= MAX_EDGE_S
           for r, s in zip(rows, slots)):
        return _result(False, "stale_or_invalid_slot")
    if any(not _finite(s.get("animation_speed")) or abs(s["animation_speed"] - 1.) > 1e-4
           for s in slots):
        return _result(False, "nonunit_or_unknown_animation_speed")
    for index, (r, s) in enumerate(zip(rows, slots)):
        start, through = r.get("hp_micro_from_at"), r.get("hp_micro_through_at")
        if (not _finite(s.get("hp")) or s["hp"] < 0
                or not _finite(s.get("max_hp")) or s["max_hp"] <= 0
                or not _finite(start) or not _finite(through) or start > r["at"]
                or through + 1e-6 < r["at"]
                or (index and start > rows[index - 1]["at"] + 1e-6)):
            return _result(False, "incomplete_hp_interval_coverage")
        events = r.get("hp_micro_events")
        if (not isinstance(events, list) or any(not isinstance(e, Mapping)
                or e.get("reliable_interval") is not True for e in events)):
            return _result(False, "unreliable_hp_micro_event")
    for s in (slots[0], slots[-1]):
        identity, phase, duration = (s.get("animation_internal_id"),
            s.get("animation_elapsed_seconds"), s.get("animation_duration_seconds"))
        if (s.get("animation_clock_observed") is not True or type(identity) is not int
                or not _finite(phase) or not _finite(duration) or not 0 <= phase <= duration
                or duration <= 0):
            return _result(False, "unreliable_endpoint_internal_clock")
    if any(s.get("animation_clock_observed") is not False
           or s.get("animation_internal_id") is not None
           or s.get("animation_elapsed_seconds") is not None
           or s.get("animation_duration_seconds") is not None for s in slots[1:-1]):
        return _result(False, "missing_rows_must_keep_unknown_internal_phase")
    public_ids = [s.get(k) for s in slots for k in ("animation_a", "animation_b")]
    used_ids = [*public_ids, slots[0]["animation_internal_id"], slots[-1]["animation_internal_id"]]
    guard_roll = (len(missing)==1 and times[-1]-times[0] <= .101
        and (slots[0]['animation_internal_id'],slots[-1]['animation_internal_id'])==(10020111,27111)
        and [(s.get('animation_a'),s.get('animation_b')) for s in slots]
            ==[(10019001,10020111),(10029108,10020111),(27111,10020111)]
        and slots[-1]['animation_elapsed_seconds'] <= times[-1]-times[0]+1/30
        and all(s['hp']==slots[0]['hp'] and s['hp']>0 for s in slots)
        and all(not r['hp_micro_events'] for r in rows))
    if not guard_roll and any(type(i) is not int or i not in ALLOWED_IDS for i in used_ids):
        return _result(False, "identity_outside_finite_guard_locomotion_scope")
    if not guard_roll and not any(s.get(k) in GUARD_IDS for s in slots[1:-1] for k in ("animation_a", "animation_b")):
        return _result(False, "missing_rows_have_no_reviewed_guard_identity")
    for identity in set(used_ids):
        try:
            desc = describe(identity)
        except (KeyError, ValueError, TypeError):
            return _result(False, "missing_static_nonattacking_description")
        if (not isinstance(desc, Mapping) or desc.get("animation_known") is not True
                or desc.get("version") != "1.17"
                or any(not isinstance(desc.get(key), list) or desc[key]
                       for key in ("attack_windows", "bullet_spawn_windows", "other_event_windows"))
                or not isinstance(desc.get("labels"), list)
                or {"Attack", "HasBullet"}.intersection(desc["labels"])):
            return _result(False, "static_attack_bullet_or_other_event_not_absent")
    result = _result(True, missing_rows=len(missing), total_span_s=times[-1] - times[0],
                   observation_sequences=sequences, actor=record["actor"],
                   observed_identities=sorted(set(used_ids)),
                    endpoint_internal_ids=[slots[0]["animation_internal_id"], slots[-1]["animation_internal_id"]])
    if guard_roll:
        from .terminal_death_scope import COVERAGE151_EVIDENCE,COVERAGE151_SHA256
        result.update(version='coverage151_guard_roll_and_zero_snapshot_v1',
            method='guard_walk_to_backward_roll_public29108_single_hiatus_phase_unknown',
            evidence=COVERAGE151_EVIDENCE,evidence_sha256=COVERAGE151_SHA256)
    return result
