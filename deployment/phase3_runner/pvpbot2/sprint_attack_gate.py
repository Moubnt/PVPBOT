"""W-only attacks during observed running and reviewed sprint-start intent.

Current running animation and current locomotion with Space already held are
different evidence. Same-decision Sprint Hold is checked only after sampling
direction/sprint, inside the joint distribution; no action is rewritten.
"""
from __future__ import annotations

import math
import struct
from numbers import Integral
from typing import Any

from .animation_categories import reliable_animation_channels
from .attack_facing_gate import (VERSION as FACING_VERSION, FORWARD_DIRECTION_VERSION,
    LANDING_DIRECTION_VERSION, LANDING_SCOPE_VERSIONS, INTRINSIC_LANDRUN_VERSION, INTRINSIC_LANDRUN_IDS,
    INTRINSIC_RUN_SCOPE_VERSIONS, GUARD_ORIGIN_VERSION,
    FORWARD_RULE_VERSIONS, LANDING_SPRINT_ENTRY_IDS,
    RULE_VERSIONS, JUMP_SOURCE_IDS, jump_sources, capture_facing)


VERSION = "w-only-sprint-intent-with-reviewed-standing-neutral-gate-v4"
FULL_TACTIC_VERSION = "stance-and-move-sprint-intent-actual-run-w100ms-v6"
# Fixed GPU002 request evidence: 11 Space-held neutral Light requests and one
# directionless new Hold all confirmed the ordinary standing R1 (27032000).
# This exception is not extended to f02 or other idle/movement identities.
REVIEWED_STANDING_NEUTRAL_ID = 10000000
# These are reviewed running-body observations, not an ID-suffix classifier.
# 10020210 is the current f10 body.  2020210 is the reviewed f02 counterpart
# recorded in CloseMixedHandsMobileConfig.allowed_run_animation_ids.
REVIEWED_RUNNING_ANIMATION_IDS = frozenset((10020210, 2020210))
RUN_ID_ORIGIN = {
    10020210: "reviewed_current_f10_running_body; frozen_opponents lifecycle admission",
    2020210: "reviewed_f02_running_body; CloseMixedHandsMobileConfig.allowed_run_animation_ids",
}
SAFE_RUNNING_DIRECTIONS = {1: ("w",)}
#020 source2481: reliable26020 + S/Space/HeavyHold produced runningR2
#27032210 after40ms. The table names26020 Unidentified; admit only this
#observed sprint-attack transition, not an animation family or guessed label.
#Shared below with the policy's exact-token layout; no observation resizing.
REVIEWED_SPRINT_ATTACK_TRANSITION_IDS = frozenset((10026020,))
SPRINT_ATTACK_TRANSITION_ORIGIN = {
    "evidence": "runs/analysis/full_tactics_001/running_heavy_direction020_audit/audit_001.json",
    "sha256": "7410847c1662d0fcf1f9d3c69dcc50374d5b564e721933e89b9700e9930906dc",
    "observed_child": 27032210,
    "Light_uses_shared_conservative_running_attack_risk_not_verified_Light_mapping": True,
}
# Finite ground walk/start/stop bodies already reviewed in the current-mod
# f10/f02 movement scope. Do not reuse MOVEMENT_IDS wholesale: that includes
# crouch, stumble, backstep and unrelated lifecycle endpoints. These IDs are
# evidence of locomotion only, never proof that a running body has appeared.
REVIEWED_SPRINT_LOCOMOTION_IDS = frozenset((
    10000000, 2000000,
    10020000, 10020001, 10020002, 10020003,
    10020010, 10020011, 10020012, 10020013,
    10020020, 10020021, 10020022, 10020023,
    10020100, 10020101, 10020102, 10020103,
    10020110, 10020111, 10020112, 10020113,
    10020120, 10020121, 10020122, 10020123,
    10020200, 10020210, 10020220,
    2020000, 2020001, 2020002, 2020003,
    2020010, 2020011, 2020012, 2020013,
    2020020, 2020021, 2020022, 2020023,
    2020100, 2020101, 2020102, 2020103,
    2020110, 2020111, 2020112, 2020113,
    2020120, 2020121, 2020122, 2020123,
    2020200, 2020210, 2020220,
)) | REVIEWED_SPRINT_ATTACK_TRANSITION_IDS
LOCOMOTION_ID_ORIGIN = {
    "kind": "finite_reviewed_f10_f02_ground_locomotion_and_standing_ids",
    "evidence": "runs/analysis/mixed_hands_001/fixed_scope_mixed_hands_f12_v25_left_thrust_r1_chain_clock_hiatus.json",
    "sha256": "c95a106aad2fcd10a5d838ca8542f09b1288119705143f8323c37575bb2ecedb",
    "running_body_proof": False,
    "excludes_attack_hurt_roll_crouch_backstep_and_stumble_ids": True,
}
# These exact current f10 crouch ground/start/stop entries have a static
# nonemitting review but no Move track. 030 actually entered running R2 from
# 10320111 with S/Space and WA/Space. Unknown Move therefore cannot certify
# a standing attack. Treat the finite same-stance group as conservative risk,
# not as a RUN observation or a verified successor mapping for every entry.
# 10322200 and crouch enter/exit 1039... have Move tracks: their earlier
# RightAttack windows remain governed by the existing per-phase rule.
REVIEWED_CROUCH_SPRINT_ENTRY_IDS = frozenset((
    10320000, 10320001, 10320002, 10320003,
    10320010, 10320011, 10320012, 10320013,
    10320020, 10320021, 10320022, 10320023,
    10320030, 10320031, 10320032, 10320033,
    10320100, 10320101, 10320102, 10320103,
    10320110, 10320111, 10320112, 10320113,
    10320120, 10320121, 10320122, 10320123,
    10320130, 10320131, 10320132, 10320133,
    10320200, 10320210, 10320220, 10320230,
    10322100, 10322101, 10322102, 10322103, 10326020, 10326030,
))
CROUCH_SPRINT_ENTRY_ORIGIN = {
    "evidence": "runs/analysis/full_tactics_001/crouch_sprint_gate030_001/scope_evidence.json",
    "sha256": "c7afd4d4856d0ae138a88381f0efc55aeff0a4316280f8417eac10550c905760",
    "classification": "finite_current_stance_ground_sprint_entry_risk_Move_unknown",
    "verified_attack_mapping_source_ids": [10320111],
    "other_members_are_conservative_risk_not_verified_attack_mappings": True,
    "actual_running_body_proof": False,
    "full15_only": True,
}
_MOVEMENT = frozenset(("w", "a", "s", "d"))
MOVE_CANCEL_LEAD_OVER_3 = struct.unpack('f',struct.pack('f',.05/3))[0]


def move_cancel_observation(description, phase):
    """The existing float32 Move_regular fields, without a new actor feature.

    An early RightAttack window is not a Move window. No animation IDs are
    inferred here; table Move means a possible sprint-entry risk, not a
    verified successor. Use the same raw animation phase as ObservationRuntime.
    """
    rows=[c['regular'] for c in (description or {}).get('cancels',())
          if c.get('kind')=='Move' and c.get('regular')]
    known_phase=_finite(phase) and phase>=0
    value={'known':float(bool(rows)),'open':0.,'time_over_3':0.,'phase_known':float(known_phase)}
    if not rows or not known_phase:return value
    if any(not (_finite(w.get('start_seconds')) and _finite(w.get('end_seconds'))
                and 0<=w['start_seconds']<w['end_seconds']) for w in rows):
        return dict(known=0.,open=0.,time_over_3=0.,phase_known=float(known_phase))
    active=[w for w in rows if w.get('start_tae',w['start_seconds']*30)<=phase*30
            <w.get('end_tae',w['end_seconds']*30)]
    future=[w for w in rows if w['start_seconds']-phase>=0]
    chosen=active[0] if active else min(future,key=lambda w:w['start_seconds'],default=None)
    value['open']=float(bool(active))
    if chosen:
        value['time_over_3']=struct.unpack('f',struct.pack('f',max(-1.,min(1.,(chosen['start_seconds']-phase)/3))))[0]
    return value


def move_cancel_ready(context):
    """Exactly the float32 actor fields: active or positive future <= one tick."""
    return bool(isinstance(context,dict) and context.get('known')==1.
                and context.get('phase_known')==1. and (context.get('open')==1.
                or (_finite(context.get('time_over_3')) and 0<context['time_over_3']<=MOVE_CANCEL_LEAD_OVER_3)))


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _direction(held_keys: Any) -> tuple[int | None, str]:
    if not isinstance(held_keys, (list, tuple, set, frozenset)) or any(type(key) is not str for key in held_keys):
        return None, "held_keys_not_a_string_collection"
    movement = frozenset(key for key in held_keys if key in _MOVEMENT)
    mapping = {frozenset(): 0, frozenset(("w",)): 1, frozenset(("a",)): 2,
               frozenset(("s",)): 3, frozenset(("d",)): 4, frozenset(("w", "a")): 5,
               frozenset(("s", "a")): 6, frozenset(("s", "d")): 7, frozenset(("w", "d")): 8}
    return mapping.get(movement), "movement_keys_observed" if movement in mapping else "opposing_movement_keys"


def capture_sprint_attack_gate(row: dict[str, Any], *, now: float, held_keys: Any,
                                max_age_s: float = .075) -> dict[str, Any]:
    """Return proof from the exact policy source row and actual held keys.

    ``observedrunning`` stays strictly the actual running-body fact, preserving
    the existing saved observation flag. ``sprintintentobserved`` separately
    admits reviewed locomotion with actual Space held before the run body.
    ``attackblocked`` evaluates the current held direction. The sampled pair
    is checked with ``conditional_sprint_attack_blocked``; plain walking with
    no held Space and no sampled Sprint Hold remains unaffected.
    """
    if not isinstance(row, dict):
        row = {}
    slots = row.get("slots")
    own = slots[0] if isinstance(slots, list) and slots and isinstance(slots[0], dict) else {}
    stamp = own.get("sample_ended", row.get("read_ended"))
    errors = own.get("read_errors") or {}
    animation_id = own.get("animation_internal_id")
    direction, direction_diagnostic = _direction(held_keys)
    age_valid = (_finite(now) and _finite(stamp) and _finite(max_age_s) and max_age_s > 0
                 and 0 <= float(now) - float(stamp) <= float(max_age_s))
    slot_valid = own.get("valid") is True
    _, channels = reliable_animation_channels(own, now=now, max_age_s=max_age_s)
    clock_valid = channels["animation_internal_id"]
    row_valid = row.get("external_gap") is not True and row.get("mode", "combat") == "combat"
    reliable = age_valid and slot_valid and clock_valid and row_valid
    observed_running = reliable and animation_id in REVIEWED_RUNNING_ANIMATION_IDS
    observed_locomotion = reliable and animation_id in REVIEWED_SPRINT_LOCOMOTION_IDS
    held_observed = (isinstance(held_keys, (list, tuple, set, frozenset))
                     and all(type(key) is str for key in held_keys))
    observed_sprint_held = bool(held_observed and "space" in held_keys)
    standing_neutral = bool(reliable and not observed_running and held_observed
                            and animation_id == REVIEWED_STANDING_NEUTRAL_ID and direction == 0)
    sprint_intent = bool(observed_locomotion and observed_sprint_held)
    requires_w = bool((observed_running or sprint_intent) and not standing_neutral)
    safe = direction in SAFE_RUNNING_DIRECTIONS
    if not reliable:
        diagnostic = "source_unreliable_or_unknown_no_running_inference"
    elif standing_neutral:
        diagnostic = "reviewed_f10_standing_without_WASD_neutral_attack_exception"
    elif not observed_running and not sprint_intent:
        diagnostic = ("reviewed_locomotion_without_held_sprint_same_step_hold_checked_conditionally"
                      if observed_locomotion else "reliable_nonreviewed_animation_unaffected")
    elif direction is None:
        diagnostic = direction_diagnostic
    elif safe:
        diagnostic = ("reviewed_running_body_with_actual_W" if observed_running
                      else "observed_locomotion_sprint_intent_with_actual_W")
    else:
        diagnostic = ("reviewed_running_body_without_actual_W" if observed_running
                      else "observed_locomotion_sprint_intent_without_actual_W")
    return {
        "version": VERSION,
        "observedrunning": observed_running,
        "observedlocomotion": observed_locomotion,
        "observedsprintheld": observed_sprint_held,
        "observedstandingneutral": standing_neutral,
        "sprintintentobserved": sprint_intent,
        "requires_w_at_source": requires_w,
        "currentdirection": direction,
        "attackblocked": bool(requires_w and not safe),
        "safe_sampled_directions": [1],
        "same_step_sprint_hold_checked_in_joint_distribution": True,
        "validity": {"reliable_source": reliable, "fresh": age_valid, "row_combat_without_external_gap": row_valid,
                     "own_slot_valid": slot_valid, "internal_clock_observed": own.get("animation_clock_observed") is True,
                     "clock_read_error": errors.get("animation_clock"), "source_at": stamp, "now": now,
                     "max_age_s": max_age_s},
        "IDsorigin": {"animation_id": animation_id, "reviewed_running_ids": sorted(REVIEWED_RUNNING_ANIMATION_IDS),
                      "origin": RUN_ID_ORIGIN.get(animation_id),
                      "reviewed_sprint_locomotion_ids": sorted(REVIEWED_SPRINT_LOCOMOTION_IDS),
                      "locomotion_origin": LOCOMOTION_ID_ORIGIN,
                      "sprint_attack_transition_origin": (SPRINT_ATTACK_TRANSITION_ORIGIN
                          if animation_id in REVIEWED_SPRINT_ATTACK_TRANSITION_IDS else None)},
        "held_keys": sorted(held_keys) if isinstance(held_keys, (list, tuple, set, frozenset)) and all(type(k) is str for k in held_keys) else None,
        "diagnostic": diagnostic,
    }


def capture_full_tactic_sprint_attack_gate(row, *, now, held_keys, w_held_duration_s,
                                         max_age_s=.075, guard_reset_attack_ready=False,
                                         move_cancel_context=None, facing_rule=None, expected_identities=None,
                                         guard_context_active=False):
    """Extended gate from measured uninterrupted, exclusive W hold time.

    The caller resets its timer on direction changes, observation gaps and
    ownership handover. This function never infers a duration from one frame.
    """
    if type(guard_reset_attack_ready) is not bool:
        raise ValueError("guard_reset_attack_ready must be an observed boolean")
    proof = capture_sprint_attack_gate(row, now=now, held_keys=held_keys, max_age_s=max_age_s)
    crouch_entry = bool(proof["validity"]["reliable_source"]
                        and proof['IDsorigin']['animation_id'] in REVIEWED_CROUCH_SPRINT_ENTRY_IDS)
    # Only the full15 path expands locomotion risk. Native4 keeps its original
    # scope and actor token layout; actual-running semantics never change.
    proof['observedcrouchsprintentry'] = crouch_entry
    proof['observedlocomotion'] = bool(proof['observedlocomotion'] or crouch_entry)
    proof['sprintintentobserved'] = bool(proof['observedlocomotion'] and proof['observedsprintheld'])
    proof['IDsorigin']['crouch_sprint_entry_origin'] = CROUCH_SPRINT_ENTRY_ORIGIN if crouch_entry else None
    guard_ready = bool(guard_reset_attack_ready and proof["validity"]["reliable_source"])
    ready = bool(proof["validity"]["reliable_source"] and proof["currentdirection"] == 1
                 and _finite(w_held_duration_s) and w_held_duration_s + 1e-9 >= .1)
    movement_ready=bool(proof['validity']['reliable_source'] and move_cancel_ready(move_cancel_context))
    proof.update(version=FULL_TACTIC_VERSION, w_held_100ms=ready,
                 move_cancel_ready=movement_ready,move_cancel_context=move_cancel_context,
                 move_cancel_semantics='current regular Move window active or next 50ms in saved float32 game-phase fields; possible sprint entry, not successor prediction',
                 guard_reset_attack_ready=guard_ready,
                 w_held_duration_s=float(w_held_duration_s) if _finite(w_held_duration_s) else None,
                 running_attack_tactics=[2, 3, 4], minimum_exclusive_w_hold_seconds=.1,
                 actual_running_body_required_for_sprint_attack=True)
    proof["requires_w_at_source"] = bool((proof["observedrunning"] or (
        (proof["observedlocomotion"] or movement_ready) and proof["observedsprintheld"] and not guard_ready))
        and not proof["observedstandingneutral"])
    if guard_ready and not proof["observedrunning"]:
        proof["diagnostic"] = "reviewed_guard_reset_attack_not_a_running_body"
    # A W hold proves the input, not the actual running posture. In particular,
    # observed 26020 can produce a running R2 despite not being a RUN source.
    # Wait for a reliable reviewed RUN before allowing this running intent.
    proof["attackblocked"] = bool(proof["requires_w_at_source"]
                                  and not (ready and proof["observedrunning"]))
    if proof["requires_w_at_source"] and not proof["observedrunning"]:
        proof["diagnostic"] = "sprint_attack_intent_waits_for_actual_reviewed_running_body"
    if facing_rule is not None:
        proof.update(version=facing_rule['version'], facing=capture_facing(row,now=now,rule=facing_rule,
                     expected_identities=expected_identities),
                     observedjump=bool(proof['validity']['reliable_source']
                                       and proof['IDsorigin']['animation_id'] in jump_sources(facing_rule)),
                     actual_running_body_required_for_sprint_attack=False,
                     minimum_exclusive_w_hold_seconds=None, safe_sampled_directions=list(range(9)),
                     requires_w_at_source=False)
        if proof['version'] in LANDING_SCOPE_VERSIONS:
            landing=bool(proof['validity']['reliable_source']
                         and proof['IDsorigin']['animation_id'] in LANDING_SPRINT_ENTRY_IDS)
            proof['observed_landing_sprint_entry']=landing
            proof['observedlocomotion']=bool(proof['observedlocomotion'] or landing)
            proof['landing_classification']='finite reviewed landing/fall sprint risk; no inferred airborne/grounded bit'
        if proof['version'] in INTRINSIC_RUN_SCOPE_VERSIONS:
            proof['intrinsic_running_risk']=bool(proof['validity']['reliable_source']
                and proof['IDsorigin']['animation_id'] in INTRINSIC_LANDRUN_IDS)
        if proof['version']==GUARD_ORIGIN_VERSION:
            proof['unverified_Guard_running_risk']=bool(guard_context_active and not guard_ready)
            # A Guard of unproven origin is a possible sprint entry, not an
            # actual RUN. Without sourceSpace or sampledHold its ordinary
            # standing attack keeps the existing neutral-direction freedom.
            proof['observedlocomotion'] |= proof['unverified_Guard_running_risk']
        proof['attackblocked']=conditional_sprint_attack_blocked(proof,proof['currentdirection'] or 0,0)
        if proof['version'] in FORWARD_RULE_VERSIONS:
            # The source held direction cannot remove all tactics: this action
            # may itself change A/S to WA/W. The exact sampled pair is gated in
            # the joint distribution and record_sample before any submission.
            proof['attackblocked']=bool(proof['observedjump'] and not proof['facing']['jumping_aligned'])
            proof['safe_sampled_directions']=[1,5,8]
        proof['source_facing_decision']=conditional_facing_decision(proof,proof['currentdirection'] or 0,0)
        proof['diagnostic']=('sampled_forward_direction_for_running_observed_heading_for_jumping'
            if proof['version'] in FORWARD_RULE_VERSIONS else 'observed_source_facing_rule_no_forced_direction_or_turn')
    return proof


def conditional_sprint_attack_blocked(proof, direction, sprint):
    """Admission for a sampled (direction, sprint), never an action rewrite.

    Existing actual Space keeps the transition risk for this decision even if
    Release is sampled. Actual running remains restricted with Space absent.
    A sampled Hold starts the condition only on reviewed reliable locomotion.
    None and Roll tactics are unaffected; callers apply this to Light/Heavy.
    """
    if (not isinstance(direction, Integral) or isinstance(direction, bool) or not 0 <= direction < 9
            or not isinstance(sprint, Integral) or isinstance(sprint, bool) or not 0 <= sprint < 3):
        raise ValueError("public integer direction [0,8] and sprint [0,2] required")
    if not isinstance(proof, dict) or proof.get("version") not in (VERSION, FULL_TACTIC_VERSION,*RULE_VERSIONS):
        raise ValueError("known versioned sprint attack proof required")
    if proof['version'] in RULE_VERSIONS:
        return conditional_facing_decision(proof,direction,sprint)['blocked']
    guard_ready = proof["version"] == FULL_TACTIC_VERSION and proof.get("guard_reset_attack_ready") is True
    movement_ready=proof['version']==FULL_TACTIC_VERSION and proof.get('move_cancel_ready') is True
    risk = bool(proof.get("observedrunning") or ((proof.get("observedlocomotion") or movement_ready) and not guard_ready
                and (proof.get("observedsprintheld") or sprint == 1)))
    standing_neutral = bool(proof.get("observedstandingneutral") and not proof.get("observedrunning"))
    safe_w = direction == 1 and (proof["version"] == VERSION or (
        proof.get("w_held_100ms") is True and proof.get("observedrunning") is True))
    return bool(risk and not safe_w and not (standing_neutral and direction == 0))


def conditional_facing_decision(proof,direction,sprint):
    """Audit the exact source geometry and the sampled pair, without execution."""
    if proof.get('version') not in RULE_VERSIONS:return None
    guard_ready=proof.get('guard_reset_attack_ready') is True
    intrinsic=bool(proof['version'] in INTRINSIC_RUN_SCOPE_VERSIONS and proof.get('intrinsic_running_risk'))
    run_risk=bool(proof.get('observedrunning') or intrinsic or ((proof.get('observedlocomotion')
        or proof.get('move_cancel_ready')) and not guard_ready and (proof.get('observedsprintheld') or sprint==1)))
    neutral=bool(proof.get('observedstandingneutral') and not proof.get('observedrunning') and not intrinsic and direction==0)
    running=run_risk and not neutral
    jumping=bool(proof.get('observedjump'))
    facing=proof['facing']
    if proof['version'] in FORWARD_RULE_VERSIONS:
        # Airborne attacks use only the Jump heading condition, even when a
        # landing/airborne source also exposes a Move cancellation window.
        blocked=(not facing['jumping_aligned']) if jumping else running and direction not in (1,5,8)
        reason=('jump_geometry_unknown' if jumping and not facing['valid'] else
                'jump_outside_20_degree_limit' if jumping and blocked else
                'jump_inside_heading_limit' if jumping else
                'running_sampled_direction_not_W_WA_WD' if blocked else
                'running_sampled_forward_direction' if running else 'not_running_attack_context')
        return dict(rule_version=proof['version'],running_risk=running and not jumping,jumping_risk=jumping,
            intrinsic_running_risk=intrinsic,
            neutral_exception=neutral,sampled_direction=int(direction),sampled_sprint=int(sprint),
            effective_limit_degrees=facing['rule']['jumping_degrees'] if jumping else None,
            allowed_running_directions=[1,5,8],running_angle_used=False,actual_RUN_required=False,
            direction_hold_wait_required=False,angle_degrees=facing['angle_degrees'],
            cosine_float32=facing['cosine_float32'],blocked=bool(blocked),reason=reason)
    blocked=bool((jumping and not facing['jumping_aligned']) or (running and not facing['running_aligned']))
    thresholds=([facing['rule']['running_degrees']] if running else [])+([facing['rule']['jumping_degrees']] if jumping else [])
    reason=('not_running_or_jumping_attack_context' if not thresholds else
            'geometry_unknown' if not facing['valid'] else 'outside_current_facing_limit' if blocked else 'inside_current_facing_limit')
    return dict(running_risk=running,jumping_risk=jumping,neutral_exception=neutral,
        sampled_direction=int(direction),sampled_sprint=int(sprint),effective_limit_degrees=min(thresholds) if thresholds else None,
        angle_degrees=facing['angle_degrees'],cosine_float32=facing['cosine_float32'],blocked=blocked,reason=reason)
