"""Optional finite Heavy-only curriculum scope; no input or policy actions.

This is positive source admission, separate from the wider conservative
running-risk classifier. The final observed animation remains the outcome.
"""
from copy import deepcopy

from .tactic_confirmation import _clock

VERSION_V1 = 'verified_run_jump_heavy_tap_only_v1'
VERSION = 'observed_run_held_sprint_initial_jump_heavy_tap_only_v2'
SOURCE_ADMISSION_REVISION = 'v2_excludes_Guard_overlay_and_directionless_residual_RUN_287'
HEAVY_TAP_SCOPE_V1 = dict(version=VERSION_V1, enabled=True)
HEAVY_TAP_SCOPE = dict(version=VERSION, enabled=True)
RUN_IDS = frozenset((10020210, 2020210))
LAND_RUN_IDS = frozenset((10202125, 10202126, 10202127))
MEASURED_SPRINT_ENTRY_IDS = frozenset((10026020, 10320111, 10202040))
JUMP_TARGETS = {10202000:27033230, 10202010:27033230, 10202011:27033230,
                10202021:27033240, 10202030:27033250}
# These are the existing finite current-stance Guard layers, not any layer
# inferred from an ID prefix. A raw RUN body does not override an upper Guard.
# 285 live episode13:a645: upper Guard-release10019002 overrides RUN too;
# admitting that body alone produced standing Heavy27032505.
GUARD_LAYER_IDS = frozenset((10000100,10019000,10019001,10019002,10019100,10023100,10023200))


def _observed_guard_layer(own, now):
    companion=own.get('animation_clock_companion')
    if not isinstance(companion,dict) or companion.get('animation_id') not in GUARD_LAYER_IDS:
        return None
    # Reuse the original actor's observed clock freshness/validity, as the
    # existing upper-Guard selector does; never read a public A/B ID as phase.
    effective=dict(own)
    effective.update(animation_internal_id=companion['animation_id'],
        animation_elapsed_seconds=companion.get('elapsed_seconds'),
        animation_duration_seconds=companion.get('duration_seconds'))
    return _clock(effective,now)


def normalize_heavy_tap_scope(scope):
    if scope is None:
        return None
    if (not isinstance(scope, dict) or scope not in (HEAVY_TAP_SCOPE_V1,HEAVY_TAP_SCOPE)
            or scope.get('enabled') is not True):
        raise ValueError('exact explicit known HeavyTap scope required')
    return deepcopy(scope)


def heavy_tap_source_proof(row, *, control_available, sprint_proof, jump_mapping, scope=HEAVY_TAP_SCOPE_V1):
    scope=normalize_heavy_tap_scope(scope)
    if scope is None:raise ValueError('Heavy source proof requires an enabled scope')
    v2=scope['version']==VERSION
    now=row['read_ended']; own=row['slots'][0]; state=row['input']
    clock=_clock(own,now)
    proof=dict(version=scope['version'],source_sequence=row['sequence'],source_at=now,
        source_animation_id=own.get('animation_internal_id'),source_clock=clock,
        heavy_tap_allowed=False,kind=None,expected_animation_id=None,
        reason='unreliable_source',actual_Space_held='space' in state.get('held',()),
        does_not_guarantee_attack_result=True)
    if (not control_available or state.get('enabled') is not True or row.get('external_gap')
            or row.get('mode') != 'combat' or clock is None or own.get('animation_speed') != 1.
            or not 0 <= now-clock['sample_ended'] <= .075):
        return proof
    identifier=clock['animation_id']; space='space' in state.get('held',())
    if identifier in RUN_IDS and (space or not v2):
        if v2:
            direction_keys=sorted(set(state.get('held',())) & {'w','a','s','d'})
            proof['actual_direction_keys']=direction_keys
            if not direction_keys:
                # RUN can survive a direction release for one observation.
                # Re-pressing W+Heavy then yields standing Heavy (286:a232).
                # Any existing direction suffices here; the sampled forward
                # direction rule remains in the joint action distribution.
                proof['reason']='residual_RUN_without_actual_direction_is_not_running_Heavy_source'
                return proof
            guard_layer=_observed_guard_layer(own,now)
            guard_held='guard' in state.get('held',())
            proof.update(source_admission_revision=SOURCE_ADMISSION_REVISION,
                actual_Guard_held=guard_held,observed_Guard_layer=guard_layer)
            if guard_held or guard_layer is not None:
                proof['reason']='RUN_body_with_Guard_is_not_verified_running_Heavy_source'
                return proof
        kind,reason,target='running','observed_running_source',27032210
    elif not v2 and identifier in LAND_RUN_IDS:
        kind,reason,target='running','intrinsic_landrun_source',27032210
    elif not v2 and identifier in MEASURED_SPRINT_ENTRY_IDS and space:
        kind,reason,target='running','measured_sprint_entry_with_actual_Space',27032210
    elif not v2 and identifier == 27111 and space and sprint_proof.get('move_cancel_ready'):
        kind,reason,target='running','measured_late_backward_roll_sprint_entry',27032210
    elif identifier in JUMP_TARGETS and jump_mapping.get(str(identifier)) == JUMP_TARGETS[identifier]:
        kind,reason,target='jumping','verified_initial_jump_mapping',JUMP_TARGETS[identifier]
    else:
        proof['reason']='no_verified_run_or_initial_jump_Heavy_source'
        return proof
    proof.update(heavy_tap_allowed=True,kind=kind,reason=reason,expected_animation_id=target)
    return proof


def heavy_tap_conditional_blocked(proof, sprint):
    """Heavy-only condition; SprintRelease and Light remain independent choices."""
    return bool(proof and proof['version']==VERSION and proof['kind']=='running'
                and (not proof['actual_Space_held'] or sprint==2))
