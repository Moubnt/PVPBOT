"""Opt-in self GuardBreak onset cost; no input control or inferred damage."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Integral,Real

from .tactic_confirmation import _clock,_new_instance

VERSION='self_observed_guard_break_once_per_instance_hp_v1'
ANIMATION_ID=10019500
GUARD_IDS=frozenset((10000100,10019000,10019001,10019100,10023100,10023200))
# Already reviewed Guard release and reliable blocking-damage response. Neither
# is a cost trigger; they preserve defensive provenance when the key is up.
DEFENSIVE_RESPONSE_IDS=frozenset((10019002,10019200))


def finite(value):
    return isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value)


def validate_coefficient(value):
    if not finite(value) or value<0:
        raise ValueError('guard_break_cost_hp must be finite and nonnegative')
    return float(value)


def configuration(value):
    value=validate_coefficient(value)
    return dict(version=VERSION,enabled=value>0,cost_hp=value,actor='self',animation_ids=[ANIMATION_ID],
        scope='one_reliable_new_internal_instance_with_observed_Guard_source',
        normalized_units='cost_hp/self_max_hp; raw HP rewards use cost_hp',
        ordinary_GuardDamage_or_RiposteReceive_not_triggered=True,
        stamina_is_supporting_evidence_not_a_trigger=True,no_missing_clock_reconstruction=True,
        changes_action_mask=False,changes_policy_observation=False)


def capture_context(sample):
    """Store source facts in ledger metadata, not in policy input dimensions."""
    slots=sample.get('slots',())
    if not isinstance(slots,(list,tuple)) or len(slots)!=2:return None
    own=slots[0];now=sample.get('read_ended',sample.get('monotonic'))
    actual=_clock(own,now)
    guard_clock=defensive_response=None
    if actual is not None and own.get('animation_speed')==1.:
        if actual['animation_id'] in GUARD_IDS:
            guard_clock=actual
        if actual['animation_id'] in DEFENSIVE_RESPONSE_IDS:
            defensive_response=actual
        companion=own.get('animation_clock_companion')
        if isinstance(companion,Mapping) and companion.get('animation_id') in GUARD_IDS:
            phase,duration=companion.get('elapsed_seconds'),companion.get('duration_seconds')
            if finite(phase) and finite(duration) and 0<=phase<duration:
                guard_clock=dict(animation_id=companion['animation_id'],elapsed_s=phase,
                    duration_s=duration,sample_ended=actual['sample_ended'],source='observed_companion')
    inp=sample.get('input')
    held=inp.get('held') if isinstance(inp,Mapping) else None
    held_known=isinstance(held,(list,tuple)) and all(isinstance(k,str) for k in held)
    errors=own.get('read_errors') or {}
    raw=own.get('stamina_raw')
    return dict(version=VERSION,sampled_at=now,identity=own.get('local_id'),
        actual_guard_held=('guard' in held) if held_known else None,
        observed_guard_clock=deepcopy(guard_clock),
        observed_defensive_response_clock=deepcopy(defensive_response),
        stamina_raw=raw if finite(raw) else None,
        stamina_raw_observed=bool(own.get('valid') is True and finite(raw) and 'stamina' not in errors and 'stamina_raw' not in errors),
        max_stamina=own.get('max_stamina') if finite(own.get('max_stamina')) else None)


def onset_proof(before,after,*,cost_hp,normalize_by_max_hp=True):
    from .trajectory import reliable_animation_clock
    cost_hp=validate_coefficient(cost_hp)
    if not cost_hp:return None
    if not (before.valid and after.valid and before.hp_valid and after.hp_valid
            and not before.external_gap and not after.external_gap
            and before.mode==after.mode=='combat' and before.episode_id==after.episode_id
            and 0<after.sampled_at-before.sampled_at<=.075
            and isinstance(before.self_identity,Integral) and not isinstance(before.self_identity,bool)
            and before.self_identity==after.self_identity
            and isinstance(before.enemy_identity,Integral) and not isinstance(before.enemy_identity,bool)
            and before.enemy_identity==after.enemy_identity
            and before.self_hp>0 and before.enemy_hp>0):
        return None
    previous,current=before.self_animation_clock,after.self_animation_clock
    if not (reliable_animation_clock(previous,before.sampled_at,max_age_s=.075)
            and reliable_animation_clock(current,after.sampled_at,max_age_s=.075)
            and previous.get('speed')==current.get('speed')==1.
            and current['internal_id']==ANIMATION_ID):
        return None
    old=dict(animation_id=previous['internal_id'],elapsed_s=previous['elapsed_s'])
    new=dict(animation_id=current['internal_id'],elapsed_s=current['elapsed_s'])
    kind=_new_instance(old,new)
    if kind is None:return None
    # A reliable first observation can be up to one TAE tick past the adjacent
    # clock interval. A late fragment is never relabelled as an observed onset.
    if current['elapsed_s']>after.sampled_at-before.sampled_at+1/30:return None
    if old['animation_id']==ANIMATION_ID and previous['duration_s']!=current['duration_s']:return None
    context=before.self_guard_break_context
    if not (isinstance(context,dict) and context.get('version')==VERSION
            and context.get('identity')==before.self_identity
            and context.get('sampled_at')==before.sampled_at
            and (context.get('actual_guard_held') is True or context.get('observed_guard_clock') is not None
                 or context.get('observed_defensive_response_clock') is not None)):
        return None
    micro=after.hp_micro
    if not (isinstance(micro,dict) and micro.get('complete') is True
            and micro.get('from_at')==before.sampled_at and micro.get('through_at')==after.sampled_at):
        return None
    scale=before.self_max_hp if normalize_by_max_hp else 1.
    return dict(version=VERSION,actor='self',animation_id=ANIMATION_ID,onset_kind=kind,
        instance_key=f'{after.episode_id}:{after.self_identity}:{after.sample_id}',
        before_sample_id=before.sample_id,after_sample_id=after.sample_id,
        before_clock=deepcopy(previous),after_clock=deepcopy(current),
        Guard_source=deepcopy(context),after_context=deepcopy(after.self_guard_break_context),
        raw_HP_damage_same_interval=[deepcopy(e) for e in micro.get('events',())
            if e.get('actor')=='self' and e.get('kind')=='damage'],
        cost_hp=cost_hp,hp_scale=scale,cost=cost_hp/scale,
        actual_HP_events_not_modified=True,damage_unique_owner_inferred=False,
        stamina_alone_never_triggers=True,no_new_attack_or_terminal_label=True)
