"""Adapt current raw observations to the pure preference evaluator."""
from dataclasses import replace

from .combat_preferences import (PreferenceSample, SlotSnapshot, ConfirmedLight, ConfirmedAttack,
                                CombatPreferenceConfig, PreferenceState, advance_preferences)
from .trajectory import finite


def from_row(row, frame):
    now = frame.sampled_at
    def slot(raw):
        stamp = raw.get('sample_ended')
        valid = (raw.get('valid') is True and finite(stamp) and 0 <= now-stamp <= .075
                 and not any(k in (raw.get('read_errors') or {}) for k in ('position_x','position_z')))
        clock_reliable = (valid and raw.get('animation_clock_observed') is True
            and raw.get('animation_clock_status') in (None, 'observed')
            and finite(raw.get('animation_speed')) and abs(raw['animation_speed']-1.) <= 1e-4
            and 'animation_clock' not in (raw.get('read_errors') or {}))
        return SlotSnapshot(valid=valid, position_x=raw.get('position_x'), position_z=raw.get('position_z'),
            animation_id=raw.get('animation_internal_id'), phase_s=raw.get('animation_elapsed_seconds'),
            duration_s=raw.get('animation_duration_seconds'), clock_reliable=clock_reliable)
    values = row.get('slots', [{},{}])
    return PreferenceSample(at=now, own=slot(values[0]), enemy=slot(values[1]), mode=frame.mode,
        hp_complete=False, external_gap=frame.external_gap,
        maintenance_active=frame.mode!='combat' or row.get('input',{}).get('enabled') is not True,
        terminal_or_reset=frame.mode not in ('combat','maintenance_live'))


def evaluate(state, context, *, before, after, events, config, reliable, terminal):
    if not context or abs(context['before'].at-before.sampled_at)>1e-8 or abs(context['after'].at-after.sampled_at)>1e-8:
        raise ValueError('combat preference context must match the exact ledger edge')
    source = replace(context['before'], hp_complete=reliable, enemy_hp=getattr(before,'enemy_hp',None),
                     terminal_or_reset=context['before'].terminal_or_reset or terminal)
    target = replace(context['after'], hp_complete=reliable, enemy_hp=getattr(after,'enemy_hp',None),
                     terminal_or_reset=context['after'].terminal_or_reset or terminal)
    confirmations = tuple(ConfirmedLight(action_id=e['action_id'],
        actual_animation_id=e['result_clock']['animation_id'], confirmed_at=e['observed_at'])
        for e in context.get('confirmed_lights', ()) if e.get('event')=='tactic_confirmed'
        and e.get('tactic_name')=='light' and e.get('status')=='confirmed' and e.get('result_clock'))
    attacks = tuple(ConfirmedAttack(action_id=e.get('action_id'),
        actual_animation_id=e['result_clock'].get('animation_id'), confirmed_at=e.get('observed_at'))
        for e in context.get('confirmed_attacks', ()) if isinstance(e, dict)
        and e.get('event') == 'attack_animation_confirmed' and isinstance(e.get('result_clock'), dict))
    verified_attack_ids = frozenset(context.get('verified_attack_animation_ids', ()))
    scale = before.self_max_hp if config.normalize_by_max_hp else 1.
    return advance_preferences(state or PreferenceState(), source, target, context['frames'],
        damage_events=tuple(events), confirmed_lights=confirmations, confirmed_attacks=attacks,
        config=CombatPreferenceConfig(far_cost_per_second=config.far_distance_cost_hp_per_second/scale,
                                      whiff_cost=config.attack_whiff_cost_hp/scale,
                                      spacing_band_cost_per_second=config.spacing_band_cost_hp_per_second/scale,
                                      spacing_band_lower_m=config.spacing_band_lower_m,
                                      spacing_band_upper_m=config.spacing_band_upper_m,
                                      spacing_band_ramp_m=config.spacing_band_ramp_m,
                                      verified_attack_animation_ids=verified_attack_ids,
                                      near_bullet_whiff_version=context.get('near_bullet_whiff_version')))
