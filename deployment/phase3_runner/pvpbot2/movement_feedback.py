"""Observed motion feedback only; no wall oracle, reward, input or action mask."""
from copy import deepcopy
import math

from .random_mobile_opponent import RETREAT_GROUND_IDS

NAMES = ['motion_feedback_valid', 'self_toward_enemy_speed_over_5',
         'commanded_motion_stall_fraction', 'recent_roll_without_translation']
SCHEMA = 'pvpbot2_observation_v5_motion_feedback'
ROLL_IDS = frozenset((27110, 27111, 27112, 27113))
# Exact Light exits already reviewed in the fixed f27 scope; no numeric ID range.
LIGHT_EXIT_IDS = frozenset((27032000, 27032010, 27032020, 27032030,
                            27032040, 27032050, 27032300))
DIRECTION_KEYS = frozenset(('w', 'a', 's', 'd'))
# Catalog 1.17: all four reviewed medium rolls have these regular cancel starts.
ROLL_LIGHT_CANCEL_S = 20 / 30
ROLL_MOVE_CANCEL_S = 22 / 30


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def replace_padding_normalization(old):
    """Explicit new meaning for four disabled Wait columns, same vector width."""
    from .light_wait_choice import SCHEMA as WAIT_SCHEMA
    result = deepcopy(old)
    schema = result['schema']
    if schema.get('schema') != WAIT_SCHEMA or schema.get('flat_shape') != [7930]:
        raise ValueError('requires exactly the7930 disabled-Wait prefix')
    schema.update(schema=SCHEMA, appended_names=list(NAMES), semantics={
        'source': 'consecutive local positions, clocks and actual held input',
        'possible_obstruction_not_wall_truth': True, 'no_forced_action': True,
        'stall_speed_threshold_mps': .15, 'stall_full_scale_s': .6,
        'roll_path_threshold_m': .15, 'roll_recent_s': 1.})
    return result


class MovementFeedback:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.stall_s = 0.
        self.roll = None
        self.blocked_roll_until = -math.inf
        self.last_proof = {'valid': False, 'reason': 'reset'}

    def observe(self, row, *, control_available, reset_reason=None):
        if reset_reason:
            self.reset()
        now = row.get('read_ended')
        slots = row.get('slots', [])
        state = row.get('input', {})
        reliable = (finite(now) and len(slots) == 2 and control_available
                    and row.get('mode') == 'combat'
                    and state.get('enabled') is True and not state.get('fault_reason')
                    and isinstance(state.get('held'), (list, tuple, set, frozenset))
                    and all(isinstance(k, str) for k in state['held'])
                    and not row.get('external_gap'))
        if reliable:
            reliable = all(s.get('valid') is True and finite(s.get('sample_ended'))
                and 0 <= now-s['sample_ended'] <= .075
                and all(finite(s.get('position_'+k)) for k in ('x', 'z'))
                and s.get('animation_clock_observed') is True
                and s.get('animation_clock_status') in (None, 'observed')
                and type(s.get('local_id')) is int and s['local_id'] > 0
                and type(s.get('animation_internal_id')) is int
                and finite(s.get('animation_elapsed_seconds'))
                and finite(s.get('animation_duration_seconds'))
                and 0 <= s['animation_elapsed_seconds'] < s['animation_duration_seconds']
                and not any(k in (s.get('read_errors') or {}) for k in
                            ('position_x', 'position_z', 'animation_clock', 'animation_speed')) for s in slots)
        if not reliable:
            self.reset()
            self.last_proof = {'valid': False, 'reason': 'unreliable_or_not_policy_control'}
            return [0., 0., 0., 0.]
        own, enemy = slots
        if own['local_id'] == enemy['local_id']:
            self.reset()
            self.last_proof = {'valid': False, 'reason': 'actor_identity_ambiguous'}
            return [0., 0., 0., 0.]
        held = frozenset(state['held']) & DIRECTION_KEYS
        current = dict(at=now, x=own['position_x'], z=own['position_z'],
            enemy_x=enemy['position_x'], enemy_z=enemy['position_z'], held=held,
            aid=own['animation_internal_id'], phase=own['animation_elapsed_seconds'],
            duration=own['animation_duration_seconds'], speed=own.get('animation_speed'),
            identities=(own['local_id'], enemy['local_id']),
            stamps=(own['sample_ended'], enemy['sample_ended']),
            pending=bool(state.get('pending')),
            stamina=own.get('stamina_raw'),
            stamina_valid=(own.get('stamina_raw_observed') is not False
                and not any(k in (own.get('read_errors') or {}) for k in ('stamina', 'stamina_raw'))),
            sprint='space' in state['held'])
        previous = self.previous
        if (previous is None or not 0 < now-previous['at'] <= .075
                or current['identities'] != previous['identities']
                or any(not 0 < b-a <= .075 for a, b in zip(previous['stamps'], current['stamps']))):
            self.reset()
            self.previous = current
            self.last_proof = {'valid': False, 'reason': 'need_consecutive_positions'}
            return [0., 0., 0., 0.]
        self.previous = current
        # Positions belong to the raw self snapshots, not the row publication time.
        dt = current['stamps'][0]-previous['stamps'][0]
        dx, dz = current['x']-previous['x'], current['z']-previous['z']
        path = math.hypot(dx, dz)
        ex, ez = previous['enemy_x']-previous['x'], previous['enemy_z']-previous['z']
        distance = math.hypot(ex, ez)
        toward = (dx*ex+dz*ez)/(distance*dt) if distance > 1e-6 else 0.
        voluntary = (bool(held) and not ({'w', 's'} <= held or {'a', 'd'} <= held)
            and held == previous['held'] and not (current['pending'] or previous['pending'])
            and current['aid'] in RETREAT_GROUND_IDS and previous['aid'] in RETREAT_GROUND_IDS
            and current['stamina_valid'] and previous['stamina_valid']
            and all(finite(s['speed']) and s['speed'] > 0 for s in (previous, current))
            and all(finite(s['stamina']) and s['stamina'] > 0 for s in (previous, current)))
        self.stall_s = self.stall_s+dt if voluntary and path/dt < .15 else 0.
        same_roll_id = current['aid'] in ROLL_IDS and current['aid'] == previous['aid']
        same_roll = (same_roll_id and abs(current['duration']-previous['duration']) <= 1e-4
            and all(finite(s['speed']) and s['speed'] > 0 for s in (previous, current))
            and 0 < current['phase']-previous['phase'] <= dt*max(current['speed'], previous['speed'])+1/30+.005)
        if self.roll is not None:
            self.roll['path_m'] += path
            if not same_roll:
                # An observed exit must be reachable from the previous real
                # phase within this single raw interval. This scopes the path;
                # it never labels an unobserved phase or an interrupted roll.
                exit_start = (ROLL_MOVE_CANCEL_S if current['aid'] in RETREAT_GROUND_IDS else
                              ROLL_LIGHT_CANCEL_S if current['aid'] in LIGHT_EXIT_IDS else None)
                completed = (exit_start is not None and finite(previous['speed'])
                    and previous['speed'] > 0
                    and previous['phase']+dt*previous['speed']+1e-4 >= exit_start)
                if completed and self.roll['path_m'] < .15:
                    self.blocked_roll_until = now+1.
                self.roll = None
        restarted_roll = same_roll_id and current['phase']+1e-5 < previous['phase']
        if (current['aid'] in ROLL_IDS and (not same_roll_id or restarted_roll)
                and current['phase'] <= .12):
            self.roll = {'path_m': path, 'started_at': now}
        self.last_proof = dict(valid=True, dt_s=dt, self_path_m=path, self_speed_mps=path/dt,
            row_dt_s=now-previous['at'], source_ages_s=[now-s for s in current['stamps']],
            self_toward_enemy_speed_mps=toward, actual_held_direction=sorted(held),
            sprint_held=current['sprint'], eligible_voluntary_motion=voluntary,
            stall_s=self.stall_s, blocked_roll_recent=now<self.blocked_roll_until,
            interpretation='possible motion obstruction; not a wall classification')
        return [1., max(-1., min(1., toward/5.)), min(1., self.stall_s/.6),
                float(now<self.blocked_roll_until)]
