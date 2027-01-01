"""Read-only lab timing for aborting a retreat. No input, action or PPO side effects.

The host must still check its lock, action ownership, actual current mask
and the absence of a prior Roll/attack submission before dispatching.
last_h is conditional on the same motion continuing at the current speed.
Never replay a previously allowed choice against a new observation.
"""
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .action_window_gate import evaluate_action_windows
from .attack_animation_gate import observed_attack_animation
from .frame_data import FrameData
from .roll_timing_gate import RollTimingConfig, evaluate_roll_timing
from .spatial_precision import PhysicalTable, LIGHT, RUN, IDLE, RUN_H, pos, unit
from .sprint_turn_guard import SprintTurnGuard


_CONFIG = Path(__file__).resolve().parents[1]/'runs/analysis/night_1223/v1951/roll.json'
_SHA = '9184230e13ea4ab7776bf8e0c705bdd1e37fd53dc2db80859cfc134d0c117845'
_LOCOMOTION = (IDLE, RUN, 10020110, 10020111, 10020112, 10020113)
_THREATS = (LIGHT, 27032010, RUN_H)
_HZ = 30


@lru_cache(maxsize=1)
def warm_up():
    """Call before starting the sampler. Verify the timing bound to V1988."""
    buf = _CONFIG.read_bytes()
    if sha256(buf).hexdigest() != _SHA:
        raise ValueError('unexpected V1988 timing configuration')
    frames = FrameData.load(version='1.17')
    cfg = RollTimingConfig(**json.loads(buf))
    table = PhysicalTable()
    for animation in (*_LOCOMOTION, *_THREATS, *cfg.roll_animation_ids):
        frames.describe(animation, None)
    return frames, cfg, table


def _finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def _directions(prefix, row, table):
    """Keep current turn restrictions. The wall score is not an action gate."""
    guard = SprintTurnGuard(enabled=True,control_period_s=1/_HZ)
    for v in prefix[-10:]:
        state = row['input'] if v is prefix[-1] else dict(held=v.get('held'),pending={})
        guard.observe(str(v['h']),v['t'],state,control_available=True)
    base = np.ones(16,dtype=bool)
    obs = prefix[-1]
    m = obs.get('mask')
    if m is not None:
        base[:9] = m[:9]
    mask = guard.mask(base)
    legal = [i for i in (3,6,7,2,4) if mask[i]]
    result = dict(directions=legal,direction=next(iter(legal),None),room_known=False)
    room = table.room(obs)
    if not room or not legal:
        return result
    x = pos(obs['me'])
    axis = unit(pos(obs['foe'])-x)
    # A is +90 degrees and D is -90 in the local XZ convention.
    angles = {3:-1,6:-1+1j,7:-1-1j,2:1j,4:-1j}
    def remaining(q):
        return min(q.real-room[0],room[1]-q.real,q.imag-room[2],room[3]-q.imag)
    scores = {}
    for direction in legal:
        length = table.roll.curves['me',27111 if direction in (3,6,7) else
                                  (27112 if direction==2 else 27113)][-1]
        scores[direction] = round(remaining(x+axis*unit(angles[direction])*length),4)
    selected = 3 if 3 in scores and scores[3]>=0 else max(scores,key=scores.get)
    return dict(result,room_known=True,direction=selected,
                roll_end_clearance_m={str(k):v for k,v in scores.items()},
                back_clipped=scores.get(3,0.)<0)


def review(prefix, *, row=None):
    """Timing only. Caller decides whether it must abandon the retreat.

    prefix ends in extend25.liveplan.observe(frame). Pass the exact same
    sampler row (two slots, input, sequence, read_ended, external_gap) in
    row=, or retain it as prefix[-1]['gate_row']. Without that evidence,
    never promote a reconstructed clock to an executable request.
    """
    v = prefix[-1] if prefix else {}
    h = v.get('h')
    z = dict(allowed=False,request=False,source_h=h,first_h=None,last_h=None,
             recommended_h=None,direction=None,directions=[],reason='no_clock_row')
    if row is None:
        row = v.get('gate_row')
    if not row:
        return z
    now = row.get('read_ended')
    if (not _finite(now) or type(h) is not int or row.get('sequence')!=h or
            v.get('t')!=now or v.get('gap') is not False or row.get('external_gap') is not False or
            v.get('mode')!='combat' or len(row.get('slots') or [])!=2):
        return dict(z,reason='source_mismatch')
    if (len(prefix)>1 and (prefix[-2]['h']!=h-1 or not 0<now-prefix[-2]['t']<=.075)):
        return dict(z,reason='discontinuity')
    own,foe = row['slots']
    for side,raw in (('me',own),('foe',foe)):
        target = v.get(side) or {}
        elapsed = raw.get('animation_elapsed_seconds')
        if (raw.get('animation_internal_id') != target.get('id') or
                not _finite(elapsed) or not _finite(target.get('f')) or
                abs(target['f']-elapsed*_HZ)>.001 or target.get('valid') is not True or
                not _finite(target.get('hp')) or target['hp']<=0 or
                not all(_finite(target.get(k)) for k in ('x','z','y'))):
            return dict(z,reason='invalid_actor')
    if v['me']['id'] not in _LOCOMOTION or v['foe']['id'] not in _THREATS:
        return dict(z,reason='unsupported_locomotion_or_threat')
    state = row.get('input') or {}
    keys = set(state.get('held') or ())
    if (state.get('enabled') is not True or state.get('pending')!={} or
            keys!=set(v.get('held') or ()) or keys-{'w','a','s','d','space'} or
            any(state.get(k) or v.get(k) for k in ('commit','pending','guard_reset_commitment',
                'guard_reset_light','stop_light_pending','stop_light_commitment','guard_roll_walk'))):
        return dict(z,reason='control_busy')
    if (v['me'].get('lock') is not True or own.get('locked') is not True or
            (foe.get('local_id') is not None and own.get('lock_target_handle')!=foe['local_id'])):
        return dict(z,reason='target_not_locked')
    stamina = own.get('stamina_raw')
    maximum = own.get('max_stamina')
    if (not _finite(stamina) or not _finite(maximum) or not 0<stamina<=maximum or
            {'stamina','stamina_raw','max_stamina'}.intersection(own.get('read_errors') or {})):
        return dict(z,reason='resource_unknown_or_exhausted')
    mask = v.get('mask')
    if mask is not None and (len(mask)<14 or not mask[9] or not mask[13]):
        return dict(z,reason='upstream_mask')
    if abs(pos(v['foe'])-pos(v['me']))>8:
        return dict(z,reason='outside_retreat_scope')
    frames,cfg,table = warm_up()
    membership = observed_attack_animation(frames,foe,now=now)
    action = evaluate_action_windows(frames,own,now,request_lead_s=1/_HZ,
                                     light_request_lead_s=1/_HZ)['roll']
    timing = evaluate_roll_timing(frames,row,now,cfg)
    z.update(threat=membership['allowed'],cancel=action['allowed'],
             cancel_reason=action['reason'],timing=timing['allowed'],
             timing_source=timing.get('self_timing_source'),reason=timing['reason'])
    if not membership['allowed'] or not action['allowed']:
        return dict(z,reason='no_threat_or_no_dodge_window')
    if not timing.get('target_attack_windows') or not timing.get('predicted_mandatory_iframe_guarantee_bounds'):
        return z
    z.update(_directions(prefix,row,table))
    attack = timing['target_attack_windows'][0]
    protected = timing['predicted_mandatory_iframe_guarantee_bounds'][0]
    # Remaining real time until each end of the guaranteed full-coverage
    # interval, assuming unchanged locomotion, phase speed and sample rate.
    lo = (attack['end_at']-protected['guaranteed_end_at'])*_HZ
    hi = (attack['start_at']-protected['guaranteed_start_at'])*_HZ
    earliest = math.ceil(lo-1e-7)
    latest = math.floor(hi+1e-7)
    if earliest<=latest:
        z.update(first_h=h+earliest,last_h=h+latest,
                 recommended_h=h+math.floor((lo+hi)/2+.5),
                 slack_f=round(hi,4),coverage_start_f=round(lo,4))
    if not timing['allowed']:
        return z
    if not z['directions']:
        return dict(z,reason='no_legal_retreat_heading')
    # Recommendations never create eligibility; only the native gate does.
    return dict(z,allowed=True,request=bool(z['recommended_h'] is not None and
                                            z['recommended_h']<=h))
