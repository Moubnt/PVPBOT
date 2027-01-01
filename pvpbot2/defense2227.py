"""V2227 mirror defense. Advice before sampling, never an input override.

The caller intersects roll with the *current* legal mask. The static risk of
stopping to thrust and the ability to escape on foot are separate questions.
Only stop-light has the extra brake commitment.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from math import hypot, sqrt
from pathlib import Path
from typing import NamedTuple

from .duel_reach2225 import _MOBILE, _SHORT
from .interrupt_guard2226 import (
    _CUT, _EARLY_SKILL_ARMOUR, _MAX_POISE, _SEPARATION, _TABLE, _consistent,
    contract as previous_contract,
)
from .space_table import IDLE, LIGHT, ROLL_L, RUN, RUN_H, RUN_L, Scene, _val


class DefenseAdvice(NamedTuple):
    roll: bool
    block: tuple[bool, bool, bool, bool]
    block_stop_light: bool


_CLEAR = (False,) * 4
_NONE = DefenseAdvice(False, _CLEAR, False)
_TRAVEL = {i: tuple(a[k] for k in ('advance','other_advance_forward','other_advance_back')
                   if k in a) for i,a in _TABLE.a.items() if i in _SHORT}
_BRAKE = (10026020, 10026030)
_STOP_FROM = (IDLE, RUN, *range(10020110,10020114), *_BRAKE)


@lru_cache(maxsize=1)
def contract() -> str:
    return sha256(Path(__file__).read_bytes()+bytes.fromhex(previous_contract())).hexdigest()


def _approach(observed, cols):
    """Last short-history bin. Never read the next frame or a remote input."""
    first, last = cols.get('sample_present'), cols.get('last_action_age_over_3')
    if first is None or last is None or not first > last-first > 0:
        return None
    width = last-first+1
    try:
        def old(k):
            ix = cols[k]
            if not first <= ix <= last:
                raise ValueError(k)
            return float(observed[ix-width])

        # A clock restart and an attack that was not visible on the previous
        # sample are both excluded. The 31-bin layout is the V2226 contract.
        if (not all(old(k)==1 for k in ('sample_present','enemy_valid','position_valid',
                    'facing_valid','self_locked','self_lock_observed','enemy_frame_phase_known'))
                or not .01 <= old('age_fraction') <= .065
                or observed[cols['animation_history_29_enemy_animation_internal_id_valid']]!=1
                or observed[cols['animation_history_30_enemy_internal_restarted']]!=0
                or observed[cols['animation_history_29_enemy_animation_internal_id_token']]
                   != observed[cols['animation_history_30_enemy_animation_internal_id_token']]):
            return None
        return old('distance_over_20')*20., old('enemy_toward_self'), old('enemy_frame_phase_s_over_3')*90.
    except (ValueError, IndexError, KeyError, TypeError):
        return None


def _stop_risk(s, observed, cols):
    """A visible turning R1 can still track a neutral sprint stop.

    This is a narrow decision about entering a delay, not a declaration
    that the opponent will necessarily hit an opponent who keeps moving.
    """
    if s.us not in _STOP_FROM or s.enemy != LIGHT or s.enemy_f < 1. or s.our_side > .12:
        return False
    prev = _approach(observed, cols)
    if prev is None:
        # A stationary brake can see the beginning of the thrust between
        # history bins. Only trust a clearly incoming, forward-bearing blade.
        if not (s.us in _BRAKE and abs(s.our_speed)<.02 and s.our_side<.02
                and s.enemy_speed>.08 and s.enemy_cos>.70 and s.enemy_side<.12):
            return False
        closing = s.enemy_speed
    else:
        d, facing, phase = prev
        closing = d - s.distance
        if not (0. <= phase < s.enemy_f <= phase+3.1 and .025 <= closing <= .65
                and -1.001 <= facing <= 1.001 and .1 < d < 8.):
            return False
        aligning = s.enemy_cos >= .50 or (s.enemy_cos >= -.25 and s.enemy_cos-facing >= .12)
        if not aligning or s.our_speed + s.enemy_speed < -.02:
            return False
    # V2226 trigger calibration (stop_light source_to_animation_s).
    if s.us in _BRAKE:
        if s.our_f < 3.-.001:
            return False
        lag = .0836
    elif s.us == IDLE:
        lag = .05
    else:
        lag = .21 if observed[cols['held_space']]==1 else .09
    first = 30.*lag + _TABLE.a[LIGHT]['active'][0]
    a = _TABLE.a[LIGHT]
    # At most one additional observed displacement, inside the measured
    # uncertainty. Do not extrapolate closure through the entire wind-up.
    margin = min(closing, a['uncertainty'])
    for k in range(*a['active']):
        dt = k - s.enemy_f
        if dt + 1. >= first:
            continue
        advance = max(curve[k]-_val(curve,s.enemy_f) for curve in _TRAVEL[LIGHT])
        our_step = _val(a['advance'], dt - 30.*lag)*max(0.,s.our_cos)
        if s.distance <= a['reach'][k] + advance + margin + our_step:
            return True
    return False


def _escape_contact(s, charged):
    """Earliest robust contact even with immediate retreat at the move gate."""
    if s.enemy_cos < .94 or s.our_side > .095 or s.enemy_side > .12:
        return None
    free_at = 0. if s.us in _MOBILE else _TABLE._our_gates(s.us,s.our_f)['move']
    if free_at is None:
        return None
    a = _TABLE.a[s.enemy]
    curves = _TRAVEL[s.enemy]
    origins = [_val(curve,s.enemy_f) for curve in curves]
    sine = sqrt(max(0.,1.-s.enemy_cos*s.enemy_cos))
    # An already retreating player can continue instantly. A new backwards
    # direction cannot take effect before the table's motion input lead.
    retreating = s.our_speed < -.015
    delay = 0. if retreating else _TABLE.m['motion_input_frames']
    for k in range(*a['active']):
        dt = k - s.enemy_f
        travel = [curve[k]-start for curve,start in zip(curves,origins)]
        walk = _TABLE._walk(dt-max(delay,free_at),back=True,running=charged or s.us==RUN)
        walk += max(0.,-_TABLE._me(s,min(dt,free_at)))
        back = max(walk,-s.our_speed*dt)
        side = max(map(abs,travel))*sine + dt*s.our_side
        if side > a['half_width']:
            continue
        gap = s.distance + back - min(travel)*s.enemy_cos
        if gap < -.15:
            # A head-on running thrust meets the player capsule. Projecting
            # a free-space curve through it would put its victim behind it.
            if not (s.enemy==RUN_H and s.enemy_cos>=.985 and s.enemy_side<.055
                    and s.our_side<.055 and s.enemy_speed>=-.02 and s.distance<=2.):
                continue
            gap = 1.
        if hypot(gap,side)+a['uncertainty'] < a['reach'][k]:
            return dt
    return None


def defense_advice(s: Scene | None, *, height, charged, observed, cols) -> DefenseAdvice:
    """Return roll eligibility, new attack vetoes and neutral-stop R1 risk.

    The four ordinary vetoes use the V2226 order (Light, running Light,
    running Heavy, new Skill). Never act on an uncertain cancellation.
    """
    if (s is None or s.committed or s.enemy not in _SHORT
            or not (.1 < s.distance < 8. and abs(height)<=.08 and 0<=s.our_f<90
                    and abs(s.our_cos)<=1.001 and abs(s.enemy_cos)<=1.001
                    and abs(s.our_speed)<=.33 and abs(s.enemy_speed)<=.33
                    and 0<=s.our_side<=.20 and 0<=s.enemy_side<=.20)):
        return _NONE
    lo,hi = _TABLE.a[s.enemy]['active']
    if not 0 < s.enemy_f < lo or not _consistent(s,observed,cols,lo,hi):
        return _NONE
    try:
        if (observed[cols['self_stamina_raw_valid']]!=1
                or not 0 < observed[cols['self_stamina_raw_fraction']] <= 1.
                or observed[cols['held_space']] not in (0,1)):
            return _NONE
    except (KeyError,IndexError,TypeError):
        return _NONE
    if s.us not in _MOBILE and not _TABLE._known(s.us):
        return _NONE
    roll = s.us in _TABLE.rolls
    if roll and any(a<=s.our_f<b for a,b in _TABLE.rows[s.us]['iframes']):
        return _NONE
    contact = _escape_contact(s,charged)
    if _CUT.get(s.enemy,0.) <= _MAX_POISE:
        return DefenseAdvice(contact is not None, _CLEAR, False)
    stop = _stop_risk(s,observed,cols)
    if contact is None:
        return DefenseAdvice(False,_CLEAR,stop)
    if s.us in _TABLE.a:
        # Veto only a fresh buffered follow-up, never the original attack.
        # A hit that is already unavoidable cannot be called a saved hit.
        own = _TABLE.a[s.us]
        if s.our_f<own['active'][1] or not LIGHT<=s.us<LIGHT+50:
            return DefenseAdvice(True,_CLEAR,stop)
        successor = _TABLE.a[s.us+10]['active'][0]
        return DefenseAdvice(True,(contact+_SEPARATION<successor,False,False,False),False)
    if s.us not in _MOBILE:
        ready = _TABLE.gates(s.us,s.our_f)['attack']
        if ready is None or ready>_TABLE.lag:
            return DefenseAdvice(True,_CLEAR,stop)
    moves = (ROLL_L if roll else LIGHT, ROLL_L if roll else RUN_L, RUN_H)
    startup = tuple(_TABLE.a[i]['active'][0] for i in moves)+(_EARLY_SKILL_ARMOUR,)
    block = tuple(contact+_SEPARATION < first and (not roll or j<2)
                  for j,first in enumerate(startup))
    return DefenseAdvice(True,block,stop or block[0])
