"""V2227. Range advice for *new* ground attacks in the thrust mirror.

Use only the decision-local snapshot. Compare two envelopes on each active
frame: the target can stop after committed movement, or can continue the
motion already visible. This is a decision rule, not a future collision label.
All velocities are metres per 30 Hz TAE tick, positive towards the opponent.
"""
from __future__ import annotations

from math import copysign, hypot, isfinite
from typing import NamedTuple

from .duel_reach2225 import _LIMITS, _MOBILE, _TABLE
from .space_table import LIGHT, ROLL_L, RUN, RUN_H, RUN_L, Scene, _light, _val


class ReachAdvice(NamedTuple):
    # Neutral/stop light, sprint light, sprint heavy, melee Fire Spear start.
    block: tuple[bool, bool, bool, bool]
    risk: tuple[bool, bool, bool, bool]


_NONE = ReachAdvice((False,)*4, (False,)*4)
_SKILL = 884040000
SKILL_BUDGET = _LIMITS[LIGHT][0]
_LAG = _TABLE.lag
_RUN_SPEED = max(_TABLE.m['run_mpf'], _TABLE.m['back_run_mpf'])
# A single short displacement close to zero is poor evidence of approach.
_NOISE = .02
# Nine ticks as in the previous retreat check. Also test the full wind-up,
# but require stronger evidence before vetoing on that longer forecast.
_RETREAT_TICKS = 9.


def _envelope(move):
    a = _TABLE.a[move]
    pooled, reach = a['advance'], a['reach']
    forward = a.get('advance_forward', pooled)
    frames = range(*a['active'])
    peak = max(forward[k] + reach[k] for k in frames)
    slack = a['uncertainty']
    if move in _LIMITS:
        slack = _LIMITS[move][0] - peak
    elif LIGHT < move <= LIGHT + 50:
        # Combo curves contain no forward-stride split. Use the standing
        # thrust's measured last-frame split as an uncertainty allowance;
        # the pooled curve alone underestimates a verified second R1 hit.
        base = _TABLE.a[LIGHT]
        last = base['active'][1] - 1
        slack += max(0., base['advance_forward'][last] - base['advance'][last])
    return tuple((k, reach[k] + max(pooled[k], forward[k] + slack)) for k in frames)


_FRAMES = {i:_envelope(i) for i in (*range(LIGHT,LIGHT+51,10),ROLL_L,RUN_L,RUN_H)}
# Admission proxy only. Never attach projectile travel to the melee budget.
_FRAMES[_SKILL] = ((28., SKILL_BUDGET),)  # short press ~21 + 7 TAE frames


def _roll_projection(actor, phase, cosine, speed, side, t, *, other):
    data = _TABLE.rolls[actor]
    curve = data.get('travel_other',data['travel']) if other else data['travel']
    remaining = max(0., _val(curve, phase+t) - _val(curve, phase))
    # Roll labels are body-relative. A forward roll while facing away can
    # open the gap. The measured axis handles sideways rolls and roll-through.
    mag = hypot(speed, side)
    if phase >= 3. and mag > _NOISE:
        axis = speed / mag
    else:
        axis = cosine if actor==27110 else (-cosine if actor==27111 else 0.)
    return remaining * axis


def _lead(s, move, lag):
    if s.us in _TABLE.rolls:
        travel=_roll_projection(s.us,s.our_f,s.our_cos,s.our_speed,s.our_side,lag,other=False)
        # The curve ends at the roll attack gate, before the new request
        # necessarily takes effect. Carry only remaining observed drift over
        # the uncovered part of the input lag, never over the whole wind-up.
        end=len(_TABLE.rolls[s.us]['travel'])-1
        extra=max(0.,s.our_f+lag-end) if s.our_f<=end else 0.
        return travel+min(_RUN_SPEED,max(-_RUN_SPEED,s.our_speed))*extra
    if s.us in _TABLE.a:
        return _TABLE._me(s,lag)
    if move == LIGHT and s.us in _MOBILE:
        # Only the observed lead before the blade starts. Running attacks
        # already include their run-up; never add it twice.
        return min(_RUN_SPEED,max(0.,s.our_speed))*lag
    return 0.


def _target(s, opening):
    if s.enemy in _TABLE.rolls:
        return 'roll',0.
    if s.enemy in _TABLE.a:
        # The motion of a committed lunge is real. Do not extrapolate a
        # recovery's last velocity indefinitely after its first cancel gate.
        stop = min((v for v in _TABLE.gates(s.enemy,s.enemy_f).values()
                    if v is not None), default=0.)
        return 'attack',stop
    speed = min(_RUN_SPEED,max(-_RUN_SPEED,s.enemy_speed))
    if opening is not None:
        # The gap can shrink because *we* ran forward. Require independent
        # support for the target's progress, never credit our own charge twice.
        history = -opening - s.our_speed
        if history * speed <= 0.:
            speed = 0.
        else:
            speed = copysign(min(abs(speed),abs(history)),speed)
    return 'free',speed if abs(speed)>_NOISE else 0.


def _margins(s, move, target):
    kind, rate = target
    lag = (6.46 if s.us==RUN else 4.) if move==LIGHT and s.us in _MOBILE else _LAG
    if s.us in _TABLE.rolls:
        until_attack=_TABLE.gates(s.us,s.our_f)['attack']
        if until_attack is not None:
            lag=max(lag,until_attack)
    reach0 = _lead(s,move,lag) - s.distance
    static = moving = continued = -float('inf')
    for frame, budget in _FRAMES[move]:
        t = lag + frame
        margin = reach0 + budget
        if kind=='roll':
            margin += _roll_projection(s.enemy,s.enemy_f,s.enemy_cos,s.enemy_speed,
                                       s.enemy_side,t,other=True)
            # After a roll there is phase/position uncertainty. Keep borderline
            # catches inside the calibrated error without adding a second roll.
            margin += min(_TABLE.rolls[s.enemy]['uncertainty'],_TABLE.m['pre_projection_m'])
        elif kind=='attack':
            dt = min(t,rate)
            # The heading of a newly started lunge can still turn into lock.
            # Do not turn the first snapshot of facing into a distance veto.
            if s.enemy_f < 3.:
                curve = _TABLE.a[s.enemy]['advance']
                margin += max(0., _val(curve,s.enemy_f+dt)-_val(curve,s.enemy_f))
            else:
                margin += _TABLE._foe(s,dt)[0]
        static = max(static,margin)
        continued = max(continued,margin+max(-_RUN_SPEED,s.enemy_speed)*t)
        if kind=='free':
            margin += rate * (t if rate>0. else min(t,_RETREAT_TICKS))
        moving = max(moving,margin)
    return static,moving,continued


def reach_advice(s: Scene | None, *, height: float=0., opening_mpf: float | None=None,
                 reset_light: bool=False) -> ReachAdvice:
    """Advise all four branches; no change to turns, legal rolls or releases."""
    if (s is None or s.committed or s.distance<=0.
            or not all(map(isfinite, (s.distance,s.our_f,s.enemy_f,s.our_cos,s.enemy_cos,
                                      s.our_speed,s.enemy_speed,s.our_side,s.enemy_side,height)))
            or (opening_mpf is not None and not isfinite(opening_mpf))):
        return _NONE
    # Range is horizontal. A height difference, a stagger or a missing
    # animation must never let an obviously unreachable attack through.
    light = LIGHT if reset_light or s.us==RUN else _light(s.us)
    sprint_light = light if s.us in _TABLE.rolls or reset_light else RUN_L
    target = _target(s,opening_mpf)
    # Beyond nine ticks require observed retreat on both the current row
    # and the spacing history. Never carry hitstun, roll or a lunge forward
    # as if it were a voluntary sprint. No turn/heading gate on running R2.
    retreat = (s.enemy in _MOBILE and opening_mpf is not None and opening_mpf>_NOISE
               and target[1] < -_NOISE and s.our_speed+s.enemy_speed<0.)
    fast = retreat and -target[1]>=_TABLE.m['back_walk_mpf']-_NOISE*.5
    block, risk = [], []
    for move in (light,sprint_light,RUN_H,_SKILL):
        still, moving, continued = _margins(s,move,target)
        long_miss = retreat and continued < -1.e-6
        uncertainty = _TABLE.a[LIGHT if move==_SKILL else move]['uncertainty']
        outside = moving < -1.e-6 or (move==_SKILL and s.distance>SKILL_BUDGET)
        if fast and continued < -uncertainty:
            outside = True
        block.append(bool(outside))
        risk.append(bool(not outside and (still < -1.e-6 or long_miss)))
    return ReachAdvice(tuple(block),tuple(risk))


def _fallback(signals, obs):
    """Recover available fields without requiring a complete evasion scene."""
    c = lambda name: float(obs[signals.cols[name]])
    d = 20.*c('distance_over_20')
    def identity(index):
        token = float(obs[signals.tokens[index]])
        if token.is_integer() and 3<=token<len(signals.clock.ids):
            return signals.clock.ids[int(token)] or 0
        return 0
    def phase(who):
        if c(who+'_frame_phase_known')!=1:
            return None
        f = 90.*c(who+'_frame_phase_s_over_3')
        return f if 0.<=f<90. else None
    a,b = phase('self'),phase('enemy')
    us,enemy = identity(0),identity(1)
    # An unknown clock must not be read as the very first frame of a roll
    # or lunge. Keep the animation for branch selection with no residual.
    cos, other = 1.,1.
    advance = foe = side = lateral = 0.
    if c('facing_valid')==1:
        cos,other = c('self_toward_enemy'),c('enemy_toward_self')
        if (d>0. and c('velocity_valid')==1 and c('motion_feedback_valid')==1):
            sine = 20.*c('right_over_20')/d
            fwd,right = c('relative_forward_speed_over_15'),c('relative_right_speed_over_15')
            speed = c('self_speed_over_15')*.5
            advance = c('self_toward_enemy_speed_over_5')/6.
            side = max(0.,speed*speed-advance*advance)**.5
            foe = -.5*(fwd*cos+right*sine) - advance
            lateral = abs(.5*(right*cos-fwd*sine))
    return Scene(d,us,enemy,90. if a is None else a,90. if b is None else b,
                 cos,other,advance,foe,lateral,side)


def observation_advice(signals, observed, row) -> ReachAdvice:
    """For an individual archived or live local row from release Signals."""
    c = lambda name: float(observed[signals.cols[name]])
    if (c('maintenance_active')!=0 or not all(c(key)==1 for key in (
            'sample_present','self_valid','enemy_valid','position_valid','control_available',
            'control_state_observed','self_lock_observed','self_locked'))):
        return _NONE
    if row and row[0]:
        s,h,_=row[0]
    else:
        s,h=_fallback(signals,observed),5.*c('height_over_5')
    old = lambda key: float(observed[signals.cols[key]-2*signals.width])
    dt = old('age_fraction') * signals.clock.history_secs
    opening=None
    if .045<=dt<=.165 and old('position_valid')==old('sample_present')==1:
        opening=(s.distance-20.*old('distance_over_20'))/(dt*30.)
    reset=any(c(k)==1 for k in ('self_guard_reset_attack_ready','held_guard','self_guard_active'))
    return reach_advice(s,height=h,opening_mpf=opening,reset_light=reset)
