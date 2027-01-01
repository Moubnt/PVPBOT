"""Opening R1 escape risk on the flame-spear mirror. No mask or key changes.

Input is a WindowAdapter Snapshot, never a future hit, a player label or a
buffered input read from the other game. The caller must require the legal
neutral R1 branch, including the action-specific direction/sprint mask.
"""
from __future__ import annotations
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import NamedTuple

from .first_light_guide import FirstLightGuide
from .space_table import LIGHT, ROLL_L, RUN_H, RUN, IDLE, FREE, _val
from .spatial_precision import Route

HURT = (5000, 5001, 5002)
BACK = 10020111
FORWARD = 10020110
NONE = (0., 0.)


@lru_cache(maxsize=1)
def _guide():
    return FirstLightGuide()


class Estimate(NamedTuple):
    source: str
    target: str
    onset: float
    earliest: float
    move: float
    observed: bool
    hold_margin: float
    fast_margin: float
    move_margin: float
    react150_margin: float | None
    advice: tuple[float, float]


class Escape28:
    """Two exclusive levels of R1 escape risk. Silence is not proof of a hit."""
    feature_names = ('r1_escape_strong28', 'r1_escape_weak28')

    def __init__(self):
        self.digest = sha256(Path(__file__).read_bytes() + bytes.fromhex(_guide().digest)).hexdigest()

    @staticmethod
    def features(state):
        e = Escape28.estimate(state)
        return NONE if e is None else e.advice

    @staticmethod
    def estimate(state):
        if state is None:
            return None
        s, height, keys = state
        if (s.committed or s.us not in (*HURT, IDLE, BACK, FORWARD)
                or s.enemy not in (*FREE, LIGHT, ROLL_L, RUN_H, *HURT)):
            return None
        if not (all(map(isfinite, (s.distance, s.our_f, s.enemy_f, s.our_cos, s.enemy_cos,
                s.our_side, s.enemy_side, s.our_speed, s.enemy_speed, height)))
                and abs(height) <= .08 and .80 <= s.distance <= 5.0
                and .94 <= s.our_cos <= 1.001 and abs(s.enemy_cos) <= 1.001
                and (s.enemy_cos >= .90 or
                     (s.enemy == RUN and s.enemy_cos <= -.90 and s.enemy_speed <= -.06))
                and 0 <= s.our_side <= .07 and 0 <= s.enemy_side <= .07
                and abs(s.our_speed) <= .27 and abs(s.enemy_speed) <= .27
                and min(s.our_f, s.enemy_f) >= 0):
            return None
        g = _guide()
        ph = g.ph
        c = ph.c
        if s.us in HURT:
            # Attack cancel opens at F7. Earliest sampled input has one frame
            # of lead; verified historical request -> animation is ~2 TAE.
            gate = ph.legacy.gates(s.us, s.our_f)['attack']
            if gate is None or gate > 1.05 or s.our_f > 10.05:
                return None
            style, lag, slip = 'stun', max(2., gate), 0.
        else:
            # Running light, active chain and rolling attacks are distinct
            # moves. Do not promote a sprint to a neutral R1 by assumption.
            if s.us != IDLE and ('space' in keys and keys.intersection(('w','a','s','d'))):
                return None
            style, lag, slip = g._brake({'me': {'id': s.us}, 'held': keys})
        target = s.enemy
        age = earliest = move = 0.
        residual = (0.,)
        observed = False
        if target in FREE:
            if s.enemy_speed > .04:
                return None
            observed = target == RUN and s.enemy_speed <= -.06
            kind = 'running_out' if observed else 'available'
            if observed:
                age = 9. if s.enemy_speed <= -.155 else min(8., max(1., s.enemy_f + 1.))
        else:
            gates = ph.legacy.gates(target, s.enemy_f)
            move = gates['move']
            if move is None:
                return None
            if target in HURT:
                earliest = move
                kind = 'enemy_stun'
            else:
                if s.enemy_f < ph.a[target]['active'][1] - .001:
                    return None
                # Earliest prepared cancellation is conditional. Actual move
                # cancellation is checked separately, not equated with guard.
                earliest = min(move, max(0., c['release'][str(target)] - s.enemy_f))
                residual = ph.a[target]['advance']
                kind = 'enemy_recovery'
        a = ph.a[LIGHT]
        def best(wait, moving):
            route = Route('hot' if moving else 'stay', 0j, 1+0j, wait, age, None,
                          residual, s.enemy_f, c['hot_curve'], c['run'], c['walk'], 0., 1.)
            # Most favourable on-axis overlap over ALL four TAE samples.
            # Even negative clearance here is conditional on continuing out.
            return max(slip + a['advance'][k] + a['reach'][k]
                       - s.distance - route.displacement(lag + k)
                       for k in range(*a['active']))
        stay = best(earliest, False)
        fast = best(earliest, True)
        regular = fast if earliest == move else best(move, True)
        # C sweep: reaction starts after visible attack, not after keydown.
        react = best(lag + 4.5, True) if target == IDLE else None
        advice = NONE
        if (target == RUN and observed and fast <= -.38 and s.distance >= 2.6
                and (s.enemy_cos <= -.90 or s.enemy_speed <= -.13)
                and s.enemy_side <= .04 and s.our_cos >= .97):
            advice = (1., 0.)
        elif (style == 'stun' and target in (LIGHT, ROLL_L, RUN)
              and s.enemy_side <= .05 and s.our_cos >= .97
              and ((s.distance >= 2. and fast <= -.18)
                   or (target == LIGHT and s.enemy_f >= 21. and s.distance >= 1.80
                       and fast <= -.35))):
            advice = (0., 1.)
        elif (s.us == IDLE and target == IDLE and not keys.intersection(('w','a','s','d'))
              and abs(s.our_speed) <= .02 and -.03 <= s.enemy_speed <= .003
              and s.our_cos >= .97 and s.enemy_cos >= .94
              and s.our_side <= .035 and s.enemy_side <= .035
              and 2.60 <= s.distance <= 4.05 and react is not None and react <= -.12):
            advice = (0., 1.)
        return Estimate(style, kind, lag, earliest, move, observed, stay, fast, regular, react, advice)

