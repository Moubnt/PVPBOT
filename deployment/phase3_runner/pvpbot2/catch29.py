"""Pressure branch only. Optional catch preferences on an already visible roll.

No future states or IO. The caller still intersects preferences with the
actual conditional tactic mask. They never imply an input commitment.
"""
from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from .catch28 import Catch, advise as measured
from .space_table import IDLE, RUN

if TYPE_CHECKING:
    from .extend27_policy import Snapshot


_NONE = Catch(0., 0.)
_WALK = frozenset(range(10020110, 10020114))
_FORWARD = frozenset(('space', 'w'))
_DIAGONAL = (frozenset(('space', 'w', 'a')), frozenset(('space', 'w', 'd')))


def advise(snapshot: Snapshot | None, stamina_fraction: float | None) -> Catch:
    """Light and running-heavy hints in [0,1]. Only measured strips get 1.

    Movement is in metres per TAE frame. Phase is observed at the decision,
    not at the start of our attack. There is no chase if we still have to
    start sprinting, and no ordinary R1 cue during an ongoing R1 chain.
    """
    known = measured(snapshot, stamina_fraction)
    if known.light or known.heavy or snapshot is None or stamina_fraction is None:
        return known
    s, height, held = snapshot
    if s.enemy not in (27110, 27111, 27112):
        return _NONE
    if not (not s.committed and 0. < stamina_fraction <= 1. and abs(height) <= .10
            and 0. <= s.enemy_f <= 3.55 and isfinite(s.our_f) and s.our_f >= 0.
            and .94 <= s.our_cos <= 1.001 and .60 <= s.enemy_cos <= 1.001
            and 0. <= s.our_side <= .13 and 0. <= s.enemy_side <= .36):
        return _NONE
    f, d = s.enemy_f, s.distance
    st = stamina_fraction * 135. + 1e-5
    if s.enemy == 27111:
        # Rear roll. R2's first active frame is 16, and the foe can attack
        # at 20. Late launches/standing starts lose most or all overlap.
        if (s.us != RUN or st < 35. or s.our_cos < .965 or s.enemy_cos < .94
                or not (.82 <= d <= 2.90 and -.18 <= s.enemy_speed <= .025)):
            return _NONE
        if held == _FORWARD:
            close = d <= 1.10
            if not (abs(height) <= .08 and s.our_side <= .045 and s.enemy_side <= .065
                    and (0. if close else .115) <= s.our_speed <= .225):
                return _NONE
            # The intermediate strip lies between two lab bands. B 005,
            # 013 and 022 support it. B 014 did not confirm the animation.
            if f <= .55:
                return Catch(0., .48 if 1.10 < d <= 2.10 else .30)
            if f <= 1.05 and d <= 1.65 and s.our_cos >= .985 and s.enemy_cos >= .98:
                return Catch(0., .18)
        elif (held in _DIAGONAL and f <= .55 and 1.5 <= d <= 2.25
              and .13 <= s.our_speed <= .215 and s.our_side <= .115
              and s.enemy_side <= .135 and s.enemy_cos >= .97 and s.enemy_speed <= -.025):
            # H5115 confirmed WA at 2.014 m. WD is an unconfirmed reflection.
            return Catch(0., .26 if 'a' in held else .13)
        return _NONE
    if abs(height) > .08:
        return _NONE
    if s.enemy == 27112:
        # H1139: a real standing R1 from a low-stamina walk, not a
        # sprinting R1. Do not generalize the animation mapping to a
        # fresh sprint, a retreating side-step or the opposite roll.
        if (s.us in _WALK and held in _DIAGONAL and 1. <= st < 7.
                and 2.45 <= f <= 3.05 and .85 <= d <= 1.32 and .97 <= s.our_cos
                and .04 <= s.our_speed <= .105 and -.18 <= s.enemy_speed <= .04
                and .10 <= s.enemy_side <= .36):
            return Catch(.18, 0.)
        return _NONE
    if not (st >= 24. and s.enemy_cos >= .95 and .055 <= s.enemy_speed <= .28
            and s.our_side <= .035 and s.enemy_side <= .035):
        return _NONE
    if s.us == 884040001:
        # First legal ordinary R1 near the exit of Flame Spear. The local
        # attack mask is essential. F4 can already cross the enemy F20 gate.
        if (27.95 <= s.our_f <= 28.55 and 2.95 <= f <= 3.55 and 1.50 <= d <= 3.10
                and abs(s.our_speed) <= .025 and s.enemy_speed <= .16 and s.our_cos >= .95):
            return Catch(.40, 0.)
        return _NONE
    # Forward roll. A compact projection of the two measured B/D/U2
    # station bands, only with small radial motion. No roll-direction
    # prediction, no decision while recovering from another attack.
    if (.48 <= f <= 2.55 and 3.40 <= d <= 4.45 and 3.90 <= d+.20*f <= 4.50
            and .975 <= s.our_cos and .965 <= s.enemy_cos):
        if s.us == IDLE and not (held - {'space'}) and abs(s.our_speed) <= .025:
            return Catch(.34, 0.)
        if (s.us in _WALK and 'space' not in held and not held.intersection(('a','s','d'))
                and -.015 <= s.our_speed <= .09):
            return Catch(.18, 0.)
    return _NONE

