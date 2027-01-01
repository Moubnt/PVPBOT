"""Instant attack preferences in measured, already visible roll windows.

The caller supplies the WindowAdapter snapshot and the actor's current raw
stamina fraction in the 135-stamina mirror. Keep the actual conditional
action mask, roll priority and selected movement branch in the policy.
No attack queue, prediction of a buffered dodge, or fallback movement.
"""
from __future__ import annotations

from math import isfinite
from typing import NamedTuple, TYPE_CHECKING

from .space_table import IDLE, RUN

if TYPE_CHECKING:
    from .extend27_policy import Snapshot


class Catch(NamedTuple):
    light: float
    heavy: float


_NONE = Catch(0., 0.)
_LIGHT = Catch(1., 0.)
_HEAVY = Catch(0., 1.)
_SPRINT = frozenset(('w', 'space'))


def advise(state: Snapshot | None, stamina_fraction: float | None) -> Catch:
    """Return R1 / running R2 indicators for this decision only.

    Distances are metres. Speeds are signed metres per TAE frame along
    the line of centres (positive toward the opponent). F is 30 Hz.
    No signal outside the measured strips or on missing observations.
    """
    if state is None or stamina_fraction is None:
        return _NONE
    s, height, held = state
    if s.enemy not in (27110, 27111):
        return _NONE
    if (s.committed or not (0. < stamina_fraction <= 1. and abs(height) <= .08
            and .985 <= s.our_cos <= 1.001 and .94 <= s.enemy_cos <= 1.001
            and 0. <= s.our_side <= .035 and 0. <= s.enemy_side <= .055
            and isfinite(s.our_f) and s.our_f >= 0.)):
        return _NONE
    # Measured costs 11 (standing R1), 22 (running R2). Keep 12 points
    # for a subsequent roll and one extra point for the sprint transition.
    reserve = stamina_fraction * 135. + 1e-5
    f, d = s.enemy_f, s.distance
    if s.enemy == 27110:
        # D 005/016/025/038. The opponent moves toward us. The distances
        # are at the actual R1 request, not where the roll was initiated.
        early = .48 <= f <= 1.05 and 4.00 <= d <= 4.45
        late = 1.45 <= f <= 2.55 and 3.40 <= d <= 4.00
        # U2 000: F0.5 at 4.39 m, only .070 m/frame on the initial
        # position sample. No evidence for slower motion on later frames.
        minimum = .065 if early else .09
        if (s.us == IDLE and not held and (early or late) and reserve >= 24.
                and abs(s.our_speed) <= .025 and minimum <= s.enemy_speed <= .28
                and s.enemy_cos >= .97 and s.enemy_side <= .04):
            return _LIGHT
        return _NONE
    if (s.us != RUN or held != _SPRINT or reserve < 35.
            or not (0. <= f <= .55)):
        return _NONE
    # R2 central trials. At shoulder contact collision can nearly suppress
    # both radial velocities even though W + sprint and RUN are active.
    close = (.82 <= d <= 1.08 and s.enemy_cos >= .98
             and s.enemy_side <= .035 and 0. <= s.our_speed <= .215
             and -.16 <= s.enemy_speed <= .025)
    # D straight sprint. Do not bridge the unverified distance gap.
    chase = (2.10 <= d <= 2.90 and .13 <= s.our_speed <= .215
             and -.16 <= s.enemy_speed <= -.035)
    return _HEAVY if close or chase else _NONE

