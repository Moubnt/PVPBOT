"""Running R2 at the edge of a chase, on the measured Fire Spear mirror.

The caller applies a veto only to a new optional running R2. A *_risk
result defers the thrust for another observation; it is not a miss label.
No result overrides roll availability, cancels a request or changes movement.
"""
from __future__ import annotations

from math import isfinite

from .duel_reach2225 import ReachDecision, _LIMITS, _MOBILE, _TABLE, judge_reach
from .space_table import LIGHT, RUN, RUN_H, Scene


_R2 = _TABLE.a[RUN_H]
_FIRST, _END = _R2['active']
_BACK = 27111
_ADV = _R2['advance_forward']
_SLACK = _LIMITS[RUN_H][0] - max(_ADV[i] + _R2['reach'][i] for i in range(_FIRST, _END))
_LIGHT_EDGE = max(_TABLE.a[LIGHT]['advance'][i] + _TABLE.a[LIGHT]['reach'][i]
                  for i in range(*_TABLE.a[LIGHT]['active']))


def _backroll(s: Scene, opening: float | None, old: ReachDecision) -> ReachDecision:
    # Only the back-roll curve can be used here. Front/side rolls can cut
    # across the attack axis. Unknown or late exit directions stay open.
    if (s.enemy_cos < .90 or s.our_cos < .78 or s.enemy_f < 1.5
            or s.enemy_f >= len(_TABLE.rolls[_BACK]['travel']) - 1
            or s.enemy_speed >= 0. or s.enemy_side > -s.enemy_speed):
        return old
    gates = _TABLE.gates(_BACK, s.enemy_f)
    if any(gates[k] is None for k in ('move', 'attack', 'dodge')):
        return old
    first_exit = min(gates[k] for k in ('move', 'attack', 'dodge'))
    free = gates['move']
    lo, _, hi = _TABLE._target(s, gates, True)
    # The roll-locked path and the subsequent free motion are separate.
    # Allow some error in both the blade envelope and roll travel. Compare
    # each blade frame with *that frame's* advance and remaining roll.
    error = _TABLE.rolls[_BACK]['uncertainty']
    best = walking = optimistic = float('-inf')
    for k in range(_FIRST, _END):
        t = k + _TABLE.lag
        axial, side = _TABLE._foe(s, t)
        if s.front_room is not None and s.distance - axial + error >= s.front_room:
            return old
        margin = _TABLE._margin(s, RUN_H, k, t, 0., _ADV, (axial, side))
        if max(t, lo) < min(t+1., hi) and margin >= -(_SLACK + error):
            return old  # possible contact after invulnerability, before next dodge
        best = max(best, margin)
        walking = max(walking, margin - _TABLE._walk(t-free, back=True))
        # Deliberately generous: ignore side offset, grant an immediate
        # reversal at the earliest exit, including a dash towards the blade.
        optimistic = max(optimistic, _R2['reach'][k] + _ADV[k] + _SLACK + error
                         - s.distance + axial + .33*max(0., t-first_exit))
    if optimistic < 0.:
        return ReachDecision(True, 'backroll_outside_envelope', optimistic, best)
    # Human game 2: the roll was almost over by the thrust, and even a
    # walk after the exit would clear it. Do not assume a future sprint.
    if (free < _FIRST + _TABLE.lag and hi <= _FIRST + _TABLE.lag
            and opening is not None and opening >= .05 and s.enemy_speed <= -.05
            and best < 0. and walking < -_R2['uncertainty']):
        return ReachDecision(True, 'backroll_exit_risk', walking, best)
    return old


def motion_gate(scene: Scene | None, move: int, *, height: float = 0.,
                opening_mpf: float | None = None) -> ReachDecision:
    """Same interface as judge_reach. All motion is observed, in m/TAE frame."""
    old = judge_reach(scene, move, height=height, opening_mpf=opening_mpf)
    s = scene
    if (old.block or move != RUN_H or s is None or s.us != RUN or s.committed
            or s.distance <= 2.90 or old.reason in ('outside_calibration', 'other_source')
            or not isfinite(s.delay) or s.delay < 0
            or (s.front_room is not None and not (isfinite(s.front_room) and s.front_room >= 0.))):
        return old
    if s.enemy == _BACK:
        return _backroll(s, opening_mpf, old)
    if s.enemy not in _MOBILE or s.distance <= _LIGHT_EDGE:
        return old
    # Our sprint may be hiding target motion in the relative gap. Use the
    # recent gap trend plus our own closing speed as a second observation.
    # Limit projection to nine ticks, as in V2225. Do not treat a sidestep
    # or a target facing us as a sustained outward run.
    if (s.enemy == RUN and s.enemy_cos <= -.90 and s.our_cos >= .78
            and s.enemy_speed <= -_TABLE.m['back_walk_mpf']
            and s.enemy_side <= -.5*s.enemy_speed and opening_mpf is not None):
        outward = min(-s.enemy_speed, s.our_speed+opening_mpf, _TABLE.m['back_run_mpf'])
        if outward >= _TABLE.m['back_walk_mpf']:
            predicted = s.distance + outward*9.
            if (predicted > _LIMITS[RUN_H][0]
                    and (s.front_room is None or predicted < s.front_room)):
                return ReachDecision(True, 'sprint_exit_risk',
                                     _LIMITS[RUN_H][0]-predicted, old.static_margin_m)
    # SpaceTable's heavy-turn warning starts below .65. Require both an
    # off-axis outward target and our own lateral travel above the blade's
    # half width during the two input + three early tracking ticks. Wait for
    # the next heading; never infer a miss merely from a diagonal input.
    if (s.our_cos < .65 and s.enemy_cos < 0. and s.enemy_speed < 0.
            and s.enemy_side >= abs(s.enemy_speed)
            and s.our_side*(_TABLE.lag+3.) > _R2['half_width']):
        return ReachDecision(True, 'oblique_turn_risk', None, old.static_margin_m)
    return old
