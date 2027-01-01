"""V2225 optional pre-commit reach check for the flat Fire Spear mirror.

The caller supplies the *actual conditional attack animation*, not a button.
Only consider a new, discretionary request. Never use this to revoke an
accepted action, a release, a buffered combo, a dodge or a guard reset.
The result is a conservative distance estimate, never a hit label.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from .space_table import FREE, LIGHT, ROLL_L, RUN, RUN_H, RUN_L, Scene, SpaceTable, _val


@dataclass(frozen=True, slots=True)
class ReachDecision:
    block: bool
    reason: str
    margin_m: float | None = None
    static_margin_m: float | None = None


# Keep the helper independent of policy classes and PyTorch. Same grounded
# whitelist as ground30_v2.MOBILE, including the two known sprint transitions.
_MOBILE = frozenset(FREE | {10026020, 10026030, 10022200,
                            *range(10020010, 10020014), *range(10022100, 10022104)})


def _calibration():
    table = SpaceTable()
    limits = {}
    for move in (LIGHT, RUN_H, RUN_L, ROLL_L):
        a = table.a[move]
        # Use V13's measured forward envelope with its existing slack for
        # running R2 and regular R1. Keep at least the pooled envelope but
        # don't add the same margin twice. Movement during a running attack
        # is already included; only sum blade and advance on the same frame.
        forward = a.get('advance_forward', a['advance'])
        reach = max(forward[i] + a['reach'][i] for i in range(*a['active']))
        pooled = max(a['advance'][i] + a['reach'][i] for i in range(*a['active']))
        # For running and rolling R1 retain the table's own uncertainty.
        slack = {RUN_H: .24, LIGHT: .28}.get(move, a['uncertainty'])
        limits[move] = (max(reach + slack, pooled), a['active'][1] - 1 + 4)
    rolls = {i: tuple(r['travel']) for i, r in table.rolls.items()}
    return MappingProxyType(limits), MappingProxyType(rolls)


_LIMITS, _ROLLS = _calibration()

# Short, single-contact attacks only. Jump, long hitboxes and bullets have
# separate permission paths that do not establish whole-window coverage.
_SHORT = frozenset({*range(LIGHT, LIGHT + 51, 10), RUN_L, RUN_H, ROLL_L})
_TABLE = SpaceTable()


def trapped_in_reach(s: Scene | None, *, height: float, charged: bool) -> bool:
    """Distance condition only, for the calibrated mirror duel.

    A hard roll also requires the independent environment permission on this
    exact sample. Test contact on the same frame for all credible opponent
    starts. Allow immediate retreat when free, including a pre-charged sprint.
    """
    if (s is None or s.enemy not in _SHORT or s.committed
            or not (.1 < s.distance < 8 and abs(height) <= .08
                    and .93 <= s.enemy_cos <= 1.001 and abs(s.our_cos) <= 1.001
                    and 0 <= s.our_f < 90 and 0 <= s.our_side <= .095
                    and 0 <= s.enemy_side <= .115 and abs(s.our_speed) <= .33
                    and abs(s.enemy_speed) <= .33)):
        return False
    a = _TABLE.a[s.enemy]
    lo, hi = a['active']
    if not 0 <= s.enemy_f < lo:
        return False
    if s.us in _MOBILE:
        free_at = 0.
    else:
        if not _TABLE._known(s.us):
            return False
        free_at = _TABLE._our_gates(s.us,s.our_f)['move']
        if free_at is None:
            return False
    curves = [a[k] for k in ('advance','other_advance_forward','other_advance_back') if k in a]
    for k in range(lo, hi):
        t = k - s.enemy_f
        # Escape at the first available frame. Do not count any forced
        # forward motion of our own as evidence that we are trapped.
        back = _TABLE._walk(t-free_at, back=True, running=bool(charged or s.us==RUN))
        back += max(0., -_TABLE._me(s,min(free_at,t)))
        if s.our_speed < 0:
            back = max(back, -s.our_speed*t)
        travel = min(xs[k]-_val(xs,s.enemy_f) for xs in curves)
        gap = s.distance + back - travel*s.enemy_cos
        lateral = abs(travel)*max(0.,1.-s.enemy_cos**2)**.5 + t*s.our_side
        if (lateral <= a['half_width'] and gap >= -.15
                and a['reach'][k] - (gap**2+lateral**2)**.5 > a['uncertainty']):
            return True
    return False


def judge_reach(scene: Scene | None, move: int, *, height: float = 0.,
                opening_mpf: float | None = None) -> ReachDecision:
    """Positive speed means closing, positive opening_mpf means gap growing.

    All rates are metres per 30 Hz TAE frame. opening_mpf is optional recent
    spacing history, e.g. ground30_v1.EdgeAdapter's widening, never a future
    observation. Margins include slack. None means the attack was not judged.
    """
    if move in (884040000, 884040001):
        # Bullet 200002211/210 travels nominally 22/17 m from its own origin.
        # No verified actor-centre limit. Keep the existing buff/FP constraints.
        return ReachDecision(False, 'flame_projectile')
    if move not in _LIMITS:
        return ReachDecision(False, 'unmapped_attack')
    s = scene
    if s is None or s.committed:
        return ReachDecision(False, 'no_free_choice')
    if not (0.1 < s.distance < 12. and abs(height) <= .08
            and 0 <= s.our_f < 90 and 0 <= s.enemy_f < 90
            and abs(s.our_cos) <= 1.001 and abs(s.enemy_cos) <= 1.001
            and abs(s.our_speed) <= .33 and abs(s.enemy_speed) <= .33
            and abs(s.our_side) <= .33
            and abs(s.enemy_side) <= .33
            and (opening_mpf is None or isfinite(opening_mpf))):
        return ReachDecision(False, 'outside_calibration')
    if s.enemy in _ROLLS:
        # The target's committed path and the time of its exit determine a
        # roll catch. Current centre distance alone must not veto it.
        return ReachDecision(False, 'roll_catch')
    if s.enemy not in _MOBILE:
        return ReachDecision(False, 'other_motion')

    reach, horizon = _LIMITS[move]
    if move == ROLL_L:
        if s.us not in _ROLLS or s.our_f < 3:
            return ReachDecision(False, 'unconfirmed_roll')
        # Give even a side roll all its remaining travel as potential closing.
        # The attack curve starts at the thrust, not at the dodge request.
        xs = _ROLLS[s.us]
        reach += max(0., max(xs) - _val(xs, s.our_f))
    elif s.us not in _MOBILE:
        return ReachDecision(False, 'other_source')
    elif move == LIGHT:
        # V13 allows four ticks of pre-swing movement. A sprint stop-light
        # has a longer input lead (SpaceTable._plans).
        lead = 6.46 if s.us == RUN else 4.
        reach += lead * max(0., s.our_speed)

    static = reach - s.distance
    if s.enemy_speed > 0:
        # V13 gives an incoming target the whole interval to close the gap.
        margin = static + horizon * s.enemy_speed
        return ReachDecision(margin < 0, 'beyond_closing' if margin < 0 else 'closing',
                             margin, static)
    if static < 0:
        return ReachDecision(True, 'outside_static', static, static)

    # Extend V1's already-opening check with V16's short extrapolation, not
    # the entire swing. Do not punish turns, side crosses or a chase that is
    # actually gaining ground. A real retreat can still reverse afterwards.
    opening = -(s.our_speed + s.enemy_speed) if opening_mpf is None else opening_mpf
    if (s.enemy_speed <= -.05 and opening >= .05 and s.our_cos >= .78
            and abs(s.enemy_cos) >= .90
            and abs(s.enemy_side) <= -s.enemy_speed and move != ROLL_L):
        outward = min(.20, -s.enemy_speed, opening) * min(9., .4 * horizon)
        margin = static - outward
        return ReachDecision(margin < 0, 'opening_short' if margin < 0 else 'opening',
                             margin, static)
    return ReachDecision(False, 'within_allowance', static, static)
