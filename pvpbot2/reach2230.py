"""Distance-only admission for new V2230 melee requests.

Scene velocities use metres per 30 Hz animation frame, positive towards the
other player. The thresholds are decision limits, not measured hit labels.
Timing, stamina, legality and the choice among allowed moves live elsewhere.
"""
from __future__ import annotations

from dataclasses import replace
from math import copysign, hypot, inf, isfinite
from typing import NamedTuple

from .melee_hurt_scope import SHARED_HURT_LIFECYCLE_IDS
from .reach2227 import _fallback
from .space_table import LIGHT, ROLL_L, RUN, RUN_H, RUN_L, Scene, SpaceTable, _light, _val


T = SpaceTable()
_EPS = 1.e-6  # distance_over_20 is stored as float32
_SECOND = LIGHT + 10


def _strikes(move):
    row = T.a[move]
    advance = row.get('advance_forward', row['advance'])
    # The running attack's own propulsion is included exactly once, paired
    # with the blade extension at that very frame, including the last tick.
    raw = [(k, advance[k] + row['reach'][k]) for k in range(*row['active'])]
    peak = max(r for _, r in raw)
    # Ordinary and rolling R1 have agreed absolute caps. Shift the curve to
    # that peak, rather than stacking another 40 cm on those two caps.
    cap = {LIGHT: 4.40, ROLL_L: 4.05}.get(move, peak + .40)
    return tuple((k, round(r + (cap - peak), 7)) for k, r in raw)


STRIKES = {m: _strikes(m) for m in (LIGHT, ROLL_L, RUN_L, RUN_H)}
LIMITS = {m: max(r for _, r in ticks) for m, ticks in STRIKES.items()}
LIMITS[_SECOND] = 3.45


class ReachAdvice(NamedTuple):
    """True means the corresponding new attack is out of range."""
    light: bool
    run_light: bool
    run_heavy: bool
    stop_light: bool
    reset_light: bool


def scene_from_observation(sig, r, q) -> Scene:
    """Decode one local policy sample, including rows without a valid clock.

    The normal decoder already reconstructs the opponent's own velocity.
    The legacy fallback exposes relative transverse speed instead. Recover
    a lower bound for the opponent's component without inventing its sign.
    """
    if q and q[0]:
        return q[0][0]
    s = _fallback(sig, r)
    def col(k):
        return float(r[sig.cols[k]])
    if (s.distance <= 0. or col('velocity_valid') != 1.
            or col('motion_feedback_valid') != 1. or col('facing_valid') != 1.):
        return s
    own, side = s.our_speed, s.our_side
    # The feedback projection clips at 5 m/s while the magnitude retains
    # full sprint speed. Mirror the normal decoder on a directional sprint.
    if abs(col('self_toward_enemy_speed_over_5')) == 1. and s.us == RUN:
        x = col('held_w') - col('held_s')
        z = col('held_d') - col('held_a')
        mag = .5 * col('self_speed_over_15')
        sine = 20. * col('right_over_20') / s.distance
        radial = mag * (x * s.our_cos + z * sine) / max(1., hypot(x, z))
        if own * radial > 0. and abs(radial) > abs(own):
            own = copysign(min(mag, abs(radial)), own)
            side = max(0., mag*mag - own*own)**.5
    return replace(s, our_speed=own, our_side=side,
                   enemy_speed=s.enemy_speed + s.our_speed - own,
                   enemy_side=abs(s.enemy_side - side))


def _startup(s, stop, reset):
    if stop:
        # Measured sprint-to-neutral, or the four-frame transition from walk.
        return 6.46 if s.us == RUN else 4.
    if reset:
        # A Guard intent can be selected well before the Block gate. At the
        # actual light pulse the caller can instead pass the remaining lag.
        block = T.gates(s.us, s.our_f)['block'] or 0.
        return max(T.lag, block) + T.lag
    if s.us in T.rolls or s.us in T.a or s.us in SHARED_HURT_LIFECYCLE_IDS:
        return max(T.lag, T.gates(s.us, s.our_f)['attack'] or 0.)
    return T.lag


def _pre_motion(s, lag):
    if s.us in T.a or s.us in T.rolls:
        # Only the remainder of the current animation before the new F0.
        return T._me(s, lag), 0.
    # The stop prefix releases movement. Never credit a full sprint for
    # either the braking interval or the weapon animation itself.
    ticks = min(lag, T.m['motion_input_frames'])
    return s.our_speed * ticks, abs(s.our_side) * ticks


def margin(s: Scene | None, move: int, *, stop: bool = False, reset: bool = False,
           first_missed: bool = False, lag: float | None = None) -> float:
    """Signed limiting clearance in metres. +inf means no applicable gate.

    lag overrides the total delay to the new animation's F0 in TAE frames.
    first_missed is a confirmed outcome of the current chain's first R1.
    Missing damage confirmation alone is not a miss.
    """
    if s is None or not isfinite(s.distance) or s.distance <= 0.:
        return inf
    if move == _SECOND:
        return LIMITS[move] - s.distance if first_missed else inf
    if move not in STRIKES:
        return inf
    current = LIMITS[move] - s.distance
    # No credit for a possible future approach, even when already running.
    if current < -_EPS or not s.enemy_speed < 0.:
        return current
    # Knockback and recoil are not evidence of sustained retreat.
    if s.enemy in SHARED_HURT_LIFECYCLE_IDS or s.enemy in T.a:
        return current
    if not all(map(isfinite, (s.enemy_speed, s.enemy_side, s.our_speed, s.our_side,
                              s.our_f, s.enemy_f, s.our_cos))):
        return current
    if lag is None:
        lag = _startup(s, stop, reset)
    if not isfinite(lag) or lag < 0.:
        raise ValueError('lag must be a finite, nonnegative delay in frames')
    forward, lateral = _pre_motion(s, lag)
    # Mid-roll velocity is a burst, not evidence of a future run. If we
    # already see retreat during the exit (after the recorded invulnerability
    # segments), continue that measured velocity beyond the curve's endpoint.
    roll = T.rolls.get(s.enemy)
    if roll:
        curve = roll.get('travel_other', roll['travel'])
        at = _val(curve, s.enemy_f)
        speed = hypot(s.enemy_speed, s.enemy_side)
        # The animation clock may report F16 as 15.99993 on an exit.
        exiting = s.enemy_f + .001 >= max(hi for _, hi in T.rows[s.enemy]['iframes'])
        until_end = max(0., len(curve) - 1 - s.enemy_f)
    best = -inf
    for k, reach in STRIKES[move]:
        t = lag + k
        if roll:
            tail = max(0., t - until_end) if exiting else 0.
            t = min(t, tail + max(0., _val(curve, s.enemy_f + t) - at) / speed)
        # Scene already separates the two actors' radial velocities. Equal
        # running speeds imply a constant gap only up to our attack's F0.
        radial = s.distance - forward - s.enemy_speed * t
        # Only unsigned transverse magnitudes are observed. Use the smaller
        # separation consistent with them; impose no weapon tracking veto.
        side = abs(s.enemy_side) * t - lateral
        best = max(best, reach - hypot(radial, side))
    return min(current, best)


def blocked(s: Scene | None, move: int, *, stop: bool = False, reset: bool = False,
            first_missed: bool = False, lag: float | None = None) -> bool:
    return bool(margin(s, move, stop=stop, reset=reset, first_missed=first_missed,
                       lag=lag) < -_EPS)


def advice(s: Scene | None, *, first_missed: bool = False) -> ReachAdvice:
    """Distance vetoes for the ordinary, sprint, and deferred input branches."""
    if s is None:
        return ReachAdvice(False, False, False, False, False)
    regular = LIGHT if s.us == RUN else _light(s.us)
    light = blocked(s, regular, first_missed=first_missed and s.us == LIGHT)
    return ReachAdvice(light,
                       light if regular == ROLL_L else blocked(s, RUN_L),
                       blocked(s, RUN_H),
                       blocked(s, LIGHT, stop=True),
                       blocked(s, LIGHT, reset=True))
