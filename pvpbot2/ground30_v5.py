"""V5 mirror advice. No key overrides, action mask changes or future observations."""
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import NamedTuple

from . import ground30_v4 as v4
from .ground30_v4 import (BEFORE, DISPATCH, GROUND, MOBILE, Advice, ClockAdapter,
                          EdgeAdapter, FollowAdapter, ApproachAdapter, ConfirmedAdapter,
                          advise, contract, follow, follow_contract, approach, approach_contract,
                          confirmed, confirmed_contract, verify_pre_dispatch_build)
from .escape28 import HURT, _guide
from .ground30_v1 import LIGHT_CHAIN
from .punish_light_exploration import TimingPrior
from .roll_motion24 import ROLL
from .space_table import LIGHT, ROLL_L, RUN, RUN_H, _val


def spacing_contract():
    previous = confirmed_contract()
    content = Path(__file__).read_bytes() + bytes.fromhex(previous['source'])
    return dict(version='mirror_ground30_v5', base=previous['base'],
                source=sha256(content).hexdigest())


class SpacingHint(NamedTuple):
    reason: str
    first: float
    exposed: float
    press: float
    short_jump: float
    reset: float = 0.


def backroll_range(s):
    """Axial proxy at TAE 20. Not a collision test or a future roll-attack label."""
    if s.enemy != 27111 or not 0 <= s.enemy_f <= 24:
        return None
    curve = _guide().ph.legacy.rolls[27111]['travel_other']
    return s.distance + curve[20] - _val(curve, min(s.enemy_f, 20))


def spacing(row, widening, *, stale=False):
    hint = SpacingHint(*confirmed(row, widening, stale=stale))
    if stale or not row or not row[0]:
        return hint
    (s, height, held), energy, _ = row
    d = s.distance
    if (s.committed or not abs(height) <= .08 or not .0 < d < 9.
            or not abs(s.enemy_speed) <= .33 or not isfinite(widening)):
        return hint

    def caution(reason, risk, reset=0.):
        return hint._replace(reason=reason, first=max(hint.first, risk), reset=reset)

    # A combo input commits us *before* the rolling attack is visible.
    # Re-evaluate every available tick, not just when the enemy starts rolling.
    end = backroll_range(s)
    if end is not None:
        if s.us in (LIGHT, ROLL_L):
            # Guard reset leads to a forced first light much later than light 2.
            # Only soften entry at short separation, never change its execution.
            reset = .55 if s.us == ROLL_L and s.enemy_f < 2 and d < 1.65 else 0.
            if end > 3.60:
                return caution('long_backroll_chain', .992 if end >= 4. else .965, reset)
        elif s.us in MOBILE:
            # A free R1 can lose the race *inside* rolling-attack reach.
            # At a larger separation the rolling attack itself can miss.
            # Only a risk scenario: a queued attack is never read as fact.
            ph = _guide().ph
            counter = ph.a[ROLL_L]
            lo, hi = counter['active']
            wait = ph.legacy.gates(s.enemy, s.enemy_f)['attack']
            first = ph.a[LIGHT]['active'][0]
            if wait is not None and any(
                wait + k < first and counter['advance'][k] + counter['reach'][k] >= end
                for k in range(lo, hi)
            ):
                return caution('late_backroll', .84)
        return hint

    if s.enemy == ROLL_L or (s.enemy == LIGHT and s.us in ROLL):
        # The same active interval is also relevant just after our own roll.
        if not hint.exposed and s.us in ROLL and s.enemy_cos >= .84 and s.enemy_side <= .19:
            attack = _guide().ph.a[s.enemy]
            lo, hi = attack['active']
            f = s.enemy_f
            if 0 <= f < hi:
                adv = attack['advance']
                reach = max(adv[k] + attack['reach'][k] - adv[int(f)]
                            for k in range(max(int(f), lo), hi))
                if d < reach - .08 and (s.enemy == ROLL_L or f >= lo - 3):
                    return hint._replace(reason='threat_at_landing', exposed=.96)
        return hint

    if s.us in HURT and s.enemy in HURT:
        if (2.75 <= d < 3. and 5.95 <= s.our_f <= 10.05 and 3. <= s.enemy_f <= 10.05
                and s.our_cos >= .94 and s.enemy_cos >= .90 and .06 <= widening <= .25):
            return caution('widening_trade', .28)
        return hint
    if s.us in ROLL and s.enemy == RUN_H and 24 <= s.enemy_f <= 34:
        if d >= 2.75 and .05 <= widening <= .32:
            return caution('separated_after_heavy', .58 if s.enemy_f < 28 or d >= 3.6 else .24)
        return hint
    if s.enemy not in MOBILE or not -.32 <= widening <= .32:
        return hint
    # Require two independent cues for an ongoing exit. Facing alone can
    # change during a turn in place. Use radial motion, not signed facing.
    if s.us in ROLL:
        if ((d >= 2. and widening >= .06 and s.enemy_speed <= -.025)
                or (d >= 3.4 and widening >= .02 and s.enemy_speed <= .01)):
            return caution('rolling_out_of_reach', .97)
    elif s.us in LIGHT_CHAIN or s.us == ROLL_L:
        if d >= 3.5 and s.enemy_speed <= -.085 and widening >= .035:
            return caution('chain_on_exit', .84)
    elif s.us in MOBILE:
        # The first-light correction applies to *stop* light, not a real
        # running attack. Let pressure and running heavy keep competing.
        if d >= 5.2 and s.enemy_speed <= .02:
            return caution('far_stop_light', .97)
        if d >= 4.15 and s.enemy_speed <= -.045 and widening >= -.02:
            return caution('retreating_target', .92 if d >= 4.5 else .55)
        if d >= 2.6 and s.enemy_speed <= -.09 and widening >= .10:
            return caution('fast_exit', .88 if d >= 3. else .66)
        if (d >= 2.35 and s.enemy == RUN and s.enemy_f >= 2.5 and s.enemy_speed <= -.065
                and widening >= .03 and abs(s.enemy_cos) <= .4 and s.our_cos >= .75
                and s.our_speed <= .165):
            return caution('turning_exit', .62)
    return hint


class SpacingAdapter(ConfirmedAdapter):
    def _scenes(self, x):
        old, data = x[:, -4:], x[:, :-4]
        retired = (data[:, self.pending_index] == 1) & (data[:, self.physical_index] == 0)
        if retired.any():
            data = data.copy()
            data[retired, self.pending_index] = 0.
        result = []
        for row, prev, stale in zip(ClockAdapter._scenes(self, data), old, retired):
            dt = prev[2] * self.history_secs
            gap = 0.
            if row and row[0] and prev[0] == prev[1] == 1 and .045 <= dt <= .165 and 0 < prev[3] < 1:
                gap = (row[0][0].distance - 20 * prev[3]) / (30 * dt)
            result.append(spacing(row, gap, stale=bool(stale)))
        return result


class GroundTiming(v4.GroundTiming):
    def __init__(self, schema, config):
        self.spacing_enabled = config['ground30'] == spacing_contract()
        if not self.spacing_enabled:
            super().__init__(schema, config)
            return
        TimingPrior.__init__(self, schema, config)
        self.approaching = True
        self.following = False
        self.edges = SpacingAdapter(schema)

    def context(self, obs):
        if not self.spacing_enabled:
            return super().context(obs)
        result = TimingPrior.context(self, obs)
        v = obs.new_tensor([row[1:] for row in self.edges.scenes(obs)]).reshape(-1, 5)
        base = result['space_delta']
        keep = (base[:, 0] <= 0) & (base[:, 1] <= 0)
        base[:, 2] = (base[:, 2] + (keep & (base[:, 2] >= 0)) * v[:, 2]).clamp(max=5.)
        v[:, 0] *= keep
        v[:, 4] *= keep
        result['ground_advice'] = v
        return result


def reweight(probs, masks, advice, running, stop_light):
    if advice.shape[1] == 4:
        return v4.reweight(probs, masks, advice, running, stop_light)
    if advice.shape[1] != 5:
        raise ValueError('invalid spacing hint width')
    q = v4.reweight(probs, masks, advice[:, :4], running, stop_light)
    reset = q[:, 10] * advice[:, 4] * masks[:, 10] * masks[:, 0]
    result = q.clone()
    result[:, 0] = q[:, 0] + reset
    result[:, 10] = q[:, 10] - reset
    return result
