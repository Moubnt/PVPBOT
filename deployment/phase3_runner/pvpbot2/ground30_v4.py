"""Bounded corrections to normal R1 advice. Preserve all prior contracts."""
from hashlib import sha256
from pathlib import Path

from . import ground30_v3 as v3
from .ground30_v3 import (BEFORE, DISPATCH, GROUND, MOBILE, Advice, ClockAdapter,
                          EdgeAdapter, FollowAdapter, ApproachAdapter, advise, contract,
                          follow, follow_contract, approach, approach_contract,
                          reweight, verify_pre_dispatch_build)
from .punish_light_exploration import TimingPrior
from .space_table import LIGHT, RUN


def confirmed_contract():
    previous = approach_contract()
    content = Path(__file__).read_bytes() + bytes.fromhex(previous['source'])
    return dict(version='mirror_ground30_v4', base=previous['base'],
                source=sha256(content).hexdigest())


def confirmed(row, widening, *, stale=False):
    hint = approach(row, follow(row, widening, stale=stale), stale=stale)
    if stale or not row or not row[0]:
        return hint
    (s, height, keys), energy, _ = row
    if s.committed or s.enemy not in MOBILE or abs(height) > .36:
        return hint
    # A speed outlier must not create a positive attack signal. If position
    # history independently confirms the separation, discount only a third R1.
    if (s.us == LIGHT+10 and s.enemy in GROUND and abs(height) <= .08
            and 2.5 <= s.distance <= 5.5 and -.33 <= s.enemy_speed < -.27
            and .12 <= widening <= .32 and s.enemy_side <= .18):
        return Advice('confirmed_exit', first=.76)
    # Short startup steps at the foot of a ledge are not a running attack.
    # An uncertain height must never be used to *recommend* a hit.
    if (s.us in MOBILE and s.us != RUN and 5.0 <= s.distance < 9.
            and -.27 <= s.enemy_speed <= .02 and s.enemy_side <= .30
            and s.our_speed <= .165 and not hint.exposed):
        risk = .93 if s.distance >= 5.45 else .74
        if risk > hint.first:
            return hint._replace(reason='far_start', first=risk)
    return hint


class ConfirmedAdapter(ApproachAdapter):
    def _scenes(self, x):
        # One geometry decode for all four layers, including stop-light history.
        past, data = x[:, -4:], x[:, :-4]
        stale = (data[:, self.pending_index] == 1) & (data[:, self.physical_index] == 0)
        if stale.any():
            data = data.copy()
            data[stale, self.pending_index] = 0.
        decoded = ClockAdapter._scenes(self, data)
        result = []
        for row, old, retired in zip(decoded, past, stale):
            dt = old[2] * self.history_secs
            widening = 0.
            if row and row[0] and old[0] == old[1] == 1 and .045 <= dt <= .165 and 0 < old[3] < 1:
                widening = (row[0][0].distance - 20 * old[3]) / (30 * dt)
            result.append(confirmed(row, widening, stale=bool(retired)))
        return result


class GroundTiming(v3.GroundTiming):
    def __init__(self, schema, config):
        if config['ground30'] != confirmed_contract():
            super().__init__(schema, config)
            return
        TimingPrior.__init__(self, schema, config)
        self.approaching = True
        self.following = False
        self.edges = ConfirmedAdapter(schema)
