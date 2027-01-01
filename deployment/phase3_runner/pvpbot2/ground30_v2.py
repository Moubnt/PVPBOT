"""Versioned mirror advice. V2163/V2164 keep the original, byte-bound v1."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import ground30_v1 as v1
from .ground30_v1 import (BEFORE, DISPATCH, GROUND, Advice, ClockAdapter, EdgeAdapter,
                          advise, contract, reweight, verify_pre_dispatch_build)
from .punish_light_exploration import TimingPrior
from .space_table import LIGHT, ROLL_L, RUN

# Walking startup, stop and turn poses are locomotion for choosing a direction.
# They give no evidence by themselves that an ordinary R1 can reach.
MOBILE = GROUND | {10022200, 10020010, 10020011, 10020012, 10020013,
                   10022100, 10022101, 10022102, 10022103}


def follow_contract():
    original = contract()
    link = Path(__file__).read_bytes() + bytes.fromhex(original['source'])
    return dict(version='mirror_ground30_v2', base=original['base'],
                source=sha256(link).hexdigest())


def follow(row, widening, *, stale=False):
    prior = advise(row, widening, stale=stale)
    if not row or not row[0] or stale:
        return prior
    snap, energy, _ = row
    s, height, held = snap
    if s.committed or abs(height) > .08 or not -.27 <= s.enemy_speed <= .27:
        return prior
    if prior.exposed and s.enemy == ROLL_L:
        # Several successive samples can still be available during one swing.
        return prior._replace(exposed=.94)
    if s.enemy not in MOBILE:
        return prior
    d = s.distance
    if (s.us == LIGHT + 10 and s.enemy in GROUND and 2.5 <= d <= 5.5
            and s.enemy_speed <= -.05 and widening >= .05):
        return Advice('third_on_exit', first=.88)
    if (s.us not in MOBILE or s.enemy_side > .30 or not 3.7 <= d <= 7.5
            or s.enemy_speed > .02):
        return prior
    keep = 'space' in held and 'w' in held and 's' not in held
    drive = prior.press
    if s.our_cos >= .74 and energy*135 >= 40:
        # Preserve continuous W / diagonal + sprint when legal. Choosing W
        # again still competes with releasing direction on the next tick.
        drive = max(drive, 2.3 if keep else 1.35)
    first = prior.first
    if d >= 4.65 and s.us in GROUND and s.us != RUN and s.our_speed <= .06:
        # No such penalty on an already moving attack, a visible roll or a
        # thrust from the enemy: those can travel back into our active frames.
        first = max(first, .85)
    if first > prior.first:
        return prior._replace(reason='outside_neutral', first=first, press=drive)
    return prior._replace(press=drive)


class FollowAdapter(EdgeAdapter):
    def _scenes(self, x):
        # Same physical gate, time units and stale handling as v1.
        past, data = x[:, -4:], x[:, :-4]
        stale = (data[:, self.pending_index] == 1) & (data[:, self.physical_index] == 0)
        if stale.any():
            data = data.copy()
            data[stale, self.pending_index] = 0.
        decoded = ClockAdapter._scenes(self, data)
        hints = []
        for row, old, retired in zip(decoded, past, stale):
            dt = old[2] * self.history_secs
            widening = 0.
            if row and row[0] and old[0] == old[1] == 1 and .045 <= dt <= .165 and 0 < old[3] < 1:
                widening = (row[0][0].distance - 20 * old[3]) / (30 * dt)
            hints.append(follow(row, widening, stale=bool(retired)))
        return hints


class GroundTiming(v1.GroundTiming):
    def __init__(self, schema, config):
        self.following = config['ground30'] == follow_contract()
        if self.following:
            TimingPrior.__init__(self, schema, config)
            self.edges = FollowAdapter(schema)
        else:
            super().__init__(schema, config)

    def context(self, obs):
        result = super().context(obs)
        if self.following:
            delta = result['space_delta']
            drive = result['ground_advice'][:, 2]
            # Do not outvote a live roll catch, spacing retreat or punish.
            eligible = (drive > 1.) & (delta[:, 0] <= 0) & (delta[:, 1] <= 0) & (delta[:, 2] > 0)
            delta[:, 2] += eligible * (drive - 1.) * 1.35
        return result
