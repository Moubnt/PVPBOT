"""Optional mirror hints. All distances and time estimates are for the current tick.

Only selected tactic pairs exchange probability, after conditional masks. The
same immutable input is used in live inference, likelihoods and replay.
"""
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from .escape28 import Escape28, HURT, _guide
from .pressure29 import ClockAdapter, Pressure
from .punish_light_exploration import TimingPrior
from .space_table import FREE, LIGHT, ROLL_L, RUN, RUN_H


# Pressure29 binds the *entire* source of its distribution, including the
# factory. The extra factory dispatch has a new digest even for old policies.
# Accept just this tested pair. Any other source change requires a fresh test.
BEFORE = '9a78256b239662e5423372d2d06ce459f3b01d94f95f3f6090b7c3ca5988f3a5'
DISPATCH = 'e5d2b4ee44550448644bb6f1ccfae7a9ce02d3175399d0669da17879ff6dc75c'


def verify_pre_dispatch_build(current, requested):
    if (current, requested) != (DISPATCH, BEFORE):
        raise ValueError('unrecognized pressure table build')


def contract():
    base = Pressure().digest
    return dict(version='mirror_ground30_v1', base=base,
                source=sha256(Path(__file__).read_bytes()+bytes.fromhex(base)).hexdigest())


GROUND = FREE | {10026020, 10026030}
LIGHT_CHAIN = frozenset(range(LIGHT, LIGHT+60, 10))


class Advice(NamedTuple):
    reason: str = 'unknown'
    first: float = 0.      # reduce ordinary R1 vs waiting only
    exposed: float = 0.    # reduce a late attack, preserve/consider legal dodge
    press: float = 0.      # additive direction logit
    short_jump: float = 0.


def advise(row, widening, *, stale=False):
    if row is None or row[0] is None:
        return Advice()
    snap, energy, _ = row
    s, height, _ = snap
    if s.committed or abs(height) > .08 or not (-.27 <= s.enemy_speed <= .27):
        return Advice()
    d = s.distance
    # Do not reuse the earlier prediction to retreat as permission to strike.
    # Use the published active intervals and remaining forward travel only.
    if s.enemy in (ROLL_L, LIGHT, RUN_H) and not stale:
        hit = _guide().ph.a[s.enemy]
        start, end = hit['active']
        f = s.enemy_f
        if 0 <= f < end and s.enemy_cos >= .84 and s.enemy_side <= .19:
            advance = hit['advance'][int(f)]
            reach = max(hit['advance'][k] + hit['reach'][k] - advance
                        for k in range(max(int(f), start), end))
            # A standing target would already be inside this swing. Do not
            # penalize the measured, already-spaced counter opportunity.
            if (d < reach-.08 and s.us in GROUND | LIGHT_CHAIN
                    and (s.enemy != RUN_H or f >= 3.5)
                    and (s.enemy == ROLL_L or f >= 1. or d < 3.15)):
                return Advice('already_threatened', exposed=.76 if s.enemy==ROLL_L else .52)
        return Advice('other_attack')
    if s.us in HURT and s.enemy in HURT and not stale:
        # Only the option of withdrawing is known here. It is not proof of
        # the opponent's next input. Exclude close trades and unequal stuns.
        if (3.0 <= d <= 3.8 and 5.95 <= s.our_f <= 10.05
                and 3. <= s.enemy_f <= 10.05 and s.our_cos >= .94 and s.enemy_cos >= .90):
            e = Escape28.estimate(snap)
            if e is not None and e.move_margin < -.12:
                return Advice('mutual_stun', first=.77)
        return Advice('other_stun')
    if s.us not in GROUND or s.enemy not in GROUND:
        return Advice('other')
    if not .0 < d < 9. or s.enemy_side > .30:
        return Advice()
    # An observed retreat is different from a stationary opponent who could
    # react. Confirm it using a second local observation, even if facing away.
    opening = widening >= .05 and s.enemy_speed <= -.05
    ready = s.our_cos >= .78 and energy*135. >= 40
    drive = .55 if ready and 3.35 <= d <= 6.5 and s.enemy_speed <= .02 else 0.
    skip_jump = .63 if s.us != RUN and d >= 3.75 and s.our_speed <= .035 else 0.
    if opening and 2.60 <= d <= 5.3:
        if (d >= 4.12 and widening >= .09 and s.our_speed < .05
                and (s.enemy == RUN or (s.enemy_cos <= -.90 and widening >= .13))):
            risk, reason = .84, 'outside_opening'
        elif (s.enemy==RUN and s.enemy_f >= 1.5 and s.enemy_speed <= -.06
                and (s.enemy_side >= .07 or abs(s.enemy_cos) < .90)
                and s.our_speed <= .08 and (s.our_cos >= .94 or widening >= .13)):
            # In the overlap region an opponent can still turn back into R1.
            risk, reason = (.56 if widening > .14 and d >= 2.8 else .32), 'diagonal_exit'
        else:
            risk, reason = 0., 'unresolved'
        if risk:
            return Advice(reason,first=risk,press=0. if stale or not ready else .74,
                          short_jump=0. if stale else skip_jump)
    return Advice('neutral',press=0. if stale else drive,short_jump=0. if stale else skip_jump)


class EdgeAdapter(ClockAdapter):
    """Use position age, never a future attack label or the remote keyboard."""
    def __init__(self, schema):
        super().__init__(schema)
        base = schema
        while 'prefix_schema' in base:
            base = base['prefix_schema']
        count, width = base['short_shape']
        def idx(name, offset=0):
            return (count-1-offset)*width + base['short_names'].index(name)
        self.pending_index = int(np.flatnonzero(self.columns==idx('pending_light'))[0])
        self.physical_index = int(np.flatnonzero(self.columns==(schema['prefix_dimension']+
            schema['appended_names'].index('light_pending')))[0])
        self.columns = np.concatenate((self.columns, [idx(n,2) for n in
            ('sample_present','position_valid','age_fraction','distance_over_20')]))

    def _scenes(self, x):
        # A cancelled stop-light request can remain in the historical pending
        # bit one tick longer than the physical executor. Decode geometry only
        # for a risk check. Never clear controller state, enable a key, or
        # create a positive attack/approach from this inconsistent snapshot.
        past = x[:, -4:]
        data = x[:, :-4]
        inconsistent = (data[:,self.pending_index]==1) & (data[:,self.physical_index]==0)
        if inconsistent.any():
            data = data.copy()
            data[inconsistent,self.pending_index] = 0.
        decoded = super()._scenes(data)
        result = []
        for row, old, stale in zip(decoded, past, inconsistent):
            dt = old[2]*self.history_secs
            opening = 0.
            if (row and row[0] and old[0]==old[1]==1 and .045<=dt<=.165 and 0<old[3]<1):
                opening = (row[0][0].distance-20*old[3])/(30*dt)
            result.append(advise(row,opening,stale=bool(stale)))
        return result


class GroundTiming(TimingPrior):
    def __init__(self, schema, config):
        if config['ground30'] != contract():
            raise ValueError('ground recommendation contract mismatch')
        super().__init__(schema, config)
        self.edges = EdgeAdapter(schema)

    def context(self, obs):
        result = super().context(obs)
        edges = self.edges.scenes(obs)
        v = obs.new_tensor([row[1:] for row in edges]).reshape(-1,4)
        base = result['space_delta']
        # A current positive punish/catch or step-out always takes priority.
        free = (base[:,0] <= 0) & (base[:,2] >= 0) & (base[:,1] <= 0)
        base[:,2] = (base[:,2] + v[:,2]*free).clamp(max=2.4)
        result['ground_advice'] = v
        return result


def reweight(probs, masks, advice, running, stop_light):
    """Conserve total probability and support on every conditional branch."""
    first, incoming, _, jump = advice.unbind(dim=1)
    normal = ~running if not stop_light else torch.ones_like(running)
    risk = torch.maximum(first*normal, incoming)
    can_wait = masks[:,0]
    # Attack recovery with no legal Dodge is NOT a reaction window. If Wait
    # is also closed (e.g. a committed reset), leave the whole row unchanged.
    light = probs[:,2]*risk*masks[:,2]*can_wait
    short = probs[:,12]*jump*masks[:,12]*can_wait
    evade = light*masks[:,1]*(incoming>0)*.86
    adjusted = probs.clone()
    adjusted[:,2] = probs[:,2]-light
    adjusted[:,12] = probs[:,12]-short
    adjusted[:,1] = probs[:,1]+evade
    adjusted[:,0] = probs[:,0]+(light-evade)+short
    return adjusted
