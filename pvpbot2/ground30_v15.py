"""Opt-in V15 reaction advice, with the V14 path left intact for frozen models."""
from .ground30_v14 import *
from .ground30_v14 import (_table, _envelope, _ZERO, _guide, _horizon, _NIL,
                           _AERIAL_HEAVY, _TAKEOFF)
from . import ground30_v14 as v14
from . import ground30_v12 as v12

_JUMP_HEAVY = (27033230, 27033240, 27033250)
_ROLL_ATTACK = 27032300
_NO_CHANGE = (0., 0.)


def reaction_contract():
    parent = response_contract()
    raw = Path(__file__).read_bytes() + bytes.fromhex(parent['source'])
    return dict(version='mirror_ground30_v15', base=parent['base'],
                source=sha256(raw).hexdigest())


def reaction(row):
    """Additional roll preference and restraint on a new weapon skill.

    These are independent. Seeing a weapon startup can justify waiting
    to refresh the buff even before an evade becomes available.
    """
    if not row or not row[0]:
        return _NO_CHANGE
    (s, height, _), energy, _ = row
    f, d, move = s.enemy_f, s.distance, s.enemy
    if (s.committed or move not in (RUN_H, LIGHT, *_JUMP_HEAVY)
            or not .1 < d < 10. or not 0 <= s.our_f < 90 or not 0 <= f < 90
            or not 0 <= energy * 135. <= 136. or not abs(s.our_speed) <= .33
            or not abs(s.enemy_speed) <= (.40 if move == RUN_H else .33)
            or not abs(s.our_cos) <= 1.01 or not abs(s.enemy_cos) <= 1.01
            or not abs(s.our_side) <= .33 or not abs(s.enemy_side) <= .33):
        return _NO_CHANGE
    table = _table()
    light_tail = s.us == LIGHT and table.a[LIGHT]['active'][1] <= s.our_f <= 32
    roll_tail = s.us == _ROLL_ATTACK and table.a[s.us]['active'][1] <= s.our_f <= 30
    if not (s.us in MOBILE or light_tail or roll_tail):
        return _NO_CHANGE
    until = table.a[move]['active'][0] - f
    if until < 3:
        return _NO_CHANGE
    ready = energy * 135. >= 10.
    if move in _JUMP_HEAVY:
        # Use the first hit window. Bare takeoff does not identify this move.
        if (not abs(height) <= 1.8 or until > 14 or d > 5.
                or s.enemy_cos < .5 or s.enemy_speed < -.03):
            return _NO_CHANGE
        margin = table._incoming(s, {'move': None}, 0.)[2]
        if margin is None or not margin >= 0.:
            return _NO_CHANGE
        # V14 already covers 250 in neutral and after a standing light.
        extra = ready and (move != _AERIAL_HEAVY or roll_tail)
        return (.50 if extra else 0.), .60
    if not abs(height) <= .08:
        return _NO_CHANGE
    reach = distances()[0]
    if move == RUN_H:
        if s.enemy_cos < .75 or s.enemy_speed < .05 or d > distances()[1]:
            return _NO_CHANGE
        bonus = 0.
        if ready and 4 <= until <= 8 and d <= reach + .52 and s.enemy_cos >= .90:
            if s.enemy_speed > .33:
                # Do not extrapolate an outlying speed. Require nearby, aligned
                # startup with little lateral drift and no fast escape.
                if abs(s.enemy_side) <= .16 and s.our_speed >= -.04:
                    bonus = .34
            else:
                margin = table._incoming(s, {'move': None}, 0.)[2]
                if margin is not None and margin >= .20 and s.our_speed >= -.08:
                    bonus = .14
        return bonus, .65 if d <= reach + .65 else 0.
    # At close range a turning thrust may still align before the active frames.
    # Low stamina calls for deferring a buff, not an unavailable roll.
    skill = .60 if d <= reach - .65 or (d <= reach and s.enemy_cos >= .75) else 0.
    bonus = 0.
    if ready and s.enemy_cos >= .90 and abs(s.enemy_side) <= .12 and s.enemy_speed >= -.05:
        if (light_tail and 4 <= until <= 8 and reach + .10 < d <= reach + .30
                and s.our_speed >= 0.):
            bonus = .34
        elif (s.us in MOBILE and 4 <= until <= 9 and reach - .35 <= d <= reach
              and -.18 <= s.our_speed < -.055):
            margin = table._incoming(s, {'move': None}, 0.)[2]
            if margin is not None and margin >= 0.:
                bonus = .16
    return bonus, skill


class GroundTiming(v12.GroundTiming):
    def __init__(self, schema, config):
        ver = config['ground30'].get('version')
        self.reaction_enabled = ver == 'mirror_ground30_v15'
        self.response_enabled = self.reaction_enabled or ver == 'mirror_ground30_v14'
        self.coverage_enabled = self.response_enabled or ver == 'mirror_ground30_v13'
        if not self.coverage_enabled:
            super().__init__(schema, config)
            return
        expected = (reaction_contract if self.reaction_enabled else
                    response_contract if self.response_enabled else coverage_contract)
        if config['ground30'] != expected():
            raise ValueError('ground coverage contract mismatch')
        parent = dict(config, ground30=reach_contract())
        parent['sha256'] = digest(parent)
        super().__init__(schema, parent)
        self.config = config
        self.coverage_clock = ClockAdapter(schema)

    def context(self, obs):
        context = super().context(obs)
        if self.coverage_enabled:
            rows = self.coverage_clock.scenes(obs)
            if self.reaction_enabled:
                extra = obs.new_tensor([coverage(r) + response(r) + reaction(r)
                                        for r in rows]).reshape(-1, 9)
            elif self.response_enabled:
                extra = obs.new_tensor([coverage(r) + response(r) for r in rows]).reshape(-1, 7)
            else:
                extra = obs.new_tensor([coverage(r) for r in rows]).reshape(-1, 4)
            context['ground_advice'] = torch.cat([context['ground_advice'], extra], dim=1)
        return context


def reweight(probs, masks, advice, running, stop_light):
    if advice.shape[1] != 16:
        return v14.reweight(probs, masks, advice, running, stop_light)
    q = v14.reweight(probs, masks, advice[:, :14], running, stop_light)
    evade, caution = advice[:, 14:].unbind(dim=1)
    take = evade * (masks[:, 0] & masks[:, 1])
    defer = q[:, 6] * caution * (masks[:, 0] & masks[:, 6])
    wait = q[:, 0] * take
    first = q[:, 2] * take * masks[:, 2]
    second = q[:, 3] * take * masks[:, 3]
    out = q.clone()
    out[:, 0] = q[:, 0] - wait + defer
    out[:, 1] = q[:, 1] + wait + first + second
    out[:, 2] = q[:, 2] - first
    out[:, 3] = q[:, 3] - second
    out[:, 6] = q[:, 6] - defer
    return out
