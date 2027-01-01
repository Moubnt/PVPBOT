"""Optional V14 timing hints for a visible attack or an opening roll in the thrust mirror."""
from .ground30_v13 import *
from .ground30_v13 import _table, _envelope, _ZERO, _guide, _horizon
from . import ground30_v13 as v13
from . import ground30_v12 as v12

_AERIAL_HEAVY = 27033250
_TAKEOFF = 10202030
_NIL = (0., 0., 0.)


def response_contract():
    parent = coverage_contract()
    raw = Path(__file__).read_bytes() + bytes.fromhex(parent['source'])
    return dict(version='mirror_ground30_v14', base=parent['base'],
                source=sha256(raw).hexdigest())


def response(row):
    """Soft R1/R2 restraint and roll preference, applied after branch masks.

    A legal dodge is still required. When an attack precedes the dodge window,
    deferring a swing lets the policy reconsider from a fresh observation.
    """
    if not row or not row[0]:
        return _NIL
    (s, height, _), energy, _ = row
    f, d, move = s.enemy_f, s.distance, s.enemy
    if (s.committed or not .1 < d < 10. or not 0 <= s.our_f < 90
            or not 0 <= f < 90 or not 10 <= energy * 135. <= 136.
            or not -.33 <= s.our_speed <= .33 or not -.33 <= s.enemy_speed <= .33
            or not -1.01 <= s.enemy_cos <= 1.01 or not -1.01 <= s.our_cos <= 1.01
            or not abs(s.enemy_side) <= .33 or not abs(s.our_side) <= .33):
        return _NIL
    free_pose = s.us in MOBILE
    tail = s.us == LIGHT and _table().a[LIGHT]['active'][1] <= s.our_f <= 32
    if not (free_pose or tail):
        return _NIL
    if move == _TAKEOFF:
        # An airborne opponent can still land without attacking.
        if (free_pose and 0 <= f <= 9 and abs(height) <= 1.6
                and d > distances()[0] and s.our_cos > .35
                and (d <= distances()[0] + 1. or s.enemy_speed <= 0.)):
            return .24, 0., 0.
        return _NIL
    if move == _AERIAL_HEAVY:
        until = _table().a[move]['active'][0] - f
        if (not abs(height) <= 1.8 or not 3 <= until <= 14
                or s.enemy_cos < .50 or s.enemy_speed < -.03 or d > 5.):
            return _NIL
        margin = _table()._incoming(s, {'move': None}, 0.)[2]
        if margin is not None and margin >= 0.:
            return .45, .45, .50
        return _NIL
    if not abs(height) <= .08:
        return _NIL
    if move in (27111, 27113) and free_pose and s.us != RUN:
        # Recheck ordinary light reach at the roll exit. Retain heavy chases.
        if (10 <= f <= 21 and s.enemy_speed < -.06 and s.our_speed <= .025
                and d >= distances()[0] - .60 and s.our_cos >= .50):
            margin = _table().evaluate(s)['own'].get('light', {}).get('margin')
            if margin is not None and margin < 0.:
                return .53, 0., 0.
        return _NIL
    if move != LIGHT:
        return _NIL
    until = _table().a[LIGHT]['active'][0] - f
    if not 3 <= until <= 13:
        return _NIL
    reach = distances()[0]
    # Do not confuse the current facing of a turning thrust with a fixed ray.
    # Preserve an outward escape or an already out-of-reach counter.
    if s.our_speed < -.055 or d > reach + .30 or s.enemy_speed < -.11:
        return _NIL
    if tail and until <= 8 and s.enemy_cos >= .42 and d <= reach + .10:
        return .25, .25, .55
    if (free_pose and until <= 6 and d <= reach + .28
            and s.our_speed > .045 and d + .06 <= reach + s.our_speed * until):
        return .19, .29, .30
    if (s.enemy_cos >= .35 and d <= reach - .02 and f >= .75
            and s.our_speed >= -.025):
        return .28, .28, 0.
    return _NIL


class GroundTiming(v12.GroundTiming):
    def __init__(self, schema, config):
        ver = config['ground30'].get('version')
        self.response_enabled = ver == 'mirror_ground30_v14'
        self.coverage_enabled = self.response_enabled or ver == 'mirror_ground30_v13'
        if not self.coverage_enabled:
            super().__init__(schema, config)
            return
        if config['ground30'] != (response_contract() if self.response_enabled else coverage_contract()):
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
            if self.response_enabled:
                extra = obs.new_tensor([coverage(r) + response(r) for r in rows]).reshape(-1, 7)
            else:
                extra = obs.new_tensor([coverage(r) for r in rows]).reshape(-1, 4)
            context['ground_advice'] = torch.cat([context['ground_advice'], extra], dim=1)
        return context


def reweight(probs, masks, advice, running, stop_light):
    if advice.shape[1] != 14:
        return v13.reweight(probs, masks, advice, running, stop_light)
    q = v13.reweight(probs, masks, advice[:, :11], running, stop_light)
    free = masks[:, 0]
    dodge = free & masks[:, 1]
    light, heavy, evade = advice[:, 11:].unbind(dim=1)
    # Within a legal evade window move some discretionary mass toward a roll.
    # With the gate closed move only R1/R2 mass to no new tactic.
    take = evade * dodge
    cost = (~dodge & free)
    first = q[:, 2] * (take + light * cost) * masks[:, 2]
    second = q[:, 3] * (take + heavy * cost) * masks[:, 3]
    shift = first + second
    out = q.clone()
    out[:, 0] = q[:, 0] * (1. - take) + shift * cost
    out[:, 1] = q[:, 1] + q[:, 0] * take + shift * dodge
    out[:, 2] = q[:, 2] - first
    out[:, 3] = q[:, 3] - second
    return out
