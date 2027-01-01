"""Opt-in V13 mirror advice based only on observations at the decision."""
from .ground30_v12 import *
from .ground30_v12 import _guide, _horizon
from . import ground30_v12 as v12
from .space_table import SpaceTable, RUN_H, LIGHT
from .punish_light_exploration import digest


@lru_cache(maxsize=1)
def _table():
    return SpaceTable()


def coverage_contract():
    # V2218 uses v9. Do not inherit the later forced emphasis on approach.
    parent = reach_contract()
    raw = Path(__file__).read_bytes() + bytes.fromhex(parent['source'])
    raw += bytes.fromhex(_table().digest)
    return dict(version='mirror_ground30_v13', base=parent['base'],
                source=sha256(raw).hexdigest())


@lru_cache(maxsize=2)
def _envelope(move):
    a = _table().a[move]
    forward = a.get('advance_forward', a['advance'])
    return (max(forward[i] + a['reach'][i] for i in range(*a['active'])),
            a['active'][1] - 1 + 4)


_ZERO = (0., 0., 0., 0.)


def coverage(row):
    """Return R2, standing R1 and jump caution, and a visible threat response."""
    if not row or not row[0]:
        return _ZERO
    (s, height, _), energy, _ = row
    d = s.distance
    if (s.committed or s.us not in MOBILE or not abs(height) <= .08
            or not .1 <= d < 10. or not 0 <= s.enemy_f < 90 or not 0 <= s.our_f < 90
            or not -.33 <= s.enemy_speed <= .33 or not -.33 <= s.our_speed <= .33):
        return _ZERO

    if s.enemy in (RUN_H, LIGHT) and energy * 135. >= 10:
        # Only consider a visible attack inside the existing roll gate. The
        # gate itself is checked on the sampled branch in reweight().
        start = _table().a[s.enemy]['active'][0]
        until = start - s.enemy_f
        if 3 <= until <= 10.5:
            gap = _table()._incoming(s, {'move': None}, 0.)[2]
            # Preserve the option of leaving the edge without a roll.
            retreat = min(.65, max(0., -s.our_speed) * until)
            if gap is not None and gap >= retreat - .08 and s.enemy_cos >= .5:
                return 0., 0., 0., .54 if s.enemy == RUN_H else .42
            # A thrust can turn during startup. Low confidence at oblique angles.
            if (s.enemy == LIGHT and s.enemy_cos >= -.05 and s.our_speed >= -.015
                    and d <= distances()[0] and until >= 5.):
                return 0., 0., 0., .20
        return _ZERO

    if s.enemy == 27111 and s.us != RUN and d >= 4.8 and s.enemy_speed < -.045:
        return 0., 0., .975, 0.
    if s.enemy not in MOBILE or not .35 <= s.our_cos <= 1.01:
        return _ZERO
    # Reach includes the full attack's travel, even for diagonal approaches.
    # Do not treat sideways running by the other player as closing the gap.
    reach, horizon = _envelope(RUN_H)
    closing = max(0., s.enemy_speed)
    far_heavy = d > reach + closing*horizon + .24
    reach, horizon = _envelope(LIGHT)
    far_light = d > reach + closing*horizon + 4*max(0., s.our_speed) + .28
    return (.998 if far_heavy else 0., .985 if far_light else 0.,
            .94 if s.us != RUN and far_heavy else 0., 0.)


class GroundTiming(v12.GroundTiming):
    def __init__(self, schema, config):
        self.coverage_enabled = config['ground30'].get('version') == 'mirror_ground30_v13'
        if not self.coverage_enabled:
            super().__init__(schema, config)
            return
        if config['ground30'] != coverage_contract():
            raise ValueError('ground coverage contract mismatch')
        parent = dict(config, ground30=reach_contract())
        parent['sha256'] = digest(parent)
        super().__init__(schema, parent)
        self.config = config
        self.coverage_clock = ClockAdapter(schema)

    def context(self, obs):
        context = super().context(obs)
        if self.coverage_enabled:
            extra = obs.new_tensor([coverage(r) for r in self.coverage_clock.scenes(obs)]).reshape(-1, 4)
            context['ground_advice'] = torch.cat([context['ground_advice'], extra], dim=1)
        return context


def reweight(probs, masks, advice, running, stop_light):
    if advice.shape[1] != 11:
        return v12.reweight(probs, masks, advice, running, stop_light)
    q = v12.reweight(probs, masks, advice[:, :7], running, stop_light)
    heavy, light, jump, evade = advice[:, 7:].unbind(dim=1)
    free = masks[:, 0]
    normal = free if stop_light else free & ~running
    r2 = q[:, 3] * heavy * (free & running & masks[:, 3])
    r1 = q[:, 2] * light * (normal & masks[:, 2])
    air = q[:, 12] * jump * (free & ~running & masks[:, 12])
    out = q.clone()
    out[:, 0] = q[:, 0] + r1 + r2 + air
    out[:, 2] = q[:, 2] - r1
    out[:, 3] = q[:, 3] - r2
    out[:, 12] = q[:, 12] - air
    # Do not change an already committed tactic, a guard or a closed roll.
    shift = (evade * (free & masks[:, 1]))[:, None] * out[:, [0, 2, 3]]
    out[:, [0, 2, 3]] = out[:, [0, 2, 3]] - shift
    out[:, 1] = q[:, 1] + shift.sum(dim=1)
    return out
