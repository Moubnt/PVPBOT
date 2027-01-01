"""Opt-in V6. Conditional pursuit and guarded light choices in a thrust mirror."""
from .ground30_v5 import *  # Older checkpoints import the versioned contracts here.
from . import ground30_v5 as v5
from .edge70 import adjust
from .clock70 import MissingClock
import numpy as np
import torch


def pursuit_contract():
    prev = spacing_contract()
    digest = sha256(bytes.fromhex(prev['source']))
    for name in ('ground30.py', 'edge70.py', 'clock70.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return dict(version='mirror_ground30_v6', base=prev['base'], source=digest.hexdigest())


def pursuit(row, hint, widening, cfg, *, stale=False, sustained=False):
    """Return drive, carry and brake. No controller state or queued macro.

    Keep stationary hesitation and the first running R2 in competition.
    If already moving, repeatedly reconsider carrying speed to ordinary R1.
    """
    if stale or not row or not row[0] or hint.exposed:
        return 0., 0., 0.
    (s, height, held), energy, _ = row
    if (s.committed or s.us not in MOBILE or s.enemy not in MOBILE
            or not 2.0 <= s.distance <= 7.8 or not abs(height) <= .15
            or not -.29 <= s.enemy_speed <= .25 or not abs(widening) <= .39
            or not -.04 <= s.our_speed <= .29 or not .38 <= s.our_cos <= 1.01
            or energy*135 < 32 or s.enemy_side > .30
            or 'w' not in held or 'space' not in held or 's' in held):
        return 0., 0., 0.
    # Modest lead for the observed brake / animation latency. Never brake
    # into a fast outward run, a stale observation or an existing warning.
    lead = min(.45, max(-.18, .75*s.our_speed + 1.6*s.enemy_speed - .65*widening))
    if s.distance - lead <= cfg['edge_m']:
        if (s.us == RUN and not hint.first and s.enemy_speed >= -.055
                and s.our_cos >= .52 and abs(height) <= .08 and widening < .04):
            return 0., 0., cfg['brake']
        return 0., 0., 0.
    # Leave the original fast pursuit against a fleeing opponent.
    if s.enemy_speed < -.112 and widening > -.02:
        return cfg['drive'], 0., 0.
    carry = cfg['carry'] if sustained else cfg['entry']
    return cfg['drive'], (carry if s.us == RUN else 0.), 0.


class PursuitAdapter(SpacingAdapter):
    def __init__(self, schema, cfg):
        super().__init__(schema)
        from .animation_categories import AnimationVocabulary
        cat = schema['prefix_schema']
        self.token = AnimationVocabulary.from_manifest(cat['vocabulary']).identities.index(RUN)+3
        i = cat['history_shape'][0]-2
        self.cfg = cfg
        extra = [cat['prefix_dimension'] + cat['appended_names'].index(
            f'animation_history_{i:02d}_{n}') for n in ('sample_present', 'age_fraction',
            'self_animation_internal_id_valid', 'self_animation_internal_id_token')]
        self.columns = np.concatenate((self.columns, extra))

    def _scenes(self, x):
        history, old, data = x[:, -4:], x[:, -8:-4], x[:, :-8]
        retired = (data[:, self.pending_index] == 1) & (data[:, self.physical_index] == 0)
        if retired.any():
            data = data.copy()
            data[retired, self.pending_index] = 0.
        result = []
        for row, prev, hist, stale in zip(ClockAdapter._scenes(self, data), old, history, retired):
            dt = prev[2] * self.history_secs
            gap = 0.
            valid = prev[0] == prev[1] == 1 and .045 <= dt <= .165 and 0 < prev[3] < 1
            if row and row[0] and valid:
                gap = (row[0][0].distance - 20 * prev[3]) / (30 * dt)
            h = spacing(row, gap, stale=bool(stale))
            h = adjust(row, gap, h, stale=bool(stale))
            running = (hist[0] == hist[2] == 1 and hist[3] == self.token
                       and .012 < hist[1]*self.history_secs < .075)
            result.append((*h, *pursuit(row, h, gap, self.cfg, stale=bool(stale) or not valid,
                                         sustained=running)))
        return result


class GroundTiming(v5.GroundTiming):
    def __init__(self, schema, config):
        self.pursuing = config['ground30'] == pursuit_contract()
        if not self.pursuing:
            if 'pursuit70' in config:
                raise ValueError('invalid pursuit contract')
            super().__init__(schema, config)
            return
        cfg = config['pursuit70']
        if (not 2.95 <= cfg['edge_m'] <= 3.65 or not 0 <= cfg['drive'] <= 10
                or not 0 <= cfg['neutral'] <= 12 or not 0 <= cfg['entry'] <= cfg['carry'] < 1
                or not 0 <= cfg['brake'] < 1):
            raise ValueError('invalid pursuit fit')
        TimingPrior.__init__(self, schema, config)
        self.spacing_enabled = self.approaching = True
        self.following = False
        self.edges = PursuitAdapter(schema, cfg)
        self.clock = MissingClock(schema)

    def context(self, obs):
        if not self.pursuing:
            return super().context(obs)
        result = TimingPrior.context(self, obs)
        v = obs.new_tensor([r[1:] for r in self.edges.scenes(obs)]).reshape(-1, 8)
        base = result['space_delta']
        keep = (base[:, 0] <= 0) & (base[:, 1] <= 0)
        free = keep & (base[:, 2] >= 0)
        base[:, 2] = (base[:, 2] + free*v[:, 2]).clamp(max=5.)
        v[:, 0] = torch.maximum(v[:, 0], obs.new_tensor(self.clock.risk(obs)))*keep
        v[:, 4] *= keep
        v[:, 5:] *= free[:, None]
        stop = (v[:, 7] > 0) & result['stop_light_source']
        base[:, 2] = torch.where(stop, 0., base[:, 2] + v[:, 5])
        base[:, 5:7] += stop[:, None] * self.edges.cfg['neutral']
        result['ground_advice'] = torch.cat([v[:, :5],v[:, 6:]], dim=1)
        return result


def reweight(probs, masks, advice, running, stop_light):
    if advice.shape[1] != 7:
        return v5.reweight(probs, masks, advice, running, stop_light)
    q = v5.reweight(probs, masks, advice[:, :5], running, stop_light)
    safe = masks[:, 0] & ~masks[:, 1] & running
    result = q.clone()
    if stop_light:
        light = q[:, 0] * advice[:, 6] * (safe & masks[:, 2])
        result[:, 0] = q[:, 0] - light
        result[:, 2] = q[:, 2] + light
    else:
        carry = (safe * advice[:, 5])[:, None] * masks[:, 2:4] * q[:, 2:4]
        result[:, 0] = q[:, 0] + carry.sum(1)
        result[:, 2:4] = q[:, 2:4] - carry
    return result
