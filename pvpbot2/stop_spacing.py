"""Optional empirical correction for a neutral stop into the first light.

No changes to masks, reward, movement logits, roll timing or running attack
branches. The caller already requires a valid stop-light source with no
punish window. Frozen policy, CPU sampling and PPO use the same configuration.
"""
import math

import numpy as np
import torch

VERSION = 'neutral_stop_spacing_v1'
# Only consider idle, walking and transition bodies. An opponent in a sprint,
# jump, attack, hit reaction or unknown animation is outside the fitted cohort.
BODIES = (10000000, 10020110, 10020111, 10020112, 10020113,
          10022100, 10022200, 10026020, 10026030)


def validate_fit(cfg):
    if (not isinstance(cfg, dict) or set(cfg) != {'version', 'source_sha', 'begin', 'end', 'offset'}
            or cfg['version'] != VERSION or not isinstance(cfg['source_sha'], str)
            or len(cfg['source_sha']) != 64
            or any(c not in '0123456789abcdef' for c in cfg['source_sha'])
            or not all(type(cfg[k]) in (int, float) and math.isfinite(cfg[k])
                       for k in ('begin', 'end', 'offset'))
            or not 0 < cfg['begin'] < cfg['end'] <= 20
            or cfg['end'] - cfg['begin'] < .1 or not -4 <= cfg['offset'] <= 0):
        raise ValueError('Invalid stop spacing fit')


class StopSpacing:
    def __init__(self, cfg, vocab, indices, cat):
        validate_fit(cfg)
        self.tokens = tuple(vocab.token(n) for n in BODIES if vocab.token(n) >= 3)
        if not self.tokens:
            raise ValueError('No supported free movement animations')
        self.cfg = cfg
        self.indices = indices
        self.valid = cat['animation_history_30_enemy_animation_internal_id_valid']
        self.token = cat['animation_history_30_enemy_animation_internal_id_token']

    def one(self, obs):
        f = lambda k: obs[self.indices[k]]
        if not (obs[self.valid] == 1 and obs[self.token] in self.tokens
                and f('enemy_valid') == f('position_valid') == f('velocity_valid') == 1
                and 0 <= f('enemy_age_over_1') <= np.float32(.075)):
            return 0.
        d = f('distance_over_20') * np.float32(20)
        lo = np.float32(self.cfg['begin'])
        if not lo < d <= 20:
            return 0.
        closing = -(f('relative_forward_speed_over_15') * f('forward_over_20') +
                    f('relative_right_speed_over_15') * f('right_over_20')) * np.float32(300) / d
        if not math.isfinite(closing):
            return 0.
        x = (d - np.float32(.2) * max(closing, np.float32(0)) - lo) / np.float32(self.cfg['end'] - self.cfg['begin'])
        return np.float32(self.cfg['offset']) * min(max(x, 0.), 1.)

    def batch(self, obs):
        f = lambda k: obs[:, self.indices[k]]
        d = f('distance_over_20') * 20
        closing = -(f('relative_forward_speed_over_15') * f('forward_over_20') +
                    f('relative_right_speed_over_15') * f('right_over_20')) * 300 / d.clamp_min(.1)
        ok = ((obs[:, self.valid] == 1) & torch.isin(obs[:, self.token], obs.new_tensor(self.tokens))
              & (f('enemy_valid') == 1) & (f('position_valid') == 1) & (f('velocity_valid') == 1)
              & (f('enemy_age_over_1') >= 0) & (f('enemy_age_over_1') <= .075)
              & (d > self.cfg['begin']) & (d <= 20) & torch.isfinite(closing))
        x = (d - .2 * closing.clamp_min(0.) - self.cfg['begin']) / (self.cfg['end'] - self.cfg['begin'])
        return torch.where(ok, self.cfg['offset'] * x.clamp(0., 1.), 0.)
