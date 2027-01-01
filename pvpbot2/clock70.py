"""Weak wait advice for one missing opponent clock, using only this observation."""
import numpy as np
import torch

from pvpbot2.animation_categories import AnimationVocabulary, INVALID_TOKEN
from pvpbot2.escape28 import _guide
from pvpbot2.space_table import LIGHT, ROLL_L


class MissingClock:
    """Never synthesize a phase, modify input, or authorize an attack or dodge."""
    def __init__(self, schema):
        self.width, = schema['flat_shape']
        cat = schema['prefix_schema']
        base = cat
        while 'prefix_schema' in base:
            base = base['prefix_schema']
        size, width = base['short_shape']
        self.seconds = base['config']['short_seconds']
        if size != cat['history_shape'][0] or self.seconds != cat['history_seconds']:
            raise ValueError('animation and position histories must be aligned')
        ids = AnimationVocabulary.from_manifest(cat['vocabulary']).identities
        self.chain = tuple(ids.index(k)+3 for k in (LIGHT, LIGHT+10, ROLL_L))
        back = ids.index(27111)+3
        self.curve = _guide().ph.legacy.rolls[27111]['travel_other']
        required = {}
        values = []
        for i in (size-2, size-1):
            now = i == size-1
            def short(name):
                return i*width + base['short_names'].index(name)
            def anim(name):
                return cat['prefix_dimension'] + cat['appended_names'].index(
                    f'animation_history_{i:02d}_{name}')
            for k in ('sample_present', 'self_valid', 'enemy_valid', 'position_valid',
                      'facing_valid', 'velocity_valid', 'self_lock_observed', 'self_locked',
                      'self_frame_phase_known', 'self_animation_speed_known',
                      'enemy_animation_speed_known', 'self_stamina_raw_valid',
                      'control_available', 'control_state_observed', 'pending_observed',
                      'held_keys_observed'):
                required[short(k)] = 1
            for k in ('maintenance_active', 'pending_roll', 'pending_light', 'pending_heavy',
                      'held_mouse_right', 'held_mouse_left'):
                required[short(k)] = 0
            required[short('enemy_frame_phase_known')] = int(not now)
            required[anim('sample_present')] = 1
            required[anim('self_animation_internal_id_valid')] = 1
            required[anim('enemy_animation_internal_id_valid')] = int(not now)
            required[anim('enemy_animation_internal_id_token')] = INVALID_TOKEN if now else back
            required[anim('self_internal_restarted')] = 0
            required[anim('enemy_internal_restarted')] = 0
            if now:
                for slot in ('a', 'b'):
                    required[anim(f'enemy_animation_{slot}_valid')] = 1
                    required[anim(f'enemy_animation_{slot}_token')] = back
            else:
                previous_phase = short('enemy_frame_phase_s_over_3')
            values.extend([anim('self_animation_internal_id_token'), anim('age_fraction'),
                           *(short(k) for k in ('age_fraction', 'distance_over_20',
                             'self_frame_phase_s_over_3', 'height_over_5',
                             'self_age_over_1', 'enemy_age_over_1',
                             'self_animation_speed_over_3', 'enemy_animation_speed_over_3'))])
        for j, name in enumerate(schema['appended_names']):
            if name.endswith('_pending') or name in ('held_guard', 'held_heavy', 'held_skill',
                    'self_guard_reset_attack_ready', 'self_charge_active', 'self_guard_active'):
                required[schema['prefix_dimension']+j] = 0
        self.checks = np.asarray(list(required.values()), dtype=np.float32)
        self.columns = np.array([*required, *values, previous_phase])

    def risk(self, obs):
        if obs.ndim != 2 or obs.shape[1] != self.width:
            raise ValueError('expected a batch of raw policy observations')
        if isinstance(obs, torch.Tensor):
            obs = obs.detach()
            if obs.device.type != 'cpu':
                idx = torch.as_tensor(self.columns, device=obs.device)
                x = obs.index_select(1, idx).float().cpu().numpy()
            else:
                x = obs.float().numpy()[:, self.columns]
        else:
            x = np.asarray(obs, dtype=np.float32)[:, self.columns]
        out = np.zeros(len(x), dtype=np.float32)
        k = len(self.checks)
        ok = (x[:, :k] == self.checks).all(axis=1)
        for j in np.flatnonzero(ok):
            # Only inspect the two actual history slots. There is no recurrent
            # state and no dependency on other observations in this batch.
            old, cur = x[j, k:-1].reshape(2, 10).tolist()
            if old[0] != cur[0] or cur[0] not in self.chain:
                continue
            if not all(a == b and abs(h*5) <= .08 and 0 <= u <= .075 and 0 <= v <= .075
                       and abs(3*p-1) < .001 and abs(3*q-1) < .001 and 0 <= f < 1
                       for _, a, b, _, f, h, u, v, p, q in (old, cur)):
                continue
            dt = self.seconds * old[2]
            if not (cur[2] == 0 and .015 <= dt < .063 and 0 < (cur[4]-old[4])*90 <= 3):
                continue
            d0, d = 20*old[3], 20*cur[3]
            phase = 90*float(x[j, -1])
            if not (0 <= phase < 20 and .1 < d0 < d < 9 and .05 <= (d-d0)/(30*dt) <= .32):
                continue
            # Range estimated at the earlier, fully observed instant only.
            i = int(phase)
            c = self.curve
            prior_end = d0 + c[20] - c[i] - (phase-i)*(c[i+1]-c[i])
            if prior_end >= 3.5:
                out[j] = .30
        return out
