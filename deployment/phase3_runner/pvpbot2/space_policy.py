"""Optional F27 mirror prior. Both live and recorded inference use this adapter.

Only immutable spatial coefficients and observation values are read here. No
external game state, target labels, control overrides or retrospective actions.
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategorical

from .animation_categories import AnimationVocabulary
from .defense_roll_readout import _schema_layout


VERSION = 'f27_space_v1'
OUTPUTS = ('light', 'heavy', 'forward', 'guard_reset', 'jump')


def validate(config):
    """Check the saved matrix without loading any external assets."""
    if (not isinstance(config, dict) or
            set(config) != {'version', 'table_sha', 'feature_names', 'weights', 'limit'}
            or config['version'] != VERSION
            or not isinstance(config['table_sha'], str)
            or not re.fullmatch('[0-9a-f]{64}', config['table_sha'])
            or type(config['limit']) not in (int, float) or not 0 <= config['limit'] <= 2):
        raise ValueError('invalid spatial calibration contract')
    names, rows = config['feature_names'], config['weights']
    if (not isinstance(names, list) or not names
            or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names)
            or not isinstance(rows, dict) or set(rows) != set(OUTPUTS)
            or any(not isinstance(row, list) or len(row) != len(names)
                   or any(type(w) not in (int, float) or not math.isfinite(w) for w in row)
                   for row in rows.values())):
        raise ValueError('invalid spatial calibration coefficients')


class SceneAdapter:
    """Project a saved policy input to a Scene, or None on invalid/committed rows.

    The v5 feedback tail provides our signed radial velocity from consecutive
    local positions. The older short-history prefix contains relative velocity
    in the body frame and only our speed magnitude. There is no enemy velocity
    history per actor, so leave its pre-onset speed unknown.
    """
    def __init__(self, schema):
        base, self.dimension = _schema_layout(schema)
        count, self.width = base['short_shape']
        start = (count - 1) * self.width
        cat = schema['prefix_schema']
        vocab = AnimationVocabulary.from_manifest(cat['vocabulary'])
        self.ids = (None, None, None) + vocab.identities
        self.history_secs = base['config']['short_seconds']
        cols = {k: start + i for i, k in enumerate(base['short_names'])}
        layer = schema
        while 'prefix_schema' in layer:
            cols.update({k: layer['prefix_dimension'] + i for i, k in enumerate(layer['appended_names'])})
            layer = layer['prefix_schema']
        required = ('sample_present', 'self_valid', 'enemy_valid', 'position_valid',
                    'facing_valid', 'velocity_valid', 'self_lock_observed', 'self_locked',
                    'self_stamina_raw_valid', 'control_available', 'control_state_observed',
                    'held_keys_observed', 'pending_observed', 'self_frame_phase_known',
                    'enemy_frame_phase_known', 'self_animation_speed_known', 'enemy_animation_speed_known',
                    'animation_history_30_sample_present', 'animation_history_30_self_animation_internal_id_valid',
                    'animation_history_30_enemy_animation_internal_id_valid')
        forbidden = ('maintenance_active', 'animation_history_30_age_fraction',
                     'pending_light', 'pending_roll', 'pending_heavy', 'held_guard',
                     'self_guard_active', 'self_guard_reset_attack_ready', 'held_heavy',
                     'held_skill', 'self_charge_active', 'held_mouse_right', 'held_mouse_left',
                     *(n for n in schema['appended_names'] if n.endswith('_pending')))
        data = ('animation_history_30_self_animation_internal_id_token',
                'animation_history_30_enemy_animation_internal_id_token',
                'self_age_over_1', 'enemy_age_over_1', 'self_animation_speed_over_3',
                'enemy_animation_speed_over_3', 'self_frame_phase_s_over_3',
                'enemy_frame_phase_s_over_3', 'self_toward_enemy', 'enemy_toward_self',
                'distance_over_20', 'right_over_20', 'relative_forward_speed_over_15',
                'relative_right_speed_over_15', 'self_speed_over_15', 'held_w', 'held_a',
                'held_s', 'held_d', 'self_stamina_raw_fraction', 'motion_feedback_valid',
                'self_toward_enemy_speed_over_5', 'direction_decision_remaining_fraction')
        self.n_required = len(required)
        self.start_data = self.n_required + len(forbidden)
        self.columns = np.array([cols[n] for n in (*required, *forbidden, *data)] +
                                [cols[n] - 2 * self.width for n in
                                 ('sample_present', 'position_valid', 'age_fraction', 'distance_over_20')])

    def _decode(self, row):
        from .space_table import Scene
        (us, foe, our_age, enemy_age, our_rate, enemy_rate, f, g, cosine, other_cosine,
         distance, right, relative_forward, relative_right, magnitude, w, a, s, d, stamina,
         motion_valid, toward, remaining, prev, positioned, age, past) = row
        if not (us.is_integer() and foe.is_integer() and 3 <= us < len(self.ids)
                and 3 <= foe < len(self.ids) and 0 <= our_age <= .075 and 0 <= enemy_age <= .075
                and abs(our_rate * 3 - 1) < .001 and abs(enemy_rate * 3 - 1) < .001
                and 0 <= f < 1 and 0 <= g < 1 and abs(cosine) <= 1.001 and abs(other_cosine) <= 1.001
                and .1 < distance * 20 < 12 and abs(right) <= distance + .0001
                and abs(relative_forward) < 1 and abs(relative_right) < 1
                and 0 <= magnitude < 1 and stamina > 0 and 0 <= remaining <= 1
                and motion_valid in (0., 1.) and abs(toward) <= 1):
            return None
        us, foe = self.ids[int(us)], self.ids[int(foe)]
        # Project onto the current line of centres. 15 metres/second maps to
        # 0.5 metres per 30 Hz TAE frame. Never subtract clocks across machines.
        sine = right / distance
        closing = -.5 * (relative_forward * cosine + relative_right * sine)
        tangent = .5 * (relative_right * cosine - relative_forward * sine)
        # A single snapshot can be quantized. Smooth radial velocity with a
        # short distance difference, using the observed age of the history bin.
        seconds = age * self.history_secs
        if not motion_valid and prev == positioned == 1 and .045 <= seconds <= .165 and 0 < past < 1:
            observed = (past - distance) * 20 / (30 * seconds)
            if abs(observed - closing) < .25:
                closing = (closing + observed) * .5
        x = z = 0.
        if us == 10000000 or 10020000 <= us < 10030000:
            x, z = w - s, d - a
        elif 27032000 <= us < 27033000:
            x = 1.
        scale = magnitude * .5 / max(1., math.hypot(x, z))
        advance = (x * cosine + z * sine) * scale
        side = (z * cosine - x * sine) * scale
        if motion_valid:
            # The feedback producer clips beyond 5 m/s. On straight runs the
            # measured speed magnitude can recover part of the lost amplitude.
            advance = (math.copysign(max(1/6, abs(advance)), toward)
                       if abs(toward) == 1 else toward / 6)
            lateral = math.sqrt(max(0., (.5 * magnitude)**2 - advance**2))
            side = math.copysign(lateral, side) if abs(side) > .005 else 0.
        # v1988's live movement cadence is 1/6 s (five TAE frames). The
        # producer sets remaining to zero on a direction override.
        return Scene(distance=distance * 20, us=us, enemy=foe, our_f=f * 90, enemy_f=g * 90,
                     our_cos=cosine, enemy_cos=other_cosine, our_speed=advance,
                     enemy_speed=closing - advance, enemy_side=abs(tangent + side),
                     our_side=abs(side), delay=5 * remaining)

    def _scenes(self, x):
        ready = ((x[:, :self.n_required] == 1).all(axis=1)
                 & (x[:, self.n_required:self.start_data] == 0).all(axis=1)
                 & np.isfinite(x[:, self.start_data:]).all(axis=1))
        return [self._decode(row.tolist()) if ok else None
                for ok, row in zip(ready, x[:, self.start_data:])]

    def scenes(self, obs):
        """Batch of saved float32 observations, including roll-eligible scenes."""
        if obs.ndim != 2 or obs.shape[1] != self.dimension:
            raise ValueError('spatial policy observation shape mismatch')
        if isinstance(obs, torch.Tensor):
            obs = obs.detach()
            if obs.device.type != 'cpu':
                indices = torch.as_tensor(self.columns, device=obs.device)
                return self._scenes(obs.index_select(1, indices).float().cpu().numpy())
            obs = obs.numpy()
        return self._scenes(np.asarray(obs, dtype=np.float32)[:, self.columns])

    def scene(self, obs):
        if obs.ndim != 1:
            raise ValueError('expected a single saved observation')
        return self.scenes(obs[None])[0]


class SpacePolicy:
    """Project fixed table features to bounded, non-trainable log odds."""
    def __init__(self, schema, config):
        from .space_table import SpaceTable
        validate(config)
        adapter = SceneAdapter
        if config['feature_names'][-1] == 'r2_rear27':
            from .extend27_policy import Extend27
            self.table = Extend27()
            adapter = self.table.adapter
        elif config['feature_names'][-1] == 'low_reserve27':
            from .reserve27_policy import Reserve27
            self.table = Reserve27()
            adapter = self.table.adapter
        elif config['feature_names'][-1] == 'reserve28':
            from .three28 import Three28
            self.table = Three28()
            adapter = self.table.adapter
        elif config['feature_names'][-1] == 'chase27':
            from .chase27_policy import Chase27
            self.table = Chase27()
            adapter = self.table.adapter
        elif config['feature_names'][-1] == 'preload_edge27':
            from .edge27_policy import Edge27
            self.table = Edge27()
            adapter = self.table.adapter
        elif config['feature_names'][-1] == 'consider_wait27':
            from .follow27_policy import Follow27
            self.table = Follow27()
            adapter = self.table.adapter
        elif config['feature_names'][-1] == 'rear_roll25':
            from .mirror_bounds25 import MirrorBounds25 as MirrorAttack25
            self.table = MirrorAttack25()
        elif config['feature_names'][-1] == 'uncertain_roll_followup':
            from .space_followup import FollowupTable
            self.table = FollowupTable()
        else:
            self.table = SpaceTable()
        if (self.table.digest != config['table_sha']
                or list(self.table.feature_names) != config['feature_names']):
            raise ValueError('spatial policy table or feature order differs from checkpoint')
        self.adapter = adapter(schema)
        self.weights = np.asarray([config['weights'][n] for n in OUTPUTS], dtype=np.float64)
        self.limit = config['limit']

    def __call__(self, obs):
        # The same float64 dot product on CPU for both paths avoids conditional
        # threshold differences between live CPU and GPU rollout recomputation.
        scenes = self.adapter.scenes(obs)
        x = np.zeros((len(scenes), self.weights.shape[1]), dtype=np.float64)
        for i, scene in enumerate(scenes):
            if scene is not None:
                x[i] = self.table.features(scene)
        values = np.einsum('nf,of->no', x, self.weights)
        if not np.isfinite(values).all():
            raise ValueError('non-finite spatial policy prior')
        np.clip(values, -self.limit, self.limit, out=values)
        if self.table.feature_names[-1] == 'reserve28':
            values = self.table.adjust(values, x)
        if self.table.feature_names[-1] == 'low_reserve27':
            # Independent resource prior, outside the geometric weight matrix.
            self.table.adjust(values, x[:, -1])
        if self.table.feature_names[-1] == 'consider_wait27':
            # A separate boolean selects conditional exploration. The existing
            # five advice channels retain their original numerical bounds.
            values = np.concatenate((values, x[:, -1:]), axis=1)
        if len(scenes) == 1 and obs.device.type == 'cpu' and not values.any():
            return None
        return torch.as_tensor(values, device=obs.device, dtype=obs.dtype)


def tactic_distribution(logits, masks, mixture, delta, running):
    """Tilt the odds of signalled actions against Wait within their free mass.

    The measured Guard prior is a mixture applied after the actor softmax. Apply
    calibration there to affect the initial commitment, leaving completion of
    an already selected sequence unchanged. No probability moves to or from a
    masked or unrelated tactic. All roll-admissible rows retain the original
    computation, even in a mixed minibatch.
    """
    # Column indices in the full15/full16 tactic space, after direction masks.
    columns = (0, 2, 3, 10, 12)
    available = masks[:, 0] & ~masks[:, 1]
    if delta.shape[1] == 8:
        # A verified R1 timing can redistribute Wait / R1 even if Dodge
        # is legal. Dodge mass, its direction and the mask stay untouched.
        available = available | (masks[:, 0] & (delta[:, 7] > 0))
    zero = torch.zeros_like(delta[:, 0])
    shift = torch.stack((zero, delta[:, 0], torch.where(running, delta[:, 1], zero),
                         delta[:, 3], delta[:, 4]), dim=-1)
    if delta.shape[1] == 6:
        from .follow27_policy import wait_shift
        shift[:, 1] = shift[:, 1] + wait_shift(logits, masks, delta[:, 5])
    selected = (shift != 0) & masks[:, columns] & available[:, None]
    selected[:, 0] = selected.any(-1)
    if logits.device.type == 'cpu' and len(logits) == 1 and not selected.any():
        from .sprint_attack_distribution import SprintAttackDistribution
        return SprintAttackDistribution._build_tactic_categorical(logits, masks, mixture)

    if mixture is None:
        # Keep the original logit construction for callers without Guard mix.
        # A dummy Wait is included in empty groups to keep gradients finite.
        active = logits[:, columns]
        take = selected.clone()
        take[:, 0] = True
        subtotal = active.masked_fill(~take, -torch.inf)
        adjust = torch.logsumexp(subtotal, 1) - torch.logsumexp(subtotal + shift, 1)
        result = logits.clone()
        result[:, columns] = torch.where(selected, active + shift + adjust[:, None], active)
        return MaskableCategorical(logits=result, masks=masks)

    # Match SprintAttackDistribution._build_tactic_categorical through the mix.
    base = MaskableCategorical(logits=logits, masks=masks)
    alpha = mixture.to(logits.dtype) * masks[:, 10].to(logits.dtype)
    target = torch.zeros_like(base.probs)
    target[:, 10] = 1
    probs = (1-alpha[:, None])*base.probs + alpha[:, None]*target
    active = probs[:, columns]
    group = torch.where(selected, active, 0.)
    weighted = group * shift.exp()
    coefficient = group.sum(-1) / weighted.sum(-1).clamp_min(torch.finfo(probs.dtype).tiny)
    result = probs.clone()
    result[:, columns] = torch.where(selected, weighted * coefficient[:, None], active)
    return MaskableCategorical(probs=result, masks=masks)
