"""Optional direct observation -> Roll-logit residual, not wired into a policy.

This module owns no action mask, executor, optimizer, or game connection. Its
zero-initialized final layer initially returns exactly zero for finite inputs.
An integrating policy may add that scalar only to its emitted Roll logit.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from typing import Mapping

import torch
from torch import nn


VERSION = 'direct_observed_defense_roll_readout_v1'
# Multipliers convert existing producer-normalized values, not raw game memory.
# Window start/end are signed time-to-boundary values, NOT absolute TAE times.
FEATURE_SPECS = (
    ('sample_present', 1.),
    ('position_valid', 1.),
    ('distance_over_20', 4.),                 # distance / 5 metres
    ('forward_over_20', 4.),                  # relative displacement / 5 metres
    ('right_over_20', 4.),
    ('velocity_valid', 1.),
    ('relative_forward_speed_over_15', 3.),    # relative speed / 5 m/s
    ('relative_right_speed_over_15', 3.),
    ('self_speed_over_15', 3.),
    ('facing_valid', 1.),
    ('self_toward_enemy', 1.),                 # observed unit-vector dot products
    ('enemy_toward_self', 1.),
    ('enemy_valid', 1.),
    ('enemy_frame_animation_known', 1.),
    ('enemy_frame_phase_known', 1.),
    ('enemy_frame_phase_s_over_3', 1.),        # current internal phase / 3 seconds
    ('enemy_frame_attacks_known', 1.),
    ('enemy_frame_attack_overflow', 1.),
    ('enemy_frame_attack_count_over_32', 8.),  # provided visible window count / 4
    ('enemy_frame_attack_final_end_over_10', 2.),  # final remaining end / 5 seconds
    *((f'enemy_frame_attack{i}_{suffix}', 1.)
      for i in range(3) for suffix in ('present', 'start_over_3', 'end_over_3', 'active')),
)


def _canonical(value):
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError('Observation schema must be finite JSON data') from exc


def _positive_shape(shape, name):
    if (not isinstance(shape, list) or not shape
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise ValueError(f'Invalid {name}')
    return math.prod(shape)


def _schema_layout(schema):
    if not isinstance(schema, dict):
        raise ValueError('A complete named observation schema is required')
    if 'prefix_schema' in schema:
        base, dimension = _schema_layout(schema['prefix_schema'])
        names = schema.get('appended_names')
        if (schema.get('prefix_dimension') != dimension
                or not isinstance(names, list) or not names
                or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)
                or schema.get('flat_shape') != [dimension+len(names)]):
            raise ValueError('Invalid named append-only observation schema')
        return base, dimension+len(names)
    names = schema.get('short_names')
    shape = schema.get('short_shape')
    short_size = _positive_shape(shape, 'short_shape')
    if (len(shape) != 2 or not isinstance(names, list)
            or any(not isinstance(n, str) or not n for n in names)
            or len(names) != shape[1] or len(set(names)) != len(names)):
        raise ValueError('Invalid current short-history names or width')
    dimension = short_size + _positive_shape(schema.get('long_shape'), 'long_shape')
    dimension += _positive_shape(schema.get('candidate_shape'), 'candidate_shape')
    if 'flat_shape' in schema and schema['flat_shape'] != [dimension]:
        raise ValueError('Base flat observation dimension disagrees with its shapes')
    return schema, dimension


def selection_from_schema(observation_schema: Mapping) -> dict:
    """Resolve only the newest named short-history row and lock its contract."""
    schema = _canonical(observation_schema)
    base, dimension = _schema_layout(schema)
    names = base['short_names']
    missing = [name for name, _ in FEATURE_SPECS if name not in names]
    if missing:
        raise ValueError('Missing direct Roll readout fields: '+', '.join(missing))
    count, width = base['short_shape']
    offset = (count-1)*width
    fingerprint = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(version=VERSION, schema_sha256=fingerprint, observation_dimension=dimension,
                current_short_row_offset=offset, feature_names=[name for name, _ in FEATURE_SPECS],
                indices=[offset+names.index(name) for name, _ in FEATURE_SPECS],
                multipliers=[scale for _, scale in FEATURE_SPECS],
                input_semantics='existing_current_observable_fields_with_explicit_validity',
                output_semantics='additive_Roll_logit_only')


class DirectDefenseRollReadout(nn.Module):
    """32 current fields -> 16 Tanh units -> (batch, 1), zero final output.

    Validity and presence flags remain inputs, so unknown is distinguishable
    from a confirmed zero. No range threshold, probability floor, or temporal
    commitment is imposed. Save/load requires the same complete named schema.
    """
    def __init__(self, observation_schema: Mapping, *, hidden_size=16, device=None, dtype=None):
        super().__init__()
        if type(hidden_size) is not int or not 1 <= hidden_size <= 64:
            raise ValueError('hidden_size must be an integer in [1, 64]')
        self._selection = selection_from_schema(observation_schema)
        self.hidden_size = hidden_size
        self.observation_dimension = self._selection['observation_dimension']
        self.net = nn.Sequential(
            nn.Linear(len(FEATURE_SPECS), hidden_size, device=device, dtype=dtype), nn.Tanh(),
            nn.Linear(hidden_size, 1, device=device, dtype=dtype))
        reference = self.net[0].weight
        self.register_buffer('feature_indices', torch.tensor(self._selection['indices'],
                                                            dtype=torch.long, device=reference.device))
        self.register_buffer('feature_multipliers', torch.tensor(self._selection['multipliers'],
                                                               dtype=reference.dtype, device=reference.device))
        self.register_buffer('contract_fingerprint', torch.tensor(self._contract_bytes(),
                                                                  dtype=torch.uint8, device=reference.device))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @property
    def selection(self):
        return deepcopy(self._selection)

    def get_config(self):
        """Readable manifest contract; deliberately NOT nn.get_extra_state.

        Existing policy/checkpoint hashing expects a tensor-only state_dict.
        The contract digest is therefore stored as a uint8 tensor buffer.
        """
        return dict(version=VERSION, hidden_size=self.hidden_size, selection=self.selection)

    def _contract_bytes(self):
        payload = json.dumps(self.get_config(), sort_keys=True, separators=(',', ':')).encode()
        return list(hashlib.sha256(payload).digest())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Validate before any parameters/buffers in this subtree are replaced,
        # including strict=False loads. Never accept stale saved offsets merely
        # because their tensor shapes happen to fit the current observations.
        for name, expected_values, dtype in (
                ('contract_fingerprint', self._contract_bytes(), torch.uint8),
                ('feature_indices', self._selection['indices'], torch.long),
                ('feature_multipliers', self._selection['multipliers'], None)):
            value = state_dict.get(prefix+name)
            if (not isinstance(value, torch.Tensor)
                    or (value.dtype != dtype if dtype is not None else not value.is_floating_point())):
                raise RuntimeError(f'Direct Roll readout invalid saved {name}')
            expected = torch.tensor(expected_values, dtype=value.dtype)
            if not torch.equal(value.detach().cpu(), expected):
                raise RuntimeError(f'Direct Roll readout saved {name} disagrees with named schema')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def selected_features(self, observations: torch.Tensor) -> torch.Tensor:
        if (not isinstance(observations, torch.Tensor) or observations.ndim != 2
                or observations.shape[1] != self.observation_dimension
                or not observations.is_floating_point()):
            raise ValueError('Direct Roll readout requires floating (batch, saved_observation_dimension) input')
        selected = observations.index_select(1, self.feature_indices)
        if not torch.isfinite(selected).all():
            raise ValueError('Nonfinite selected Roll-readout observations; validity flags do not excuse corrupt values')
        return selected*self.feature_multipliers

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(self.selected_features(observations))
