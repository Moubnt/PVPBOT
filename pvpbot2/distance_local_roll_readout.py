"""Optional observed-distance basis; no mask, label, reward or game control."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import torch
from torch import nn

from .defense_roll_readout import selection_from_schema


VERSION = 'observed_distance_local_roll_rbf_v1'
LIGHT_VERSION = 'observed_distance_local_light_rbf_v1'
FIELD_NAMES = ('sample_present', 'position_valid', 'distance_over_20')
CENTERS_METRES = tuple(range(11))
WIDTH_METRES = .75


class DistanceLocalRollReadout(nn.Module):
    """Eleven zero-initialized weights on a normalized Gaussian distance basis.

    The newest present, position-valid observation supplies distance in metres.
    Missing/invalid position returns zero, including after weights are learned.
    Centers describe measured distance, not safe/unsafe labels or action rules.
    """
    def __init__(self, observation_schema, *, device=None, dtype=None, output_tactic='roll'):
        super().__init__()
        if output_tactic not in ('roll', 'light'):
            raise ValueError('Distance readout supports explicit Roll or Light output only')
        self.output_tactic = output_tactic
        self.version = VERSION if output_tactic == 'roll' else LIGHT_VERSION
        source = selection_from_schema(observation_schema)
        self._selection = {**source, 'version': self.version, 'feature_names': list(FIELD_NAMES),
            'indices': [source['indices'][source['feature_names'].index(n)] for n in FIELD_NAMES],
            'multipliers': [1., 1., 20.],
            'input_semantics': 'newest_present_position_valid_observed_distance_in_metres'}
        if output_tactic == 'light':
            self._selection['output_semantics'] = 'additive_Light_logit_only_after_exploration'
        self.observation_dimension = source['observation_dimension']
        self.weight = nn.Parameter(torch.zeros(11, device=device, dtype=dtype))
        self.register_buffer('feature_indices', torch.tensor(self._selection['indices'],
            dtype=torch.long, device=self.weight.device))
        self.register_buffer('feature_multipliers', self.weight.new_tensor(self._selection['multipliers']))
        self.register_buffer('centers_metres', self.weight.new_tensor(CENTERS_METRES))
        self.register_buffer('width_metres', self.weight.new_tensor(WIDTH_METRES))
        self.register_buffer('contract_fingerprint', torch.tensor(self._contract_bytes(),
            dtype=torch.uint8, device=self.weight.device))

    @property
    def selection(self):
        return deepcopy(self._selection)

    def get_config(self):
        return dict(version=self.version, selection=self.selection, centers_metres=list(CENTERS_METRES),
            width_metres=WIDTH_METRES, basis='softmax(-0.5*((distance-centers)/width)**2)',
            validity='sample_present==1 and position_valid==1 and finite_nonnegative_distance',
            output=('additive_global_Roll_logit13_only_before_unchanged_masks' if self.output_tactic == 'roll'
                    else 'additive_global_Light_logit14_only_after_exploration_before_unchanged_masks'))

    def _contract_bytes(self):
        return list(hashlib.sha256(json.dumps(self.get_config(), sort_keys=True,
            separators=(',', ':')).encode()).digest())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for name, values, dtype in (
                ('contract_fingerprint', self._contract_bytes(), torch.uint8),
                ('feature_indices', self._selection['indices'], torch.long),
                ('feature_multipliers', self._selection['multipliers'], None),
                ('centers_metres', CENTERS_METRES, None), ('width_metres', WIDTH_METRES, None)):
            saved = state_dict.get(prefix+name)
            if (not isinstance(saved, torch.Tensor)
                    or (saved.dtype != dtype if dtype is not None else not saved.is_floating_point())
                    or not torch.equal(saved.detach().cpu(), torch.tensor(values, dtype=saved.dtype))):
                raise RuntimeError(f'Distance-local Roll saved {name} disagrees with its named contract')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def basis(self, observations):
        if (not isinstance(observations, torch.Tensor) or observations.ndim != 2
                or observations.shape[1] != self.observation_dimension
                or not observations.is_floating_point()):
            raise ValueError('Distance-local Roll requires floating (batch, saved_observation_dimension) input')
        selected = observations.index_select(1, self.feature_indices)*self.feature_multipliers
        distance = selected[:, 2:3]
        valid = ((selected[:, :1] == 1) & (selected[:, 1:2] == 1)
                 & torch.isfinite(distance) & (distance >= 0))
        safe = torch.where(valid, distance, torch.zeros_like(distance))
        # Center the Gaussian exponents algebraically to avoid squaring a large
        # common distance. Subtract the nearest center before the cross term;
        # each remaining exponent is <= 0, even for finite out-of-range inputs.
        nearest = self.centers_metres[(safe-self.centers_metres).abs().argmin(dim=1)].unsqueeze(1)
        offset = self.centers_metres-nearest
        exponent = ((safe-nearest)*(offset/self.width_metres)/self.width_metres
                    - .5*(offset/self.width_metres).square())
        radial = torch.softmax(exponent, dim=-1)
        return torch.where(valid, radial, torch.zeros_like(radial))

    def forward(self, observations):
        return self.basis(observations).matmul(self.weight).unsqueeze(1)


class DistanceLocalLightReadout(DistanceLocalRollReadout):
    """Same observed basis with independent weights; no attack range labels."""
    def __init__(self, observation_schema, *, device=None, dtype=None):
        super().__init__(observation_schema, device=device, dtype=dtype, output_tactic='light')
