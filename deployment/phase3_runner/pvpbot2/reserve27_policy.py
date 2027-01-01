"""Optional low-stamina prior for the private 135-stamina mirror.

This uses the actor's own current observation. It never edits a mask, a
recorded action, or the execution schedule. All other loadouts fail closed.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from .extend27_policy import Extend27, WindowAdapter


class ReserveAdapter(WindowAdapter):
    def __init__(self, schema):
        super().__init__(schema)
        while 'prefix_schema' in schema:
            schema = schema['prefix_schema']
        count, width = schema['short_shape']
        names = ['sample_present', 'self_valid', 'control_available', 'control_state_observed',
                 'self_stamina_raw_valid', 'maintenance_active', 'self_max_stamina_over_250',
                 'self_stamina_raw_fraction']
        self.reserve_columns = np.array([(count - 1)*width + schema['short_names'].index(k)
                                         for k in names])

    def scenes(self, obs):
        # A low stamina measurement is valid even with no spatial projection
        # (e.g. raw == 0, or the other character has changed animation).
        states = super().scenes(obs)
        x = obs[:, self.reserve_columns]
        if hasattr(x, 'detach'):
            x = x.detach().cpu().numpy()
        ok = ((x[:, :5] == 1).all(1) & (x[:, 5] == 0)
              & (np.abs(x[:, 6] * 250 - 135) < .01))
        raw = x[:, 7] * 135
        low = ok & (raw >= 0) & (raw < 7.01) & (np.abs(raw - np.round(raw)) < .01)
        return list(zip(states, low.tolist()))


class Reserve27:
    feature_names = (*Extend27.feature_names, 'low_reserve27')
    adapter = ReserveAdapter

    def __init__(self):
        self.digest = hashlib.sha256(Path(__file__).read_bytes()
                                     + bytes.fromhex(Extend27().digest)).hexdigest()

    @staticmethod
    def features(state):
        snapshot, low = state
        return (*Extend27.features(snapshot), float(low))

    @staticmethod
    def adjust(values, flags):
        # Across 224 old human bouts and 49 current training bouts, none of
        # the 99 actual launches with 0..7 stamina even had an aerial attack
        # input window. Use a smoothed availability *as an odds multiplier*,
        # not as a success label or a categorical ban. Source: jump40.json.
        # Only jump vs wait changes. No new R1 pressure on fatigued rows.
        fatigue = flags != 0
        values[fatigue, :4] = 0.
        values[fatigue, 4] = -math.log(101.)
        return values
