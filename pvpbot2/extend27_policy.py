"""Observation-only, single-decision F27 windows.

These are narrow empirical projections of the D/F and E/G/I/N probes. They are not a
trajectory predictor, proof of safety near walls, or an input sequence.
Only the immutable marker and its digest opt a policy into these features.
"""
from __future__ import annotations
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .space_policy import SceneAdapter
from .space_table import IDLE, LIGHT, RUN, RUN_H, Scene


class Snapshot(NamedTuple):
    scene: Scene
    height: float
    held: frozenset[str]


class WindowAdapter(SceneAdapter):
    """Read six extra values already present in the actor's own short history."""
    keys = ('space', 'w', 'a', 's', 'd')

    def __init__(self, schema):
        super().__init__(schema)
        base = schema
        while 'prefix_schema' in base:
            base = base['prefix_schema']
        size, width = base['short_shape']
        names = ['height_over_5', *('held_' + k for k in self.keys)]
        extra = [(size-1) * width + base['short_names'].index(k) for k in names]
        self.columns = np.concatenate((self.columns, extra))

    def _decode(self, row):
        scene = super()._decode(row[:-6])
        if scene is None or any(bit not in (0., 1.) for bit in row[-5:]):
            return None
        return Snapshot(scene, row[-6] * 5., frozenset(k for k, bit in zip(self.keys, row[-5:]) if bit))


class Extend27:
    """Use only the action frame, never a future reaction or a script signal."""
    feature_names = ('r1_hold27', 'r2_reset27', 'r2_rear27')
    adapter = WindowAdapter

    def __init__(self):
        self.digest = sha256(Path(__file__).read_bytes()).hexdigest()

    @staticmethod
    def features(state):
        if state is None:
            return 0., 0., 0.
        s, height, keys = state
        # A heavy hit is visible as enemy stagger before the existing
        # once-per-source recovery choice. Encourage the established reset
        # against an immediate reply, never as a prediction of a roll catch.
        # No velocity test during attack step / stagger displacement.
        if (s.us == RUN_H and s.enemy == 5204 and 22. <= s.our_f <= 23.1
                and 2.45 <= s.enemy_f <= 5.1 and .95 <= s.distance <= 1.86
                and abs(height) <= .08 and s.our_cos >= .90 and s.enemy_cos >= .85):
            return 0., 1., 0.
        # Current height and alignment can be checked. The 8822-D observation
        # does not include absolute arena coordinates or prospective wall hits.
        if not (isfinite(height) and abs(height) <= .08 and s.our_cos >= .985
                and s.our_side <= .035 and s.enemy_side <= .055):
            return 0., 0., 0.
        # F: standing already clear. Calibrated on the actual R1 request,
        # not on the planned phase at the opponent's animation onset. At
        # F2.5 it was ambiguous whether another half-frame would be observed.
        if (s.us == IDLE and not keys and s.enemy == LIGHT and s.enemy_cos >= .97
                and 4.41 <= s.distance <= 5.11 and 2.98 <= s.enemy_f <= 3.02
                and abs(s.our_speed) <= .02 and abs(s.enemy_speed) <= .03):
            return 1., 0., 0.
        # D: a rear roll has started while we are already running forwards.
        # A standing start or ambiguous direction never substitutes for it.
        if (s.us == RUN and keys == {'space', 'w'} and s.enemy == 27111
                and s.enemy_cos >= .94 and 2.10 <= s.distance <= 2.90
                and 0. <= s.enemy_f <= .51 and .13 <= s.our_speed <= .215
                and -.16 <= s.enemy_speed <= -.035):
            return 0., 0., 1.
        return 0., 0., 0.
