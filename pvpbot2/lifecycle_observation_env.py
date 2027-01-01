"""P0/A regression with the explicitly extended D observation layout.

This changes no action, reward or trial rule. The old history vector remains
the complete prefix. Only observed original-life flags are appended; P0/A
close on first death and never claim an active D drainage interval.
"""
import gymnasium as gym
import numpy as np

from .boundary_ppo import BoundaryFrame
from .live_env import LiveBackend
from .model_migration import make_appended_normalization, make_defense_normalization


class LifecycleObservationBackend(LiveBackend):
    def __init__(self, *args, append_defense_cadence=False, **kwargs):
        if type(append_defense_cadence) is not bool:
            raise ValueError("append_defense_cadence must be an explicit boolean")
        self.append_defense_cadence = append_defense_cadence
        super().__init__(*args, **kwargs)
        self.prefix_dimension = self.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(-1, 1,
            shape=(self.prefix_dimension + 4 + 4 * append_defense_cadence,), dtype=np.float32)

    def fixed_normalization(self):
        result = make_appended_normalization(super().fixed_normalization(), old_dimension=self.prefix_dimension)
        if self.append_defense_cadence:
            result = make_defense_normalization(result, old_dimension=self.prefix_dimension + 4)
        return result

    def _frame(self, row):
        frame = super()._frame(row)
        # begin_next_episode builds its first observation before ledger.begin;
        # the previous episode's terminal latch must not enter the new baseline.
        dead = self.ledger.dead_latched if self.active else (False, False)
        suffix = np.asarray([float(dead[0]), float(dead[1]), 0., 0.], dtype=np.float32)
        if getattr(self, "append_defense_cadence", False):
            # A keeps direction/sprint closed; no running clock is invented.
            suffix = np.concatenate((suffix, np.zeros(4, dtype=np.float32)))
        return BoundaryFrame(np.concatenate((frame.observation, suffix)), frame.sample_id,
                             frame.episode_id, frame.sampled_at)

    def public_configuration(self):
        return {**super().public_configuration(), "lifecycle_observation": {
            "prefix_dimension": self.prefix_dimension, "appended_dimension": 4,
            "purpose": "P0/A regression of an explicitly migrated D model",
            "draining": False,
            "defense_cadence_appended_dimension": 4 if self.append_defense_cadence else 0,
            "defense_cadence_values": [0., 0., 0., 0.] if self.append_defense_cadence else [],
            "direction_and_sprint_choices_closed": True}}
