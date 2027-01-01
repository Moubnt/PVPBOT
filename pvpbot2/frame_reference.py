"""Frozen evaluation reference, never a learner or a training action source.

Uses only the currently observed opponent animation and its table windows.
Its purpose is to check whether the observation/actuator can evade at all;
success here is not reinforcement-learning evidence.
"""
import math

import numpy as np


class FrameRollReference:
    def __init__(self, frames, lead_seconds=.2):
        if not math.isfinite(lead_seconds) or not 0 <= lead_seconds <= .5:
            raise ValueError("reference lead must be finite in [0,.5]")
        self.frames = frames
        self.lead_seconds = float(lead_seconds)
        self.last_id = None
        self.last_phase = None
        self.instance = 0
        self.requested = False

    def act(self, enemy, mask, *, now):
        action = np.zeros(3, dtype=np.int64)
        mask = np.asarray(mask, dtype=bool)
        if (mask.shape != (16,) or not all(mask[i] for i in (0, 9, 12))
                or mask[[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14, 15]].any()):
            raise ValueError("frame reference requires a stationary None/Roll-only 16-option mask")
        identity = enemy.get("animation_internal_id")
        phase = enemy.get("animation_elapsed_seconds")
        stamp = enemy.get("sample_ended")
        valid = (enemy.get("valid") and enemy.get("animation_clock_observed")
                 and type(identity) is int and isinstance(phase, (int, float))
                 and math.isfinite(phase) and isinstance(stamp, (int, float))
                 and 0 <= now-stamp <= .075)
        if not valid:
            return action, None
        if (identity != self.last_id or self.last_phase is None or phase < self.last_phase-.025):
            self.instance += 1
            self.requested = False
        self.last_id, self.last_phase = identity, phase
        if self.requested or not mask[13]:
            return action, None
        desc = self.frames.describe(identity, phase)
        windows = [w for w in desc.get("attack_windows", [])
                   if w.get("time_to_end", -1) > 0 and w.get("time_to_start", 1e9) <= self.lead_seconds]
        if windows:
            action[2] = 1
            self.requested = True
            return action, dict(source_internal_id=identity, source_phase_s=phase,
                observation_time=now, instance=self.instance, lead_seconds=self.lead_seconds,
                attack_windows=windows, training_action=False,
                reference_definition="one_roll_request_per_observed_attack_instance_at_table_lead")
        return action, None
