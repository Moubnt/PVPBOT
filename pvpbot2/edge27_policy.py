"""Optional, one-tick evidence for the *start* of a retreat.

The archived input lacks absolute arena positions and a guarantee that
the next sprint release is available. Keep this projection for comparison
with shadow traces. It grants neither a light attack nor a roll, carries no
commitment, and does not replace the per-frame timing gate.
"""
from hashlib import sha256
from pathlib import Path

from .chase27_policy import Chase27
from .space_table import IDLE, LIGHT


class Edge27(Chase27):
    feature_names = (*Chase27.feature_names, 'preload_edge27')

    def __init__(self):
        super().__init__()
        self.digest = sha256(self.digest.encode() + Path(__file__).read_bytes()).hexdigest()

    def features(self, state):
        base = super().features(state)
        if state is None:
            return (*base, 0.)
        s, height, keys = state
        # Inner part of the tested M/P strip. A late direction change is
        # outside the experiment. Never continue this hint on a later frame.
        start = (s.us == IDLE and keys == {'space'} and s.enemy == LIGHT
                 and 0. <= s.enemy_f <= 1.01 and s.delay == 0.
                 and abs(height) <= .08 and 2.90 <= s.distance <= 3.20
                 and s.our_cos >= .985 and s.enemy_cos >= .98
                 and abs(s.our_speed) <= .025 and abs(s.enemy_speed) <= .035
                 and s.our_side <= .03 and s.enemy_side <= .03)
        return (*base, float(start))
