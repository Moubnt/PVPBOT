"""Post-hit pressure and a separately observed, already started rear roll."""
from hashlib import sha256
from pathlib import Path
from .extend27_policy import Extend27, WindowAdapter
from .space_table import RUN, RUN_H


class Chase27:
    feature_names = ('r1_hold27', 'r2_reset27', 'r2_rear27', 'press27', 'chase27')
    adapter = WindowAdapter

    def __init__(self):
        self.base = Extend27()
        self.digest = sha256(self.base.digest.encode() + Path(__file__).read_bytes()).hexdigest()

    def features(self, state):
        f = self.base.features(state)
        if state is None:
            return (*f, 0., 0.)
        s, height, keys = state
        if (not abs(height) <= .08 or 'space' not in keys or
                not (s.our_cos >= .90 and s.enemy_cos >= .85)):
            return (*f, 0., 0.)
        # The adapter does not expose a deferred reset intent. Do not guess
        # while a selected reset could be waiting for its physical dispatch.
        # The first decision has not dispatched a reset yet. The late sample
        # requires the same uncommitted R2 body with no guard or pending input.
        first = bool(f[1]) and s.our_f < 23.
        late = (s.us == RUN_H and s.enemy == 5204 and 34. <= s.our_f <= 36.
                and 16.5 <= s.our_f - s.enemy_f <= 20.7 and .95 <= s.distance <= 2.30)
        # Shoulder contact changes radial speed. Test actual sprint + heading,
        # not a minimum running speed that would reject a blocked advance.
        close = (s.us == RUN and s.enemy == 27111 and 0. <= s.enemy_f <= .55
                 and keys == {'w', 'space'} and .82 <= s.distance <= 1.08
                 and s.our_cos >= .98 and s.enemy_cos >= .98
                 and s.our_side <= .035 and s.enemy_side <= .035)
        return (*f, float(first or late), float(close))
