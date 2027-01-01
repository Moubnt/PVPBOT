"""A local exploration experiment for the choice after a running heavy hit.

No commitment is stored. An early chase and a buffered enemy attack look
alike here. Only the later, observed 27111 uses the separate chase signal.
"""
from hashlib import sha256
from pathlib import Path

from .chase27_policy import Chase27
from .space_table import RUN, RUN_H


class Follow27(Chase27):
    feature_names = (*Chase27.feature_names, 'sustain27', 'consider_wait27')

    def __init__(self):
        super().__init__()
        self.digest = sha256(self.digest.encode() + Path(__file__).read_bytes()).hexdigest()

    def features(self, state):
        base = super().features(state)
        if state is None:
            return (*base, 0., 0.)
        s, height, held = state
        if not (s.enemy == 5204 and abs(height) <= .08 and s.our_cos >= .94
                and s.enemy_cos >= .9 and 'space' in held and .82 <= s.distance <= 2.1):
            return (*base, 0., 0.)
        body = (s.us == RUN_H and 22. <= s.our_f < 39. and
                16.5 <= s.our_f - s.enemy_f <= 20.7)
        # Direction can be sampled before a queued reset becomes visible.
        # This is a preference for continuing an existing advance only.
        advancing = 'w' in held and not base[3] and body
        # No running attack advice for a standing start. Allow a stationary
        # policy or a selected guard reset to proceed on its own.
        approach = (s.us == RUN and 0 <= s.our_f <= 6.6
                    and 17.5 <= s.enemy_f < 26. and s.distance <= 1.85)
        prepared = held == {'w', 'space'} and ((body and s.our_f >= 32.) or approach)
        return (*base, float(advancing), float(prepared))


def wait_shift(logits, masks, prepared):
    """Temper excess Light confidence over Wait, only in the measured setup.

    The first observed unguarded follow-ups had log odds above ten. A
    conventional two-unit discount has negligible impact there. Apply a
    temperature of 20 to positive odds before the ordinary two-unit hint.
    Both choices retain gradients. Other tactics keep their mass. No tilt
    when a defensive choice is open, or when continuation is mandatory.
    """
    import torch
    allowed = (prepared > 0) & masks[:, 0] & masks[:, 2] & ~masks[:, 1] & ~masks[:, 10]
    positive = torch.clamp(logits[:, 2] - logits[:, 0], min=0., max=32.)
    return torch.where(allowed, -.95 * positive - 2., torch.zeros_like(positive))
