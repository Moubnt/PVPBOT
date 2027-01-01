"""Optional first-R1 pressure diagnostics, using a WindowAdapter snapshot.

The caller supplies a legal ordinary-light decision, maintains the action
mask and applies the two coefficients only to that branch.  No action queue,
future input, HP label, strategy version, or absolute arena position is used.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

from .escape28 import Escape28, HURT, NONE
from .space_table import LIGHT, ROLL_L, RUN


def digest() -> str:
    """Include the previous calibrated step, reach and cancellation tables."""
    return sha256(Path(__file__).read_bytes() + bytes.fromhex(Escape28().digest)).hexdigest()


def classify(snapshot):
    """Return a diagnostic reason and mutually exclusive strong/weak weights."""
    if snapshot is None:
        return 'unknown', NONE
    s, height, held = snapshot
    if s.us not in HURT:
        # Preserve the measured opening rather than reducing neutral pressure
        # whenever an immobile opponent could theoretically react in 150 ms.
        q = Escape28.estimate(snapshot)
        if q is not None and q.advice[0]:
            return 'running_out', (1., 0.)
        if q is not None and q.advice[1]:
            return 'idle_150ms', (0., .39 * .15 / 1.55)
        return 'neutral', NONE

    if (s.committed or s.enemy not in (LIGHT, ROLL_L, RUN)
            or not 5.95 <= s.our_f <= 12.05 or not 1.65 <= s.distance <= 5.
            or not abs(height) <= .08 or not abs(s.our_cos) <= 1.001
            or not abs(s.enemy_cos) <= 1.001 or not 0. <= s.our_side <= .05
            or not 0. <= s.enemy_side <= .05 or not abs(s.our_speed) <= .27
            or not -.27 <= s.enemy_speed <= .04
            or not isfinite(s.enemy_f) or s.enemy_f < 0.):
        return 'excluded', NONE

    late = s.our_f > 10.05
    if late and s.distance < 2.25:
        return 'late_close', NONE
    # A moving body with a run animation is stronger evidence than the
    # appearance of the same animation at F0 before any speed is visible.
    if s.enemy == RUN and s.enemy_speed <= -.06 and s.our_cos >= .97 and s.distance >= 2.:
        return 'running_out', (1., 0.)
    if s.enemy_cos < .90:
        return 'turning', NONE

    off_axis = s.our_cos < .94
    if off_axis and (s.distance < 2.30 or s.enemy == RUN or s.enemy_cos < .97):
        return 'off_axis', NONE
    if late or off_axis:
        # Upper bound only: give a turning attacker perfect instant aim.
        # F10 and later are identical for the R1 gate (opens at F7), and
        # the short-stun projection has zero residual self-step. Restrict
        # this extension to small, already-unlocked, late request windows.
        bound = replace(s, our_f=min(10., s.our_f),
                        our_cos=1. if off_axis else s.our_cos)
        q = Escape28.estimate((bound, height, held))
    else:
        q = Escape28.estimate(snapshot)
    if q is None:
        return 'unknown', NONE
    if off_axis:
        return ('turn_bound', (0., 1.)) if q.move_margin <= -.15 else ('off_axis', NONE)
    if s.our_cos < .97:
        return 'off_axis', NONE
    if s.enemy == RUN:
        # Never infer intent from a run animation alone. Keep close attacks.
        if s.distance >= 2. and s.enemy_speed <= .02 and q.move_margin <= -.35:
            return 'run_available', (0., 1.)
        return 'run_uncertain', NONE
    if s.distance >= 1.80 and q.move_margin <= -.15:
        # Still escapable without the earliest prepared cancellation. Distinct
        # from confirmed retreat: this is a possible move, not a known input.
        return 'ordinary_cancel', (.85, 0.)
    if s.distance >= 1.80 and q.fast_margin <= -.25:
        return 'prepared_cancel', (0., 1.)
    if s.distance >= 2. and q.fast_margin <= -.18:
        return 'thin_margin', (0., .50)
    if (s.enemy == LIGHT and s.our_f >= 6.95 and s.enemy_f >= 20.95
            and s.distance < 1.80 and q.fast_margin <= -.25):
        return 'close_edge', (0., .35)
    return 'close', NONE


def features(snapshot) -> tuple[float, float]:
    """For strong -3.8 / weak -1.55 light logits. Never changes legality."""
    return classify(snapshot)[1]
