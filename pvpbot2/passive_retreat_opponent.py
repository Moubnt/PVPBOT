"""Observable, non-learning mirror opponent: reactively retreat, light only >4m.

The shared backend remains the authority for actual Dodge/Attack cancellation,
threat timing, pending inputs and resources. No opponent plans or future state.
"""
from collections import Counter
import math

STYLE = 'passive_retreat4_v1'
VERSION = 'passive-retreat4-observed-mask334-v1'


class PassiveRetreatOpponent:
    def __init__(self, config):
        if config != dict(style=STYLE, version=VERSION, attack_distance_m=4.0):
            raise ValueError('unknown immutable passive opponent configuration')
        self.config = dict(config)

    def reset(self, *, seed, round_id, emit):
        self.round_id, self.emit = round_id, emit
        self.counts = Counter()
        self.row = None

    def observe(self, row, manager):
        self.row = row

    def choose(self, backend, mask, *, now):
        row = self.row
        distance = backend._distance(row)
        if not math.isfinite(distance):
            raise ValueError('passive opponent distance unknown')
        if not mask[9] or not mask[12]:
            raise ValueError('passive opponent requires original Keep/None options')
        # Roll is never opened here. The original frame/threat/resource mask
        # must allow it. Prefer straight retreat, then the legal back diagonals.
        # Index mapping is InputRuntime.DIRECTIONS: S=3, SA=6, SD=7.
        action, reason = (0, 0, 0), 'wait'
        if distance <= 4.0 and mask[13]:
            direction = next((d for d in (3, 6, 7) if mask[d]), None)
            if direction is not None:
                action, reason = (direction, 0, 1), 'observed_threat_retreat'
        elif distance > 4.0 and mask[14] and mask[0]:
            action, reason = (0, 0, 2), 'light_beyond_four_metres'
        if reason == 'wait' and not mask[0]:
            # Maintain the only allowed direction while an already accepted
            # roll owns it; do not invent a direction release or new request.
            action = (next(i for i in range(9) if mask[i]), 0, 0)
        assert all(mask[i] for i in (action[0], 9+action[1], 12+action[2]))
        self.counts[reason] += 1
        self.emit(dict(event='passive_retreat_decision', version=VERSION,
            round_id=self.round_id, observed_at=now, distance_m=distance,
            action=action, reason=reason, original_roll_allowed=bool(mask[13]),
            original_light_allowed=bool(mask[14]), learning=False,
            exclude_from_policy_inputs=True))
        return action

    def snapshot(self):
        return dict(config=self.config, choices=dict(self.counts), learning=False,
                    no_chase=True, no_future_information=True)
