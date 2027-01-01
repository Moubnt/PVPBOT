"""Opt-in mirror advice. Soften the choice *before* a distant forced reset."""
from .ground30_v7 import *
from . import ground30_v7 as v7
from .space_table import RUN_H


def entry_contract():
    previous = outbound_contract()
    content = Path(__file__).read_bytes() + bytes.fromhex(previous['source'])
    return dict(version='mirror_ground30_v8', base=previous['base'],
                source=sha256(content).hexdigest())


def entry_risks(row):
    """Separate voluntary R1 and the earlier Guard intent; never cancel a prefix.

    These are deliberately distant cases. A point-blank hit into fastest
    reset, an inbound opponent and a covered roll catch retain their choices.
    """
    if not row or not row[0]:
        return 0., 0.
    (s, height, _), _, _ = row
    if (s.committed or not abs(height) <= .08 or not 4.8 <= s.distance < 10.
            or not -.32 <= s.enemy_speed <= .03 or not 0 <= s.enemy_f < 90
            or not .35 <= s.our_cos <= 1.01):
        return 0., 0.
    # An outward roll stopped by a wall can have zero measured speed.
    # At very long range the target would stay outside R1 even if stationary.
    outward = ((s.enemy == 27110 and s.enemy_cos <= -.25)
               or (s.enemy == 27111 and s.enemy_cos >= .35))
    if s.us in MOBILE and outward and s.enemy_f < 20:
        if s.distance >= 5.15 and s.enemy_speed <= .01:
            return .985, 0.
    if s.us not in (RUN_H, LIGHT) or not 0 <= s.our_f < 12:
        return 0., 0.
    if not (s.enemy in MOBILE or (outward and s.enemy_f < 22)):
        return 0., 0.
    # Reach of running heavy is much greater than R1. Do not discourage
    # the initial running heavy or change a light after a committed reset.
    if s.us == RUN_H:
        if s.distance >= 7. or (s.distance >= 5.6 and s.enemy_speed <= -.085):
            return 0., .985
    elif s.distance >= 5.2 and s.enemy_speed <= .01:
        return 0., .985
    return 0., 0.


class EntryAdapter(OutboundAdapter):
    def _scenes(self, x):
        result = super()._scenes(x)
        # Recheck only usable rows. In particular do not interpret a
        # pending guard, a maintenance request or a stale light as a choice.
        take = np.flatnonzero(x[:, self.pending_index] == 0)
        if len(take):
            for i, row in zip(take, ClockAdapter._scenes(self, x[take, :-9])):
                light, reset = entry_risks(row)
                if not (light or reset):
                    continue
                old = result[i]
                result[i] = ('far_reset_entry' if reset else 'outside_rolling_target',
                             max(old[1], light), *old[2:5], max(old[5], reset), *old[6:])
        return result


class GroundTiming(v7.GroundTiming):
    def __init__(self, schema, config):
        if config['ground30'] != entry_contract():
            super().__init__(schema, config)
            return
        # Same calibrated pursuit settings and all original admission gates.
        # Build V7 with its original identity, then add the entry-only check.
        parent = dict(config, ground30=outbound_contract())
        from .punish_light_exploration import digest
        parent['sha256'] = digest(parent)
        super().__init__(schema, parent)
        self.config = config
        self.edges = EntryAdapter(schema, config['pursuit70'])
