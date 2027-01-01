"""V2227-R4: check a rolling target before committing to a Guard reset.

The name of a roll is body-relative. An opponent rolling forward past our
shoulder can already be moving away. Use the observed travel axis and both
measured remaining-distance curves. Do not cancel accepted physical inputs.
"""
from hashlib import sha256
from math import hypot
from pathlib import Path

from . import profile2227r3 as previous
from .profile2227r2 import Guard as PriorGuard
from .profile2227r1 import FIRST, MAX_LIGHT
from .space_table import Scene, _val
from .reach2227 import _TABLE

VERSION = 'rolling_target_reset_4'


def outside_at_prefix(row):
    if row.get('external_gap') or len(row.get('slots') or ()) != 2:
        return False
    own, foe = row['slots']
    roll = foe.get('animation_internal_id')
    if roll not in (27110, 27111) or own.get('animation_internal_id') not in _TABLE.a:
        return False
    if not (own.get('locked') and own.get('lock_target_observed')
            and own.get('lock_target_handle') is not None
            and own['lock_target_handle'] == foe.get('local_id')):
        return False
    try:
        for actor in (own, foe):
            if not (actor['valid'] and actor['animation_clock_observed']
                    and actor['animation_speed'] == 1. and actor['hp'] > 0
                    and 0. <= row['read_ended'] - actor['sample_ended'] < .025):
                return False
        f, g = (a['animation_elapsed_seconds'] * 30. for a in (own, foe))
        if not (0. <= f < 90. and 0. <= g < 20.):
            return False
        x = own['position_x'] - foe['position_x']
        z = own['position_z'] - foe['position_z']
        dist = hypot(x,z)
        if not .1 < dist <= 12.:
            return False
        cos = (x*foe['facing_x'] + z*foe['facing_z'])/dist
        outward = -cos if roll == 27110 else cos
        if not .5 <= outward <= 1.001:
            return False
        trail = _TABLE.rolls[roll]
        # Count only the forced roll travel up to the first counter window.
        # Ignore height: the horizontal distance alone must be excessive.
        end = min(20., g+FIRST)
        remaining = min(_val(trail[key],end)-_val(trail[key],g)
                        for key in ('travel','travel_other'))
        us = Scene(dist, own['animation_internal_id'], roll, f, g)
        ours = max(0., _TABLE._me(us, _TABLE.lag))
        return dist + outward*max(0.,remaining) - ours > MAX_LIGHT + 1.e-6
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


class Guard(PriorGuard):
    def observe(self, row, control_available):
        super().observe(row, control_available)
        if (self.active and control_available and self.manager.backend.policy_version == 2227
                and self.prefix_due() and outside_at_prefix(row)):
            self.abort('roll_travel_outside_reset_r1', release=False)
            self.manager.backend.emit('reset_safety_brake',version=VERSION,source_sequence=row['sequence'])


def signature():
    return sha256(bytes.fromhex(previous.signature()) + Path(__file__).read_bytes()
                  + Path(__file__).with_name('boundary_ppo.py').read_bytes()).hexdigest()


equip = previous.equip


def attach(backend):
    previous.attach(backend)
    m = backend.full_tactic_manager
    m.guard_reset_option = Guard(m, version=m.guard_reset_option.version)
