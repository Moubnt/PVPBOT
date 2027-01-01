"""Frozen V2227 test. Neutral stop-R1 vs an already committed thrust."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import profile2227r4 as previous
from .profile2227r1 import STAND, _STRIKE
from .profile2227r3 import CatchSignals
from .reach2227 import _MOBILE, _TABLE, _lead, _target
from .space_table import LIGHT, RUN, _val


def stopped_short(s):
    """Do not give a released direction the reach of holding forward.

    The attacker can coast through one measured tick. Credit the other
    thrust up to its first cancel and keep the entire blade uncertainty.
    Compare at the same frame; a peak on a different frame cannot hit.
    """
    if (s is None or s.committed or s.us not in _MOBILE or
            not LIGHT <= s.enemy <= LIGHT + 50 or s.enemy not in _TABLE.a
            or not 0. <= s.enemy_f < 90. or not STAND < s.distance <= 20.):
        return False
    _, until = _target(s, None)
    lag = 6.46 if s.us == RUN else 4.
    coast = min(max(0., s.our_speed), max(0., _lead(s, LIGHT, lag)))
    travel = _TABLE.a[s.enemy]['advance']
    start = _val(travel, s.enemy_f)
    for k in range(*_STRIKE['active']):
        t = min(until, lag + k)
        advance = max(0., _val(travel, s.enemy_f + t) - start)
        reach = (_STRIKE['advance'][k] + _STRIKE['reach'][k]
                 + _STRIKE['uncertainty'] + coast + advance)
        if s.distance <= reach + 1.e-6:
            return False
    return True


class NeutralSignals(CatchSignals):
    def __init__(self, schema):
        super().__init__(schema)
        self.light_tokens = tuple(i for i,v in enumerate(self.clock.ids)
                                  if v in _TABLE.a and LIGHT <= v <= LIGHT+50)

    def read(self, obs, weights):
        prior, z = super().read(obs, weights)
        x = obs.detach().cpu().numpy()
        far = np.flatnonzero(z[:, 7].detach().cpu().numpy() > STAND)
        if not len(far):
            return prior, z
        use = far[np.isin(x[far, self.tokens[1]], self.light_tokens)]
        if len(use):
            for i, row in zip(use, self.clock.scenes(prior[use.tolist()])):
                if (row and row[0] and stopped_short(row[0][0])
                        and all(x[i,self.cols[key]] == 1. for key in (
                            'sample_present','self_valid','enemy_valid','position_valid',
                            'control_available','control_state_observed','self_lock_observed','self_locked'))):
                    # Only the stop branch. Preserve forward R1, roll,
                    # releases, the original attack vetoes and mandatory R1.
                    z[i, 16] = 1.
        return prior, z


def equip(policy):
    previous.equip(policy)
    policy.release_read = NeutralSignals(policy.full_tactic_schema)
    return policy


attach = previous.attach


def signature():
    return sha256(bytes.fromhex(previous.signature()) + Path(__file__).read_bytes()).hexdigest()
