"""V2230B. Treat a rolling light attack as the opener of its real R1 chain.

The original profile stays byte-identical so its battles can still be replayed.
Only use local observations through the decision tick. No extra restrictions
on running lights, confirmed hits, later combo attacks or guard cancels.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import profile2230 as base
from .reach2230 import T, LIMITS
from .space_table import LIGHT, ROLL_L

attach = base.attach


def signature():
    return sha256(bytes.fromhex(base.signature()) + Path(__file__).read_bytes()).hexdigest()


class Signals(base.Signals):
    def __init__(self, schema):
        super().__init__(schema)
        self.roll_light = list(self.clock.ids).index(ROLL_L)

    def rolling_opener_missed(self, r):
        """Require the full hit window and three more frames without HP loss."""
        c = self.cols
        lo, hi = T.a[ROLL_L]['active']
        hp = r[c['enemy_hp_fraction']]
        cap = r[c['enemy_max_hp_over_5000']]
        now = float(r[c['self_frame_phase_s_over_3']]) * 90.
        if not (0. < hp <= 1. and cap > 0. and now >= hi + 2.95):
            return False
        newer = None
        for j, tok in enumerate(self.past_ids):
            offset = self.width * j

            def val(name):
                return float(r[c[name] - offset])

            if r[tok] != self.roll_light or any(val(k) != 1. for k in (
                    'sample_present', 'self_valid', 'self_frame_phase_known',
                    'enemy_valid', 'enemy_hp_valid')):
                return False
            if (not 0. <= val('enemy_age_over_1') <= .075 or
                    val('enemy_hp_fraction') != hp or val('enemy_max_hp_over_5000') != cap):
                return False
            frame = val('self_frame_phase_s_over_3') * 90.
            age = val('age_fraction') * self.clock.history_secs
            if not (frame >= 0. and age >= 0. and abs(now - frame - 30. * age) <= 1.5):
                return False
            if newer and not (0. < age - newer[0] <= .076 and -.001 <= newer[1] - frame <= 2.6):
                return False
            if frame < lo:
                return True
            newer = age, frame
        return False

    def read(self, obs):
        z = super().read(obs)
        x = obs.detach().cpu().numpy()
        c = self.cols
        eligible = ((x[:, self.past_ids[0]] == self.roll_light)
                    & (x[:, c['distance_over_20']] * 20. > LIMITS[LIGHT + 10] + 1e-6))
        for i in np.flatnonzero(eligible):
            r = x[i]
            if (any(r[c[k]] != 1. for k in ('sample_present', 'self_valid', 'enemy_valid',
                    'position_valid', 'self_lock_observed', 'self_locked',
                    'control_available', 'control_state_observed')) or
                    r[c['maintenance_active']] or r[c['self_guard_reset_attack_ready']]):
                continue
            if self.rolling_opener_missed(r):
                # 0 is ordinary R1. Neither the stop-R1 nor the running branch
                # is an R1 continuation. The parent moves vetoed mass to Wait.
                z[i, 0] = 1.
                z[i, 21] = 1.
        return z


def equip(policy):
    base.equip(policy)
    policy.release_read = Signals(policy.full_tactic_schema)
    return policy
