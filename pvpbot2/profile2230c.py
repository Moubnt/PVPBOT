"""V2230C. Account for a regular light during the RUN-to-neutral transition."""
from hashlib import sha256
from pathlib import Path

from . import profile2230b as previous
from .space_table import RUN

attach = previous.attach


def signature():
    return sha256(bytes.fromhex(previous.signature()) + Path(__file__).read_bytes()).hexdigest()


class Signals(previous.Signals):
    def __init__(self, schema):
        super().__init__(schema)
        self.run_token = list(self.clock.ids).index(RUN)
        self.direction_cols = tuple(self.cols['held_' + k] for k in 'wasd')

    def read(self, obs):
        z = super().read(obs)
        # Running animation can persist after all four keys are up. R1
        # issued on that tick may come out as a standing light. Retain
        # the running check AND the ordinary R1 veto already computed
        # from this same observation. No restriction on movement or R2.
        run = obs[:, self.past_ids[0]] == self.run_token
        neutral = (obs[:, self.direction_cols] == 0).all(dim=1)
        fallback = run & neutral & (obs[:, self.cols['held_keys_observed']] == 1) & (obs[:, self.cols['held_space']] == 1)
        z[:, 1] = z[:, 1].maximum(z[:, 0] * fallback)
        return z


def equip(policy):
    previous.equip(policy)
    policy.release_read = Signals(policy.full_tactic_schema)
    return policy
