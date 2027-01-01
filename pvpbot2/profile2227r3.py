"""Frozen F27 trial: commit only to available, measured roll-tail strikes.

No cross-tick input plan. Keep the entire original distribution outside the
verified region, including prior commitments, retreat rolls and turn choices.
"""
from hashlib import sha256
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from . import profile2227r2 as previous
from .catch28 import advise as measured
from .first_light_guide import LIMITS
from .running_heavy_guide import ADVANCE, LAGS
from .reach2227 import _TABLE
from .release2227 import ReleaseDistribution
from .space_table import FREE, IDLE, RUN, LIGHT, RUN_L, RUN_H, _val

# Each code maps to exactly one native direction, Keep and attack.
# Never manufacture sprint, neutral brake, Guard or a new direction.
IDLE_R1, WALK_R1, CHASE_R2, CHASE_R1 = range(1, 5)
_W = frozenset(('w',))
_SPRINT = _W | {'space'}
_BACK = 27111
_ROLL = frozenset(_TABLE.rolls)


def _inside(s, move, lags):
    """Require overlap, at that same blade frame, for both travel curves
    at every delay. An earlier/later maximum reach cannot satisfy the test.
    Never re-use sprint windup distance as a second input advance.
    """
    a = _TABLE.a[move]
    lo, hi = LIMITS[s.enemy]
    travel = _TABLE.rolls[s.enemy]
    for lag in lags:
        for line in (travel['travel'], travel['travel_other']):
            ok = False
            for k in range(*a['active']):
                t = s.enemy_f + lag + k
                begin, end = max(t, lo), min(t + 1., hi)
                if end - begin < .25:
                    continue
                # The farther end of the supporting interval is conservative.
                f = end if s.enemy == _BACK else begin
                delta = _val(line, f) - _val(line, s.enemy_f)
                dist = s.distance + delta if s.enemy == _BACK else s.distance-delta*s.enemy_cos
                if move == RUN_H:
                    advance = ADVANCE[k-16] + (lag-1.5)*.19
                else:
                    advance = _TABLE._curve(s, move)[k]
                # Avoid a crossing, body contact or an edge-of-tip gamble.
                if .76 <= dist-advance <= a['reach'][k]-a['uncertainty']:
                    ok = True
                    break
            if not ok:
                return False
    return True


def proposal(snapshot, points):
    if snapshot is None or not 24 <= points <= 155:
        return 0
    s, height, held = snapshot
    if (s.us not in FREE or s.committed or s.enemy not in (27110, _BACK)
            or not _TABLE._valid(s) or not 0 <= s.enemy_f <= 4.
            or not abs(height) <= .08 or s.our_cos < .985 or s.enemy_cos < .97
            or s.our_side > .035 or s.enemy_side > .055):
        return 0
    known = measured(snapshot, min(1., points/135.))
    if s.us == RUN:
        if s.enemy != _BACK or held != _SPRINT or points < 35:
            return 0
        if known.heavy == 1.:
            return CHASE_R2
        if not (.13 <= s.our_speed <= .215 and -.16 <= s.enemy_speed <= -.035):
            return 0
        if _inside(s, RUN_H, LAGS):
            return CHASE_R2
        if _inside(s, RUN_L, (1.5, 2., 2.5)):
            return CHASE_R1
        return 0
    if s.us == IDLE and s.our_f >= 3. and not held and abs(s.our_speed) <= .025:
        if known.light == 1.:
            return IDLE_R1
        code, lags = IDLE_R1, LAGS
    elif s.us != IDLE and held == _W and .01 <= s.our_speed <= .11:
        code, lags = WALK_R1, (1.5, 2., 2.5)
    else:
        return 0
    if s.enemy == _BACK:
        if not -.20 <= s.enemy_speed <= -.025:
            return 0
    elif not .065 <= s.enemy_speed <= .28:
        return 0
    return code if _inside(s, LIGHT, lags) else 0


class CatchSignals(previous.r1.ProfileSignals):
    def __init__(self, schema):
        super().__init__(schema)
        self.roll_tokens = tuple(i for i, v in enumerate(self.clock.ids) if v in _ROLL)

    def read(self, obs, weights):
        prior, z = super().read(obs, weights)
        x = obs.detach().cpu().numpy()
        tokens = x[:, self.tokens[1]]
        indices = np.flatnonzero(np.isin(tokens, self.roll_tokens))
        extra = z.new_zeros((len(x), 1))
        if len(indices):
            rows = self.clock.scenes(prior[indices.tolist()])
            for i, row in zip(indices, rows):
                if (row and row[0] and x[i, self.cols['enemy_age_over_1']] <= .035
                        and x[i, self.cols['self_age_over_1']] <= .035):
                    extra[i, 0] = proposal(row[0], float(z[i, 6]))
        return prior, torch.cat((z, extra), dim=1)


class CatchDistribution(ReleaseDistribution):
    def narrow(self, masks):
        self.catches = ()
        if masks is None or self.release is None:
            return masks
        z, _ = self.release
        codes = z[:, 19].long()
        if not codes.any():
            return masks
        m = torch.as_tensor(masks, dtype=torch.bool, device=z.device).reshape(-1, self.total_logits)
        direction = (codes != IDLE_R1).long()
        keep = torch.zeros_like(codes)
        heavy = codes == CHASE_R2
        sprint = heavy | (codes == CHASE_R1)
        attack = 2 + heavy.long()
        ix = torch.arange(len(m), device=z.device)
        col = sprint.long() + heavy.long()
        # All original vetoes are checked with Wait still present. No forced
        # attack with a risk discount, stop veto, or legal dodge window.
        ok = ((codes != 0) & m[ix, direction] & m[:, 9] & m[:, 12] & ~m[:, 13]
              & m[ix, 12+attack] & ~z[:, 10].bool() & ~z[ix, col].bool()
              & (z[ix, 12+col] >= .99999) & (self.running == sprint)
              & (self.sprint_held == sprint) & ~self.jumping
              & ~(self._special(direction, keep) & z[:, 16].bool())
              & ~self._blocked_for(direction, keep)
              & ~(heavy & self._heavy_blocked_for(keep)))
        if not ok.any():
            return masks
        use = ix[ok]
        result = m.clone()
        result[use] = False
        result[use, direction[use]] = True
        result[use, 9] = True
        result[use, 12+attack[use]] = True
        self.catches = tuple(use.tolist())
        return result

    def apply_masking(self, masks):
        return super().apply_masking(self.narrow(masks))

    def sample_fixed_controls(self, mask, direction_index, sprint_index):
        return super().sample_fixed_controls(self.narrow(mask), direction_index, sprint_index)

    def sample_variable_controls(self, mask):
        return super().sample_variable_controls(self.narrow(mask))


def _distribution(policy, latent_pi):
    if policy.training or not isinstance(policy.release_read, CatchSignals):
        raise RuntimeError('roll catch requires its frozen evaluation distribution')
    # frozen_inference._cpu_policy_copy intentionally drops the temporary
    # distribution and its graph. Rebuild it before the first warm-up draw.
    if not isinstance(policy.action_dist, CatchDistribution):
        policy.action_dist = CatchDistribution(tuple(policy.action_space.nvec),
            attack_facing_rule=policy.attack_facing_rule, heavy_tap_scope=policy.heavy_tap_scope,
            punish_config=policy.punish_light_exploration)
    dist = policy.action_dist
    dist.lazy_conditional_inference = (not torch.is_grad_enabled()
        and latent_pi.device.type == 'cpu' and latent_pi.shape[0] == 1)
    return dist.proba_distribution(policy.action_logits_from_latent(latent_pi)).set_context(
        **policy._sprint_attack_context)


def equip(policy):
    # This override belongs solely to this loaded evaluation instance.
    # The archive, other actors and process-wide class remain untouched.
    previous.equip(policy)
    policy.release_read = CatchSignals(policy.full_tactic_schema)
    policy._get_base_action_dist_from_latent = MethodType(_distribution, policy)
    return policy


def signature():
    files = (Path(__file__), Path(__file__).with_name('first_light_guide.py'),
             Path(__file__).with_name('running_heavy_guide.py'))
    return sha256(bytes.fromhex(previous.signature()) +
                  b''.join(f.read_bytes() for f in files)).hexdigest()


attach = previous.attach
