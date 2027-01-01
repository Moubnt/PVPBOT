"""Mirror table versions with distinct, byte-bound advice for each checkpoint."""
from hashlib import sha256
from pathlib import Path

from . import ground30_v2 as v2
from .ground30_v2 import (BEFORE, DISPATCH, GROUND, MOBILE, Advice, ClockAdapter,
                          EdgeAdapter, FollowAdapter, advise, contract, follow,
                          follow_contract, reweight, verify_pre_dispatch_build)
from .punish_light_exploration import TimingPrior
from .space_table import LIGHT


def approach_contract():
    previous = follow_contract()
    content = Path(__file__).read_bytes() + bytes.fromhex(previous['source'])
    return dict(version='mirror_ground30_v3', base=previous['base'],
                source=sha256(content).hexdigest())


def approach(row, previous, *, stale=False):
    """Step height can invalidate a hit estimate without making pursuit invalid."""
    if not row or not row[0] or stale:
        return previous
    (s, height, keys), energy, _ = row
    if (s.committed or s.us not in MOBILE or abs(height) > .36
            or not -.27 <= s.enemy_speed <= .27):
        return previous
    d = s.distance
    # An early enemy thrust advances; allow the measured counters around 5m.
    # Beyond that, a stopped late R1 can end up facing the *next* thrust.
    if (s.enemy == LIGHT and 0 <= s.enemy_f <= 6 and abs(height) <= .08
            and 5.5 <= d <= 8.5 and s.our_speed <= .035 and not previous.exposed):
        return previous._replace(first=max(previous.first, .68), reason='far_counter')
    if (s.enemy not in MOBILE or not 3.8 <= d <= 8.6
            or s.enemy_side > .30 or s.enemy_speed > .02 or energy * 135 < 36):
        return previous
    # During WA / WD sprint the body normally faces about 45 degrees off-axis.
    # It may still be advancing. No new movement from stale or facing-away data.
    held = 'w' in keys and 'space' in keys and 's' not in keys
    if s.our_cos < .54 and not (held and s.our_cos >= .38):
        return previous
    drive = (5.0 if held else 3.65) if d >= 4.20 else (3.2 if held else 1.65)
    return previous._replace(press=max(previous.press, drive))


class ApproachAdapter(FollowAdapter):
    def _scenes(self, x):
        # Read the same two historical bins used by V2. A cancelled request
        # never supplies a positive movement recommendation.
        old = super()._scenes(x)
        data = x[:, :-4]
        stale = (data[:, self.pending_index] == 1) & (data[:, self.physical_index] == 0)
        raw = ClockAdapter._scenes(self, data)
        return [approach(r, prev, stale=bad) for r, prev, bad in zip(raw, old, stale)]


class GroundTiming(v2.GroundTiming):
    def __init__(self, schema, config):
        self.approaching = config['ground30'] == approach_contract()
        if not self.approaching:
            super().__init__(schema, config)
            return
        TimingPrior.__init__(self, schema, config)
        self.edges = ApproachAdapter(schema)
        self.following = False

    def context(self, obs):
        if not self.approaching:
            return super().context(obs)
        result = TimingPrior.context(self, obs)
        v = obs.new_tensor([row[1:] for row in self.edges.scenes(obs)]).reshape(-1, 4)
        base = result['space_delta']
        free = (base[:, 0] <= 0) & (base[:, 1] <= 0) & (base[:, 2] >= 0)
        # Use one bounded movement preference. Do not add the V2 bonus again.
        base[:, 2] = (base[:, 2] + free * v[:, 2]).clamp(max=5.)
        # Keep verified punish/catch timing untouched.
        v[:, 0] *= (base[:, 0] <= 0) & (base[:, 1] <= 0)
        result['ground_advice'] = v
        return result