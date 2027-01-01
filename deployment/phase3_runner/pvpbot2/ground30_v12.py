"""Optional first-thrust caution for far-apart, grounded non-sprinters."""
from .ground30_v11 import *
from . import ground30_v11 as v11
from .escape28 import _guide


def separation_contract():
    parent = stride_contract()
    return dict(version='mirror_ground30_v12', base=parent['base'],
                source=sha256(Path(__file__).read_bytes() + bytes.fromhex(parent['source'])).hexdigest())


@lru_cache(maxsize=1)
def _horizon():
    # Include up to four observation ticks for the request and animation change.
    return _guide().ph.a[LIGHT]['active'][1] - 1 + 4


def far_opening_risk(row):
    if not row or not row[0]:
        return 0.
    (s, height, _), _, _ = row
    if (s.committed or s.us not in MOBILE or s.enemy not in MOBILE
            or RUN in (s.us, s.enemy) or not 6. <= s.distance < 10.
            or not abs(height) <= .08 or not .35 <= s.our_cos <= 1.01
            or not 0. <= s.enemy_f < 90 or not 0. <= s.our_f < 90
            or not -.30 <= s.enemy_speed <= .30 or not -.30 <= s.our_speed <= .30):
        return 0.
    # Reach already includes our thrust step. Only extrapolate our own
    # locomotion until the startup, and the foe's radial speed until contact.
    cover = distances()[0] + 4 * max(0., s.our_speed) + _horizon() * max(0., s.enemy_speed)
    return .93 if s.distance > cover + .35 else 0.


class SeparationAdapter(StrideAdapter):
    def _scenes(self, x):
        result = super()._scenes(x)
        # Remove reach history, nine pursuit fields and two run transition fields.
        body = x[:, :-(self.tail+9+2)]  # distance column is in units of 20 metres
        take = np.flatnonzero((body[:, self.pending_index] == 0)
                              & (body[:, self.start_data+10] >= .30))
        if len(take):
            for k, row in zip(take, ClockAdapter._scenes(self, body[take])):
                old = result[k]
                risk = far_opening_risk(row)
                if risk > old[1] and not old[2] and not old[8]:
                    result[k] = ('far_ground_opening', risk, *old[2:])
        return result


class GroundTiming(v11.GroundTiming):
    def __init__(self, schema, config):
        if config['ground30'] != separation_contract():
            super().__init__(schema, config)
            return
        parent = dict(config, ground30=stride_contract())
        parent['sha256'] = digest(parent)
        super().__init__(schema, parent)
        self.config = config
        self.edges = SeparationAdapter(schema, config['pursuit70'])
