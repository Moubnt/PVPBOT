"""Versioned mirror advice for an observed outward roll with a forward roll ID."""
from . import ground30_v6 as v6
from .ground30_v6 import *  # Keep previous contracts importable from the stable entry point.
from .ground30_v6 import v5
from .animation_categories import AnimationVocabulary


def pursuit_contract():
    # V6 used the then-current entry point bytes. They are now preserved
    # verbatim under a versioned file name, including original line endings.
    prev = spacing_contract()
    digest = sha256(bytes.fromhex(prev['source']))
    for name in ('ground30_v6.py', 'edge70.py', 'clock70.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return dict(version='mirror_ground30_v6', base=prev['base'], source=digest.hexdigest())


def outbound_contract():
    prev = pursuit_contract()
    return dict(version='mirror_ground30_v7', base=prev['base'],
                source=sha256(Path(__file__).read_bytes()+bytes.fromhex(prev['source'])).hexdigest())


def outward_roll(row):
    """A local forward roll can move away in world coordinates.

    Restrict to the early, distant approach. Both facing and measured
    velocity must agree. No extrapolation through a wall, threat or restart.
    """
    if not row or not row[0]:
        return False
    (s, height, _), _, _ = row
    return (s.us in MOBILE and not s.committed and s.enemy == 27110
            and 0 <= s.enemy_f <= 10 and 4.15 <= s.distance < 9.
            and -.32 <= s.enemy_speed <= -.035 and -1.01 <= s.enemy_cos <= -.25
            and abs(height) <= .08 and .35 <= s.our_cos <= 1.01)


class OutboundAdapter(PursuitAdapter):
    def __init__(self, schema, cfg):
        super().__init__(schema, cfg)
        cat = schema['prefix_schema']
        self.forward = AnimationVocabulary.from_manifest(cat['vocabulary']).identities.index(27110)+3
        i = cat['history_shape'][0]-1
        self.columns = np.append(self.columns, cat['prefix_dimension'] + cat['appended_names'].index(
            f'animation_history_{i:02d}_enemy_animation_internal_id_token'))

    def _scenes(self, x):
        result = super()._scenes(x[:, :-1])
        # Only decode these rare frames twice. Inconsistent pending lights
        # stay excluded. Reuse the original conditional wait / light mixture.
        idx = np.flatnonzero((x[:, -1] == self.forward) & (x[:, self.pending_index] == 0))
        if len(idx):
            for i, row in zip(idx, ClockAdapter._scenes(self, x[idx, :-9])):
                if outward_roll(row):
                    name, risk, *rest = result[i]
                    result[i] = ('outward_front_roll', max(risk,.97), *rest)
        return result


class GroundTiming(v6.GroundTiming):
    def __init__(self, schema, config):
        bound = config['ground30']
        latest = bound == outbound_contract()
        self.pursuing = latest or bound == pursuit_contract()
        if not self.pursuing:
            if 'pursuit70' in config:
                raise ValueError('invalid pursuit contract')
            v5.GroundTiming.__init__(self, schema, config)
            return
        cfg = config['pursuit70']
        if (not 2.95 <= cfg['edge_m'] <= 3.65 or not 0 <= cfg['drive'] <= 10
                or not 0 <= cfg['neutral'] <= 12 or not 0 <= cfg['entry'] <= cfg['carry'] < 1
                or not 0 <= cfg['brake'] < 1):
            raise ValueError('invalid pursuit fit')
        TimingPrior.__init__(self, schema, config)
        self.spacing_enabled = self.approaching = True
        self.following = False
        self.edges = (OutboundAdapter if latest else PursuitAdapter)(schema, cfg)
        self.clock = MissingClock(schema)
