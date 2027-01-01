"""Versioned advice for the thrust mirror. V10 only affects optional decisions."""
from math import hypot
from .ground30_v9 import *
from . import ground30_v9 as v9
from .escape28 import _guide
from .punish_light_exploration import digest
from .space_table import _val


def initiative_contract():
    parent = reach_contract()
    return dict(version='mirror_ground30_v10', base=parent['base'],
                source=sha256(Path(__file__).read_bytes() + bytes.fromhex(parent['source'])).hexdigest())


def continuation_risk(row, cfg):
    """Return a light-2 caution at the choice, before any later roll attack.

    D20 is an open-floor estimate. An apparent target exit is not a confirmed
    miss. Do not apply an ordinary light's reach to the second thrust.
    """
    if not row or not row[0]:
        return None
    (s, height, _), _, _ = row
    if (s.committed or s.us != LIGHT or not 0 <= s.enemy_f < 20
            or not 16 <= s.our_f < 30 or not abs(height) <= .08
            or not .6 <= s.our_cos <= 1.01 or not .55 <= s.enemy_cos <= 1.01
            or not .3 < s.distance < 5. or not -.33 <= s.enemy_speed <= -.025
            or not 0 <= s.enemy_side <= .33 or not -.28 <= s.our_speed <= .28):
        return None
    if s.enemy == 27111:
        end = backroll_range(s)
        if end is not None and cfg['second_edge'] <= end <= 3.60:
            return 'backroll_second_margin', cfg['second_caution']
    elif s.enemy in (27112, 27113) and s.enemy_f < 12 and s.enemy_side >= .09:
        # The direction of a side roll may turn or be blocked. Use radial
        # and transverse speeds together, with a smaller, bounded weight.
        speed = hypot(s.enemy_speed, s.enemy_side)
        if not .09 <= speed <= .33:
            return None
        curve = _guide().ph.legacy.rolls[s.enemy]['travel_other']
        left = max(0., curve[20] - _val(curve, s.enemy_f))
        projected = hypot(s.distance - left*s.enemy_speed/speed, left*s.enemy_side/speed)
        if projected >= cfg['second_edge']:
            return 'lateral_second_margin', cfg['side_caution']
    return None


class InitiativeAdapter(ReachAdapter):
    def __init__(self, schema, cfg):
        super().__init__(schema, cfg)
        cat = base = schema['prefix_schema']
        while 'prefix_schema' in base:
            base = base['prefix_schema']
        n, w = base['short_shape']
        changed = (n-1)*w + base['short_names'].index('self_animation_changed')
        restart = cat['prefix_dimension'] + cat['appended_names'].index(
            f'animation_history_{n-1:02d}_self_internal_restarted')
        self.columns = np.append(self.columns, [changed, restart])
        self.first_light_token = self.ids.index(LIGHT)

    def _scenes(self, x):
        core = x[:, :-2]
        result = super()._scenes(core)
        # V6 used a time-binned pose as the preceding control tick. The
        # current sample's transition flag compares consecutive observations.
        # Restrict this correction to a valid, already authorised run hint.
        for k, hint in enumerate(result):
            if hint[7]:
                changed, restart = x[k, -2:]
                if changed == 0 and restart == 0:
                    result[k] = (*hint[:7], self.cfg['carry'], hint[8])
                elif changed == 1 or restart == 1:
                    result[k] = (*hint[:7], self.cfg['entry'], hint[8])
        body = core[:, :-(self.tail+9)]
        eligible = np.flatnonzero((body[:, self.pending_index] == 0)
                                  & (body[:, self.start_data] == self.first_light_token))
        if len(eligible):
            for k, row in zip(eligible, ClockAdapter._scenes(self, body[eligible])):
                risk = continuation_risk(row, self.cfg)
                old = result[k]
                if risk and not old[2] and risk[1] > old[1]:
                    result[k] = (*risk, *old[2:])
        return result


class GroundTiming(v9.GroundTiming):
    def __init__(self, schema, config):
        if config['ground30'] != initiative_contract():
            super().__init__(schema, config)
            return
        cfg = config['pursuit70']
        if not (3.05 <= cfg['second_edge'] <= 3.6 and
                0 <= cfg['second_caution'] <= .75 and 0 <= cfg['side_caution'] <= .5):
            raise ValueError('invalid continuation calibration')
        parent = dict(config, ground30=reach_contract())
        parent['sha256'] = digest(parent)
        super().__init__(schema, parent)
        self.config = config
        self.edges = InitiativeAdapter(schema, cfg)
