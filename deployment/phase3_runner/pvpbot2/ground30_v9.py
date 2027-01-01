"""Opt-in pre-attack advice for the thrust mirror. Preserve V2169..V2174."""
from functools import lru_cache

from .ground30_v8 import *
from . import ground30_v8 as v8
from .escape28 import _guide
from .space_table import ROLL_L, RUN_L
from .ground30_v5 import backroll_range
from .animation_categories import INVALID_TOKEN


def reach_contract():
    old = entry_contract()
    content = Path(__file__).read_bytes() + bytes.fromhex(old['source'])
    return dict(version='mirror_ground30_v9', base=old['base'],
                source=sha256(content).hexdigest())


@lru_cache(maxsize=1)
def distances():
    light, counter = (_guide().ph.a[k] for k in (LIGHT, ROLL_L))
    reach = max(light['advance'][i] + light['reach'][i] for i in range(*light['active']))
    # Give the incoming rolling thrust its entire recorded travel and slack.
    return reach, reach + max(counter['advance']) + .35


def open_range(row, change):
    """Negative advice only. Do not turn unavailable clocks into phase zero."""
    if not row or not row[0]:
        return None
    (s, height, _), energy, _ = row
    d = s.distance
    if (s.committed or not abs(height) <= .08 or not .1 < d < 10.
            or not 0 <= s.enemy_f < 90 or not 0 <= s.our_f < 90
            or not -.33 <= s.enemy_speed <= .33 or not .35 <= s.our_cos <= 1.01):
        return None
    reach, both = distances()
    if s.us in MOBILE and s.enemy == ROLL_L and d >= both and s.our_speed <= .055:
        return 'beyond_both_steps', .985
    if s.enemy == 27111 and s.us in (RUN_L, RUN_H, 884040001):
        end = backroll_range(s)
        if end is None:
            return None
        if end >= 3.8 and (d >= 4.15 or s.enemy_speed <= -.045):
            # Different from a first running attack against a retreating player.
            return 'backroll_after_commit', .97 if end >= 4.6 else .68
        if (s.us == RUN_L and 16 <= s.enemy_f < 20 and 2.2 <= d <= 3.3
                and 23. <= s.our_f < 28 and end <= 3.6 and s.enemy_cos >= .8):
            # After a running light a buffered roll attack could win the race.
            # Do not assume it will occur, or suppress an early roll catch.
            return 'late_running_followup', .56
    if (s.enemy in MOBILE and s.us in MOBILE and change is not None
            and d >= reach + .065 and -.025 <= change <= .30
            and s.enemy_speed <= .018 and s.our_speed <= .06):
        return 'out_of_still_reach', .975 if d >= reach + .24 else .84
    return None


class ReachAdapter(EntryAdapter):
    """Use known public poses and displacement only to soften a discretionary R1."""
    def __init__(self, schema, cfg):
        super().__init__(schema, cfg)
        cat = base = schema['prefix_schema']
        while 'prefix_schema' in base:
            base = base['prefix_schema']
        n, w = base['short_shape']
        def short(k, age=0):
            return (n-1-age)*w + base['short_names'].index(k)
        def anim(k, age=0):
            return cat['prefix_dimension'] + cat['appended_names'].index(
                f'animation_history_{n-1-age:02d}_{k}')
        cols = [anim(f'enemy_animation_{k}_{v}') for k in ('a','b') for v in ('valid','token')]
        cols.extend(anim(f'enemy_animation_{k}_token',1) for k in ('a','b','internal_id'))
        cols.extend(short(k,1) for k in ('sample_present','position_valid','age_fraction',
                                        'distance_over_20','enemy_valid','height_over_5'))
        cols.extend([short('height_over_5'), anim('enemy_internal_restarted')])
        self.tail = len(cols)
        self.columns = np.append(self.columns, cols)

    def unknown_risk(self, x, tail):
        # SceneAdapter's only missing fields may be opponent clock and ID.
        if not (x[self.n_required-1] == 0 and x[14] == 0
                and np.count_nonzero(x[:self.n_required] == 1) == self.n_required-2
                and (x[self.n_required:self.start_data] == 0).all()):
            return None
        us, foe, age, age2, r, r2, f, _, cosine, _, d = x[self.start_data:self.start_data+11]
        va, a, vb, b, pa, pb, internal, sample, pos, dt, prev, enemy, old_h, h, restart = tail
        if not (va == vb == sample == pos == enemy == 1 and restart == 0
                and foe == INVALID_TOKEN and a == b and a in (pa,pb,internal)
                and a.is_integer() and us.is_integer() and 3 <= a < len(self.ids)
                and 3 <= us < len(self.ids) and 0 <= age <= .075 and 0 <= age2 <= .075
                and abs(3*r-1) < .001 and abs(3*r2-1) < .001 and 0 <= f < 1
                and .4 <= cosine <= 1.01 and .015 <= dt*self.history_secs <= .080
                and 0 < d < .45 and 0 < prev < .5 and abs(h*5) <= .08 and abs(old_h*5) <= .08):
            return None
        body, other = self.ids[int(us)], self.ids[int(a)]
        gap = (d-prev)*20/(dt*self.history_secs*30)
        if (body in MOBILE and other in MOBILE and -.022 <= gap <= .25
                and d*20 > distances()[0] + .065):
            return 'public_ground_separation', .94 if d*20 >= 4.2 else .78
        if (body in (LIGHT,LIGHT+10,ROLL_L,RUN_L) and other == 27111
                and 3.8 <= d*20 and .06 <= gap <= .31):
            return 'public_roll_separation', .95
        return None

    def _scenes(self, x):
        core, tail = x[:, :-self.tail], x[:, -self.tail:]
        result = super()._scenes(core)
        take = np.flatnonzero(core[:, self.pending_index] == 0)
        if not len(take):
            return result
        for j,row in zip(take,ClockAdapter._scenes(self,core[take,:-9])):
            if row and row[0]:
                valid, positioned, age, previous = core[j, -9:-5]
                dt = age*self.history_secs
                gap = None
                if valid == positioned == 1 and .045 <= dt <= .165 and 0 < previous < 1:
                    gap = (row[0][0].distance - 20*previous)/(30*dt)
                risk = open_range(row, gap)
            else:
                risk = self.unknown_risk(core[j],tail[j])
            if risk and risk[1] > result[j][1] and not result[j][2]:
                result[j] = (*risk,*result[j][2:])
        return result


class GroundTiming(v8.GroundTiming):
    def __init__(self,schema,config):
        if config['ground30'] != reach_contract():
            super().__init__(schema,config)
            return
        parent = dict(config,ground30=entry_contract())
        from .punish_light_exploration import digest
        parent['sha256'] = digest(parent)
        super().__init__(schema,parent)
        self.config = config
        self.edges = ReachAdapter(schema,config['pursuit70'])
