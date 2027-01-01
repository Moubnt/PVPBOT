"""Advisory first thrust, 30 Hz. All times relative to the supplied observation.

Only the two observed startup animations, observed rolls, two hypothetical
buffered replies and our own opening R1 are modelled. No action dispatch,
policy import, probability, input mask, or lookahead into the recording.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .spatial_precision import (PhysicalTable, clamp, pos, dot, unit, continuous,
                                LIGHT, RUN_H, ROLL_L, IDLE, RUN, FREE, ROLL, _val)

LIMITS = {LIGHT: (17., 22.), RUN_H: (19., 32.), **{r: (16.5, 20.) for r in ROLL}}
SHORT = (5000, 5001, 5002)


def _valid(obs, i):
    if not 0 <= i < len(obs):
        return False
    row = obs[i]
    if row.get('gap') or row.get('mode') != 'combat' or row.get('commit'):
        return False
    for key in ('me', 'foe'):
        v = row.get(key, {})
        if not v.get('valid') or v.get('id') is None or v.get('hp', 1) <= 0:
            return False
        if not all(isinstance(v.get(k), (float, int)) and math.isfinite(v[k])
                   for k in ('x', 'z', 'fx', 'fz', 'f')) or v['f'] < 0:
            return False
        if abs(complex(v['fx'], v['fz'])) < .2:
            return False
    return (row['me'].get('lock') is True and abs(pos(row['me'])-pos(row['foe'])) > .2
            and abs((row['me'].get('y') or 0) - (row['foe'].get('y') or 0)) < .32)


def _movement(obs, i, key):
    j = i
    while j > max(0, i-3) and continuous(obs[j-1], obs[j]):
        if not all(isinstance(obs[j-1][key].get(k), (float, int)) for k in ('x','z')):
            break
        j -= 1
    if j == i:
        return 0j
    return (pos(obs[i][key])-pos(obs[j][key])) / ((obs[i]['t']-obs[j]['t'])*30)


def _face(v):
    return unit(complex(v['fx'], v['fz']))


def _r(q):
    return None if q is None else round(q, 4)


def _range(a, b):
    return (v*.5 for v in range(math.ceil(2*a-1.e-6), math.ceil(2*b-1.e-6)))


class FirstLightGuide:
    """Closed set of conditional hypotheses. Absence of a candidate is unknown."""

    def __init__(self):
        self.ph = PhysicalTable()
        path = Path(__file__).resolve().parents[1]/'configs/precision24/first_light.json'
        raw = path.read_bytes()
        self.cfg = json.loads(raw)
        if self.ph.sha != self.cfg['physics'] or self.cfg['hz'] != 30:
            raise ValueError('different spatial calibration')
        self.digest = hashlib.sha256(raw + Path(__file__).read_bytes()).hexdigest()

    def _brake(self, row, style=None):
        if style is None:
            a = row['me']['id']
            held = row.get('held', ())
            if a == IDLE:
                style = 'idle'
            elif a == RUN:
                style = ('sprint_back' if 's' in held else
                         'sprint_forward' if 'w' in held else 'sprint_side')
            elif a in FREE:
                style = {10020110:'walking_forward', 10020111:'walking_back'}.get(a, 'walking_side')
            else:
                return None
        return style, *self.cfg['stop'][style]

    def followup(self, obs, i, reply):
        """Opponent just hurt. Use only a matching prior strike in this prefix."""
        if not _valid(obs, i) or reply not in ('r1', 'roll'):
            return None
        row = obs[i]
        foe = row['foe']
        a = row['me']['id']
        if not ((a in (LIGHT, ROLL_L) and foe['id'] in SHORT)
                or (a == RUN_H and foe['id'] == 5204)):
            return None
        # Do not assign a hit whenever two animation ids merely coincide.
        n = i
        while n and n > i-32 and obs[n-1]['foe']['id'] == foe['id']:
            if not continuous(obs[n-1], obs[n]) or (obs[n-1]['foe']['f'] or 0) > obs[n]['foe']['f']+.1:
                return None
            n -= 1
        if not n or not continuous(obs[n-1],obs[n]) or obs[n]['me']['id'] != a:
            return None
        if not any(obs[j-1]['foe']['hp'] > obs[j]['foe']['hp']
                   for j in range(max(1,n-1), min(i+1, n+3)) if continuous(obs[j-1],obs[j])):
            return None
        key = f'{a}-{reply}'
        entry = self.cfg['after_hit'].get(key)
        if not entry:
            return None
        f = foe['f']
        left = entry['push_left'].get(str(int(f+.001)))
        if not left or f >= entry['onset'][1]:
            return None
        release = max(0., self.ph.c['release'][str(a)]-row['me']['f'])
        onset = [max(0., q-f) for q in entry['onset']]
        return dict(source=a, reply=reply, delay=onset, push=left['q'], release=release,
                    advantage=_r(onset[1]-release), support=left['n'],
                    unverified=(a == RUN_H and reply == 'r1') or a == ROLL_L)

    def opener(self, obs, i, *, reaction_ms=150., motion='hot', visible_lag=0.):
        """At our decision. Opponent reacts to visible onset, or is already running."""
        if not _valid(obs, i) or not self._brake(obs[i]):
            return None
        if not 0 <= reaction_ms <= 500 or not 0 <= visible_lag <= 6 or motion not in ('hot','cold','stay'):
            raise ValueError('invalid scenario')
        row = obs[i]
        v, y = row['me'], row['foe']
        if y['id'] in ROLL:
            return None
        axis = unit(pos(y)-pos(v))
        style, lag, slide = self._brake(row)
        if style=='sprint_back' and v['f']>=6.8 and dot(_movement(obs,i,'me'),axis)<-.12:
            style, lag, slide = 'sustained_back', 2.5, -.25
        vel = _movement(obs, i, 'foe')
        away = dot(vel, axis)
        already = away > .06 and y['id'] in FREE
        delay = 0. if already else lag + visible_lag + .03*reaction_ms
        start_wait = delay
        if motion=='cold' and y['id']==IDLE:
            start_wait += self.ph.c['input_frames']
        route = self.ph.route(obs, i, 'foe', mode=motion, delay=start_wait)
        if not route:
            return None
        flags = []
        if y['id'] in FREE and y['id'] != IDLE and not already:
            flags.append('direction_change')
        if y['id'] == RUN and not already and motion == 'hot':
            from dataclasses import replace
            route = replace(route, age=1.5+min(3.,15*abs(vel)))
        box = self.ph.room(row)
        if box is None:
            flags.append('unknown_wall')
        if style.endswith('side') or away < -.04 or dot(_face(v), axis)<.94:
            flags.append('turn')
        curve = self.cfg['long_back_curve'] if style=='sustained_back' else self.ph.a[LIGHT]['advance']
        checks = []
        for k in range(13, 17):
            at = lag+k
            raw = route.origin-route.axis*route.displacement(at)
            dest = route.at(at)
            if abs(raw-dest) > .01:
                flags.append('wall')
            origin = clamp(pos(v)+axis*(slide+curve[k]), box)
            checks.append(dict(f=k, t=_r(at), escape_m=_r(dot(dest-pos(y),axis)),
                               margin=_r(self.ph.margin(LIGHT, k, dest-origin, axis))))
        m = max(u['margin'] for u in checks)
        return dict(attack=LIGHT, style=style, start=lag, already_retreating=already,
                    reaction_ms=reaction_ms, lag_after_onset=visible_lag,
                    command_delay=_r(delay), route_wait=_r(route.wait), motion=motion,
                    margin=m, out_of_range=None if (y['id'] in FREE and away<-.04) else m<0, flags=sorted(set(flags)), checks=checks)

    def scan(self, obs, i, *, buffered=None, roll_id=27111, offset=0.,
             routes=('hold', 'back', 'forward', 'step', 'release_s'), only_now=False):
        """List candidate timing/position intervals, including unsafe alternatives.

        offset is the signed angle (radians) of a hypothesized roll relative
        to its cardinal direction. For observed rolls we use measured heading.
        Schedules describe stepping until release, never continuing to sprint
        while the sword advances. 'hold' assumes a neutral stop now.
        """
        if not _valid(obs, i):
            return None
        row = obs[i]
        me, foe = row['me'], row['foe']
        src = me['id']
        vel, enemy_vel = (_movement(obs, i, k) for k in ('me','foe'))
        x, y = pos(me), pos(foe)
        axis = unit(y-x)
        box = self.ph.room(row)
        flags = set()
        if box is None:
            flags.add('unknown_wall')
        if dot(_face(me), axis) < .94:
            flags.add('turn')
        if abs(dot(vel, 1j*axis))>.05:
            flags.add('lateral')
        meta = None
        follow = buffered is not None
        if follow:
            meta = self.followup(obs, i, buffered)
            if not meta:
                return None
            if buffered == 'roll' and (roll_id not in ROLL or not math.isfinite(offset) or abs(offset)>math.pi/4):
                raise ValueError('invalid roll scenario')
            aid = LIGHT if buffered == 'r1' else roll_id
            delay = meta['delay'][1]
            lock = meta['release']
            delta = 0j
            j = i
            while j>max(i-32,0) and obs[j-1]['foe']['id']==foe['id']:
                j -= 1
            delta = y-pos(obs[j]['foe'])
            push = (unit(delta) if abs(delta)>.05 else axis)*meta['push'][1]
            dist = self.ph.a[src]['advance']
            residual = _val(dist, me['f']+lock)-_val(dist, me['f'])
            x = clamp(x+_face(me)*residual,box)
            y = clamp(y+push,box)
            flags.update(('buffer_hypothesis','reset_required'))
            if meta['unverified']:
                flags.add('few_cases')
        else:
            if src not in FREE:
                return None
            aid = foe['id']
            if aid not in LIMITS or foe['f']>=LIMITS[aid][1]:
                return None
            delay = -foe['f']
            lock = 0.
        lower, upper = LIMITS[aid]
        roll = aid in ROLL
        if follow and not roll and dot(_face(foe), -axis)<.94:
            flags.add('enemy_turn')
        track = None
        toward = -axis
        if roll and not follow:
            track = self.ph.roll.track(obs,i)
            if not track:
                return None
            hint = track.at(19.999) if track.f<=19.999 else None
            if hint:
                flags.update(hint['flags'])
        elif roll:
            heading = -axis*(1,-1,1j,-1j)[aid-27110]*complex(math.cos(offset),math.sin(offset))
            path = self.ph.roll.curves['foe',aid]
        else:
            if not follow:
                # Early observed facing can be the last locomotion direction.
                # The locked case turns toward us. Unlocked is uncertain.
                if foe['f']>3:
                    toward = _face(foe)
                if dot(_face(foe),-axis)<.94:
                    flags.add('enemy_turn')
            speed = 0. if follow else dot(enemy_vel, -axis)
            a = self.ph.curve(aid,speed,'foe')
            if not follow and foe['f']>3:
                flags.add('startup_speed_uncertain')
            base = _val(a, max(0., -delay))
        def target(t):
            f = max(0.,t-delay)
            if track:
                p = track.at(min(21.,max(track.f,f)))
                return complex(p['x'],p['z'])
            z = (y+heading*_val(path,f) if roll else y+toward*(_val(a,f)-base))
            return clamp(z,box)
        def projected(u):
            return clamp(x+axis*u,box)
        running = src==RUN
        backrun = self.ph.route(obs,i,'me',mode='hot') if running else None
        def locomotion(route,u):
            if route=='hold':
                return 0.
            if route=='step':
                # Guard reset into W, no sprint.
                if follow:
                    return _val([0.,.012,.038,.085,.150,.235,.342,.460,.58,.70,.82],u)+.12*max(0.,u-10.)
                return .12*u if src==10020110 else max(0.,.12*u-.04)
            sign = 1 if route=='forward' else -1
            if route in ('back','release_s') and running and dot(vel,axis)<-.04 and backrun:
                return -backrun.displacement(u)
            if running and dot(vel,axis)*sign>.15:
                return sign*.1915*u
            if not follow and src==10020111 and 'space' in row.get('held',()) and route in ('back','release_s'):
                age = min(9.,me['f']+.5)
                c = self.ph.c['hot_curve']
                return -(_val(c,age+u)+.1915*max(0.,age+u-len(c)+1)-_val(c,age))
            if not follow and src==IDLE and 'space' in row.get('held',()):
                # Local, locked, short stationary preload. Remote reaction
                # and early movement during recovery have different clocks.
                first = .055 if route=='back' else .095
                return sign*(first*min(1.,u)+.1915*max(0.,u-1.))
            if follow or running or 'space' in row.get('held',()):
                curve = self.ph.c['hot_curve']
                return sign*(_val(curve,u)+.1915*max(0.,u-len(curve)+1))
            return sign*_val([0.,.055,.144,.239,.342,.455,.574,.693,.812,.931,1.051,1.17,1.29,1.41,1.53,1.65,1.77,1.89],u)
        plans = []
        def plan(route,q):
            age = max(0.,q-lock)
            pre = locomotion(route,age)
            if route=='hold':
                b = self._brake(row,'idle' if follow else None)
                if not follow and src!=IDLE and q>0:
                    return
            else:
                if age<.5 and not (route=='step' and src==10020110 or
                                        route=='release_s' and running):
                    return
                hot = follow or running or 'space' in row.get('held',()) or age>=17
                if route=='step':
                    if running or 'space' in row.get('held',()) or (not follow and src not in (10020110, IDLE)):
                        return
                    b = ('walk_through', 1.5, min(.18, .12*age))
                elif route=='release_s':
                    # A cold short tap can become a dodge. Only assess after
                    # sustained movement or a guard-reset preparation.
                    if not hot or (not running and not follow and src!=10020111) or (not running and age<3) or (running and dot(vel,axis)>-.05):
                        return
                    b = ('hold_s_after_release', 2., self.cfg['keep_s'][2])
                elif route=='back' and hot and (age>=8.0 or (running and me['f']>=6.8 and dot(vel,axis)<-.12)):
                    b = ('sustained_back', 2.5, -.25)
                else:
                    b = self._brake(row, ('sprint_' if hot else 'walking_')+route)
            style, lag, slide = b
            if (style=='sprint_back' and running and me['f']>=6.8 and dot(vel,axis)<-.12):
                style, lag, slide = ('sustained_back',2.5,-.25)
            start = q+lag
            if start+13>=delay+upper or start+17<=delay+lower:
                return
            launch = projected(pre+slide)
            aim = unit(target(min(start+7,delay+upper-.01))-launch) or axis
            advance = self.ph.curve(LIGHT, .1 if route=='step' else 0.,'me')
            if style=='sustained_back':
                advance = self.cfg['long_back_curve']
            if style=='hold_s_after_release':
                advance = [u-slide for u in self.cfg['keep_s'][2:]]
            def us(t):
                if t<=q:
                    return projected(locomotion(route,max(0.,t-lock)))
                if t<start:
                    return projected(pre+slide*min(1.,(t-q)/min(lag,2.55)))
                return clamp(launch+aim*_val(advance,t-start),box)
            danger = []
            if not roll:
                for k in range(*self.ph.a[aid]['active']):
                    for df in (0.,.5):
                        t = delay+k+df
                        if t<0:
                            continue
                        danger.append(self.ph.margin(aid,k,us(max(0., t-1.5))-target(t),toward))
            margins = []
            for k in range(13,17):
                lo, hi = max(start+k,delay+lower), min(start+k+1,delay+upper)
                while lo+.001<hi:
                    dt = min(.5,hi-lo)
                    z = target(lo)-us(lo)
                    margins.append((lo, self.ph.margin(LIGHT,k,z,aim), dt, abs(z)))
                    lo += dt
            if not margins:
                return
            good = [(t,w) for t,m,w,_ in margins if m>=0]
            clearance = -max(danger) if danger else None
            score = max(m for _,m,_,_ in margins)
            warn = []
            if style=='hold_s_after_release':
                warn.append('tap_one_frame_after_release')
                if not running and age<7.:
                    warn.append('sprint_not_confirmed')
            if style in ('sprint_back','sustained_back','walking_back') and 5<=age<=8:
                warn.append('stop_transition')
            if abs(x+axis*(pre+slide)-launch)>.02:
                warn.append('wall')
            if (roll and follow and aid==27110 and abs(y-x)<4.5) or abs(launch-target(start))<.7:
                warn.append('body_contact')
            if score<.18 or (clearance is not None and clearance<.18):
                warn.append('thin_margin')
            if dot(aim,axis)<.95:
                warn.append('turn')
            if route!='hold' and (not follow and running and dot(vel,axis)*pre<-.001):
                warn.append('reversal')
            if (follow and not roll and abs(push)>0. and dot(unit(push),axis)<.85):
                warn.append('lateral_push')
            if follow and (route=='step' or route=='release_s') and meta['advantage']<0:
                warn.append('no_early_movement')
            if route=='hold' and follow and q<lock+1:
                warn.append('reset_timing')
            if aid==LIGHT and good and good[0][0]-delay>=18:
                warn.append('chain_possible')
            plans.append(dict(route=route, style=style, request=_r(q), start=_r(start),
                              request_phase=_r(q-delay), start_phase=_r(start-delay),
                              light_command=_r(q+1 if style=='hold_s_after_release' else q),
                              moved=_r(dot(launch-x,axis)), launch_distance=_r(abs(launch-target(start))),
                              clearance=_r(clearance), margin=_r(score),
                              overlap=_r(sum(w for _,w in good)),
                              contact_phase=[_r(t-delay) for t,w in good],
                              feasible=bool(good and (clearance is None or clearance>0)),
                              flags=warn))
        for route in routes:
            if route not in ('hold','forward','back','step','release_s'):
                raise ValueError('unsupported route')
            for q in ([0.] if only_now and lock==0 else [] if only_now else
                      _range(lock,delay+upper-14.49)):
                plan(route,q)
        return dict(attack=LIGHT, target=aid, buffered=meta, earliest_movement=_r(lock),
                    opportunity=[_r(delay+lower), _r(delay+upper)], flags=sorted(flags),
                    plans=plans, advisory=True)
