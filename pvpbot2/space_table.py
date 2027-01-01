"""Local, conditional spacetime queries for the locked Fire Spear mirror.

TAE frames (30 Hz), metres, relative to this decision. No simulator state,
future samples, action mask changes or control. All intervals are half-open.
'still' lets a committed animation finish. 'retreat' also allows escape at
the first move gate. A positive margin is a hypothesis, never a hit label.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path


LIGHT, RUN_L, RUN_H, ROLL_L = 27032000, 27032200, 27032210, 27032300
RUN, IDLE = 10020210, 10000000
FREE = {IDLE, RUN, *range(10020110, 10020114)}
GATES = ('attack', 'move', 'block', 'dodge')
NAMES = ('light', 'run_light', 'run_heavy', 'reset_light')
EPS = 1e-5


@dataclass(frozen=True, slots=True)
class Scene:
    distance: float
    us: int
    enemy: int
    our_f: float
    enemy_f: float
    our_cos: float = 1.
    enemy_cos: float = 1.
    our_speed: float = 0.      # positive toward the other player, m / frame
    enemy_speed: float = 0.
    enemy_side: float = 0.
    our_side: float = 0.
    back_room: float | None = None
    front_room: float | None = None
    delay: float = 0.
    committed: bool = False
    enemy_start_mpf: float | None = None
    buffered_roll_f: float | None = None  # optional scenario, NOT a later observation


def _val(xs, f):
    if f <= 0:
        return xs[0]
    i = int(f)
    if i >= len(xs)-1:
        return xs[-1]
    return xs[i] + (xs[i+1]-xs[i])*(f-i)


def _cap(v, room):
    return v if room is None else min(v, room)


def _gate(row, f):
    return {k: next((max(0., a-f) for a,b in row[k] if f < b), None)
            for k in GATES}


def _r(x):
    return round(x, 4) if x is not None else None


def _light(i):
    if LIGHT <= i < LIGHT+50 and (i-LIGHT)%10 == 0:
        return i+10
    if i in (ROLL_L, RUN_L):
        return LIGHT+10
    if i == RUN:
        return RUN_L
    if 27110 <= i <= 27113:
        return ROLL_L
    return LIGHT


class SpaceTable:
    """Read data on construction only. The digest travels with fitted weights."""
    feature_names = (
        'light_short', 'light_escapable', 'light_committed_target', 'retreat_observed',
        'light_danger', 'light_punish', 'light_catch', 'roll_missed',
        'heavy_short', 'heavy_interrupted', 'heavy_punish', 'heavy_catch',
        'reset_short', 'reset_pressure', 'wait_outside', 'need_back',
        'hit_then_back', 'hit_then_press', 'inside_threat', 'outside_reach',
        'light_turn_punish', 'after_hurt_open', 'light_intercept', 'heavy_turn_risk',
        'enemy_roll_approach', 'reset_escape', 'late_roll', 'running_choice', 'close_counter_bait', 'late_wait', 'hurt_escape_edge', 'roll_bearing_ready',
    )

    def __init__(self, directory=None):
        root = Path(directory) if directory else Path(__file__).resolve().parents[1]/'configs/space24'
        t, g = [(root/name).read_bytes() for name in ('timing.json','mirror.json')]
        data, geom = json.loads(t), json.loads(g)
        if (data['hz'] != 30 or geom['hz'] != 30 or geom['version'] != 'mirror_space24_v1'
                or data['schema'] != 1):
            raise ValueError('unrecognised timing or geometry')
        self.rows = {int(k):v for k,v in data['rows'].items()}
        self.a = {int(k):v for k,v in geom['attacks'].items()}
        self.rolls = {int(k):v for k,v in geom['rolls'].items()}
        self.m = geom['motion']
        self.lag = self.m['request_frames']
        for i,d in self.a.items():
            lo,hi = d['active']
            if (d['active'] not in self.rows[i]['active'] or not 0 <= lo < hi
                    or min(len(d[k]) for k in ('reach','advance')) < hi):
                raise ValueError(f'frame binding mismatch {i}')
        self.digest = sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')
                             + b'\0'+t+b'\0'+g).hexdigest()

    def gates(self, i, f):
        if i in FREE:
            return dict.fromkeys((*GATES,'run'), 0.)
        if i not in self.rows:
            return dict.fromkeys((*GATES,'run'))
        g = _gate(self.rows[i]['windows'], f)
        # Early sprint transitions observed on these particular animations
        # (R1 F22, running R2 F33, rolling R1 F19). Not a new legal gate.
        g['run'] = g['move']
        if i in (LIGHT,RUN_H,ROLL_L) and g['block'] is not None and g['move'] is not None:
            g['run'] = min(g['block'],g['move'])
        return g

    def _our_gates(self,i,f):
        # The early sprint transition on our side was observed during a
        # committed guard reset. It is not evidence of free movement.
        g = self.gates(i,f)
        g['run'] = g['move']
        return g

    def _known(self, i):
        return i in FREE or i in self.a or i in self.rolls or i in (27033071,27033271) or (5000 <= i < 5400 and i in self.rows)

    def _valid(self, s):
        if s is None or not s.us or not s.enemy:
            return False
        values = (s.distance,s.our_f,s.enemy_f,s.our_cos,s.enemy_cos,
                  s.our_speed,s.enemy_speed,s.our_side,s.enemy_side,s.delay)
        return (all(x is not None and math.isfinite(x) for x in values)
                and (s.enemy_start_mpf is None or math.isfinite(s.enemy_start_mpf))
                and min(s.our_f,s.enemy_f,s.distance,s.delay) >= 0 and s.distance > 0
                and all(x is None or math.isfinite(x) and x >= 0 for x in
                        (s.front_room, s.back_room, s.buffered_roll_f))
                and max(abs(s.our_cos),abs(s.enemy_cos)) <= 1.001
                and self._known(s.us) and self._known(s.enemy))

    def _walk(self, t, back=False, running=False):
        m = self.m
        p = 'back_' if back else ''
        t = max(0., t)
        w = 0 if running else min(t, m['back_start_frames' if back else 'run_start_frames'])
        return m[p+'walk_mpf']*w + m[p+'run_mpf']*(t-w)

    def _travel(self, i, f, cos, t, speed=0., side=0., prior=None):
        """Remaining axial and lateral shift. Avoid adding startup twice."""
        if t <= 0:
            return 0.,0.
        c = max(-1., min(1.,cos))
        if i in self.rolls:
            xs = self.rolls[i]['travel']
            d = _val(xs, f+t)-_val(xs, f)
            if i in (27112,27113) and f >= 3 and abs(speed)+abs(side) > .05:
                # Project the remaining fixed roll along its observed velocity.
                c = speed/math.hypot(speed,side)
            elif i == 27111:
                c = -c
            elif i in (27112,27113):
                c = 0.
        elif i in self.a:
            a = self.a[i]
            xs = a['advance']
            if prior is not None and abs(prior)>.04:
                key = 'other_advance_forward' if prior>0 else 'other_advance_back'
                xs = a.get(key,xs)
            d = _val(xs, f+t)-_val(xs, f)
        else:
            return 0.,0.
        return d*c, abs(d)*math.sqrt(max(0.,1-c*c))

    def _me(self,s,t):
        return self._travel(s.us,s.our_f,s.our_cos,t,s.our_speed,s.our_side)[0]

    def _foe(self,s,t):
        return self._travel(s.enemy,s.enemy_f,s.enemy_cos,t,s.enemy_speed,s.enemy_side,s.enemy_start_mpf)

    def _plans(self,s,u):
        # Request times before a gate count only the measured input lead.
        # A running request from standing includes a real run-up.
        plans = {}
        if u['attack'] is not None:
            x = max(0., u['attack']-self.lag)
            plans['light'] = (_light(s.us), x, 0.)
            if s.us == RUN:
                # An actual stop-light release at neutral direction exits
                # sprint. Keep run-light separate for holding W.
                plans['light'] = (LIGHT,x,max(0.,6.46-self.lag))
                plans['run_light'] = (RUN_L,x,0.)
                plans['run_heavy'] = (RUN_H,x,0.)
            elif u['move'] is not None:
                ready = max(u['run'],s.delay)+self.m['run_attack_ready_frames']
                for name,i in (('run_light',RUN_L),('run_heavy',RUN_H)):
                    plans[name] = (i,max(x,ready),0.)
        if u['block'] is not None and (s.us in self.a or s.us in self.rolls):
            # Hypothesis: first block cancel, then one input lead for reset R1.
            if s.committed:
                return {'reset_light': (LIGHT,u['block'],0.)}
            plans['reset_light'] = (LIGHT,max(0.,u['block']-self.lag),self.lag)
        return plans

    def _prep(self,s,u,i,request):
        if i not in (RUN_L,RUN_H) or u['move'] is None:
            return 0.
        t = request-max(s.delay,u['run'])
        return _cap(self._walk(t,running=s.us==RUN),s.front_room)

    def _margin(self,s,i,k,t,base,advance,foe=None):
        x,y = self._foe(s,t) if foe is None else foe
        d = s.distance-base-x
        # Lateral change after attack startup consumes the blade's width.
        # R2 tracks less well at very short range. This is a conservative
        # corridor, not an angle inferred from a velocity magnitude.
        turn = .32 if i == RUN_H else .69
        loss = max(0., 1-s.our_cos-turn)
        late_y = y
        if s.enemy in self.rolls:
            # Movement before startup is visible to lock-on. Rotate into the
            # bearing at early tracking cutoff, then test residual side drift.
            look = max(0., t-k+(3 if i == RUN_H else 7))
            xx,yy = self._foe(s,look)
            axis = s.distance-base-xx
            norm = math.hypot(axis,yy)
            if norm > .1:
                late_y = abs(axis*y-yy*d)/norm
                if axis*d+yy*y < 0:
                    return -max(.01,math.hypot(d,y))
        miss = max(0., late_y-self.a[i]['half_width']-turn*max(0.,d))
        if i == RUN_H and d < 1.6:
            miss += max(0.,1.6-d)*.6
        return self.a[i]['reach'][k]+advance[k]-math.hypot(d,y)-miss-loss*1.2

    def _curve(self,s,i,retreat=0.):
        a = self.a[i]
        if i not in (RUN_L, RUN_H) and (retreat > .12 or s.us in FREE and s.our_speed < -.04):
            return a.get('advance_back',a['advance'])
        if s.us in FREE and s.our_speed > .04 or i in (RUN_L,RUN_H):
            return a.get('advance_forward',a['advance'])
        return a['advance']

    def _own(self,s,u,e,i,r,extra):
        start = r+self.lag+extra
        base = self._me(s,start)+self._prep(s,u,i,r)
        a = self.a[i]
        xs = self._curve(s,i)
        best = escaped = rapid = -math.inf
        contact = None
        for k in range(*a['active']):
            t = start+k
            margin = self._margin(s,i,k,t,base,xs)
            if margin >= 0 and contact is None:
                contact = t
            best = max(best,margin)
            if e['move'] is not None:
                distance = self._walk(t-e['run'],True,s.enemy==RUN and s.enemy_speed<0)
                escaped = max(escaped,margin-distance)
                rapid = max(rapid,margin-self._walk(t-e['run'],True,True))
        if e['move'] is None:
            escaped = rapid = None
        bound = contact if contact is not None else start+a['active'][1]
        intercept = None
        if e['attack'] is not None:
            counter = self.a[_light(s.enemy)]
            intercept = False
            for k in range(*counter['active']):
                # Earliest buffered attack. Neutral human reaction latency
                # is intentionally not inferred from that lower bound.
                t = e['attack']+k
                if t >= bound:
                    break
                if t < start:
                    progress = self._me(s,t)+self._prep(s,u,i,min(t,r))
                else:
                    progress = base+_val(xs,t-start)
                d = s.distance-self._foe(s,e['attack'])[0]-progress
                if counter['advance'][k]+counter['reach'][k] >= d:
                    intercept = True
                    break
        incoming = False
        if s.enemy in self.a:
            incoming = self._incoming(s,u,0.,start,xs,base,until=bound+EPS)[0] is False
            if incoming:
                intercept = True
        first = (self.a[s.enemy]['active'][0]-s.enemy_f) if s.enemy in self.a else None
        beats = (contact is not None and first is not None and contact < first and not incoming)
        return dict(id=i, start=_r(start), request=_r(r), still=best>=0,
                    retreat=None if escaped is None else escaped>=0,
                    intercept=intercept, beats_active=beats, dodge=None if e['dodge'] is None else e['dodge']<=bound,
                    margin=_r(best), escape_margin=_r(escaped), fast_escape_margin=_r(rapid),
                    escape_edge=(escaped is not None and (abs(escaped)<a['uncertainty']
                                 or rapid<0<=escaped)), contact=_r(contact),
                    confidence='edge' if abs(best)<a['uncertainty'] else 'conditional')

    def _incoming(self,s,u,back,start=None,xs=None,base=0.,until=math.inf):
        """Check every remaining enemy hit frame, including our own startup.
        Return (outside, minimum required back shift, worst margin)."""
        a = self.a[s.enemy]
        lo,hi = a['active']
        worst = need = -math.inf
        for k in range(max(lo,int(s.enemy_f)),hi):
            t = max(0.,k-s.enemy_f)
            if t >= until:
                break
            x,y = self._foe(s,t)
            me = self._me(s,t)
            if start is not None and t >= start:
                me = base+_val(xs,t-start)
            elif start and base > 0:
                me = max(me,base*t/start)
            # Use the longer projection for the incoming envelope. A human
            # can turn away, so even a threatened row does not certify damage.
            gap = a['reach'][k]-math.hypot(max(0.,s.distance-x-me),y)
            need = max(need,gap)
            if u['move'] is not None and back:
                duration = max(0.,min(t,start if start is not None else t)-max(s.delay,u['run']))
                gap -= min(back,self._walk(duration,True,s.us==RUN and s.our_speed<0))
            worst = max(worst,gap)
        if worst == -math.inf:
            return None,0.,None
        return worst<0, max(0.,need+.015),worst

    def _retreat(self,s,u):
        outside,need,gap = self._incoming(s,u,0.)
        if outside is False and u['move'] is None:
            return outside,None,None,gap
        if outside is not False:
            return outside,outside,0.,gap
        allowed = _cap(need,s.back_room)
        ok = self._incoming(s,u,allowed)[0]
        return outside,ok,need,gap

    def _target(self,s,e,roll):
        if roll:
            lo = max(hi for _,hi in self.rows[s.enemy]['iframes'])
        else:
            lo = self.a[s.enemy]['active'][1]
        hi = e['dodge']
        strict = min(hi,e['attack']) if e['attack'] is not None and hi is not None else None
        return max(0.,lo-s.enemy_f), strict, hi

    def _window(self,s,u,plan,lo,strict,hi,roll,back,fast):
        i,r,extra = plan
        first,last = self.a[i]['active']
        windows = []
        out = dict(id=i,windows=windows,now=False)
        if hi is None or hi<=lo:
            return out
        # Relative requests include the first legal request even at a fractional gate.
        begin = max(r, math.floor(lo-last-self.lag-extra)+1)
        end = hi-first-self.lag-extra
        if fast:
            requests = (r,) if r<=EPS and begin<=EPS and end>EPS else ()
        else:
            requests = (begin+j for j in range(max(0,math.ceil(end-begin))))
        for q in requests:
            start = q+self.lag+extra
            shift = self._prep(s,u,i,q)
            # One lead-in route at a time. Can't back-run and run up together.
            retreat = 0.
            if back and i not in (RUN_L,RUN_H) and u['move'] is not None:
                retreat = min(back,self._walk(q-max(s.delay,u['run']),True,
                                             s.us==RUN and s.our_speed<0))
            base = self._me(s,start)+shift
            xs = self._curve(s,i,retreat)
            if not roll and self._incoming(s,u,retreat,start,xs,base)[0] is False:
                # Even just outside range the startup of our thrust may
                # re-enter it. Test extra retreat up to the request time.
                if i in (RUN_L,RUN_H) or u['move'] is None or q <= 0:
                    continue
                limit = _cap(self._walk(q-max(s.delay,u['run']),True,
                                        s.us==RUN and s.our_speed<0),s.back_room)
                if limit <= retreat:
                    continue
                xs = self._curve(s,i,limit)
                _,need,_ = self._incoming(s,u,0.,start,xs,base)
                retreat = min(max(.121,need) if limit > .12 else need,limit)
                xs = self._curve(s,i,retreat)
                if self._incoming(s,u,retreat,start,xs,base)[0] is False:
                    continue
            overlap = early = 0.
            best = -math.inf
            for k in range(first,last):
                l = max(lo,start+k)
                h = min(hi,start+k+1)
                if h <= l:
                    continue
                margin = self._margin(s,i,k,l,base-retreat,xs)
                if margin < 0:
                    continue
                best = max(best,margin)
                overlap += h-l
                if strict is not None:
                    early += max(0.,min(strict,h)-l)
            if overlap > EPS:
                windows.append(dict(request=_r(q),overlap=_r(overlap),margin=_r(best),
                                    strict=_r(early),back_m=_r(retreat),forward_m=_r(shift)))
                if q <= EPS:
                    out['now'] = True
        return out

    def _response(self,s,u,e,plans,roll,fast=False):
        lo,strict,hi = self._target(s,e,roll)
        result = dict(from_f=_r(lo),until_f=_r(hi),strict_end=_r(strict))
        back = 0.
        if not roll:
            outside,ok,need,gap = self._retreat(s,u)
            result.update(outside=outside,can_retreat=ok,retreat_m=_r(need),incoming_margin=_r(gap),
                          edge=(gap is not None and abs(gap)<=self.a[s.enemy]['uncertainty']+.18),
                          uncertain_turn=True,room_known=s.back_room is not None)
            if ok and not outside:
                back = need
        else:
            result.update(uncertain_heading=s.enemy_f<1.5,
                          travel_uncertainty=self.rolls[s.enemy]['uncertainty'])
        for name in NAMES:
            if fast and name not in ('light','run_heavy'):
                continue
            plan = plans.get(name)
            result[name] = self._window(s,u,plan,lo,strict,hi,roll,back,fast) if plan else {}
        if not fast and not roll and hi is not None:
            # Only conditional on *no* dodge/chain/movement after the first
            # available cancel. Never feed this extra interval as secure.
            result['if_no_cancel'] = {
                name: self._window(s,u,p,max(lo,hi),None,hi+6,False,back,False)
                for name,p in plans.items()}
        return result

    def _branch(self,s,u,t,enemy,direction):
        # Carry residual hard lock into the next decision. Walking becomes
        # available only at Move; no free animation cancel between branches.
        gate = u['run'] if direction else u['move']
        free = gate is not None and t >= gate and (not direction or t >= s.delay)
        duration = max(0.,t-max(s.delay,gate)) if free else 0.
        toward = direction>0
        shift = direction*_cap(self._walk(duration,not toward,s.us==RUN and direction*s.our_speed>0),
                                s.front_room if toward else s.back_room)
        free_id = RUN if direction and duration>=self.m['run_attack_ready_frames'] else IDLE
        base = s.distance-self._me(s,t)
        # Use only the useful part of a long advantage. A step cannot pass
        # through the opponent, and the backward option stops at the edge.
        if direction > 0:
            shift = min(shift,max(0.,base-.75))
        if direction < 0:
            reach = max(x+y for x,y in zip(self.a[LIGHT]['reach'],self.a[LIGHT]['advance']))
            shift = max(shift,min(0.,base-reach-.1))
        dist = max(.35,base-shift)
        return replace(s,distance=dist,us=free_id if free else s.us,
                       our_f=0. if free else s.our_f+t,enemy=enemy,enemy_f=0.,
                       enemy_cos=1.,enemy_speed=0.,enemy_side=0.,our_side=0.,enemy_start_mpf=None,
                       our_speed=shift/duration if duration else 0.,
                       delay=max(0.,s.delay-t),
                       back_room=None if s.back_room is None else max(0.,s.back_room+shift),
                       front_room=None if s.front_room is None else max(0.,s.front_room-shift)),shift

    def _next(self,s,roll):
        u,e = self._our_gates(s.us,s.our_f),self.gates(s.enemy,s.enemy_f)
        return self._response(s,u,e,self._plans(s,u),roll)

    def _roll_starts(self,s,e):
        # Modes from development bouts. These do not replace the raw Dodge
        # cancel gate, which for some hit reactions starts at zero.
        if s.buffered_roll_f is not None:
            return [max(0.,s.buffered_roll_f-s.enemy_f)]
        modes = {5204:(10.,25.),5304:(35.,),5000:(10.,),5001:(10.,),5002:(10.,)}
        if s.enemy == 5204 and s.us == RUN_H:
            modes[5204] = (25.,)
        return [max(0.,f-s.enemy_f) for f in modes.get(s.enemy,()) if f>=s.enemy_f]

    def _second(self,s,u,e):
        result = {}
        t = e['attack']
        if t is not None:
            wait,_ = self._branch(s,u,t,LIGHT,0)
            back,d = self._branch(s,u,t,LIGHT,-1)
            press,_ = self._branch(s,u,t,LIGHT,1)
            result['light'] = dict(at=_r(t),wait=self._next(wait,False),back=self._next(back,False),
                                   back_m=_r(-d),advance=self._next(press,False))
        cases = []
        for t in self._roll_starts(s,e):
            directions = {}
            for i in self.rolls:
                wait,_ = self._branch(s,u,t,i,0)
                ahead,d = self._branch(s,u,t,i,1)
                directions[str(i)] = dict(wait=self._next(wait,True),advance=self._next(ahead,True))
            cases.append(dict(at=_r(t),directions=directions,advance_m=_r(d)))
        if cases:
            result['roll'] = cases[0]
            result['later_roll'] = cases[1:]
        return result

    def _features(self,s,u,e,own,roll,threat,turned):
        if s.committed or 'light' not in own:
            return (0.,)*len(self.feature_names)
        light = own['light']
        heavy = own.get('run_heavy',{})
        reset = own.get('reset_light',{})
        moving = s.enemy_speed < -.04 and s.enemy in FREE
        def now(d,n):
            return bool(d.get(n,{}).get('now'))
        def short(c):
            return c.get('margin',0.) < -.1
        def escape(c):
            return c.get('still') and (c.get('escape_margin') or 0.)<-.1
        def safe(c):
            return (c.get('still') and c.get('retreat') and not c.get('escape_edge')
                    and not c.get('intercept'))
        # The two lead-in hypotheses are deliberately separate. No hidden
        # prediction of the next input. Both may be plausible at once.
        retreat = advance = False
        if 5000 <= s.enemy < 5400 and u['move'] is not None:
            if e['attack'] is not None:
                t = e['attack']
                back,d = self._branch(s,u,t,LIGHT,-1)
                if d < -.05:
                    wait,_ = self._branch(s,u,t,LIGHT,0)
                    retreat = (self._retreat(wait,self._our_gates(wait.us,wait.our_f))[0] is False
                               and self._retreat(back,self._our_gates(back.us,back.our_f))[1] is True)
            for t in self._roll_starts(s,e):
                ahead,d = self._branch(s,u,t,27111,1)
                if d > .05:
                    wait,_ = self._branch(s,u,t,27111,0)
                    def near(z):
                        a = self._our_gates(z.us,z.our_f)
                        plan = self._plans(z,a).get('light')
                        return plan and self._window(z,a,plan,16.,20.,21.,True,0.,True)['now']
                    advance = advance or (near(ahead) and not near(wait))
        danger = threat.get('outside') is False or turned.get('outside') is False
        current = now(threat,'light')
        possible = now(turned,'light')
        early_roll = roll and roll['until_f'] is not None and roll['until_f'] >= 10
        hurt = 5000 <= s.us < 5400
        # Avoid treating a late roll (already able to act by contact) as
        # either a guaranteed catch or a reason to reject the next exchange.
        flags = (
            short(light),escape(light),safe(light) and s.enemy not in FREE and not roll,
            moving and escape(light),light['intercept'] and danger,current and (not turned or possible),
            now(roll,'light'), early_roll and not now(roll,'light'),short(heavy),
            heavy.get('intercept') and danger,now(threat,'run_heavy'),now(roll,'run_heavy'),
            short(reset),safe(reset),threat.get('outside') is True and not danger and not threat.get('edge')
            and light['still'] and not light['intercept'],
            danger and threat.get('can_retreat'),retreat,advance,danger,
            short(light) and s.enemy in FREE,
            possible != current and bool(turned),hurt and escape(light) and not roll,
            light['beats_active'],s.us==RUN and (s.our_cos<.65 or s.enemy_speed<-.08)
            and not roll and not threat,early_roll and short(light),escape(reset),
            roll and not early_roll,s.us==RUN,
            hurt and 2.2<=s.distance<=4.2 and e['move'] is not None and e['run']<=6
            and light['still'] and not roll and not threat,
            threat and threat['until_f'] is not None and 0 < threat['until_f'] < 15
            and threat['outside'] is True and light['still'],
            hurt and light['escape_edge'] and light['retreat'] and not roll and not threat,
            early_roll and not roll.get('uncertain_heading'))
        values = [float(bool(v)) for v in flags]
        if roll.get('uncertain_heading'):
            for key in ('light_catch','heavy_catch','enemy_roll_approach','roll_missed'):
                values[self.feature_names.index(key)] *= .35
        return tuple(values)

    def _query(self,s,fast):
        blank = (0.,)*len(self.feature_names)
        if not self._valid(s):
            return blank if fast else dict(valid=False,reason='unknown_state_or_geometry',
                ours={},theirs={},own={},roll={},threat={},second={},features=blank)
        u,e = self._our_gates(s.us,s.our_f),self.gates(s.enemy,s.enemy_f)
        plans = self._plans(s,u)
        if s.committed:
            plans = {k:v for k,v in plans.items() if k=='reset_light'}
        own = {n:self._own(s,u,e,*p) for n,p in plans.items() if not fast or n!='run_light'}
        threat = self._response(s,u,e,plans,False,fast) if s.enemy in self.a else {}
        roll = self._response(s,u,e,plans,True,fast) if s.enemy in self.rolls else {}
        turned = {}
        if threat and s.enemy_cos < .93 and s.enemy_f < self.a[s.enemy]['active'][1]:
            turned = self._response(replace(s,enemy_cos=1.),u,e,plans,False,fast)
        feats = self._features(s,u,e,own,roll,threat,turned)
        if fast:
            return feats
        second = self._second(s,u,e) if not s.committed and 5000 <= s.enemy < 5400 else {}
        return dict(valid=True,reason='committed' if s.committed else 'conditional',
                    ours=u,theirs=e,own=own,roll=roll,threat=threat,turn_in=turned,second=second,features=feats)

    def features(self,s):
        return self._query(s,True)

    def evaluate(self,s):
        return self._query(s,False)
