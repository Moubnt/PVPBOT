"""Advisory first R1 routes, locked F27 mirror, times relative to observation i.

Motion and confirmed hit-reaction curves come from the existing frozen guides.
No keys, action masks, rewards or access to future observations. A feasible
row is a conditional geometry calculation, never a certified hit.
"""
from __future__ import annotations

from functools import lru_cache
import math

from .first_light_guide import LIMITS, SHORT, _face, _movement, _r, _range, _valid
from .light_choices25 import HEAVY_HURT
from .light_prebuffer25 import LightPrebuffer25, HEAVY_BACKROLL
from .space_table import RUN_L
from .spatial_precision import (FREE, IDLE, LIGHT, ROLL, ROLL_L, RUN, RUN_H,
                                _val, clamp, continuous, dot, pos, unit)

KINDS = ('roll', 'pre_roll', 'punish', 'pre_punish', 'open')
ROUTES = ('hold', 'step', 'forward', 'back', 'release_s')
# Calibrated ordinary W, then keep walking at the short-step cruise speed.
WALK = (0., .012, .038, .085, .150, .235, .342, .46, .58, .70, .82)
TRANSITION = (10026020, 10026030)
HURT = (*SHORT, *HEAVY_HURT)


def _times(lo, hi):
    """Half-frame integration, preserving fractional event boundaries."""
    while lo + 1.e-6 < hi:
        span = min(.5, hi-lo)
        yield lo, span
        lo += span


def _arc(c, t, speed):
    return _val(c, t) + speed*max(0., t-(len(c)-1))


def _ready(row):
    # The guard reset's previous decision owns its reset R1 or legal roll.
    # Never reinterpret an existing commitment as a movement opportunity.
    guard=row.get('guard_reset_commitment')
    if (guard.get('active',False) if isinstance(guard,dict) else guard):
        return False
    return (row.get('enabled') is not False and not any(row.get(k) for k in
            ('commit', 'pending', 'guard_reset_light', 'stop_light_pending',
             'stop_light_commitment', 'guard_roll_walk'))
            and not (set(row.get('held') or ()) & {'guard','block','defend'}))


def _history(obs, i):
    """Only use a continuous local suffix. Do not join across a bad clock."""
    n = i
    while n > max(0, i-40):
        a, b = obs[n-1], obs[n]
        try:
            if not continuous(a,b):
                break
            if not all(math.isfinite(a[k][v]) for k in ('me','foe') for v in ('x','z')):
                break
        except (TypeError, KeyError):
            break
        n -= 1
    return [obs[j] for j in range(n,i+1)]


def _hit(ph, obs, i):
    """Require a unique observed HP drop, compatible reaction and contact.

    In extend25/a/007 HP moved at h5049 but 5204 first appeared at h5051.
    Do not move either event. The present prefix must contain BOTH.
    """
    src=obs[i]['me']['id']
    hurt=obs[i]['foe']['id']
    if not ((src in (LIGHT,ROLL_L) and hurt in SHORT) or (src==RUN_H and hurt in HEAVY_HURT)):
        return None
    n=i
    while n and obs[n-1]['foe']['id']==hurt:
        n-=1
    if not n:
        return None
    first=i
    while first>0 and obs[first-1]['me']['id']==src:
        first-=1
    if first>n:
        return None
    drops=[]
    active=[]
    lo,hi=ph.a[src]['active']
    for j in range(first,i+1):
        v=obs[j]
        f=v['me'].get('f')
        if f is None or not math.isfinite(f) or f<0:
            return None
        if j>first and f+.1<obs[j-1]['me']['f']:
            return None
        if lo-.01<=f<hi-.01:
            active.append(j)
        if j>=n:
            g=v['foe'].get('f')
            if g is None or not math.isfinite(g) or g<0 or j>n and g+.1<obs[j-1]['foe']['f']:
                return None
        if not j:
            continue
        prev, hp=obs[j-1]['foe'].get('hp'),v['foe'].get('hp')
        if not prev or not hp or hp>prev:
            return None
        if hp<prev:
            drops.append(j)
    if len(drops)!=1 or abs(drops[0]-n)>2 or not any(abs(k-drops[0])<=2 for k in active):
        return None
    return src,n,drops[0]


def _carry(ph, obs, i, side, duration, axis, flags):
    """Remaining motion up to a gate. Never add the completed stride again."""
    v = obs[i][side]
    a, f, x = v['id'], v['f'], pos(v)
    if a in ROLL and f <= 21:
        track = ph.roll.track(obs, i, side)
        if track is not None:
            def rolled(t):
                v = track.at(min(21., f+min(duration, max(t,0.))))
                return complex(v['x'],v['z'])
            flags.add('roll_tail')
            return rolled
    if a in ph.a:
        face = _face(v)
        curve = ph.a[a]['advance']
        return lambda t: x+face*(_val(curve, f+min(duration,max(0.,t)))-_val(curve,f))
    if a in HURT and duration>0:
        flags.add(side+'_hurt_push_unknown')
    elif a not in FREE and duration>0:
        flags.add(side+'_residual_unknown')
    return lambda t: x


class _Scene:
    def __init__(self, guide, obs, kind, turn_wait):
        self.g, self.ph = guide, guide.ph
        self.o, self.i = obs, len(obs)-1
        self.row, self.kind = obs[-1], kind
        self.me, self.foe = self.row['me'], self.row['foe']
        self.us, self.them = self.me['id'], self.foe['id']
        self.x, self.y = pos(self.me), pos(self.foe)
        self.axis = unit(self.y-self.x)
        self.box = self.ph.room(self.row)
        self.flags = set()
        self.held = set(self.row.get('held') or ())
        self.velocity = _movement(obs,self.i,'me')
        self.other_v = _movement(obs,self.i,'foe')
        self.speed = dot(self.velocity,self.axis)
        # A fresh Space press while standing is not a sprint. An observed
        # run is stronger evidence than key age. Do not borrow remote keys.
        n=self.i
        while n and 'space' in obs[n-1].get('held',()):
            n-=1
        pressed='space' in self.held
        age=(obs[-1]['t']-obs[n]['t'])*30 if pressed and n<self.i else 0.
        carried = pressed and any(z['me']['id']==RUN for z in obs[n:])
        self.sprint_wait=0. if self.us==RUN or carried else max(0.,self.ph.c['cold_to_run']-age)
        self.sprint_age=age
        self.hot=self.sprint_wait<.01
        self.meta, self.delay = None, 0.
        self.track = None
        self.audit = dict(space_age_f=_r(age),sprint_wait_f=_r(self.sprint_wait),
                          sprint_state='running' if self.us==RUN else
                          'preloaded' if self.hot else 'charging' if pressed else 'cold')
        if self.box is None:
            self.flags.add('unknown_wall')
        if abs(dot(self.velocity, 1j*self.axis))>.05:
            self.flags.add('lateral_motion')
        if dot(_face(self.me),self.axis)<.94:
            self.flags.add('turn')
        if self.foe.get('lock') is False:
            self.flags.add('enemy_heading_not_locked')
        if any(v.get('speed') not in (None,1.) for v in (self.me,self.foe)):
            self.flags.add('non_unit_playback')
        # For us, even a held sprint never acquires the earlier Block gate.
        self.gates = self.ph.legacy._our_gates(self.us,self.me['f'])
        self.move = self.gates['move']
        if self.us in TRANSITION:
            self.move = max(0., 4.-self.me['f']-1.)
            self.flags.add('stop_transition_only')
        self.wait = None if self.move is None else max(turn_wait,self.move)
        if self.move is not None and pressed:
            self.sprint_wait=max(0.,self.sprint_wait-self.move)
            self.hot=self.sprint_wait<.01
        self.enemy = self.ph.legacy.gates(self.them,self.foe['f'])
        self.lag_error=0.

    def _post(self, reply, roll_id, offset):
        """A confirmed strike permits measured push/transition estimates."""
        hit = _hit(self.ph,self.o,self.i)
        y, v = self.y, self.foe
        if hit:
            src,n,drop=hit
            if reply=='roll' and src!=RUN_H:
                return False
            table=self.g.cfg['after_hit'][f'{src}-{reply}']
            f=v['f']
            stat=table['push_left'].get(str(int(f+.001)))
            if not stat or f>=table['onset'][1]:
                return False
            delay=[max(0.,u-f) for u in table['onset']]
            pre=dict(source=src,reply=reply,delay=delay,push=stat['q'],release=self.move,
                     advantage=_r(delay[1]-self.move),movement='ordinary_move',hurt=v['id'],
                     support=stat['n'],unverified=src!=LIGHT,hp_h=self.o[drop]['h'],
                     hurt_h=self.o[n]['h'],hp_minus_hurt=drop-n)
            if drop!=n:
                self.flags.add('hp_hurt_offset')
            delta = y-pos(self.o[hit[1]]['foe'])
            direction = unit(delta) if abs(delta)>.05 else self.axis
            if dot(direction,self.axis)<.85:
                self.flags.add('lateral_push')
            landing = y+direction*pre['push'][1]
            self.delay = pre['delay'][1]
            if pre.get('unverified'):
                self.flags.add('limited_transition_evidence')
        else:
            # With no supported timing table only offer a clearly marked
            # earliest-gate scenario. An R1 during a chain can be R1 #2.
            # The raw Dodge=0 record of damage animations is not a usable
            # hurt-to-roll transition, so never use that as an onset.
            if self.them in FREE or self.them in HURT or 5000<=self.them<5400:
                return False
            if reply=='r1' and (self.them in ROLL or self.them in (RUN_L,ROLL_L)
                                or LIGHT<=self.them<LIGHT+50):
                return False
            gate = self.enemy['dodge' if reply=='roll' else 'attack']
            if gate is None or gate<=0 or self.them not in (*self.ph.a,*ROLL):
                return False
            self.delay = gate
            landing = _carry(self.ph,self.o,self.i,'foe',gate,-self.axis,self.flags)(gate)
            pre = dict(source=self.them,reply=reply,release=self.move,
                       delay=[gate]*3,advantage=_r(gate-self.move),support=0,
                       unverified=True, movement='ordinary_move')
            self.flags.add('gate_only_unmeasured')
        self.meta = pre
        self.flags.add('buffer_hypothesis')
        if abs(landing-clamp(landing,self.box))>.02:
            self.flags.add('wall')
        landing = clamp(landing,self.box)
        # Interpolation is used only before the predicted reply for body
        # spacing. It is not a measured trajectory during hitstun.
        def before(t):
            if self.delay<=0:
                return landing
            return y+(landing-y)*max(0.,min(1.,t/self.delay))
        self.aid = roll_id if reply=='roll' else LIGHT
        heading = -unit(landing-self.origin) or -self.axis
        if reply=='roll':
            heading *= (1,-1,1j,-1j)[roll_id-27110]*complex(math.cos(offset),math.sin(offset))
            curve = self.ph.roll.curves['foe',roll_id]
            if hit and hit[0]==RUN_H and roll_id==27111:
                curve = HEAVY_BACKROLL
                pre['roll_curve'] = 'host_foe_after_running_heavy'
        else:
            curve = self.ph.curve(LIGHT,0.,'foe')
        self.face = heading
        self.target = lambda t: before(t) if t<self.delay else clamp(
            landing+heading*_val(curve,t-self.delay),self.box)
        if abs(landing+heading*_val(curve,19.999)-self.target(self.delay+19.999))>.02:
            self.flags.add('wall')
        return True

    def setup(self, roll_id, offset):
        if self.move is None:
            return False
        self.prior = _carry(self.ph,self.o,self.i,'me',self.move,self.axis,self.flags)
        self.origin = clamp(self.prior(self.move),self.box)
        if abs(self.origin-self.prior(self.move))>.02:
            self.flags.add('wall')
        kind, a, f = self.kind,self.them,self.foe['f']
        if kind=='open':
            if a in ROLL or self.enemy['move'] is None:
                return False
            self.aid = a
            self.target = lambda t: self.y
            return True
        if kind.startswith('pre_'):
            return self._post('roll' if kind=='pre_roll' else 'r1', roll_id, offset)
        if not (a in ROLL if kind=='roll' else a in (LIGHT,RUN_H)) or f>=LIMITS[a][1]:
            return False
        self.aid, self.delay = a, -f
        if kind=='roll':
            track = self.ph.roll.track(self.o,self.i)
            if track is None:
                return False
            self.track = track
            pred = track.at(20.)
            self.flags.update(pred['flags'])
            self.audit['roll_uncertainty_m'] = pred['uncertainty']
            def target(t):
                p = track.at(min(21., f+max(0.,t)))
                return complex(p['x'],p['z'])
            self.target = target
            return True
        # A fully visible sword's travel is a residual, not a new attack.
        self.face = -self.axis if f<=3 else _face(self.foe)
        if dot(_face(self.foe), -self.axis)<.94:
            self.flags.add('enemy_turn')
        first = self.i
        while first>0 and self.o[first-1]['foe']['id']==a:
            first -= 1
        prior_v = _movement(self.o, first-1,'foe') if first else self.other_v
        if first<2:
            self.flags.add('startup_velocity_unknown')
        curve = self.ph.curve(a,dot(prior_v,-self.axis),'foe')
        self.target = lambda t: clamp(self.y+self.face*(_val(curve,f+max(0.,t))-_val(curve,f)),self.box)
        return True

    def travel(self, route, u):
        """Signed movement before releasing direction. u excludes action lock."""
        if route=='hold' or u<=0:
            return 0.
        c = self.ph.c
        # extend25 a/000..005: directions pre-held through running R2 F38.
        # Free W is not the slower guard-walk curve. One initial half frame
        # of step / reversal remains uncertain and must be re-observed.
        if self.us==RUN_H and self.move>0 and self.wait==self.move:
            if route=='step':
                return .131*max(0.,u-.5)
            if self.hot:
                if route=='forward':
                    return c['run']*u
                return .04*min(1.,u)-c['run']*max(0.,u-1.)
        if route=='step':
            if self.us==10020110:
                return .131*u
            if self.us==IDLE:
                return .131*max(0.,u-.5)
            return _arc(WALK,u,.12)
        sign = 1 if route=='forward' else -1
        if self.us==RUN and self.speed*sign>.15:
            return sign*c['run']*u
        if self.us==IDLE and self.hot:
            first = .095 if sign==1 else .055
            return sign*(first*min(1.,u)+c['run']*max(0.,u-1.))
        if self.hot:
            age = 0.
            if self.us in (10020111,10020110,RUN) and self.speed*sign>.03:
                age = min(9.,self.me['f']+.5)
            curve = c['hot_curve']
            return sign*(_arc(curve,u+age,c['run'])-_val(curve,age))
        # Starting the sprint key now is different from an already charged run.
        cold=min(u,self.sprint_wait)
        # Old p3/016 and p3/017 begin with walking (~.11 m/f), not
        # a prepared sprint. Releasing Space that early actually rolled.
        walk=(.131 if sign==1 else .11)*max(0.,cold-(.5 if self.us==IDLE else 0.))
        return sign*(walk+c['run']*max(0.,u-self.sprint_wait))

    def motion(self, route, q):
        """q is the route switch / stop request, not always the Light key."""
        age = q-self.wait
        if age < -1e-5 or self.us in TRANSITION and route!='hold':
            return None
        flags = set()
        if self.us not in FREE:
            flags.add('recheck_free_animation')
            if self.us==RUN_H and route!='hold':
                flags.add('preload_direction_before_move')
        if route=='hold':
            if self.us in FREE and self.us!=IDLE and q>.01:
                return None
            style,lag,slide = self.g._brake(self.row,None if self.us in FREE else 'idle')
            if style=='sprint_back' and self.me['f']>=6.8 and self.speed<-.12:
                style,lag,slide = 'sustained_back',2.5,-.25
        elif route=='step':
            if self.us in FREE and (self.us not in (10020110,IDLE) or self.hot):
                return None
            if age<.5 and self.us!=10020110:
                return None
            if 'space' in self.held:
                flags.add('release_sprint_in_recovery')
            style,lag,slide = 'walk_through',1.5,0.
        elif route=='release_s':
            if self.us==RUN and self.speed<-.04 and {'s','space'}<=self.held:
                pass
            elif self.hot and age>=3.:
                flags.add('verify_backward_run')
            elif not self.hot and age>=self.sprint_wait+1:
                flags.add('verify_backward_run')
            else:
                return None
            # Distinct measured human route. Not the neutral stop actuator.
            flags.add('separate_space_release')
            style,lag,slide='hold_s_after_release',2.,self.g.cfg['keep_s'][2]
        else:
            if age<.5:
                return None
            hot = self.hot or age>=self.sprint_wait
            if route=='back' and hot and (age>=8. or
                    (self.us==RUN and self.me['f']>=6.8 and self.speed<-.12)):
                style,lag,slide='sustained_back',2.5,-.25
            else:
                style,lag,slide=self.g._brake(self.row,('sprint_' if hot else 'walking_')+route)
            if not hot:
                flags.add('cold_run_not_ready')
            if route=='back' and 5<=age<=8.:
                flags.add('stop_transition')
        if route in ('back','forward','release_s') and self.speed*(1 if route=='forward' else -1)<-.05:
            flags.add('reversal')
        # The physical neutral stop waits for a ready body before sending R1.
        # Estimates split the measured request->onset lag. A future readiness
        # sample is required; a decision is not evidence of a pulse.
        if style=='walk_through':
            prefix=0.
        elif style=='hold_s_after_release':
            prefix=1.
        elif style=='idle' and self.us==IDLE and self.me['f']+q>=3 and not self.held.intersection('wasd'):
            prefix=0.
        else:
            prefix=max(1.,lag-1.5)
            lag=max(lag,prefix+1.5)
            flags.add('verify_stop_body')
        # A running-heavy reversal in a/002 and a/006 first showed
        # 27032000 at F0.5 three samples after dropping Space.
        if style=='hold_s_after_release' and self.us==RUN_H:
            lag=2.5
        lag+=self.lag_error
        start, request = q+lag, q+prefix
        axis = unit(self.y-self.origin) or self.axis

        def travel(t):
            d=self.travel(route,max(0.,t-self.wait))
            if self.meta and d>0:
                # No movement through a hurt actor. Follow after it rolls.
                cap=max(0.,abs(self.target(self.delay)-self.origin)-.85)
                d0=self.travel(route,max(0.,min(t,self.delay)-self.wait))
                if d0>cap:
                    flags.add('body_contact')
                    d-=d0-cap
            return d
        pre = travel(q)
        if style=='walk_through':
            slide=travel(start)-pre
        raw=self.origin+axis*(pre+slide)
        launch=clamp(raw,self.box)
        if abs(launch-raw)>.02:
            flags.add('wall')
        curve=self.ph.curve(LIGHT,.1 if style=='walk_through' else 0.,'me')
        if style=='sustained_back':
            curve=self.g.cfg['long_back_curve']
        elif style=='hold_s_after_release':
            curve=[d-slide for d in self.g.cfg['keep_s'][2:]]
        future=self.target(start+7.)
        aim=unit(future-launch) or axis
        if dot(aim,axis)<.95:
            flags.add('turn')
        if abs(launch-self.target(start))<.74:
            flags.add('body_contact')

        # A release can still move us backwards for several more frames.
        # If the projection touches a wall, clipping each point independently
        # cannot model the subsequent wall slide / turn. Keep the geometry
        # row, but do not count it as a clean opportunity.
        if self.box and (pre<0 or slide<0 or min(curve)<0.):
            extreme=raw+aim*min(0.,min(curve))
            if abs(extreme-clamp(extreme,self.box))>.01 or abs(raw-launch)>.01:
                flags.update(('wall','brake_hits_wall'))

        def at(t):
            if t<self.wait:
                return clamp(self.prior(t),self.box)
            if t<q:
                return clamp(self.origin+axis*travel(t),self.box)
            if t<start:
                if style=='hold_s_after_release':
                    delta=_val(self.g.cfg['keep_s'],t-q)
                elif style=='walk_through':
                    delta=travel(t)-pre
                else:
                    delta=slide*min(1., (t-q)/min(lag,2.55))
                return clamp(self.origin+axis*(pre+delta),self.box)
            return clamp(launch+aim*_val(curve,t-start),self.box)
        info=dict(route=route,style=style,release=_r(q),request=_r(request),start=_r(start),
                  light_command=_r(request),request_phase=_r(request-self.delay),
                  release_phase=_r(q-self.delay),start_phase=_r(start-self.delay),
                  moved=_r(dot(launch-self.x,self.axis)),launch_distance=_r(abs(self.target(start)-launch)))
        if self.meta:
            info['predicted_reply_distance']=_r(abs(self.target(self.delay)-at(self.delay)))
        return at, aim, start, info, flags

    def danger(self, at, aid, delay, target, face, end=math.inf):
        """Remaining enemy active interval only. Positive clearance is safe."""
        if aid not in self.ph.a:
            return None
        margin=[]
        for k in range(*self.ph.a[aid]['active']):
            for t,_ in _times(max(0.,delay+k), min(delay+k+1.,end)):
                # Host sees remote commitment with a measured phase offset.
                # Do not advance our retreat into a previous threat frame.
                relative=at(max(0.,t-self.ph.c['remote_lead']))-target(t)
                margin.append(self.ph.margin(aid,k,relative,face))
        return -max(margin) if margin else None

    def assess(self, route, q, only_now):
        m=self.motion(route,q)
        if m is None:
            return None
        at,aim,start,info,flags=m
        if only_now and info['request']>0:
            return None
        lo,hi=LIMITS[self.aid]
        if start+13>=self.delay+hi or start+17<=self.delay+lo:
            return None
        overlaps=[]
        for k in range(13,17):
            for t,span in _times(max(start+k,self.delay+lo),min(start+k+1,self.delay+hi)):
                z=self.target(t)-at(t)
                if dot(z,aim)<.72:
                    flags.add('body_contact')
                overlaps.append((t,self.ph.margin(LIGHT,k,z,aim),span))
        if not overlaps:
            return None
        clearance=[]
        if self.aid in (LIGHT,RUN_H):
            c=self.danger(at,self.aid,self.delay,self.target,self.face)
            if c is not None:
                clearance.append(c)
            else:
                flags.add('enemy_active_already_ended')
        if self.meta and self.them in self.ph.a:
            fn=_carry(self.ph,self.o,self.i,'foe',self.delay,-self.axis,flags)
            c=self.danger(at,self.them,-self.foe['f'],fn,_face(self.foe),self.delay)
            if c is not None:
                clearance.append(c)
        safe=min(clearance,default=None)
        good=[(t-self.delay,dt) for t,m,dt in overlaps if m>=0.]
        score=max(m for t,m,dt in overlaps)
        if score<.18 or (safe is not None and safe<.18):
            flags.add('thin_margin')
        if self.meta and info['request']<self.delay:
            flags.add('before_expected_reply')
        if self.aid==LIGHT and good and good[0][0]>=18:
            flags.add('chain_possible')
        span=sum(dt for t,dt in good)
        if 0.<span<.49:
            flags.add('subframe_only')
        geometry=bool(good and (safe is None or safe>0))
        unknown=bool(flags.intersection(('brake_hits_wall','subframe_only')))
        info.update(feasible=None if geometry and unknown else geometry,geometry_feasible=geometry,
                    margin=_r(score),clearance=_r(safe),overlap=_r(span),
                    contact_phase=[_r(t) for t,dt in good],flags=sorted(flags))
        return info

    def opening(self, route, q, reaction_ms, motion, visible_lag, only_now):
        m = self.motion(route,q)
        if m is None:
            return None
        at,aim,start,info,flags=m
        if only_now and info['request']>0:
            return None
        vel=self.other_v
        away=dot(vel,self.axis)
        if abs(vel)>.26:
            flags.add('opponent_velocity_uncertain')
            vel=unit(vel)*self.ph.c['run']
        free=self.them in FREE
        prior=_carry(self.ph,self.o,self.i,'foe',self.enemy['move'],-self.axis,flags)
        if free and self.them!=IDLE:
            prior=lambda t:self.y+vel*t
        already=free and away>.06 and motion!='stay'
        respond=start+visible_lag+.03*reaction_ms
        wait=0. if already else max(self.enemy['move'],respond)
        if motion=='cold' and self.them!=RUN and not already:
            wait+=self.ph.c['input_frames']
        if wait>=60:
            return None
        retreat=self.ph.route(self.o,self.i,mode=motion,delay=wait)
        if not retreat:
            return None
        # Rebase the backward distance at the actual movement gate.
        # Residual steps along the attack do not continue into its run.
        def forecast(t):
            y0=prior(min(t,wait))
            if t>wait and motion!='stay':
                y0+=self.axis*(retreat.displacement(t)-retreat.displacement(wait))
            y=clamp(y0,self.box)
            if abs(y0-y)>.02:
                flags.add('wall')
            return y
        def evaluate(where):
            rows=[]
            for k in range(13,17):
                t=start+k
                for u,w in _times(t,t+1.):
                    z=clamp(where(u),self.box)-at(u)
                    if dot(z,aim)<.75:
                        flags.add('body_contact')
                    rows.append((u,self.ph.margin(LIGHT,k,z,aim),w))
            return rows
        samples=evaluate(forecast)
        contacts=[(t,w) for t,m,w in samples if m>=0.]
        margin=max(m for t,m,w in samples)
        if margin<.18:
            flags.add('thin_margin')
        if self.them==RUN and not already:
            flags.add('turn_then_retreat')
        # A reactive counter and a retreat are alternative futures. Compare
        # first contacts against a non-retreating target in the counter branch.
        # A hit before their hit may interrupt them, not after it.
        def clash(aid,ready):
            fwd = -self.axis
            origin=clamp(prior(ready),self.box)
            curve=self.ph.curve(aid,0.,'foe')
            def striking(t):
                if t<ready:
                    return clamp(prior(t),self.box)
                return clamp(origin+fwd*_val(curve,t-ready),self.box)
            our=next((t for t,m,w in evaluate(striking) if m>=0.),None)
            end=min(ready+self.ph.a[aid]['active'][1],start+17.)
            other=next((t for k in range(*self.ph.a[aid]['active'])
                        for t,w in _times(ready+k,min(ready+k+1.,end))
                        if self.ph.margin(aid,k,at(t)-striking(t),fwd)>=0.),None)
            return dict(attack=aid,start=_r(ready),our_contact=_r(our),enemy_contact=_r(other),
                        intercepted=other is not None and (our is None or other<our),
                        trade=other is not None and our is not None and abs(other-our)<1.)
        counters=[]
        earliest=[]
        # In a chain the next R1 may be a combo rather than first R1.
        if free or self.them in HURT:
            lag=1.5
            if self.them==RUN:
                lag=4. if away<-.04 else 6.5
                if away<-.04:
                    counters.append(clash(RUN_L,respond+1.5))
                    earliest.append(clash(RUN_L,1.5))
            gate=self.enemy['attack']
            if gate is not None:
                counters.append(clash(LIGHT,max(respond+lag,gate)))
                earliest.append(clash(LIGHT,max(lag,gate)))
        if not counters:
            flags.add('counter_mapping_unknown')
        intercepted=any(c['intercepted'] for c in counters) if counters else None
        preempt=any(c['intercepted'] for c in earliest) if earliest else None
        if preempt:
            flags.add('earliest_intercept')
        if intercepted:
            flags.add('reactive_intercept')
        traded=any(c['trade'] for c in counters)
        if traded:
            flags.add('trade_window')
        c=self.danger(at,self.them,-self.foe['f'],prior,_face(self.foe),self.enemy['move'])
        geometry=bool(contacts and not preempt and not intercepted and not traded and (c is None or c>0))
        info.update(feasible=None if geometry and 'brake_hits_wall' in flags else geometry,
                    geometry_feasible=geometry,
                    margin=_r(margin),overlap=_r(sum(w for t,w in contacts)),
                    contact_phase=[_r(t-start) for t,w in contacts],clearance=_r(c),
                    already_retreating=already,retreat_f=_r(wait),reaction_ms=reaction_ms,
                    out_of_range=margin<0,intercept=preempt,reactive_intercept=intercepted,
                    counter_risk=earliest,counters=counters,
                    flags=sorted(flags))
        return info


@lru_cache(maxsize=1)
def _guide():
    return LightPrebuffer25()


def _rank(plan):
    score=plan['margin']
    clear=plan['clearance']
    room=score if clear is None else min(score,clear)
    return (plan.get('across_lags',False), room>=.18, 'before_expected_reply' not in plan['flags'],
            plan['overlap'],min(room,.4),-len(plan['flags']),-plan['request'])


def query(obs, i, kind, *, roll_id=27111, offset=0., routes=None, only_now=False,
          reaction_ms=150., motion='hot', visible_lag=0., direction_wait=0.,
          approach_frames=0., lag_errors=(-.5, 0., .5)):
    """Evaluate one prefix without changing the current commitment.

    All distances are metres, all times except reaction_ms are 30 Hz frames.
    move_f is the remaining ordinary movement gate. For a plan, release
    is the route switch / stop request, request the estimated R1 pulse and
    start the estimated animation onset. stop timing requires fresh evidence
    from the real actuator. only_now refers to the R1 key. Feasible=None
    means a geometric contact with incomplete support. Positive clearance
    means the proposed route clears the projected incoming active frames.

    For open, default to a direct R1 once movement is allowed. Specify an
    approach duration after that gate to test a step or sprint instead.
    lag_errors are animation onset perturbations from the calibrated lag.
    They do not move the physical pulse. Use (0.,) for the nominal row only.
    pre_roll and pre_punish are conditional estimates and must be replaced
    with a new observed query as soon as the opponent actually acts.
    """
    lag_errors=tuple(dict.fromkeys(lag_errors))
    if 0. not in lag_errors or not all(-.5<=v<=.5 for v in lag_errors):
        raise ValueError('include zero and use onset errors in [-0.5,0.5]')
    if (kind not in KINDS or not 0<=reaction_ms<=500 or not 0<=visible_lag<=6
            or not 0<=direction_wait<=20 or not 0<=approach_frames<=20
            or motion not in ('hot','cold','stay') or roll_id not in ROLL
            or not math.isfinite(offset) or abs(offset)>math.pi/4):
        raise ValueError('outside the supported first-light scenarios')
    if routes is None:
        routes=('hold',) if kind=='open' and not approach_frames else ROUTES
    if isinstance(routes,str):
        routes=(routes,)
    routes=tuple(dict.fromkeys(routes))
    if any(route not in ROUTES for route in routes):
        raise ValueError('unknown first-light movement route')
    if not _valid(obs,i) or not _ready(obs[i]):
        return None
    o=_history(obs,i)
    s=_Scene(_guide(),o,kind,direction_wait)
    if not s.setup(roll_id,offset):
        return None
    plans=[]
    opportunity=None
    if kind=='open':
        times=(s.wait+approach_frames,)
    else:
        lo,hi=LIMITS[s.aid]
        opportunity=[_r(s.delay+lo),_r(s.delay+hi)]
        times=tuple(_range(s.wait,s.delay+hi-14.49))
    for route in routes:
        for q in times:
            if only_now and q>0:
                break
            def sample(error):
                s.lag_error=error
                return (s.opening(route,q,reaction_ms,motion,visible_lag,only_now) if kind=='open'
                        else s.assess(route,q,only_now))
            plan=sample(0.)
            if not plan:
                continue
            variants=[]
            for error in lag_errors:
                alt=sample(error) if error else plan
                variants.append(dict(lag_error=error,feasible=bool(alt and alt['feasible']),
                                     margin=alt and alt['margin'],overlap=alt['overlap'] if alt else 0.,
                                     clearance=alt and alt['clearance']))
            plan.update(variants=variants,across_lags=all(v['feasible'] for v in variants))
            plans.append(plan)
    best=max((p for p in plans if p['feasible']),key=_rank,default=None)
    if kind=='open' and len(plans)==1:
        for field in ('out_of_range','intercept','reactive_intercept','already_retreating'):
            s.audit[field]=plans[0][field]
    unsure=any(p['feasible'] is None for p in plans)
    reason=('candidate' if best else 'uncertain' if unsure else
            'no_safe_contact' if plans else 'no_timing_or_route')
    return dict(kind=kind,source=s.us,target=s.aid,attack=LIGHT,buffered=s.meta,
                hypothetical=kind.startswith('pre_'),
                move_f=_r(s.move),earliest_movement=_r(s.wait),opportunity=opportunity,
                strength='hypothesis' if kind.startswith('pre_') else 'conditional' if kind=='open' else 'observed',
                flags=sorted(s.flags),plans=plans,best=best,advisory=True,validated=False,
                reason=reason,
                **s.audit)
