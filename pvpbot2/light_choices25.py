"""Advisory first-light entry point for the F27 mirror.

Observed attacks/rolls and direct R1 queries use the frozen first-light guide.
The two hypothetical replies are constrained by the actual preceding hit.
No control, mask changes, rewards, future keys or opponent plans.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from .first_light_guide import FirstLightGuide, SHORT, _valid, _face, _range, _r
from .spatial_precision import LIGHT, RUN_H, ROLL_L, ROLL, pos, dot, unit, clamp, continuous, _val


HEAVY_HURT = (5204,5214,5224,5234)


def _source(obs, i):
    """Identify an observed hit, independent of whether our reset is committed."""
    if not 0 <= i < len(obs):
        return None
    row = obs[i]
    if row.get('gap') or row.get('mode') != 'combat' or row.get('enabled') is False:
        return None
    me, foe = row['me'], row['foe']
    a = me.get('id')
    if not (me.get('lock') is True and
            ((a in (LIGHT, ROLL_L) and foe.get('id') in SHORT)
             or (a == RUN_H and foe.get('id') in HEAVY_HURT))):
        return None
    if any(not u.get('valid') or not (u.get('hp') or 0)>0 for u in (me,foe)):
        return None
    n = i
    while n and n > i-32 and obs[n-1]['foe']['id']==foe['id']:
        n -= 1
    if not n or obs[n-1]['foe']['id']==foe['id']:
        return None
    for j in range(n, i+1):
        if not continuous(obs[j-1],obs[j]) or obs[j]['me']['id']!=a:
            return None
        for k in ('me','foe'):
            f = obs[j][k].get('f')
            if f is None or not math.isfinite(f) or f<0:
                return None
            prev = obs[j-1][k].get('f')
            if j>n and (prev is None or f+.1<prev):
                return None
    if not any(continuous(obs[j-1],obs[j]) and (obs[j-1]['foe'].get('hp') or 0)>0
               and (obs[j]['foe'].get('hp') or 0)>0 and obs[j-1]['foe']['hp']>obs[j]['foe']['hp']
               for j in range(max(1,n-1),min(i+1,n+3))):
        return None
    return a,n


class LightChoices25(FirstLightGuide):
    """A committed fastest guard reset cannot also select the walking branch."""

    def __init__(self):
        super().__init__()
        self.parent_digest = self.digest
        self.digest = hashlib.sha256(self.parent_digest.encode()+Path(__file__).read_bytes()).hexdigest()

    def followup(self, obs, i, reply, *, guard_walk=False):
        hit = _source(obs,i)
        if not hit or (reply=='roll' and hit[0]!=RUN_H):
            return None
        row = obs[i]
        if row.get('pending') or row.get('stop_light_commitment') or row.get('guard_reset_light'):
            return None
        if hit[0]==RUN_H:
            # Four directional reactions share the same measured family in
            # the frozen calibration. Do not recode observed animation ids.
            if not _valid(obs,i) or reply not in ('roll','r1'):
                return None
            f=row['foe']['f']
            family=self.cfg['after_hit'][f'{RUN_H}-{reply}']
            stat=family['push_left'].get(str(int(f+.001)))
            if not stat or f>=family['onset'][1]:
                return None
            delay=[max(0.,u-f) for u in family['onset']]
            gate=max(0.,self.ph.c['release'][str(RUN_H)]-row['me']['f'])
            z=dict(source=RUN_H,reply=reply,delay=delay,push=stat['q'],
                   release=gate,advantage=_r(delay[1]-gate),support=stat['n'],
                   hurt=row['foe']['id'],unverified=True)
        else:
            z=super().followup(obs,i,reply)
            if not z:
                return None
        if reply=='roll':
            # Do not substitute the earliest guard-reset gate for free walking.
            gate = self.ph.legacy.gates(RUN_H,row['me']['f'])['block' if guard_walk else 'move']
            if gate is None:
                return None
            z.update(release=gate, advantage=_r(z['delay'][1]-gate),
                     movement='guard_then_walk' if guard_walk else 'walk',
                     unverified=True)
        return z

    def scan(self, obs, i, *, buffered=None, roll_id=27111, offset=0.,
             routes=None, only_now=False, guard_walk=False):
        """Only observed rolls use normal direct scan after an ordinary R1.

        guard_walk is a laboratory hypothesis: early recovery into walking
        without the fastest reset chain. It never interrupts a commitment.
        """
        if buffered is None:
            kw={} if routes is None else dict(routes=routes)
            return super().scan(obs,i,only_now=only_now,**kw)
        if buffered=='r1':
            keep = tuple(u for u in ('back','release_s') if routes is None or u in routes)
            if not keep:
                return None
            return super().scan(obs,i,buffered='r1',routes=keep,only_now=only_now)
        if buffered!='roll' or (routes is not None and 'step' not in routes):
            return None
        z=self.followup(obs,i,'roll',guard_walk=guard_walk)
        if not z:
            return None
        if roll_id not in ROLL or not math.isfinite(offset) or abs(offset)>math.pi/4:
            raise ValueError('invalid roll hypothesis')
        return self._walk(obs,i,z,roll_id,offset,only_now)

    def choices(self, obs, i, *, roll_id=27111, offset=0., guard_walk=False):
        hit = _source(obs,i)
        base = dict(retreat=None, walk_catch=None, guard_reset=None)
        if not hit:
            return base
        source,_ = hit
        row = obs[i]
        base['guard_reset'] = dict(source=source, existing_option=True,
                                   committed=bool(row.get('commit')),
                                   context_only=True, follow=LIGHT)
        if not row.get('commit'):
            base['retreat']=self.scan(obs,i,buffered='r1')
            if source==RUN_H:
                base['walk_catch']=self.scan(obs,i,buffered='roll',roll_id=roll_id,
                                            offset=offset,guard_walk=guard_walk)
        return base

    def _walk(self,obs,i,z,roll_id,offset,only_now):
        """Frame geometry after a RUN_H hit. q is a future R1 request."""
        row=obs[i]
        me,foe=row['me'],row['foe']
        _,first=_source(obs,i)
        x,y=pos(me),pos(foe)
        axis=unit(y-x)
        delay,lock=z['delay'][1],z['release']
        b=self.ph.room(row)
        flags={'buffer_hypothesis','verify_step_animation'}
        if b is None:
            flags.add('unknown_wall')
        if z['movement']=='guard_then_walk':
            flags.add('requires_guard_without_fast_reset')
        if 'space' in row.get('held',()):
            flags.add('must_release_sprint')
        delta=y-pos(obs[first]['foe'])
        pushed=(unit(delta) if abs(delta)>.05 else axis)*z['push'][1]
        if dot(unit(pushed),axis)<.85 or dot(_face(me),axis)<.94:
            flags.add('turn_or_lateral_push')
        raw=y+pushed
        y=clamp(raw,b)
        if abs(y-raw)>.02:
            flags.add('wall')
        advance=self.ph.a[RUN_H]['advance']
        raw=x+_face(me)*(_val(advance,me['f']+lock)-_val(advance,me['f']))
        x=clamp(raw,b)
        axis=unit(y-x)
        if not axis or abs(x-raw)>.02:
            flags.add('body_or_wall')
        if not axis:
            return None
        heading=-axis*(1,-1,1j,-1j)[roll_id-27110]*complex(math.cos(offset),math.sin(offset))
        roll=self.ph.roll.curves['foe',roll_id]
        def target(t):
            raw=y+heading*_val(roll,t-delay)
            dest=clamp(raw,b)
            if abs(dest-raw)>.02:
                flags.add('wall')
            return dest
        if roll_id==27110 and abs(y-x)<4.5:
            flags.add('possible_crossing')
        # Same short-step calibration as first_light_guide. Never extend
        # forward through an opponent still in hitstun.
        def step(t):
            u=max(0.,t-lock)
            return _val([0.,.012,.038,.085,.15,.235,.342,.46,.58,.70,.82],u)+.12*max(0.,u-10.)
        cap=max(0.,abs(y-x)-.85)
        approach=min(step(delay),cap)
        if step(delay)>cap:
            flags.add('body_contact')
        def walk(t):
            if t<=delay:
                return min(step(t),cap)
            return approach+step(t)-step(delay)
        def projected(t):
            raw=x+axis*walk(t)
            dest=clamp(raw,b)
            if abs(raw-dest)>.02:
                flags.add('wall')
            return dest
        advance=self.ph.curve(LIGHT,.1,'me')
        plans=[]
        for q in (() if only_now else _range(lock+.5,delay+5.5)):
            start=q+1.5
            if start+17<=delay+16.5:
                continue
            launch=projected(start)
            aim=unit(target(start+7)-launch) or axis
            warn=[]
            if dot(aim,axis)<.95:
                warn.append('turn')
            if abs(launch-target(start))<.72:
                warn.append('body_contact')
            if q<delay:
                warn.append('pre_read')
            samples=[]
            for k in range(13,17):
                lo=max(start+k,delay+16.5)
                hi=min(start+k+1,delay+20.)
                while lo+.001<hi:
                    dt=min(.5,hi-lo)
                    at=clamp(launch+aim*_val(advance,lo-start),b)
                    margin=self.ph.margin(LIGHT,k,target(lo)-at,aim)
                    samples.append((margin,lo-delay,dt))
                    lo+=dt
            if not samples:
                continue
            m=max(v[0] for v in samples)
            good=[v for v in samples if v[0]>=0.]
            if m<.18:
                warn.append('thin_margin')
            if z['advantage']<=0:
                warn.append('no_early_movement')
            plans.append(dict(route='step',style='walk_through',request=_r(q),
                              light_command=_r(q),request_phase=_r(q-delay),
                              start=_r(start),start_phase=_r(start-delay),
                              moved=_r(dot(launch-x,axis)),launch_distance=_r(abs(target(start)-launch)),
                              clearance=None,margin=_r(m),overlap=_r(sum(v[2] for v in good)),
                              contact_phase=[_r(v[1]) for v in good],flags=warn,
                              feasible=bool(good)))
        return dict(attack=LIGHT,target=roll_id,buffered=z,earliest_movement=_r(lock),
                    opportunity=[_r(delay+16.5),_r(delay+20.)],
                    predicted_roll_gap=_r(abs(y-projected(delay))),prewalk_m=_r(approach),
                    flags=sorted(flags),plans=plans,advisory=True)
