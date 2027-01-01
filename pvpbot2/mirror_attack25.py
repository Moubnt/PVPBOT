"""Conditional attack features for the F27 mirror, never an action selector.

The archived 8822-D input has no absolute arena position or omniscient keys.
Project only local, aligned, uncommitted states. Wall corrections stay in
the offline guides. Neither a lab command nor a future hit is an input.
"""
from pathlib import Path
import hashlib
from .light_choices25 import LightChoices25
from .running_heavy_guide import RunningHeavyGuide, BACK
from .spatial_precision import FREE, RUN, IDLE, LIGHT, RUN_H, ROLL


def _clip(m):
    return min(1.,max(0.,m))


class MirrorAttack25:
    feature_names=('r1_punish','r1_exit','r1_away','r1_edge','r1_roll',
                   'r2_pursuit','r2_away','r2_edge','r2_exit','rear_roll25')

    def __init__(self):
        self.light=LightChoices25()
        self.heavy=RunningHeavyGuide(self.light.ph)
        self.digest=hashlib.sha256((self.light.digest+self.heavy.digest).encode()+
            Path(__file__).read_bytes()+Path(__file__).with_name('light_choices25.py').read_bytes()).hexdigest()

    @staticmethod
    def _prefix(scene):
        # Distances and velocities in the actor's current radial frame.
        # A synthetic earlier point carries the *already measured* radial
        # velocities through the same physical query as raw observation logs.
        result=[]
        for dt in (-1,0):
            def body(k,f,x,sign):
                return dict(id=k,f=max(0.,f+dt),x=x,z=0.,fx=sign,fz=0.,y=None,
                            valid=True,actor=sign,lock=True)
            v=body(scene.us,scene.our_f,dt*scene.our_speed,1)
            u=body(scene.enemy,scene.enemy_f,scene.distance-dt*scene.enemy_speed,-1)
            held=(['space','w'] if scene.us==RUN and scene.our_speed>.03 else
                  ['space','s'] if scene.us==RUN and scene.our_speed<-.03 else
                  ['s'] if scene.us==10020111 else ['w'] if scene.us==10020110 else [])
            result.append(dict(me=v,foe=u,mode='combat',held=held,h=dt+1,t=dt/30,gap=False))
        return result

    def features(self,s):
        f=[0.]*len(self.feature_names)
        if (s.us not in FREE or s.our_cos<.71 or s.our_side>.125 or s.enemy_side>.14
                or s.distance<1. or s.distance>8. or abs(s.our_speed)>.27
                or s.enemy not in (*FREE,LIGHT,RUN_H,*ROLL)):
            return f
        # A running heavy is an alternative only while visibly advancing.
        rush=s.us==RUN and s.our_speed>.055 and s.our_cos>.80
        o=self._prefix(s)
        if s.enemy in (LIGHT,RUN_H):
            if s.enemy_f>17 or (s.enemy_f>3. and s.enemy_cos<.95):
                return f
            q=self.light.scan(o,1,only_now=True,routes=('hold',))
            if not q or not q['plans']:
                return f
            p=q['plans'][0]
            # Clearance to enemy and reach of our blade remain independent.
            if p['feasible'] and p['clearance'] is not None:
                f[0]=_clip((p['clearance']-.06)/.4)*_clip((p['margin']-.04)/.38)*_clip(p['overlap']/1.25)
            if p['margin']<-.25 and s.distance>3.9:
                f[1]=_clip((-p['margin']-.25)/.65)
        elif s.enemy in ROLL:
            # Only near-axial rolls have a usable heading in the encoded input.
            if s.enemy_f>6. or s.enemy not in (27110,BACK) or s.enemy_cos<.91:
                return f
            q=self.light.scan(o,1,only_now=True,routes=('hold',))
            if q and q['plans'] and s.us!=RUN:
                p=q['plans'][0]
                if p['feasible'] and 'turn' not in p['flags']:
                    f[4]=_clip(p['overlap']/1.75)*_clip((p['margin']+.02)/.42)
            if rush and s.enemy==BACK and s.enemy_f<2.5:
                c=self.heavy.catch(o,1)
                if c and c['plans']:
                    r=c['plans'][0]
                    if r['feasible'] and 'body_contact' not in r['nominal']['flags']:
                        f[9]=_clip(r['nominal']['overlap']/1.5)*_clip((r['nominal']['margin']+.02)/.38)
        else:
            if s.distance<2.3 or s.enemy_speed>.05 or abs(s.enemy_speed)>.24:
                return f
            # Negative offsets require evidence of a retreat or obvious
            # shortfall. Avoid penalising all pressure in neutral.
            away=_clip((-s.enemy_speed-.025)/.09)
            a=self.light.opener(o,1,motion='stay')
            r=self.light.opener(o,1,reaction_ms=150)
            if a and r:
                f[1]=_clip((-a['margin']-.14)/.7)
                f[2]=away*_clip((-r['margin']-.16)/.60)*(1.-f[1])
                f[3]=_clip((r['margin']-.22)/.38)*_clip((s.distance-2.4)/.6)
            if rush:
                h=self.heavy.opener(o,1,reaction_ms=150.)
                if h and h['out_of_range'] is not None:
                    f[8]=_clip((s.distance-6.68)/.7)
                    f[6]=away*_clip((-h['margin']-.23)/.62)*(1.-f[8])
                    if s.distance>=3. and s.our_side<.085:
                        reach=_clip((h['margin']-.18)/.4)
                        f[5]=reach*away
                        f[7]=reach*(1.-away)
        return f
