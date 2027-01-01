"""Development-only V2229. Local reach and a fitted risk adapter over frozen B."""
from hashlib import sha256
from math import exp, hypot, isfinite
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from . import profile2228c as prev
from .profile2228b import T, DRAW, RUN, RUN_L, RUN_H, LIGHT, ROLL_L, _consistent
from .profile2228 import BACKBONE
from .defense2227 import _approach
from .space_table import _light, _val
from .reach2227 import _fallback, _target, _MOBILE, _roll_projection

WEIGHTS=Path(__file__).resolve().parents[1]/'runs/verified/release2229/v2229/adapter/observed.json'
FEATURES=('bias','gap','radial_out','side','approach','turn','heavy','run_light',
          'ordinary','roll_r1','reset','chain','wind','roll','hurt','remaining',
          'chase','late_roll','heavy_lateral','heavy_angle','opening')
def features(s,move,reset=False):
    # The empirical head may discount a poorly aligned running heavy.
    # The geometric rule below never forbids an attack for its turn speed.
    out=max(0.,-s.enemy_speed)
    wind=s.enemy in T.a and s.enemy_f<T.a[s.enemy]['active'][0]
    turn=max(0.,min(1.,1.-s.our_cos))
    return (1.,min(2.,s.distance/3),min(1.,out/.17),min(1.,s.enemy_side/.18),
            min(1.,max(0.,s.enemy_speed/.16)),turn,move==RUN_H,move==RUN_L,
            move==LIGHT,move==ROLL_L,reset,LIGHT<move<=LIGHT+50,wind,s.enemy in T.rolls,
            5000<=s.enemy<5500,min(s.enemy_f/25,1.),s.enemy==RUN,
            s.enemy in T.rolls and s.enemy_f>=11.,(move==RUN_H)*min(s.enemy_side/.2,1.),
            (move==RUN_H)*turn,min(1.,max(0.,-s.enemy_speed-s.our_speed)/.12))

def _risk(w,s,m):
    v=sum(a*b for a,b in zip(w,features(s,m)))
    return 1./(1.+exp(-max(-25.,min(v,25.))))

def _strike(move):
    # Reach includes the attacking stride, never add the current sprint again.
    a=T.a[move]
    line=a.get('advance_forward',a['advance'])
    return tuple((k,line[k]+a['reach'][k]) for k in range(*a['active']))

STRIKES={m:_strike(m) for m in (*range(LIGHT,LIGHT+51,10),ROLL_L,RUN_L,RUN_H)}
STRIKES[DRAW]=((28,3.95),)
def motion(s,r,sig):
    # Recover both absolute radial speeds. Gap alone can remain constant
    # throughout a chase even as the opponent is moving at full sprint.
    samples=[]
    for i in (1,2,3):
        def c(key):return float(r[sig.cols[key]-i*sig.width])
        if not (c('sample_present')==c('velocity_valid')==c('position_valid')==
                c('enemy_valid')==c('motion_feedback_valid')==c('facing_valid')==1.):break
        if not 0.<c('age_fraction')*sig.clock.history_secs<.155:break
        d=c('distance_over_20')
        if d<=.005:break
        u=c('self_toward_enemy_speed_over_5')/6.
        v=-.5*(c('relative_forward_speed_over_15')*c('self_toward_enemy')
               +c('relative_right_speed_over_15')*c('right_over_20')/d)-u
        samples.append(v)
    mean=sum(samples)/len(samples) if samples else 0.
    # A short forward shuffle is not permission to stab into empty space.
    go=min(s.enemy_speed,mean) if len(samples)>=2 else 0.
    credit=min(go*.55,.09) if go>.065 else 0.
    out=min(.215,max(0.,-s.enemy_speed,-.85*mean))
    return out,credit

def margin(s,m,motion,stop=False):
    """Best projected clearance over all blade ticks. Positive = in reach."""
    out,credit=motion
    if (m==ROLL_L and s.us in (27112,27113) and s.enemy in T.a
            and s.our_speed<-.06 and 0.<T.a[s.enemy]['active'][0]-s.enemy_f<=STRIKES[ROLL_L][0][0]):
        # During a sliding side-roll exit, a simultaneous hit did not
        # stop our animation, yet a nominal 0.73 m blade overlap missed.
        # Require reach without lending the attacker the foe's future stride.
        projected=s.distance-3.*s.our_speed
        if projected+.75>max(blade for k,blade in STRIKES[ROLL_L]):
            return -1.
    if (m==DRAW and s.enemy in _MOBILE and s.distance>2. and not credit):
        # Long spear startup: a lateral step briefly settling does not mean
        # the target has committed to standing still. Do not count the bolt.
        return -1.
    lag=2.
    if stop:lag=6.46 if s.us==RUN else 4.
    if s.us in T.rolls:lag=max(lag,T.gates(s.us,s.our_f)['attack'] or 0.)
    lead=0.
    if s.us in T.rolls or s.us in T.a:lead=min(.25,T._me(s,lag))
    elif m==LIGHT:lead=min(.09,max(-.22,s.our_speed))
    static=s.distance-lead
    gap=-100.
    # Real windows are compared at the same k, including the final extension.
    roll=s.enemy in T.rolls
    attack=s.enemy in T.a
    until=_target(s,None)[1] if attack else 0.
    for k,blade in STRIKES[m]:
        t=lag+k
        if roll:
            shift=_roll_projection(s.enemy,s.enemy_f,s.enemy_cos,s.enemy_speed,s.enemy_side,t,other=True)
            # A rolling player can resume withdrawing before a late blade.
            after=max(0.,s.enemy_f+t-21.)
            drift=min(.115,out)*after
            sweep=0.
            escaping=(s.enemy in (27112,27113) and 3.<=s.enemy_f<12.
                      and s.enemy_speed<-.01 and s.enemy_side>.065)
            if escaping:
                # A lateral roll carries the target off the current radius.
                # Compare the full endpoint with the blade at the same tick.
                path=T.rolls[s.enemy]
                curve=path.get('travel_other',path['travel'])
                arc=max(0.,_val(curve,s.enemy_f+t)-_val(curve,s.enemy_f))
                sweep=arc*s.enemy_side/hypot(s.enemy_speed,s.enemy_side)
            if s.enemy_f<=13 and s.distance<1.5 and not escaping:
                # Sideways rolls at body contact. Keep the measured tail
                # window instead of extrapolating roll speed into a sprint.
                drift=min(.10,drift)
                if s.enemy in (27112,27113):
                    shift=max(shift,-.9)
                if s.enemy==27110 and s.enemy_f<4.:
                    # Velocity in the first few ticks may still be the
                    # preceding retreat. Use the locked forward roll axis.
                    shift=max(shift,0.) if s.enemy_cos>.85 else shift
            distance=hypot(static-shift,sweep)+drift
            reserve=.12 if after<=2 else .24
            if escaping:
                # Half a sampling interval for the observed lateral motion.
                reserve+=T.rolls[s.enemy]['uncertainty']+.5*min(.21,s.enemy_side)
            if s.enemy==27110 and s.enemy_f<4. and s.distance<=1.4 and LIGHT<m<=LIGHT+50:
                # At contact the last measured R1-chain hit was outside
                # the pooled roll forecast. Keep the existing envelope.
                if s.enemy_speed>-.09:
                    reserve=-min(.23,T.rolls[s.enemy]['uncertainty'])
                elif s.enemy_cos<0.:
                    reserve+=T.rolls[s.enemy]['uncertainty']
        elif attack:
            if s.enemy_f<3.:
                line=T.a[s.enemy]['advance']
                shift=max(0.,_val(line,s.enemy_f+min(t,until))-_val(line,s.enemy_f))
            else:shift=T._foe(s,min(t,until))[0]
            # The opponent's recovery may end well before we extend. Do not
            # rely on them remaining stationary until our last blade frame.
            free=T.gates(s.enemy,s.enemy_f).get('run')
            away=0.
            if free is not None and s.enemy_f>=T.a[s.enemy]['active'][1]:
                away=(.18 if 5000<=s.us<5500 else .16)*max(0.,t-free-1.)
                if m==DRAW:away=min(away,1.25)
            if s.distance<=1.60 and m==LIGHT:
                away=min(away,1.9)
            distance=static-shift+away
            reserve=.12
        elif 5000<=s.enemy<5500:
            # Knockback velocity is transient. After stun an escape can start.
            duration=44. if s.enemy==5304 else 11.
            away=max(0.,t-max(0.,duration-s.enemy_f))*.16
            if s.distance<=2.30:away=min(away,.78)
            if m==DRAW:away=min(away,.95)
            knockback=min(.35,out*3)
            # Early R1 follow-up after a confirmed rolling thrust. Short
            # hitstun still contains decaying knockback, not a free sprint.
            # Late guard-reset R1 must use its own timing and trajectory.
            if follow_thrust(s,m,stop):
                knockback=min(.12,max(0.,-s.enemy_speed)*1.5)
                away=min(away,.69+max(0.,s.enemy_f-6.5)*.1)
            distance=static+knockback+away
            reserve=.15
        else:
            side=min(.21,s.enemy_side)
            # An uncommitted runner can resume full pace after a short turn.
            # Project independent lateral travel as well as separation.
            retreat=max(out,.17 if s.enemy==RUN and not credit else 0.)
            if not credit and (s.enemy in (10020111,10022200) or
                  (s.enemy in _MOBILE and (out>.05 or (out>.015 and side>.05)))):
                # Back-walk can carry directly into a sprint by the time
                # the blade extends. Same-speed pursuit hides this in d/dt.
                retreat=max(retreat,.15)
            if s.enemy in _MOBILE and side>.06 and not credit:
                retreat=max(retreat,.05)
            distance=hypot(static+(retreat-credit)*t,side*t)
            reserve=.22
            if s.enemy in _MOBILE and not credit:
                reserve+=.12
                if m==LIGHT or m==DRAW:
                    # A target who is free to start walking back as the key
                    # goes down needs an exit reserve even at zero velocity.
                    reserve=max(reserve,blade-3.02-max(0.,distance-static))
            if m in (RUN_L,RUN_H) and not credit and s.enemy not in _MOBILE:
                reserve+=.40
            if m in (RUN_L,RUN_H) and not credit and s.enemy not in T.a:
                # Spending the entire end-of-lunge envelope assumes a
                # stationary opponent cannot move after we accelerate.
                reserve=max(reserve,blade-4.10-max(0.,distance-static))
            if 10202000<=s.enemy<10202200 and s.enemy_f<5. and m not in (RUN_H,RUN_L):
                # Airborne evasion is not horizontal reach.
                return -1.
        gap=max(gap,blade-distance-reserve)
    if (not stop and m==LIGHT and s.us==s.enemy==10000000 and
            min(s.our_f,s.enemy_f)>=7.99 and s.our_cos>.95 and
            max(abs(s.our_speed),abs(s.enemy_speed),s.enemy_side,s.our_side,motion[0])<.01):
        # A separate development hypothesis for two stationary players.
        # Retain 0.4m tip reserve, don't spend it during a turn or run.
        return max(gap,min(3.75,max(a for k,a in STRIKES[m])-.4)-s.distance)
    if (m==ROLL_L and s.us in T.rolls and s.our_speed<-.03 and
            s.enemy==DRAW+1 and 20.<=s.enemy_f<=26. and
            abs(s.enemy_speed)<.02 and s.enemy_side<=.025):
        # When both ends are still recovering, the first weapon tick can
        # trail a nominal full extension by one fraction of a sample.
        return min(gap,max(a for k,a in STRIKES[m])-.40-s.distance)
    return gap

def stalled_backroll(s,r,sig,m):
    # At a wall the roll clock can advance at full speed with little travel.
    # Do not infer a blocked path just from one zero-velocity sample.
    if not (s.enemy==27111 and 4.<=s.enemy_f<=6. and s.distance<=1.8 and
            s.us!=RUN and LIGHT<=m<=LIGHT+50 and not s.committed and
            hypot(s.enemy_speed,s.enemy_side)<.03 and s.our_cos>.80):return False
    c=sig.cols
    for i in (1,2):
        j=i*sig.width
        token=int(r[c[f'animation_history_{30-i}_enemy_animation_internal_id_token']])
        if not (r[c['sample_present']-j]==r[c['position_valid']-j]==1. and
                0<=token<len(sig.clock.ids) and sig.clock.ids[token]==27111 and
                0.<r[c['age_fraction']-j]*sig.clock.history_secs<.12 and
                abs(float(r[c['distance_over_20']-j])*20.-s.distance)<.12):return False
    return True

def bailing(s,m,v):
    # Actual current pace and radial/side displacement still have to fit.
    return all(hypot(s.distance+v[0]*(k+2),s.enemy_side*(k+2))+.18>blade
               for k,blade in STRIKES[m])

def first_contact(s,r,c,a,regular):
    """Only at an uncommitted sample. No pending releases, future inputs or remote state."""
    if (s.committed or not (.12<s.distance<7.) or not (0.<=s.enemy_f<=42.)
            or r[c['facing_valid']]!=1 or r[c['enemy_frame_phase_known']]!=1
            or abs(r[c['height_over_5']])>.024 or max(r[c['self_age_over_1']],r[c['enemy_age_over_1']])>.035
            or any(r[c[k]]for k in ('held_heavy','held_skill','self_charge_active','pending_roll',
                                     'pending_light','pending_heavy','self_roll_iframe_effect_present'))):
        return
    if (s.enemy==LIGHT and s.us==ROLL_L and 0<=s.enemy_f<T.a[LIGHT]['active'][0]
            and s.distance<=2.9 and s.enemy_side<.08):
        a[11]=1.
    if (s.enemy==ROLL_L and 0<=s.enemy_f<2. and s.enemy_cos>.95 and s.enemy_side<=.09
            and s.distance<=3.8 and s.our_speed>=-.015 and s.us in _MOBILE
            and prev.base.original.lost_hp(r,c)):
        a[10]=1.
        a[0:3]=1.
        a[11]=a[16]=a[17]=1.

    if s.enemy in (DRAW,DRAW+1):
        # Mirrored Spear. A fresh running poke arriving into its armour
        # leaves us committed at the first stab and its follow-up.
        if (s.enemy==DRAW+1 and s.enemy_f>=12.) or s.enemy_cos<.60:return
        if s.distance<4.7:
            a[0:3]=1.
            a[11]=a[16]=a[17]=1.
            if s.enemy_cos>.82 and s.distance<=4.15:a[10]=1.
        return
    if s.enemy not in T.a:return
    lo,hi=T.a[s.enemy]['active']
    # Near the turning point of a rolling poke, a new attack can already be
    # aimed at us although its first animation sample still faces away.
    if s.enemy==ROLL_L and 0.<=s.enemy_f<lo:
        if s.distance<=2.45:a[11]=1.
        if s.distance<=1.50 and s.enemy_side<.13:
            a[10]=1.
    if (s.enemy==LIGHT and 0.<=s.enemy_f<lo and s.distance<=4.20
          and s.enemy_cos>.20 and s.enemy_side<.13):
        # Long spear windup cannot safely rely on the early heading
        # of a tracking thrust. Never cancel a held or released cast.
        a[11]=1.
        if s.distance<=4. and s.enemy_cos>.25:
            # Early tracking thrust. Compare against the R1 and the
            # delayed stop attack at their respective startup frames.
            a[16]=1.
            if regular in STRIKES and lo-s.enemy_f<=STRIKES[regular][0][0]+1.:a[0]=1.
        if (s.distance<=4. and s.enemy_speed>=-.025 and
                (lo-s.enemy_f<=8. or (s.enemy_cos>.92 and lo-s.enemy_f<=10.5))):
            a[10]=1.
    roll_start=s.enemy==ROLL_L and 0.<=s.enemy_f<=4. and s.distance<=2.45
    if not 0.<=s.enemy_f<lo or (s.enemy_cos<.60 and not roll_start) or s.enemy not in STRIKES:return
    # Compare the visible attack to our own blade, not to an idle pose.
    line=T.a[s.enemy]['advance']
    front=_val(line,s.enemy_f)
    reach=max(blade-front for k,blade in STRIKES[s.enemy])
    dt=lo-s.enemy_f
    approach=min(.25,max(0.,s.our_speed)*min(3.,dt))
    contact=roll_start or s.distance+.10-approach<reach*max(.78,s.enemy_cos)
    if not contact:return
    # Even the first animation tick is a meaningful telegraph. An incoming
    # R1 #2 can be lethal but is not assumed to stagger full poise.
    if s.enemy_cos>.85 and s.enemy_side<=.16 and s.distance<=min(3.6,reach-.28):
        a[10]=1.
    low=(r[c['self_hp_valid']]==1 and 0.<r[c['self_hp_fraction']]*5000*r[c['self_max_hp_over_5000']]<=230.)
    opener=s.enemy in (LIGHT,LIGHT+50,RUN_L,RUN_H,ROLL_L)
    if opener or low:
        if dt<17.:a[11]=1.
        if dt<13.:a[16]=a[17]=1.
        for j,k in ((0,regular),(1,RUN_L),(2,RUN_H)):
            if k in STRIKES and dt<=STRIKES[k][0][0]+1.:
                a[j]=1.
    elif (s.us in T.rolls or s.us==ROLL_L) and dt<9.:
        # Low-poise is not observable. Use recent damage only as a soft
        # warning, never as proof that an otherwise valid trade is lost.
        if prev.base.original.lost_hp(r,c):a[12:16]*=.22
    if not opener and s.distance<2.25 and dt<11. and prev.base.original.lost_hp(r,c):
        a[15]*=.1

def follow_thrust(s,m,stop):
    return (not stop and s.us==ROLL_L and m==LIGHT+10 and s.enemy in (5000,5001,5002)
        and 15.5<=s.our_f<=18.5 and 3.<=s.enemy_f<=7.5 and s.our_cos>.88
        and -.075<=s.enemy_speed<=.04 and s.enemy_side<.04 and s.our_speed>=-.02)

def settled_turn(s,v):
    # Require a stationary/settling target with no prior outward trend.
    # The delayed stop thrust is still checked separately in margin().
    return (s.enemy in (10000000,10026020,10026030) and s.our_cos>=.72
       and s.distance<=3. and s.our_speed>=-.04 and s.enemy_side<=.03
       and v[0]<=.024 and abs(s.enemy_speed)<=.025)

def closing_run(s,r,sig):
    # Recover safe pressure only when a sustained closing trend precedes
    # the request. Ignore diagonal escape, sprint and backsteps.
    if (s.us!=RUN or s.enemy not in (10020110,10020112,10020113)
          or s.distance>4.2 or s.enemy_speed+s.our_speed<.06
          or s.enemy_speed<-.08 or s.enemy_side>.14 or s.our_speed<=.055):
        return False
    c=sig.cols
    for i in (2,3):
        j=i*sig.width
        dt=float(r[c['age_fraction']-j])*sig.clock.history_secs*30
        if not (.8<=dt<=5. and r[c['position_valid']-j]==r[c['sample_present']-j]==1.
           and float(r[c['distance_over_20']-j])*20.-s.distance>=.04*dt):return False
    return True

def turn_threat(s,r,c):
    if s.enemy!=LIGHT or s.distance>4.36 or not .47<=s.enemy_cos<=1.001:return False
    lo,hi=T.a[LIGHT]['active']
    if not (0.<lo-s.enemy_f<=9 and _consistent(s,r,c,lo,hi)):return False
    prev=_approach(r,c)
    if not prev:return False
    d,cos,f=prev
    df=s.enemy_f-f
    if not .25<=df<2.75 or d<s.distance-.025:return False
    # Require measured closing and tracking, not a hypothetical lock.
    # At the tip only the final blade tick reaches us. During our recovery
    # allow an observed turn to track until that tick rather than first contact.
    tip=(s.distance>4. and s.us in T.a and s.our_f>=T.a[s.us]['active'][1]
         and s.enemy_side<.05 and s.enemy_cos>=.57)
    ticks=min(9.,hi-1-s.enemy_f) if tip else min(4.*df,lo-s.enemy_f)
    return ((s.enemy_cos>=.92 or (s.enemy_cos-cos>.06 and
            s.enemy_cos+(s.enemy_cos-cos)*ticks/df>=.91))
            and s.distance<=4.13+min(.23,max(0.,(d-s.distance)/df)*3+
                (.12 if s.us in T.a and T.gates(s.us,s.our_f)['attack']==0. else 0.)))
def reset_reason(d,enemy,f):
    if d>2.70:return 'reset_too_far'
    if enemy in T.rolls and d>1.80:return 'reset_roll_away'
    if enemy==RUN and d>1.25:return 'reset_runner'
    if enemy in T.a and 0<=f<T.a[enemy]['active'][1]:return 'reset_incoming'
    if enemy in (DRAW,DRAW+1) and 0<=f<36.:return 'reset_skill'
    return ''

def _read(sig,obs,weights):
    prior,z=prev._read(sig,obs,weights)
    x=obs.detach().cpu().numpy()
    c=sig.cols
    rows=z.detach().cpu().numpy().copy()
    for i,q in enumerate(sig.clock.scenes(prior)):
        a=rows[i];r=x[i]
        if (a[6]<=0 or not all(r[c[k]]==1 for k in ('sample_present','position_valid',
            'self_valid','enemy_valid','self_locked','self_lock_observed','control_available',
            'control_state_observed'))):continue
        s=q[0][0] if q and q[0] else _fallback(sig,r)
        if not .1<s.distance:continue
        if reset_reason(s.distance,s.enemy,s.enemy_f):a[17]=1.
        if (not s.committed and q and q[0] and r[c['facing_valid']]==1
              and max(r[c['self_age_over_1']],r[c['enemy_age_over_1']])<.035):
            if abs(r[c['height_over_5']])<=.016 and s.our_speed>=-.01 and turn_threat(s,r,c):
                a[10]=1.
            # Verified jump-heavy cut against a rolling thrust's follow-up.
            # Retain roll timing and any already accepted input.
            if (s.enemy==27033230 and s.distance<=1.45 and s.enemy_cos>.90
                    and s.enemy_side<.10 and 8.<=s.enemy_f<15.
                    and _consistent(s,r,c,*T.a[s.enemy]['active'])):
                a[0:3]=1.
                a[10]=a[16]=a[17]=1.
                if not r[c['held_skill']] and not r[c['self_charge_active']]:a[11]=1.
        if r[c['held_skill']] or r[c['self_charge_active']]:continue
        v=motion(s,r,sig)
        regular=_light(s.us) if s.us!=RUN else LIGHT
        first_contact(s,r,c,a,regular)
        closing=closing_run(s,r,sig)
        if s.distance>1.50 and (not s.enemy or not r[c['enemy_frame_phase_known']]):
            # Position may outlive the enemy's sampled animation clock. Do
            # not open a marginal attack while the movement is unresolved.
            a[0:3]=a[11]=a[16]=a[17]=1.
            continue
        if s.enemy in _MOBILE and s.distance>1.80 and (s.us==RUN or s.us in (10022200,10026020,10026030)) and not settled_turn(s,v):
            # A direction release can turn an apparent running thrust into
            # an ordinary light with a delayed and much shorter blade window.
            a[16]=1.
            if s.us!=RUN:a[0]=1.
        stalled=(not a[0] and q and q[0] and abs(q[0][1])<=.08 and
                 stalled_backroll(s,r,sig,regular))
        if stalled and not a[19] and a[6]>=11 and T._our_gates(s.us,s.our_f)['attack']==0.:
            a[19]=prev.base.original.CATCH_LIGHT
        if (s.enemy==27110 and s.distance<=1.4 and s.enemy_f<4.
                and s.enemy_cos<-.85 and s.us in T.a and LIGHT<regular<=LIGHT+50
                and not s.committed and not a[19] and a[6]>=11 and q and q[0]
                and abs(q[0][1])<=.08 and T._valid(s) and T._known(s.us)):
            # Contact made even with the observed displacement uncertainty.
            gate=T._our_gates(s.us,s.our_f)['attack']
            if gate is not None and prev.base.original.margin(s,regular,max(T.lag,gate))>=-.30:
                a[19]=prev.base.original.CATCH_LIGHT
        # The attack can reach, but a roll facing away can carry its end
        # past the tip. Preserve nonzero support inside the measured error
        # band. Do not force a speculative catch here.
        if (s.us==LIGHT and regular==LIGHT+10 and s.distance<2.15 and 3.<=s.enemy_f<=8.
             and s.enemy_speed<-.03 and s.enemy_side<.075 and
             ((s.enemy==27110 and s.enemy_cos<-.75) or (s.enemy==27111 and s.enemy_cos>.8))):
            if s.enemy==27110 or margin(s,regular,v)<.14:
                a[19]=0.
                a[12]*=.25
        for col,scale,m in ((0,12,regular),(1,13,RUN_L),(2,14,RUN_H),(11,15,DRAW),(16,12,LIGHT)):
            if a[col]:continue
            if col==16 and regular==LIGHT and a[0]:
                a[col]=1.;continue
            if not (col==0 and stalled) and margin(s,m,v,stop=col==16)<0.:
                if closing and m in (RUN_H,RUN_L) and v[0]<=.08 and not bailing(s,m,v):
                    a[scale]*=.6
                else:
                    a[col]=1.
                    continue
            if col!=16 and not a[19]:
                prob=_risk(sig.miss_fit,s,m)
                if prob>.48:a[scale]*=max(.05,1.-(prob-.48)*2.3)
    return prior,torch.as_tensor(rows,device=z.device,dtype=z.dtype)

class Guard(prev.base.Guard):
    def observe(self,row,control_available):
        super().observe(row,control_available)
        if not (self.active and control_available and self.prefix_due() and
                self.manager.backend.policy_version==2227 and not row.get('external_gap')):return
        reason=guard_brake(row)
        if reason:
            self.abort(reason,release=False)
            self.manager.backend.emit('reset_safety_brake',version='v29',reason=reason,source_sequence=row['sequence'])

def guard_brake(row):
    a,b=row['slots'][:2]
    if not (a.get('valid') and b.get('valid') and a.get('locked') and
        a.get('lock_target_handle') is not None and a.get('lock_target_handle')==b.get('local_id')):
        return 'reset_unverified_target'
    gap=hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z'])
    return reset_reason(gap,b.get('animation_internal_id'),(b.get('animation_elapsed_seconds') or 0.)*30.)

def equip(policy):
    d=json.loads(WEIGHTS.read_bytes())
    if (d['parent']!=prev.base.signature() or d['checkpoint']!=BACKBONE or
        d['features']!=list(FEATURES) or len(d['weights'])!=len(FEATURES)
        or not all(isfinite(v) for v in d['weights'])):raise ValueError('V2229 head mismatch')
    prev.equip(policy)
    policy.release_read.miss_fit=tuple(d['weights'])
    policy.release_read.read=MethodType(_read,policy.release_read)
    return policy

def unsafe_roll_exit(row):
    """No fresh rolling R1 into visible mirror R1#2/3 with depleted poise.

    Use the same local sample as the environment. No opponent packet, future
    HP event, hidden policy input, or post-sampling edit is involved.
    """
    if not row or row.get('external_gap'):return False
    slots=row.get('slots') or ()
    if len(slots)<2:return False
    a,b=slots[:2]
    if (a.get('animation_internal_id') not in T.rolls or b.get('animation_internal_id') not in (LIGHT+10,LIGHT+20)
        or not a.get('locked') or not a.get('lock_target_observed')
        or a.get('lock_target_handle') is None or a['lock_target_handle']!=b.get('local_id')
        or not a.get('roll_iframe_effect_observed') or a.get('roll_iframe_effect_present') is not False
        or a.get('endure_effect_present') is not False or a.get('max_stamina')!=155
        or a.get('max_hp')!=2612):return False
    try:
        for v in (a,b):
            if not (v['valid'] and v['animation_clock_observed'] and v['animation_speed']==1.
                    and v['hp']>0 and 0.<=row['read_ended']-v['sample_ended']<.025):return False
        # A raised strip along this arena edge differs from the floor by
        # 0.347 m. Both actors are grounded here and the thrust connected.
        dh=abs(a['position_y']-b['position_y'])
        edge=(.32<=dh<=.37 and all(-2.59<=slot['position_y']<=-2.19 for slot in (a,b))
              and any(9.<=max(abs(slot['position_x']),abs(slot['position_z']))<10. for slot in (a,b)))
        if not (0.<=a['current_poise']<70.2 and 17.<=30*a['animation_elapsed_seconds']<=24.
                and (dh<.08 or edge)):return False
        dt=T.a[b['animation_internal_id']]['active'][0]-30*b['animation_elapsed_seconds']
        d=hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z'])
        return bool(.1<d<3.35 and 0.<dt<STRIKES[ROLL_L][0][0]+2.)
    except (TypeError,ValueError,KeyError):return False

def _combat_mask(self,legacy):
    result=type(self).mask(self,legacy)
    if result[12] and result[14] and unsafe_roll_exit(self.row):
        result[14]=False
    return result

def attach(backend):
    prev.attach(backend)
    m=backend.full_tactic_manager
    m.mask=MethodType(_combat_mask,m)
    m.guard_reset_option=Guard(m,version=m.guard_reset_option.version)

def signature():
    return sha256(bytes.fromhex(prev.signature())+Path(__file__).read_bytes()+WEIGHTS.read_bytes()).hexdigest()
