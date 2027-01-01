"""Read-only F27 mirror timing proposals. No actor, rewards or key I/O.

There are three clocks: the first movement, the stop intent and the
effective attack press. Plans expire on the next observation. An observed
roll supersedes a buffered hypothesis, even if the new result is unknown.
"""
import math
from . import light_routes25 as light, running_routes25 as heavy
from .spatial_precision import RUN_H, LIGHT, ROLL, IDLE, RUN, pos


def eligible(row):
    return (light._ready(row) and not row.get('gap') and
            not row.get('maintenance') and row.get('mode','combat')=='combat' and
            all(row.get(side,{}).get('valid',True) and
                row[side].get('id') is not None and row[side].get('hp',0)>0 and
                row[side].get('f') is not None and math.isfinite(row[side]['f']) and
                row[side]['f']>=0 and all(math.isfinite(row[side].get(k,math.nan))
                                          for k in ('x','z','fx','fz'))
                for side in ('me','foe')) and row['me'].get('lock') is True)


def alternatives(obs, i, *, routes=None, reaction_ms=150., roll_id=27111,
                 direction_wait=0., include_open=True):
    """Enumerate conditional branches. Caller supplies measured direction wait.

    Only hypotheses before an actual reply. Do not conflate an unobserved
    response with a missed opportunity. This wider query is for analysis.
    """
    if not 0<=i<len(obs) or not eligible(obs[i]):
        return {}
    o=obs[:i+1]
    foe=o[-1]['foe']['id']
    result={}
    def add(attack,kind):
        if attack==LIGHT:
            q=light.query(o,i,kind,reaction_ms=reaction_ms,roll_id=roll_id,
                          routes=routes if kind!='open' else None,direction_wait=direction_wait)
        else:
            q=heavy.query(o,i,kind,reaction_ms=reaction_ms)
        if q:
            result[('light.' if attack==LIGHT else 'running_heavy.')+kind]=q
    if foe in ROLL:
        add(LIGHT,'roll')
        if foe==27111:
            add(RUN_H,'roll')
        return result
    if foe in (LIGHT,RUN_H):
        add(LIGHT,'punish')
    if foe in light.HURT or foe in light._guide().ph.a:
        add(LIGHT,'pre_roll')
        add(LIGHT,'pre_punish')
        if roll_id==27111:
            add(RUN_H,'pre_roll')
    if include_open and foe not in (LIGHT,RUN_H):
        add(LIGHT,'open')
        add(RUN_H,'open')
    return result


def _rank(p):
    return (min(2.5,p['overlap'])*.24+min(.55,p['margin'])+
            (min(.42,p['clearance']) if p.get('clearance') is not None else 0)
            -.025*p['request'])


def proposal(obs,i):
    """Narrow, preregistrable *lab* selector. No target ID from the script.

    Return the proposal before its outcome. A candidate is never a policy
    action or a new permission. Other states retain ordinary policy control.
    """
    empty=dict(advisory=True,validated=False,best=None,route=None,
               kind='abstain',reason='ineligible')
    if not 0<=i<len(obs) or not eligible(obs[i]):
        return empty
    o=obs[:i+1]
    row=o[-1]
    a,b=row['me'],row['foe']
    en=b['id']
    d=abs(pos(b)-pos(a))
    seen=dict(empty,source_h=row['h'],observed=en,observed_f=b['f'],d=round(d,5),
              reason='unsupported')
    keys=set(row.get('held',()))
    if en not in (LIGHT,RUN_H,*ROLL) or b['f']>1.01:
        return seen
    if a['id']==RUN and keys=={'w','space'} and en==27111:
        if not (2.10<=d<=2.90 and b['f']<=.51):
            return dict(seen,reason='sprint_catch_outside_calibration')
        route='heavy'
    elif a['id']==RUN and keys=={'s','space'} and en==LIGHT:
        route='release_s'
    elif a['id']==IDLE and keys=={'space'} and en==RUN_H:
        route='back'
    elif a['id']==IDLE and not keys and en in (LIGHT,RUN_H,27110):
        route='hold'
    elif a['id']==IDLE and not keys and en==27111:
        route='step'
    elif a['id']==IDLE and keys=={'space'} and en==LIGHT and d>5.:
        route='forward'
    else:
        return seen
    kind='roll' if en in ROLL else 'punish'
    seen.update(route=route,kind=kind,attack=RUN_H if route=='heavy' else LIGHT)
    table=(heavy.query(o,i,kind) if route=='heavy' else
           light.query(o,i,kind,routes=(route,)))
    if not table:
        return dict(seen,reason='unknown')
    available=[]
    for p in table['plans']:
        when=p.get('release',p['request'])
        if (not p['across_lags'] or p['feasible'] is not True or
                abs(when-round(when))>.001 or p['margin']<.18 or p['overlap']<1.5 or
                (p.get('clearance') is not None and p['clearance']<.18) or
                (route=='heavy' and when!=0) or
                (route in ('step','back','forward') and when<1)):
            continue
        available.append(dict(p,intent_f=round(when)))
    best=max(available,key=_rank,default=None)
    return dict(seen,reason='test_candidate' if best else 'insufficient_support',
                flags=table.get('flags',[]),choices=len(table['plans']),
                supported=len(available),best=best)
