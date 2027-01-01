"""Advisory F27 running R2 routes from a single, observed decision prefix.

All times are relative 30 Hz frames and all distances are metres. Only a
currently observed, legal forward sprint permits a request now. A later
request is a planning hypothesis: refresh the observation and the actual
action mask on that tick. No input, roll rule or policy distribution lives
here. See runs/analysis/extend25/heavy for calibration and limitations.
"""
from __future__ import annotations

from functools import lru_cache
import math

from .first_light_guide import _valid, _face, _movement, _r
from .light_choices25 import LightChoices25, HEAVY_HURT, SHORT
from .light_prebuffer25 import HEAVY_BACKROLL
from .running_heavy_bounds25 import HeavyBounds25
from .running_heavy_guide import LAGS, BACK, _ready
from .spatial_precision import (
    FREE, RUN, IDLE, RUN_H, LIGHT, ROLL_L, ROLL, _val,
    clamp, pos, dot, unit, continuous,
)


# W+Space together from idle. 61 prior straight locked trials in the library,
# first visible RUN at t=14 (51) or 15 (10). Forward body displacement is
# distinct from the remote retreat curve in PhysicalTable.
COLD = (0., .0654, .1963, .3273, .4584, .5894, .7205, .8515, .9826,
        1.1136, 1.2447, 1.3757, 1.5067, 1.6376, 1.7688, 1.9066,
        2.0561, 2.2191, 2.3955, 2.584, 2.7734)
ROUTE = 'run_forward'
HURT = (*HEAVY_HURT, *SHORT)
KNOWN = (LIGHT, ROLL_L, RUN_H)


@lru_cache(maxsize=1)
def _tables():
    light = LightChoices25()
    return light, HeavyBounds25(light.ph)


def _sprint_history(obs, i):
    """Return a lower bound and whether the beginning of this hold is known."""
    n = 0
    for j in range(i, max(-1, i-17), -1):
        if j < i and not continuous(obs[j], obs[j+1]):
            break
        if 'space' not in obs[j].get('held', ()):
            return n, True
        n += 1
    return n, n >= 15


def _start(obs, i, ph):
    row = obs[i]
    me = row['me']
    a, f = me['id'], me['f']
    keys = set(row.get('held', ()))
    if (a not in FREE and a not in (*KNOWN, *HURT, *ROLL)) or keys & {'guard','light','heavy'}:
        return None
    move = ph.legacy.gates(a, f)['move']
    if move is None:
        return None
    if a == RUN and not _ready(row):
        return None
    flags = set()
    held, exact = _sprint_history(obs, i)
    if (a==RUN and keys & {'a','d'}):
        # A real diagonal W sprint can issue R2. Directional calibration
        # is less certain and the locked straight-line fit is diagnostic.
        flags.add('turn')
    elif keys & {'s','a','d'} or a in (10020111,10020112,10020113):
        # A reversal has a distinct startup and cannot use a straight sprint fit.
        return None
    mask = row.get('mask')
    if a == RUN and mask is not None and (len(mask) < 16 or not mask[15]):
        return None
    if row.get('missed') or (me.get('stam') is not None and me['stam']<0):
        return None
    if a == RUN:
        # The already running case is an observed action, not a forecast.
        return move, 0, 0, 'running', flags
    if not exact:
        flags.add('unknown_sprint_age')
    if a not in FREE:
        flags.add('move_cancel_projection')
    if a in HURT or a in ROLL:
        flags.add('recovery_displacement_uncertain')
    # The move gate is only the beginning of motion. Preloading sprint may
    # overlap recovery, but never gives a running attack during the recovery.
    # Require a subsequent observed input opportunity even if already held.
    first = max(1, math.ceil(move), 14-held)
    last = max(2, math.ceil(move+1.), 15-held)
    if not exact:
        first = max(1, math.ceil(move))
    mode = ('cold' if a == IDLE and not held else
            'preloaded' if held+move >= 14 else 'accelerating')
    flags.add('confirm_run_before_request')
    return move, first, last, mode, flags


def _motion(obs, i, ph, start, axis):
    """Return our estimated body position *before* pressing R2."""
    row = obs[i]
    me = row['me']
    a, f = me['id'], me['f']
    move, ready, _, mode, flags = start
    x = pos(me)
    box = ph.room(row)
    if box is None:
        flags.add('unknown_wall')
    if dot(_face(me), axis) < .94:
        flags.add('turn')
    if dot(_movement(obs,i,'me'), axis) < -.02:
        flags.add('reversal')
    residual = ph.a[a]['advance'] if a in ph.a else (0.,)
    run = ph.c['run']
    roll = ph.roll.track(obs, i, 'me') if a in ROLL else None

    def at(t):
        v = min(t, move)
        body = x + _face(me)*(_val(residual, f+v)-_val(residual, f))
        if roll is not None:
            p = roll.at(min(21., f+v))
            body = complex(p['x'], p['z'])
        u = max(0., t-move)
        if mode == 'running':
            travel = u*run
        elif mode == 'cold':
            travel = _val(COLD, u)+max(0., u-20)*run
        elif mode == 'preloaded':
            travel = max(0., u-.5)*run
        else:
            # Forward walk while sprint charges. Mark this as an extrapolation.
            length = min(u, max(0., ready-move))
            travel = .131*length + run*(u-length)
        return body + axis*travel
    return at


def hit_source(obs, i):
    """Confirm a unique same-strike HP edge already visible on this prefix.

    In laboratory a/007, h5049 carries the HP loss, h5051 the first 5204.
    Only allow a lag up to two packets with continuous actor, combat and
    phase history. Check the HP sampling interval against the attack's
    active frames. An observed coincidence is no proof of a buffered input.
    """
    if not _valid(obs,i):
        return None
    v=obs[i]['foe']
    if v['id'] not in HURT:
        return None
    j = i
    while j and j > i-32 and obs[j-1]['foe']['id'] == v['id']:
        if not continuous(obs[j-1], obs[j]):
            return None
        f,g = obs[j-1]['foe']['f'],obs[j]['foe']['f']
        if f is None or g is None or f > g+.1:
            return None
        j -= 1
    if (not j or obs[j-1]['foe']['id']==v['id'] or
            obs[j]['foe']['f'] is None or not 0<=obs[j]['foe']['f']<=2.51):
        return None
    source=obs[j]['me']['id']
    if (source not in KNOWN or (source==RUN_H)!=(v['id'] in HEAVY_HURT)):
        return None
    edges=[]
    for n in range(max(1,j-2),i+1):
        prev,cur=obs[n-1],obs[n]
        if (not continuous(prev,cur) or prev.get('missed') or cur.get('missed')
                or prev.get('enabled') is False or cur.get('enabled') is False):
            return None
        h0,h1=prev['foe'].get('hp'),cur['foe'].get('hp')
        if not h0 or not h1 or h1>h0:
            return None
        if h1<h0:
            edges.append(n)
    if len(edges)!=1 or abs(j-edges[0])>2:
        return None
    e=edges[0]
    for n in range(min(j,e),max(j,e)+1):
        prev,cur=obs[n-1]['me'],obs[n]['me']
        if (prev['id']!=source or cur['id']!=source or
                prev['f'] is None or cur['f'] is None or
                not -.1<=cur['f']-prev['f']<=2.51):
            return None
    lo,hi=_tables()[0].ph.a[source]['active']
    if not (obs[e-1]['me']['f']<hi and obs[e]['me']['f']>=lo-.015):
        return None
    return dict(source=source,first=j,damage=e,damage_lead_packets=j-e,
                flags=['damage_two_before_hurt'] if j-e==2 else [])


def _after_hit(obs, i, light, reply):
    """Use measured hit families only if the actual hit was already visible."""
    hit=hit_source(obs,i)
    if not hit:
        return None
    source, first = hit['source'],hit['first']
    v=obs[i]['foe']
    family = light.cfg['after_hit'].get(f'{source}-{reply}')
    if not family:
        return None
    push = family['push_left'].get(str(int(v['f']+.001)))
    if not push:
        return None
    delays = [max(0., d-v['f']) for d in family['onset']]
    if delays[1] <= 0:
        return None
    offset = pos(v)-pos(obs[first]['foe'])
    return dict(**hit, delays=delays, push=push['q'],
                direction=unit(offset) if abs(offset)>.05 else None)


def _backroll(obs, i, kind, light, axis):
    """Observed roll track or conditional earliest-roll scenarios."""
    row = obs[i]
    y = row['foe']
    ph = light.ph
    if kind == 'roll':
        if y['id'] != BACK:
            return None
        track = ph.roll.track(obs,i)
        if track is None:
            return None

        def observed(f, variant):
            p = track.at(f)
            return complex(p['x'],p['z']),p['flags']
        return [-track.f], observed
    a, f = y['id'], y['f']
    if a in HURT:
        info = _after_hit(obs,i,light,'roll')
        if info is None:
            return None
        start = info['delays']
        origins = [pos(y)+(info['direction'] or axis)*m for m in info['push']]
        curve = (HEAVY_BACKROLL if info['source']==RUN_H else ph.roll.curves['foe',BACK])
    elif a in KNOWN:
        delay = ph.legacy.gates(a,f)['dodge']
        if delay is None:
            return None
        advance = ph.a[a]['advance']
        origins = [pos(y)+_face(y)*(_val(advance,f+delay)-_val(advance,f))]
        start = [delay]
        curve = ph.roll.curves['foe',BACK]
    else:
        return None
    box = ph.room(row)

    def buffered(t, variant):
        flags = ['hypothetical_roll']
        if a in KNOWN:
            flags.append('opponent_attack_recovery')
        else:
            flags.extend(info['flags'])
        raw = origins[variant]+axis*_val(curve,t)
        goal = clamp(raw,box)
        if abs(goal-raw)>.01:
            flags.append('wall')
        return goal,flags
    return start, buffered


def _intercept(ph, origin, axis, gate, launch, lag, deadline, approach, box, flags):
    """Check the earliest ordinary enemy R1 versus our advancing body.

    Timing alone is not sufficient for an interrupt. A threat at precisely
    our hit is flagged as a possible trade, not a clean win.
    """
    if gate is None:
        return None
    r1 = ph.a[LIGHT]
    r2 = ph.a[RUN_H]
    for k in range(*r1['active']):
        for u in (0., .5):
            t = gate+k+u
            if t>deadline:
                return False
            if t <= launch:
                body = approach(t)
            else:
                # Interpolate the measured locked forward swing from request.
                age = max(0.,t-launch-lag)
                shift = min(lag,t-launch)*.19 + _val(r2['advance'],age)
                body = approach(launch)+axis*shift
            tip_origin = clamp(origin-axis*r1['advance'][k],box)
            offset=clamp(body,box)-tip_origin
            # A head-on collision is a risk, not evidence the R1 safely
            # passed behind us. Test the observed body-block branch too.
            if dot(offset,-axis)<.85 and abs(dot(offset,1j*axis))<.10:
                flags.add('possible_intercept_body_block')
                offset=-axis*.85
            if ph.margin(LIGHT,k,offset,-axis)>=0:
                return True
    return False


def _block_branch(plans):
    """Collect unverified, axial body-block possibilities for the lab only."""
    hypotheses=[]
    for p in plans:
        if ('body_block_hypothesis' not in p['flags'] or
                set(p['flags']) & {'turn','wall','reversal','unknown_wall','map_unknown',
                                   'crossing','contact','startup_sensitive'}):
            continue
        if not 0 <= p['request_phase'] <= 1.:
            continue
        overlap=p['nominal']['body_limited_overlap']
        if overlap>0:
            hypotheses.append(dict(route=ROUTE,request=p['request'],overlap=overlap,
                request_phase=p['request_phase'],verified=False,
                requires='axial_body_block',flags=p['flags']))
    return max(hypotheses,key=lambda q:(q['overlap'],-q['request']),default=None)


def _pack(request, variants, flags, **kw):
    main = variants[len(variants)//2]
    possible = main['feasible']
    all_positive = all(p['feasible'] is True for p in variants)
    flags = sorted(set(flags).union(*(p['flags'] for p in variants)))
    return dict(route=ROUTE, request=request, start=_r(request+main['lag']),
                margin=main['margin'], overlap=main['overlap'], feasible=possible,
                across_lags=all_positive, flags=flags, variants=variants, nominal=main,
                **kw)


def _contact_forecast(heavy, loc, goal, k, lag, axis, box, warnings):
    """Flag interpenetration. Keep the two possible outcomes separately.

    In extend25/a/001 a locked, axial pursuit stayed at the player collision
    radius (0.85 m) while the old unconstrained prediction crossed the body.
    This single development example is NOT enough to promote that hypothesis.
    """
    current = set()
    m = heavy._contact(loc,goal,k,0.,lag,axis,box,current)
    warnings.update(current)
    if 'body_contact' not in current:
        return m,None
    if abs(dot(goal-loc,axis*1j))>.10 or dot(goal-loc,axis)<.75:
        return m,None
    warnings.add('body_block_hypothesis')
    return m,heavy.ph.margin(RUN_H,k,.85*axis,axis)


def _catch(obs, i, kind, light, heavy, start, axis, approach, lags):
    target = _backroll(obs,i,kind,light,axis)
    if target is None:
        return None
    onset, position = target
    box = light.ph.room(obs[i])
    center = onset[len(onset)//2]
    earliest = max(start[1], math.floor(min(onset)+16.5-19-max(lags))+1)
    stop = math.ceil(max(onset)+20-16-min(lags))
    plans = []
    for request in range(earliest,stop):
        raw = approach(request)
        loc = clamp(raw,box)
        flags = set(start[-1])
        if abs(raw-loc)>.01:
            flags.add('wall')
        if request < start[2]:
            flags.add('startup_sensitive')
        variants=[]
        for j,d in enumerate(onset):
            for lag in lags:
                checks=[]
                warnings=set()
                for k in range(16,19):
                    t = request+lag+k-d
                    lo,hi=max(16.5,t),min(20.,t+1)
                    if hi-lo<.01:
                        continue
                    goal,alerts=position(lo,j)
                    warnings.update(alerts)
                    margin,blocked=_contact_forecast(heavy,loc,goal,k,lag,axis,box,warnings)
                    checks.append(dict(f=k,foe_f=_r(lo),span=_r(hi-lo),margin=_r(margin),
                                       body_limited_margin=_r(blocked) if blocked is not None else None))
                m=max((z['margin'] for z in checks),default=None)
                duration=sum(z['span']for z in checks if z['margin']>=0.)
                unknown=warnings.intersection(('body_contact','turn','reversal','crossing'))
                limited = sum(z['span']for z in checks if z['body_limited_margin'] is not None
                              and z['body_limited_margin']>=0.)
                variants.append(dict(lag=lag,roll_at=_r(d),margin=m,overlap=_r(duration),
                                     body_limited_overlap=_r(limited),
                                     feasible=None if unknown else duration>0.,
                                     flags=sorted(warnings),checks=checks))
        if any(z['checks']for z in variants):
            plans.append(_pack(request,variants,flags,request_phase=_r(request-center),
                               moved=_r(dot(loc-pos(obs[i]['me']),axis))))
    return plans,center


def _open(obs,i,light,heavy,start,axis,approach,lags,reaction_ms):
    """Earliest forward R2, conditional on movement recovery and sprint.

    Evaluate a direct retreat and an alternative immediate R1 interrupt as
    separate branches. A reaction budget applies only to movement or R1
    prompted by our visible attack, never an existing run or buffered R1.
    """
    ph=heavy.ph
    row=obs[i]
    foe=row['foe']
    aid=foe['id']
    gate=ph.legacy.gates(aid,foe['f'])
    if aid not in (*FREE,*KNOWN,*HURT) or gate['move'] is None:
        return None
    box=ph.room(row)
    flags=set(start[-1])
    origin=pos(foe)
    velocity=_movement(obs,i,'foe')
    running_away=aid in FREE and aid!=IDLE and dot(velocity,axis)>.06
    if aid in FREE and (abs(dot(velocity,axis*1j))>.045 or dot(velocity,axis)<-.04):
        flags.add('changing_heading')
    # Before we have seen a hit, a stance does not imply a particular
    # pushback or a zero-frame dodge. Quantiles are family specific.
    hit=_after_hit(obs,i,light,'r1') if aid in HURT else None
    if aid in HURT and hit is None:
        return None
    if hit:
        origin += (hit['direction'] or axis)*hit['push'][1]
        flags.add('push_estimate')
        flags.update(hit['flags'])
        interrupt_at=hit['delays'][1]
    elif aid in KNOWN:
        curve=ph.a[aid]['advance']
        origin += _face(foe)*(_val(curve,foe['f']+gate['move'])-_val(curve,foe['f']))
        flags.add('opponent_attack_recovery')
        # Attack cancel may be a chain instead of a fresh R1.
        interrupt_at=gate['move']
        flags.add('chain_unknown')
    else:
        interrupt_at=light._brake(row,'idle')[1] if aid==IDLE else None
    request=start[1]
    raw=approach(request)
    loc=clamp(raw,box)
    if abs(raw-loc)>.01:
        flags.add('wall')
    if request<start[2]:
        flags.add('startup_sensitive')
    # Historical bounds were fitted at a real, immediately actionable
    # sprint input edge against a still opponent. Never shift a held-out
    # threshold into an ongoing hitstun or a speculative future input.
    bound=None
    if request==0 and aid==IDLE and reaction_ms in (0.,150.):
        ref=heavy.opener(obs,i,reaction_ms=reaction_ms)
        if ref and ref.get('band'):
            bound=ref
    variants=[]
    for lag in lags:
        notes=set()
        reaction=request+lag+.03*reaction_ms
        delay=0. if running_away else reaction
        # An attack still in recovery may leave via Move, never via our
        # own Guard combo. Continued retreat during a run starts at t=0.
        delay=max(delay,gate['move'])
        if delay>=60:
            return None
        route=ph.route(obs,i,'foe',mode='hot',delay=delay)
        if route is None:
            return None
        checks=[]
        for k in range(16,19):
            t=request+lag+k
            projection=pos(foe)+axis*route.displacement(t)
            if hit:
                # Approximate the residual push until full release.
                share=min(1.,t/max(gate['move'],.001))
                projection+=(origin-pos(foe))*share
            target=clamp(projection,box)
            if abs(target-projection)>.01:
                notes.add('wall')
            margin,limited=_contact_forecast(heavy,loc,target,k,lag,axis,box,notes)
            checks.append(dict(f=k,t=_r(t),margin=_r(margin),
                               body_limited_margin=None if limited is None else _r(limited),
                               retreat_m=_r(dot(target-pos(foe),axis))))
        raw_margin=max(q['margin']for q in checks)
        margin=bound['margin'] if bound else raw_margin
        if bound:
            notes.add('calibrated_distance_band')
        if 'body_contact' in notes or 'changing_heading' in flags:
            escape=None
        else:
            escape=margin<0
        # When the target chooses to intercept, it cannot simultaneously
        # follow the retreat branch. Take the earliest active R2 frame as
        # the optimistic race deadline; reach before that time is a risk.
        first=request+lag+16.
        unknown=aid in KNOWN or (aid!=IDLE and aid in FREE)
        instant=None if unknown else _intercept(ph,origin,axis,interrupt_at,
                                                request,lag,first,approach,box,notes)
        react_at=max(reaction+1.5,interrupt_at or 0.)
        reactive=None if unknown else _intercept(ph,origin,axis,react_at,
                                                 request,lag,first,approach,box,notes)
        if instant is None:
            notes.add('intercept_unknown')
        possible=False if (escape or instant) else None if escape is None or instant is None else True
        variants.append(dict(lag=lag,margin=margin,geometry_margin=raw_margin,checks=checks,
                             overlap=sum(y['margin']>=0. for y in checks),flags=sorted(notes),
                             out_of_range=escape,intercept=instant,reactive_intercept=reactive,
                             feasible=possible))
    main=variants[len(variants)//2]
    return _pack(request,variants,flags,moved=_r(dot(loc-pos(row['me']),axis)),
                 already_retreating=running_away, reaction_ms=reaction_ms,
                 band=bound['band'] if bound else None,
                 out_of_range=main['out_of_range'],intercept=main['intercept'],
                 reactive_intercept=main['reactive_intercept'])


def query(obs,i,kind,*,reaction_ms=150.,lags=LAGS):
    """Return a conditional running R2 report or None for unknown states.

    Input follows LightChoices25. `roll` requires observed backroll, `pre_roll`
    conditions on a buffered backroll, and `open` tests earliest running R2
    versus straight retreat and interception. All `request` values are future
    decision ticks relative to obs[i]. `best` is an advisory candidate only.
    A body-limited solution is reported separately from ordinary geometry.
    """
    if kind not in ('roll','pre_roll','open'):
        raise ValueError('unknown running R2 query')
    lags=tuple(lags)
    if (not lags or any(not math.isfinite(t) or not .5<=t<=4. for t in lags)
            or lags!=tuple(sorted(lags)) or not 0<=reaction_ms<=500):
        raise ValueError('invalid timing')
    if not _valid(obs,i):
        return None
    row=obs[i]
    if (row.get('enabled') is False or any(row.get(k) for k in (
            'guard_reset_light','pending','stop_light_pending','stop_light_commitment'))):
        return None
    light,heavy=_tables()
    start=_start(obs,i,heavy.ph)
    if not start:
        return None
    axis=unit(pos(row['foe'])-pos(row['me']))
    approach=_motion(obs,i,heavy.ph,start,axis)
    move,first,last,style,flags=start
    result=dict(attack=RUN_H,kind=kind,route=ROUTE,style=style,ready=first==0,
                move_f=_r(move),ready_f=first,ready_range=[first,last],
                advisory=True,validated=False,requires_observed_run=True,
                flags=sorted(flags),hypothetical=kind=='pre_roll')
    if kind=='open':
        plan=_open(obs,i,light,heavy,start,axis,approach,lags,reaction_ms)
        if plan is None:
            return None
        plans=[plan]
        result.update({k:plan[k]for k in ('out_of_range','intercept','reactive_intercept')})
    else:
        catch=_catch(obs,i,kind,light,heavy,start,axis,approach,lags)
        if catch is None:
            return None
        plans,center=catch
        result.update(roll_at=_r(center),opportunity=[_r(center+16.5),_r(center+20.)],
                      body_hypothesis=_block_branch(plans))
    if row['foe']['id'] in HURT:
        hit=hit_source(obs,i)
        result.update(hit_source=hit)
        if hit:
            result['flags']=sorted(flags.union(hit['flags']))
    best=max((p for p in plans if p['feasible'] is True),
             key=lambda q:(q['across_lags'],q['overlap'],q['margin'],-q['request']),
             default=None)
    if best:
        reason='candidate'
    elif not plans:
        reason='outside_window'
    elif any(p['feasible'] is None for p in plans):
        reason='uncertain'
    elif kind=='open' and plan['intercept']:
        reason='intercept_risk'
    else:
        reason='out_of_range'
    return dict(**result,plans=plans,best=best,reason=reason)
