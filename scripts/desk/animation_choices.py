"""One legal decision opportunity per measured swing. No key-count targets."""
from collections import Counter, defaultdict
import math

import numpy as np

from scripts.desk.animation_exchanges import attacks, RUN, GROUPS
from scripts.desk.experience_data import lines, require
from scripts.desk.human_legality import ROLL

WALK = {10000000,10020110,10020111,10020112,10020113}


def higher_hp(event):
    """The local player in this ledger is always the human partner."""
    return event['hp'][0] > event['hp'][1]


def _stronger_side_exclusion(frames, event):
    """One clean swing must support every related proposal, including takeoff.

    A buffered attack can have many possible input rows. Use the entire
    200 ms pre-onset opportunity and the existing 320 ms post-exchange check.
    Choosing a later input row must not erase a startup hit.
    """
    if not higher_hp(event):
        return None
    if event['taken'] != 0:
        return 'damage_during_swing'
    first, last = event['first_sequence'], event['exchange_end_sequence']
    if (event['dealt'] <= 0 or event['animation'] not in GROUPS.get(event['kind'], ())
            or not event.get('active_distances_m') or first not in frames or last not in frames):
        return 'missing_scoring_swing'
    actor = frames[first]['slots'][0]
    if (not actor.get('animation_clock_observed')
            or actor.get('animation_internal_id') != event['animation']):
        return 'missing_scoring_swing'
    start = frames[first]['read_ended'] - .20
    finish = frames[last]['read_ended'] + .32
    # Gracefully handle the actual start/end of an already reconciled bout.
    begin = first
    while begin-1 in frames and frames[begin-1]['read_ended'] >= start-1.e-8:
        begin -= 1
    prev = None
    for seq in range(begin, last+20):
        row = frames.get(seq)
        if row is None:
            if seq <= last or seq < max(frames):
                return 'missing_exchange_data'
            break
        if row['read_ended'] > finish:
            break
        micro = row.get('hp_micro') or {}
        if (row.get('external_gap') or not micro.get('complete')
                or not all(s.get('valid') for s in row['slots'])
                or (prev is not None and not 0 < row['read_ended']-prev['read_ended'] <= .05)):
            return 'missing_exchange_data'
        if any(hit.get('kind') == 'damage' and hit.get('actor') == 'self'
               for hit in micro.get('events', ())):
            if seq < first:
                return 'damage_on_startup'
            return 'damage_during_swing' if seq <= last else 'immediate_punish'
        prev = row
    return None


def _position(row):
    pair=[(s.get('position_x'),s.get('position_z')) for s in row['slots']]
    if len(pair)==2 and all(v is not None and math.isfinite(v) for xy in pair for v in xy):
        return pair


def _movement(frames, first, idx, num, data, event, incidents):
    """Find one sustained legal preparation, regardless of approach or retreat.

    Require observed displacement of the actor in the requested direction.
    No credit across earlier attacks, stun, gaps, or another observed roll.
    In higher-HP practice a missing click cannot prove deliberate waiting.
    """
    found=[]
    for seq in range(first-1,max(0,first-32),-1):
        row=frames.get(seq)
        if not row or row.get('external_gap'):
            break
        anim=row['slots'][0].get('animation_internal_id')
        if anim not in WALK | RUN | {10026020,10026030}:
            break
        i=idx.get((num,seq))
        if i is None or first-seq<5:
            continue
        act=data['actions'][i].tolist()
        direction, sprint, tactic=act
        if tactic!=0 or sprint==2 or _conflict(incidents,seq,event):
            continue
        if higher_hp(event) and (not direction or not row['slots'][0].get('animation_clock_observed')):
            continue
        x=_position(row)
        if not x or math.dist(*x)<.2:
            continue
        axis=[(a-b)/math.dist(*x) for a,b in zip(*x)]
        for k in range(seq+4,first):
            r=frames[k]
            b=r['slots'][0].get('animation_internal_id')
            if (b in RUN)!=(anim in RUN):
                break
            y=_position(r)
            if not y:
                break
            moved=math.dist(y[0],x[0])
            away=sum((q-p)*u for p,q,u in zip(x[0],y[0],axis))
            spread=math.dist(*y)-math.dist(*x)
            duration=r['read_ended']-row['read_ended']
            if higher_hp(event) and not any(
                    frames[j]['slots'][0].get('animation_internal_id') in RUN | (WALK-{10000000})
                    and frames[j]['slots'][0].get('animation_clock_observed') for j in range(seq,k+1)):
                continue
            mode='run' if anim in RUN else 'walk'
            if direction in (3,6,7) and away>.60 and spread>.65:
                kind=mode+'_out'
            elif direction in (1,5,8) and away<-.60 and spread<-.65:
                kind=mode+'_in'
            elif direction in (2,4) and moved>.6 and abs(away)<.45*moved:
                kind=mode+'_side'
            elif (direction==sprint==0 and data['masks'][i,14] and anim==10000000
                  and moved<.1 and duration>.20 and b==anim):
                kind='wait'
            else:
                continue
            found.append((duration,seq,i,act,kind))
    if found:
        return max(found)


def _matches(event, source, action):
    """Reject a legal button if it would produce a different attack family."""
    direction, sprint, _ = action
    kind = event['kind']
    if kind in ('running_heavy','running_light'):
        return source in RUN and direction in (1,5,8) and sprint != 2
    if kind=='rolling_light':
        return source in ROLL
    if kind=='standing_light':
        if event['animation']==27032000:
            return ((source in WALK and sprint!=1) or (
                action[2]==2 and source in RUN and direction in (3,6,7)
                and event['previous_animation'] in WALK))
        return (source==event['previous_animation']
                and source in GROUPS['standing_light'] | GROUPS['rolling_light'])
    return False


def _conflict(incidents, start, event):
    """Only redundant or early presses of this same swing may be discounted."""
    heavy = event['kind']=='running_heavy'
    keys = ('vk_37','mouse_x2') if heavy else ('mouse_left',)
    for item in incidents:
        if item['last_sequence']<start or item['first_sequence']>event['exchange_end_sequence']:
            continue
        reason=item['reason']
        # Another button pressed after this animation has started cannot
        # initiate it. The swing must still have its own verified hit and
        # the follow-up cannot contribute a second hit to this example.
        if (item['first_sequence']>=event['first_sequence'] and (
                reason.startswith('unsupported_press_') or
                (item.get('animation_start') or 0)>event['last_time'])):
            continue
        if (reason=='unsupported_press_mouse_right' and item['first_sequence']<start
                and item['last_sequence']<event['first_sequence']):
            continue
        if (reason in ('unverified_run_heavy','unverified_light')
                and item.get('animation')==event['animation']
                and item.get('animation_start')==event['first_time']):
            continue
        if reason in {'unsupported_press_'+key for key in keys} and (
                event['first_sequence']-24<=item['first_sequence']<=event['last_sequence']):
            continue
        if (item.get('redundant_during_committed_swing')
                and event['first_sequence']<=item['first_sequence']
                and item['last_sequence']<=event['last_sequence']):
            continue
        return True
    return False


def _outcome(rows, seq, event):
    """Include risk before onset and immediately following it, never credit a later swing."""
    own,other=event['hp']
    start=rows[seq]
    first=event['first_sequence']
    last=event['exchange_end_sequence']
    taken=event['taken']
    for j in range(seq+1,last+1):
        row=rows.get(j)
        if (row is None or row.get('external_gap') or not (row.get('hp_micro') or {}).get('complete')
                or not 0<row['read_ended']-rows[j-1]['read_ended']<=.05
                or not all(s.get('valid') and s.get('animation_clock_observed') for s in row['slots'])):
            return None
        if j>=first:
            continue
        for hit in row['hp_micro'].get('events',[]):
            if hit.get('kind')=='damage' and hit.get('actor')=='self':
                if not hit.get('reliable_interval'):
                    return None
                taken+=hit['old']-hit['new']
    # Disallow credit if taking an immediate punish wipes out the exchange.
    end=rows[last]['read_ended']
    for j in range(last+1,last+20):
        row=rows.get(j)
        if not row or row['read_ended']>end+.32:
            break
        if (row.get('external_gap') or not (row.get('hp_micro') or {}).get('complete')
                or row['read_ended']-rows[j-1]['read_ended']>.05):
            return None
        for hit in row['hp_micro'].get('events',[]):
            if hit.get('kind')=='damage' and hit.get('actor')=='self':
                if not hit.get('reliable_interval'):
                    return None
                taken+=hit['old']-hit['new']
    if higher_hp(event) and taken:
        return None
    x,y=start['slots']
    if any(s.get(k) is None for s in (x,y) for k in ('position_x','position_z')):
        return None
    distance=math.hypot(x['position_x']-y['position_x'],x['position_z']-y['position_z'])
    return event['dealt']/other-taken/own,round(distance,4)


def choices(data, rows, hits, incidents, *, exclusions=None):
    """Keep only pre-onset observations. Validation games cannot propose actions."""
    idx={}
    for i in np.flatnonzero(data['human'] & ~data['validation'] & (data['side']==1)):
        key=(int(data['game_id'][i])+1,int(data['sequence'][i]))
        require(key not in idx,'duplicate human action opportunity')
        idx[key]=int(i)
    conflicts=defaultdict(list)
    for item in incidents:
        conflicts[item['round']].append(item)
    out=[]
    seen=set()
    for event in hits:
        if not event['eligible'] or not event['net']>0:
            continue
        num=event['round']
        first=event['first_sequence']
        key=(num,first)
        require(key not in seen,'duplicate animation')
        seen.add(key)
        issue=_stronger_side_exclusion(rows.get(num,{}),event)
        if issue:
            if exclusions is not None:
                exclusions[key]=issue
            continue
        if event['kind'] not in ('standing_light','rolling_light','running_light','running_heavy'):
            continue
        frames=rows[num]
        if not frames:
            continue
        tactic=3 if event['kind']=='running_heavy' else 2
        options=[]
        for seq in range(first-1,first-11,-1):
            i=idx.get((num,seq))
            if i is None:
                continue
            row=frames[seq]
            source=row['slots'][0]
            delta=event['first_time']-row['read_ended']
            previous=data['actions'][i].tolist()
            if not (.025<=delta<=.20 and previous[2] in (0,tactic)
                    and data['masks'][i,12+tactic] and source.get('animation_clock_observed')
                    and _matches(event,source['animation_internal_id'],previous)):
                continue
            if _conflict(conflicts[num],seq,event):
                continue
            # Prefer the recorded legal decision if it corresponds to this swing.
            # Otherwise score a possible legal choice, never manufacture a PPO action.
            options.append(((previous[2]!=tactic,abs(delta-.067)),seq,i,previous[:2]+[tactic]))
        motion=_movement(frames,first,idx,num,data,event,conflicts[num])
        if motion:
            duration,seq,i,action,kind=motion
            options.append(((False,0),seq,i,action))
        for movement in (False,True):
            pool=[o for o in options if (o[3][2]==0)==movement]
            if not pool:
                continue
            (alternative,_),seq,i,act=min(pool)
            result=_outcome(frames,seq,event)
            if not result or result[0]<=0 or not math.isfinite(result[1]):
                continue
            out.append(dict(index=i,sequence=seq,game_id=num-1,action=act,net=result[0],
                kind=kind if movement else event['kind'],anchor=first,
                animation=event['animation'],counterfactual=alternative,
                decision_distance_m=result[1],start_distance_m=event['start_distance_m'],
                active_distances_m=event['active_distances_m'],dealt=event['dealt'],
                taken=event['taken'],motion_seconds=duration if movement else None,
                retreat=event['backrun'] if movement and kind=='run_out' else None))
    return out


def evidence(run,data,audit):
    hits=attacks(run)
    rows=defaultdict(dict)
    for row in lines(run/'human_partner/samples.jsonl'):
        state=row['input']
        if state.get('control_owner')=='human' and state.get('human_capture_phase')=='human_combat':
            rows[state['human_round']][row['sequence']]=row
    exclusions={}
    out=choices(data,rows,hits,audit['incidents'],exclusions=exclusions)
    # The jumping proposal is assembled separately. Carry the exact same
    # score proof across that boundary without rewriting the HP ledger.
    hits=[dict(e,clean_score=(e['eligible'] and e['net']>0 and
                  (e['round'],e['first_sequence']) not in exclusions)) for e in hits]
    audit.update(animation_swings=len(hits),positive_swings=sum(
        1 for e in hits if e['clean_score']),
        higher_hp_rejections=dict(Counter(exclusions.values())),
        animation_rejections=dict(Counter(reason for e in hits for reason in e['reasons'])),
        animation_choices=len(out))
    return out,hits
