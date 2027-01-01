"""Read the human player's local animation clocks and attributable HP exchanges.

The combat input journal is intentionally not consulted. The output is evidence
for a later legal-action check, never an instruction to replay a player's input.
"""
from bisect import bisect_right
from collections import defaultdict
import math
from pathlib import Path

from scripts.desk.audit_recovery import entry
from scripts.desk.experience_data import lines, require


RUN = {10020210, 2020210}
AIR = {10202000,10202010,10202011,10202012,10202013,10202020,10202021,
       10202022,10202023,10202030}
GROUPS = {
    'standing_light': {27032000,27032010,27032020,27032030,27032040,27032050},
    'running_light': {27032200},
    'rolling_light': {27032300,27032310},
    'jumping_light': {27033030,27033040,27033050},
    'jumping_heavy': {27033230,27033240,27033250},
    'running_heavy': {27032210},
    'standing_heavy': {27032500,27032501,27032505,27032510,27032515},
    'skill': {884040000,884040001,884040005,884040006},
}
KIND = {a:k for k,ids in GROUPS.items() for a in ids}
# An airborne swing and its landing, or a charge and its release, are one action.
FOLLOW = {
    'jumping_light': {27033060,27033070,27033071},
    'jumping_heavy': {27033260,27033270,27033271},
    'standing_heavy': {27032501,27032505,27032515},
    'skill': {884040001,884040005,884040006},
}
RECOVERY = {27033071,27033271}


def _clock(row):
    s = row['slots'][0]
    if s.get('animation_clock_observed') and s.get('valid'):
        a,t = s.get('animation_internal_id'), s.get('animation_elapsed_seconds')
        if isinstance(a,int) and isinstance(t,(int,float)) and math.isfinite(t) and t>=0:
            return a,t
    return None,None


def _xy(row):
    pair = [(s.get('position_x'),s.get('position_z')) for s in row['slots']]
    if len(pair)==2 and all(isinstance(v,(int,float)) and math.isfinite(v)
                            for p in pair for v in p):
        return pair


def _distance(row):
    xy = _xy(row)
    return round(math.dist(*xy),4) if xy else None


def _spans(rows):
    # Missing reads and a paused clock do not imply a new swing. A same-ID
    # restart must return to startup from an already progressed phase.
    spans = []
    previous, phase = None,None
    for i,row in enumerate(rows):
        a,t = _clock(row)
        if a is None:
            continue
        restart = previous == a and phase-t>.10 and t<.20
        if previous==a and not restart:
            if spans and spans[-1]['last']==prior_index:
                spans[-1]['last'] = i
        elif (not restart and spans and spans[-1]['last']==prior_index
              and a in FOLLOW.get(spans[-1]['kind'],())):
            spans[-1]['last'] = i
        elif a in KIND or (27032000<=a<27034000 and a not in RECOVERY):
            spans.append(dict(first=i,last=i,animation=a,kind=KIND.get(a,'unmapped'),
                              previous_animation=previous,same_id_restart=restart))
        previous,phase,prior_index = a,t,i
    return spans


def _backrun(rows, first, lower):
    """Most recent actual run increasing separation by the actor's own travel."""
    end = rows[first]['read_ended']
    best = None
    for j in range(first-1,lower-1,-1):
        r = rows[j]
        if (end-r['read_ended']>2.0 or r.get('external_gap')
                or rows[j+1]['read_ended']-r['read_ended']>.05
                or rows[j+1]['sequence']!=r['sequence']+1):
            break
        a,_ = _clock(r)
        if a not in RUN:
            if a not in AIR | {10000000,10020110,10020111,10020112,10020113,
                               10022100,10022101,10022102,10022103,10026020,10026030}:
                break
            continue
        start = _xy(r)
        if not start or math.dist(*start)<.01:
            continue
        distance = math.dist(*start)
        unit = [(u-v)/distance for u,v in zip(*start)]
        for k in range(j+1,first):
            if _clock(rows[k])[0] not in RUN:
                break
            finish = _xy(rows[k])
            if not finish:
                break
            moved = sum((x-y)*u for x,y,u in zip(finish[0],start[0],unit))
            gain = math.dist(*finish)-distance
            if moved>.60 and gain>.65 and (best is None or moved>best['away_m']):
                best = dict(first_sequence=r['sequence'],last_sequence=rows[k]['sequence'],
                            away_m=round(moved,4),distance_gain_m=round(gain,4),
                            start_distance_m=round(distance,4),end_distance_m=round(distance+gain,4))
    return best


def _ledger(rows,episode):
    """All event times and readings below belong to the partner machine."""
    # Local actor is slot 0. Human damage dealt is the host's damage taken.
    slots = rows[0]['slots']
    hp = [s['max_hp'] for s in slots]
    ids = [s['local_id'] for s in slots]
    require(len(hp)==2 and min(hp)>0 and len(set(ids))==2,'invalid participant identities')
    bad,seen,events = set(),set(),[]
    totals = [0,0]
    for i,row in enumerate(rows):
        micro = row.get('hp_micro') or {}
        if (not micro.get('complete') or row.get('external_gap')
                or not all(s.get('valid') for s in row['slots'])
                or [s['max_hp'] for s in row['slots']]!=hp
                or [s['local_id'] for s in row['slots']]!=ids
                or (i and (row['sequence']!=rows[i-1]['sequence']+1 or
                           row['read_ended']-rows[i-1]['read_ended']>.05))):
            bad.add(i)
        for e in micro.get('events',[]):
            if e.get('kind') not in ('damage','healing'):
                continue
            actor = {'self':0,'enemy':1}.get(e.get('actor'))
            key = (micro.get('stream_id'), e.get('event_seq'))
            if (not i or actor is None or key in seen or not e.get('reliable_interval')
                    or e.get('identity')!=ids[actor] or e.get('max_hp')!=hp[actor]
                    or not rows[i-1]['read_ended']<e['at']<=row['read_ended']
                    or not 0<=e['new']<=hp[actor] or not 0<=e['old']<=hp[actor]
                    or (e['kind']=='damage')!=(e['old']>e['new'])):
                bad.add(i)
                continue
            seen.add(key)
            amount = e['old']-e['new']
            if amount>0:
                totals[actor]+=amount
            events.append((i,actor,amount,e['at'],e['new']))
    diff = [episode['damage_dealt']-totals[0],episode['damage_taken']-totals[1]]
    cutoff = len(rows)
    if any(diff):
        # A final 1 HP sample may precede the terminal debit. Never repair it,
        # and never keep the exchange containing that unfinished debit.
        tail = [e for e in events if e[2]>0]
        if (tail and sorted(diff)==[0,1] and diff[tail[-1][1]]==1 and tail[-1][4]==1
                and rows[-1]['slots'][tail[-1][1]]['hp']==1):
            cutoff = tail[-1][0]
        else:
            cutoff = 0
    return hp,bad,events,diff,cutoff


def _round(rows, episode, number):
    time = [r['read_ended'] for r in rows]
    require(rows and all(a<b for a,b in zip(time,time[1:])),'bad local clock')
    hp,bad,events,diff,cutoff = _ledger(rows,episode)
    spans = _spans(rows)
    skill_end = -math.inf
    for n,span in enumerate(spans):
        first,last = span['first'],span['last']
        anim,kind = span['animation'],span['kind']
        # Exchanges are disjoint, ending at the next onset or shortly after
        # the animation. Restrict positive evidence to observed active samples.
        limit = spans[n+1]['first'] if n+1<len(spans) else len(rows)
        finish = min(limit,bisect_right(time,time[last]+.16))-1
        start = max(0,first-1)
        active,phases,active_distances = [],[],[]
        for j in range(first,last+1):
            a,t = _clock(rows[j])
            if a is None:
                continue
            if not phases or phases[-1]!=a:
                phases.append(a)
            info = entry(a)
            if info['animation_known'] and any(w['start_seconds']<=t<w['end_seconds']
                                               for w in info['attack_windows']):
                active.append(j)
                distance = _distance(rows[j])
                if distance is not None:
                    active_distances.append(distance)
        changes = [e for e in events if start<e[0]<=finish]
        damage = [sum(e[2] for e in changes if e[1]==i and e[2]>0) for i in (0,1)]
        reasons = []
        if not first or _clock(rows[first])[1]>.15:
            reasons.append('uncertain_start')
        if kind in ('standing_heavy','unmapped','skill'):
            reasons.append('out_of_scope')
        if time[first]-skill_end<1.5 and damage[1]:
            reasons.append('possible_projectile')
        if kind=='skill':
            skill_end=time[last]
        if not active or len(active_distances)!=len(active):
            reasons.append('missing_active_evidence')
        if finish>=cutoff:
            reasons.append('unreconciled_terminal' if cutoff else 'round_damage_mismatch')
        if any(start<=i<=finish for i in bad):
            reasons.append('local_gap')
        # A frame may observe a debit one sample earlier than the HP journal.
        # Match the whole interval against both endpoint HP snapshots.
        for i in (0,1):
            measured = rows[start]['slots'][i]['hp']-rows[finish]['slots'][i]['hp']
            if measured!=sum(e[2] for e in changes if e[1]==i):
                reasons.append('local_hp_mismatch')
                break
        if any(not any(time[j]-.04<=at<=time[j]+.15 for j in active)
               for _,actor,amount,at,_ in changes if actor==1 and amount>0):
            reasons.append('damage_outside_swing')
        if _distance(rows[first]) is None:
            reasons.append('missing_distance')
        retreat = _backrun(rows,first,spans[n-1]['last']+1 if n else 0)
        yield dict(round=number,episode=episode['episode_id'],animation=anim,kind=kind,
                   first_sequence=rows[first]['sequence'],last_sequence=rows[last]['sequence'],
                   first_time=time[first],opening_time=time[first],last_time=time[last],
                   first_phase_s=_clock(rows[first])[1],last_phase_s=_clock(rows[last])[1],
                   previous_animation=span['previous_animation'],same_id_restart=span['same_id_restart'],
                   phases=phases,start_distance_m=_distance(rows[first]),active_distances_m=active_distances,
                   active_sequences=[rows[j]['sequence'] for j in active],
                   exchange_end_sequence=rows[finish]['sequence'],exchange_end_time=time[finish],
                   dealt=damage[1],taken=damage[0],hp=hp,
                   net=None if reasons else damage[1]/hp[1]-damage[0]/hp[0],
                   eligible=not reasons,reasons=reasons,round_accounted=not any(diff),
                   round_delta_dealt=diff[1],round_delta_taken=diff[0],
                   backrun_sequence=retreat['first_sequence'] if retreat else None,backrun=retreat)


def attacks(run: Path) -> list[dict]:
    run = Path(run)
    episodes = list(lines(run/'episodes.jsonl'))
    grouped = defaultdict(list)
    for row in lines(run/'human_partner/samples.jsonl'):
        state = row.get('input',{})
        if state.get('control_owner')=='human' and state.get('human_capture_phase')=='human_combat':
            grouped[state['human_round']].append(row)
    require(set(grouped)==set(range(1,len(episodes)+1)), 'unmatched human combat rounds')
    result = []
    for number,ep in enumerate(episodes,1):
        require(ep['opponent_style']=='human335_v1' and ep['episode_id'].endswith(f':D_pvp:{number}')
                and ep['terminal'] and not ep['truncated'] and ep['boundary_kind']=='death'
                and ep['final_receipt_id'].startswith(ep['episode_id']+':'), 'unclosed human bout')
        result.extend(_round(grouped[number],ep,number))
    return result
