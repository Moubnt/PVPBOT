"""Additional frozen-exam evidence for the desk. No rewards or selection decisions."""
from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path


def supplement(review):
    """Allow a running desk with an older review module to finish without restarting."""
    from . import tactical_review as t
    run=Path(review['exam']).parent.parent
    games={g['episode']:g for g in review['games']}
    if not games or any(g.get('source_run') or not g['accounted'] for g in games.values()):
        return {}
    groups={key:[] for key in games}
    records={key:{} for key in games}
    for row in t.rows(run/'transitions.jsonl'):
        if row.get('event')=='transition' and row['before']['episode_id'] in groups:
            groups[row['before']['episode_id']].append(row)
    with (run/'events.jsonl').open('rb') as handle:
        for line in handle:
            if b'full_tactic_confirmation' not in line or b'attack_animation_confirmed' not in line:
                continue
            event=json.loads(line)
            if event.get('event')=='full_tactic_confirmation':
                collect_heavy(records,event['record'])
    need={int(f['sample_id'].rsplit(':',1)[1]):f['sample_id'] for ep,g in games.items()
          if g['first_light_whiff_hits'] for row in groups[ep] for f in (row['before'],)}
    positions={}
    if need:
        for sample in t.rows(run/'learner/samples.jsonl'):
            if sample['sequence'] not in need or sample['external_gap']:
                continue
            pair=tuple((p['position_x'],p['position_z']) for p in sample['slots'][:2] if p['valid'])
            if len(pair)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for xy in pair for x in xy):
                positions[need[sample['sequence']]]=pair
    extras={}
    for ep,group in groups.items():
        frames=[x['before'] for x in group]
        if not group or frames[0]['sampled_at']!=games[ep]['start'] or group[-1]['after']['sampled_at']!=games[ep]['end']:
            return {}
        damage=[h for row in group for h in row['hp_events'] if h['kind']=='damage' and h['scope']=='combat']
        escapes=t.retreats(frames,positions,'self') if games[ep]['first_light_whiff_hits'] else []
        extras[ep]=dict(own_running_heavies=running_heavies(group,records[ep].values()),
                        backrun_first_hits=backrun_hits(frames,positions,escapes,games[ep]['first_light_whiff_hits'],damage))
    return extras


def collect_heavy(records,r):
    if (r.get('event')=='attack_animation_confirmed' and r.get('status')=='attack_animation_confirmed'
            and (r.get('result_clock') or {}).get('animation_id')==27032210):
        episode=r['action_id'].rsplit(':a',1)[0]
        if episode in records:
            records[episode][r['action_id']]=r


def backrun_hits(frames, positions, escapes, first_hits, damage):
    """A measured outward run followed by a verified clean R1 on the same whiff."""
    tm=[f['sampled_at'] for f in frames]
    result=[]
    for hit in first_hits:
        if hit['own_animation']!=27032000:
            continue
        end=bisect_right(tm,hit['hit'])-1
        for lo,hi,kind in reversed(escapes):
            if kind!='后跑' or not 0<=hit['decision']-tm[hi]<=1.2:
                continue
            if not tm[lo]<hit['miss_observed_at']<=hit['hit'] or end<hi:
                continue
            if any(not f['valid'] or f['external_gap'] or not positions.get(f['sample_id'])
                   or not f['self_animation_clock']['observed']
                   or f['self_animation_clock']['internal_id'] in (27110,27111,27112,27113)
                   or (k>lo and not 0<tm[k]-tm[k-1]<=.10)
                   for k in range(lo,end+1) for f in (frames[k],)):
                continue
            if any(h['actor']=='self' and tm[lo]<=h['interval_start']<=hit['hit'] for h in damage):
                continue
            if any(f['self_animation_clock']['internal_id'] in range(27032000,27033000)
                   for f in frames[hi:bisect_left(tm,hit['attack_start'])]):
                continue
            start,finish=[positions[frames[k]['sample_id']] for k in (lo,hi)]
            result.append(dict(action_id=hit['action_id'],run_start=tm[lo],run_end=tm[hi],
                        separation_gain_m=round(math.dist(*finish)-math.dist(*start),2),
                        hit=hit['hit'],damage=hit['damage'],pressed_after_miss=hit['pressed_after_miss']))
            break
    return result


def running_heavies(group, confirmed):
    """Only confirmed running R2s. Recovery ends at the first interruption or gap."""
    from . import tactical_review as t
    frames=[x['before'] for x in group]
    index={f['sampled_at']:k for k,f in enumerate(frames)}
    costs={a['decision_action_id']:a['status'] for row in group
           for a in row.get('combat_preference_audit') or ()
           if a['kind']=='attack_whiff' and a['status']!='pending'}
    result=[]
    for record in confirmed:
        aid=record['action_id']
        i=index.get(record['observed_at'])
        status=costs.get(aid,'unknown')
        hurt=0
        if status=='whiff' and i is not None:
            previous=None
            for k in range(i,len(group)):
                frame=frames[k]
                clock=frame['self_animation_clock']
                if (not frame['valid'] or frame['external_gap'] or not clock['observed']
                        or clock['internal_id']!=27032210 or (previous is not None and
                        (t.restart(previous,clock) or frame['sampled_at']-frames[k-1]['sampled_at']>.10))):
                    break
                previous=clock
                if t.classify(clock)[0]!='after_last_attack_window':
                    continue
                after=group[k]['after']
                if (after['external_gap'] or not after['valid']
                        or not 0<after['sampled_at']-frame['sampled_at']<=.1):
                    break
                hurt+=sum(h['amount'] for h in group[k]['hp_events']
                          if h['actor']=='self' and h['kind']=='damage' and h['scope']=='combat'
                          and frame['sampled_at']-.005<=h['interval_start']<=after['sampled_at'])
        result.append(dict(action_id=aid,start=record['observed_at'],status=status,
                           recovery_damage_observed=hurt))
    return result
