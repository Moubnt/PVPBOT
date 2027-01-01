"""Read-only observed retreat execution; no success guarantee from estimates."""
import argparse,bisect,json,math,collections
from pathlib import Path


def rows(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            try:yield json.loads(line)
            except json.JSONDecodeError:continue  # live journal partial trailing line


def audit(run):
    samples=[]
    for x in rows(run/'learner/samples.jsonl'):
        own,enemy=x['slots'][:2]
        good=x.get('mode')=='combat' and not x.get('external_gap') and own.get('valid') and enemy.get('valid')
        xy=[own.get('position_x'),own.get('position_z'),enemy.get('position_x'),enemy.get('position_z')]
        distance=math.dist(xy[:2],xy[2:]) if all(isinstance(v,(float,int)) and math.isfinite(v) for v in xy) else None
        samples.append(dict(t=x['read_ended'],sequence=x['sequence'],valid=good,distance=distance,
            animation=own.get('animation_internal_id'),phase=own.get('animation_elapsed_seconds')))
    times=[x['t'] for x in samples];requests=[];opportunities=collections.Counter()
    for e in rows(run/'events.jsonl'):
        if e.get('event')!='full_tactic_decision':continue
        cue=e.get('retreat_roll_exploration');mask=e['actual_mask'];a=e['action']
        if not cue:continue
        eligible=[d for d,g in zip(cue['directions'],cue['geometry_eligible']) if g and mask[d] and mask[9] and mask[13]]
        for d in eligible:opportunities[d]+=1
        if a[2]!=1 or a[0] not in [3,6,7]:continue
        i=bisect.bisect_left(times,e['at']);start=None
        for j in range(max(1,i-1),len(samples)):
            x=samples[j];prev=samples[j-1]
            if x['t']>e['at']+.55:break
            if x['t']<e['at']-.01 or not x['valid']:continue
            fresh=prev['animation']!=x['animation'] or (x['phase'] is not None and prev['phase'] is not None and x['phase']<prev['phase']-.005)
            if x['animation'] in [27110,27111,27112,27113] and fresh:
                start=j;break
        result=dict(action_id=e['action_id'],direction=a[0],at=e['at'],eligible_selected=a[0] in eligible,
            projected_distance_m=cue['predicted_distance_m'][cue['directions'].index(a[0])],actual_roll=False)
        if start is not None:
            ss=[samples[start]]
            for x in samples[start+1:]:
                if x['t']-ss[0]['t']>.85 or not x['valid'] or x['t']-ss[-1]['t']>.075:break
                if x['animation']!=ss[0]['animation'] or (x['phase'] is not None and ss[-1]['phase'] is not None and x['phase']<ss[-1]['phase']-.005):break
                ss.append(x)
            distances=[x['distance'] for x in ss if x['distance'] is not None]
            result.update(actual_roll=True,roll_sequence=ss[0]['sequence'],start_distance_m=ss[0]['distance'],
                observed_seconds=ss[-1]['t']-ss[0]['t'],last_roll_distance_m=ss[-1]['distance'],
                max_roll_distance_m=max(distances) if distances else None,observed_beyond4=bool(distances and max(distances)>4))
        requests.append(result)
    observed={x['roll_sequence']:x for x in requests if x['actual_roll']}
    return dict(run=str(run),decision_tick_opportunities=dict(opportunities),
        note='Opportunity counts are decision ticks, not independent attacks. Selected requests mix policy and exploration; no branch success or learning attribution. Actual rolls deduplicated by onset sequence.',
        requests=requests,actual_rolls=len(observed),actual_beyond4=sum(x['observed_beyond4'] for x in observed.values()),
        eligible_requests=sum(x['eligible_selected'] for x in requests),
        eligible_actual_rolls=sum(x['eligible_selected'] for x in observed.values()),
        eligible_actual_beyond4=sum(x['eligible_selected'] and x['observed_beyond4'] for x in observed.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.run);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print({k:v for k,v in result.items() if k not in ['requests','note']})
