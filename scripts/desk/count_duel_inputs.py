"""Count choices and physically confirmed cancels by round on either node, without taking control."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import argparse
import json


def measure(path):
    games = defaultdict(Counter)
    times = defaultdict(list)
    completed = set()
    for line in path.open('rb'):
        if b'full_tactic_decision' in line:
            event=json.loads(line)
            if event.get('event')!='full_tactic_decision':continue
            episode=event['action_id'].rsplit(':a',1)[0]
            mask=event.get('conditional_tactic_mask') or []
            choice=event['action'][2]
            games[episode]['decisions']+=1
            if len(mask)>2 and mask[0] and mask[2]:
                games[episode]['light_or_wait']+=1
                games[episode]['selected_light']+=int(choice==2)
            if choice==10:games[episode]['selected_guard_reset']+=1
            tick=event.get('at',event.get('sampled_at'))
            if isinstance(tick,(float,int)):times[episode].append(tick)
        elif b'guard_reset_light_completed' in line:
            event=json.loads(line)
            if event.get('event')!='guard_reset_execution_observation':continue
            row=event['record']
            own=row.get('source') or {}
            light=row.get('new_light') or {}
            if not (row.get('event')=='guard_reset_light_completed' and row.get('status')=='completed'
                    and row.get('guard_observed') and row.get('light_pressed')
                    and row.get('sampled_action_unchanged') and own.get('actor_id') is not None
                    and light.get('actor_id')==own['actor_id'] and light.get('kind')=='light1'
                    and (light.get('clock') or {}).get('animation_id')==27032000):continue
            request=row['request_id']
            if request in completed:continue
            completed.add(request)
            episode=request.rsplit(':a',1)[0]
            games[episode]['confirmed_reset_after_'+str(own.get('source_animation_id'))]+=1
    for episode,clock in times.items():
        intervals=[b-a for a,b in zip(clock,clock[1:]) if 0<b-a<=.4]
        if intervals:games[episode]['decision_interval_median_ms']=round(1000*median(intervals),2)
    return dict(games)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(measure(args.events),ensure_ascii=False),encoding='utf-8')
