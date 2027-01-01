"""Offline audit of the frozen partner's own clock, inputs and first-light encounters."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import os
import re
import statistics


FREE = {10000000,10020110,10020111,10020112,10020113,10020210,2020210}
ROLL = {27110,27111,27112,27113}
FIRST = 27032000


def rows(path):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def encounters(frames, decisions):
    """Near and free at onset, continuous observation through active frames and hit settlement."""
    for i, first in enumerate(frames):
        if not i or first['enemy'] != FIRST or first['elapsed'] > .10 or first['distance'] > 3:
            continue
        prev=frames[i-1]
        if (prev['enemy']==FIRST or first['own'] not in FREE
                or prev['seq']+1!=first['seq'] or first['at']-prev['at']>.075):
            continue
        window=frames[i:i+22]
        if (len(window)<22 or window[-1]['seq']-first['seq']!=21
                or any(not 0 < b['at']-a['at'] <= .075 for a,b in zip(window,window[1:]))):
            continue
        swing=[]
        for f in window:
            if f['enemy']!=FIRST or (swing and f['elapsed']<swing[-1]['elapsed']-.01):
                break
            swing.append(f)
        active=[f for f in swing if 13/30<=f['elapsed']<17/30]
        if not active:
            continue
        trace=[decisions[f['seq']] for f in window if f['seq'] in decisions]
        if not trace or len({d['round'] for d in trace})!=1:
            continue
        opportunities=[decisions[f['seq']] for f in swing
                       if f['elapsed']<13/30 and f['seq'] in decisions]
        if not opportunities:
            continue
        roll=any(f['own'] in ROLL for f in window)
        attack=any(27032000<=f['own']<27033000 for f in window)
        hit=any(b['hp']<a['hp'] for a,b in zip(window,window[1:]))
        yield dict(round=trace[0]['round'], sequence=first['seq'], distance=round(first['distance'],2),
                   own=first['own'], roll=roll, attack=attack, hp_drop=hit,
                   active_roll=any(f['own'] in ROLL and f['phase']<13/30 for f in active),
                   roll_choices=sum(d['legal'] for d in opportunities),
                   roll_requested=any(d['action']==1 for d in opportunities),
                   choices=[(d['seq']-first['seq'],d['action'],d['legal']) for d in opportunities])


def review(folder, rid):
    status=json.loads((folder/'status.json').read_text(encoding='utf8'))
    if (status['run_id']!=rid or status['phase']!='stopped' or status['os_keys']!=[]
            or status['inputs_disabled'] is not True or status['runtime']['enabled'] is not False):
        raise ValueError('only completed, released peer sessions')
    decisions={}
    for event in rows(folder/'opponent_private.jsonl'):
        if event.get('event')!='frozen_model_decision':
            continue
        if (event['run_id']!=rid or event['decision_origin']!='frozen_policy' or event['learning']
                or len(event['actual_mask'])!=28 or len(event['sampled_action'])!=3):
            raise ValueError('unexpected peer decision schema')
        seq=event['observation_sequence']
        if seq in decisions:
            raise ValueError('duplicate decision')
        decisions[seq]=dict(seq=seq,at=event['observation_at'],round=event['round_id'],
                            action=event['sampled_action'][2],legal=bool(event['actual_mask'][13]),
                            version=event['policy_version'])
    frames=[]
    for row in rows(folder/'samples.jsonl'):
        if row['mode']!='opponent' or row['external_gap'] or len(row['slots'])<2:
            continue
        own,enemy=row['slots'][:2]
        if not all(f['valid'] and f['animation_clock_observed'] for f in (own,enemy)):
            continue
        seq=row['sequence']
        if seq in decisions and abs(decisions[seq]['at']-row['read_ended'])>.001:
            raise ValueError('sample clock mismatch')
        frames.append(dict(seq=seq,at=row['read_ended'],hp=own['hp'],own=own['animation_internal_id'],
                           phase=own['animation_elapsed_seconds'],enemy=enemy['animation_internal_id'],
                           elapsed=enemy['animation_elapsed_seconds'],
                           distance=math.hypot(own['position_x']-enemy['position_x'],own['position_z']-enemy['position_z'])))
    events=list(encounters(frames,decisions))
    all_steps=list(decisions.values())
    gaps=[1000*(b['at']-a['at']) for a,b in zip(all_steps,all_steps[1:]) if a['round']==b['round']]
    return dict(run_id=rid,policy_versions=sorted({d['version'] for d in all_steps}),
                rounds=len({d['round'] for d in all_steps}),decisions=len(all_steps),
                median_interval_ms=round(statistics.median(gaps),2),observations=len(frames),
                counts=dict(Counter(k for x in events for k in ('roll','attack','hp_drop','active_roll',
                            'roll_requested','roll_choices') if x[k])),encounters=events)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('rid')
    rid=parser.parse_args().rid
    if not re.fullmatch(r'live_\d{8}T\d{6}_\d{6}Z',rid):
        raise ValueError('invalid run id')
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x40)
    root=Path(__file__).resolve().parents[2]/'runs'
    result=review(root/rid/'partner',rid)
    target=root/'peer_light_review'/(rid+'.json')
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
