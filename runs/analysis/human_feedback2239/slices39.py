"""Diagnostic sets only. No sequence numbers, outcomes or hindsight labels are policy inputs."""
from pathlib import Path
import json
from functools import lru_cache
T=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
@lru_cache(None)
def groups(version=2238):
    if version==2237:
        from runs.analysis.human_feedback2238.slices38 import groups as parent_groups
        return parent_groups()
    assert version==2238
    e=read(T/'defense/early_stop_summary.json')['2238']
    air=[x for x in read(T/'defense/air.json')if x['version']==2238]
    attacks=[a for e in read(T/'offense/exchanges.json') for a in e['attacks']if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    ids={r['key']:r['choice_seq']for r in attacks}
    tags=dict(run_light=e['27032200']['hurt']['seq'],run_good=e['27032200']['safe']['seq'],ordinary=e['27032000']['safe']['seq'],
        roll_catch=[3098,5399,15907],run_can=[5303,6912,9035,10816,14276,6637,7125,10497,19618],
        jump_roll=[s for q in air for s in q['roll']],
        jump_attack=[q['commit'] for q in air if q['commit'] and q['received']],
        jump_long=[q['commit'] for q in air if q['first_seen']==10202030 and q['move']=='heavy' and q['commit'] and q['received']],
        jump_late=[3796,5552,19255,20920],jump_early=[])
    tags.update({k:[ids[r]for r in x['records']if r in ids]for k,x in read(T/'offense/contrast.json')['V2238']['slices'].items() if k in ('l2_vs_jumpheavy','l3_vs_rolling','ordinary_vs_light1_early','vs_late_roll')})
    tags.update({k:[a['choice_seq']for a in attacks if cond(a)]for k,cond in [
        ('hit',lambda a:a['result']=='hit'),('recovery',lambda a:a['result']=='recovery'),('windup',lambda a:a['result']=='windup'),
        ('caught',lambda a:'recovery'in a['counter']),('rolling',lambda a:a['name']=='rolling'),
        ('running_light',lambda a:a['name']=='running_light'),('running_heavy',lambda a:a['name']=='running_heavy'),('l1',lambda a:a['name']=='light1')]})
    return tags

