"""Diagnostic sets only. No sequence numbers, outcomes or hindsight labels are policy inputs."""
from pathlib import Path
import json
from functools import lru_cache
T=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
@lru_cache(None)
def groups(version=2239):
    if version in (2237,2238):
        from runs.analysis.human_feedback2239.slices39 import groups as parent_groups
        tags=dict(parent_groups(version))
    else:
        tags=latest()
    cases=read(T.parent/f'human_feedback{version+1}/offense/exchanges.json')
    attacks=[a for c in cases for a in c['attacks'] if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    for label,opp in [('roll','roll'),('rolling','rolling'),('flame',884040000)]:
        for key,cond in [('good',lambda a:a['given']>0),('bad',lambda a:a['lost']>a['given']),('windup',lambda a:a['result']=='windup')]:
            tags['vs_'+label+'_'+key]=[a['choice_seq']for a in attacks if (a['choice_foe']==opp or a['choice_foe_id']==opp) and cond(a)]
    return tags
def latest():
    e=read(T/'defense/early_stop_summary.json')['2239']
    air=[x for x in read(T/'defense/air.json')if x['version']==2239]
    attacks=[a for e in read(T/'offense/exchanges.json') for a in e['attacks']if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    ids={r['key']:r['choice_seq']for r in attacks}
    tags=dict(run_light=e['27032200']['hurt']['seq'],run_good=e['27032200']['safe']['seq'],ordinary=e['27032000']['safe']['seq'],
        roll_catch=[10810,13778,21360],run_can=read(T/'defense/slices.json')['2239']['run_noroll_hurt'],
        jump_roll=[s for q in air for s in q['roll']],
        jump_attack=[q['commit'] for q in air if q['commit'] and q['received']],
        jump_long=[q['commit'] for q in air if q['first_seen']==10202030 and q['move']=='heavy' and q['commit'] and q['received']],
        flame_chain=[5058,6555,7999,10262,11748,13615,15317,18718,20882])
    tags.update({k:[ids[r]for r in x['records']if r in ids]for k,x in read(T/'offense/contrast.json')['V2239']['slices'].items() if k in ('l2_vs_jumpheavy','l3_vs_rolling','ordinary_vs_light1_early','vs_late_roll')})
    tags.update({k:[a['choice_seq']for a in attacks if cond(a)]for k,cond in [
        ('hit',lambda a:a['result']=='hit'),('recovery',lambda a:a['result']=='recovery'),('windup',lambda a:a['result']=='windup'),
        ('caught',lambda a:'recovery'in a['counter']),('rolling',lambda a:a['name']=='rolling'),
        ('running_light',lambda a:a['name']=='running_light'),('running_heavy',lambda a:a['name']=='running_heavy'),('l1',lambda a:a['name']=='light1')]})
    return tags

