"""Diagnostic sets only. No sequence numbers, outcomes or hindsight labels are policy inputs."""
from pathlib import Path
import json
from functools import lru_cache
T=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
@lru_cache(None)
def groups(version=2240):
    if version in (2237,2238,2239):
        from runs.analysis.human_feedback2240.slices40 import groups as parent_groups
        tags=dict(parent_groups(version))
    else:
        tags=latest()
    cases=read(T.parent/f'human_feedback{version+1}/offense/exchanges.json')
    attacks=[a for c in cases for a in c['attacks'] if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    for label,opp in [('roll','roll'),('rolling','rolling'),('flame',884040000)]:
        for key,cond in [('good',lambda a:a['given']>0),('bad',lambda a:a['lost']>a['given']),('windup',lambda a:a['result']=='windup')]:
            tags['vs_'+label+'_'+key]=[a['choice_seq']for a in attacks if (a['choice_foe']==opp or a['choice_foe_id']==opp) and cond(a)]
    reset=[a for g in cases for a in g['attacks']if a['side']==0 and a.get('guard')and a.get('choice_seq')]
    for k,pool in [('reset',reset),('combo',[a for a in attacks if a['choice_foe'] in ('light2','light3','light4','light5','light6')])]:
        for label,f in [('good',lambda a:a['given']>a['lost']),('bad',lambda a:a['lost']>a['given']),('zero',lambda a:a['given']==a['lost']==0)]:
            tags[k+'_'+label]=[a['choice_seq']for a in pool if f(a)]
    return tags
def latest():
    e=read(T/'defense/early_stop_summary.json')['2240']
    air=[x for x in read(T/'defense/air.json')if x['version']==2240]
    attacks=[a for e in read(T/'offense/exchanges.json') for a in e['attacks']if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    ids={r['key']:r['choice_seq']for r in attacks}
    tags=dict(run_light=e['27032200']['hurt']['seq'],run_good=e['27032200']['safe']['seq'],ordinary=e['27032000']['safe']['seq'],
        roll_catch=[],running_roll_tail=[14533],run_can=read(T/'defense/slices.json')['2240']['run_noroll_hurt'],
        jump_roll=[s for q in air for s in q['roll']],
        jump_attack=[q['commit'] for q in air if q['commit'] and q['received']],
        jump_long=[q['commit'] for q in air if q['first_seen']==10202030 and q['move']=='heavy' and q['commit'] and q['received']],
        flame_chain=read(T/'defense/context_slices.json')['2240'].get('fire_start_light_128',[]),
        # Replay probes only. Neither IDs nor outcome-specific categories feed any optimizer.
        early_l2=[8092,9056,9336,12340,14852,15677,15841,17154],early_l3=[7990,8053,9124,9232,9296,12238,12300,14812,15636],
        prior_reset=[7995,9130,14755,15642],pre_roll_wait=[5148,7968,8318,9272,5172,7092,8160,15744],pre_roll_evade=[5149,7969,8319,9273,5173,7093,8161,15745])
    tags.update({k:[ids[r]for r in x['records']if r in ids]for k,x in read(T/'offense/contrast.json')['V2240']['slices'].items() if k in ('l2_vs_jumpheavy','l3_vs_rolling','ordinary_vs_light1_early','vs_late_roll')})
    tags.update({k:[a['choice_seq']for a in attacks if cond(a)]for k,cond in [
        ('hit',lambda a:a['result']=='hit'),('recovery',lambda a:a['result']=='recovery'),('windup',lambda a:a['result']=='windup'),
        ('caught',lambda a:'recovery'in a['counter']),('rolling',lambda a:a['name']=='rolling'),
        ('running_light',lambda a:a['name']=='running_light'),('running_heavy',lambda a:a['name']=='running_heavy'),('l1',lambda a:a['name']=='light1')]})
    return tags

