"""Diagnostic sets only. No sequence numbers, outcomes or hindsight labels are policy inputs."""
from pathlib import Path
import json
from functools import lru_cache
T=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
@lru_cache(None)
def groups(version=2242):
    if version in (2237,2238,2239,2240,2241):
        from runs.analysis.human_feedback2242.slices42 import groups as parent_groups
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
    rush=read(T/'offense/run_pressure.json')[str(version)]['incidents']
    tags['rush_roll']=[k for q in rush for k in q['roll_choice']]
    tags['rush_wait']=[q['first']for q in rush if q['first'] and q['waited'] and q['roll_choice']]
    tags['rush_early']=[q['first']for q in rush if q['first'] and not q['hp'] and q['mark']=='light1']
    tags['rush_late']=[q['commit']for q in read(T/'defense/branches_by_threat.json')if q['version']==version and q['first_seen']==27032200 and q['during'] and q['commit'] and q['action'][2]==2 and q['stop_confirmed']]
    return tags
def latest():
    e=read(T/'defense/early_stop_summary.json')['2242']
    air=[x for x in read(T/'defense/air.json')if x['version']==2242]
    attacks=[a for e in read(T/'offense/exchanges.json') for a in e['attacks']if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    ids={r['key']:r['choice_seq']for r in attacks}
    tags=dict(run_light=e['27032200']['hurt']['seq'],run_good=e['27032200']['safe']['seq'],ordinary=e['27032000']['safe']['seq'],
        roll_catch=[1014326,1015572],running_roll_tail=[],run_can=read(T/'defense/slices.json')['2242']['run_noroll_hurt'],
        jump_roll=[s for q in air for s in q['roll']],
        jump_attack=[q['commit'] for q in air if q['commit'] and q['received']],
        jump_long=[q['commit'] for q in air if q['first_seen']==10202030 and q['move']=='heavy' and q['commit'] and q['received']],
        flame_chain=[r['origin']['n']for r in read(T/'offense/pressure.json')['2242']['flame']],
        flame_first=[r['choices'][0]for r in read(T/'offense/pressure.json')['2242']['flame'] if r['choices']],
        actual_catch=[a['choice_seq']for a in attacks if 'recovery' in a['counter']],
        vs_rolling_clean=read(T/'defense/context_slices.json')['2242'].get('rollattack_clean_loss',[]))
    tags.update({k:[ids[r]for r in x['records']if r in ids]for k,x in read(T/'offense/contrast.json')['V2242']['slices'].items() if k in ('l2_vs_jumpheavy','l3_vs_rolling','ordinary_vs_light1_early','vs_late_roll')})
    tags.update({k:[a['choice_seq']for a in attacks if cond(a)]for k,cond in [
        ('hit',lambda a:a['result']=='hit'),('recovery',lambda a:a['result']=='recovery'),('windup',lambda a:a['result']=='windup'),
        ('caught',lambda a:'recovery'in a['counter']),('rolling',lambda a:a['name']=='rolling'),
        ('running_light',lambda a:a['name']=='running_light'),('running_heavy',lambda a:a['name']=='running_heavy'),('l1',lambda a:a['name']=='light1')]})
    return tags

