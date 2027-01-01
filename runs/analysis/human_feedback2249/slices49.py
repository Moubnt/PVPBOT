"""Diagnostic sets only. No sequence numbers, outcomes or hindsight labels are policy inputs."""
from pathlib import Path
import json
from functools import lru_cache
T=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
@lru_cache(None)
def groups(version=2248):
    if version in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247):
        from runs.analysis.human_feedback2248.slices48 import groups as parent_groups
        tags={k:x for k,x in parent_groups(version).items()if not k.startswith('return_')}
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
    for label,rows in {
       'jump_loss':[a for a in attacks if str(a['choice_foe']).startswith('jump') and a['lost']>a['given']],
       'damaging_heavy':[a for a in attacks if a['name']=='running_heavy' and a['given']>0],
       'damaging_running':[a for a in attacks if a['name']=='running_light' and a['given']>0],
       'good_rolling':[a for a in attacks if a['name']=='rolling' and a['given']>a['lost']],
       'bad_rolling':[a for a in attacks if a['name']=='rolling' and a['given']<a['lost']],
       'good_interrupt':[a for a in attacks if a['choice_foe']=='light1' and a['given']>a['lost']],
       'late_rolling':[a for a in attacks if a['choice_foe']=='rolling' and a['lost']>a['given']],
       'late_sword':[a for a in attacks if a['choice_foe']=='light1' and a['lost']>a['given']],
       'counter_roll':[a for a in attacks if a['choice_foe']=='roll' and a['given']>a['lost']],
       'pressure_loss':[a for a in attacks if a['given']<a['lost'] and a['name']=='light2']
    }.items(): tags[label]=[a['choice_seq'] for a in rows]
    # Diagnostics only. Include actual animation transitions and preserve priority of valid counters.
    for label,condition in [
        ('dash_chase',lambda a:a['name']=='rolling' and a['choice_foe_id']==27032200),
        ('dash_chase_paid',lambda a:a['name']=='rolling' and a['choice_foe_id']==27032200 and a['given']>a['lost']),
        ('other_chase',lambda a:a['name']=='rolling' and a['choice_foe_id']!=27032200),
        ('other_chase_paid',lambda a:a['name']=='rolling' and a['choice_foe_id']!=27032200 and a['given']>a['lost']),
        ('heavy_chase',lambda a:a['name']=='running_heavy' and a['choice_foe']=='roll'),
        ('other_heavy',lambda a:a['name']=='running_heavy' and a['choice_foe']!='roll'),
        ('chain_hurt',lambda a:a['name'] in ('light3','light4') and a['lost']>a['given']),
        ('chain_won',lambda a:a['name'] in ('light3','light4') and a['given']>a['lost'])]:
        tags[label]=[a['choice_seq'] for a in attacks if condition(a)]
    # Evidence for diagnostics only. No change to the opportunity set or to gradients.
    if version>=2243:
        for event in read(T/'defense/roll_recovery.json')['rows']:
            if event['version']!=version: continue
            j=event['detail'] if event['choice'] else event['first']
            family="rush" if event["cue"] in (27032200,27032210) else "regular"
            band="close" if j['d']<2.5 else "mid" if j['d']<3.5 else "far"
            tag='return_'+family+'_'+band+('_chose' if event['choice'] else '_waited')
            tags.setdefault(tag,[]).append(j['s'])
    fire=[x for x in read(T/'defense/cross_fire.json')['records']if x['v']==version]
    tags['both_first']=[x['first']for x in fire]
    tags['both_light']=[x['choice']for x in fire if x['action']==2]
    tags['both_avoid']=[x['choice']for x in fire if x['action']==1]
    tags['both_window']=[k for x in fire for k,a,z in x['steps'] if 2 in z and 1 not in z]
    tags['rush_light_loss']=[q['choice_seq']for q in attacks if q['choice_foe_id']==27032200 and q['name']=='light1' and q['given']<q['lost']]
    tags['rush_light_win']=[q['choice_seq']for q in attacks if q['choice_foe_id']==27032200 and q['name']=='light1' and q['given']>q['lost']]
    tags.update(read(T/'chain/slices.json').get(str(version),{}))
    return tags
def latest():
    e=read(T/'defense/early_stop_summary.json')['2248']
    air=[x for x in read(T/'defense/air.json')if x['version']==2248]
    attacks=[a for e in read(T/'offense/exchanges.json') for a in e['attacks']if a['side']==0 and a.get('choice_seq') and not a.get('guard')]
    ids={r['key']:r['choice_seq']for r in attacks}
    tags=dict(run_light=e['27032200']['hurt']['seq'],run_good=e['27032200']['safe']['seq'],ordinary=e['27032000']['safe']['seq'],
        roll_catch=[a['choice_seq'] for a in attacks if a['name']in ('light1','running_heavy') and 'roll' in a['counter'] and a['given']],running_roll_tail=[],run_can=read(T/'defense/slices.json')['2248'].get('run_noroll_hurt',[]),
        jump_roll=[s for q in air for s in q['roll']],
        jump_attack=[q['commit'] for q in air if q['commit'] and q['received']],
        jump_long=[q['commit'] for q in air if q['first_seen']==10202030 and q['move']=='heavy' and q['commit'] and q['received']],
        flame_chain=[r['origin']['n']for r in read(T/'offense/pressure.json')['2248']['flame']],
        flame_first=[r['choices'][0]for r in read(T/'offense/pressure.json')['2248']['flame'] if r['choices']],
        actual_catch=[a['choice_seq']for a in attacks if 'recovery' in a['counter']],
        vs_rolling_clean=read(T/'defense/context_slices.json')['2248'].get('rollattack_clean_loss',[]))
    tags.update({k:[ids[r]for r in x['records']if r in ids]for k,x in read(T/'offense/contrast.json')['V2248']['slices'].items() if k in ('l2_vs_jumpheavy','l3_vs_rolling','ordinary_vs_light1_early','vs_late_roll')})
    tags.update({k:[a['choice_seq']for a in attacks if cond(a)]for k,cond in [
        ('hit',lambda a:a['result']=='hit'),('recovery',lambda a:a['result']=='recovery'),('windup',lambda a:a['result']=='windup'),
        ('caught',lambda a:'recovery'in a['counter']),('rolling',lambda a:a['name']=='rolling'),
        ('running_light',lambda a:a['name']=='running_light'),('running_heavy',lambda a:a['name']=='running_heavy'),('l1',lambda a:a['name']=='light1')]})
    return tags

