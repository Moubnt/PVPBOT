"""Reconcile scoreboards, compact per-exchange diagnostics and paired robustness checks."""
from pathlib import Path
import hashlib,json,csv
from collections import Counter,defaultdict
import numpy as np
T=Path(__file__).resolve().parent
D=T.parent/'v2253_trial02_recap/diagnose'
H=T.parent/'human_restart'
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def matched(n):
    denom=len(n)
    return dict(n=denom,hits=sum(int(x['damage'])>0 for x in n),taken=sum(int(x['damage']) for x in n),
        eligible=sum(bool(x['first_roll_eligible'])for x in n),
        selected=sum(bool(x['roll_selected'])for x in n),
        no_roll_hit=sum(not x['first_roll_eligible'] and int(x['damage'])>0 for x in n))
def validate():
    x=get(T/'cross.json')
    assert x['code']==sha(T/'train54.py') and x['choose']==sha(T/'choose54.py')
    assert x['basis']==[sha(T/f'cv{i}.json')for i in range(2)]
    summary={}
    method=x['mode']
    for recipe in x['table']:
        r=[d for d in x['rows'] if d['mode']==recipe]
        pair=defaultdict(set)
        byversion=defaultdict(list)
        for d in r:
            pair[d['group'],d['groupid']].add(d['fold'])
            if d['role']=='host':byversion[d['version']].append(d['score'])
        assert all(len(k)==1 for k in pair.values()) and len(pair)==269 and len(r)==457
        assert sum(map(len,byversion.values()))==198
        # Same version, same opponent are correlated. Resample version means
        # as an uncertainty diagnostic only, not as independent new PvP.
        a=np.array([np.mean(v) for k,v in sorted(byversion.items())if k!=2253])
        rng=np.random.default_rng(2254)
        means=rng.choice(a,(5000,len(a))).mean(1)
        summary[recipe]=dict(versions=len(a),positive=int((a>0).sum()),mean=float(a.mean()),
                omit_one_min=float(((a.sum()-a)/(len(a)-1)).min()),
                spread=np.quantile(means,[.025,.975]).tolist())
    incoming=rows(D/'incoming.csv')
    combat={}
    for k,field,n,cnt,dam in [('跑轻','onset_distance',38,8,2400),('跳重','approach_distance',43,19,6717),('滚攻','onset_distance',52,34,8422)]:
        hits=[r for r in incoming if r['attack']==k]
        z=matched(hits)
        assert (z['n'],z['hits'],z['taken'])==(n,cnt,dam)
        combat[k]=dict(all=z,by_block=[matched([r for r in hits if int(r['batch'])==i])for i in (1,2)])
        if k=='滚攻':continue
        premature='active_attack_first250' if k=='跑轻' else 'active_attack_approach'
        combat[k]['action']=matched([r for r in hits if r[premature]])
        combat[k]['other']=matched([r for r in hits if not r[premature]])
        ranges={}
        for lower in (5,6,7):
            sub=[r for r in hits if r[field] and float(r[field])>=lower]
            ranges[f'over_{lower}']=dict(all=matched(sub),action=matched([r for r in sub if r[premature]]),
                rest=matched([r for r in sub if not r[premature]]))
        combat[k]['ranges']=ranges
    assert len(incoming)==133
    stats=[]
    for b in [1,2]:
        name=f'next_v2253_0{b}'
        trial=H/'human'/name
        episodes=[json.loads(l) for l in (T.parents[1]/'live'/('human_restart_v2253_'+name)/'episodes.jsonl').read_bytes().splitlines()]
        res=get(trial/'result.json')
        assert [e['outcome']for e in episodes]==res['outcomes']
        assert get(trial/'release.json')['peer_verified'] and not res['updates']
        for i,e in enumerate(episodes,1):
            cases=[r for r in incoming if int(r['batch'])==b and int(r['game'])==i]
            stats.append(dict(batch=b,game=i,outcome=e['outcome'],dealt=e['damage_dealt'],taken=e['damage_taken'],
                types={k:matched([z for z in cases if z['attack']==k])for k in combat}))
    assert sum(g['dealt']-g['taken'] for g in stats)==7253
    answer=dict(stats=stats,combat=combat,methods=summary,source=sha(D/'incoming.csv'),cross=sha(T/'cross.json'),
        note='Comparison selected using these development sets. Cases are linked to observed attacks, not retroactive labels.')
    (T/'sensitivity.json').write_text(json.dumps(answer,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    print(summary)
if __name__=='__main__':validate()
