"""Test integrity and strict actor-side agreement on materialized V2250 data."""
from cache51 import *
from copy import deepcopy

def run():
    assert __debug__
    pool=read(T/'pool.json')
    assert sha(T/'pool.json')==(T/'READY51').read_text().strip()
    rows=dataset()
    bad=0
    for key,value in [('training',True),('manual_examples',True),('projection',True),('old_ppo_replays',1)]:
        try:validate_card(dict(pool,**{key:value}))
        except AssertionError:bad+=1
    for key,value in [('result','wrong'),('version',2249),('group','another'),('round_id',2),('dealt',-1),('taken',-1)]:
        fresh=deepcopy(pool)
        fresh['episodes'][0][key]=value
        try:validate_card(fresh)
        except AssertionError:bad+=1
    for side in ROLES:
        for key,value in [('sha','changed'),('whitelist_sha','changed'),('net_hp',-9999)]:
            game=deepcopy(pool['episodes'][0])
            game[side][key]=value
            try:load_sample(game,side)
            except AssertionError:bad+=1
    assert bad==16
    allsteps=sum(len(d['seq']) for d in rows if d['side']=='host')
    t=T/'mirror/evidence.jsonl'
    examples=[json.loads(x) for x in t.read_bytes().splitlines()]
    for row in rows:
        if row['side']=='host':continue
        evidence=[e for e in examples if e['game']==row['game']]
        assert [e['seq'] for e in evidence]==row['seq'][row['j']].tolist()
        assert [e['action'] for e in evidence]==row['a'].tolist()
        for e in evidence:
            assert e['max_deg']<=15 and e['max_phase_s']<=.072 and e['max_clock_s']<=.056
            assert e['max_m']<=(.12 if e['target'] else .075)
            assert e['lag_delta_s']<=.052
    fields=['max_deg','max_phase_s','max_m','lag_delta_s','max_clock_s']
    result=dict(pool=sha(T/'pool.json'),episodes=len(set(r['episode']for r in rows)),steps=allsteps,negative_checks=bad,evidence=len(examples),
                maxima={k:max(e[k] for e in examples)for k in fields},
                tactics_by_target={str(k):sum(e['target']==k for e in examples) for k in set(e['target'] for e in examples)})
    (T/'integrity51.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')
    print(result)
if __name__=='__main__':run()
