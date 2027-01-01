"""Collect fixed out-of-fold reruns. This is development evidence, not a win forecast."""
from pool48 import *
from statistics import mean
def decide():
    rows=[];stats=[]
    files={n:sha(T/n)for n in ('calibration48.py','delayed48.py','held_odds_0.json','held_odds_1.json','gate_2.json','continuation48.py','continuation_0.json','continuation_1.json','chain/slices.json','quarantine.json','backbone.json','slices48.py','local48.py','precision48.py','roll48.py','space48.py','window48.py','window.npy','window.json','day/index.json','day48.py','selective48.py','focused48.py','offense/resolved_followups.json','defense/second_window.json','defense/cross_fire.json','screen.json','screen48.py','defense/roll_recovery.json','defense/air.json','defense/early_stop_summary.json','offense/exchanges.json','offense/contrast.json','offense/run_pressure.json','defense/branches_by_threat.json')}
    for stage,program in [('robust','robust48.py'),('joint','joint48.py')]:
        local=[]
        for i in range(2):
            src=T/f'{stage}_{i}.json'
            d=read(src);files[src.name]=sha(src); files[program]=sha(T/program)
            assert d['code']==sha(T/program) and d['base']==sha(T/'base48.py') and d['pool']==sha(T/'pool.json')
            for part,hashval in d.get('states',{}).items():
                assert sha(T/'development'/part)==hashval
            local.extend(dict(stage=stage,**x) for x in d['rows'])
        rows.extend(local)
        for key in sorted({(r['mode'],r['step'],r['role']) for r in local}):
            arr=[r for r in local if (r['mode'],r['step'],r['role'])==key]
            ids={(x['version'],x['game'])for x in arr}
            expected={(r['version'],r['local']) for r in read(T/'pool.json')['episodes'] if r['version']>=2237 and key[2] in r}
            assert len(arr)==len(ids) and ids==expected,(stage,key,ids^expected)
            stats.append(dict(stage=stage,mode=key[0],step=key[1],side=key[2],n=len(arr),positive=sum(x['near']>0 for x in arr),
                **{k:mean(r[k] for r in arr if r[k]!=None) if any(r[k]!=None for r in arr)else None for k in ('A','near','gain','loss','roll','drift')}))
    import sys
    mode=sys.argv[1]
    cal,guard=mode.removeprefix('m_').split('_')
    assert guard in ('slight','guarded','middle')
    assert cal in ('gentle','steady','paired','soft','retain','timed','patient')
    selected=[r for r in stats if r['mode']==mode and r['step']==3]
    assert len(selected)==2 and {r['side']:r['n'] for r in selected}==dict(host=132,human=126)
    code,epochs=('selective48.py' if cal=='retain' else 'patient48.py' if cal=='patient' else 'focused48.py'),2300
    stage='joint'
    assert read(T/'joint_0.json')['backbone']==read(T/'joint_1.json')['backbone']==read(T/'backbone.json')['name'] in ('cover','motion','interval','diverse','recent','follow')
    assert stage==read(T/'screen.json')['models'][mode]['stage']
    assert read(T/'screen.json')['code']==sha(T/'screen48.py')
    assert all(sha(T/k)==v for k,v in read(T/'screen.json')['inputs'].items())
    choose(0.8)
    save(T/'cross.json',dict(rows=rows,summary=stats,code=sha(T/'train48.py'),sources=files,
        credit_sha=sha(T/'credit48.py'),robust_sha=sha(T/'robust48.py'),dataset=sha(T/'batch.json'),
        scope='Two grouped folds on the latest 132, including both halves. Development comparisons only, not independent final testing.'))
    save(T/'selection.json',dict(mode=read(T/f'{stage}_0.json')['backbone'],steps=3,fraction=0.50,history=0.8,base_code=sha(T/'base48.py'),
        calibration=cal,comparison=mode,helpers={k:sha(T/k)for k in ['delayed48.py','calibration48.py','continuation48.py','patient48.py','selective48.py','focused48.py','local48.py','precision48.py','credit48.py','robust48.py','roll48.py','train48.py','base48.py']},roll=guard,roll_steps=1250,roll_code=sha(T/'roll48.py'),roll_evidence=sha(T/'window.json'),
        roll_reproduction=sha(T/'development'/f'roll_2_{guard}.pt'),calibration_code=sha(T/code),trainer=code,epochs=epochs,evidence=sha(T/'space.json'),
        reproduction=sha(T/'development'/f'local_2_{cal}.pt'),
        cross_sha=sha(T/'cross.json'),reason='Screen on held-out responses to threats, preserve known successful choices and track short and longer horizon alignment. Full refit checked separately for lost counters.'))
    print(selected)
if __name__=='__main__':decide()
