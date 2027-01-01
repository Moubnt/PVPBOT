"""Independent consistency check for the selected paired experiment and artifacts."""
import hashlib, json, collections
from pathlib import Path
import numpy as np
T=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    card=read(T/'batch.json')
    fit=read(T/'trial01/fit.json')
    comp=read(T/'cross.json')
    rows=comp['rows']
    for file,hashval in comp['sources'].items():assert sha(T/file)==hashval
    assert len(rows)==len({(x['stage'],x['mode'],x['step'],x['role'],x['version'],x['game'])for x in rows})
    for x in rows:assert (x['fold']==0)==(x['game']in (1,3,5,8,10,11))
    traces=[json.loads(r)for r in (T/'mirror/evidence.jsonl').read_bytes().splitlines()]
    trace={(x['tag'],x['game'],x['seq']):x for x in traces}
    assert len(trace)==len(traces)==read(T/'mirror/verification.json')['summary']['accepted']
    used=set();counts=collections.Counter()
    for e in card['episodes']:
        source=T.parent/card['sources'][e['group']]['batch']
        parent=next(x for x in read(source)['episodes'] if e['episode']==x['episode'])
        if 'host'in e:
            assert parent['host']==e['host'] and e['version']in (2237,2238,2239,2240,2241,2242,2243,2244)
            counts['host']+=e['host']['n']
        if 'human'not in e:continue
        data=e['human']
        path=source.parent/'batches'/parent['human']['name']
        assert sha(path)==data['original_sha']
        with np.load(path,allow_pickle=False)as old,np.load(T/'batches'/data['name'],allow_pickle=False)as box:
            for k in ('r','adv','ret','seq','v'):assert np.array_equal(box[k],old[k])
            ids=np.searchsorted(old['j'],box['j'])
            for k in ('j','x','m','a','mass'):assert np.array_equal(box[k],old[k][ids])
            for n,a in zip(box['seq'][box['j']],box['a'],strict=True):
                key=e['group'],e['local'],int(n)
                t=trace[key]
                assert key not in used and t['action']==a.tolist()
                assert t['model_version'] not in ('2237','2238','2239','2240','2241','2242','2243','2244') and e['group']!='next_v'+str(t['model_version'])+'_01'
                assert t['max_m']<=.1201 and t['max_deg']<=15.001
                used.add(key)
            counts['human']+=len(ids)
    assert used==set(trace) and fit['samples']==dict(counts)
    diffs={}
    mode=read(T/'selection.json')['comparison']
    assert mode.removeprefix('m_')==fit['local_kind']+'_'+fit['roll_kind']
    path='combo' if fit['local_trainer']=='focused45.py' else 'refine' if mode.startswith('m_') else 'joint'
    assert fit['local_code']==sha(T/fit['local_trainer']) and fit['local_evidence']==sha(T/'space.json')
    assert sha(T/'space.npz')==read(T/'space.json')['data']
    assert len(read(T/'space.json')['inputs'])==168
    for key in ('dash_chase','dash_chase_paid','other_chase_paid','rush_roll','jump_attack','jump_long','jump_early','jump_late','running_light','run_can','jump_roll','run_light','run_good','ordinary','roll_catch','hit','recovery','caught','chosen_roll','rolling','windup','l2_vs_jumpheavy','l3_vs_rolling','vs_late_roll','vs_rolling_good','vs_roll_bad','flame_chain','early_l2','early_l3','prior_reset','pre_roll_wait','pre_roll_evade','vs_roll_good','vs_rolling_bad'):
        a=[];b=[]
        for i in range(2):
            g=read(T/f'{path}_{i}.json')['diagnostic']
            fore=g['parent'].get(key,[]);after=g[mode+':3'].get(key,[])
            assert [q[:2]+q[5:] for q in fore]==[q[:2]+q[5:] for q in after]
            a.extend(r[2]for r in fore);b.extend(r[2]for r in after)
        if a:diffs[key]=dict(n=len(a),mean_original=np.mean(a),mean_candidate=np.mean(b))
    result=dict(counts=dict(counts),unique_evidence=len(used),fold_rows=len(rows),diagnostic=diffs,
                verified_original_arrays=True,all_input_games=168,paired_host_games=96,independent_human_trial=False)
    (T/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(dict(counts),len(rows))
if __name__=='__main__':main()

