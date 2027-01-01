"""Verify immutable origins, recompute candidates without writing them, and test mismatch rejection."""
from mirror import *
from copy import deepcopy
def validate():
    assert __debug__
    paths={}; evidence={}; batches_input={}; raw={}
    def record(p):paths[p.relative_to(ROOT).as_posix()]=digest(p)
    for p in [D/'extract.py',D/'mirror.py',D/'validate.py',D/'summary.json',D/'rejected.json',D/'whitelist.json',D/'evidence.jsonl',ROOT/'scripts/audit_human_capture.py']:record(p)
    record(D.parent/'quarantine.json')
    assert get(D.parent/'quarantine.json')['exclude_human_rounds']==[5]
    for v in VERS:
        for human in ([True] if v in ('2241','2242','2243','2244','2245','2246','2247') else [False,True]):
            role='human_partner'if human else 'learner';p=D/f'{v}_{role}.json';cache=get(p);record(p)
            for name,x in cache['sha256'].items():
                assert digest(ROOT/name)==x
                raw[name]=x
            if human and v in ('2242','2243','2246'):
                for split in ['train','validation']:record(bucket(v)/f'build/physical/next_v{v}_02'/split/'source_rows.json')
            if human:
                for split in ['train','validation']:record(bucket(v)/'build/physical'/tag(v)/split/'source_rows.json')
            for i in range(1,13):
                if v=='2247' and human and i==5:
                    assert not get(D/'whitelist.json')[tag(v)]['5']
                    assert not (bucket(v)/'batches'/f"{tag(v)}_5_human.npz").exists()
                    assert not any(r[11]==5 for r in cache['frames'])
                    continue
                record(bucket(v)/'batches'/f"{tag(v)}_{i}_{'human'if human else 'host'}.npz")
    w=get(D/'whitelist.json');summary=get(D/'summary.json');rej=get(D/'rejected.json');proof=list(lines(D/'evidence.jsonl'))
    assert set(w)==set(summary)==set(rej)==set(map(tag,VERS))
    for e in proof:
        key=(e['tag'],e['game'],e['seq'])
        assert key not in evidence
        evidence[key]=e
        assert e['model_version'] not in ('2237','2238','2239','2240','2241','2242','2243','2244','2245','2246','2247') and tag(e['model_version'])!=e['tag']
        assert e['max_m']<=(.12 if e['target']else .075) and e['max_deg']<=15 and e['max_phase_s']<=.072 and e['max_clock_s']<=.056 and e['lag_delta_s']<=.052
    host={}
    for v in list(VERS)[:-11]:
        for x,ep,n,a in collect(v,False):
            if isinstance(x,str):continue
            host[v,ep,n]=x
    attempted=accepted=zero=0; counter=Counter();examples={}
    for v in VERS:
        k=tag(v);z=w[k];drop={(ep,n):a for ep,n,a,r in rej[k]}
        assert set(z)==set(map(str,range(1,13))) and len(drop)==len(rej[k])
        assert all(l==sorted(set(l))for l in z.values())
        zero+=sum(not u for u in z.values())
        for x,ep,n,a in collect(v,True):
            attempted+=1
            key=k,ep,n
            assert (key in evidence)==(n in z[str(ep)])
            if key not in evidence:
                assert drop.pop((ep,n))==list(a)
                continue
            e=evidence.pop(key);assert not isinstance(x,str)
            y=host[e['model_version'],e['model_game'],e['model_seq']]
            assert x.ep==e['game']and x.act==y.act==tuple(e['action']) and x.n==e['seq']
            assert x.onset==e['onset'] and x.end==e['end'] and y.onset==e['model_onset'] and y.end==e['model_end']
            assert x.target==e['target']==y.target and x.an==e['source']==y.an
            values=pair(x,y);assert values and all(e[c]==f for c,f in values.items())
            examples[a[2]]=x,y
            accepted+=1;counter[a[2]]+=1
        assert not drop
    assert not evidence and accepted==sum(len(l)for a in w.values()for l in a.values())
    assert attempted==sum(s['n']for s in summary.values())
    checks=0
    for tactic,(x,y) in examples.items():
        for field,delta in [(0,1001),(1,1.0),(2,.4),(4,1.),(5,1.)]:
            wrong=deepcopy(y)
            for j in range(len(wrong.points)):
                row=list(wrong.points[j]);row[field]+=delta;wrong.points[j]=tuple(row)
            assert not pair(x,wrong);checks+=1
        if tactic:
            wrong=deepcopy(y);wrong.lat+=.2
            assert not pair(x,wrong);checks+=1
    def dist(name):
        a=np.array([f[name]for f in proof])
        return dict(median=float(np.median(a)),p95=float(np.percentile(a,95)),worst=float(a.max()))
    src=Counter((f['model_version'],f['model_seq']) for f in proof)
    result=dict(attempted=attempted,accepted=accepted,categories=counter,empty_games=zero,distinct_reference_requests=len(src),most_reused=src.most_common(4),synthetic_rejected=checks,
       max_error_distribution={k:dist(k) for k in ('max_m','max_deg','max_phase_s','max_clock_s','lag_delta_s')},source_animations=Counter(x['source']for x in proof),target_animations=Counter(x['target']for x in proof if x['target']),movement=Counter(x['action'][0]for x in proof if not x['target']))
    print(result,flush=True)
    save(D/'verification.json',dict(summary=result,inputs=paths,raw=raw))
if __name__=='__main__':validate()

