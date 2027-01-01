"""Verify immutable origins, recompute candidates without writing them, and test mismatch rejection."""
from mirror import *
from copy import deepcopy
def validate():
    assert __debug__
    paths={}; evidence={}; batches_input={}; raw={}
    def record(p):paths[p.relative_to(ROOT).as_posix()]=digest(p)
    for p in [D/'extract.py',D/'mirror.py',D/'validate.py',D/'summary.json',D/'rejected.json',D/'whitelist.json',D/'evidence.jsonl',ROOT/'scripts/audit_human_capture.py']:record(p)
    record(D.parent/'quarantine.json')
    from quarantine49 import reports,CORE
    record(D/'quarantine49.py')
    record(CORE/'quarantine.py')
    assert get(D.parent/'quarantine.json')==reports()
    previous=D.parents[1]/'human_feedback2248/mirror'
    record(previous/'verification.json')
    pinned=get(previous/'verification.json')['inputs']
    assert REFERENCE_VERS==('2231b','2232','2233','2234','2235','2236')
    assert not any((D/f'{v}_learner.json').exists() for v in VERS if v not in REFERENCE_VERS)
    # Independent raw round/sequence membership. First-part unfinished episode must disappear.
    current=get(D/'2248_human_partner.json')
    import numpy as np
    seq_to_round={}
    for part in (1,2):
        src=root('2248')
        if part==2:src=src.with_name(src.name[:-1]+'2')
        shift=(part-1)*1000000
        take=1 if part==1 else 11
        valid={j+part-1 for j in range(1,take+1)}
        assert len(list(lines(src/'episodes.jsonl')))==take
        for row in lines(src/'human_partner/samples.jsonl'):
            st=row['input']
            if st.get('control_owner')!='human'or st['human_capture_phase']!='human_combat':continue
            if st['human_round']>take:
                assert part==1 and st['human_round']==2
                continue
            assert st['human_round']+part-1 in valid
            n=row['sequence']+shift
            assert n not in seq_to_round
            seq_to_round[n]=st['human_round']+part-1
    assert all(seq_to_round[n[0]]==n[11]for n in current['frames'])
    assert all(seq_to_round[n]==e['round'] for n,e in source('2248').items())
    assert all(seq_to_round[n]==ep for ep,n,a in batches('2248',True))
    assert len({n for ep,n,a in batches('2248',True)})==sum(1 for _ in batches('2248',True))
    for v in VERS:
        for human in ([True] if v not in REFERENCE_VERS else [False,True]):
            role='human_partner'if human else 'learner';p=D/f'{v}_{role}.json';cache=get(p);record(p)
            if v!='2248':
                assert digest(p)==pinned[(previous/p.name).relative_to(ROOT).as_posix()]
            for name,x in cache['sha256'].items():
                assert digest(ROOT/name)==x
                raw[name]=x
            if human and v in TWO_PART:
                for split in ['train','validation']:record(bucket(v)/f'build/physical/next_v{v}_02'/split/'source_rows.json')
            if human:
                for split in (['train'] if v=='2248' else ['train','validation']):record(bucket(v)/'build/physical'/tag(v)/split/'source_rows.json')
            for i in range(1,13):
                if v=='2247' and human and i==5:
                    assert not get(D/'whitelist.json')[tag(v)]['5']
                    assert not (bucket(v)/'batches'/f"{tag(v)}_5_human.npz").exists()
                    assert not any(r[11]==5 for r in cache['frames'])
                    continue
                record(bucket(v)/'batches'/f"{tag(v)}_{i}_{'human'if human else 'host'}.npz")
    w=get(D/'whitelist.json');summary=get(D/'summary.json');rej=get(D/'rejected.json');proof=list(lines(D/'evidence.jsonl'))
    past=get(previous/'whitelist.json')
    before=D/'pre_offset'
    for name in ('whitelist.json','rejected.json','evidence.jsonl','mirror.py'):record(before/name)
    old=get(before/'whitelist.json')
    assert len(past)==17 and all(old[key]==entries for key,entries in past.items())
    prior=list(lines(before/'evidence.jsonl'))
    assert [a for a in prior if a['tag']!=tag('2248')]==list(lines(previous/'evidence.jsonl'))
    known={(r['tag'],r['game'],r['seq'])for r in prior}
    assert [a for a in proof if (a['tag'],a['game'],a['seq'])in known]==prior
    old_rej={ (k,ep,n):r for k,v in get(before/'rejected.json').items() for ep,n,a,r in v}
    additions=[a for a in proof if (a['tag'],a['game'],a['seq'])not in known]
    assert all(a['tag']in {tag(v)for v in TWO_PART} and a['seq']>=1000000 and old_rej[a['tag'],a['game'],a['seq']]=='onset_mismatch' for a in additions)
    assert len(additions)==15
    assert set(w)==set(summary)==set(rej)==set(map(tag,VERS))
    for e in proof:
        key=(e['tag'],e['game'],e['seq'])
        assert key not in evidence
        evidence[key]=e
        assert e['model_version'] in REFERENCE_VERS and tag(e['model_version'])!=e['tag']
        assert e['max_m']<=(.12 if e['target']else .075) and e['max_deg']<=15 and e['max_phase_s']<=.072 and e['max_clock_s']<=.056 and e['lag_delta_s']<=.052
    host={}
    for v in REFERENCE_VERS:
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

