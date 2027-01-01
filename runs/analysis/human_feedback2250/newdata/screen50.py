"""Apply V2249 make/pair unchanged, with four tag-scoped blocks of three."""
from extract50 import *
from copy import deepcopy
import psutil
T=D
D=T/'mirror'
OLD=T.parents[1]/'human_feedback2249/mirror'
sys.path.insert(0,str(OLD))
import mirror as m
REFERENCE_VERS=m.REFERENCE_VERS
pair=m.pair
tag=lambda v:v
def collect(v,human):
    if not human:
        assert v in REFERENCE_VERS
        yield from m.collect(v,False)
        return
    cache=get(D/f'{v}_human_partner.json')
    fr={p[0]:p for p in cache['frames']}
    edges=cache['keys']
    ts=[x[0] for x in edges]
    assert ts==sorted(ts)
    M={r['sequence']:r for split in ('train','validation')
       for r in get(T/'physical'/v/split/'source_rows.json')}
    for ep in range(1,4):
        path=T/'batches'/f'{v}_{ep}_human.npz'
        with np.load(path,allow_pickle=False) as f:
            seq=f['seq'][f['j']].tolist()
            actions=f['a'].tolist()
            assert len(seq)==len(set(seq))==len(actions)
            for n,act in zip(seq,actions,strict=True):
                a=tuple(act)
                assert M[n]['round']==ep and M[n]['action']==act
                x=m.make(fr,n,ep,a,True,M[n],edges,ts,v)
                yield x,ep,n,a

def validate():
    assert __debug__ and REFERENCE_VERS==('2231b','2232','2233','2234','2235','2236')
    verification=get(OLD/'verification.json')
    paths={}
    def require(p):
        name=p.relative_to(ROOT).as_posix()
        d=digest(p)
        assert verification['inputs'][name]==d
        paths[name]=d
    for p in (OLD/'mirror.py',OLD/'extract.py',ROOT/'scripts/audit_human_capture.py'):
        require(p)
    assert m.D==OLD
    for v in REFERENCE_VERS:
        require(OLD/f'{v}_learner.json')
        for ep in range(1,13):
            require(m.bucket(v)/'batches'/f'{m.tag(v)}_{ep}_host.npz')
    for v in VERS:
        cache=get(D/f'{v}_human_partner.json')
        raw=get(T/f'raw{v[-1]}.json')
        assert raw['source']['run']==root(v).name
        for key,h in cache['sha256'].items():
            assert h==raw['source']['files'][(ROOT/key).relative_to(root(v)).as_posix()]
        for ep in raw['episodes']:
            assert ep['group']==v and ep['version']==VERS[v]
            rec=ep['human']
            assert digest(T/'batches'/rec['name'])==rec['sha']
    run()
    whitelist=get(D/'whitelist.json')
    rejects=get(D/'rejected.json')
    evidence={(r['tag'],r['game'],r['seq']):r for r in lines(D/'evidence.jsonl')}
    lookup={(v,ep,n):x for v in REFERENCE_VERS for x,ep,n,a in collect(v,False) if not isinstance(x,str)}
    examples={}
    attempts=accepted=0
    for v in VERS:
        dropped={(i,n):a for i,n,a,_ in rejects[v]}
        assert len(dropped)==len(rejects[v])
        for x,i,n,a in collect(v,True):
            attempts+=1
            assert ((v,i,n) in evidence)==(n in whitelist[v][str(i)])
            if (v,i,n) not in evidence:
                assert dropped.pop((i,n))==list(a)
                continue
            row=evidence.pop((v,i,n))
            y=lookup[row['model_version'],row['model_game'],row['model_seq']]
            assert x.act==y.act==a==tuple(row['action'])
            assert x.an==y.an==row['source'] and x.target==y.target==row['target']
            assert (x.onset,x.end,y.onset,y.end)==tuple(row[k]for k in ('onset','end','model_onset','model_end'))
            values=pair(x,y)
            assert values and all(row[k]==v for k,v in values.items())
            examples[a[2]]=x,y
            accepted+=1
        assert not dropped
    assert not evidence and accepted==sum(len(a)for w in whitelist.values()for a in w.values())
    tests=0
    for tactic,(x,y) in examples.items():
        for field,delta in [(0,1001),(1,1.),(2,.4),(4,1.),(5,1.)]:
            wrong=deepcopy(y)
            for j,p in enumerate(wrong.points):
                changed=list(p)
                changed[field]+=delta
                wrong.points[j]=tuple(changed)
            assert not pair(x,wrong)
            tests+=1
        if tactic:
            wrong=deepcopy(y)
            wrong.lat+=.2
            assert not pair(x,wrong)
            tests+=1
    paths[(OLD/'verification.json').relative_to(ROOT).as_posix()]=digest(OLD/'verification.json')
    for p in [T/'screen50.py',T/'extract50.py',*D.glob('*_human_partner.json'),D/'evidence.jsonl',D/'summary.json',D/'whitelist.json',D/'rejected.json']:
        paths[p.relative_to(ROOT).as_posix()]=digest(p)
    save(D/'verification.json',dict(attempted=attempts,accepted=accepted,synthetic_rejected=tests,inputs=paths))
    print('verified',attempts,accepted,tests)

def run():
    assert __debug__
    bank=defaultdict(list);summary={};w={};evidence=[];reject={}
    for v in REFERENCE_VERS:
        ac=Counter()
        for x,ep,n,a in collect(v,False):
            if isinstance(x,str):continue
            bank[x.key].append(x);ac[a[2]]+=1
        print('bank',v,ac,flush=True)
    for v in VERS:
        ac=Counter();ok=Counter();why=Counter();k=tag(v);w[k]={str(i):[]for i in range(1,4)}
        reject[k]=[]
        for x,ep,n,a in collect(v,True):
            ac[a[2]]+=1
            def no(code):
                why[code]+=1;reject[k].append((ep,n,a,code))
            if isinstance(x,str):no(x);continue
            pool=[y for y in bank[x.key]if y.v!=v]
            if not pool:no('no_equivalent_action_state');continue
            candidates=[]
            for y in pool:
                result=pair(x,y)
                if result:
                    dist=result['max_m']/.075+result['max_deg']/15+result['max_phase_s']/.072+result['lag_delta_s']/.052
                    candidates.append((dist,y,result))
            if not candidates:no('motion_or_timing');continue
            dist,y,res=min(candidates,key=lambda r:r[0])
            ok[a[2]]+=1;w[k][str(ep)].append(n)
            evidence.append(dict(tag=k,game=ep,seq=n,action=list(a),source=x.an,target=x.target,onset=x.onset,end=x.end,model_version=y.v,model_game=y.ep,model_seq=y.n,model_onset=y.onset,model_end=y.end,eligible_matches=len(candidates),**res))
        summary[k]=dict(n=sum(ac.values()),accepted=sum(ok.values()),candidate=ac,accepted_by_tactic=ok,rejected=why)
        print(v,ac,ok,sum(ok.values()),why.most_common(6),flush=True)
    save(D/'summary.json',summary)
    with (D/'evidence.jsonl').open('w',encoding='utf8')as f:
        for e in evidence:f.write(json.dumps(e,separators=(',',':'))+'\n')
    save(D/'rejected.json',reject)
    assert set(w)==set(map(tag,VERS))
    for k,groups in w.items():
        assert set(groups)==set(map(str,range(1,4)))
        assert sum(map(len,groups.values()))==summary[k]['accepted']
        assert all(u==sorted(set(u))for u in groups.values())
    save(D/'whitelist.json',w)

if __name__=='__main__':
    psutil.Process().cpu_affinity([18])
    validate()
