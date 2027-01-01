"""Compare decisions on the first eligible observation per threat. Frozen snapshots,
including frames from the training pool. These are not counterfactual fight outcomes."""
from base49 import *
from check31 import joint
from collections import defaultdict
from statistics import mean
def cases():
    kept=defaultdict(list); sources={}
    for v in range(2237,2249):
        p=T.parent/f'human_feedback{v+1}/defense'
        for file in ('branches_by_threat','air'):
            f=p/(file+'.json');sources[f'{v}_{file}']=sha(f)
            for e in read(f):
                if e['version']!=v:continue
                if file=='air':
                    if e.get('move')!='heavy':continue
                    k='air_heavy'
                else:
                    k={27032200:'running_light',27032000:'light1'}.get(e['first_seen'])
                    if k is None:continue
                seq=min(e['eligible']) if e.get('eligible') else None
                kept[v,e['game']].append([k,e['start'],seq,e['received']])
    return kept,sources
@torch.no_grad()
def pre():
    runtime()
    kept,sources=cases()
    inputs=[]; info=[]
    for e in read(T/'pool.json')['episodes']:
        if 'host' not in e:continue
        v,g=e['version'],e['local']
        d=load_sample(e,'host'); indx={int(n):i for i,n in enumerate(d['seq'][d['j']])}
        for k,start,seq,hp in kept[v,g]:
            j=indx.get(seq)
            if j is not None:assert d['m'][j,13],(v,g,k,start,seq)
            info.append(dict(version=v,game=g,kind=k,start=start,first=seq,taken=hp,idx=None if j is None else len(inputs)))
            if j is not None:inputs.append([d[t][j] for t in ('x','a','m','parent_mass')])
    x,a,m,p=map(np.stack,zip(*inputs))
    mat=[]
    for version in (2241,2248):
        net=src.get(version)[0].policy
        probs=[]
        for i in range(0,len(x),96):
            sl=slice(i,i+96)
            q=joint(net,torch.from_numpy(x[sl]),m[sl],torch.from_numpy(a[sl])).sum((1,2)).numpy()
            probs.extend((q[:,1]*(1.-p[sl])).tolist())
        mat.append(probs)
    write(T/'openers.json',dict(inputs=sources,code=sha(__file__),cases=info,p=mat,pool=sha(T/'pool.json')))
def post():
    d=read(T/'openers.json')
    assert d['code']==sha(__file__) and d['pool']==sha(T/'pool.json') and d['inputs']==cases()[1]
    z=dict(np.load(TRAIN/'host_pairs.npz'))
    lookup={(int(v),int(seq)):ta[:,1] for v,seq,ta in zip(z['version'],z['seq'],z['ta'])}
    report={}
    for name in ['running_light','light1','air_heavy']:
        data=[r for r in d['cases'] if r['kind']==name]
        pts=[]
        for r in data:
            j=r['idx']
            if j is None:continue
            v=r['version'];s=r['first']
            old,now=lookup[v,s]
            assert abs(old-d['p'][1][j])<2e-4
            pts.append([v,r['game'],s,d['p'][0][j],float(old),float(now)])
        assert len(pts)==len({(r[0],r[2]) for r in pts})
        stats={}
        for k,sub in [('overall',pts),('old',[r for r in pts if r[0]<2246]),('recent',[r for r in pts if r[0]>=2246]),('latest',[r for r in pts if r[0]==2248])]:
            if not sub:continue
            a=np.array(sub)
            stats[k]=dict(n=len(a),mean=a[:,3:].mean(0).tolist(),duels=len(set(map(tuple,a[:,:2]))))
        report[name]=dict(observed=len(data),eligible=sum(r['first']!=None for r in data),stats=stats,rows=pts)
        print(name,report[name]['observed'],report[name]['eligible'],stats.get('overall'))
    write(T/'opener_review.json',dict(summary=report,pre=sha(T/'openers.json'),post=sha(TRAIN/'host_pairs.npz'),code=sha(__file__)))
if __name__=='__main__':post() if '--post' in sys.argv else pre()
