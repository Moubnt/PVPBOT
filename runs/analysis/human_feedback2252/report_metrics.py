"""Frozen comparisons on recorded states. No inference of counterfactual wins."""
from pathlib import Path
import json, numpy as np
from collections import Counter,defaultdict
T=Path(__file__).resolve().parent
def read(p):return json.loads((T/p).read_bytes())
def scores():
    results=read('trial01/ablation.json')
    z=np.load(T/'trial01/host_pairs.npz',allow_pickle=False)
    ta=z['ta'];m=z['m'];vs=z['version'];gs=z['group'];games=z['game']
    assert ta.shape==(len(gs),2,16) and len(set(zip(gs,games,z['seq'])))==len(ta)
    def by_duel(x):
        out=[np.mean(v,axis=0)for v in x.values() if len(v)]
        return dict(games=len(out),mean=np.mean(out,axis=0).tolist()if out else None)
    def figures(ids,col):
        pool=defaultdict(list)
        for i in ids:pool[str(gs[i]),int(games[i])].append(ta[i,:,col])
        return dict(n=len(ids),**by_duel(pool))
    summary={}
    for name,sel in [('early',gs=='next_v2251_01'),('late',gs=='next_v2251_02'),('new',vs==2251),('prior',vs<2251)]:
        free=sel & (m[:,12:].sum(1)>1)
        part={}
        for k,id in [('roll',1),('light',2),('heavy',3),('reset',10),('wait',0)]:
            part[k]=figures(np.flatnonzero(free&m[:,12+id]),id)
        summary[name]=part
    opts={}
    for tag in ['heavy','rolling']:
        pool=defaultdict(list)
        for e in results['source']:
            if e['source']==tag:pool[e['game']].append([e['base'],e['updated'],e['final']])
        opts[tag]=dict(n=sum(map(len,pool.values())),**by_duel(pool))
    h=read('newdata/health52.json')['games']
    out=[]
    for part in (h[:6],h[6:],h):
        taken=sum(r['host']['damage']for r in part)
        dealt=sum(r['human']['damage']for r in part)
        out.append(dict(n=len(part),outcomes=dict(Counter(r['outcome']for r in part)),net=dealt-taken,damage_dealt=dealt,damage_taken=taken))
    result=dict(in_sample=summary,guard_source=opts,score=out,host_proxy={k:results[k]['summary']for k in ('core','final')})
    (T/'comparison.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n',encoding='utf-8')
    print('Frozen difference by source',opts)
if __name__=='__main__':scores()
