"""Same-frame diagnostic. These are recorded contexts, not hypothetical hit predictions."""
from pathlib import Path
import json,csv,numpy as np
from collections import Counter
T=Path(__file__).resolve().parent
D=T/'comprehensive'
def csvrows(k):return list(csv.DictReader((D/(k+'.csv')).open(encoding='utf-8-sig')))
def get(f):return json.loads(f.read_bytes())
def side(r):
    return dict(n=len(r),hp=sum(x['hp'] for x in r),phase=dict(Counter(x['stage'] for x in r)),
        recovery_hp=sum(x['hp']for x in r if x['stage']=='recovery'),prior_free_recovery=sum(not x['trade_or_prior']for x in r if x['stage']=='recovery'))
def calc():
    old=np.load(T.parent/'human_feedback2252/trial01/host_pairs.npz',allow_pickle=False)
    new=np.load(T/'trial01/host_pairs.npz',allow_pickle=False)
    n=len(old['a'])
    for name in ('seq','group','game','a','m','version'):
        assert np.array_equal(old[name],new[name][:n])
    p=old['ta'][:,0];r=new['ta'][:n,0]
    assert np.max(abs(p-r))<1e-6
    after=old['ta'][:,1];post=new['ta'][:n,1];m=old['m'][:,12:]
    choices=m.sum(1)>1
    rates={}
    for idx,k in [(1,'roll'),(2,'light'),(3,'heavy'),(10,'reset'),(12,'jump')]:
        ok=choices&m[:,idx]
        if ok.any():rates[k]=dict(n=int(ok.sum()),average=[float(a[ok,idx].mean())for a in (p,after,post)])
    cv=dict(order=[2251,2252,2253],n=n,rates=rates,parent_error=float(abs(p-r).max()),mean_joint_tv=[float(old['tv'].mean()),float(new['tv'][:n].mean())])
    rows=[json.loads(l)for l in (T/'review/contacts.jsonl').open(encoding='utf8') if 'v2252_next' in l]
    attacks=csvrows('attacks'); hits=csvrows('hits'); traces=csvrows('trace')
    assert len(rows)==6 and len(traces)==sum(int(v['steps'])for v in csvrows('matches'))
    ab=[side([x for z in rows for x in z['hits']if x['who']==j])for j in [0,1]]
    assert ab[0]['n']==len(hits)==66 and ab[0]['hp']==18134 and ab[1]['hp']==17870
    pairs=[]
    for s in sorted({x['attack']for x in attacks}):
        cases=[x for x in attacks if x['attack']==s]
        pairs.append(dict(attack=s,observations=len(cases),hits=sum(float(x['hp'])>0 for x in cases),hp=int(sum(float(x['hp'])for x in cases))))
    assert sum(x['hp']for x in pairs)==ab[1]['hp']
    tail=new['group']=='next_v2252_01'
    assert tail.sum()==4621
    kmap={int(k):i for i,k in enumerate(new['seq'][tail])}
    data=new['ta'][tail]
    def subset(name,ids,idx):
        j=[kmap[int(k)] for k in ids if k and int(k)in kmap]
        if not j:return dict(name=name,n=0)
        return dict(name=name,n=len(j),total=len(ids),average=data[j,:,idx].mean(axis=0).tolist())
    indiv=[subset('unselected_roll_when_hit',[x['eligible'].split()[0]for x in hits if x['roll']=='能滚未选'],1)]
    for k in ('滚攻','轻一','跑重'):
        for b in (False,True):
            a=[x for x in attacks if x['attack']==k and (float(x['hp'])>0)==b]
            indiv.append(subset(k+('命中'if b else '未中'),[x['decision']for x in a],3 if k=='跑重'else 2))
    out=dict(prior=cv,host_taken=ab[0],host_dealt=ab[1],trace=len(traces),attacks=pairs,
        incoming=Counter(x['enemy_attack']for x in hits),roll=Counter(x['roll']for x in hits),choice_comparison=indiv)
    (T/'comparison.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(cv,indiv)
if __name__=='__main__':calc()
