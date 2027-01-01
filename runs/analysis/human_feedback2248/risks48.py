"""One last actual decision per threat, plus outlier inspection by attack and game."""
from pathlib import Path
import hashlib,json,numpy as np,collections
T=Path(__file__).resolve().parent
read=lambda n: json.loads((T/n).read_bytes())
src=['trial01/host_pairs.npz','defense/branches_by_threat.json','defense/air.json','day/index.json','screen.json']
sha=lambda n: hashlib.sha256((T/n).read_bytes()).hexdigest()
z=dict(np.load(T/src[0]))
m={(int(v),int(s)):i for i,(v,s) in enumerate(zip(z['version'],z['seq']))}
assert len(m)==len(z['seq'])
groups=collections.defaultdict(list)
def add(v,tag,a):
    ids=[m[v,n] for n in a['eligible'] if (v,n) in m]
    assert all(z['m'][i,13] for i in ids)
    # Use the exact last available row, never impute a missing action.
    entry=dict(game=int(a['game']),start=a['start'],received=a['received'],chose_roll=bool(a['roll']),eligible=len(a['eligible']))
    if a['eligible'] and (v,a['eligible'][-1]) in m:
        j=m[v,a['eligible'][-1]]
        assert int(z['game'][j])==int(a['game'])
        entry.update(last=a['eligible'][-1],roll=z['ta'][j,:,1].tolist(),light=z['ta'][j,:,2].tolist())
    groups[str(v)+'_'+tag].append(entry)
for a in read(src[1]):
    if a['version'] not in (2246,2247):continue
    kind={27032000:'light',27032200:'running_light',27032210:'running_heavy',27032300:'rolling'}[a['first_seen']]
    add(a['version'],kind,a)
for a in read(src[2]):
    if a['version'] in (2246,2247) and a['move']=='heavy':add(a['version'],'jump_heavy',a)
summary={}
for k,r in sorted(groups.items()):
    clean=[e for e in r if 'last'in e]
    assert len({e['last'] for e in clean})==len(clean)
    sub={}
    for key,f in [('all',lambda e:True),('hurt',lambda e:e['received']),('safe',lambda e:not e['received'])]:
        a=[e['roll'] for e in clean if f(e)]
        if a: sub[key]=dict(n=len(a),last_roll=np.round(100*np.mean(a,axis=0),3).tolist())
    summary[k]=dict(episodes=len(r),legal=sum(bool(e['eligible']) for e in r),mapped=len(clean),groups=sub)
    print(k,len(r),summary[k]['legal'],len(clean),sub.get('all'),sub.get('hurt'))
big=[]
idx=read('day/index.json')['outputs']
for i in np.argsort(-z['tv']):
    if z['tv'][i]<.2:break
    v,g,n=map(int,(z['version'][i],z['game'][i],z['seq'][i]))
    f=f'{v}_{g}.npz'
    assert sha('day/'+f)==idx[f]
    data=dict(np.load(T/'day'/f))
    j,=np.where(data['seq']==n)[0]
    assert np.array_equal(z['a'][i],data['actions'][j])
    t=data['clock']; hi=np.searchsorted(t,t[j]+.85)
    roll=np.flatnonzero(data['actions'][j:hi,2]==1)
    big.append(dict(version=v,game=g,seq=n,action=z['a'][i].tolist(),distribution=z['ta'][i].tolist(),tv=z['tv'][i].item(),
                now=data['state'][j].tolist(),following_damage=data['damage'][j:hi].sum(0).tolist(),actual_roll_in_ms=round((t[j+roll[0]]-t[j])*1000,1) if len(roll) else None))
s=read('screen.json')['models'][read('selection.json')['comparison']]
means=s['combined']['by_version']
jack=[float(np.delete(means,i).mean()) for i in range(len(means))]
print('max',len(big),'drop-one-version min',min(jack))
doc=dict(inputs={n:sha(n)for n in src},program=sha(Path(__file__).name),summary=summary,events=groups,tail=big,drop_one_version=jack,scope='Descriptive comparisons at the last observed legal roll decision. Missing exact rows excluded. No simulation past a changed action. The following 850 ms refer to the historical policy.')
(T/'risk_review.json').write_text(json.dumps(doc,indent=2,allow_nan=False),encoding='utf8')
