"""Compare held-out and full-fit choices where a recorded rolling attack did or did not earn HP.
Disjoint with respect to attacks. Episode pairing and diagnostics only; no replay-based labels.
"""
import numpy as np, json,hashlib
from pathlib import Path
from collections import defaultdict
T=Path(__file__).resolve().parent
def read(p):return json.loads((T/p).read_bytes())
def sha(p):return hashlib.sha256((T/p).read_bytes()).hexdigest()
def main():
    d=read('selection.json');name=d['comparison'];stage=read('screen.json')['models'][name]['stage']
    filename=lambda v:f'../human_feedback{v+1}/offense/exchanges.json'
    src=['selection.json','trial01/host_pairs.npz','trial01/fit.json','screen.json']+[filename(v) for v in range(2237,2249)]+[f'{stage}_{i}.json'for i in range(2)]
    scores={}
    for i in range(2):
        data=read(f'{stage}_{i}.json')['diagnostic']
        for tag in ['dash_chase','other_chase']:
            for a,b in zip(data['parent'][tag],data[name+':3'][tag],strict=True):
                assert a[:2]+a[5:]==b[:2]+b[5:]
                assert (a[6] in [1,3,5,8,10,11])==(i==0)
                assert (a[5],a[0]) not in scores
                scores[a[5],a[0]]=a[2],b[2],a[6]
    z=dict(np.load(T/src[1]))
    lookup={(v,s):i for i,(v,s) in enumerate(zip(z['version'],z['seq']))}
    deviations=[]
    events=[];groups=defaultdict(list);missing=[]
    for v in range(2237,2249):
        for idx,game in enumerate(read(filename(v))):
            for r in game['attacks']:
                if r['side'] or r['name']!='rolling' or r.get('guard') or not r.get('choice_seq'):continue
                key=(v,r['choice_seq'])
                kind='dash' if r['choice_foe_id']==27032200 else 'other'
                if key not in lookup:
                    missing.append([*key,kind]);continue
                j=lookup[key];a,b,ep=scores.pop(key)
                t=z['a'][j,2]
                assert t==2
                assert ep==idx+1==int(z['game'][j])
                c=z['ta'][j,:,t]
                if abs(c[0]-a)>=.00005:
                    deviations.append([v,ep,key[1],float(c[0]-a)])
                assert abs(c[0]-a)<.0002
                effect='paid' if r['given']>r['lost'] else 'loss' if r['lost']>r['given'] else 'even'
                row=dict(v=v,ep=ep,seq=key[1],kind=kind,net=r['given']-r['lost'],range=r['d0'],prob=[float(a),float(b),float(c[1])])
                events.append(row)
                for tag in [kind,kind+'_'+effect,kind+('_inside'if r['d0']<2.5 else '_outside')]:
                    groups[tag].append(row)
                    groups[str(v)+'_'+tag].append(row)
    assert not scores
    out={}
    for name,rows in groups.items():
        d=defaultdict(list)
        for row in rows:d[row['v'],row['ep']].append(row['prob'])
        x=np.array([np.mean(u,0) for u in d.values()])*100
        q=np.array([u['prob']for u in rows])*100
        out[name]=dict(n=len(q),games=len(x),original_sum=sum(u['net']for u in rows),per_game=x.mean(0).tolist(),per_action=q.mean(0).tolist(),max_decrease=(q[:,0]-q[:,2]).max().item())
        if name[:1] not in '0123456789' or name.startswith('2248_'):
            print(name,len(q),len(x),np.round(q.mean(0),2),np.round(x.mean(0),2))
    result=dict(columns=['parent','out_of_fold','fitted'],source={n:sha(n)for n in src},program=sha(Path(__file__).name),events=events,batch_numeric_differences=deviations,summary=out,excluded=missing)
    (T/'crosscheck.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
