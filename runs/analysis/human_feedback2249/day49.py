"""Independent whole-day, local-clock review of every real pair. Exclude interrupted suffixes."""
import json, hashlib, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
T=Path(__file__).resolve().parent
R=T.parents[2]
def rows(p):
 with p.open('rb') as f:
    for line in f: yield json.loads(line)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def main():
 D=T/'day';D.mkdir(exist_ok=True)
 manifest={};ledger=[]; attacks=[]; excluded=[]; seen=set()
 for v in range(2232,2249):
    n=0
    for suffix in ('01','02') if v in (2242,2243,2246,2248) else ('01',):
        run=R/'runs/live'/f'human_restart_v{v}_next_v{v}_{suffix}'
        off=1000000 if suffix=='02' else 0
        for name in ['transitions.jsonl','episodes.jsonl','learner/samples.jsonl','profile_restart.json','human_partner/collection.json']:
            p=run/name;manifest[str(p.relative_to(R))]=sha(p)
        assert not json.loads((run/'profile_restart.json').read_bytes())['learning']
        eps={q['episode_id']:q for q in rows(run/'episodes.jsonl')}
        assert not set(eps)&seen;seen.update(eps)
        it=iter(rows(run/'learner/samples.jsonl'));by=defaultdict(list);unknown=Counter()
        for q in rows(run/'transitions.jsonl'):
            if q['event']!='transition':continue
            eid=q['before']['episode_id']
            if eid not in eps:unknown[eid]+=1;continue
            assert q['before']['valid'] and q['trainable'] and q['action']['policy_version']==v
            i=int(q['before']['sample_id'].split(':')[-1]);s=next(it)
            while s['sequence']<i:s=next(it)
            assert s['sequence']==i and abs(s['read_ended']-q['before']['sampled_at'])<.001
            a,b=s['slots']
            def coord(o):return complex(o['position_x'],o['position_z'])
            def state(o):return [o.get('animation_internal_id'),o.get('animation_elapsed_seconds')]
            act=q['action']['sampled_action']
            legal=[j for j,k in enumerate(q['action']['actual_mask'][12:])if k]
            hp=[sum(e['amount'] for e in q['hp_events']if e['actor']==actor and e['kind']=='damage')for actor in ['enemy','self']]
            by[eid].append([i+off,round(s['read_ended'],5),*state(a),*state(b),round(abs(coord(a)-coord(b)),4),act,legal,*hp,q['reward'],q['terminated']])
        if unknown:
            assert v>=2242 and suffix=='01' and len(unknown)==1
            excluded.append(dict(version=v,interrupted=dict(unknown)))
        for eid,ep in eps.items():
            n+=1;data=by[eid]; assert len(data)==ep['steps'] and data[-1][-1] and sum(x[-1]for x in data)==1
            values=np.array([x[9:11]for x in data])
            assert values.sum(0).tolist()==[ep['damage_dealt'],ep['damage_taken']]
            rates=Counter(x[7][2] for x in data)
            cnt=Counter()
            for j,x in enumerate(data):
                if x[7][2]!=1:continue
                a=x[4]
                if not a:continue
                k=next((i for i in range(j+1,min(j+33,len(data)))if data[i][7][2]),None)
                if k is None:continue
                z=data[k]
                if z[2] not in (27110,27111,27112,27113):continue
                record=dict(version=v,game=n,roll=x[0],observed=a,distance=x[6],follow=z[0],choice=z[7][2],target=z[4],phase=z[5],target_d=z[6],net=int(values[k:k+36].sum(0)@[1,-1]),cost_before=int(values[j:k,1].sum()))
                attacks.append(record)
            np.savez_compressed(D/f'{v}_{n}.npz',seq=[x[0]for x in data],clock=[x[1]for x in data],state=np.array([x[2:7]for x in data],dtype=float),actions=[x[7]for x in data],mask=[sum(1<<i for i in x[8])for x in data],damage=values,reward=[x[-2]for x in data])
            ledger.append(dict(version=v,game=n,episode=eid,outcome=ep['outcome'],frames=len(data),paid=int((values>0).sum()),dealt=int(values[:,0].sum()),taken=int(values[:,1].sum()),actions=rates))
    assert n==12
    dump(D/'ledger.json',ledger)
    g=ledger[-12:]
    print(v,sum(a['outcome']=='win' for a in g),sum(a['outcome']=='loss' for a in g),sum(a['dealt']-a['taken']for a in g),sum(a['frames'] for a in g),flush=True)
 assert len(seen)==204
 dump(D/'roll_follow.json',attacks)
 dump(D/'index.json',dict(frames=sum(a['frames'] for a in ledger),events=sum(a['paid']for a in ledger),formal=len(ledger),excluded=excluded,inputs=manifest,outputs={f.name:sha(f) for f in D.glob('*.npz')},code=sha(Path(__file__))))
if __name__=='__main__':main()
