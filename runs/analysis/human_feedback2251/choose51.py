"""Rank history first. Sensitivity check uses recent games as development data."""
import json,hashlib,numpy as np
from pathlib import Path
T=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):p.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2))
def stats(rows,field='score'):
    def vec(f):return np.array([float(r[f]) for r in rows])
    def sub(mask):return float(s[mask].mean())
    s=vec(field);v=vec('block');g=vec('game')
    rng=np.random.default_rng(2251)
    means=np.array([s[v==k].mean()for k in np.unique(v)])
    draws=rng.choice(means,(5000,len(means))).mean(1)
    return dict(n=len(s),mean=float(s.mean()),median=float(np.median(s)),
       interval=np.quantile(draws,[.025,.975]).tolist(),by_version=means.tolist(),positive_groups=int((means>0).sum()),
       A=float(vec('A').mean()),near=float(vec('near').mean()),drift=float(vec('drift').mean()),
       folds=[sub(vec('fold')==i) for i in (0,1)],halves=[sub(g<=6),sub(g>6)],last3=sub(v>=2247))
def choose():
    f=[read(T/f'cv{i}.json') for i in (0,1)]
    for part in f:
        assert part['code']==sha(T/'train51.py') and part['base_code']==sha(T/'base51.py')
        assert part['archive']==sha(T.parent/'human_feedback2250/batch.json')
    scale=dict(cover=1.4,context=1.4,interval=1.4,measured=1.,observed=1.4)
    rows=sum([e['rows'] for e in f],[])
    table={}
    for name in scale:
        group=[x for x in rows if x['mode']==name]
        h=[x for x in group if x['role']=='host']
        assert len(h)==156==len(set((x['group'],x['game']) for x in h))
        base=stats(h);aux=stats([x for x in group if x['role']=='human'])
        # Prefer broad improvements over a single large fold. Avoid selecting by one duel.
        robust=.45*base['mean']+.25*min(base['folds'])+.2*min(base['halves'])+.10*base['last3']
        table[name]=dict(host=base,human=aux,robust=robust)
        print(name,base['mean'],base['folds'],base['halves'],base['last3'],aux['mean'],robust,flush=True)
    mode=max((m for m in table if m!='observed'),key=lambda m:table[m]['robust'])
    assert min(table[mode]['host']['folds'])>0
    original=mode
    recent=read(T/'sensitivity.json')
    assert recent['newdata']==sha(T/'newdata/pool.json') and recent['code']==sha(T/'sensitivity51.py')
    eligible=[]
    for name,detail in recent['scores'].items():
        assert detail['models']==[sha(T/f'cv{i}_{name}.pt')for i in (0,1)]
        q=detail['summary']
        if name!='observed' and min(table[name]['host']['folds'])>0 and min(q['early']['proxy'],q['late']['proxy'],q['all']['without_two_best'])>0:
            eligible.append(name)
    mode=max(eligible,key=lambda m:table[m]['robust'])
    data=dict(archive_first=original, sensitivity=sha(T/'sensitivity.json'), development_choices=eligible,mode=mode,spacing=None,table=table,steps=3,rate=1.8e-5*3*scale[mode],
       code=sha(T/'train51.py'),choose=sha(Path(__file__)),basis=[sha(T/f'cv{i}.json')for i in (0,1)],
       candidate_weights=[sha(T/f'cv{i}_{mode}.pt')for i in (0,1)],
       dataset=sha(T/'batch.json'),rows=rows)
    save(T/'cross.json',data)
    (T/'cross.ready').write_text(sha(T/'cross.json'))
    print('Selected',mode)
if __name__=='__main__':choose()
