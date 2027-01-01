"""Historical shift between V2253 and V2254 on the same model-side rows.
The frozen V2254 weights already used the V2253 trials. Estimate incremental
gains in those games against the actual warm start, not the trained rival.
Retain the common-reference scores separately for inspection.
"""
from pathlib import Path
import numpy as np
import hashlib,json,sys
T=Path(__file__).resolve().parent
R=T.parents[2]
sys.path.insert(0,str(R))
from runs.analysis.human_feedback2254 import registry54 as reg
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lookup(p):
    doc=read(p/'reference.json')
    assert doc['dataset']==sha(p/'batch.json')
    return {(e['group'],e['game']):np.array(e['ref']) for e in doc['rows'] if e['role']=='host'}
def run():
    ds=[];prior=lookup(reg.T);current=lookup(T)
    assert len(prior)==198 and len(current)==204
    day=reg.T.parent/'human_feedback2249/day'
    outputs=read(day/'index.json')['outputs']
    for e in read(T/'batch.json')['episodes']:
        if 'host' not in e:continue
        v,i,k=e['version'],e['local'],e['group']
        path=(reg.batch_folder(k) if v<2254 else T/'newdata/batches')/e['host']['name']
        with np.load(path,allow_pickle=False) as z:
            assert sha(path)==e['host']['sha']
            j=z['j'];mask=z['m'];mask[:,24]=False
            adv=z['adv'][j].astype('float64')
            if 'net_hp' not in z:
                f=day/f'{v}_{i}.npz'
                assert sha(f)==outputs[f.name]
                with np.load(f,allow_pickle=False)as s:
                    assert np.array_equal(s['seq'],z['seq'])
                    net=s['damage'][:,0]-s['damage'][:,1]
            else:net=z['net_hp']
            assert net.sum()==e['dealt']-e['taken']
            cs=np.r_[0.,np.cumsum(net)]/2612.
            near=cs[np.minimum(j+45,len(net))]-cs[j]
            shift=np.expm1(prior[k,i]-current[k,i]).clip(-.2,.2) if v<=2253 else None
            fold=int(i in (2,4,6)) if v==2254 else int(e['round_id'] in (2,4,6,7,9,11)) if v==2253 else (v-2237)%2
            ds.append(dict(group=k,local=i,version=v,fold=fold,free=mask[:,12:].sum(1)>1,A=adv,near=near,shift=shift))
    rows=[]
    for fold in (0,1):
        learn=[d for d in ds if d['fold']!=fold]
        valid=[d for d in ds if d['fold']==fold and d['version']<=2253]
        scale={}
        for key in ['A','near']:
            mu=np.mean([x[key].mean()for x in learn])
            sd=np.sqrt(np.mean([np.mean((x[key]-mu)**2)for x in learn]))
            scale[key]=(mu,sd)
        for d in valid:
            row={k:d[k] for k in ('group','local','version','fold')}
            row['n']=int(d['free'].sum())
            for k,(mu,sd) in scale.items():
                x=((d[k]-mu)/sd).clip(-3.,3.)
                row[k]=float((x[d['free']]*d['shift'][d['free']]).mean()*1000)
            row['score']=.5*(row['A']+row['near'])
            rows.append(row)
    assert len(rows)==198
    (T/'offset.json').write_text(json.dumps(dict(rows=rows,code=sha(__file__),previous=sha(reg.T/'reference.json'),
       reference=sha(T/'reference.json'),dataset=sha(T/'batch.json')),ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print('Historical V2253 vs V2254',np.mean([r['score']for r in rows]))
if __name__=='__main__':run()
