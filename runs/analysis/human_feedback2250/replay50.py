"""Evaluate the preselected direction on the twelve latest duels before the full refit.
Reuse exact, calibrated policy distributions. The ABBA set is not a final test.
"""
from train50 import *
from check49 import with_fixed_jump
import spacing50 as sp
import csv

@torch.no_grad()
def vector(net,d):
    out=[]
    for ix,x,a,m in chunks(d):
        p=with_fixed_jump(joint(net,x,m,a),d['parent_mass'][ix])
        out.append(p.sum((1,2)).numpy())
    return np.concatenate(out)
def stats(ds,pre,post):
    rows=[]
    for d,p,q in zip(ds,pre,post):
        t=d['a'][:,2]
        valid=d['free_tactic']
        used=np.arange(len(p))
        score=np.clip((q[used,t]-p[used,t])/np.maximum(p[used,t],1.e-10),-.2,.2)
        a=d['A'];b=d['near']
        def metric(z):return float(np.mean((((z-z.mean())/max(.001,z.std())).clip(-3,3)*score)[valid])*1000)
        roll=d['m'][:,13]&valid;g=d['idx']
        rows.append(dict(game=g,version=d['version'],advantage=metric(a),exchange=metric(b),
            light_change=float((q-p)[:,2][d['m'][:,14]&valid].mean()),roll_change=float((q-p)[:,1][roll].mean()),
            tv=float(.5*np.abs(q-p).sum(1).mean()),
            opening={str(int(s)):[float(p[i,2]),float(q[i,2])]for i,s in enumerate(d['seq_id']) if g==1 and s in (1180,1235,1293)}))
    out={}
    for typ,sub in [('all',rows),('parent',[r for r in rows if r['version']==BASE]),('old',[r for r in rows if r['version']==2241])]:
        out[typ]={k:float(np.mean([r[k]for r in sub]))for k in ('advantage','exchange','light_change','roll_change','tv')}
        out[typ]['proxy']=.5*(out[typ]['advantage']+out[typ]['exchange'])
    return dict(rows=rows,summary=out)
def experiment():
    runtime()
    obj,meta,_=src.get(BASE);net=obj.policy
    ds=[d for d in newdata()if d['side']=='host']
    assert len(ds)==12
    seed=deepcopy(net.state_dict())
    print('checking prefit',flush=True)
    before=[vector(net,d)for d in ds]
    z=sp.data()
    assert len(np.unique(z['id']))==216
    torch.set_num_threads(1)
    files={}
    for name,scale,smooth in [('local',.85,.9),('shared',.85,1.4),('slight',.44,1.4)]:
        head,op,audit,shift=sp.learn(z,np.ones(len(z['id']),bool),scale,smooth)
        f=T/f'head_{name}.pt'
        torch.save(dict(head=head.state_dict(),optimizer=op.state_dict(),audit=audit,source=sha(T/'spacing50.py'),scale=scale,smooth=smooth),f)
        files[name]=sha(f)
    torch.set_num_threads(3)
    print('heads ready',flush=True)
    while not (T/'cross.json').exists():time.sleep(2)
    cross=read(T/'cross.json')
    name,kind=cross['mode'],cross['spacing']
    proposed=torch.load(T/f'head_{kind}.pt',weights_only=True,map_location='cpu')
    head={'spacing_light_readout.net.'+k:v for k,v in proposed['head'].items()}
    candidates=[torch.load(T/f'cv{fold}_{name}.pt',map_location='cpu',weights_only=True)for fold in (0,1)]
    center={k:(candidates[0][k]+candidates[1][k])*.5 for k in candidates[0]}
    ev={}
    for label,patch in [('head',head),('core',center),('together',{**center,**head})]:
        net.load_state_dict({**seed,**patch})
        after=[vector(net,d)for d in ds]
        ev[label]=stats(ds,before,after)
        print(label,ev[label]['summary'],ev[label]['rows'][0]['opening'],flush=True)
    write(T/'latest.json',dict(source=sha(__file__),cross_sha=sha(T/'cross.json'),heads=files,results=ev,
        models=[sha(T/f'cv{fold}_{name}.pt')for fold in (0,1)],dataset=sha(N/'pool.json')))
if __name__=='__main__':experiment()
