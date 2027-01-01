"""Check the actual conditional reset probabilities on held-out frames and
the fitted parent-controlled contrast. Never assign simulated HP."""
from check48 import *
from runs.analysis.human_feedback2248.calibration48 import attach
from collections import defaultdict

@torch.no_grad()
def go():
    runtime()
    torch.set_num_threads(1)
    fit=read(TRAIN/'fit.json')
    policy=src.get(BASE)[0].policy
    policy.load_state_dict(load_update()['policy'],strict=True)
    payload=read(TRAIN/'calibration48.json')
    assert sha(TRAIN/'calibration48.json')==fit['calibration48_sha']
    assert sha(T/'calibration48.py')==fit['calibration48_code']
    assert sha(T/'delayed48.py')==fit['calibration48_fit']
    with np.load(TRAIN/'host_pairs.npz') as a:
        p=a['ta'];idx={(v,n):i for i,(v,n)in enumerate(zip(a['version'],a['seq']))}
    items=[]
    keys=read(T/'chain/slices.json')
    for ep in read(T/'batch.json')['episodes']:
        if 'host' not in ep:continue
        path=T/'batches'/ep['host']['name']
        assert sha(path)==ep['host']['sha']
        with np.load(path)as f:
            m=f['m'].astype(bool);m[:,24]=False
            ii=np.flatnonzero(m[:,22] & m[:,12])
            if not len(ii):continue
            x=f['x'][ii];a=f['a'][ii];mask=m[ii];mass=f['parent_mass'][ii]
            v=ep['version']
            seq=f['seq'][f['j'][ii]]
            for j,s in enumerate(seq):
                items.append((x[j],a[j],mask[j],mass[j],v,ep['local'],int(s),idx[v,s]))
    def view():
        rows=[]
        for pos in range(0,len(items),128):
            block=items[pos:pos+128]
            x,a,m,mass=[np.stack([r[i] for r in block])for i in range(4)]
            r=joint(policy,torch.from_numpy(x),m,torch.from_numpy(a))
            rows.extend(with_fixed_jump(r,mass).sum((1,2)).cpu().numpy())
        return np.array(rows)
    plain=view()
    attached=attach(policy,payload)
    trained=view()
    grouped=defaultdict(list); ledger=[]
    assert abs(trained-p[[o[-1] for o in items],1]).max()<2.e-5
    for row,un,post in zip(items,plain,trained,strict=True):
        x,a,m,w,v,g,s,i=row
        before=p[i,0]
        d=dict(v=v,g=g,s=s,played=int(a[2]),prior=float(before[10]),plain=float(un[10]),new=float(post[10]),
               other_shift=float(abs(np.delete(un-post,[0,10])).max()))
        changed=np.abs(un-post).max()>1.e-6
        if changed:
            ledger.append(d)
            assert np.flatnonzero(m[12:]).tolist()==[0,10]
            assert (x[attached._self_idx],x[attached._enemy_idx])in attached.coefficients
            assert 0.<d['new']<1. and d['other_shift']<1.e-6
            b=with_fixed_jump(joint(policy,torch.from_numpy(x[None]),m[None],torch.from_numpy(a[None])),np.array([w])).sum((1,2))[0].cpu().numpy()
            assert abs(post-b).max()<2.e-5
        for tag in ('chain_reset_other_rolling_control','chain_reset_selected_lost','chain_reset_rolling_vs_third','chain_reset_skipped'):
            if s in keys[str(v)].get(tag,[]):grouped[tag].append(d)
        if v==BASE and g>=11:grouped['two'].append(d)
        grouped['all'].append(d)
        if not changed:grouped['same'].append(d)
    assert ledger
    summary={}
    for tag,events in grouped.items():
        summary[tag]=dict(n=len(events),duels=len(set((o['v'],o['g'])for o in events)),
          **{k:float(np.mean([o[k]for o in events])) for k in ['prior','plain','new']},
          max_effect=float(max(abs(o['plain']-o['new'])for o in events)))
    doc=dict(summary=summary,changed=ledger,fit=sha(TRAIN/'fit.json'),pairs=sha(TRAIN/'host_pairs.npz'),
             split=sha(T/'chain/slices.json'),code=sha(__file__),comments='Full fit response differences, not independent match outcomes.')
    write(T/'reset_audit.json',doc)
    print(summary)
if __name__=='__main__':go()
