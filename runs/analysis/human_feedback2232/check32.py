"""Measure drift by summing the full joint distribution over 9x3x16 legal action combinations."""
from fit32 import *
from pvpbot2.retreat_roll_exploration import DIRECTIONS
from runs.analysis.human_feedback2231.registry31 import verified_model as parent_check
def load_update():
    rec=read(TRAIN/'fit.json')
    assert rec['source']==bind.actor(2231)[1] and rec['state']==sha(TRAIN/'state.pt') and rec['dataset']==sha(T/'batch.json')
    saved=torch.load(TRAIN/'state.pt',map_location='cpu',weights_only=True)
    assert saved['step']==rec['steps']
    return saved
def joint(p,x,m,a):
    q=p.get_distribution(x,action_masks=m)
    logp=q.log_prob(a).double()
    u=q.base
    d=u.distributions[0].probs;sprint=u.distributions[1].probs
    mat=torch.zeros((len(x),9,3,16),dtype=torch.float64)
    for di in range(9):
        for sp in range(3):
            y=d[:,di]*sprint[:,sp]
            if y.max()<=0:continue
            dr=torch.full((len(x),),di,dtype=torch.long)
            t=u._tactic_for(dr,torch.full_like(dr,sp)).probs
            mat[:,di,sp,:]=((1-q.alpha)*y).double()[:,None]*t.double()
    for j,di in enumerate(DIRECTIONS):
        mat[:,di,0,1]+=q.alpha*q.target[:,j]
    assert torch.isfinite(mat).all() and mat.min()>=0
    assert torch.max(torch.abs(mat.sum((1,2,3))-1))<2e-5
    assert mat[:,:,:,12].sum()==0
    assert torch.allclose(mat[torch.arange(len(a)),a[:,0],a[:,1],a[:,2]],logp.exp(),atol=2e-6,rtol=1e-4)
    return mat
@torch.no_grad()
def measure():
    psutil.Process().cpu_affinity(list(range(12,20)))
    torch.set_num_threads(2)
    pre,meta,_=get();post,_,_=get();up=load_update()
    post.policy.load_state_dict(up['policy'],strict=True)
    assert parent_check(post,meta['manifest'])
    group={}
    data=dataset()
    for role in ['host','human']:
        kl=[];tv=[];p=torch.zeros(16,dtype=torch.float64);q=p.clone()
        for d in data:
            if d['side']!=role:continue
            for ind,x,a,m in chunks(d):
                before=joint(pre.policy,x,m,a)
                after=joint(post.policy,x,m,a)
                mass=torch.from_numpy(d['mass'][ind])
                for mat in (before,after):
                    mat*=1.-mass[:,None,None,None]
                    mat[:,0,0,12]+=mass
                assert torch.equal(pre.policy.predict_values(x),post.policy.predict_values(x))
                assert torch.equal(before>0,after>0)
                kl.append((before*(torch.log(before.clamp_min(1e-40))-torch.log(after.clamp_min(1e-40)))).sum((1,2,3)))
                tv.append(.5*(after-before).abs().sum((1,2,3)))
                p+=before.sum((0,1,2));q+=after.sum((0,1,2))
        kl=torch.cat(kl);tv=torch.cat(tv)
        group[role]=dict(n=len(kl),mean_KL=float(kl.mean()),max_KL=float(kl.max()),mean_TV=float(tv.mean()),
            p95_TV=float(tv.quantile(.95)),max_TV=float(tv.max()),expected_baseline=p.tolist(),expected_updated=q.tolist(),unchanged_support=True)
        print(role,float(kl.mean()),float(tv.mean()),float(tv.max()),p[1:4].tolist(),q[1:4].tolist(),flush=True)
    write(TRAIN/'drift.json',dict(result=group,fit=sha(TRAIN/'fit.json'),script=sha(__file__)))
if __name__=='__main__':measure()
