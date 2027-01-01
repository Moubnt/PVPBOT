"""One offline update from both sides of all 12 games. No special sampling of situations or moves."""
from source32 import *
import psutil,math
from collections import defaultdict
from pvpbot2.model_migration import optimizer_state_hashes
BATCH=192
SEED=2232
STEPS=3
RATE=0.000018
TRAIN=T/'update'
def params(policy):
    return {k:p for k,p in policy.named_parameters() if 'value' not in k and 'embedding' not in k and not k.startswith(('running_heavy_readout.','neutral_light_readout.'))}
def chunks(d):
    for i in range(0,len(d['a']),BATCH):
        ind=slice(i,i+BATCH)
        yield ind,torch.from_numpy(d['x'][ind]),torch.from_numpy(d['a'][ind]),d['m'][ind]
def dataset():
    card=read(T/'batch.json')
    assert __debug__ and card['builder']==sha(T/'batch32.py') and card['estimator']==sha(C/'returns26.py')
    assert len(card['episodes'])==len({e['episode']for e in card['episodes']})==12
    result=[]
    for e in card['episodes']:
        for key in ('host','human'):
            audit=e[key]
            src=T/'batches'/audit['name'];assert sha(src)==audit['sha']
            with np.load(src,allow_pickle=False)as z:
                d={k:z[k]for k in ('x','a','m','j','adv','r','seq','partial','mass')}
                if key=='host':d['logged_lp']=z['logged_lp']
            d.update(side=key,game=e['local'],group=e['group'],version=e['version'])
            d['A']=d['adv'][d['j']].astype('float64')
            assert len(d['a'])==audit['n'] and np.isfinite(d['A']).all() and np.array_equal(d['m'][:,24],d['mass']>0)
            d['m'][:,24]=False
            result.append(d)
    return result
from pvpbot2.retreat_roll_exploration import DIRECTIONS
def objective(policy,d,ind,x,a,m):
    q=policy.get_distribution(x,action_masks=m)
    lp=q.log_prob(a).double()
    typ=torch.from_numpy(d['partial'][ind])
    if typ.any():
        # Exact marginal likelihood of observed components. Never score fictitious waiting.
        dr,sp=a[:,0],a[:,1]
        ix=torch.arange(len(x))
        dp=q.base.distributions[0].probs[ix,dr]
        pp=q.base.distributions[1].probs[ix,sp]
        roll=q.alpha*sum(q.target[:,j]*(dr==di)for j,di in enumerate(DIRECTIONS))
        direction=(1-q.alpha)*dp+roll
        pair=(1-q.alpha)*dp*pp+roll*(sp==0)
        pair_log=torch.log(pair.double().clamp_min(1e-35))
        lp=torch.where(typ==1,pair_log,lp)
        lp=torch.where(typ==2,torch.log(direction.double().clamp_min(1e-35)),lp)
        lp=torch.where(typ==3,lp-pair_log,lp)
        if (typ==4).any():
            check=a.clone()
            check[:,2]=10
            pr=(q.log_prob(check).double()-pair_log).clamp(max=-1e-12).exp()
            lp=torch.where(typ==4,torch.log1p(-pr),lp)
    return lp+torch.log1p(-torch.from_numpy(d['mass'][ind]))
@torch.no_grad()
def evaluate(policy,d):
    vals=[]
    for ind,x,a,m in chunks(d):
        score=objective(policy,d,ind,x,a,m)
        assert torch.isfinite(score).all() and (score>-1e5).all()
        vals.append(score.double().numpy().copy())
    return np.concatenate(vals)
def configure(policy,stream):
    stats=[]
    for role in ('host','human'):
        data=[d for d in stream if d['side']==role]
        assert len(data)==12
        mu=np.mean([d['A'].mean() for d in data])
        sd=math.sqrt(np.mean([((d['A']-mu)**2).mean() for d in data]))
        assert sd>0
        for d in data:
            ref=evaluate(policy,d)
            d['ref']=ref
            z=(d['A']-mu)/sd
            info=dict(version=d['version'],game=d['game'],group=d['group'],role=role,observations=len(ref),mean_A=float(mu),std_A=sd)
            if role=='host':
                # The logged likelihood is the exact distribution that acted.
                # Both groups logged the fixed parent. Check exact action probabilities before fitting.
                ratio=np.exp(ref-d['logged_lp'])
                if d['version']==2231:assert np.max(abs(ratio-1))<.0013
                info.update(ratio_min=float(ratio.min()),ratio_max=float(ratio.max()),ratio_clipped=int((abs(ratio-1)>.2).sum()),
                            ess=float(ratio.sum()**2/(ratio**2).sum()))
                w=np.clip(z,-3.,3.)*np.clip(ratio,.8,1.2)
            else:
                # Advantage weighted regression of demonstrated legal actions, no pseudo-logprob of human behavior.
                # Weight normalisation is global rather than per-outcome, preserving between-game advantages.
                w=np.exp(np.clip(z,-2.,2.))
            d['weight']=w;stats.append(info)
        normalizer=np.mean([np.mean(abs(d['weight']))for d in data])
        for d in data:d['weight']/=normalizer*len(d['a'])*len(stream)
    return stats
def diagnostics(policy,stream):
    scores=[];allstats={}
    for d in stream:
        new=evaluate(policy,d)
        diff=new-d['ref']
        scores.append(dict(side=d['side'],game=d['game'],group=d['group'],version=d['version'],weighted_gain=float(diff@d['weight']),
                           mean_absolute_change=float(np.abs(diff).mean()),max_absolute_change=float(np.abs(diff).max())))
    for role in ('host','human'):
        sel=[s for s in scores if s['side']==role]
        allstats[role]=dict(gain=sum(s['weighted_gain']for s in sel),abs_log_change=float(np.mean([s['mean_absolute_change']for s in sel])),
                    max_log_change=max(s['max_absolute_change']for s in sel))
    return dict(games=scores,summary=allstats)
def run():
    assert __debug__ and not (H/'v2232').exists()
    psutil.Process().cpu_affinity(list(range(12,20)))
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED);np.random.seed(SEED)
    base,meta,extra=get()
    net=base.policy;net.set_training_mode(False)
    original={k:p.detach().clone()for k,p in net.state_dict().items()}
    native=optimizer_state_hashes(base)
    trained=params(net)
    for k,p in net.named_parameters():p.requires_grad_(k in trained)
    print('eligible parameters',sum(x.numel()for x in trained.values()),flush=True)
    opt=torch.optim.Adam(trained.values(),lr=RATE,eps=1e-5)
    stream=dataset()
    stats=configure(net,stream)
    evidence=[]
    for epoch in range(STEPS):
        total=0.;opt.zero_grad(set_to_none=True)
        for d in stream:
            for ind,x,a,m in chunks(d):
                lp=objective(net,d,ind,x,a,m)
                change=lp-torch.from_numpy(d['ref'][ind])
                w=torch.from_numpy(d['weight'][ind])
                if d['side']=='host':
                    ratio=change.exp()
                    component=torch.minimum(w*ratio,w*ratio.clamp(.9,1.1))
                else:component=w*change
                loss=-component.sum()
                assert torch.isfinite(loss)
                loss.backward()
                total+=float(loss.detach())
        grad=torch.nn.utils.clip_grad_norm_(list(trained.values()),max_norm=.5,error_if_nonfinite=True)
        assert grad>0
        opt.step()
        evidence.append(dict(epoch=epoch+1,loss=total,grad_norm=float(grad)))
        print(evidence[-1],flush=True)
    metrics=diagnostics(net,stream)
    print('in-sample only',metrics['summary'])
    assert native==optimizer_state_hashes(base)
    changed=[]
    for k,x in net.state_dict().items():
        if torch.equal(x,original[k]):continue
        assert torch.isfinite(x).all() and k in trained
        changed.append(k)
    assert changed and len(stats)==24
    TRAIN.mkdir(exist_ok=True)
    state=TRAIN/'state.pt'
    torch.save(dict(policy=net.state_dict(),names=list(trained),adam=opt.state_dict(),cpu_rng=torch.get_rng_state(),step=STEPS),state)
    result=dict(policy=2232,parent=2231,source=bind.actor(2231)[1],parent_branch=SPEC,dataset=sha(T/'batch.json'),fit=sha(__file__),seed=SEED,
      method='full-game paired offline update, bounded importance actor gradient and return-weighted human regression',
      actor_per_step_ratio=[.8,1.2],local_clip=[.9,1.1],gamma=base.gamma,host_lambda=base.gae_lambda,human_lambda=1.,
      human_reward='POV health deltas / 2612 plus result. No imputed automaton costs or human sampling probabilities.',
      human_fit='exp(clip(standardized full return minus fixed value,-2,2)); no sign labels',
      host_fit='logged rewards incl costs, SB3 GAE, standardized per side, action importance correction',
      steps=STEPS,rate=RATE,full_game_count=12,physical_only=True,extra_labels=0,extra_rules=0,ppo_updates=0,
      weights='Same game and side factors before reward weighting. Absolute mass 1/2 per role.',
      parameters=changed,optimizer='offline torch.optim.Adam with separate state; native optimizer untouched',
      source_stats=stats,history=evidence,metrics=metrics,state=sha(state),samples={role:sum(len(d['a'])for d in stream if d['side']==role) for role in ('host','human')})
    write(TRAIN/'fit.json',result)
if __name__=='__main__':run()
