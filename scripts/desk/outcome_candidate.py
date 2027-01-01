"""Bounded outcome-guided policy trial. Older actions have no imitation or PPO loss."""
import argparse
from copy import deepcopy
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.desk.outcome_estimates import action_classes,dataset,read,save,sha
from pvpbot2.checkpoint import load_checkpoint,save_checkpoint,capture_rng_state,restore_rng_state
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes

SEED=918227
HORIZONS=np.array([.20,.35,.45],np.float32)


class Exchange(nn.Module):
    """Dueling regression heads for experienced net HP at three physical horizons."""
    def __init__(self,d):
        super().__init__()
        self.base=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.position=nn.Linear(48,3)
        self.advantages=nn.Linear(48,33)

    def forward(self,x):
        z=self.base(x)
        u=self.advantages(z).reshape(-1,11,3)
        return self.position(z)[:,None]+u-u.mean(1,keepdim=True)


def train_values(d,device,work):
    tensor=lambda x:torch.as_tensor(x,device=device)
    train=~d['validation']
    x,y,valid,cls=map(tensor,[d['x'],d['y'],d['valid'],d['cls'].astype(np.int64)])
    # Draw folds by episode across both perspectives. Each training query gets
    # predictions only from networks fitted to other games. Holdout never trains.
    games=np.unique(d['game_id'][train])
    if len(games)<6:raise ValueError('not enough independent bouts')
    order=np.random.default_rng(SEED).permutation(games)
    by_game={g:i%3 for i,g in enumerate(order)}
    folds=np.array([by_game.get(g,-1) for g in d['game_id']])
    q=np.zeros((len(x),11,3),np.float64)
    count=np.zeros(len(x))
    state=[]
    for fold in range(3):
        fit=np.where(train&(folds!=fold))[0]
        query=np.where((~train)|(folds==fold))[0]
        if set(d['game_id'][query])&set(d['game_id'][fit]):raise ValueError('fold leakage')
        # Give each game equal total weight. Prevent a long bout from deciding every return.
        keys,indices,freq=np.unique(d['game_id'][fit],return_inverse=True,return_counts=True)
        weights=tensor((len(fit)/len(keys)/freq[indices]).astype(np.float32))
        for member in range(3):
            seed=SEED+10*fold+member
            torch.manual_seed(seed)
            model=Exchange(x.shape[1]).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
            idx=tensor(fit)
            for _ in range(16):
                for part in torch.randperm(len(idx),device=device).split(384):
                    ix=idx[part]
                    out=model(x[ix])
                    pred=out[torch.arange(len(ix),device=device),cls[ix]]
                    target=torch.clamp(y[ix]*8,-5.,5.)
                    loss=(((pred-target).square()*valid[ix]).sum(1)*weights[part]).mean()
                    loss=loss+.025*out.var(1,unbiased=False).sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
            with torch.no_grad():
                q[query]+=model(x[tensor(query)]).cpu().numpy()/8.
                count[query]+=1
            state.append(dict(seed=seed,fit_games=keys.tolist(),params={k:v.detach().cpu() for k,v in model.state_dict().items()}))
    torch.save(state,work/'exchange.pt')
    q=(q/count[:,None,None]).astype('f')
    if not np.isfinite(q).all():raise ValueError('invalid cross-fitted value')
    mse={}
    for role,use in [('all',~train),('host',~train&(d['side']==0)),('partner',~train&(d['side']==1))]:
        if not use.any():continue
        own=q[np.arange(len(q)),d['cls']]
        mse[role]=dict(rows=int(use.sum()))
        for key,arr in [('action',own),('no_change',np.zeros_like(own))]:
            mse[role][key]=[float(np.square((arr-d['y'])[use&d['valid'][:,i],i]).mean()) for i in range(3)]
    return q,mse


def supported_advantages(neural,kernel,confidence,classes):
    """Compete only actions sampled from the parent on the very same host state."""
    batch=np.arange(len(classes))[:,None]
    a=(neural@HORIZONS)[batch,classes]
    b=(kernel@HORIZONS)[batch,classes]
    conf=(confidence@HORIZONS)[batch,classes]
    permitted=(conf>=.07)&(classes!=10)
    n=np.maximum(permitted.sum(1,keepdims=True),1)
    def centered(v):return v-(v*permitted).sum(1,keepdims=True)/n
    v1,v2=centered(a),centered(b)
    # Two independent estimators must agree on direction. This is no claim of
    # causality: the live paired evaluation is the final gate.
    score=np.where(permitted&(v1*v2>0),np.sign(v1)*np.minimum(abs(v1),abs(v2))*conf,0.)
    # Match positive and negative mass without moving the zero of unsupported
    # or disputed choices. A context with evidence on just one side is skipped.
    def mass(v):return np.clip(v,0.,.04).sum(axis=1,keepdims=True)
    pos,neg=mass(score),mass(-score)
    shared=np.minimum(pos,neg)
    return (shared*(np.clip(score,0.,.04)/np.maximum(pos,1e-10)-
                    np.clip(-score,0.,.04)/np.maximum(neg,1e-10))).astype('f')


def mix_preferences(train, value):
    """Scale the two batch objectives independently of how rare an action is."""
    base=[p.grad.detach().clone() if p.grad is not None else None for p in train]
    for p in train:
        p.grad=None
    gain,_=value()
    (-gain).backward()
    def norm_squared(items):
        return sum((x*x).sum() for x in items if x is not None)
    size=float(norm_squared(base))**.5
    aux=float(norm_squared(p.grad for p in train))**.5
    if not (np.isfinite(size) and np.isfinite(aux) and min(size,aux)>1.e-8):
        raise ValueError('no admissible small auxiliary improvement')
    dot=sum(float((p.grad*b).sum()) for p,b in zip(train,base)
            if p.grad is not None and b is not None)
    with torch.no_grad():
        for p,b in zip(train,base):
            if p.grad is None:
                p.grad=b
            else:
                p.grad.mul_(size/aux)
                if b is not None:
                    p.grad.add_(b)
    return dict(exchange_gradient_norm=size,preference_gradient_norm=aux,
                gradient_cosine=dot/size/aux,relative_scale=size/aux)


def balance_exchange_sources(train, host_value, human_value, power=1.):
    """Interpolate equal objective weights and equal aggregate gradient scales.

    Only changes the weight of the two whole-archive objectives. Leave the
    original PPO state and the accumulated exchange gradient untouched.
    """
    def gradient_norm(fn):
        gain, _ = fn()
        grads = torch.autograd.grad(gain, train, allow_unused=True)
        return float(sum(g.square().sum() for g in grads if g is not None)) ** .5
    if not 0 < power <= 1:
        raise ValueError('invalid balance exponent')
    h = gradient_norm(host_value)
    p = gradient_norm(human_value)
    if not np.isfinite([h, p]).all() or min(h, p) < 1.e-8:
        raise ValueError('no admissible small auxiliary improvement')
    total = h**power + p**power
    return dict(host_norm=h, human_norm=p, power=power,
                host_weight=p**power/total, human_weight=h**power/total)


def build(source,work,target,device='cuda',*,balance_power=0.,movement_dir=None):
    if type(balance_power) not in (float,int) or not 0 <= balance_power <= 1:
        raise ValueError('invalid balance exponent')
    balance_sides = balance_power > 0
    if target.exists():raise FileExistsError(target)
    torch.set_num_threads(1)
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('host CUDA required')
    rng={'scenario':np.random.default_rng(0)}
    parent=sha(source/'manifest.json')
    model,meta,extra=load_checkpoint(source,env=None,device=device,model_class=BoundaryMaskablePPO,generators=rng)
    restored=capture_rng_state(rng)
    receipt=read(work/'returns.json')
    paths=[Path(x['path']) for x in receipt['sources']]
    d=dataset(paths,meta['normalization']['config']['schema'])
    if d['proof']!=receipt['sources'] or receipt['job']['input']!=sha(work/'features.npz'):
        raise ValueError('auxiliary sources changed')
    with np.load(work/'features.npz',allow_pickle=False) as cached:
        for k,v in [('x',d['x']),('y',d['y']),('actions',d['cls']),('groups',d['game_id']),
                    ('valid',d['valid']&~d['validation'][:,None])]:
            if not np.array_equal(cached[k],v):raise ValueError('outcome fit is stale')
    with np.load(work/'returns.npz',allow_pickle=False) as scores:
        knn,confidence=scores['q'],scores['confidence']
    if sha(work/'returns.npz')!=receipt['estimates_sha256']:
        raise ValueError('unverified remote estimates')
    q,mse=train_values(d,device,work)
    if knn.shape!=q.shape or confidence.shape!=q.shape:raise ValueError('mismatched payoff classes')
    torch.manual_seed(SEED)
    policy=model.policy
    policy.set_training_mode(False)
    params=dict(policy.named_parameters())
    original={k:p.requires_grad for k,p in params.items()}
    trainable=[k for k in params if original[k] and 'value' not in k and 'embedding' not in k]
    for k,p in params.items():p.requires_grad_(k in trainable)
    before,adam=parameter_hashes(model),optimizer_state_hashes(model)
    # These are only observations for querying the current strategy. No
    # human or frozen actor input serves as a supervised actor label.
    idx=np.where((~d['validation']) & (d['origin']=='host_decision') & (d['side']==0))[0]
    if not len(idx):raise ValueError('no host-only actor queries')
    xs=torch.as_tensor(d['obs'][idx],device=device)
    masks=d['masks'][idx]
    def dist(indices):
        return policy.get_distribution(xs[indices],action_masks=masks[indices])
    acts=[];lp=[];draws=16
    with torch.no_grad():
        for seg in np.array_split(np.arange(len(xs)),int(np.ceil(len(xs)/128))):
            distribution=dist(seg)
            choices=[distribution.sample() for _ in range(draws)]
            acts.append(torch.stack(choices,1))
            lp.append(torch.stack([distribution.log_prob(a) for a in choices],1))
    actions=torch.cat(acts)
    old=torch.cat(lp)
    classes=action_classes(actions.cpu().numpy(),d['x'][idx,6:7]>0)
    returns=supported_advantages(q[idx],knn[idx],confidence[idx],classes)
    use=np.where(np.ptp(returns,axis=1)>1e-5)[0]
    if len(use)<40 or not np.isfinite(returns).all():
        raise ValueError('insufficient distinct supported choices')
    advantage=torch.as_tensor(returns,device=device)
    advantage=advantage/advantage[use].square().mean().sqrt().clamp_min(1e-5)
    def evaluate(seg):
        current=dist(seg)
        return torch.stack([current.log_prob(action) for action in actions[seg].unbind(dim=1)],1)
    # Conservative single first-order improvement step. A single shared
    # direction permits exact backtracking without touching PPO Adam state.
    train=[params[k] for k in trainable]
    policy.zero_grad(set_to_none=True)
    for seg in np.array_split(use,int(np.ceil(len(use)/96))):
        loss=-(advantage[seg]*evaluate(seg)).sum()/(draws*len(use))
        loss.backward()
    proposal=None
    if (work/'legal_inputs.json').is_file():
        from scripts.desk.human_transfer import ranking
        # Extra observed combat rows can estimate returns but may lack full
        # policy observations. The signed choices use only the legal views.
        legal_paths=[Path(x) for x in read(work/'legal_inputs.json')['paths']]
        if not legal_paths or paths[:len(legal_paths)]!=legal_paths:
            raise ValueError('unbound legal actor sources')
        for file in paths[len(legal_paths):]:
            with np.load(file,allow_pickle=False) as extra_data:
                if not (extra_data['origin']=='human_exam_host').all():
                    raise ValueError('unexpected source outside legal views')
        proposal=ranking(policy,legal_paths,device,movement_dir=movement_dir)
    elif movement_dir is not None:
        raise ValueError('earlier movement requires signed human samples')
    pref=None
    own_value=human_value=None
    if (work/'host_choices.npz').is_file():
        if proposal is None:
            raise ValueError('missing player side of bilateral preferences')
        from scripts.desk.host_outcome_choices import ranking as host_ranking
        own_value,host_report=host_ranking(policy,work,legal_paths,device)
        human_value,details=proposal
        details['host_exchanges']=host_report
        if balance_sides:
            weights=balance_exchange_sources(train,own_value,human_value,balance_power)
            details['source_balance']=weights
        def bilateral():
            actor,actor_max=own_value()
            person,person_max=human_value()
            if balance_sides:
                return (weights['host_weight']*actor+weights['human_weight']*person,
                        torch.maximum(actor_max,person_max))
            return .5*(actor+person),torch.maximum(actor_max,person_max)
        proposal=bilateral,details
    elif balance_sides:
        raise ValueError('source balancing requires both signed exchange archives')
    if proposal is not None:
        value,pref=proposal
        # Compare an explicit legal candidate with alternatives under the same
        # observation. Outcome-weighted preferences stay out of the PPO buffer.
        pref.update(mix_preferences(train,value))
    g=nn.utils.clip_grad_norm_(train,1.,error_if_nonfinite=True)
    start={k:params[k].detach().clone() for k in trainable}
    tries=[]
    with torch.no_grad():
        # Prior paired trials accepted steps around .00094. Skip implausibly
        # large probes to reduce the gap between human practice blocks.
        for halvings in range(6 if proposal is not None else 0,12):
            step=.12/(2**halvings)
            for k in trainable:
                p=params[k]
                if p.grad is not None:p.copy_(start[k]-step*p.grad)
            delta=torch.cat([evaluate(seg) for seg in np.array_split(np.arange(len(xs)),int(np.ceil(len(xs)/128)))])-old
            shift=float((advantage[use]*delta[use]).mean())
            drift=float((delta.exp()-1-delta).mean())
            high=float(torch.quantile(delta.abs().flatten(),.99))
            tries.append(dict(step=step,estimated_gain=shift,empirical_kl=drift,p99_abs_logp=high))
            if proposal is not None:
                direct,maximum=value()
                tries[-1].update(proposal_gain=float(direct),max_proposal_log_odds=float(maximum))
                if own_value is not None:
                    host_gain,player_gain=float(own_value()[0]),float(human_value()[0])
                    tries[-1].update(host_exchange_gain=host_gain,human_exchange_gain=player_gain)
                    if not (host_gain>0 and player_gain>0):
                        continue
                if not (direct>0 and maximum<.35):continue
            if shift>0 and drift<.003 and high<.25 and torch.isfinite(delta).all():break
        else:
            save(work/'rejected_update.json',dict(line_search=tries,preferences=pref,parent=parent))
            raise ValueError('no admissible small auxiliary improvement')
    policy.zero_grad(set_to_none=True)
    for k,p in params.items():p.requires_grad_(original[k])
    after=parameter_hashes(model)
    changed={k for k,v in after.items() if v!=before[k]}
    if not changed or not changed.issubset(trainable) or optimizer_state_hashes(model)!=adam:
        raise RuntimeError('unexpected optimizer or parameter change')
    method='legal_human_outcome_preferences_v2' if (work/'legal_inputs.json').is_file() else 'cross_game_action_value_trial_v1'
    report=dict(method=method,source=str(source),parent_sha=parent,
        estimator=receipt,network_validation_mse=mse,network_sha=sha(work/'exchange.pt'),device=str(device),
        actor_contexts=len(idx),supported_contexts=len(use),draws_per_context=draws,
        auxiliary_grad_norm=float(g),line_search=tries,weights_changed=sorted(changed),
        old_ppo_replays=0,new_ppo_updates=0,human_action_targets=0,critic_preserved=True,ppo_adam_preserved=True,
        limitations='Observed exchanges are confounded. A trial must pass independent live tests.',
        code={p.name:sha(p) for p in Path(__file__).parent.glob('*outcome*.py')})
    if method=='legal_human_outcome_preferences_v2':
        report['legal_proposals']=pref
        report['human_preference_pairs']=(pref or {}).get('human_preference_pairs',0)
        report['human_action_targets_note']='No human actions in PPO or clone loss. Measured exchanges can guide pairwise actor preferences.'
        report['code'].update({p.name:sha(p) for p in Path(__file__).parent.glob('animation_*.py')})
        if own_value is not None:
            report['method']='bilateral_measured_exchange_preferences_v3'
            if balance_sides:
                report['method']='bilateral_balanced_exchange_preferences_v4'
            if movement_dir is not None:
                report['method']='bilateral_preparation_preferences_v5'
            report['code'].update({p.name:sha(p) for p in Path(__file__).parent.glob('host_*.py')})
        report['filtered_sources']=[dict(archive=str(p),audit=sha(p.parent/'audit.json')) for p in legal_paths]
        report['return_only_sources']=[str(p) for p in paths[len(legal_paths):]]
        report['code'].update({p.name:sha(p) for p in Path(__file__).parent.glob('human_*.py')})
    version=meta['manifest']['policy_version']+1
    model.boundary_policy_version=version
    if isinstance(extra,dict):extra['policy_version']=version
    manifest=dict(deepcopy(meta['manifest']),policy_id=f'outcome_trial_B_{version}',status='unverified_auxiliary_candidate',
                  learning_role='main',policy_version=version,auxiliary_trial=report)
    restore_rng_state(restored,rng)
    save_checkpoint(model,target,manifest=manifest,extra_state=extra,generators=rng,
                    fixed_normalization=meta['normalization']['config'])
    check,_,_=load_checkpoint(target,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    if (parameter_hashes(check)!=after or optimizer_state_hashes(check)!=adam or sha(source/'manifest.json')!=parent
            or (check.num_timesteps,check._n_updates)!=(meta['num_timesteps'],meta['n_updates'])):
        raise ValueError('failed policy state recovery')
    save(work/'candidate.json',dict(report,checkpoint=str(target),sha=sha(target/'manifest.json')))
    print(json.dumps(dict(version=version,supported=len(use),total=len(idx),accepted=tries[-1],mse=mse)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','work','target'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=p.parse_args()
    build(args.source.resolve(),args.work.resolve(),args.target.resolve(),args.device)
