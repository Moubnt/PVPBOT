"""One offline supervised proposal from whole human games. No changes to live masks or PPO."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from pvpbot2 import training_desk as desk
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from scripts.train_human_clone import dataset, sha, tactic_probabilities


def examples(source, normal, folder):
    (o,a,m),meta=dataset(folder,normal)
    rows=desk.read(folder/'source_rows.json')
    if (len(rows)!=len(o) or Path(meta['source_checkpoint'])!=source or
            not meta['no_future_features'] or not meta['physical_wait_and_movement_retained'] or
            meta['source_evidence'].get(str(source/'manifest.json'))!=sha(source/'manifest.json') or
            any(sha(Path(p))!=digest for p,digest in meta['source_evidence'].items())):
        raise ValueError('演示动作和来源模型未对齐')
    games=np.array([r['round'] for r in rows])
    keep=m[:,12:].sum(1)>1
    tensors=[torch.as_tensor(t[keep]) for t in (o,a,m,games)]
    return tensors


def logits_input(policy, observations, masks):
    head=policy.action_net
    captured=[]
    hook=head.register_forward_pre_hook(lambda mod,args:captured.append(args[0].detach()))
    try:
        policy.get_distribution(observations,action_masks=masks)
    finally:
        hook.remove()
    latent,=captured
    # Measure the complete stored head transform, including any saved rank-one axis.
    parts=[]
    for i in range(0,latent.shape[1],len(head.weight)):
        n=min(len(head.weight),latent.shape[1]-i)
        w=torch.zeros_like(head.weight)
        w[:n,i:i+n]=torch.eye(n)
        parts.append(torch.func.functional_call(head,{'weight':w,'bias':torch.zeros_like(head.bias)},(latent,))[:,:n])
    return torch.cat(parts,dim=1).double()


@torch.no_grad()
def metrics(policy,data):
    obs,actions,masks,games=data
    all_p=[]
    for lo in range(0,len(obs),192):
        sl=slice(lo,lo+192)
        dist=policy.get_distribution(obs[sl],action_masks=masks[sl])
        all_p.append(tactic_probabilities(dist,actions[sl],16))
    p=torch.cat(all_p)
    target=actions[:,2]
    score=-p[torch.arange(len(p)),target].log()
    if not torch.isfinite(score).all():raise ValueError('示范样本概率无效')
    by_game={int(g):float(score[games==g].mean()) for g in games.unique()}
    return dict(choices=len(p),mean_game_loss=float(np.mean(list(by_game.values()))),by_game=by_game,
                event_loss=float(score[target!=0].mean()),
                counts=torch.bincount(target,minlength=16).tolist(),expected=p.sum(0).tolist(),
                on_target={int(k):float(p[target==k,k].mean()) for k in target.unique()},
                light_on_wait=float(p[(target==0)&masks[:,14],2].mean()))


def fit(model,training,calibration,event_weight,penalty,first):
    """Ridge-constrained maximum likelihood on the original categorical policy."""
    policy=model.policy
    head=policy.action_net
    obs,actions,masks,games=training
    with torch.no_grad():
        x=logits_input(policy,obs,masks)
        ref=logits_input(policy,*calibration)
        features=torch.cat((x,ref))
        center=features.mean(0)
        covariance=(features-center).T@(features-center)/len(features)
        eig,axes=torch.linalg.eigh(covariance)
        transform=axes/(eig.clamp_min(0)+.05).sqrt()
        original=head.weight.detach().clone()
        intercept=head.bias.detach().clone()
    weights=torch.where(actions[:,2]==0,1.,float(event_weight)).double()
    for g in games.unique():
        weights[games==g]/=weights[games==g].sum()
    weights/=weights.sum()
    old=[p.requires_grad for p in policy.parameters()]
    policy.requires_grad_(False)
    head.weight.requires_grad_(True)
    head.bias.requires_grad_(True)
    # Optimize in the measured coordinates with a standard solver. Convert the
    # gradient of the original head back through the linear change of basis.
    beta=torch.zeros((15-first,x.shape[1]+1),dtype=torch.float64,requires_grad=True)
    solver=torch.optim.LBFGS([beta],lr=1.,max_iter=30,line_search_fn='strong_wolfe')

    @torch.no_grad()
    def apply():
        delta=beta[:,1:]@transform.T
        head.weight[first:15].copy_(original[first:15]+delta)
        head.bias[first:15].copy_(intercept[first:15]+beta[:,0]-delta@center)

    def objective():
        apply()
        policy.zero_grad(set_to_none=True)
        value=0.
        for lo in range(0,len(obs),192):
            sl=slice(lo,lo+192)
            dist=policy.get_distribution(obs[sl],action_masks=masks[sl])
            # Direction and sprint parameters are frozen. Use the native joint
            # likelihood so conditional masks and exploration mixtures are retained.
            loss=-(weights[sl]*dist.log_prob(actions[sl])).sum()
            loss.backward()
            value+=float(loss.detach())
        with torch.no_grad():
            gb=head.bias.grad[first:15].double()
            gw=head.weight.grad[first:15].double()-gb[:,None]*center
            beta.grad=torch.cat((gb[:,None],gw@transform),dim=1)+penalty*beta
            if not torch.isfinite(beta.grad).all():raise ValueError('拟合梯度异常')
            return value+float(beta.square().sum())*penalty/2

    try:
        solver.step(objective)
        apply()
    finally:
        policy.zero_grad(set_to_none=True)
        for p,flag in zip(policy.parameters(),old):p.requires_grad_(flag)
    with torch.no_grad():
        raw_delta=(ref@(head.weight[first:15]-original[first:15]).double().T+
                   (head.bias[first:15]-intercept[first:15]).double())
    return dict(squared_norm=float(beta.detach().square().sum()),steps=solver.state[beta]['n_iter'],
                rms_delta=raw_delta.square().mean(0).sqrt().tolist())


def propose(source,demonstrations,calibration,folder,version,*,event_weight=3.,penalty=.02,light_only=False):
    if folder.exists():raise FileExistsError(folder)
    torch.set_num_threads(1)
    gen={'scenario':np.random.default_rng(0)}
    model,meta,extra=load_checkpoint(source,env=None,device='cpu',model_class=BoundaryMaskablePPO,generators=gen)
    policy=model.policy
    if model._last_obs is not None or model.rollout_buffer.pos:raise ValueError('源模型不在局间')
    policy.set_training_mode(False)
    normal=meta['normalization']['config']
    data={split:examples(source,normal,demonstrations/split) for split in ('train','validation')}
    if set(data['train'][3].tolist())!=set(range(3,7)) or set(data['validation'][3].tolist())!={1,2}:
        raise ValueError('按整局划分训练和复核')
    with np.load(calibration,allow_pickle=False) as samples:
        obs=torch.from_numpy(samples['observations'])
        mask=torch.as_tensor(samples['action_masks'],dtype=torch.bool)
        holdout=torch.from_numpy(samples['holdout'])
    prior=parameter_hashes(model)
    optimizer=optimizer_state_hashes(model)
    original=[p.detach().clone() for p in (policy.action_net.weight,policy.action_net.bias)]
    with torch.no_grad():
        value=policy.predict_values(obs)
        before={k:metrics(policy,a) for k,a in data.items()}
    first=14 if light_only else 12
    result=fit(model,data['train'],(obs[~holdout],mask[~holdout]),event_weight,penalty,first)
    after={k:metrics(policy,a) for k,a in data.items()}
    changed=[k for k,v in parameter_hashes(model).items() if prior[k]!=v]
    if (set(changed)!={'action_net.weight','action_net.bias'} or optimizer_state_hashes(model)!=optimizer or
            any(not torch.equal(a[:first],b[:first]) for a,b in zip(original,(policy.action_net.weight,policy.action_net.bias))) or
            not torch.equal(value,policy.predict_values(obs))):
        raise ValueError('模型变化超出登记的读出行')
    details=dict(experiment='whole_game_timing_readout',source=str(source),source_sha=sha(source/'manifest.json'),
                 demonstrations=str(demonstrations),calibration=str(calibration),calibration_sha=sha(calibration),
                 event_weight=event_weight,penalty=penalty,solver=result,changed=changed,rows=list(range(first,15)),
                 version=version,PPO_updates=0,old=before,new=after,critic_and_PPO_Adam_preserved=True,
                 code_sha=sha(Path(__file__)))
    model.boundary_policy_version=version
    if isinstance(extra,dict):extra['policy_version']=version
    manifest=deepcopy(meta['manifest'])
    manifest.update(policy_id=f'tempo_{version}',policy_version=version,learning_role='main',tempo_transfer=details)
    target=folder/'checkpoint'
    save_checkpoint(model,target,manifest=manifest,extra_state=extra,fixed_normalization=normal,generators=gen)
    check,_,_=load_checkpoint(target,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    if (parameter_hashes(check)!=parameter_hashes(model) or optimizer_state_hashes(check)!=optimizer or
            check.num_timesteps!=model.num_timesteps or check._n_updates!=model._n_updates):
        raise ValueError('重载后不一致')
    desk.save(folder/'prepared.json',dict(details,candidate=str(target),candidate_sha=sha(target/'manifest.json')))
    return details
