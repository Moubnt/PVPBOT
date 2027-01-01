"""Propose a coherent alternative for entire bouts, without assigning moves or rewards."""
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import torch

from pvpbot2 import training_desk as desk
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from scripts.train_human_clone import sha


def joint_probabilities(policy, obs, masks):
    """Enumerate the deployed joint distribution, including conditional masks and mixtures."""
    distribution = policy.get_distribution(obs, action_masks=masks)
    scores = []
    for triple in product(*(range(int(n)) for n in policy.action_space.nvec)):
        action = torch.tensor(triple, dtype=torch.long).expand(len(obs), -1)
        scores.append(distribution.log_prob(action))
    probs = torch.stack(scores, dim=1).exp()
    if not torch.allclose(probs.sum(1), torch.ones(len(obs)), atol=2e-5, rtol=2e-5):
        raise ValueError('无法重现部署策略的联合概率')
    return probs


def distance_offsets(policy, obs, masks, draw):
    """Propose a different movement response to range. Neither target ranges nor directions are prescribed."""
    head=policy.action_net
    captured=[]
    hook=head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
    try:policy.get_distribution(obs,action_masks=masks)
    finally:hook.remove()
    latent,=captured
    basis=policy.distance_local_light
    cols=basis.selection['indices']
    if not torch.all(obs[:,cols[:2]]==1):raise ValueError('距离校准需要已观测位置')
    distance=obs[:,cols[2]]*20
    # Reuse the actor's existing hidden representation. Fit a projection to measured
    # distance on alternate calibration frames; no actions, rewards or human labels.
    train=latent[::2];center=train.mean(0)
    x=train-center;y=distance[::2]-distance[::2].mean()
    weight=torch.linalg.solve(x.T@x+torch.eye(x.shape[1],device=x.device),x.T@y)
    signal=(latent-center)@weight
    holdout=torch.corrcoef(torch.stack((signal[1::2],distance[1::2])))[0,1].item()
    if not np.isfinite(holdout) or holdout<.5:raise ValueError('策略隐藏层在留出状态中无法区分距离')
    weight=weight/signal[::2].std().clamp_min(.1)
    d=torch.as_tensor(draw.normal(size=9),dtype=weight.dtype,device=weight.device)
    d=(d-d.mean())/d.std()
    light=torch.as_tensor(draw.normal(size=3),dtype=weight.dtype,device=weight.device)
    light=torch.nn.functional.interpolate(light.view(1,1,-1),size=basis.weight.numel(),mode='linear',align_corners=True).flatten()
    light=light-(basis.basis(obs[::2])@light).mean()
    params=[head.weight[:9],head.bias[:9],basis.weight]
    changes=[d[:,None]*weight[None,:],-d*(center@weight),light]
    return params,changes,dict(heldout_distance_correlation=holdout,calibration_distance_m=[float(distance.min()),float(distance.max())])


def interaction_offsets(policy, obs, masks, holdout, draw):
    """Explore movement and the timing of Light/None using only current observable conditions."""
    from pvpbot2.defense_roll_readout import _schema_layout
    base,_ = _schema_layout(policy.full_tactic_schema)
    count,width = base['short_shape']
    def column(name):
        return obs[:,(count-1)*width+base['short_names'].index(name)]
    forward,right = column('forward_over_20'),column('right_over_20')
    radius = torch.hypot(forward,right).clamp_min(.001)
    radial_speed = (forward*column('relative_forward_speed_over_15')+right*column('relative_right_speed_over_15'))/radius
    if not torch.all((column('position_valid')==1)&(column('velocity_valid')==1)):
        return None
    known=column('enemy_frame_attacks_known')
    fields = {'distance':column('distance_over_20'), 'relative_radial_speed':radial_speed,
              'attack_windows_known':known, 'has_recorded_attack_window':(column('enemy_frame_attack_count_over_32')>0).float()}
    head=policy.action_net
    captured=[]
    hook=head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
    try:policy.get_distribution(obs,action_masks=masks)
    finally:hook.remove()
    latent,=captured
    # Probe the actual linear-head coordinates, including the saved rank-one input transform.
    chunks=[]
    for offset in range(0,latent.shape[1],head.weight.shape[0]):
        n=min(head.weight.shape[0],latent.shape[1]-offset)
        probe=torch.zeros_like(head.weight)
        probe[:n,offset:offset+n]=torch.eye(n,dtype=probe.dtype,device=probe.device)
        out=torch.func.functional_call(head,{'weight':probe,'bias':torch.zeros_like(head.bias)},(latent,))
        chunks.append(out[:,:n])
    x=torch.cat(chunks,dim=1).double()
    fit=~holdout
    center=x[fit].mean(0)
    scale=x[fit].std(0).clamp_min(.01)
    x=(x-center)/scale
    y=torch.stack(list(fields.values()),dim=1).double()
    y=(y-y[fit].mean(0))/y[fit].std(0).clamp_min(.001)
    design=x[fit]
    weights=torch.linalg.solve(design.T@design+torch.eye(x.shape[1],device=x.device,dtype=x.dtype),design.T@y[fit])
    signal=x@weights
    cols=[];correlation={}
    for i,key in enumerate(fields):
        fit_corr=torch.corrcoef(torch.stack((signal[fit,i],y[fit,i])))[0,1].item()
        corr=torch.corrcoef(torch.stack((signal[holdout,i],y[holdout,i])))[0,1].item()
        correlation[key]=corr if np.isfinite(corr) else None
        if np.isfinite(fit_corr) and fit_corr>=.35:cols.append(i)
    if not cols:
        return None
    basis=(weights[:,cols]/signal[fit][:,cols].std(0).clamp_min(.1))/scale[:,None]
    rows=[*range(9),12,14]
    coefficients=torch.as_tensor(draw.normal(size=(len(rows),len(cols))),dtype=x.dtype,device=x.device)
    coefficients[:9]-=coefficients[:9].mean(0)
    direction=torch.zeros_like(head.weight)
    direction[rows]=(coefficients@basis.T).to(direction.dtype)
    bias=torch.zeros_like(head.bias)
    intercept=torch.as_tensor(draw.normal(0,.35,len(rows)),dtype=x.dtype,device=x.device)
    bias[rows]=(intercept-direction[rows].double()@center).to(bias.dtype)
    return [head.weight,head.bias],[direction,bias],dict(heldout_correlation=correlation,
        used_observations=[list(fields)[i] for i in cols],modified_logit_rows=rows)


def outcome_offsets(policy, obs, masks, holdout, plan):
    """Reproduce an offline direction fitted to completed self-play bouts, without updating PPO."""
    weights=np.asarray(plan['coefficient'],dtype=float)
    seeds=plan['seeds']
    if (weights.shape!=(len(seeds),) or not len(seeds) or len(set(seeds))!=len(seeds)
            or not np.isfinite(weights).all() or not np.isclose(np.linalg.norm(weights),1.)
            or not np.isfinite(plan['scale']) or not 0 < plan['scale'] <= 3):
        raise ValueError('历史胜负探索的方向或幅度无效')
    total=None
    for seed,weight in zip(seeds,weights):
        result=interaction_offsets(policy,obs,masks,holdout,np.random.default_rng(seed))
        if result is None:
            raise ValueError('原策略的观测投影与胜负探索试验不符')
        params,changes,diagnostic=result
        if total is None:total=[torch.zeros_like(change) for change in changes]
        for accumulator,change in zip(total,changes):accumulator.add_(weight*change)
    return params,total,diagnostic


def prepare(source, observations, folder, seed, sign=1, *, distance_conditioned=True, archive_parent=None,
            interaction_conditioned=False, outcome_direction=None):
    source = source.resolve(strict=True)
    plan=None
    if outcome_direction is not None:
        path=Path(outcome_direction['path'])
        if sha(path)!=outcome_direction['sha']:
            raise ValueError('历史胜负探索证据摘要不符')
        plan=desk.read(path)
        if (not interaction_conditioned or sign!=1 or plan['sha']!=sha(source/'manifest.json')
                or plan['calibration']!=sha(observations)):
            raise ValueError('历史胜负探索的原模型或校准局不符')
    if sign not in (1,-1) or folder.exists():
        raise ValueError('需要新的冻结试验目录与有效方向')
    torch.set_num_threads(1)
    rng = {'scenario':np.random.default_rng(0)}
    model,meta,extra = load_checkpoint(source,env=None,device='cpu',model_class=BoundaryMaskablePPO,generators=rng)
    model.policy.set_training_mode(False)
    if (model.rollout_buffer.pos or model._last_obs is not None or model.policy.action_net.bias.numel()!=15
            or model.policy.action_net.bias_extra.numel()!=12 or tuple(model.action_space.nvec)!=(9,3,16)):
        raise ValueError('需要当前小刺模型的独立检查点')
    with np.load(observations) as data:
        obs = torch.from_numpy(data['observations'])
        masks = data['action_masks']
        holdout = (data['holdout'].copy() if interaction_conditioned
                   else np.arange(len(obs))%2==1)
    if len(obs)<32 or masks.shape!=(len(obs),28):
        raise ValueError('缺少足够的实际状态与掩码')
    if holdout.shape!=(len(obs),) or holdout.dtype!=np.bool_ or not holdout.any() or holdout.all():
        raise ValueError('探索校准缺少独立的拟合和留出采样')
    original = parameter_hashes(model)
    adam = optimizer_state_hashes(model)
    head = model.policy.action_net
    bias = torch.cat((head.bias.detach(),head.bias_extra.detach()))
    draw = np.random.default_rng(seed)
    offsets = []
    for size in (9,3,15):
        part = draw.normal(size=size)
        offsets.extend((part-part.mean()) / part.std())
    noise = torch.tensor(offsets,dtype=bias.dtype)
    noise /= noise.abs().max()
    with torch.inference_mode():
        base = joint_probabilities(model.policy,obs,masks)
        interaction=None
        if plan is not None:
            interaction=outcome_offsets(model.policy,obs,masks,torch.from_numpy(holdout),plan)
        elif interaction_conditioned:
            interaction=interaction_offsets(model.policy,obs,masks,torch.from_numpy(holdout),draw)
        if interaction is not None:
            params,changes,diagnostic=interaction
            allowed={'action_net.weight','action_net.bias'}
        elif distance_conditioned and not interaction_conditioned:
            params,changes,diagnostic=distance_offsets(model.policy,obs,masks,draw)
            allowed={'action_net.weight','action_net.bias','distance_local_light.weight'}
        else:
            params,changes,diagnostic=[head.bias,head.bias_extra],[noise[:15],noise[15:]],{}
            allowed={'action_net.bias','action_net.bias_extra'}
        originals=[p.clone() for p in params]
        def apply(scale):
            for p,original,change in zip(params,originals,changes):
                p.copy_(original+scale*sign*change)
            q = joint_probabilities(model.policy,obs,masks)
            if not torch.equal(q>0,base>0):
                raise ValueError('备选改变了可选动作的支持范围')
            return (.5*(q-base).abs().sum(1)).numpy()
        # Fit magnitude only. The random direction and its sign never use combat results.
        if plan is None:
            low,high = 0.,2.
            for _ in range(6):
                mid = (low+high)/2
                drift = apply(mid)
                if drift[~holdout].mean()<.10:
                    low=mid
                else:
                    high=mid
            scale = (low+high)/2
        else:
            scale=plan['scale']
        drift = apply(scale)
        if plan is not None and not np.isclose(drift[holdout].mean(),plan['heldout_tv'],atol=2e-5):
            raise ValueError('历史胜负探索未重现原先留出局的概率变化')
    altered = {k for k,v in parameter_hashes(model).items() if original[k]!=v}
    if altered!=allowed or not .02<=drift[holdout].mean()<=.22:
        raise ValueError('备选未通过留出帧的概率与参数核验')
    v = model.boundary_policy_version+1
    lineage={}
    if archive_parent is not None:
        parent=desk.read(archive_parent/'manifest.json')['manifest']
        if (not distance_conditioned or parent['full_tactics_configuration']['sha256']!=meta['manifest']['full_tactics_configuration']['sha256']
                or parent['policy_version']<model.boundary_policy_version):raise ValueError('保留分支的规则或版本不匹配')
        v=parent['policy_version']+1
        lineage=dict(archive_from=str(source),archive_sha=sha(source/'manifest.json'),
                     source=str(archive_parent),source_sha=sha(archive_parent/'manifest.json'),
                     experiment=('interaction_conditioned_archive' if interaction is not None else
                                 'bias_conditioned_archive' if interaction_conditioned else 'distance_conditioned_archive'))
    model.boundary_policy_version=v
    if isinstance(extra,dict):
        extra['policy_version']=v
    info=dict(source=str(source),source_sha=sha(source/'manifest.json'),seed=int(seed),sign=sign,
              calibration_sha=sha(observations),scale=scale,calibration_frames=len(obs),
              calibration_mean_tv=float(drift[~holdout].mean()),holdout_mean_tv=float(drift[holdout].mean()),
              holdout_max_tv=float(drift[holdout].max()),PPO_updates=0,version=v,
              holdout_unit='separate complete bouts' if interaction_conditioned else 'alternate recorded frames',
              interaction_conditioned=interaction is not None,
              changed=sorted(altered),selection='whole frozen bouts against two frozen policies',
              distance_conditioned=distance_conditioned,diagnostic=diagnostic)
    info.update(lineage)
    if plan is not None:
        info.update(experiment='selfplay_outcome_direction',outcome_evidence=dict(outcome_direction),
                    fit_policy_versions=plan['training_versions'],holdout_policy_versions=plan['test_versions'])
    manifest=deepcopy(meta['manifest'])
    manifest.update(policy_id=f'mirror_policy_search_{v}_{seed}_{sign}',policy_version=v,
                    policy_search=info,learning_role='main')
    target=folder/'checkpoint'
    save_checkpoint(model,target,manifest=manifest,extra_state=extra,
                    fixed_normalization=meta['normalization']['config'],generators=rng)
    reloaded,_,_=load_checkpoint(target,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    if (parameter_hashes(model)!=parameter_hashes(reloaded) or adam!=optimizer_state_hashes(reloaded)
            or reloaded.num_timesteps!=model.num_timesteps or reloaded._n_updates!=model._n_updates):
        raise ValueError('备选检查点未通过回读核验')
    desk.save(folder/'prepared.json',dict(info,candidate=str(target),candidate_sha=sha(target/'manifest.json')))
    return target
