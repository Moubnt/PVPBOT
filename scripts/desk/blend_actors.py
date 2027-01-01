"""Propose a policy between two archived self-play actors, with no tactical labels or live inputs."""
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch

from pvpbot2 import training_desk as desk
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from scripts.train_human_clone import sha
from scripts.desk.policy_space_trial import joint_probabilities


def actor_only(key):
    # Embeddings are shared with the critic. Leave shared and critic parameters alone.
    return key.startswith(('action_net.', 'tactic_only_residual.', 'sprint_only_residual.',
        'distance_local_roll.', 'distance_local_light.', 'spacing_light_readout.', 'defense_roll_readout.',
        'mlp_extractor.policy_net.', 'mlp_extractor.semantic_policy.', 'mlp_extractor.turn_policy.',
        'mlp_extractor.animation_policy.', 'mlp_extractor.full_tactic_policy.'))


def variation(a,b):
    if a.shape!=b.shape or not torch.equal(a>0,b>0):
        raise ValueError('可选动作支持不一致')
    return (a-b).abs().sum(dim=1)*.5


@torch.inference_mode()
def prepare(source, donor, calibration, folder, version):
    if folder.exists():raise ValueError('不覆盖旧策略')
    torch.set_num_threads(1)
    rng={'scenario':np.random.default_rng(0)}
    donor_model,other,_=load_checkpoint(donor,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    model,meta,extra=load_checkpoint(source,env=None,device='cpu',model_class=BoundaryMaskablePPO,generators=rng)
    for m in (model,donor_model):
        if m.rollout_buffer.pos or m._last_obs is not None:raise ValueError('只能使用无在途轨迹的模型')
        m.policy.set_training_mode(False)
    if (other['normalization']['config']!=meta['normalization']['config']
            or other['manifest']['full_tactics_configuration']['sha256']!=meta['manifest']['full_tactics_configuration']['sha256']
            or model.policy.full_tactic_schema!=donor_model.policy.full_tactic_schema):
        raise ValueError('策略架构、归一化或动作配置不匹配')
    buffers=dict(donor_model.policy.named_buffers())
    if any(not torch.equal(v,buffers[k]) for k,v in model.policy.named_buffers()):
        raise ValueError('参数坐标或固定变换不匹配')
    params={k:v for k,v in model.policy.named_parameters() if actor_only(k)}
    initial={k:v.clone() for k,v in params.items()}
    other_params=dict(donor_model.policy.named_parameters())
    previous=parameter_hashes(model)
    adam=optimizer_state_hashes(model)
    with np.load(calibration) as dataset:
        obs=torch.from_numpy(dataset['observations'])
        mask=dataset['action_masks'].astype(bool)
        hold=torch.from_numpy(dataset['holdout'])
    if len(obs)<32 or hold.dtype!=torch.bool or not hold.any() or hold.all():
        raise ValueError('需要按完整对局划分的两组状态')
    original=joint_probabilities(model.policy,obs,mask)
    alternative=joint_probabilities(donor_model.policy,obs,mask)
    original_values=model.policy.predict_values(obs)
    separation=variation(original,alternative)

    def at(x):
        for k,v in params.items():
            v.copy_(torch.lerp(initial[k],other_params[k],x))
        return joint_probabilities(model.policy,obs,mask)

    candidates=[]
    for weight in (.25,.375,.5,.625,.75):
        prob=at(weight)
        distances=[variation(prob,p)[~hold].mean().item() for p in (original,alternative)]
        candidates.append(dict(weight=weight,tv_to_parents=distances,worst=max(distances)))
    fraction=min(candidates,key=lambda x:x['worst'])['weight']
    prob=at(fraction)
    evaluation=[variation(prob,p)[hold].mean().item() for p in (original,alternative)]
    if not torch.equal(original_values,model.policy.predict_values(obs)) or not all(.01<x<.23 for x in evaluation):
        raise ValueError('价值函数变化或留出局动作变化异常')
    changed=[k for k,v in parameter_hashes(model).items() if previous[k]!=v]
    if not changed or not set(changed)<=set(params) or adam!=optimizer_state_hashes(model):
        raise ValueError('参数范围错误')
    detail=dict(experiment='interpolate_selfplay_actors',source=str(source),source_sha=sha(source/'manifest.json'),
         donor=str(donor),donor_sha=sha(donor/'manifest.json'),donor_fraction=fraction,
         calibration=str(calibration),calibration_sha=sha(calibration),fit=candidates,
         heldout_to_parents=evaluation,heldout_between_parents=separation[hold].mean().item(),
         changed=changed,version=version,PPO_updates=0,optimizer='preserved from source',critic='unchanged')
    model.boundary_policy_version=version
    if isinstance(extra,dict):extra['policy_version']=version
    manifest=deepcopy(meta['manifest'])
    manifest.update(policy_id=f'pair_search_{version}',policy_version=version,learning_role='main',
                    policy_search=detail)
    target=folder/'checkpoint'
    save_checkpoint(model,target,manifest=manifest,extra_state=extra,
                    fixed_normalization=meta['normalization']['config'],generators=rng)
    check,_,_=load_checkpoint(target,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    if (parameter_hashes(check)!=parameter_hashes(model) or optimizer_state_hashes(check)!=adam or
            check.num_timesteps!=model.num_timesteps or check._n_updates!=model._n_updates):
        raise ValueError('模型和优化器回读不一致')
    check.policy.set_training_mode(False)
    torch.testing.assert_close(joint_probabilities(check.policy,obs,mask),prob)
    desk.save(folder/'prepared.json',dict(detail,candidate=str(target),candidate_sha=sha(target/'manifest.json')))
    return target
