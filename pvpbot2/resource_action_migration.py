"""Explicit detached append of a learned Blue Flask slot; old Adam is retained."""
from copy import deepcopy
import numpy as np
import torch
from gymnasium.spaces import MultiDiscrete
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.distributions import make_masked_proba_distribution
from .checkpoint import capture_rng_state, restore_rng_state
from .full_tactic_policy import FullTacticMaskablePolicy, make_full_tactic_schema
from .fp_resource import VERSION


def append_blue_flask(model):
    policy=model.policy
    if (type(policy) is not FullTacticMaskablePolicy or tuple(model.action_space.nvec)!=(9,3,15)
            or model.get_env() is not None or model.rollout_buffer.pos or model.rollout_buffer.full
            or any(getattr(model,k,False) for k in ('_optimizer_tainted','_batch_ready','_architecture_migration_failed'))):
        raise ValueError('resource migration requires a detached clean full15 checkpoint')
    if hasattr(policy,'blue_flask_readout'):raise ValueError('resource action already installed')
    saved_rng=capture_rng_state()
    try:
        old=dict(policy.named_parameters())
        old_weights={k:p.detach().clone() for k,p in old.items()}
        old_states={k:deepcopy(policy.optimizer.state.get(p)) for k,p in old.items()}
        schema=make_full_tactic_schema(policy.full_tactic_schema['prefix_schema'],
            policy.full_tactic_schema['appended_names'],feature_bounds=policy.full_tactic_schema['feature_bounds'],
            resource_action=True)
        policy._install_blue_flask_readout(policy.optimizer.param_groups[0]['lr'])
        policy.full_tactic_schema=schema
        rebound=[]
        for name in ('defense_roll_readout','distance_local_roll','distance_local_light','spacing_light_readout'):
            branch=getattr(policy,name,None)
            if branch is None:continue
            reference=next(branch.parameters())
            options=dict(device=reference.device,dtype=reference.dtype)
            if name=='defense_roll_readout':options['hidden_size']=branch.hidden_size
            fresh=type(branch)(schema,**options)
            fresh_buffers=dict(fresh.named_buffers())
            for key,value in branch.named_buffers():
                target=fresh_buffers[key]
                if key in ('fingerprint','contract_fingerprint'):
                    value.copy_(target)
                elif not torch.equal(value,target):
                    raise RuntimeError('action-only migration changed a numeric feature binding')
            if hasattr(fresh,'_selection'):branch._selection=deepcopy(fresh._selection)
            if hasattr(fresh,'_digest'):branch._digest=deepcopy(fresh._digest)
            rebound.append(name)
        space=MultiDiscrete([9,3,16]);model.action_space=policy.action_space=space
        policy.action_dist=make_masked_proba_distribution(space)
        model.policy_kwargs={**model.policy_kwargs,'full_tactic_schema':deepcopy(schema)}
        model.rollout_buffer=MaskableRolloutBuffer(model.n_steps,model.observation_space,space,
            device=model.device,gamma=model.gamma,gae_lambda=model.gae_lambda,n_envs=model.n_envs)
        model._last_obs=model._last_original_obs=None
        model._last_episode_starts=np.ones(model.n_envs,dtype=bool)
        for name,p in old.items():
            if dict(policy.named_parameters())[name] is not p or not torch.equal(p,old_weights[name]):
                raise RuntimeError('existing policy parameter changed during action append')
            state=policy.optimizer.state.get(p)
            before=old_states[name]
            if (state is None)!=(before is None):raise RuntimeError('old Adam state lost')
            if state is not None:
                for k,v in before.items():
                    if not (torch.equal(v,state[k]) if torch.is_tensor(v) else v==state[k]):
                        raise RuntimeError('old Adam moment or clock changed')
        report=dict(version=VERSION,old_action_dimensions=[9,3,15],action_dimensions=[9,3,16],
            old_parameter_count=len(old),old_parameter_objects_weights_Adam_exact=True,
            unchanged_observation_dimension=model.observation_space.shape[0],
            new_parameter_names=['blue_flask_readout.weight','blue_flask_readout.bias'],
            new_Adam_state='fresh per parameter in existing base learning-rate group',
            initial_relative_weight_to_None=.1,new_slot_masked_outside_low_FP_neutral=True,
            rebound_schema_digests_only=rebound,numeric_feature_bindings_unchanged=True,
            no_training_performed=True,RNG_preserved=True,restart_requires_new_episode=True)
        model.resource_action_migration=report
        return report
    finally:restore_rng_state(saved_rng)
