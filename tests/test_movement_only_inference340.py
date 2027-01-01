"""Movement-only inference must preserve the native sampler and PPO replay."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import infer_masked_boundary_policy
from pvpbot2.retreat_roll_exploration import prepare as prepare_retreat
from test_retreat_roll333 import CFG, observations
from test_guard_reset_exploration289 import source, prepare, single_cpu_thread, punish_config


@pytest.mark.parametrize('deterministic', [False, True])
@pytest.mark.parametrize('prior', ['none', 'punish', 'movement_inactive', 'movement_active'])
def test_free_movement_exact_actions_values_logp_rng_and_native_replay(
        source, punish_config, monkeypatch, deterministic, prior):
    prepare(source)
    prepare_retreat(source, CFG, migrate=True)
    policy=source.policy
    policy.attack_facing_rule=None
    policy.heavy_tap_scope=None
    if prior=='none':
        policy.punish_light_exploration=None
    else:
        from pvpbot2.punish_light_exploration import digest
        cfg=deepcopy(punish_config)
        cfg['keep_boost']=2.5
        if prior.startswith('movement'):
            cfg['post_hit_movement']=dict(seconds=1.2,direction_bonus=1.5,sprint_hold_bonus=.75)
        cfg['sha256']=digest(cfg)
        policy.punish_light_exploration=cfg
        original=policy._punish_context
        def context(obs):
            values=original(obs)
            return {**values,'post_hit_movement':torch.tensor([prior=='movement_active'])}
        monkeypatch.setattr(policy,'_punish_context',context)
    policy.set_training_mode(False)
    _,obs=observations(policy.full_tactic_schema)
    with torch.no_grad():
        for row in obs[:2]:
            row=row[None,:]
            for directions in [(0,1),(0,1,4,8),(3,6,7),tuple(range(9))]:
                for sprints in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
                    mask=np.zeros((1,sum(source.action_space.nvec)),bool)
                    mask[0,[*directions,*[9+s for s in sprints],12]]=True
                    state=torch.get_rng_state().clone()
                    expected=policy(row,action_masks=mask,deterministic=deterministic)
                    end=torch.get_rng_state().clone()
                    torch.set_rng_state(state)
                    actual=infer_masked_boundary_policy(policy,row,action_masks=mask,deterministic=deterministic)
                    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
                    assert torch.equal(torch.get_rng_state(),end)
                    value,logp,_=policy.evaluate_actions(row,actual[0],action_masks=mask)
                    torch.testing.assert_close(value,actual[1],atol=0,rtol=0)
                    torch.testing.assert_close(logp,actual[2],atol=0,rtol=0)


def test_gradient_enabled_movement_uses_native_policy(source,monkeypatch):
    prepare(source)
    source.policy.set_training_mode(False)
    def forbidden(*args,**kwargs):raise AssertionError('training must retain native actor path')
    monkeypatch.setattr('pvpbot2.boundary_ppo._infer_fixed_direction_sprint',forbidden)
    obs=torch.zeros((1,source.observation_space.shape[0]))
    mask=np.zeros((1,sum(source.action_space.nvec)),bool);mask[0,[0,1,9,10,12]]=True
    actual=infer_masked_boundary_policy(source.policy,obs,action_masks=mask)
    assert actual[1].requires_grad and actual[2].requires_grad


def test_variable_motion_and_tactic_match_native_sampling(source, punish_config):
    from pvpbot2.punish_light_exploration import digest
    prepare(source)
    prepare_retreat(source, CFG, migrate=True)
    policy = source.policy
    policy.attack_facing_rule = None
    policy.heavy_tap_scope = None
    cfg = deepcopy(punish_config)
    cfg.update(keep_boost=2.5,post_hit_movement=dict(seconds=1.2,direction_bonus=1.5,sprint_hold_bonus=.75))
    cfg['sha256'] = digest(cfg)
    policy.punish_light_exploration = cfg
    policy.set_training_mode(False)
    _, frames = observations(policy.full_tactic_schema)
    with torch.no_grad():
        for frame in frames:
            for allowed in ((0,1,3,9,10,12,14,22),(1,5,9,12,14,15),(0,9,10,11,12,14,22)):
                mask = np.zeros((1,sum(policy.action_space.nvec)),bool)
                mask[0,list(allowed)] = True
                for _ in range(6):
                    state = torch.get_rng_state()
                    expected = policy(frame[None,:],action_masks=mask)
                    end = torch.get_rng_state()
                    torch.set_rng_state(state)
                    actual = infer_masked_boundary_policy(policy,frame[None,:],action_masks=mask)
                    for left,right in zip(actual,expected):
                        torch.testing.assert_close(left,right,atol=0,rtol=0)
                    assert torch.equal(end,torch.get_rng_state())
