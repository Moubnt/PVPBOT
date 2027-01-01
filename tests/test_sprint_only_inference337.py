import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import infer_masked_boundary_policy
from pvpbot2.retreat_roll_exploration import prepare as prepare_retreat
from test_retreat_roll333 import CFG, observations
from test_guard_reset_exploration289 import source, prepare, single_cpu_thread
from test_guard_reset_exploration289 import punish_config


@pytest.mark.parametrize('post_hit',[False,True])
@pytest.mark.parametrize('deterministic',[False,True])
def test_post_hit_hold_preference_retains_exact_native_likelihood(source,punish_config,monkeypatch,post_hit,deterministic):
    from copy import deepcopy
    from pvpbot2.punish_light_exploration import digest
    prepare(source)
    policy=source.policy
    policy.attack_facing_rule=None
    policy.heavy_tap_scope=None
    cfg=deepcopy(punish_config)
    cfg.update(keep_boost=2.5,post_hit_movement=dict(seconds=1.2,direction_bonus=1.5,sprint_hold_bonus=.75))
    cfg['sha256']=digest(cfg)
    policy.punish_light_exploration=cfg
    original=policy._punish_context
    def context(obs):
        values=original(obs)
        return {**values,'post_hit_movement':torch.tensor([post_hit])}
    monkeypatch.setattr(policy,'_punish_context',context)
    policy.set_training_mode(False)
    obs=torch.zeros((1,source.observation_space.shape[0]))
    with torch.no_grad():
        for sprints in [(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
            mask=np.zeros((1,sum(source.action_space.nvec)),bool)
            mask[0,[1,12,*[9+s for s in sprints]]]=True
            state=torch.get_rng_state().clone()
            expected=policy(obs,action_masks=mask,deterministic=deterministic)
            end=torch.get_rng_state().clone()
            torch.set_rng_state(state)
            actual=infer_masked_boundary_policy(policy,obs,action_masks=mask,deterministic=deterministic)
            for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
            assert torch.equal(torch.get_rng_state(),end)
            value,logp,_=policy.evaluate_actions(obs,actual[0],action_masks=mask)
            torch.testing.assert_close(value,actual[1],atol=0,rtol=0)
            torch.testing.assert_close(logp,actual[2],atol=0,rtol=0)


@pytest.mark.parametrize('deterministic',[False,True])
def test_fixed_direction_sprint_choices_match_native_and_later_rng(source,deterministic):
    prepare(source)
    prepare_retreat(source,CFG,migrate=True)
    _,obs=observations(source.policy.full_tactic_schema)
    obs=obs[:1]
    policy=source.policy
    policy.set_training_mode(False)
    with torch.no_grad():
        for direction in range(9):
            for sprints in [(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
                mask=np.zeros((1,sum(source.action_space.nvec)),bool)
                mask[0,[direction,12,*[9+s for s in sprints]]]=True
                state=torch.get_rng_state().clone()
                expected=policy(obs,action_masks=mask,deterministic=deterministic)
                expected_rng=torch.get_rng_state().clone()
                torch.set_rng_state(state)
                actual=infer_masked_boundary_policy(policy,obs,action_masks=mask,
                                                    deterministic=deterministic)
                for a,b in zip(actual,expected):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
                assert torch.equal(torch.get_rng_state(),expected_rng)
                # Native PPO replay must retain the same likelihood and value.
                value,logp,_=policy.evaluate_actions(obs,actual[0],action_masks=mask)
                torch.testing.assert_close(value,actual[1],atol=0,rtol=0)
                torch.testing.assert_close(logp,actual[2],atol=0,rtol=0)


def test_open_tactics_still_use_native_sampler(source,monkeypatch):
    prepare(source)
    source.policy.set_training_mode(False)
    def forbidden(*args,**kwargs):
        raise AssertionError('movement-only fast path must not run')
    monkeypatch.setattr('pvpbot2.boundary_ppo._infer_fixed_direction_sprint',forbidden)
    obs=torch.zeros((1,source.observation_space.shape[0]))
    with torch.no_grad():
        for indices in [(1,9,10,12,13),(1,9,10,12,14),(1,9,10,12,22)]:
            mask=np.zeros((1,sum(source.action_space.nvec)),bool)
            mask[0,list(indices)]=True
            state=torch.get_rng_state().clone()
            expected=source.policy(obs,action_masks=mask)
            end=torch.get_rng_state().clone()
            torch.set_rng_state(state)
            actual=infer_masked_boundary_policy(source.policy,obs,action_masks=mask)
            for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
            assert torch.equal(torch.get_rng_state(),end)
