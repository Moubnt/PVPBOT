import numpy as np
import pytest
import torch

from pvpbot2.boundary_ppo import infer_masked_boundary_policy
from pvpbot2.retreat_roll_exploration import prepare
from test_retreat_roll333 import CFG, observations
from test_guard_reset_exploration289 import source, prepare as prepare_full, single_cpu_thread


@pytest.mark.parametrize('deterministic',[False,True])
@pytest.mark.parametrize('direction',[1,3,6,8])
def test_fixed_direction_none_matches_full_policy_and_rng(source,direction,deterministic):
    prepare_full(source);prepare(source,CFG,migrate=True)
    _,obs=observations(source.policy.full_tactic_schema);obs=obs[:1]
    policy=source.policy;policy.set_training_mode(False)
    mask=np.zeros((1,sum(source.action_space.nvec)),bool);mask[0,[direction,9,12]]=True
    with torch.no_grad():
        torch.manual_seed(33317);before=torch.get_rng_state().clone()
        expected=policy(obs,action_masks=mask,deterministic=deterministic)
        expected_rng=torch.get_rng_state().clone()
        torch.set_rng_state(before)
        actual=infer_masked_boundary_policy(policy,obs,action_masks=mask,deterministic=deterministic)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),expected_rng)


def test_actual_choices_still_use_actor():
    class Policy:
        action_space=type('Space',(),{'nvec':(9,3,16)})()
        def __call__(self,*args,**kwargs):return 'actor'
        def predict_values(self,*args):raise AssertionError('must use actor')
    for indices in [[1,3,9,12],[1,9,10,12],[1,9,12,13],[1,9,14]]:
        mask=np.zeros((1,28),bool);mask[0,indices]=True
        assert infer_masked_boundary_policy(Policy(),None,action_masks=mask)=='actor'


def test_masked_roll_omits_only_zero_mass_mixture(source):
    prepare_full(source);prepare(source,CFG,migrate=True)
    _,obs=observations(source.policy.full_tactic_schema)
    policy=source.policy;policy.set_training_mode(False)
    mask=np.ones((1,sum(source.action_space.nvec)),bool)
    mask[:,13]=False
    with torch.no_grad():
        state=torch.get_rng_state()
        expected=policy(obs[:1],action_masks=mask)
        target_rng=torch.get_rng_state()
        torch.set_rng_state(state)
        actual=infer_masked_boundary_policy(policy,obs[:1],action_masks=mask)
    for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),target_rng)
