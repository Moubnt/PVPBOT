import numpy as np
import torch
from pvpbot2.boundary_ppo import infer_masked_boundary_policy
from tests.test_guard_reset_exploration289 import source,prepare,single_cpu_thread

def test_exact_distribution_value_and_replay(source):
    obs=prepare(source)[:1]
    mask=np.zeros((1,27),bool);mask[:,[0,9,12]]=True
    with torch.no_grad():
        expected=source.policy(obs,action_masks=mask)
        before=torch.get_rng_state().clone()
        actual=infer_masked_boundary_policy(source.policy,obs,action_masks=mask)
        assert torch.equal(before,torch.get_rng_state())
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
        value,lp,entropy=source.policy.evaluate_actions(obs,actual[0],action_masks=mask)
        torch.testing.assert_close(value,actual[1]);torch.testing.assert_close(lp,actual[2]);assert not entropy.any()

def test_choice_rows_use_original_sampler_and_rng(source):
    obs=prepare(source)[:1];mask=np.zeros((1,27),bool);mask[:,[0,1,9,12,14]]=True
    with torch.no_grad():
        rng=torch.get_rng_state();expected=source.policy(obs,action_masks=mask);after=torch.get_rng_state()
        torch.set_rng_state(rng);actual=infer_masked_boundary_policy(source.policy,obs,action_masks=mask)
        for a,b in zip(actual,expected):assert torch.equal(a,b)
        assert torch.equal(after,torch.get_rng_state())
