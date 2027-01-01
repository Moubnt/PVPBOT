"""Independent Light distance representation: migration, masks and native PPO."""
from copy import deepcopy
import pickle

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import configure

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.distance_local_roll_readout import DistanceLocalLightReadout, LIGHT_VERSION
from pvpbot2.full_tactic_policy import (migrate_distance_local_light_readout,
    migrate_distance_local_roll_learning_rate, apply_defense_roll_readout_lr_multipliers)
from pvpbot2.light_choice_exploration import configure_light_choice_exploration
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.frozen_inference import frozen_rollout_policy
from test_distance_local_roll_learning_rate import (
    local_model, predecessor, direct_model, model, rank1_model, compensated_model, scaled_model, sample, outputs)
from test_distance_local_roll_readout import observed

NATIVE_ADAM_STEP = torch.optim.Adam.step


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def prior(local_model):
    migrate_distance_local_roll_learning_rate(local_model, multiplier=300., evidence_source='synthetic')
    configure_light_choice_exploration(local_model, dict(temperature=8., offset=-1.5))
    return local_model


def test_zero_migration_preserves_old_state_and_nonzero_roundtrip(prior, tmp_path):
    m = prior
    obs, masks, actions = sample(m)
    expected = outputs(m.policy, obs, masks, actions)
    before, adam = parameter_hashes(m), optimizer_state_hashes(m)
    rng = capture_rng_state()
    report = migrate_distance_local_light_readout(m, evidence_source='synthetic zero extension')
    assert report['new_parameter_count'] == 11 and report['no_training_performed']
    assert all(parameter_hashes(m)[k] == v for k,v in before.items())
    assert optimizer_state_hashes(m)['state'] == adam['state']
    groups = deepcopy(adam['groups']); groups[3]['params'].append('distance_local_light.weight')
    assert optimizer_state_hashes(m)['groups'] == groups
    after_rng=capture_rng_state()
    assert after_rng['python']==rng['python']
    assert pickle.dumps(after_rng['numpy'])==pickle.dumps(rng['numpy'])
    assert torch.equal(after_rng['torch_cpu'],rng['torch_cpu'])
    for x,y in zip(outputs(m.policy,obs,masks,actions), expected):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    branch = m.policy.distance_local_light
    assert branch.get_config()['version'] == LIGHT_VERSION
    with torch.no_grad(): branch.weight.copy_(torch.linspace(.5,-.5,11))
    m.policy.optimizer.state[branch.weight] = dict(step=torch.tensor(3.),
        exp_avg=torch.full_like(branch.weight,.001),exp_avg_sq=torch.full_like(branch.weight,.00001))
    expected = outputs(m.policy,obs,masks,actions)
    m.save(tmp_path/'light_distance')
    restored = BoundaryMaskablePPO.load(tmp_path/'light_distance',device='cpu')
    assert parameter_hashes(restored)==parameter_hashes(m)
    assert optimizer_state_hashes(restored)==optimizer_state_hashes(m)
    frozen,_=frozen_rollout_policy(restored,device='cpu')
    for policy in (restored.policy,frozen):
        for x,y in zip(outputs(policy,obs,masks,actions),expected):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
    for _ in range(3):
        apply_defense_roll_readout_lr_multipliers(restored.policy,restored.policy.optimizer)
    assert restored.policy.optimizer.param_groups[3]['lr']==pytest.approx(report['learning_rate'])


def test_light_only_after_tempering_and_closed_mask_numerical_isolation(prior):
    m=prior
    migrate_distance_local_light_readout(m,evidence_source='synthetic isolation')
    b=m.policy.distance_local_light
    obs=observed(b,[1.,6.]); masks=np.zeros((2,27),bool);masks[:,[0,9,12,13,14]]=True
    actions=torch.tensor([[0,0,2],[0,0,2]])
    before=outputs(m.policy,obs,masks,actions)
    with torch.no_grad():b.weight.fill_(.25)
    after=outputs(m.policy,obs,masks,actions)
    expected=before[0].clone();expected[:,14]+=.25
    torch.testing.assert_close(after[0],expected,atol=1e-7,rtol=0)
    masks[:,14]=False;actions[:,2]=0
    with torch.no_grad():p1=[d.probs.clone() for d in m.policy.get_distribution(obs,action_masks=masks).distributions]
    with torch.no_grad():b.weight.fill_(100.)
    dist=m.policy.get_distribution(obs,action_masks=masks)
    for x,d in zip(p1,dist.distributions):
        torch.testing.assert_close(x,d.probs,atol=3e-6,rtol=3e-6)
    (-dist.log_prob(actions).mean()-.02*dist.entropy().mean()).backward()
    # MaskableCategorical normalizes logits before masking: a deliberately
    # extreme +100 logit can leave float32 roundoff in the cancellation.
    torch.testing.assert_close(b.weight.grad,torch.zeros_like(b.weight),atol=1e-6,rtol=0)
    invalid=obs.clone();invalid[:,b.feature_indices[1]]=0
    assert torch.count_nonzero(b(invalid))==0


def test_native_ppo_updates_local_contexts_in_opposite_directions(prior,monkeypatch):
    # Controlled synthetic returns test the native PPO/Adam path, not game skill.
    m=prior
    # The reused migration fixture forbids Adam. This test explicitly exercises
    # native optimization on synthetic data only, with no environment/control.
    monkeypatch.setattr(torch.optim.Adam,'step',NATIVE_ADAM_STEP)
    migrate_distance_local_light_readout(m,evidence_source='native synthetic integration')
    b=m.policy.distance_local_light
    obs=observed(b,[1.,6.]); masks=np.zeros((2,27),bool);masks[:,[0,9,12,14]]=True
    actions=torch.tensor([[0,0,2],[0,0,2]])
    with torch.no_grad():values,logp,_=m.policy.evaluate_actions(obs,actions,action_masks=masks)
    m.rollout_buffer.reset()
    for step in range(m.rollout_buffer.buffer_size):
        i=step%2
        m.rollout_buffer.add(obs[i:i+1].numpy(),actions[i:i+1].numpy(),
            np.array([1. if i==0 else -1.],np.float32),np.array([True]),
            values[i:i+1],logp[i:i+1],action_masks=masks[i:i+1])
    m.rollout_buffer.compute_returns_and_advantage(torch.zeros(1),np.array([True]))
    m._logger=configure(folder=None,format_strings=[])
    m.n_epochs=1;m.ent_coef=0.
    MaskablePPO.train(m)
    assert m.policy.optimizer.state[b.weight]['step']>0
    assert b(obs)[0].item()>0 and b(obs)[1].item()<0
    assert torch.isfinite(b.weight).all()


@pytest.mark.parametrize('case',['pending_gradient','nonempty','wrong_lr'])
def test_dirty_migration_is_rejected_without_mutation(prior,case):
    if case=='pending_gradient':next(prior.policy.parameters()).grad=torch.zeros_like(next(prior.policy.parameters()))
    elif case=='nonempty':prior.rollout_buffer.pos=1
    else:prior.policy.optimizer.param_groups[3]['lr']*=2
    before,adam=parameter_hashes(prior),optimizer_state_hashes(prior)
    with pytest.raises(ValueError):migrate_distance_local_light_readout(prior,evidence_source='rejection')
    assert parameter_hashes(prior)==before and optimizer_state_hashes(prior)==adam
    assert not hasattr(prior.policy,'distance_local_light')
