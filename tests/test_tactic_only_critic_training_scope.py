"""One native CPU PPO update, synthetic observations only; no device access."""
from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from pvpbot2.full_tactic_policy import (
    migrate_full_tactic_head_clock, migrate_tactic_only_residual, migrate_sprint_only_residual,
)
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.policy_training_scope import (
    FRAME_TIMING_FEATURE_FREEZE, apply_saved_training_scope,
    TACTIC_ONLY_CRITIC_SCOPE, SPRINT_TACTIC_CRITIC_SCOPE,
    configure_tactic_only_critic_scope, release_tactic_only_critic_scope,
    configure_frame_timing_feature_freeze,
)
from test_full_tactic_policy import source
from test_full_tactic_head_clock import clock_source, observed_cases
from test_full_tactic_demo_initialization import initializer


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)


@pytest.fixture(params=['v1','v2'])
def full_model(clock_source,request):
    model,contract = clock_source
    if request.param == 'v2':
        migrate_full_tactic_head_clock(model,clock_contract=contract)
    migrate_tactic_only_residual(model)
    model.n_epochs = 1
    model.target_kl = None
    model.ent_coef = .02
    return model


def inference(model):
    obs,masks = observed_cases(model)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs,action_masks=masks)
        movement = torch.cat([d.probs for d in dist.distributions[:2]],dim=1).clone()
        logits = model.policy.action_logits_from_latent(
            model.policy.mlp_extractor.forward_actor(model.policy.extract_features(obs))).clone()
        return movement, logits, model.policy.predict_values(obs).clone()


class TinyFullEnv(gym.Env):
    def __init__(self,model):
        self.observation_space = model.observation_space
        self.action_space = model.action_space
        obs,masks = observed_cases(model)
        self.observations = obs.numpy()
        self.masks = masks
        self.tick = 0

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.tick = 0
        return self.observations[0].copy(),{}

    def action_masks(self):
        return self.masks[self.tick % len(self.masks)].copy()

    def step(self,action):
        reward = 2. if int(action[2]) in (0,2,10) else -.5
        self.tick += 1
        return self.observations[self.tick % len(self.observations)].copy(),reward,self.tick == 4,False,{}


def flags(model):
    return {name:p.requires_grad for name,p in model.policy.named_parameters()}


@pytest.mark.parametrize('with_sprint,train_sprint',[(False,False),(True,False),(True,True)])
def test_native_PPO_changes_tactic_and_critic_but_exactly_preserves_movement_and_frozen_Adam(full_model,with_sprint,train_sprint):
    model = full_model
    if with_sprint:
        migrate_sprint_only_residual(model)
        with torch.no_grad():
            model.policy.sprint_only_residual.net[-1].bias.copy_(torch.tensor([.1,.2,-.1]))
    params,adam,outputs = parameter_hashes(model),optimizer_state_hashes(model),inference(model)
    counters = model.num_timesteps,model._n_updates
    rng = initializer.rng_fingerprint(capture_rng_state())
    report = configure_tactic_only_critic_scope(model,reason='synthetic fixed movement test',
        train_sprint_residual=train_sprint)
    assert report['schema'] == (SPRINT_TACTIC_CRITIC_SCOPE if train_sprint else TACTIC_ONLY_CRITIC_SCOPE)
    assert initializer.rng_fingerprint(capture_rng_state()) == rng
    assert (model.num_timesteps,model._n_updates) == counters
    assert parameter_hashes(model) == params and optimizer_state_hashes(model) == adam
    assert 'mlp_extractor.animation_embedding.weight' in report['frozen_parameter_names']
    if with_sprint:
        assert all(p.requires_grad == train_sprint for p in model.policy.sprint_only_residual.parameters())
    for before,after in zip(outputs,inference(model)):
        torch.testing.assert_close(before,after,rtol=0,atol=0)
    model.set_env(TinyFullEnv(model),force_reset=True)
    calls = []
    handle = model.policy.optimizer.register_step_post_hook(lambda *args:calls.append(True))
    try:
        model.learn(8,reset_num_timesteps=False)
    finally:
        handle.remove()
    assert len(calls) == 1
    assert (model.num_timesteps,model._n_updates) == (counters[0]+8,counters[1]+1)
    current,current_adam,after = parameter_hashes(model),optimizer_state_hashes(model),inference(model)
    for name in report['frozen_parameter_names']:
        assert current[name] == params[name]
        assert current_adam['state'].get(name) == adam['state'].get(name)
        assert dict(model.policy.named_parameters())[name].grad is None
    assert any(current[n] != params[n] for n in report['trainable_parameter_names'] if n.startswith('tactic_only_residual.'))
    assert any(current[n] != params[n] for n in report['trainable_parameter_names']
               if n.startswith(('mlp_extractor.','value_net.')))
    protected_columns = 9 if train_sprint else 12
    torch.testing.assert_close(outputs[0][:,:protected_columns],after[0][:,:protected_columns],rtol=0,atol=0)
    torch.testing.assert_close(outputs[1][:,:protected_columns],after[1][:,:protected_columns],rtol=0,atol=0)
    if train_sprint:
        assert not torch.equal(outputs[0][:,9:12],after[0][:,9:12])
        assert not torch.equal(outputs[1][:,9:12],after[1][:,9:12])
        sprint_names = [n for n in report['trainable_parameter_names'] if n.startswith('sprint_only_residual.')]
        assert any(current[n] != params[n] for n in sprint_names)
        assert all(float(model.policy.optimizer.state[dict(model.policy.named_parameters())[n]]['step']) == 1
                   for n in sprint_names)
    assert not torch.equal(outputs[1][:,12:],after[1][:,12:])
    assert not torch.equal(outputs[2],after[2])


@pytest.mark.parametrize('train_sprint',[False,True])
def test_save_restore_reapplies_scope_and_explicit_release_preserves_states(full_model,tmp_path,train_sprint):
    model = full_model
    if train_sprint:
        migrate_sprint_only_residual(model)
    report = configure_tactic_only_critic_scope(model,reason='persist synthetic fixed movement',
        train_sprint_residual=train_sprint)
    expected,params,adam = inference(model),parameter_hashes(model),optimizer_state_hashes(model)
    counters = model.num_timesteps,model._n_updates
    rng = initializer.rng_fingerprint(capture_rng_state())
    path = save_checkpoint(model,tmp_path/'scoped',manifest={'policy_training_scope':report})
    restored,metadata,_ = load_checkpoint(path,env=None,device='cpu')
    assert flags(restored) == flags(model)
    assert restored.tactic_only_critic_training_scope == model.tactic_only_critic_training_scope
    assert metadata['manifest']['policy_training_scope'] == report
    assert parameter_hashes(restored) == params and optimizer_state_hashes(restored) == adam
    assert initializer.rng_fingerprint(capture_rng_state()) == rng
    assert (restored.num_timesteps,restored._n_updates) == counters
    for before,after in zip(expected,inference(restored)):
        torch.testing.assert_close(before,after,rtol=0,atol=0)
    # Raw SB3 also persists metadata but callers must explicitly reapply it.
    raw = MaskablePPO.load(path/'model.zip',env=None,device='cpu')
    apply_saved_training_scope(raw)
    assert flags(raw) == flags(model)
    rng = initializer.rng_fingerprint(capture_rng_state())
    release = release_tactic_only_critic_scope(restored,reason='explicit next joint experiment')
    assert all(flags(restored).values()) and not hasattr(restored,'tactic_only_critic_training_scope')
    assert parameter_hashes(restored) == params and optimizer_state_hashes(restored) == adam
    assert (restored.num_timesteps,restored._n_updates) == counters
    assert initializer.rng_fingerprint(capture_rng_state()) == rng
    released_path = save_checkpoint(restored,tmp_path/'released',manifest={'scope_release':release})
    resumed,_,_ = load_checkpoint(released_path,env=None,device='cpu')
    assert all(flags(resumed).values()) and resumed.tactic_only_critic_scope_release == release
    assert not apply_saved_training_scope(resumed)['enabled']
    # A release really permits subsequent ordinary PPO actor updates.
    before_actor = resumed.policy.action_net.weight.detach().clone()
    resumed.set_env(TinyFullEnv(resumed),force_reset=True)
    resumed.learn(8,reset_num_timesteps=False)
    assert not torch.equal(before_actor,resumed.policy.action_net.weight)


def test_explicit_Sprint_scope_requires_existing_residual_and_rejects_implicit_switch(full_model):
    model = full_model
    before,adam,before_flags = parameter_hashes(model),optimizer_state_hashes(model),flags(model)
    rng = initializer.rng_fingerprint(capture_rng_state())
    for argument in (True,1,'true'):
        with pytest.raises(ValueError,match='separate Sprint|explicit boolean'):
            configure_tactic_only_critic_scope(model,reason='must migrate first',train_sprint_residual=argument)
    assert parameter_hashes(model) == before and optimizer_state_hashes(model) == adam
    assert flags(model) == before_flags and not hasattr(model,'tactic_only_critic_training_scope')
    assert initializer.rng_fingerprint(capture_rng_state()) == rng
    migrate_sprint_only_residual(model)
    configure_tactic_only_critic_scope(model,reason='old scope still freezes Sprint')
    before_flags = flags(model)
    with pytest.raises(ValueError,match='release'):
        configure_tactic_only_critic_scope(model,reason='no silent switch',train_sprint_residual=True)
    # Merely renaming the saved schema cannot turn the old whitelist into the new one.
    model.tactic_only_critic_training_scope['schema'] = SPRINT_TACTIC_CRITIC_SCOPE
    with pytest.raises(ValueError,match='incompatible'):
        apply_saved_training_scope(model)
    assert flags(model) == before_flags


@pytest.mark.parametrize('fault',['unknown_scope','changed_names','unknown_module','shared_parameter','conflicting_frame'])
def test_saved_unknown_scope_or_architecture_fails_before_mutation(full_model,fault):
    model = full_model
    configure_tactic_only_critic_scope(model,reason='synthetic')
    if fault == 'unknown_scope':
        model.tactic_only_critic_training_scope['schema'] = 'unknown'
    elif fault == 'changed_names':
        model.tactic_only_critic_training_scope['trainable_parameter_names'].append('action_net.weight')
    elif fault == 'unknown_module':
        model.policy.mlp_extractor.value_net.add_module('unsafe_dropout',nn.Dropout(.5))
    elif fault == 'shared_parameter':
        model.policy.mlp_extractor.value_net[0].weight = model.policy.mlp_extractor.policy_net[0].weight
    else:
        model.frozen_policy_parameter_names = FRAME_TIMING_FEATURE_FREEZE
    before_flags,before = flags(model),parameter_hashes(model)
    adam = initializer.rng_fingerprint(model.policy.optimizer.state_dict())
    with pytest.raises(ValueError):
        apply_saved_training_scope(model)
    assert flags(model) == before_flags
    assert parameter_hashes(model) == before
    assert initializer.rng_fingerprint(model.policy.optimizer.state_dict()) == adam


def test_configure_and_release_reject_live_pending_or_unknown_scope(full_model):
    model = full_model
    with pytest.raises(ValueError,match='reason'):
        configure_tactic_only_critic_scope(model,reason='')
    model._batch_ready = True
    with pytest.raises(ValueError,match='pending'):
        configure_tactic_only_critic_scope(model,reason='test')
    model._batch_ready = False
    model.rollout_buffer.pos = 1
    with pytest.raises(ValueError,match='empty rollout'):
        configure_tactic_only_critic_scope(model,reason='test')
    model.rollout_buffer.reset()
    configure_tactic_only_critic_scope(model,reason='test')
    assert not hasattr(model,'frozen_policy_parameter_names') or not model.frozen_policy_parameter_names
    saved = deepcopy(model.tactic_only_critic_training_scope)
    with pytest.raises(ValueError,match='release'):
        configure_frame_timing_feature_freeze(model)
    assert model.tactic_only_critic_training_scope == saved
    model.set_env(TinyFullEnv(model),force_reset=True)
    with pytest.raises(ValueError,match='detached'):
        release_tactic_only_critic_scope(model,reason='cannot switch live')
