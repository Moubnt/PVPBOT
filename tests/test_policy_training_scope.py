"""CPU-only checks for the frame-timing imitation training scope."""
from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.defense_semantic_policy import ROLL_FAMILY_SOURCE, migrate_defense_semantic_policy
from pvpbot2.layernorm_policy import FirstLayerNormMaskablePolicy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.observation_runtime import ObservationRuntime
from pvpbot2.policy_training_scope import (
    FRAME_TIMING_FEATURE_FREEZE,
    apply_saved_training_scope,
    configure_frame_timing_feature_freeze,
    release_frame_timing_feature_freeze,
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: (_ for _ in ()).throw(AssertionError("CPU only")))


class TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(7926,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def __init__(self):
        self.tick = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick = 0
        return np.zeros(7926, dtype=np.float32), {}

    def action_masks(self):
        result = np.zeros(16, dtype=bool)
        result[[0, 9, 12, 13]] = True
        return result

    def step(self, action):
        reward = 1.0 if int(action[2]) == self.tick % 2 else -1.0
        self.tick += 1
        observation = np.full(7926, .1 if self.tick % 2 else -.1, dtype=np.float32)
        return observation, reward, self.tick == 4, False, {}


@pytest.fixture
def schema():
    class FakeFrames:
        manifest = {"catalog": {"sha256": ROLL_FAMILY_SOURCE["catalog_sha256"]}}
        def describe(self, *args):
            return {}
    runtime = ObservationRuntime(FakeFrames())
    runtime.build([{}, {}], now=1.0)
    base = runtime.schema_manifest()
    old = {"prefix_schema": base, "prefix_dimension": 7918, "flat_shape": [7922],
           "appended_names": ["self_original_dead", "enemy_original_dead", "death_draining", "drain_age_s_over_20"]}
    return {"prefix_schema": old, "prefix_dimension": 7922, "flat_shape": [7926],
            "appended_names": ["movement_committed", "movement_ticks_left", "sprint_committed", "cadence_observed"]}


@pytest.fixture
def imitation_model(tmp_path, schema):
    source = MaskablePPO(FirstLayerNormMaskablePolicy, TinyEnv(), device="cpu", seed=191,
                         n_steps=8, batch_size=8, n_epochs=1,
                         policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]}})
    source.learn(8)  # Populate native Adam in a synthetic CPU environment.
    source.save(tmp_path / "native")
    model = MaskablePPO.load(tmp_path / "native", env=None, device="cpu")
    migrate_defense_semantic_policy(model, observation_schema=schema, hidden_size=16)
    model.frame_wait_imitation_initialization = {"schema": "frame_wait_imitation_initialization_v1"}
    return model


def inference(model):
    x = torch.linspace(-.25, .25, 7926 * 2, dtype=torch.float32).reshape(2, 7926)
    masks = np.tile(TinyEnv().action_masks(), (2, 1))
    with torch.inference_mode():
        values = model.policy.predict_values(x).clone()
        probabilities = [part.probs.clone() for part in model.policy.get_distribution(x, action_masks=masks).distributions]
    return values, probabilities


def assert_frozen(model):
    names = dict(model.policy.named_parameters())
    assert tuple(getattr(model, "frozen_policy_parameter_names")) == FRAME_TIMING_FEATURE_FREEZE
    assert all(not names[name].requires_grad for name in FRAME_TIMING_FEATURE_FREEZE)


def test_configure_freezes_only_imitation_feature_layer_preserves_forward_and_adam(imitation_model):
    model = imitation_model
    before_outputs = inference(model)
    before_parameters = parameter_hashes(model)
    before_optimizer = optimizer_state_hashes(model)
    result = configure_frame_timing_feature_freeze(model)
    assert result["enabled"] and result["frozen_policy_parameter_names"] == list(FRAME_TIMING_FEATURE_FREEZE)
    assert_frozen(model)
    assert parameter_hashes(model) == before_parameters
    assert optimizer_state_hashes(model) == before_optimizer
    after_outputs = inference(model)
    torch.testing.assert_close(before_outputs[0], after_outputs[0], rtol=0, atol=0)
    for before, after in zip(before_outputs[1], after_outputs[1]):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_native_ppo_updates_other_parameters_but_not_frozen_feature_layer(imitation_model):
    model = imitation_model
    configure_frame_timing_feature_freeze(model)
    named = dict(model.policy.named_parameters())
    frozen = {name: named[name].detach().clone() for name in FRAME_TIMING_FEATURE_FREEZE}
    action_before = named["action_net.weight"].detach().clone()
    action_step = model.policy.optimizer.state[named["action_net.weight"]]["step"].detach().clone()
    model.set_env(TinyEnv(), force_reset=True)
    model.learn(8, reset_num_timesteps=False)
    assert_frozen(model)
    for name, value in frozen.items():
        assert torch.equal(named[name], value)
        assert named[name].grad is None
    assert not torch.equal(named["action_net.weight"], action_before)
    assert model.policy.optimizer.state[named["action_net.weight"]]["step"] > action_step
    assert model.policy.optimizer.state[named["action_net.weight"]]["exp_avg"].abs().sum() > 0


def test_native_and_project_checkpoint_roundtrips_reapply_scope(imitation_model, tmp_path):
    model = imitation_model
    configure_frame_timing_feature_freeze(model)
    expected = inference(model)
    model.save(tmp_path / "native")
    native = MaskablePPO.load(tmp_path / "native", env=None, device="cpu")
    assert tuple(native.frozen_policy_parameter_names) == FRAME_TIMING_FEATURE_FREEZE
    apply_saved_training_scope(native)
    assert_frozen(native)
    for before, after in zip(expected, inference(native)):
        if isinstance(before, list):
            for old, new in zip(before, after):
                torch.testing.assert_close(old, new, rtol=0, atol=0)
        else:
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    destination = save_checkpoint(model, tmp_path / "project", manifest={"test": "scope"},
                                  fixed_normalization={"kind": "fixed", "schema": {"flat_shape": [7926]}})
    restored, metadata, extra = load_checkpoint(destination, env=None, device="cpu")
    assert metadata["manifest"]["test"] == "scope" and extra is None
    assert_frozen(restored)
    for before, after in zip(expected, inference(restored)):
        if isinstance(before, list):
            for old, new in zip(before, after):
                torch.testing.assert_close(old, new, rtol=0, atol=0)
        else:
            torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_non_imitation_is_noop_and_unknown_saved_scope_fails_closed(imitation_model):
    model = imitation_model
    del model.frame_wait_imitation_initialization
    before = parameter_hashes(model)
    result = configure_frame_timing_feature_freeze(model)
    assert not result["enabled"] and not hasattr(model, "frozen_policy_parameter_names")
    assert parameter_hashes(model) == before
    model.frozen_policy_parameter_names = ("mlp_extractor.semantic_policy.0.weight", "unexpected")
    flags = {name: parameter.requires_grad for name, parameter in model.policy.named_parameters()}
    with pytest.raises(ValueError, match="exactly equal"):
        apply_saved_training_scope(model)
    assert flags == {name: parameter.requires_grad for name, parameter in model.policy.named_parameters()}


def test_explicit_release_preserves_forward_adam_and_survives_reload(imitation_model, tmp_path):
    model = imitation_model
    configure_frame_timing_feature_freeze(model)
    before, adam, output = parameter_hashes(model), optimizer_state_hashes(model), inference(model)
    counters = (model.num_timesteps, model._n_updates)
    rng = torch.get_rng_state().clone()
    report = release_frame_timing_feature_freeze(model, reason='joint distance and frame-time learning')
    assert not report['after']['enabled'] and not report['training_performed']
    assert parameter_hashes(model) == before
    assert optimizer_state_hashes(model) == adam
    assert (model.num_timesteps, model._n_updates) == counters
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(p.requires_grad for p in model.policy.parameters())
    after = inference(model)
    torch.testing.assert_close(output[0], after[0], rtol=0, atol=0)
    for x,y in zip(output[1],after[1]): torch.testing.assert_close(x,y,rtol=0,atol=0)
    path = save_checkpoint(model, tmp_path/'released', manifest={'scope_release':report})
    restored, _, _ = load_checkpoint(path, env=None, device='cpu')
    assert not restored.frozen_policy_parameter_names
    assert all(p.requires_grad for p in restored.policy.parameters())
    assert parameter_hashes(restored) == before
    assert optimizer_state_hashes(restored) == adam
    assert restored.frame_timing_feature_scope_release == report


def test_release_enables_real_native_update_and_rejects_live_or_unknown_scope(imitation_model):
    model = imitation_model
    configure_frame_timing_feature_freeze(model)
    release_frame_timing_feature_freeze(model, reason='test joint learning')
    weight = model.policy.mlp_extractor.semantic_policy[0].weight
    before = weight.detach().clone()
    model.set_env(TinyEnv(), force_reset=True)
    model.learn(32, reset_num_timesteps=False)
    assert not torch.equal(weight, before)
    assert model.policy.optimizer.state[weight]['step'] > 0
    with pytest.raises(ValueError, match='detached'):
        release_frame_timing_feature_freeze(model, reason='must reject attached')
