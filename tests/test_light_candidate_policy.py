"""CPU-only checks for the optional 7930 Light candidate residual."""
from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.defense_semantic_policy import (
    ROLL_FAMILY_SOURCE,
    migrate_defense_semantic_policy,
    migrate_defense_turn_policy,
)
from pvpbot2.layernorm_policy import FirstLayerNormMaskablePolicy
from pvpbot2.light_candidate_policy import (
    LIGHT_CANDIDATE_HIDDEN_SIZE,
    LightCandidateMaskablePolicy,
    light_candidate_feature_selection,
    migrate_light_candidate_policy,
)
from pvpbot2.light_wait_choice import NAMES, SCHEMA
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.observation_runtime import ObservationRuntime
from pvpbot2.policy_training_scope import FRAME_TIMING_FEATURE_FREEZE, apply_saved_training_scope


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def schema():
    class FakeFrames:
        manifest = {"catalog": {"sha256": ROLL_FAMILY_SOURCE["catalog_sha256"]}}

        def describe(self, *_args):
            return {}

    runtime = ObservationRuntime(FakeFrames())
    runtime.build([{}, {}], now=1.)
    base = runtime.schema_manifest()
    original_life = {"prefix_schema": base, "prefix_dimension": 7918, "flat_shape": [7922],
                     "appended_names": ["self_original_dead", "enemy_original_dead", "death_draining",
                                        "drain_age_s_over_20"]}
    movement = {"prefix_schema": original_life, "prefix_dimension": 7922, "flat_shape": [7926],
                "appended_names": ["movement_committed", "movement_ticks_left", "sprint_committed",
                                   "cadence_observed"]}
    return {"schema": SCHEMA, "prefix_schema": movement, "prefix_dimension": 7926, "flat_shape": [7930],
            "appended_names": list(NAMES)}


class TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(7930,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def __init__(self):
        self.tick = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick = 0
        return self._observation(), {}

    def _observation(self):
        return np.full(7930, .1 if self.tick % 2 else -.1, dtype=np.float32)

    def action_masks(self):
        mask = np.ones(16, dtype=bool)
        mask[14:] = False
        return mask

    def step(self, action):
        self.tick += 1
        return self._observation(), float(action[2] == self.tick % 2), self.tick == 4, False, {}


@pytest.fixture
def semantic_turn_model(tmp_path, schema):
    model = MaskablePPO(FirstLayerNormMaskablePolicy, TinyEnv(), device="cpu", seed=929,
                        n_steps=8, batch_size=8, n_epochs=1,
                        policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]}})
    model.learn(8)
    model.save(tmp_path / "source")
    model = MaskablePPO.load(tmp_path / "source", device="cpu", env=None)
    migrate_defense_semantic_policy(model, observation_schema=schema, hidden_size=16)
    migrate_defense_turn_policy(model, observation_schema=schema, hidden_size=8)
    return model


def observations():
    return torch.as_tensor(np.random.default_rng(661).uniform(-.5, .5, (4, 7930)).astype(np.float32))


def outputs(model, x):
    mask = np.ones((len(x), 16), dtype=bool)
    with torch.inference_mode():
        distribution = model.policy.get_distribution(x, action_masks=mask)
        return [model.policy.predict_values(x).clone(),
                *[part.probs.clone() for part in distribution.distributions]]


def test_zero_residual_is_exactly_equivalent_and_preserves_adam_scope_and_roundtrip(semantic_turn_model, schema, tmp_path):
    model = semantic_turn_model
    x = observations()
    before = outputs(model, x)
    old = dict(model.policy.named_parameters())
    hashes, states = parameter_hashes(model), optimizer_state_hashes(model)
    optimizer = model.policy.optimizer
    model.frozen_policy_parameter_names = FRAME_TIMING_FEATURE_FREEZE
    apply_saved_training_scope(model)
    scope = {name: parameter.requires_grad for name, parameter in old.items()}
    model.rollout_buffer.pos = 8
    model.rollout_buffer.full = True

    manifest = migrate_light_candidate_policy(model, observation_schema=schema)

    assert type(model.policy) is LightCandidateMaskablePolicy
    assert manifest["initial_forward_function_preserved"] and manifest["actor_only_critic_unchanged"]
    assert manifest["hidden_size"] == LIGHT_CANDIDATE_HIDDEN_SIZE
    assert model.policy.optimizer is optimizer
    now = dict(model.policy.named_parameters())
    assert all(now[name] is parameter and now[name].requires_grad is scope[name] for name, parameter in old.items())
    assert all(parameter_hashes(model)[name] == digest for name, digest in hashes.items())
    assert optimizer_state_hashes(model)["state"] == states["state"]
    assert all(now[name] not in optimizer.state for name in manifest["new_parameter_names"])
    assert tuple(model.frozen_policy_parameter_names) == FRAME_TIMING_FEATURE_FREEZE
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full
    for expected, actual in zip(before, outputs(model, x)):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    model.save(tmp_path / "candidate")
    restored = MaskablePPO.load(tmp_path / "candidate", device="cpu", env=None)
    assert type(restored.policy) is LightCandidateMaskablePolicy
    assert restored.light_candidate_migration_manifest == manifest
    assert tuple(restored.frozen_policy_parameter_names) == FRAME_TIMING_FEATURE_FREEZE
    apply_saved_training_scope(restored)
    assert not restored.policy.mlp_extractor.semantic_policy[0].weight.requires_grad
    assert not restored.policy.mlp_extractor.semantic_policy[0].bias.requires_grad
    assert parameter_hashes(restored) == parameter_hashes(model)
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(model)
    for expected, actual in zip(outputs(model, x), outputs(restored, x)):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_light_candidate_alone_can_change_all_actor_heads_not_critic(semantic_turn_model, schema):
    model = semantic_turn_model
    selection = light_candidate_feature_selection(schema, 7930)
    x = torch.zeros((2, 7930), dtype=torch.float32)
    changed = x.clone()
    # Only the named Light-row mapping-valid input changes.
    changed[1, selection["candidate_indices"][0]] = 1.
    baseline = outputs(model, changed)
    migrate_light_candidate_policy(model, observation_schema=schema)
    extractor = model.policy.mlp_extractor
    with torch.no_grad():
        extractor.light_candidate_policy[0].weight.zero_()
        extractor.light_candidate_policy[0].bias.zero_()
        extractor.light_candidate_policy[0].weight[0, 0] = 1.
        extractor.light_candidate_policy[-1].weight.zero_()
        extractor.light_candidate_policy[-1].bias.zero_()
        extractor.light_candidate_policy[-1].weight[:, 0] = .1
    before = outputs(model, x)
    after = outputs(model, changed)
    # The existing critic can already consume candidate columns.  Actor-only
    # means this migration leaves that exact old critic response untouched.
    torch.testing.assert_close(baseline[0], after[0], rtol=0, atol=0)
    for old, new, old_input, new_input in zip(baseline[1:], after[1:], before[1:], after[1:]):
        assert not torch.equal(old, new)
        assert not torch.equal(old_input[1], new_input[1])


def test_rejects_unsupported_schema_and_active_environment_before_mutation(semantic_turn_model, schema):
    model = semantic_turn_model
    hashes, states = parameter_hashes(model), optimizer_state_hashes(model)
    broken = deepcopy(schema)
    broken["prefix_schema"]["prefix_schema"]["prefix_schema"]["candidate_names"] = (
        broken["prefix_schema"]["prefix_schema"]["prefix_schema"]["candidate_names"][:-1]
    )
    with pytest.raises(ValueError, match="exactly equal"):
        migrate_light_candidate_policy(model, observation_schema=broken)
    assert parameter_hashes(model) == hashes and optimizer_state_hashes(model) == states
    with pytest.raises(ValueError, match="3x74"):
        light_candidate_feature_selection(broken, 7930)

    model.set_env(TinyEnv())
    with pytest.raises(ValueError, match="detached model or closed boundary"):
        migrate_light_candidate_policy(model, observation_schema=schema)
    assert parameter_hashes(model) == hashes and optimizer_state_hashes(model) == states
