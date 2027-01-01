from copy import deepcopy
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.animation_categories import (
    AnimationVocabulary, PREFIX_DIMENSION, TAIL_DIMENSION, TOKEN_OFFSETS,
    animation_category_observation_space, make_animation_category_schema,
)
from pvpbot2.animation_category_policy import AnimationCategoryMaskablePolicy, migrate_animation_category_policy
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.defense_semantic_policy import (
    ROLL_FAMILY_SOURCE, _schema_layout, migrate_defense_semantic_policy, migrate_defense_turn_policy,
)
from pvpbot2.layernorm_policy import FirstLayerNormMaskablePolicy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.observation_runtime import ObservationRuntime
from pvpbot2.policy_training_scope import FRAME_TIMING_FEATURE_FREEZE, apply_saved_training_scope


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def schema():
    class Frames:
        manifest = {"catalog": {"sha256": ROLL_FAMILY_SOURCE["catalog_sha256"]}}
        def describe(self, *_):
            return {}
    runtime = ObservationRuntime(Frames())
    runtime.build([{}, {}], now=1.)
    schema = runtime.schema_manifest()
    dimension = 7918
    for prefix in ("life", "cadence", "wait"):
        schema = {"prefix_schema": schema, "prefix_dimension": dimension, "flat_shape": [dimension + 4],
                  "appended_names": [f"{prefix}_{index}" for index in range(4)]}
        dimension += 4
    return make_animation_category_schema(schema, AnimationVocabulary((10000000, 10002000, 27030000), {}))


class Env(gym.Env):
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])
    def __init__(self, schema=None):
        box = gym.spaces.Box(-1, 1, shape=(PREFIX_DIMENSION,), dtype=np.float32)
        self.observation_space = animation_category_observation_space(box, schema) if schema else box
        self.tick = 0
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick = 0
        return self.observe(), {}
    def observe(self):
        result = np.full(self.observation_space.shape, .05, np.float32)
        if len(result) > PREFIX_DIMENSION:
            result[PREFIX_DIMENSION:] = 0
            result[PREFIX_DIMENSION + np.asarray(TOKEN_OFFSETS)] = 3 + self.tick % 2
        return result
    def action_masks(self):
        return np.ones(16, bool)
    def step(self, action):
        self.tick += 1
        return self.observe(), float(action[2] == self.tick % 2), self.tick == 4, False, {}


@pytest.fixture
def model(schema, tmp_path):
    model = MaskablePPO(FirstLayerNormMaskablePolicy, Env(), device="cpu", seed=592,
                        n_steps=8, batch_size=8, n_epochs=1,
                        policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]}})
    model.learn(8)
    model.save(tmp_path / "source")
    model = MaskablePPO.load(tmp_path / "source", device="cpu", env=None)
    migrate_defense_semantic_policy(model, observation_schema=schema["prefix_schema"], hidden_size=16)
    migrate_defense_turn_policy(model, observation_schema=schema["prefix_schema"], hidden_size=8)
    model.frozen_policy_parameter_names = FRAME_TIMING_FEATURE_FREEZE
    apply_saved_training_scope(model)
    return model


def inputs():
    prefix = torch.as_tensor(np.random.default_rng(152).uniform(-.1, .1, (3, PREFIX_DIMENSION)).astype(np.float32))
    tail = torch.zeros(3, TAIL_DIMENSION)
    tail[:, list(TOKEN_OFFSETS)] = torch.tensor([[3.], [4.], [5.]])
    return prefix, torch.cat((prefix, tail), dim=1)


def outputs(model, tensor):
    with torch.inference_mode():
        distribution = model.policy.get_distribution(tensor, action_masks=np.ones((len(tensor), 16), bool))
        return [model.policy.predict_values(tensor).clone(), *[d.probs.clone() for d in distribution.distributions]]


def test_migration_is_exact_preserves_parameters_adam_rng_scope_and_native_roundtrip(model, schema, tmp_path):
    prefix, appended = inputs()
    expected = outputs(model, prefix)
    old = dict(model.policy.named_parameters())
    before, states = parameter_hashes(model), optimizer_state_hashes(model)
    optimizer = model.policy.optimizer
    rng = capture_rng_state()
    model.rollout_buffer.pos = 8
    model.rollout_buffer.full = True
    manifest = migrate_animation_category_policy(model, observation_schema=schema)
    after_rng = capture_rng_state()
    assert rng["python"] == after_rng["python"]
    assert torch.equal(rng["torch_cpu"], after_rng["torch_cpu"])
    assert pickle.dumps(rng["numpy"]) == pickle.dumps(after_rng["numpy"])
    assert model.policy.optimizer is optimizer
    now = dict(model.policy.named_parameters())
    assert all(now[name] is parameter for name, parameter in old.items())
    assert all(parameter_hashes(model)[name] == digest for name, digest in before.items())
    assert optimizer_state_hashes(model)["state"] == states["state"]
    assert all(not now[name].requires_grad for name in FRAME_TIMING_FEATURE_FREEZE)
    assert all(now[name].requires_grad and now[name] not in optimizer.state for name in manifest["new_parameter_names"])
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full
    assert _schema_layout(schema)[1] == PREFIX_DIMENSION + TAIL_DIMENSION
    assert model.policy.mlp_extractor.policy_net[0].in_features == PREFIX_DIMENSION
    assert model.policy.mlp_extractor.semantic_indices.max() < PREFIX_DIMENSION
    for old_output, actual in zip(expected, outputs(model, appended)):
        torch.testing.assert_close(old_output, actual, rtol=0, atol=0)
    model.save(tmp_path / "migrated")
    loaded = MaskablePPO.load(tmp_path / "migrated", device="cpu", env=None)
    assert type(loaded.policy) is AnimationCategoryMaskablePolicy
    apply_saved_training_scope(loaded)
    assert parameter_hashes(loaded) == parameter_hashes(model)
    assert optimizer_state_hashes(loaded) == optimizer_state_hashes(model)
    assert loaded.animation_category_migration_manifest == manifest
    for expected, actual in zip(outputs(model, appended), outputs(loaded, appended)):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_category_renumbering_with_same_embeddings_is_exactly_invariant(model, schema):
    migrate_animation_category_policy(model, observation_schema=schema)
    extractor = model.policy.mlp_extractor
    _, x = inputs()
    with torch.no_grad():
        for branch in (extractor.animation_policy, extractor.animation_value):
            branch[-1].weight.fill_(.03)
    before = outputs(model, x)
    swapped = x.clone()
    indices = PREFIX_DIMENSION + np.asarray(TOKEN_OFFSETS)
    swapped[0, indices] = 5
    swapped[2, indices] = 3
    with torch.no_grad():
        weight = extractor.animation_embedding.weight
        first, last = weight[3].clone(), weight[5].clone()
        weight[3], weight[5] = last, first
    for expected, actual in zip(before, outputs(model, swapped)):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_embeddings_change_actor_and_critic_and_train_with_native_maskable_ppo(model, schema):
    migrate_animation_category_policy(model, observation_schema=schema)
    extractor = model.policy.mlp_extractor
    _, x = inputs()
    same_prefix = x.clone()
    same_prefix[:, :PREFIX_DIMENSION] = x[0, :PREFIX_DIMENSION]
    with torch.no_grad():
        for branch in (extractor.animation_policy, extractor.animation_value):
            branch[-1].weight.fill_(.1)
    result = outputs(model, same_prefix)
    assert all(not torch.equal(item[0], item[1]) for item in result)
    original_embedding = extractor.animation_embedding.weight.detach().clone()
    frozen = {name: parameter.detach().clone() for name, parameter in model.policy.named_parameters()
              if name in FRAME_TIMING_FEATURE_FREEZE}
    model.set_env(Env(schema))
    model.learn(16)
    assert not torch.equal(original_embedding, extractor.animation_embedding.weight)
    assert all(torch.equal(value, dict(model.policy.named_parameters())[name]) for name, value in frozen.items())


def test_rejects_mismatched_schema_and_active_environment_without_mutation(model, schema):
    hashes, states = parameter_hashes(model), optimizer_state_hashes(model)
    broken = deepcopy(schema)
    broken["token_offsets"][0] += 1
    with pytest.raises(ValueError, match="schema or fingerprint"):
        migrate_animation_category_policy(model, observation_schema=broken)
    model.set_env(Env())
    with pytest.raises(ValueError, match="detached"):
        migrate_animation_category_policy(model, observation_schema=schema)
    assert parameter_hashes(model) == hashes and optimizer_state_hashes(model) == states
