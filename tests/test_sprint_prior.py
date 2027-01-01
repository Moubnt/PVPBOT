"""CPU-only detached v66 sprint-Hold initialization checks."""
import math
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.defense_semantic_policy import DefenseSemanticMaskablePolicy, ROLL_FAMILY_SOURCE, migrate_defense_semantic_policy
from pvpbot2.layernorm_policy import FirstLayerNormMaskablePolicy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.observation_runtime import ObservationRuntime
from pvpbot2.sprint_prior import SPRINT_HOLD_LOGIT_INDEX, VARIANT, migrate_sprint_hold_prior


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "init", lambda: pytest.fail("no CUDA in sprint prior test"))
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: pytest.fail("no CUDA RNG in sprint prior test"))


class TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(7926,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])
    def __init__(self): self.tick = 0
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); self.tick = 0
        return np.zeros(7926, np.float32), {}
    def action_masks(self): return np.ones(16, dtype=bool)
    def step(self, action):
        self.tick += 1
        return np.full(7926, .1, np.float32), float(action[1] == 1), self.tick == 4, False, {}


def semantic_schema():
    class Frames:
        manifest = {"catalog": {"sha256": ROLL_FAMILY_SOURCE["catalog_sha256"]}}
        def describe(self, *args): return {}
    runtime = ObservationRuntime(Frames()); runtime.build([{}, {}], now=1.)
    base = runtime.schema_manifest()
    tail = {"prefix_schema": base, "prefix_dimension": 7918, "flat_shape": [7922],
            "appended_names": ["self_original_dead", "enemy_original_dead", "death_draining", "drain_age_s_over_20"]}
    return {"prefix_schema": tail, "prefix_dimension": 7922, "flat_shape": [7926],
            "appended_names": ["movement_committed", "movement_ticks_left", "sprint_committed", "cadence_observed"]}


def detached_v66(tmp_path):
    model = MaskablePPO(FirstLayerNormMaskablePolicy, TinyEnv(), device="cpu", seed=31,
        n_steps=8, batch_size=8, n_epochs=1, policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]}})
    model.learn(8); model.boundary_policy_version = 66; model.save(tmp_path / "source")
    model = MaskablePPO.load(tmp_path / "source", env=None, device="cpu")
    migrate_defense_semantic_policy(model, observation_schema=semantic_schema())
    assert model.get_env() is None and type(model.policy) is DefenseSemanticMaskablePolicy
    return model


def rng_signature():
    state = capture_rng_state(); state["torch_cpu"] = state["torch_cpu"].numpy().tobytes()
    return pickle.dumps(state)


def test_only_sprint_hold_bias_changes_preserving_adam_rng_and_detaching_buffer(tmp_path):
    model = detached_v66(tmp_path); policy = model.policy
    parameters, hashes, optimizer = dict(policy.named_parameters()), parameter_hashes(model), policy.optimizer
    adam, rng = optimizer_state_hashes(model), rng_signature()
    counters = (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version)
    bias = policy.action_net.bias.detach().clone(); old_buffer = model.rollout_buffer
    old_buffer.pos, old_buffer.full = 8, True
    model._last_obs = np.ones((1, 7926), np.float32)
    x = torch.zeros((3, 7926)); masks = np.ones((3, 16), dtype=bool)
    before = policy.get_distribution(x, action_masks=masks).distributions[1].probs.clone()
    manifest = migrate_sprint_hold_prior(model, evidence_source="run10.05s_to_3.77s_defense_eval")
    after = policy.get_distribution(x, action_masks=masks).distributions[1].probs
    assert rng_signature() == rng and policy.optimizer is optimizer and optimizer_state_hashes(model) == adam
    assert all(dict(policy.named_parameters())[name] is value for name, value in parameters.items())
    assert all(parameter_hashes(model)[name] == digest for name, digest in hashes.items() if name != "action_net.bias")
    delta = policy.action_net.bias.detach() - bias
    assert torch.count_nonzero(delta) == 1 and delta[SPRINT_HOLD_LOGIT_INDEX].item() == pytest.approx(math.log(4), abs=2e-7)
    torch.testing.assert_close(after[:, 1] / after[:, 0], before[:, 1] / before[:, 0] * 4., atol=2e-7, rtol=2e-6)
    assert model.rollout_buffer is not old_buffer and model.rollout_buffer.pos == 0 and not model.rollout_buffer.full
    assert model._last_obs is None and model._last_episode_starts.all()
    assert counters == (model.num_timesteps, model._n_updates, model._episode_num, model.boundary_policy_version)
    assert manifest["variant"] == VARIANT and manifest["function_changed"]
    assert manifest["immediate_pretraining_evaluation_required"] and not manifest["sampled_actions_relabelled"]
    model.save(tmp_path / "sprint-prior")
    restored = MaskablePPO.load(tmp_path / "sprint-prior", env=None, device="cpu")
    assert restored.sprint_prior_manifest == manifest and restored.policy_variant == model.policy_variant


@pytest.mark.parametrize("case", ["attached", "repeated", "wrong_multiplier", "empty_source"])
def test_rejects_non_detached_or_repeated_without_mutation(tmp_path, case):
    model = detached_v66(tmp_path)
    if case == "attached": model.set_env(TinyEnv())
    if case == "repeated": migrate_sprint_hold_prior(model, evidence_source="fixture")
    hashes, adam, rng = parameter_hashes(model), optimizer_state_hashes(model), rng_signature()
    kwargs = {"evidence_source": "fixture"}
    if case == "wrong_multiplier": kwargs["odds_multiplier"] = 3.
    if case == "empty_source": kwargs["evidence_source"] = " "
    with pytest.raises(ValueError): migrate_sprint_hold_prior(model, **kwargs)
    assert parameter_hashes(model) == hashes and optimizer_state_hashes(model) == adam and rng_signature() == rng
