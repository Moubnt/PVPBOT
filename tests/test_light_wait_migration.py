"""Detached CPU migration checks for the optional Light-wait observation tail."""
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.defense_semantic_policy import (
    DefenseSemanticTurnMaskablePolicy,
    semantic_selection,
    turn_feature_selection,
)
from pvpbot2.light_wait_choice import NAMES, SCHEMA
from pvpbot2.model_migration import (
    make_light_wait_normalization,
    migrate_appended_observations,
    optimizer_state_hashes,
    parameter_hashes,
)


SOURCE = Path("runs/live/symmetric_stationary_spam_gpu_001/candidates/0003_batch_0002")


class ClosedShapeEnv(gym.Env):
    observation_space = gym.spaces.Box(-1., 1., shape=(7930,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def reset(self, **_kwargs):
        raise AssertionError("detached migration must not reset or sample")

    def step(self, _action):
        raise AssertionError("detached migration must not execute")


def _env():
    return DummyVecEnv([ClosedShapeEnv])


def _outputs(model, observation):
    mask = np.ones((len(observation), 16), dtype=bool)
    with torch.inference_mode():
        return [model.policy.predict_values(observation).clone(),
                *[part.probs.clone() for part in model.policy.get_distribution(
                    observation, action_masks=mask).distributions]]


@pytest.mark.skipif(not SOURCE.is_dir(), reason="trusted v145 checkpoint fixture is absent")
def test_v145_light_wait_append_preserves_prefix_schema_scope_adam_and_roundtrip(tmp_path):
    """A real detached v145 policy must reload with its new full schemas."""
    torch.set_num_threads(1)
    model, metadata, _ = load_checkpoint(SOURCE, env=None, device="cpu", restore_rng=False)
    old_normalization = metadata["normalization"]["config"]
    assert old_normalization["schema"]["flat_shape"] == [7926]
    new_normalization = make_light_wait_normalization(old_normalization, old_dimension=7926)
    assert new_normalization["schema"]["schema"] == SCHEMA
    assert new_normalization["schema"]["appended_names"] == list(NAMES)

    source = torch.linspace(-.5, .5, 7926).reshape(1, -1)
    before = _outputs(model, source)
    old_parameters = dict(model.policy.named_parameters())
    old_values = {name: value.detach().clone() for name, value in old_parameters.items()}
    old_moments = {
        name: {key: value.detach().clone() for key, value in model.policy.optimizer.state[parameter].items()
               if isinstance(value, torch.Tensor)}
        for name, parameter in old_parameters.items()
    }
    old_states = optimizer_state_hashes(model)
    scope = {name: value.requires_grad for name, value in old_parameters.items()}
    old_semantic = deepcopy(model.policy.defense_semantic_schema)
    old_turn = deepcopy(model.policy.defense_turn_schema)
    old_selection = semantic_selection(old_semantic, 7926)
    old_turn_selection = turn_feature_selection(old_turn, 7926)

    manifest = migrate_appended_observations(model, _env(), old_normalization=old_normalization,
                                             new_normalization=new_normalization)
    assert model.get_env() is not None  # attached only after all detached preflight succeeds
    assert type(model.policy) is DefenseSemanticTurnMaskablePolicy
    assert model.observation_space.shape == (7930,)
    assert model.policy.features_dim == 7930
    assert model.policy.defense_semantic_schema == new_normalization["schema"]
    assert model.policy.defense_turn_schema == new_normalization["schema"]
    assert model.policy_kwargs["defense_semantic_schema"] == new_normalization["schema"]
    assert model.policy_kwargs["defense_turn_schema"] == new_normalization["schema"]
    assert manifest["appended_names"] == list(NAMES)
    assert manifest["semantic_schema_sync"]["selection_prefix_preserved"]
    assert manifest["semantic_schema_sync"]["old_selection_width"] == len(old_selection["indices"])
    assert manifest["semantic_schema_sync"]["new_selection_width"] == len(old_selection["indices"]) + 4

    new_selection = semantic_selection(new_normalization["schema"], 7930)
    assert new_selection["indices"][:len(old_selection["indices"])] == old_selection["indices"]
    assert new_selection["indices"][-4:] == [7926, 7927, 7928, 7929]
    assert turn_feature_selection(new_normalization["schema"], 7930) == old_turn_selection
    torch.testing.assert_close(
        model.policy.mlp_extractor.semantic_indices[:-4],
        torch.as_tensor(old_selection["indices"], dtype=torch.long), rtol=0, atol=0,
    )

    # Values/probabilities are unchanged when the new fields are nonzero,
    # because all four inserted native and semantic columns start at zero.
    extended = torch.cat((source, torch.tensor([[.2, .8, 1., .5]])), dim=1)
    after = _outputs(model, extended)
    for expected, observed in zip(before, after):
        torch.testing.assert_close(expected, observed, rtol=1e-5, atol=2e-6)

    current = dict(model.policy.named_parameters())
    padded = {entry["name"]: entry for entry in manifest["padded_parameters"]}
    assert set(padded) == {
        "mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight",
        "mlp_extractor.semantic_policy.0.weight", "mlp_extractor.semantic_value.0.weight",
    }
    for name, parameter in current.items():
        assert parameter.requires_grad is scope[name]
        if name not in padded:
            assert parameter is old_parameters[name]
            assert torch.equal(parameter, old_values[name])
            continue
        entry = padded[name]
        start = entry["new_columns_start"]
        old = old_values[name]
        assert torch.equal(parameter[:, :start], old[:, :start])
        assert torch.equal(parameter[:, start + 4:], old[:, start:])
        assert not parameter[:, start:start + 4].count_nonzero()
        state = model.policy.optimizer.state[parameter]
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key][:, :start], old_moments[name][key][:, :start])
            assert torch.equal(state[key][:, start + 4:], old_moments[name][key][:, start:])
            assert not state[key][:, start:start + 4].count_nonzero()
            assert state[key].shape[1] == old.shape[1] + 4
        assert entry["new_columns_nonzero"] == 0
    after_states = optimizer_state_hashes(model)
    for name, state in old_states["state"].items():
        if name not in padded:
            assert after_states["state"][name] == state

    destination = save_checkpoint(model, tmp_path / "v145_light_wait", manifest={"migration": manifest},
                                  fixed_normalization=new_normalization)
    restored, restored_metadata, _ = load_checkpoint(destination, env=None, device="cpu", restore_rng=False)
    assert type(restored.policy) is DefenseSemanticTurnMaskablePolicy
    assert restored.policy.defense_semantic_schema == new_normalization["schema"]
    assert restored.policy.defense_turn_schema == new_normalization["schema"]
    assert restored.policy_kwargs["defense_semantic_schema"] == new_normalization["schema"]
    assert restored.policy_kwargs["defense_turn_schema"] == new_normalization["schema"]
    assert restored_metadata["normalization"]["config"] == new_normalization
    assert parameter_hashes(restored) == parameter_hashes(model)
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(model)
    for expected, observed in zip(_outputs(model, extended), _outputs(restored, extended)):
        torch.testing.assert_close(expected, observed, rtol=0, atol=0)


def test_light_wait_normalization_rejects_reorder_or_repeat():
    old = {"kind": "fixed_observable_scaling", "action_dimensions": [9, 3, 4],
           "schema": {"schema": "fixture_v4", "flat_shape": [7926]}}
    new = make_light_wait_normalization(old, old_dimension=7926)
    assert new["schema"]["appended_names"] == list(NAMES)
    with pytest.raises(ValueError, match="already appended"):
        make_light_wait_normalization(new, old_dimension=7930)


@pytest.mark.skipif(not SOURCE.is_dir(), reason="trusted v145 checkpoint fixture is absent")
def test_v145_rejects_reordered_light_wait_schema_without_mutating_detached_model():
    torch.set_num_threads(1)
    model, metadata, _ = load_checkpoint(SOURCE, env=None, device="cpu", restore_rng=False)
    old_normalization = metadata["normalization"]["config"]
    malformed = make_light_wait_normalization(old_normalization, old_dimension=7926)
    malformed["schema"]["appended_names"].reverse()
    before_parameters = parameter_hashes(model)
    before_optimizer = optimizer_state_hashes(model)
    with pytest.raises(ValueError, match="append exactly four declared features"):
        migrate_appended_observations(model, _env(), old_normalization=old_normalization,
                                     new_normalization=malformed)
    assert parameter_hashes(model) == before_parameters
    assert optimizer_state_hashes(model) == before_optimizer
    assert model.observation_space.shape == (7926,)
