"""Explicit CPU frozen evaluation protocol; no CUDA, game, or optimizer work."""
from copy import deepcopy
import random
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from pvpbot2.frozen_inference import frozen_evaluation_policy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from scripts.train_live import evaluate_frozen, main, parser
from tests.test_evaluation_horizon import Backend, Env


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: None)
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU evaluation tests must never initialize/read CUDA")
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", forbidden)


def model():
    policy = MaskableActorCriticPolicy(gym.spaces.Box(-1, 1, (2,), dtype=np.float32),
        gym.spaces.MultiDiscrete([9, 3, 4]), lambda _: .001)
    return SimpleNamespace(policy=policy, device=torch.device("cpu"), _n_updates=8, boundary_policy_version=21)


def test_opt_in_copy_preserves_native_probabilities_and_construction_rng():
    source = model()
    observation = torch.tensor([[.25, -.5]])
    masks = np.ones((1, 16), bool)
    masks[:, [1, 7, 10, 14]] = False
    with torch.no_grad():
        original = [d.probs.clone() for d in source.policy.get_distribution(observation, action_masks=masks).distributions]
    before = torch.get_rng_state().clone()
    clone, device = frozen_evaluation_policy(source, device="cpu", allow_stochastic_cpu=True)
    assert device.type == "cpu" and clone.optimizer is None
    assert torch.equal(before, torch.get_rng_state())
    with torch.no_grad():
        actual = [d.probs for d in clone.get_distribution(observation, action_masks=masks).distributions]
    assert all(torch.equal(a,b) for a,b in zip(original, actual))


def run(source, backend, env, path, episodes=24):
    return evaluate_frozen(source, env, backend, kinds=("model",), episodes=episodes, seed=907,
        deterministic=False, rhythm_period=.4, rhythm_jitter=.1, stop_file=path / "STOP",
        inference_device="cpu", allow_stochastic_cpu=True)


@pytest.mark.parametrize("fail", [False, True])
def test_cpu_protocol_restores_all_rng_and_model_state_even_on_exception(tmp_path, fail):
    source, backend = model(), Backend(30.)
    env = Env(backend, fail_step=fail)
    cpu = torch.get_rng_state().clone()
    python, numpy = random.getstate(), np.random.get_state()
    scenario = deepcopy(backend.rng.bit_generator.state)
    weights, adam = parameter_hashes(source), optimizer_state_hashes(source)
    if fail:
        with pytest.raises(RuntimeError, match="fixture sampling failure"):
            run(source, backend, env, tmp_path)
    else:
        first = run(source, backend, env, tmp_path)
        second_backend = Backend(30.)
        second = run(source, second_backend, Env(second_backend), tmp_path)
        choices = [row["first_choice"] for row in first[0]["rows"]]
        assert choices == [row["first_choice"] for row in second[0]["rows"]]
        assert len({tuple(row["action"]) for row in choices}) > 1
        assert first[0]["policy_sampling_rng"] == "torch_cpu"
        assert first[0]["evaluation_protocol"] == "independent_trial_torch_cpu_action_rng_v1"
        assert first[0]["seed"] == 907
        assert [row["action_seed"] for row in first[0]["rows"]] == [907+i*100003 for i in range(24)]
        assert backend.events[0]["evaluation_protocol"] == first[0]["evaluation_protocol"]
    assert torch.equal(cpu, torch.get_rng_state())
    assert python == random.getstate()
    after_numpy = np.random.get_state()
    assert numpy[0] == after_numpy[0] and numpy[2:] == after_numpy[2:]
    np.testing.assert_array_equal(numpy[1], after_numpy[1])
    assert scenario == backend.rng.bit_generator.state
    assert parameter_hashes(source) == weights and optimizer_state_hashes(source) == adam
    assert source._n_updates == 8 and source.boundary_policy_version == 21
    assert not backend.active and env.waiting_for_begin


def test_default_and_invalid_combinations_still_fail_before_cuda():
    assert parser().parse_args([]).cpu_stochastic_evaluation is False
    for options in (["--eval-inference-device", "cpu"],
                    ["--cpu-stochastic-evaluation"],
                    ["--cpu-stochastic-evaluation", "--eval-inference-device", "cpu", "--deterministic-evaluation"]):
        with patch("scripts.train_live.require_cuda") as startup:
            with pytest.raises(ValueError, match="CPU|cpu"):
                main(options)
        startup.assert_not_called()
    with patch("scripts.train_live.require_cuda", side_effect=RuntimeError("validated_before_cuda")):
        with pytest.raises(RuntimeError, match="validated_before_cuda"):
            main(["--cpu-stochastic-evaluation", "--eval-inference-device", "cpu"])
    source = model()
    with pytest.raises(ValueError, match="explicit stochastic"):
        frozen_evaluation_policy(source, device="cpu")
    with pytest.raises(ValueError, match="non-deterministic"):
        frozen_evaluation_policy(source, device="cpu", deterministic=True, allow_stochastic_cpu=True)


def test_cpu_warmup_finishes_at_closed_boundary_before_first_observation(tmp_path, monkeypatch):
    import pvpbot2.frozen_inference as inference
    source, backend = model(), Backend(30.)
    env = Env(backend)
    original_warmup = inference._warm_cpu_policy
    original_begin = env.begin_next_episode
    warmups = []

    def warmup(policy):
        assert not backend.active and env.waiting_for_begin
        result = original_warmup(policy)
        warmups.append(result)
        return result

    def begin(*args, **kwargs):
        assert len(warmups) == 1
        assert warmups[0]["forward_calls"] == 8
        return original_begin(*args, **kwargs)

    monkeypatch.setattr(inference, "_warm_cpu_policy", warmup)
    monkeypatch.setattr(env, "begin_next_episode", begin)
    result = run(source, backend, env, tmp_path, episodes=2)
    assert result[0]["cpu_inference_warmup"] == warmups[0]
    assert backend.events[0]["cpu_inference_warmup"] == warmups[0]


def test_cpu_warmup_failure_restores_rng_and_never_opens_a_battle(tmp_path, monkeypatch):
    import pvpbot2.frozen_inference as inference
    source, backend = model(), Backend(30.)
    env = Env(backend)
    before = torch.get_rng_state().clone()
    original_forward = MaskableActorCriticPolicy.forward

    def fail_clone(policy, *args, **kwargs):
        if policy.optimizer is None:
            torch.rand(4)
            raise RuntimeError("fixture CPU warmup failure")
        return original_forward(policy, *args, **kwargs)

    monkeypatch.setattr(MaskableActorCriticPolicy, "forward", fail_clone)
    # Verify the warmup's own finally path, without the evaluator's outer RNG
    # restoration concealing a priming failure that consumed random numbers.
    with pytest.raises(RuntimeError, match="warmup failure"):
        frozen_evaluation_policy(source, device="cpu", allow_stochastic_cpu=True)
    assert torch.equal(before, torch.get_rng_state())
    with patch.object(env, "begin_next_episode") as begin:
        with pytest.raises(RuntimeError, match="warmup failure"):
            run(source, backend, env, tmp_path, episodes=1)
        begin.assert_not_called()
    assert torch.equal(before, torch.get_rng_state())
    assert not backend.active and env.waiting_for_begin
