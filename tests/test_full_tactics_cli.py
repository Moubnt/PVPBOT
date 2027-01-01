"""Full-tactic entrypoint admission/migration without GPU or game startup."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy, make_full_tactic_schema
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from scripts.train_live import (load_full_tactics_configuration, main, parser,
                                prepare_full_tactics_checkpoint, validate_full_tactics_scope)
from test_full_tactic_policy import source, ENABLED_HEAVY_SOURCE


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def valid_arguments():
    return ["--stage", "D_pvp", "--control-profile", "mobile_defense_light",
            "--start-protocol", "armed_commit_v2", "--resume", "checkpoint",
            "--animation-vocabulary", "vocabulary.json", "--animation-action-contract",
            "--sprint-attack-direction-gate", "--full-tactics-config", "full.json"]


def test_flags_are_explicit_and_defaults_preserve_old_mode():
    defaults = parser().parse_args([])
    assert defaults.full_tactics_config is None and defaults.migrate_full_tactics is False
    validate_full_tactics_scope(defaults)
    args = parser().parse_args(valid_arguments() + ["--migrate-full-tactics"])
    assert args.full_tactics_config == Path("full.json") and args.migrate_full_tactics
    validate_full_tactics_scope(args)


@pytest.mark.parametrize("changes,match", [
    ({"full_tactics_config": None, "migrate_full_tactics": True}, "requires --full"),
    ({"resume": None}, "resumed D_pvp"),
    ({"stage": "A_roll"}, "resumed D_pvp"),
    ({"control_profile": "standard"}, "resumed D_pvp"),
    ({"start_protocol": "legacy"}, "resumed D_pvp"),
    ({"animation_vocabulary": None}, "animation vocabulary"),
    ({"animation_action_contract": False}, "animation vocabulary"),
    ({"sprint_attack_direction_gate": False}, "animation vocabulary"),
    ({"light_wait_seconds": .2}, "wait extension"),
    ({"light_wait_mode": "explicit"}, "wait extension"),
    ({"migrate_defense_turn": True}, "isolated migration"),
    ({"migrate_light_wait_observation": True}, "isolated migration"),
    ({"sprint_hold_odds_multiplier": 2.}, "sprint-prior"),
])
def test_bad_scope_fails_before_gpu_or_config_io(changes, match):
    args = parser().parse_args(valid_arguments())
    vars(args).update(changes)
    with patch("scripts.train_live.require_cuda") as cuda, patch("pathlib.Path.read_bytes") as reading:
        with pytest.raises(ValueError, match=match):
            validate_full_tactics_scope(args)
    cuda.assert_not_called()
    reading.assert_not_called()


def test_invalid_migration_flag_main_rejects_before_startup():
    with patch("scripts.train_live.require_cuda") as cuda:
        with pytest.raises(ValueError, match="requires --full"):
            main(["--migrate-full-tactics"])
    cuda.assert_not_called()


def test_config_bytes_and_payload_are_forwarded_to_backend_before_start(tmp_path):
    payload = {"version": "test-public-config", "minimum_w_seconds": .1}
    config_path = tmp_path / "full.json"
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    config_path.write_bytes(raw)
    (tmp_path / "vocabulary.json").write_text("{}", encoding="utf-8")
    argv = valid_arguments() + ["--root", str(tmp_path), "--output", str(tmp_path / "new-run"),
                                "--validate-only", "--guard-break-cost-hp", "0"]
    parsed = parser().parse_args(argv)
    loaded, provenance = load_full_tactics_configuration(parsed)
    assert loaded == payload and provenance["config"] == payload
    assert provenance["sha256"] == hashlib.sha256(raw).hexdigest()
    assert provenance["path"] == str(config_path.resolve())
    class StopAtConstructor(Exception):
        pass
    with patch("scripts.train_live.require_cuda", return_value={"test": "no GPU"}), \
         patch("pvpbot2.full_pvp_env.FullPVPBackend", side_effect=StopAtConstructor) as constructor:
        with pytest.raises(StopAtConstructor):
            main(argv)
    assert constructor.call_args.kwargs["full_tactics_config"] == payload
    assert constructor.call_args.kwargs["control_profile"] == "mobile_defense_light"
    assert not (tmp_path / "new-run").exists()


def normalizations(source):
    old = {"kind": "fixed_observable_scaling", "stage": "D_pvp", "action_dimensions": [9, 3, 4],
           "schema": deepcopy(source.policy.animation_category_schema), "other_scale": .25}
    schema = make_full_tactic_schema(old["schema"], ["self_w_held_100ms", "guard_observed"])
    new = {**old, "schema": schema, "action_dimensions": [9, 3, 15]}
    return old, new


def test_explicit_migration_checkpoint_roundtrip_and_normal_resume(source, tmp_path):
    old, new = normalizations(source)
    before, optimizer = parameter_hashes(source), optimizer_state_hashes(source)
    path = save_checkpoint(source, tmp_path / "old-verified", manifest={"scope": "offline", 'source_action_semantics': ENABLED_HEAVY_SOURCE}, fixed_normalization=old)
    loaded, metadata, _ = load_checkpoint(path, env=None, device="cpu")
    report = prepare_full_tactics_checkpoint(loaded, metadata["normalization"]["config"], new, migrate=True,
        source_manifest=metadata['manifest'])
    assert report["training_performed"] is False and report["restart_requires_new_episode"] is True
    assert type(loaded.policy) is FullTacticMaskablePolicy
    assert all(parameter_hashes(loaded)[name] == digest for name, digest in before.items())
    assert optimizer_state_hashes(loaded)["state"] == optimizer["state"]
    assert metadata["normalization"]["config"] == old  # source manifest remains unchanged
    saved = save_checkpoint(loaded, tmp_path / "new-full", manifest={"full_tactic_migration": report},
                            fixed_normalization=new)
    resumed, metadata2, _ = load_checkpoint(saved, env=None, device="cpu")
    hashes, states = parameter_hashes(resumed), optimizer_state_hashes(resumed)
    assert prepare_full_tactics_checkpoint(resumed, metadata2["normalization"]["config"], new, migrate=False) is None
    assert parameter_hashes(resumed) == hashes and optimizer_state_hashes(resumed) == states
    assert metadata2["manifest"]["full_tactic_migration"] == report
    with pytest.raises(ValueError, match="repeated migration"):
        prepare_full_tactics_checkpoint(resumed, metadata2["normalization"]["config"], new, migrate=True)
    # Generic checkpoint verification remains authoritative; no migration flag
    # can bypass a corrupt model archive before deserialization.
    with (saved / "model.zip").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="integrity failure"):
        load_checkpoint(saved, env=None, device="cpu")


@pytest.mark.parametrize("case", ["missing_flag", "changed_scale", "changed_prefix", "wrong_actions"])
def test_migration_rejects_changed_semantics_without_mutation(source, case):
    old, new = normalizations(source)
    before, states = parameter_hashes(source), optimizer_state_hashes(source)
    migrate = case != "missing_flag"
    if case == "changed_scale":
        new["other_scale"] = 99.
    elif case == "changed_prefix":
        old["schema"] = {"flat_shape": [8433]}
    elif case == "wrong_actions":
        new["action_dimensions"] = [9, 3, 4]
    with pytest.raises(ValueError):
        prepare_full_tactics_checkpoint(source, old, new, migrate=migrate)
    assert parameter_hashes(source) == before and optimizer_state_hashes(source) == states


@pytest.mark.parametrize('manifest', [None, {}])
def test_migration_helper_rejects_unknown_source_action_semantics(source, manifest):
    old,new = normalizations(source)
    parameters,adam = parameter_hashes(source),optimizer_state_hashes(source)
    with pytest.raises(ValueError,match='explicit source evidence'):
        prepare_full_tactics_checkpoint(source,old,new,migrate=True,source_manifest=manifest)
    assert parameter_hashes(source)==parameters and optimizer_state_hashes(source)==adam
    assert tuple(source.action_space.nvec)==(9,3,4)


def test_frozen_evaluation_records_fifteen_tactics_without_device_start(tmp_path):
    from types import SimpleNamespace
    from test_evaluation_horizon import Backend, Env, Policy
    from scripts.train_live import evaluate_frozen
    class FullPolicy(Policy):
        def __call__(self, observation, **kwargs):
            return torch.tensor([[0, 0, 14]]), self.predict_values(observation), torch.tensor([0.])
        def get_distribution(self, observation, **kwargs):
            probabilities = torch.zeros(1, 15)
            probabilities[0, 14] = 1.
            return SimpleNamespace(distributions=[None, None, SimpleNamespace(probs=probabilities)])
    class FullEnv(Env):
        def action_masks(self):
            mask = np.zeros((1, 27), bool)
            mask[0, [0, 9, 26]] = True
            return mask
    backend = Backend(.15)
    model = SimpleNamespace(_n_updates=0, boundary_policy_version=176, policy=FullPolicy(), device=torch.device("cpu"))
    results = evaluate_frozen(model, FullEnv(backend), backend, kinds=("model",), episodes=1,
        seed=9901, deterministic=False, rhythm_period=.4, rhythm_jitter=.1, stop_file=tmp_path / "STOP")
    assert results[0]["rows"][0]["tactic_requests"] == [0] * 14 + [1]
    assert model._n_updates == 0 and not backend.active
