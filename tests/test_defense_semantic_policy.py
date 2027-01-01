"""CPU synthetic native-policy migration checks; no game observations/control."""
from copy import deepcopy
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.defense_semantic_policy import (
    DefenseSemanticMaskablePolicy, DefenseSemanticTurnMaskablePolicy, ROLL_FAMILY_SOURCE,
    migrate_defense_semantic_policy, migrate_defense_turn_policy, semantic_selection, turn_feature_selection,
)
from pvpbot2.layernorm_policy import FirstLayerNormMaskablePolicy
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.observation_runtime import ObservationRuntime


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def forbidden(*args, **kwargs):
        raise AssertionError("semantic unit tests must never initialize/read CUDA")
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", forbidden)


@pytest.fixture
def schema():
    class FakeFrames:
        manifest = {"catalog": {"sha256": ROLL_FAMILY_SOURCE["catalog_sha256"]}}
        def describe(self, *args):
            return {}
    runtime = ObservationRuntime(FakeFrames())
    runtime.build([{}, {}], now=1.)  # named layout only; no claimed valid game state
    base = runtime.schema_manifest()
    old = {"prefix_schema": base, "prefix_dimension": 7918, "flat_shape": [7922],
           "appended_names": ["self_original_dead", "enemy_original_dead", "death_draining", "drain_age_s_over_20"]}
    return {"prefix_schema": old, "prefix_dimension": 7922, "flat_shape": [7926],
            "appended_names": ["movement_committed", "movement_ticks_left", "sprint_committed", "cadence_observed"]}


class TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(7926,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])
    def __init__(self):
        self.tick = 0
    def observation(self):
        return np.full(7926, .1 if self.tick % 2 else -.1, np.float32)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick = 0
        return self.observation(), {}
    def action_masks(self):
        mask = np.ones(16, bool)
        mask[14:] = False
        return mask
    def step(self, action):
        self.tick += 1
        return self.observation(), float(action[2] == self.tick % 2), self.tick == 4, False, {}


@pytest.fixture
def model(tmp_path):
    native = MaskablePPO(FirstLayerNormMaskablePolicy, TinyEnv(), device="cpu", seed=962,
        n_steps=8, batch_size=8, n_epochs=1, policy_kwargs={"net_arch": {"pi": [16,16], "vf": [16,16]}})
    native.learn(8)  # actual native toy update creates Adam moments, not RL game evidence
    native.boundary_policy_version = 52
    native.save(tmp_path / "source")
    return MaskablePPO.load(tmp_path / "source", device="cpu", env=None)


def observations():
    return torch.as_tensor(np.random.default_rng(729).uniform(-.5,.5,(4,7926)).astype(np.float32))


def outputs(model, x):
    masks = np.tile(TinyEnv().action_masks(), (len(x),1))
    with torch.no_grad():
        actions, full_values, full_logp = model.policy(x, deterministic=True, action_masks=masks)
        values, evaluated_logp, entropy = model.policy.evaluate_actions(x, actions, action_masks=masks)
        dist = model.policy.get_distribution(x, action_masks=masks)
        return [full_values.clone(), full_logp.clone(), values.clone(), evaluated_logp.clone(),
                entropy.clone(), model.policy.predict_values(x).clone(),
                *[part.probs.clone() for part in dist.distributions]]


def rng_signature():
    state = capture_rng_state()
    state["torch_cpu"] = state["torch_cpu"].numpy().tobytes()
    return pickle.dumps(state)


def test_initial_all_paths_equivalent_existing_adam_and_rng_preserved(model, schema):
    x = observations()
    before = outputs(model,x)
    parameters = dict(model.policy.named_parameters())
    hashes, states = parameter_hashes(model), optimizer_state_hashes(model)
    optimizer = model.policy.optimizer
    counters = (model.num_timesteps,model._n_updates,model.boundary_policy_version)
    model.rollout_buffer.full = True
    model.rollout_buffer.pos = 8
    model._last_obs = np.zeros((1,7926),np.float32)
    rng = rng_signature()
    report = migrate_defense_semantic_policy(model,observation_schema=schema,hidden_size=16)
    assert rng_signature() == rng
    assert report["initial_forward_function_preserved"] and report["discarded_rollout"]["full"]
    assert type(model.policy) is DefenseSemanticMaskablePolicy
    assert model.policy.optimizer is optimizer
    current = dict(model.policy.named_parameters())
    assert all(current[name] is parameter for name,parameter in parameters.items())
    assert all(parameter_hashes(model)[name] == digest for name,digest in hashes.items())
    assert optimizer_state_hashes(model)["state"] == states["state"]
    assert all(current[name] not in optimizer.state for name in report["new_parameter_names"])
    assert optimizer.param_groups[0]["params"] == list(model.policy.parameters())
    assert counters == (model.num_timesteps,model._n_updates,model.boundary_policy_version)
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full and model._last_obs is None
    for old,new in zip(before,outputs(model,x)):
        torch.testing.assert_close(old,new,rtol=0,atol=0)


@pytest.mark.parametrize("update", [False,True])
def test_native_save_load_and_parameter_adam_mapping(model,schema,tmp_path,update):
    report = migrate_defense_semantic_policy(model,observation_schema=schema)
    if update:
        model.set_env(TinyEnv())
        model.learn(16,reset_num_timesteps=False)
    before = outputs(model,observations())
    hashes,states = parameter_hashes(model),optimizer_state_hashes(model)
    model.save(tmp_path/"semantic")
    restored = MaskablePPO.load(tmp_path/"semantic",device="cpu",env=None)
    assert restored.defense_semantic_migration_manifest == report
    assert type(restored.policy) is DefenseSemanticMaskablePolicy
    assert parameter_hashes(restored)==hashes
    assert optimizer_state_hashes(restored)==states
    for old,new in zip(before,outputs(restored,observations())):
        torch.testing.assert_close(old,new,rtol=0,atol=0)


def test_residual_actor_critic_gradient_and_effect_reach_all_paths(model,schema):
    migrate_defense_semantic_policy(model,observation_schema=schema)
    p=model.policy;x=observations()
    masks=np.tile(TinyEnv().action_masks(),(len(x),1))
    initial=outputs(model,x)
    for _ in range(2):
        p.optimizer.zero_grad()
        dist=p.get_distribution(x,action_masks=masks)
        loss=-dist.distributions[2].log_prob(torch.ones(len(x),dtype=torch.long)).mean()
        loss=loss+(p.predict_values(x)-.7).square().mean()
        loss.backward()
        for branch in (p.mlp_extractor.semantic_policy,p.mlp_extractor.semantic_value):
            assert branch[-1].weight.grad.abs().sum()>0
        p.optimizer.step()
    # First layers start behind zero residual outputs; they receive gradients
    # after the first last-layer update, rather than pretending otherwise.
    for branch in (p.mlp_extractor.semantic_policy,p.mlp_extractor.semantic_value):
        assert branch[0].weight.grad.abs().sum()>0
    after=outputs(model,x)
    assert not torch.equal(initial[0],after[0])
    assert not torch.equal(initial[-1],after[-1])
    torch.testing.assert_close(after[0],after[2])
    torch.testing.assert_close(after[0],after[5])
    torch.testing.assert_close(after[1],after[3])


def test_schema_selects_current_features_and_keeps_mapping_unknown(schema):
    s=semantic_selection(schema,7926)
    base=schema["prefix_schema"]["prefix_schema"]
    width=base["short_shape"][1]
    assert min(s["indices"])>=30*width
    assert not any("animation_id" in n or "mapping_valid" in n for n in s["names"])
    assert not s["candidate_mapping_valid_changed"]
    assert s["roll_family_source"]["current_request_mapping_or_latency_verified"] is False
    assert s["constants"]==[1.,0.,13/30,21/30,22/30]
    index=s["names"].index("enemy_frame_attack0_start_over_3")
    assert s["scales"][index]==3.


def test_invalid_schema_and_double_migration_fail_before_mutation(model,schema):
    old=parameter_hashes(model)
    broken=deepcopy(schema)
    broken["prefix_schema"]["prefix_schema"]["frame_catalog_sha256"]="unverified"
    with pytest.raises(ValueError,match="verified 1.17"):
        migrate_defense_semantic_policy(model,observation_schema=broken)
    assert parameter_hashes(model)==old and type(model.policy) is FirstLayerNormMaskablePolicy
    broken=deepcopy(schema);broken["appended_names"][0]="enemy_future_attack_seed"
    with pytest.raises(ValueError,match="observable"):
        migrate_defense_semantic_policy(model,observation_schema=broken)
    migrate_defense_semantic_policy(model,observation_schema=schema)
    with pytest.raises(ValueError,match="exactly once"):
        migrate_defense_semantic_policy(model,observation_schema=schema)


def test_turn_features_are_current_held_input_deltas_not_motion_claims(model,schema):
    migrate_defense_semantic_policy(model,observation_schema=schema)
    report=migrate_defense_turn_policy(model,observation_schema=schema,hidden_size=8)
    assert report["input_heading_not_actual_turn_or_stumble_prediction"]
    selection=turn_feature_selection(schema,7926)
    x=torch.zeros((1,7926),dtype=torch.float32)
    values=dict(sample_present=1.,held_keys_observed=1.,held_w=1.,held_space=1.,
                velocity_valid=1.,self_speed_over_15=.8)
    for name,index in zip(selection["names"],selection["indices"]):
        x[0,index]=values.get(name,0.)
    features=model.policy.mlp_extractor.turn_features(x)[0]
    named=dict(zip(selection["derived_names"],features.tolist()))
    assert named["current_held_direction_observed"] == 1.
    assert named["current_held_direction_present"] == 1.
    assert named["candidate_none_direction_present"] == 0.
    assert named["candidate_back_left_input_heading_cos"] == pytest.approx(-(2 ** -.5))
    assert named["candidate_forward_left_input_heading_cos"] == pytest.approx(2 ** -.5)
    assert named["candidate_back_left_input_heading_at_or_over_135deg"] == 1.
    assert named["candidate_left_input_heading_at_or_over_135deg"] == 0.
    assert named["candidate_back_left_sprint_input_heading_speed_weighted"] == pytest.approx(.8)
    assert selection["source"]["input_heading_delta_is_not_character_turn_angle"]
    assert selection["source"]["hard_mask_or_forced_path"] is False


def test_turn_feature_direction_vectors_match_live_wasd_order(model,schema):
    migrate_defense_semantic_policy(model,observation_schema=schema)
    migrate_defense_turn_policy(model,observation_schema=schema,hidden_size=8)
    selection=turn_feature_selection(schema,7926)
    indices=dict(zip(selection["names"],selection["indices"]))
    # Must match input_runtime.DIRECTIONS: (), W, A, S, D, WA, SA, SD, DW.
    held=((), ("held_w",), ("held_a",), ("held_s",), ("held_d",),
          ("held_w","held_a"), ("held_s","held_a"), ("held_s","held_d"),
          ("held_d","held_w"))
    for name,keys in zip(selection["direction_order"][1:],held[1:]):
        x=torch.zeros((1,7926),dtype=torch.float32)
        x[0,indices["sample_present"]]=1.
        x[0,indices["held_keys_observed"]]=1.
        for key in keys:
            x[0,indices[key]]=1.
        values=model.policy.mlp_extractor.turn_features(x)[0]
        named=dict(zip(selection["derived_names"],values.tolist()))
        assert named[f"candidate_{name}_input_heading_cos"] == pytest.approx(1.)
    # Forward to forward-left is 45°, forward to back-left is 135°.
    x=torch.zeros((1,7926),dtype=torch.float32)
    x[0,indices["sample_present"]]=x[0,indices["held_keys_observed"]]=x[0,indices["held_w"]]=1.
    named=dict(zip(selection["derived_names"],model.policy.mlp_extractor.turn_features(x)[0].tolist()))
    assert named["candidate_forward_left_input_heading_cos"] == pytest.approx(2 ** -.5)
    assert named["candidate_back_left_input_heading_cos"] == pytest.approx(-(2 ** -.5))
    assert named["candidate_forward_left_input_heading_at_or_over_135deg"] == 0.
    assert named["candidate_back_left_input_heading_at_or_over_135deg"] == 1.


def test_turn_lookup_table_matches_reference_for_all_binary_controls_and_speeds(model,schema):
    migrate_defense_semantic_policy(model,observation_schema=schema)
    migrate_defense_turn_policy(model,observation_schema=schema,hidden_size=8)
    selection=turn_feature_selection(schema,7926)
    x=torch.zeros((256*3,7926),dtype=torch.float32)
    speeds=(0.,.5,1.)
    for code in range(256):
        for speed_index,speed in enumerate(speeds):
            row=code*len(speeds)+speed_index
            for bit,index in enumerate(selection["indices"][:8]):
                x[row,index]=float((code >> bit) & 1)
            x[row,selection["indices"][8]]=speed
    extractor=model.policy.mlp_extractor
    reference=extractor._turn_features_reference(x)
    fast=extractor.turn_features(x)
    torch.testing.assert_close(fast,reference,rtol=0,atol=3e-7)


def test_turn_migration_preserves_semantic_checkpoint_and_roundtrips(model,schema,tmp_path):
    migrate_defense_semantic_policy(model,observation_schema=schema,hidden_size=16)
    x=observations(); before=outputs(model,x)
    parameters=dict(model.policy.named_parameters())
    hashes,states=parameter_hashes(model),optimizer_state_hashes(model)
    optimizer=model.policy.optimizer
    model.rollout_buffer.full=True; model.rollout_buffer.pos=8
    report=migrate_defense_turn_policy(model,observation_schema=schema,hidden_size=8)
    assert type(model.policy) is DefenseSemanticTurnMaskablePolicy
    assert model.policy.optimizer is optimizer
    current=dict(model.policy.named_parameters())
    assert all(current[name] is parameter for name,parameter in parameters.items())
    assert all(parameter_hashes(model)[name] == digest for name,digest in hashes.items())
    assert optimizer_state_hashes(model)["state"] == states["state"]
    assert all(current[name] not in optimizer.state for name in report["new_parameter_names"])
    assert model.rollout_buffer.pos == 0 and not model.rollout_buffer.full and model._last_obs is None
    for old,new in zip(before,outputs(model,x)):
        torch.testing.assert_close(old,new,rtol=0,atol=0)
    model.save(tmp_path/"turn")
    restored=MaskablePPO.load(tmp_path/"turn",device="cpu",env=None)
    assert type(restored.policy) is DefenseSemanticTurnMaskablePolicy
    assert restored.defense_turn_migration_manifest == report
    assert parameter_hashes(restored) == parameter_hashes(model)
    assert optimizer_state_hashes(restored) == optimizer_state_hashes(model)
    # These deterministic schema-derived constants are rebuilt by the policy
    # constructor, so old state_dicts never need their newly introduced keys.
    assert "mlp_extractor.turn_feature_table" not in restored.policy.state_dict()
    # The first two buffers predate lookup optimization and remain persistent
    # so exception candidates saved before this change load without loss.
    assert "mlp_extractor.turn_indices" in restored.policy.state_dict()
    torch.testing.assert_close(restored.policy.mlp_extractor.turn_feature_table,
                               model.policy.mlp_extractor.turn_feature_table,rtol=0,atol=0)
    torch.testing.assert_close(restored.policy.mlp_extractor.turn_bit_weights,
                               model.policy.mlp_extractor.turn_bit_weights,rtol=0,atol=0)
    for old,new in zip(outputs(model,x),outputs(restored,x)):
        torch.testing.assert_close(old,new,rtol=0,atol=0)
