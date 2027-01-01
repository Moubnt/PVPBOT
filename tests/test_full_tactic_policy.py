from copy import deepcopy
import itertools
import pickle

import gymnasium as gym
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from pvpbot2.animation_categories import animation_category_observation_space
from pvpbot2.animation_category_policy import AnimationCategoryMaskablePolicy
from pvpbot2.checkpoint import capture_rng_state
from pvpbot2.full_tactic_policy import (
    ACTION_DIMS, FullTacticMaskablePolicy, append_full_tactic_observation,
    make_full_tactic_schema, migrate_full_tactic_policy, validate_full_tactic_schema,
    source_action_semantics_from_manifest,
)
from pvpbot2.frozen_inference import frozen_rollout_policy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from test_sprint_attack_distribution import _schema

ENABLED_HEAVY_SOURCE = {'schema': 'pvpbot2_legacy_slot3_semantics_v1',
    'slot3_semantic': 'heavy_tap', 'slot3_enabled': True, 'evidence': 'synthetic verified Heavy fixture'}


@pytest.fixture(autouse=True)
def single_cpu_thread(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def source(tmp_path):
    schema = _schema()
    class Env(gym.Env):
        observation_space = animation_category_observation_space(
            gym.spaces.Box(-1, 1, (7930,), dtype=np.float32), schema)
        action_space = gym.spaces.MultiDiscrete([9, 3, 4])
    model = MaskablePPO(AnimationCategoryMaskablePolicy, Env(), device="cpu", n_steps=8, batch_size=8,
        policy_kwargs={"net_arch": {"pi": [8, 8], "vf": [8, 8]}, "animation_category_schema": schema,
                       "defense_semantic_schema": schema["prefix_schema"],
                       "defense_turn_schema": schema["prefix_schema"]})
    # Synthetic optimizer state, without collecting a rollout or training PPO.
    sum(p.square().sum() for p in model.policy.parameters()).backward()
    model.policy.optimizer.step()
    model.policy.optimizer.zero_grad()
    model.save(tmp_path / "source")
    return MaskablePPO.load(tmp_path / "source", device="cpu", env=None)


def extended_schema(source):
    return make_full_tactic_schema(source.policy.animation_category_schema,
        ["self_w_held_100ms", "self_heavy_held", "self_guard_observed", "buff_valid"])


def test_migration_preserves_prefix_parameters_adam_rng_logp_value_and_checkpoint(source, tmp_path):
    schema = extended_schema(source)
    oldobs = torch.zeros(3, 8433)
    masks = np.ones((3, 16), bool)
    actions = torch.tensor([[0, 0, 0], [1, 1, 2], [3, 2, 3]])
    with torch.no_grad():
        oldvalues, oldlogp, oldentropy = source.policy.evaluate_actions(oldobs, actions, action_masks=masks)
    oldparams = dict(source.policy.named_parameters())
    hashes, optimizer = parameter_hashes(source), optimizer_state_hashes(source)
    native_optimizer = source.policy.optimizer
    source.rollout_buffer.pos, source.rollout_buffer.full = 8, True
    source._last_obs = np.zeros((1, 8433), np.float32)
    rng = capture_rng_state()
    manifest = migrate_full_tactic_policy(source, observation_schema=schema, source_action_semantics=ENABLED_HEAVY_SOURCE)
    afterrng = capture_rng_state()
    assert rng["python"] == afterrng["python"]
    assert pickle.dumps(rng["numpy"]) == pickle.dumps(afterrng["numpy"])
    assert torch.equal(rng["torch_cpu"], afterrng["torch_cpu"])
    assert source.policy.optimizer is native_optimizer
    newparams = dict(source.policy.named_parameters())
    assert all(newparams[name] is p for name, p in oldparams.items())
    assert all(parameter_hashes(source)[name] == value for name, value in hashes.items())
    assert optimizer_state_hashes(source)["state"] == optimizer["state"]
    assert all(newparams[name] not in source.policy.optimizer.state for name in manifest["new_parameter_names"])
    assert source.rollout_buffer.pos == 0 and not source.rollout_buffer.full
    assert source._last_obs is None and tuple(source.action_space.nvec) == ACTION_DIMS
    obs = torch.cat((oldobs, torch.tensor([[0., 1, 0, 1], [1., 1, 1, 1], [0., 0, 1, 0]])), dim=1)
    newmasks = np.concatenate((masks, np.zeros((3, 11), bool)), axis=1)
    with torch.no_grad():
        values, logp, entropy = source.policy.evaluate_actions(obs, actions, action_masks=newmasks)
    torch.testing.assert_close(values, oldvalues, rtol=0, atol=0)
    torch.testing.assert_close(logp, oldlogp, rtol=0, atol=0)
    torch.testing.assert_close(entropy, oldentropy, rtol=0, atol=0)
    source.save(tmp_path / "full")
    loaded = MaskablePPO.load(tmp_path / "full", device="cpu", env=None)
    assert type(loaded.policy) is FullTacticMaskablePolicy
    assert parameter_hashes(loaded) == parameter_hashes(source)
    assert optimizer_state_hashes(loaded) == optimizer_state_hashes(source)
    assert loaded.full_tactic_migration_manifest == manifest
    frozen, _ = frozen_rollout_policy(loaded, device="cpu")
    with torch.no_grad():
        for policy in (loaded.policy, frozen):
            actual = policy.evaluate_actions(obs, actions, action_masks=newmasks)
            for expected, received in zip((values, logp, entropy), actual):
                torch.testing.assert_close(expected, received, rtol=0, atol=0)


def test_new_actions_have_one_percent_none_prior_and_residual_is_trainable(source):
    migrate_full_tactic_policy(source, observation_schema=extended_schema(source), source_action_semantics=ENABLED_HEAVY_SOURCE)
    obs = torch.zeros(2, 8437)
    obs[1, -3:] = 1.
    dist = source.policy.get_distribution(obs, action_masks=np.ones((2, 27), bool))
    probs = dist.distributions[2].probs
    torch.testing.assert_close(probs[:, 4:] / probs[:, :1], torch.full((2, 11), .01), rtol=1e-6, atol=1e-8)
    extractor = source.policy.mlp_extractor
    assert torch.equal(source.policy.predict_values(obs)[0], source.policy.predict_values(obs)[1])
    with torch.no_grad():
        for branch in (extractor.full_tactic_policy, extractor.full_tactic_value):
            branch[-1].weight.fill_(.1)
    assert not torch.equal(source.policy.predict_values(obs)[0], source.policy.predict_values(obs)[1])
    loss = source.policy.evaluate_actions(obs, torch.tensor([[0, 0, 10], [1, 2, 5]]),
                                          action_masks=np.ones((2, 27), bool))[1].sum()
    loss.backward()
    assert source.policy.action_net.weight_extra.grad is not None
    assert extractor.full_tactic_policy[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize('semantic,enabled', [('disabled',False),('wait_light',True),('heavy_tap',False)])
def test_nonheavy_slot3_is_new_action_only_row15_and_moments_reset(source,tmp_path,semantic,enabled):
    with torch.no_grad():
        source.policy.action_net.bias[15] = 10.
        source.policy.optimizer.state[source.policy.action_net.bias]['exp_avg'][15] = 3.
        source.policy.optimizer.state[source.policy.action_net.bias]['exp_avg_sq'][15] = 7.
    schema = extended_schema(source)
    oldobs = torch.zeros(3,8433)
    oldobs[:,0] = torch.tensor([0.,.5,1.])
    oldmask = np.ones((3,16),bool); oldmask[:,15] = False
    actions = torch.tensor([[0,0,0],[1,0,2],[2,1,1]])
    params = dict(source.policy.named_parameters())
    before = {n:p.detach().clone() for n,p in params.items()}
    adam = {n:deepcopy(source.policy.optimizer.state.get(p,{})) for n,p in params.items()}
    with torch.no_grad():
        logits = source.policy.action_net(source.policy.mlp_extractor.forward_actor(source.policy.extract_features(oldobs)))
        values, logp, entropy = source.policy.evaluate_actions(oldobs,actions,action_masks=oldmask)
    contract = {**ENABLED_HEAVY_SOURCE,'slot3_semantic':semantic,'slot3_enabled':enabled}
    manifest = migrate_full_tactic_policy(source,observation_schema=schema,source_action_semantics=contract)
    assert manifest['legacy_slot3_reinitialized_as_new_Heavy']
    assert manifest['preserved_legacy_tactic_slots']==[0,1,2]
    assert not manifest['existing_parameters_and_adam_preserved']
    assert manifest['preservation_exception']['Adam_shared_step_preserved']
    fullobs = torch.cat((oldobs,torch.zeros(3,4)),dim=1)
    newmask = np.concatenate((oldmask,np.zeros((3,11),bool)),axis=1)
    with torch.no_grad():
        actual_logits=source.policy.action_net(source.policy.mlp_extractor.forward_actor(source.policy.extract_features(fullobs)))
        actual=source.policy.evaluate_actions(fullobs,actions,action_masks=newmask)
        probs=source.policy.get_distribution(fullobs,action_masks=np.ones((3,27),bool)).distributions[2].probs
    torch.testing.assert_close(actual_logits[:,:15],logits[:,:15],rtol=0,atol=0)
    torch.testing.assert_close(torch.softmax(actual_logits[:,12:15],dim=-1),
                               torch.softmax(logits[:,12:15],dim=-1),rtol=0,atol=0)
    torch.testing.assert_close(actual[0],values,rtol=0,atol=0)
    # Categorical normalizes all raw logits before applying its mask. Replacing
    # the masked large old logit changes only floating-point cancellation here.
    for received,expected in zip(actual[1:],(logp,entropy)):
        torch.testing.assert_close(received,expected,rtol=0,atol=2e-6)
    torch.testing.assert_close(probs[:,3:]/probs[:,:1],torch.full((3,12),.01),rtol=1e-6,atol=1e-8)
    for name,prior in before.items():
        current=dict(source.policy.named_parameters())[name]
        if name in ('action_net.weight','action_net.bias'):
            torch.testing.assert_close(current[:15],prior[:15],rtol=0,atol=0)
        else:torch.testing.assert_close(current,prior,rtol=0,atol=0)
        for key,prior_state in adam[name].items():
            expected=prior_state.clone() if torch.is_tensor(prior_state) else prior_state
            if name in ('action_net.weight','action_net.bias') and key!='step':expected[15].zero_()
            current_state=source.policy.optimizer.state[current][key]
            if torch.is_tensor(expected):torch.testing.assert_close(current_state,expected,rtol=0,atol=0)
            else:assert current_state==expected
    source.save(tmp_path/'new_semantics')
    restored=MaskablePPO.load(tmp_path/'new_semantics',device='cpu',env=None)
    assert parameter_hashes(restored)==parameter_hashes(source)
    assert optimizer_state_hashes(restored)==optimizer_state_hashes(source)


def test_unknown_slot3_contract_fails_before_parameter_mutation(source):
    before,adam=parameter_hashes(source),optimizer_state_hashes(source)
    for contract in (None,{}, {**ENABLED_HEAVY_SOURCE,'slot3_semantic':'unknown'},
                     {**ENABLED_HEAVY_SOURCE,'slot3_semantic':'disabled'}):
        with pytest.raises(ValueError,match='slot3 action semantics'):
            migrate_full_tactic_policy(source,observation_schema=extended_schema(source),source_action_semantics=contract)
        assert parameter_hashes(source)==before and optimizer_state_hashes(source)==adam
        assert tuple(source.action_space.nvec)==(9,3,4)


def test_source_manifest_uses_actual_tactic_semantics_and_rejects_conflict():
    actual={'D_execution':{'tactics':['none','roll','light']},
            'light_wait_choice':{'mode':'none','slot3_open':False}}
    contract=source_action_semantics_from_manifest({'actual_live_configuration':actual})
    assert contract['slot3_semantic']=='disabled' and not contract['slot3_enabled']
    actual['D_execution']['tactics'].append('wait_light');actual['light_wait_choice']['slot3_open']=True
    assert source_action_semantics_from_manifest({'actual_live_configuration':actual})['slot3_semantic']=='wait_light'
    with pytest.raises(ValueError,match='conflict'):
        source_action_semantics_from_manifest({'actual_live_configuration':actual,'source_action_semantics':ENABLED_HEAVY_SOURCE})
    with pytest.raises(ValueError,match='explicit source evidence'):
        source_action_semantics_from_manifest({})


def test_new_joint_gate_entropy_mode_and_gradients_match_enumeration():
    torch.manual_seed(188)
    logits = torch.randn(4, 27, requires_grad=True)
    dist = SprintAttackDistribution(ACTION_DIMS).proba_distribution(logits).set_context(
        running=[True, True, False, False], locomotion=[True]*4, sprint_held=[True, False, True, False],
        standing_neutral=[False, False, True, False], w_held_100ms=[False, True, False, False])
    probs = []
    for action in itertools.product(range(9), range(3), range(15)):
        probability = dist.log_prob(torch.tensor([action]*4)).exp()
        probs.append(probability)
        if action[2] in (2, 3, 4):
            assert probability[0] == 0  # W not settled, even if newly sampled W.
            if action[0] != 1:
                assert probability[1] == 0
            if action[0] == 0:
                assert probability[2] > 0  # exact standing/None/Space exception.
        if action[2] in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
            assert (probability > 0).all()  # no direction restriction on release/skill/etc.
    joint = torch.stack(probs, dim=1)
    torch.testing.assert_close(joint.sum(dim=1), torch.ones(4))
    exact = -(joint * joint.clamp_min(1e-30).log()).sum(dim=1)
    torch.testing.assert_close(dist.entropy(), exact)
    grad = torch.autograd.grad(dist.entropy().sum(), logits, retain_graph=True)[0]
    exactgrad = torch.autograd.grad(exact.sum(), logits)[0]
    torch.testing.assert_close(grad, exactgrad, atol=5e-7, rtol=2e-5)
    best = joint.argmax(dim=1)
    assert torch.equal(dist.mode()[:, 0] * 45 + dist.mode()[:, 1] * 15 + dist.mode()[:, 2], best)
    for _ in range(20):
        actions = dist.sample()
        assert actions[0, 2].item() not in (2, 3, 4)


def test_schema_transport_rejects_unknown_fields_nonfinite_and_invalid_w_flag(source):
    schema = extended_schema(source)
    prefix = np.zeros(8433, np.float32)
    features = dict.fromkeys(schema["appended_names"], 0.)
    result = append_full_tactic_observation(prefix, features, schema)
    assert np.array_equal(result[:8433], prefix) and result.dtype == np.float32
    for changes in ({"unknown": 0}, {"self_w_held_100ms": .1}, {"buff_valid": float("nan")}, {"buff_valid": 2}):
        with pytest.raises(ValueError):
            append_full_tactic_observation(prefix, {**features, **changes}, schema)
    corrupt = deepcopy(schema)
    corrupt["appended_names"][-1] = "changed_semantics"
    with pytest.raises(ValueError):
        validate_full_tactic_schema(corrupt)
    assert source.action_space.nvec.tolist() == [9, 3, 4]


def test_migration_rejects_wrong_prefix_or_pending_update_before_mutation(source):
    schema = extended_schema(source)
    before = parameter_hashes(source)
    source._batch_ready = True
    with pytest.raises(ValueError, match="pending"):
        migrate_full_tactic_policy(source, observation_schema=schema)
    assert parameter_hashes(source) == before


@pytest.mark.parametrize("duration,ready", [(None, False), (.0, False), (.05, False), (.099, False), (.1, True), (.15, True)])
def test_actual_w_hold_gate_requires_full_100ms_and_exclusive_observed_w(duration, ready):
    from test_sprint_attack_gate import row
    from pvpbot2.sprint_attack_gate import capture_full_tactic_sprint_attack_gate, conditional_sprint_attack_blocked
    proof = capture_full_tactic_sprint_attack_gate(row(), now=10.01, held_keys=("w", "space"),
                                                  w_held_duration_s=duration)
    assert proof["w_held_100ms"] is ready
    for sprint in range(3):
        assert conditional_sprint_attack_blocked(proof, 1, sprint) is not ready
        assert conditional_sprint_attack_blocked(proof, 5, sprint)
    for held in (("w", "a", "space"), ("space",), ("s",)):
        unsafe = capture_full_tactic_sprint_attack_gate(row(), now=10.01, held_keys=held,
                                                       w_held_duration_s=.5)
        assert not unsafe["w_held_100ms"]


def test_extended_maintenance_and_observed_neutral_standing_exception():
    from test_sprint_attack_gate import row
    from pvpbot2.sprint_attack_gate import capture_full_tactic_sprint_attack_gate, conditional_sprint_attack_blocked
    neutral = capture_full_tactic_sprint_attack_gate(row(10000000), now=10.01, held_keys=("space",),
                                                    w_held_duration_s=0.)
    assert not conditional_sprint_attack_blocked(neutral, 0, 1)
    assert conditional_sprint_attack_blocked(neutral, 1, 1)
    dist = SprintAttackDistribution(ACTION_DIMS).proba_distribution(torch.zeros(1, 27)).set_running([True])
    mask = np.zeros((1, 27), bool)
    mask[:, [0, 9, 12]] = True
    dist.apply_masking(mask)
    assert dist.sample().tolist() == [[0, 0, 0]]
    assert dist.log_prob(torch.zeros(1, 3)).item() == dist.entropy().item() == 0


def test_reviewed_guard_walk_opens_standing_light_without_erasing_actual_running(source):
    from test_sprint_attack_distribution import _observation
    from pvpbot2.sprint_attack_distribution import sprint_attack_observation_layout
    prefix_schema = source.policy.animation_category_schema
    schema = make_full_tactic_schema(prefix_schema, ["self_w_held_100ms", "self_guard_reset_attack_ready"])
    layout = sprint_attack_observation_layout(prefix_schema)
    migrate_full_tactic_policy(source, observation_schema=schema, source_action_semantics=ENABLED_HEAVY_SOURCE)
    prefix = _observation(layout, token=4, sprint=True, running=False)  # reviewed 10020110 walk
    prefix[:, layout["indices"]["held_w"]] = 1.
    obs = torch.cat((prefix, torch.tensor([[0., 1.]])), dim=1)
    dist = source.policy.get_distribution(obs, action_masks=np.ones((1, 27), bool))
    assert not dist.running.item() and not dist.locomotion.item()
    assert dist.log_prob(torch.tensor([[0, 0, 2]])).exp().item() > 0
    obs[:, -1] = 0.
    dist = source.policy.get_distribution(obs, action_masks=np.ones((1, 27), bool))
    assert dist.locomotion.item()
    assert dist.log_prob(torch.tensor([[0, 0, 2]])).exp().item() == 0
    # Guard readiness cannot contradict a real 10020210 running body.
    obs[:, layout["indices"]["category_token"]] = 5.
    obs[:, layout["indices"]["running_flag"]] = 1.
    obs[:, -1] = 1.
    dist = source.policy.get_distribution(obs, action_masks=np.ones((1, 27), bool))
    assert dist.running.item()
    for direction in (0, 1):
        assert dist.log_prob(torch.tensor([[direction, 0, 2]])).exp().item() == 0
    for tactic in (5, 6, 8, 11):
        assert dist.log_prob(torch.tensor([[0, 0, tactic]])).exp().item() > 0
    obs[:, -2] = 1.
    dist = source.policy.get_distribution(obs, action_masks=np.ones((1, 27), bool))
    assert dist.log_prob(torch.tensor([[1, 0, 2]])).exp().item() > 0
    assert dist.log_prob(torch.tensor([[0, 0, 2]])).exp().item() == 0


def test_guard_ready_is_optional_and_only_new_full_mode_can_use_it():
    from test_sprint_attack_gate import row
    from pvpbot2.sprint_attack_gate import (capture_sprint_attack_gate, capture_full_tactic_sprint_attack_gate,
                                          conditional_sprint_attack_blocked)
    old = capture_sprint_attack_gate(row(10020110), now=10.01, held_keys=("w", "space"))
    old["guard_reset_attack_ready"] = True  # Not part of the legacy proof contract.
    assert conditional_sprint_attack_blocked(old, 0, 0)
    for guard_ready, blocked in ((False, True), (True, False)):
        proof = capture_full_tactic_sprint_attack_gate(row(10020110), now=10.01,
            held_keys=("w", "space"), w_held_duration_s=.05, guard_reset_attack_ready=guard_ready)
        assert proof["attackblocked"] is blocked
        for sprint in range(3):
            assert conditional_sprint_attack_blocked(proof, 0, sprint) is blocked
    running = capture_full_tactic_sprint_attack_gate(row(10020210), now=10.01,
        held_keys=("w", "space"), w_held_duration_s=.05, guard_reset_attack_ready=True)
    assert running["attackblocked"] and conditional_sprint_attack_blocked(running, 1, 0)
    assert conditional_sprint_attack_blocked(running, 0, 0)
    stale = capture_full_tactic_sprint_attack_gate(row(10020110, at=9.), now=10.01,
        held_keys=("w", "space"), w_held_duration_s=.05, guard_reset_attack_ready=True)
    assert not stale["guard_reset_attack_ready"]
    with pytest.raises(ValueError, match="observed boolean"):
        capture_full_tactic_sprint_attack_gate(row(10020110), now=10.01, held_keys=("w", "space"),
                                              w_held_duration_s=.05, guard_reset_attack_ready=1.)
