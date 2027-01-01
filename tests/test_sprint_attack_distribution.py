import itertools

import pytest
import torch
from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution

from pvpbot2.sprint_attack_distribution import (
    SprintAttackDistribution, SprintAttackPolicyMixin, sprint_attack_observation_layout,
    sprint_attack_context_from_observation,
)


def test_joint_probability_entropy_and_gradients_match_enumeration():
    torch.manual_seed(13)
    size = 8
    logits = torch.randn(size, 16, requires_grad=True)
    # Actual running released, walking no hold, walking held, recovery held,
    # and locomotion with actual running. These contexts differ in s dependence.
    dist = SprintAttackDistribution().proba_distribution(logits).set_context(
        running=[True, False, False, False, True, False, False, True],
        locomotion=[True, True, True, False, True, True, True, True],
        sprint_held=[False, False, True, True, True, True, False, True],
        standing_neutral=[False, False, False, False, False, True, True, True])
    masks = torch.ones(size, 16, dtype=torch.bool)
    masks[0, 2] = False
    masks[1, 11] = False
    dist.apply_masking(masks)
    probabilities = []
    for action in itertools.product(range(9), range(3), range(4)):
        probability = dist.log_prob(torch.tensor([action] * size)).exp()
        probabilities.append(probability)
        if action[0] != 1 and action[2] in (2, 3):
            assert probability[0] == probability[2] == probability[4] == 0
            assert probability[7] == 0  # actual running wins over a contradictory neutral flag
            if action[1] == 1:
                assert probability[1] == 0
            if action[0] == 0:
                assert probability[5] > 0 and probability[6] > 0
            else:
                assert probability[5] == 0
                if action[1] == 1:
                    assert probability[6] == 0
    joint = torch.stack(probabilities, dim=1)
    assert torch.allclose(joint.sum(dim=1), torch.ones(size), atol=1e-6)
    exact_entropy = -(joint * joint.clamp_min(1e-30).log()).sum(dim=1)
    assert torch.allclose(dist.entropy(), exact_entropy, atol=2e-6)
    native_grad = torch.autograd.grad(dist.entropy().sum(), logits, retain_graph=True)[0]
    exact_grad = torch.autograd.grad(exact_entropy.sum(), logits)[0]
    assert torch.allclose(native_grad, exact_grad, atol=1e-6)
    best = joint.argmax(dim=1)
    mode = dist.mode()
    assert torch.equal(mode[:, 0] * 12 + mode[:, 1] * 4 + mode[:, 2], best)


def test_walking_preserves_native_distribution_and_running_never_samples_bad_attack():
    torch.manual_seed(17)
    logits = torch.randn(1024, 16)
    masks = torch.ones(1024, 16, dtype=torch.bool)
    masks[:, 15] = False
    old = MaskableMultiCategoricalDistribution([9, 3, 4]).proba_distribution(logits)
    old.apply_masking(masks)
    new = SprintAttackDistribution().proba_distribution(logits)
    new.apply_masking(masks)
    actions = old.sample()
    assert torch.equal(old.log_prob(actions), new.log_prob(actions))
    assert torch.equal(old.entropy(), new.entropy())
    assert torch.equal(old.mode(), new.mode())
    new.set_running(torch.ones(1024, dtype=torch.bool))
    for _ in range(8):
        actions = new.sample()
        attacking = actions[:, 2] >= 2
        safe = actions[:, 0] == 1
        assert torch.all(~attacking | safe)
        assert torch.isfinite(new.log_prob(actions)).all()


def test_only_none_masks_remain_valid_during_maintenance():
    dist = SprintAttackDistribution().proba_distribution(torch.zeros(1, 16)).set_running([True])
    masks = torch.zeros(1, 16, dtype=torch.bool)
    masks[:, [0, 9, 12]] = True
    dist.apply_masking(masks)
    assert torch.equal(dist.sample(), torch.zeros(1, 3, dtype=torch.long))
    assert dist.log_prob(torch.zeros(1, 3)).item() == 0
    assert dist.entropy().item() == 0


def test_locomotion_same_step_Hold_conditions_tactic_sampling_and_probability():
    torch.manual_seed(12)
    size = 2000
    distribution = SprintAttackDistribution().proba_distribution(torch.zeros(size, 16)).set_context(
        running=[False] * size, locomotion=[True] * size, sprint_held=[False] * size)
    actions = distribution.sample()
    forbidden = (actions[:, 0] != 1) & (actions[:, 1] == 1) & (actions[:, 2] >= 2)
    assert not forbidden.any()
    walking_attack = (actions[:, 0] != 1) & (actions[:, 1] != 1) & (actions[:, 2] >= 2)
    assert walking_attack.any()
    assert ((actions[:, 0] != 1) & (actions[:, 1] == 1) & (actions[:, 2] == 1)).any()  # Roll retained
    assert ((actions[:, 0] != 1) & (actions[:, 1] == 1) & (actions[:, 2] == 0)).any()  # None retained
    probabilities = distribution.log_prob(actions).exp()
    expected = torch.where((actions[:, 0] != 1) & (actions[:, 1] == 1), 1 / 54, 1 / 108)
    torch.testing.assert_close(probabilities, expected)


def test_mode_can_choose_nonargmax_sprint_due_to_conditional_tactic_distribution():
    logits = torch.zeros(1, 16)
    logits[0, 9:12] = torch.tensor([.31, .5, .19]).log()
    logits[0, 12:16] = torch.tensor([.05, .05, .899, .001]).log()
    dist = SprintAttackDistribution().proba_distribution(logits).set_context(
        running=[False], locomotion=[True], sprint_held=[False])
    mask = torch.ones(1, 16, dtype=torch.bool)
    mask[0, :9] = False
    mask[0, 5] = True  # WA direction remains available; attacks only on non-Hold choices
    dist.apply_masking(mask)
    assert dist.distributions[1].probs.argmax().item() == 1
    assert dist.mode().tolist() == [[5, 0, 2]]


def _schema():
    from pvpbot2.animation_categories import AnimationVocabulary, make_animation_category_schema
    from pvpbot2.defense_semantic_policy import ROLL_FAMILY_SOURCE
    from pvpbot2.observation_runtime import ObservationRuntime
    class Frames:
        manifest = {"catalog": {"sha256": ROLL_FAMILY_SOURCE["catalog_sha256"]}}
        def describe(self, *_):
            return {}
    runtime = ObservationRuntime(Frames())
    runtime.build([{}, {}], now=1.)
    schema = runtime.schema_manifest()
    for dimension in (7918, 7922, 7926):
        schema = {"prefix_schema": schema, "prefix_dimension": dimension, "flat_shape": [dimension + 4],
                  "appended_names": [f"observable_{dimension}_{i}" for i in range(4)]}
    return make_animation_category_schema(schema,
        AnimationVocabulary((10000000, 10020110, 10020210, 27032000), {}))


def _observation(layout, *, token=4, sprint=True, running=False):
    obs = torch.zeros(1, layout["dimension"])
    for name in ("sample_present", "self_valid", "category_present", "category_valid", "held_keys_observed",
                 "control_state_observed", "control_available"):
        obs[:, layout["indices"][name]] = 1.
    obs[:, layout["indices"]["self_age_over_1"]] = .001
    obs[:, layout["indices"]["category_token"]] = token
    obs[:, layout["indices"]["held_space"]] = float(sprint)
    obs[:, layout["indices"]["running_flag"]] = float(running)
    return obs


def test_saved_context_uses_current_valid_identity_not_ordinal_size_or_old_history():
    layout = sprint_attack_observation_layout(_schema())
    assert layout["actual_running_flag_semantics_unchanged"]
    context = sprint_attack_context_from_observation(_observation(layout), layout)
    assert context["locomotion"].item() and context["sprint_held"].item() and not context["running"].item()
    for token in (0, 1, 2, 4.1, 10020110., 6):  # padding/unknown/invalid/nonindex/raw-ID/attack ID token
        context = sprint_attack_context_from_observation(_observation(layout, token=token), layout)
        assert not context["locomotion"].item()
    for name, value in (("category_present", 0), ("category_valid", 0), ("category_age", .05),
                        ("self_age_over_1", .08), ("self_age_over_1", -.001),
                        ("held_keys_observed", 0), ("control_available", 0), ("maintenance_active", 1)):
        obs = _observation(layout)
        obs[:, layout["indices"][name]] = value
        assert not sprint_attack_context_from_observation(obs, layout)["locomotion"].item()


def test_actual_run_flag_survives_release_and_same_step_action_does_not_mutate_observation():
    layout = sprint_attack_observation_layout(_schema())
    obs = _observation(layout, token=5, sprint=False, running=True)
    context = sprint_attack_context_from_observation(obs, layout)
    dist = SprintAttackDistribution().proba_distribution(torch.zeros(1, 16)).set_context(**context)
    assert dist.log_prob(torch.tensor([[5, 2, 2]])).exp().item() == 0
    assert dist.log_prob(torch.tensor([[1, 2, 2]])).exp().item() > 0


@pytest.mark.parametrize("sprint_held", (False, True))
def test_exact_standing_neutral_exception_preserves_base_for_None_only(sprint_held):
    layout = sprint_attack_observation_layout(_schema())
    obs = _observation(layout, token=3, sprint=sprint_held)  # exact 10000000 identity
    context = sprint_attack_context_from_observation(obs, layout)
    assert context["standing_neutral"].item()
    logits = torch.tensor([[.1 * i for i in range(16)]])
    dist = SprintAttackDistribution().proba_distribution(logits).set_context(**context)
    native = MaskableMultiCategoricalDistribution([9, 3, 4]).proba_distribution(logits)
    for sprint in range(3):
        for tactic in (2, 3):
            action = torch.tensor([[0, sprint, tactic]])
            torch.testing.assert_close(dist.log_prob(action), native.log_prob(action), rtol=0, atol=0)
            for direction in (5, 8):
                action = torch.tensor([[direction, sprint, tactic]])
                if sprint_held or sprint == 1:
                    assert dist.log_prob(action).exp().item() == 0
    mask = torch.ones(1, 16, dtype=torch.bool)
    mask[:, 14:16] = False
    dist.apply_masking(mask)
    assert dist.log_prob(torch.tensor([[0, 1, 2]])).exp().item() == 0  # never reopen the base mask


def test_standing_neutral_requires_all_observed_WASD_zero_and_reliable_exact_current_identity():
    layout = sprint_attack_observation_layout(_schema())
    for name, value in (("held_w", 1), ("held_a", 1), ("held_s", 1), ("held_d", 1),
                        ("held_w", float("nan")), ("held_a", .2), ("held_keys_observed", 0),
                        ("category_valid", 0), ("category_age", .05), ("running_flag", 1)):
        obs = _observation(layout, token=3)
        obs[:, layout["indices"][name]] = value
        assert not sprint_attack_context_from_observation(obs, layout)["standing_neutral"].item()
    for token in (0, 1, 2, 4, 5, 6, 10000000):
        assert not sprint_attack_context_from_observation(_observation(layout, token=token), layout)["standing_neutral"].item()


def test_standing_neutral_sampling_and_mode_allow_ordinary_R1_without_relabel():
    torch.manual_seed(46)
    size = 1024
    logits = torch.zeros(size, 16)
    logits[:, 0] = 3
    logits[:, 14] = 5
    dist = SprintAttackDistribution().proba_distribution(logits).set_context(
        running=[False] * size, locomotion=[True] * size, sprint_held=[True] * size,
        standing_neutral=[True] * size)
    actions = dist.sample()
    assert ((actions[:, 0] == 0) & (actions[:, 2] == 2)).any()
    assert not ((actions[:, 0] > 1) & (actions[:, 2] >= 2)).any()
    assert (dist.mode()[:, 0] == 0).all() and (dist.mode()[:, 2] == 2).all()


def test_missing_schema_is_an_explicit_failure_not_silent_walking_fallback():
    policy = SprintAttackPolicyMixin()
    with pytest.raises(ValueError, match="explicit saved"):
        policy._set_sprint_attack_context(torch.zeros(1, 8433))
    with pytest.raises(ValueError):
        sprint_attack_observation_layout({})


def test_native_checkpoint_and_frozen_cpu_copy_preserve_new_joint_rule(tmp_path):
    import gymnasium as gym
    import numpy as np
    from sb3_contrib import MaskablePPO
    from pvpbot2.animation_categories import animation_category_observation_space
    from pvpbot2.animation_category_policy import AnimationCategoryMaskablePolicy
    from pvpbot2.frozen_inference import frozen_rollout_policy
    from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
    torch.set_num_threads(1)
    schema = _schema()
    layout = sprint_attack_observation_layout(schema)
    space = animation_category_observation_space(gym.spaces.Box(-1, 1, (7930,), dtype=np.float32), schema)
    class Env(gym.Env):
        observation_space = space
        action_space = gym.spaces.MultiDiscrete([9, 3, 4])
        def reset(self, *, seed=None, options=None):
            return np.zeros(space.shape, np.float32), {}
        def step(self, action):
            return np.zeros(space.shape, np.float32), 0., True, False, {}
    model = MaskablePPO(AnimationCategoryMaskablePolicy, Env(), device="cpu", n_steps=8, batch_size=8,
        policy_kwargs=dict(animation_category_schema=schema, defense_semantic_schema=schema["prefix_schema"],
            defense_turn_schema=schema["prefix_schema"], defense_semantic_hidden_size=16,
            defense_turn_hidden_size=8, net_arch={"pi": [16, 16], "vf": [16, 16]}))
    obs = torch.cat((_observation(layout, sprint=True),
                     _observation(layout, token=5, sprint=False, running=True),
                     _observation(layout, sprint=False),
                     _observation(layout, token=6, sprint=True),
                     _observation(layout, token=3, sprint=True),
                     _observation(layout, token=3, sprint=False)), dim=0)
    masks = np.ones((6, 16), bool)
    actions = torch.tensor([[5, 0, 2], [8, 2, 3], [5, 1, 2], [5, 1, 2], [0, 0, 2], [0, 1, 3]])
    with torch.no_grad():
        source = model.policy.get_distribution(obs, action_masks=masks)
        expected_logp, expected_entropy = source.log_prob(actions).clone(), source.entropy().clone()
    assert (expected_logp.exp()[:3] == 0).all()  # startup, actual run after Release, and same-step Hold
    assert expected_logp.exp()[3] > 0  # attack recovery with Space is not inferred as locomotion
    assert (expected_logp.exp()[4:] > 0).all()  # neutral standing held/new Space keeps ordinary attacks
    hashes, optimizer = parameter_hashes(model), optimizer_state_hashes(model)
    model.save(tmp_path / "w_only")
    restored = MaskablePPO.load(tmp_path / "w_only", device="cpu", env=None)
    assert parameter_hashes(restored) == hashes
    assert optimizer_state_hashes(restored) == optimizer
    rng = torch.get_rng_state().clone()
    frozen, _ = frozen_rollout_policy(restored, device="cpu")
    assert torch.equal(rng, torch.get_rng_state())
    for policy in (restored.policy, frozen):
        with torch.no_grad():
            distribution = policy.get_distribution(obs, action_masks=masks)
            torch.testing.assert_close(distribution.log_prob(actions), expected_logp, rtol=0, atol=0)
            torch.testing.assert_close(distribution.entropy(), expected_entropy, rtol=0, atol=0)
            sampled, values, sampling_logp = policy(obs, action_masks=masks)
            evaluated_values, evaluated_logp, _ = policy.evaluate_actions(obs, sampled, action_masks=masks)
            torch.testing.assert_close(sampling_logp, evaluated_logp, rtol=0, atol=0)
            torch.testing.assert_close(values, evaluated_values, rtol=0, atol=0)
