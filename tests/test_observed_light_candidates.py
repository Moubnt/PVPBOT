import pytest

from pvpbot2.observation_runtime import ControlObservation
from pvpbot2.observed_light_candidates import (
    AMBIGUOUS_EXCLUSIONS, SUPPORTS, resolve_observed_light_candidate)


def slot(animation, phase, *, now=10., valid=True, hp=100):
    return {"valid": valid, "hp": hp, "max_hp": 100,
            "animation_clock_observed": True, "animation_clock_status": "observed",
            "animation_internal_id": animation, "animation_elapsed_seconds": phase,
            "animation_duration_seconds": 2., "sample_ended": now}


def control(held=(), pending=(), *, available=True):
    return ControlObservation(frozenset(held), True, frozenset(pending), True,
                              available, False, None, None)


@pytest.mark.parametrize("support", SUPPORTS)
def test_every_declared_cell_resolves_only_its_observed_target(support):
    phase = (support.phase_min_s + support.phase_max_s) / 2
    result = resolve_observed_light_candidate(slot(support.source, phase), now=10.,
        control=control(support.held), configuration_matches_evidence=True)
    assert result.diagnostics["mapping_valid"]
    assert result.binding.animation_id == support.target
    assert result.binding.source_animation_ids == (support.source,)
    assert result.diagnostics["held_keys_required_exact"] == sorted(support.held)
    assert not result.diagnostics["predicts_acceptance_threshold"]
    assert not result.diagnostics["predicts_hit_or_damage"]
    assert not result.diagnostics["changes_action_mask"]


def test_early_empty_combo_and_hurt_recovery_are_bounded_by_observed_phase():
    early = resolve_observed_light_candidate(slot(27032000, .58), now=10.,
        control=control(), configuration_matches_evidence=True)
    assert early.binding.animation_id == 27032010 and early.diagnostics["context"] == "early_combo"
    hurt = resolve_observed_light_candidate(slot(5001, .22), now=10.,
        control=control(), configuration_matches_evidence=True)
    assert hurt.binding.animation_id == 27032000 and hurt.diagnostics["context"] == "hurt_recovery"
    outside = resolve_observed_light_candidate(slot(27032000, .65), now=10.,
        control=control(), configuration_matches_evidence=True)
    assert not outside.diagnostics["mapping_valid"]
    assert outside.diagnostics["reason"] == "observed_source_phase_outside_support"


@pytest.mark.parametrize("animation,held,phase", [
    (10020210, ("d", "space", "w"), .15),
    (10020113, ("d", "space", "w"), .2),
    (27032000, ("space", "w"), .8),
    (27110, ("space",), .7),
])
def test_known_multi_target_or_excluded_contexts_remain_unknown(animation, held, phase):
    result = resolve_observed_light_candidate(slot(animation, phase), now=10.,
        control=control(held), configuration_matches_evidence=True)
    assert not result.diagnostics["mapping_valid"]
    assert result.binding.animation_id == -1
    assert len(AMBIGUOUS_EXCLUSIONS) == 4


def test_exact_current_held_context_is_required_without_future_direction_assumption():
    supported = resolve_observed_light_candidate(slot(10020110, .2), now=10.,
        control=control(("space", "w")), configuration_matches_evidence=True)
    assert supported.binding.animation_id == 27032000
    for held in (("w",), ("space",), ("a", "space", "w")):
        result = resolve_observed_light_candidate(slot(10020110, .2), now=10.,
            control=control(held), configuration_matches_evidence=True)
        assert not result.diagnostics["mapping_valid"]


@pytest.mark.parametrize("case", ["config", "pending", "control", "clock", "dead", "stale"])
def test_unknown_quality_and_pending_contexts_fail_closed(case):
    own = slot(27032000, .58); observed = control(); config = True; now = 10.
    if case == "config": config = False
    elif case == "pending": observed = control(pending=("light",))
    elif case == "control": observed = control(available=False)
    elif case == "clock": own["animation_clock_observed"] = False
    elif case == "dead": own["hp"] = 0
    elif case == "stale": now = 10.2
    result = resolve_observed_light_candidate(own, now=now, control=observed,
        configuration_matches_evidence=config)
    assert not result.diagnostics["mapping_valid"]
    assert result.binding.animation_id == -1


def test_phase_boundaries_allow_only_float_noise_tolerance():
    support = next(value for value in SUPPORTS
                   if value.source == 5002 and not value.held)
    inside = resolve_observed_light_candidate(slot(5002, support.phase_min_s + 5e-5), now=10.,
        control=control(), configuration_matches_evidence=True)
    outside = resolve_observed_light_candidate(slot(5002, support.phase_min_s + 2e-4), now=10.,
        control=control(), configuration_matches_evidence=True)
    assert inside.diagnostics["mapping_valid"]
    assert not outside.diagnostics["mapping_valid"]


def test_opt_in_chain_labels_leave_executor_bindings_and_old_configs_intact():
    from pathlib import Path
    from pvpbot2.observation_runtime import CandidateBinding
    from pvpbot2 import observed_light_candidates as candidates

    root = Path(__file__).resolve().parents[1]
    config = dict(chain_candidate_observation=candidates.CHAIN_VERSION,
                  curriculum_tactic_scope="small_thrust_core_combat_v1",
                  evidence_sha256={candidates.CHAIN_EVIDENCE: candidates.CHAIN_SHA256})
    supports = candidates.load_chain_supports(root, config, candidates.CHAIN_CATALOG)
    original = {"light": CandidateBinding(-1)}
    source = supports[0]
    own = dict(slot(source.source, (source.phase_min_s + source.phase_max_s) / 2), animation_speed=1.)
    state = dict(control_owner="policy", held_tactics={}, pending={})
    row = dict(input=state, slots=[own], read_ended=10.)
    ctx = control(source.held)
    resolve = candidates.chain_observation_bindings
    assert resolve(original, row, ctx, candidates.load_chain_supports(root, {}, None)) is original
    observation = resolve(original, row, ctx, supports)
    assert observation["light"].animation_id == source.target and not original["light"].verified
    assert resolve(observation, row, ctx, supports) is observation
    for state_change in ({"held_tactics": {"guard": 1}}, {"pending": {"light": 1}}, {"control_owner": "maintenance"}):
        assert resolve(original, dict(row, input={**state, **state_change}), ctx, supports) is original
    assert resolve(original, dict(row, read_ended=12.), ctx, supports) is original
    assert resolve(original, dict(row, slots=[dict(own, animation_speed=.5)]), ctx, supports) is original
    with pytest.raises(ValueError):
        candidates.load_chain_supports(root, config, "unverified")
