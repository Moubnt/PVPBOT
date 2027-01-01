from copy import deepcopy

import pytest

from pvpbot2.random_mobile_opponent import (
    NO_CHASE_VERSION, DIRECTIONS, NONE, VERSION, JUMP_VERSION, RandomMobileDecision, RandomMobileOpponent,
    RandomMobileOpponentConfig, RandomMobileLightRollJumpConfig, RandomMobileLightRollNoChaseConfig,
    make_random_mobile_opponent,
)


def slots(now, *, distance=1.2):
    base = dict(valid=True, sample_ended=now, position_y=0., position_z=0., facing_z=0.,
                animation_clock_observed=True, animation_internal_id=10000000,
                animation_elapsed_seconds=.1, animation_duration_seconds=10.)
    return [dict(base, local_id=1, position_x=0., facing_x=1., locked=True,
                 lock_target_observed=True, lock_target_handle=2),
            dict(base, local_id=2, position_x=distance, facing_x=-1.)]


def runtime(*, held=(), pending=None, enabled=True, fault_reason=None):
    return dict(enabled=enabled, fault_reason=fault_reason, held=list(held), pending=pending or {})


def paper(*, config=None, seed=17):
    return make_random_mobile_opponent(seed=seed, now=0., config=config)


def fast_config(**changes):
    values = dict(initial_tactic_delay_s=(.001, .001), tactic_interval_s=(.01, .01),
                  move_interval_s=(.01, .01))
    values.update(changes)
    return RandomMobileOpponentConfig(**values)


def combat_config(**changes):
    values = dict(initial_tactic_delay_s=(.001, .001), tactic_interval_s=(.01, .01),
                  move_interval_s=(.01, .01), run_interval_s=(.01, .01))
    values.update(changes)
    return RandomMobileLightRollNoChaseConfig(**values)


def test_factory_is_seeded_pure_triples_and_never_exposes_heavy_jump_or_skill():
    config = fast_config()
    first, second = paper(config=config, seed=31), paper(config=config, seed=31)
    first_actions, second_actions = [], []
    for tick in range(1, 241):
        now = tick * .01
        raw = slots(now, distance=1.2 if tick % 2 else 4.)
        injected = deepcopy(raw)
        injected[1].update(future_action="heavy", learner_seed=999, planned_attack_at=999.)
        first_actions.append(first.act(raw, now, runtime()))
        second_actions.append(second.act(injected, now, runtime()))
    assert first_actions == second_actions
    assert all(direction in range(9) and sprint in range(3) and tactic in (0, 1, 2)
               for direction, sprint, tactic in first_actions)
    assert {action[0] for action in first_actions if action[0]} == set(DIRECTIONS)
    assert first.version == VERSION


@pytest.mark.parametrize("mutate", [
    lambda raw: raw.__setitem__(1, None),
    lambda raw: raw[0].update(animation_clock_observed=False),
    lambda raw: raw[1].update(animation_elapsed_seconds=None),
    lambda raw: raw[0].update(animation_duration_seconds=float("nan")),
    lambda raw: raw[0].update(sample_ended=None),
    lambda raw: raw[0].update(lock_target_handle=999),
])
def test_invalid_slot_or_clock_never_emits_a_movement_or_tactic(mutate):
    subject = paper(config=fast_config())
    raw = slots(.1)
    mutate(raw)
    assert subject.act(raw, .1, runtime()) == NONE


def test_invalid_or_faulted_runtime_is_quiet_and_external_stop_remains_authoritative():
    subject = paper(config=fast_config())
    raw = slots(.1)
    assert subject.act(raw, .1, runtime(enabled=False, held=("space",))) == NONE
    assert subject.act(slots(.2), .2, runtime(fault_reason="lease_lost", held=("space",))) == NONE
    assert subject.act(slots(.3), .3, {"enabled": True, "held": "space", "pending": {}}) == NONE


def test_high_pressure_near_range_prefers_light_but_keeps_random_roll_and_blank_options():
    config = fast_config(light_probability=.76, roll_probability=.18)
    subject = paper(config=config, seed=5)
    actions = [subject.act(slots(tick * .01), tick * .01, runtime()) for tick in range(1, 401)]
    counts = subject.private_metadata()["planned_input_counts"]
    assert counts["light"] > counts["roll"] > 0
    assert counts["light"] > counts["none"]
    assert sum(action[2] == 2 for action in actions) == counts["light"]
    assert sum(action[2] == 1 for action in actions) == counts["roll"]
    metadata = subject.private_metadata()
    assert metadata["private_only"] is True
    assert "not an observed game animation" in metadata["limitations"]


def test_far_distance_moves_or_runs_without_empty_light_and_pending_blocks_tactic():
    subject = paper(config=fast_config(), seed=9)
    far = subject.act(slots(.01, distance=4.), .01, runtime())
    assert far[0] in DIRECTIONS and far[1:] == (1, 0)
    # A near but conflicting local pulse cannot be overwritten by a new Dodge
    # or Light request. It still returns a movement-only triple.
    blocked = subject.act(slots(.02, distance=1.2), .02, runtime(pending={"light": "active"}))
    assert blocked[0] in DIRECTIONS and blocked[1:] == (0, 0)


def test_sprint_release_waits_for_observed_long_hold_and_is_alone_before_light():
    config = fast_config(light_probability=1., roll_probability=0., maximum_sprint_hold_s=2.)
    subject = paper(config=config, seed=4)
    assert subject.act(slots(.01, distance=4.), .01, runtime())[1:] == (1, 0)
    assert subject.act(slots(.02, distance=4.), .02, runtime(held=("w", "space")))[1:] == (1, 0)
    # At close range it cannot release early; after the calibrated hold it sends
    # only the release request, never a Light/Roll on the same sample.
    release = subject.act(slots(1.28, distance=1.2), 1.28, runtime(held=("w", "space")))
    assert release == (0, 2, 0)
    assert subject.act(slots(1.33, distance=1.2), 1.33, runtime()) == NONE
    light = subject.act(slots(1.38, distance=1.2), 1.38, runtime())
    assert light[1] == 0 and light[2] == 2
    audit = subject.private_metadata()
    assert audit["sprint_release_requests"] == 1


def test_combat_variant_has_exact_private_mix_and_no_distance_tactic_or_direction_gate():
    config = combat_config(light_probability=1., roll_probability=0., run_probability=0.)
    near, far = paper(config=config, seed=47), paper(config=config, seed=47)
    near_action = near.act(slots(.01, distance=.8), .01, runtime())
    far_action = far.act(slots(.01, distance=80.), .01, runtime())
    # Identical seeds and no run opportunity make the no-distance contract
    # directly observable: far range does not become a pursuit-only None.
    assert near_action == far_action
    assert near_action[0] in DIRECTIONS and near_action[1:] == (0, 2)
    assert near.version == NO_CHASE_VERSION
    metadata = near.private_metadata()
    assert metadata["tactic_distance_gated"] is False
    assert "independent of distance" in metadata["movement_semantics"]

    default = RandomMobileLightRollNoChaseConfig()
    assert (default.light_probability, default.roll_probability) == (.77, .18)
    assert default.light_probability + default.roll_probability == .95


def test_combat_variant_keeps_a_real_bounded_sprint_hold_and_release_separate_from_tactic():
    config = combat_config(light_probability=1., roll_probability=0., run_probability=1.,
                           minimum_sprint_hold_s=1.25, maximum_sprint_hold_s=1.25)
    subject = paper(config=config, seed=9)
    assert subject.act(slots(.01, distance=.8), .01, runtime())[1:] == (1, 0)
    assert subject.act(slots(.02, distance=80.), .02, runtime(held=("w", "space")))[1:] == (1, 0)
    release = subject.act(slots(1.28, distance=.8), 1.28, runtime(held=("w", "space")))
    assert release == (0, 2, 0)
    # The first observation after release is a safe quiet hand-off, never a
    # paired release + Light/Roll request.
    assert subject.act(slots(1.33, distance=80.), 1.33, runtime()) == NONE
    assert subject.private_metadata()["sprint_release_requests"] == 1


@pytest.mark.parametrize("options", [
    {"minimum_sprint_hold_s": 1.24},
    {"maximum_sprint_hold_s": 1.24},
    {"light_probability": .9, "roll_probability": .2},
    {"move_interval_s": (0., .1)},
])
def test_invalid_frozen_parameters_are_rejected(options):
    with pytest.raises(ValueError):
        RandomMobileOpponentConfig(**options)


def test_reset_and_act_require_private_seed_and_monotonic_local_time():
    subject = RandomMobileOpponent()
    with pytest.raises(RuntimeError):
        subject.act(slots(.1), .1, runtime())
    with pytest.raises(ValueError):
        subject.reset(True, 0.)
    subject.reset(1, 0.)
    subject.act(slots(.1), .1, runtime())
    with pytest.raises(ValueError):
        subject.act(slots(.1), .1, runtime())


def jump_config(**changes):
    values = dict(initial_tactic_delay_s=(.001, .001), tactic_interval_s=(.01, .01),
                  move_interval_s=(.01, .01), light_probability=0., roll_probability=0.,
                  jump_probability=1., body_observation_timeout_s=.2)
    values.update(changes)
    return RandomMobileLightRollJumpConfig(**values)


def test_jump_variant_uses_only_worker_script_shape_and_records_later_body_change_privately():
    subject = paper(config=jump_config(), seed=21)
    first = subject.act(slots(.01), .01, runtime())
    assert isinstance(first, RandomMobileDecision)
    assert (first.sprint, first.tactic, first.script_key) == (0, 0, "jump")
    # A pending plan blocks a second script request until a later reliable local
    # body change or the bounded observation timeout. No game acceptance/hit is
    # inferred from either event.
    assert subject.act(slots(.02), .02, runtime()).script_key is None
    changed = slots(.03)
    changed[0].update(animation_internal_id=10000001, animation_elapsed_seconds=0.)
    assert subject.act(changed, .03, runtime()).script_key is None
    metadata = subject.private_metadata()
    assert subject.version == JUMP_VERSION
    assert metadata["planned_input_counts"]["jump"] == 1
    assert metadata["observed_local_body_counts"]["jump"] == 1
    assert metadata["body_observation_timeout_counts"]["jump"] == 0
    assert metadata["plan_and_observation_audit"][0]["event"] == "planned_input_followed_by_observed_local_body"
    assert "does not identify a jump" in metadata["body_observation_semantics"]


def test_jump_variant_private_timeout_does_not_repeat_pending_key_or_fabricate_body():
    subject = paper(config=jump_config(), seed=22)
    assert subject.act(slots(.01), .01, runtime()).script_key == "jump"
    after_timeout = subject.act(slots(.22), .22, runtime())
    assert after_timeout.script_key is None
    metadata = subject.private_metadata()
    assert metadata["body_observation_timeout_counts"]["jump"] == 1
    assert metadata["observed_local_body_counts"]["jump"] == 0
    assert metadata["plan_and_observation_audit"][0]["event"] == "planned_input_body_observation_timeout"


def test_jump_variant_default_mix_keeps_light_high_and_jump_low():
    config = RandomMobileLightRollJumpConfig()
    assert config.light_probability > config.roll_probability > config.jump_probability > 0
    assert config.light_probability + config.roll_probability + config.jump_probability < 1


@pytest.mark.parametrize("options", [
    {"light_probability": .9, "roll_probability": .1, "jump_probability": .1},
    {"jump_probability": -0.01},
    {"body_observation_timeout_s": .09},
])
def test_jump_variant_rejects_invalid_private_frozen_parameters(options):
    with pytest.raises(ValueError):
        RandomMobileLightRollJumpConfig(**options)
