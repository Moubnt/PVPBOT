"""Pure opponent decisions; no game, node, CUDA, or optimizer is constructed."""
from copy import deepcopy

import pytest

from pvpbot2.frozen_opponents import (FrozenOpponent, FrozenOpponentConfig, DefenseRandomLightConfig,
    PressureR1FollowupConfig, PressureR1CommittedFollowupConfig, NONE, STYLES, SPACING_V2_STYLE,
    SPACING_V2_LIGHT_IDS, SPACING_V2_VERSION, PRESSURE_R1_FOLLOWUP_STYLE, PRESSURE_R1_FOLLOWUP_VERSION,
    PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE, PRESSURE_R1_COMMITTED_FOLLOWUP_VERSION,
    STATIONARY_R1_FOLLOWUP_STYLE, STATIONARY_R1_FOLLOWUP_VERSION, StationaryR1FollowupConfig,
    STATIONARY_R1_FOLLOWUP_MIXED_STYLE, STATIONARY_R1_FOLLOWUP_MIXED_VERSION,
    StationaryR1FollowupMixedConfig, STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE,
    STATIONARY_R1_FOLLOWUP_REENGAGE_VERSION, StationaryR1FollowupReengageConfig,
    CLOSE_MIXED_ATTACKS_STYLE, RANDOM_MOBILE_LIGHT_ROLL_STYLE, RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE,
    RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE, STATIONARY_LIGHT_SPAM_STYLE, STATIONARY_LIGHT_SPAM_VERSION)
from pvpbot2.random_mobile_opponent import RandomMobileOpponentConfig, RandomMobileLightRollNoChaseConfig


class FakeFrames:
    version = "synthetic-two-segment-test"

    def describe(self, animation_id, phase):
        assert animation_id == 27032000 and phase == 0
        return {"animation_known": True, "attacks_known": True,
                "attack_windows": [{"end_seconds": .4}, {"end_seconds": .7}],
                "bullet_spawn_windows": [], "bullet_spawn_history": []}


def slots(now, distance=1.2, enemy_phase=.1):
    base = dict(valid=True, sample_ended=now, hp=1000, max_hp=1000,
                position_y=0., position_z=0., facing_z=0.,
                animation_clock_observed=True, animation_internal_id=27032000,
                animation_a=27032000, animation_b=0,
                animation_elapsed_seconds=enemy_phase, animation_duration_seconds=1.5)
    return [{**base, "local_id": 1, "position_x": 0., "facing_x": 1., "locked": True,
             "lock_target_observed": True, "lock_target_handle": 2},
            {**base, "local_id": 2, "position_x": distance, "facing_x": -1.}]


def runtime():
    return dict(enabled=True, fault_reason=None, pending={}, held=[])


@pytest.mark.parametrize("style", tuple(style for style in STYLES
                                         if style not in {CLOSE_MIXED_ATTACKS_STYLE, "close_mixed_release_focus_v1", "close_mixed_timing_focus_v1", "close_backstep_r1_only_v1", "close_mixed_hands_v1", "close_mixed_hands_v2",
                                                          "close_mixed_hands_mobile_v1",
                                                          "twohand_greatsword_mobile_v1",
                                                          RANDOM_MOBILE_LIGHT_ROLL_STYLE, RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE,
                                                          RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE, "random_mobile_retreat_roll_v1",
                                                          STATIONARY_LIGHT_SPAM_STYLE, "stationary_light_roll_v1", "stationary_light_roll_stamina_v2", "stationary_light_roll_distance_stamina_v3"}))
def test_far_approach_and_unknown_geometry_returns_none(style):
    opponent = FrozenOpponent(style, FakeFrames())
    opponent.reset(11, 0.)
    assert opponent.act(slots(1., 6.), 1., runtime()) == (
        (0, 0, 2) if style in {STATIONARY_R1_FOLLOWUP_STYLE, STATIONARY_R1_FOLLOWUP_MIXED_STYLE,
                               STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE}
        else (1, 0, 0))
    missing = slots(1.05, 6.)
    missing[1]["facing_x"] = None
    assert opponent.act(missing, 1.05, runtime()) == NONE
    wrong_lock = slots(1.1, 6.)
    wrong_lock[0]["lock_target_handle"] = 99
    assert opponent.act(wrong_lock, 1.1, runtime()) == NONE


def test_random_mobile_style_is_a_thin_pure_triple_adapter_with_private_audit():
    config = RandomMobileOpponentConfig(initial_tactic_delay_s=(.01, .01), tactic_interval_s=(.05, .05),
                                        move_interval_s=(.05, .05), light_probability=1., roll_probability=0.)
    opponent = FrozenOpponent(RANDOM_MOBILE_LIGHT_ROLL_STYLE, FakeFrames(), config=config)
    opponent.reset(11, 0.)
    far = opponent.act(slots(.1, distance=4.), .1, runtime())
    assert far[0] in range(1, 9) and far[1:] == (1, 0)
    near = opponent.act(slots(.2, distance=1.2), .2, runtime())
    assert near[0] in range(1, 9) and near[1:] == (0, 2)
    metadata = opponent.private_metadata()
    assert metadata["style"] == RANDOM_MOBILE_LIGHT_ROLL_STYLE
    assert metadata["random_mobile_light_roll"]["private_only"] is True
    assert metadata["random_mobile_light_roll"]["planned_input_counts"]["light"] == 1


def test_random_mobile_combat_style_is_a_private_no_distance_gate_adapter():
    config = RandomMobileLightRollNoChaseConfig(initial_tactic_delay_s=(.01, .01), tactic_interval_s=(.05, .05),
                                                move_interval_s=(.05, .05), run_interval_s=(.05, .05),
                                                light_probability=1., roll_probability=0., run_probability=0.)
    opponent = FrozenOpponent(RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE, FakeFrames(), config=config)
    opponent.reset(11, 0.)
    far = opponent.act(slots(.1, distance=20.), .1, runtime())
    assert far[0] in range(1, 9) and far[1:] == (0, 2)
    metadata = opponent.private_metadata()
    assert metadata["style"] == RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE
    assert metadata["random_mobile_light_roll_no_chase"]["tactic_distance_gated"] is False


def test_stationary_light_spam_requests_only_light_without_range_gate_and_audits_real_body():
    opponent = FrozenOpponent(STATIONARY_LIGHT_SPAM_STYLE, FakeFrames())
    opponent.reset(11, 0.)
    assert opponent.version == STATIONARY_LIGHT_SPAM_VERSION
    # Range and facing are present for reliable pair validation, but neither
    # suppresses the stationary Light request.
    far = opponent.act(slots(.1, distance=99.), .1, runtime())
    assert far == (0, 0, 2)
    assert opponent.act(slots(.15, distance=.7), .15, dict(enabled=True, fault_reason=None,
                                                             pending={"light": "pending"}, held=[])) == NONE
    assert opponent.act(slots(.17, distance=.7), .17, dict(enabled=True, fault_reason=None,
                                                             pending={}, held=["light"])) == NONE
    assert opponent.act(slots(.2, distance=.7), .2, dict(enabled=True, fault_reason=None,
                                                           pending={}, held=["space"])) == (0, 2, 0)
    changed = slots(.25, distance=99.)
    changed[0].update(animation_internal_id=27032010, animation_a=27032010,
                      animation_elapsed_seconds=.01)
    assert opponent.act(changed, .25, runtime()) == (0, 0, 2)
    assert opponent.act(slots(.3), .3, dict(enabled=False, fault_reason=None, pending={}, held=[])) == NONE
    invalid = slots(.35)
    invalid[0]["valid"] = False
    assert opponent.act(invalid, .35, runtime()) == NONE
    audit = opponent.private_metadata()["stationary_light_spam"]
    assert audit["requested_lights"] == 2
    assert audit["observed_local_body_transitions"] == 1
    assert audit["observed_local_animation_ids"] == {27032010: 1}
    assert audit["distance_or_facing_gate"] is False and audit["extra_schedule_delay"] is False


def diagnostic_spam():
    opponent = FrozenOpponent(STATIONARY_LIGHT_SPAM_STYLE, FakeFrames(),
                               config=FrozenOpponentConfig(diagnostic_wait_first_self_damage=True))
    opponent.reset(11, 0.)
    return opponent


def diagnostic_slots(now, hp=1000, *, identity=1, body=5000, phase=.1):
    rows = slots(now, distance=99.)
    rows[0].update(hp=hp, local_id=identity, animation_internal_id=body,
                   animation_elapsed_seconds=phase, animation_clock_status="observed",
                   animation_speed=1., read_errors={})
    return rows


def diagnostic_audit(opponent):
    return opponent.private_metadata()["stationary_light_spam"]["first_self_damage_diagnostic"]


def test_diagnostic_wait_arms_on_current_damage_tick_and_stops_after_one_reliable_counter():
    opponent = diagnostic_spam()
    assert opponent.act(diagnostic_slots(.1), .1, runtime()) == NONE
    # Neither enemy HP loss nor a stable own HP triggers this private condition.
    row = diagnostic_slots(.105)
    row[1]["hp"] = 700
    assert opponent.act(row, .105, runtime()) == NONE
    assert opponent.act(diagnostic_slots(.11, 800), .11, runtime()) == (0, 0, 2)
    assert opponent.act(diagnostic_slots(.115, 800, phase=.105), .115, runtime()) == (0, 0, 2)
    # Public A/B Light alone does not count as the counter animation.
    public = diagnostic_slots(.12, 800, phase=.11)
    public[0].update(animation_a=27032000, animation_b=27032000)
    assert opponent.act(public, .12, runtime()) == (0, 0, 2)
    actual = diagnostic_slots(.125, 800, body=27032000, phase=.0)
    assert opponent.act(actual, .125, runtime()) == NONE
    # Completion is latched through healing and later animation changes.
    assert opponent.act(diagnostic_slots(.13, 1000, body=10000000), .13, runtime()) == NONE
    audit = diagnostic_audit(opponent)
    assert audit["armed"] and not audit["waiting"] and audit["one_counter_completed"]
    assert audit["trigger"]["hp_decrease"] == 200
    assert audit["trigger"]["previous_observation"]["sampled_at"] == .105
    assert audit["trigger"]["trigger_observation"]["sampled_at"] == .11
    assert audit["counter_first_observation"]["animation_id"] == 27032000
    assert audit["counter_first_observation"]["phase_s"] == 0
    assert audit["counter_light_requests"] == 3
    audit["trigger"]["hp_decrease"] = -1
    assert diagnostic_audit(opponent)["trigger"]["hp_decrease"] == 200
    opponent.reset(12, .2)
    assert opponent.act(diagnostic_slots(.205, 800), .205, runtime()) == NONE
    assert not diagnostic_audit(opponent)["armed"]


def test_diagnostic_wait_healing_updates_baseline_and_inherited_inputs_keep_existing_arbitration():
    opponent = diagnostic_spam()
    assert opponent.act(diagnostic_slots(.1, 700), .1, runtime()) == NONE
    assert opponent.act(diagnostic_slots(.105, 900), .105, runtime()) == NONE
    rt = runtime()
    rt["held"] = ["space"]
    assert opponent.act(diagnostic_slots(.11, 850), .11, rt) == (0, 2, 0)
    assert diagnostic_audit(opponent)["trigger"]["hp_decrease"] == 50
    rt["held"], rt["pending"] = [], {"light": "pending"}
    assert opponent.act(diagnostic_slots(.115, 850), .115, rt) == NONE
    assert opponent.act(diagnostic_slots(.12, 850), .12, runtime()) == (0, 0, 2)


@pytest.mark.parametrize("case", ["invalid", "stale", "hp_read_error", "gap", "duplicate_stamp", "identity", "max_hp", "runtime"])
def test_diagnostic_wait_never_calls_unreliable_or_changed_baseline_damage(case):
    opponent = diagnostic_spam()
    assert opponent.act(diagnostic_slots(.1), .1, runtime()) == NONE
    now = .3 if case == "gap" else .105
    row, rt = diagnostic_slots(now, 800), runtime()
    if case == "invalid":
        row[0]["valid"] = False
    elif case == "stale":
        row[0]["sample_ended"] = 0.
    elif case == "hp_read_error":
        row[0]["read_errors"] = {"hp": "bad"}
    elif case == "duplicate_stamp":
        row[0]["sample_ended"] = .1
    elif case == "identity":
        row[0]["local_id"] = 3
    elif case == "max_hp":
        row[0]["max_hp"] = 900
    elif case == "runtime":
        rt["enabled"] = False
    assert opponent.act(row, now, rt) == NONE
    assert not diagnostic_audit(opponent)["armed"]
    next_row = diagnostic_slots(now + .005, 800, identity=3 if case == "identity" else 1)
    if case == "max_hp":
        next_row[0]["max_hp"] = 900
    assert opponent.act(next_row, now + .005, runtime()) == NONE
    assert not diagnostic_audit(opponent)["armed"]
    next_row[0].update(hp=750, sample_ended=now + .01)
    next_row[1]["sample_ended"] = now + .01
    assert opponent.act(next_row, now + .01, runtime()) == (0, 0, 2)
    assert diagnostic_audit(opponent)["trigger"]["hp_decrease"] == 50


def test_diagnostic_wait_identity_change_disarms_previously_armed_actor():
    opponent = diagnostic_spam()
    opponent.act(diagnostic_slots(.1), .1, runtime())
    assert opponent.act(diagnostic_slots(.105, 800), .105, runtime()) == (0, 0, 2)
    assert opponent.act(diagnostic_slots(.11, 500, identity=3), .11, runtime()) == NONE
    assert not diagnostic_audit(opponent)["armed"]
    assert opponent.act(diagnostic_slots(.115, 490, identity=3), .115, runtime()) == (0, 0, 2)
    assert diagnostic_audit(opponent)["trigger"]["hp_decrease"] == 10


def test_diagnostic_counter_requires_new_internal_instance_not_existing_light_or_unreliable_public_id():
    opponent = diagnostic_spam()
    opponent.act(diagnostic_slots(.1, body=27032000, phase=.3), .1, runtime())
    assert opponent.act(diagnostic_slots(.105, 800, body=27032000, phase=.31), .105, runtime()) == (0, 0, 2)
    assert opponent.act(diagnostic_slots(.11, 800, body=27032000, phase=.32), .11, runtime()) == (0, 0, 2)
    assert not diagnostic_audit(opponent)["one_counter_completed"]
    assert opponent.act(diagnostic_slots(.115, 800, body=27032000, phase=.01), .115, runtime()) == NONE
    assert diagnostic_audit(opponent)["one_counter_completed"]


def test_diagnostic_counter_gap_or_bad_clock_does_not_certify_new_counter_or_submit_extra_light():
    opponent = diagnostic_spam()
    opponent.act(diagnostic_slots(.1), .1, runtime())
    opponent.act(diagnostic_slots(.105, 800), .105, runtime())
    bad = diagnostic_slots(.11, 800, body=27032000)
    bad[0]["animation_clock_observed"] = False
    assert opponent.act(bad, .11, runtime()) == NONE
    assert opponent.act(diagnostic_slots(.115, 800, body=27032000, phase=.1), .115, runtime()) == NONE
    audit = diagnostic_audit(opponent)
    assert not audit["one_counter_completed"] and audit["counter_confirmation_unresolved"]
    assert opponent.act(diagnostic_slots(.12, 800, body=27032000, phase=.12), .12, runtime()) == NONE


@pytest.mark.parametrize("style", [style for style in STYLES if style != STATIONARY_LIGHT_SPAM_STYLE])
def test_diagnostic_wait_is_rejected_for_every_other_style(style):
    with pytest.raises(ValueError, match="diagnostic_wait_first_self_damage requires"):
        FrozenOpponent(style, FakeFrames(), config=FrozenOpponentConfig(diagnostic_wait_first_self_damage=True))


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_diagnostic_wait_flag_is_strict_boolean(value):
    with pytest.raises(ValueError, match="must be bool"):
        FrozenOpponentConfig(diagnostic_wait_first_self_damage=value)


def test_close_mixed_hands_routes_left_mouse_to_guard_and_audits_unbound_animation():
    from pvpbot2.frozen_opponents import CLOSE_MIXED_HANDS_STYLE, CloseMixedHandsConfig, ScriptedAction

    opponent = FrozenOpponent(CLOSE_MIXED_HANDS_STYLE, FakeFrames(),
                               config=CloseMixedHandsConfig(start_delay_s=(.01, .01)))
    opponent.reset(31, 0.)
    opponent._next_attack_at = .01
    opponent._close_bag = ["left_hand_tap"]
    standing = slots(.01, distance=1.1)
    standing[0].update(animation_internal_id=2000000, animation_a=2000000)
    action = opponent.act(standing, .01, runtime())
    assert action == ScriptedAction(script_key="guard")
    assert action.tactic == 0  # Guard is never mapped into learner Heavy/tactic=3.
    observed = slots(.02, distance=1.1)
    observed[0].update(animation_internal_id=777001, animation_a=777001,
                       animation_elapsed_seconds=.01)
    assert opponent.act(observed, .02, runtime()) == ScriptedAction()
    audit = opponent.private_metadata()
    assert audit["version"] == "close-mixed-hands-v1-private-2r1-2left-blank"
    assert audit["close_mixed_hands"]["bag_weights"] == {"r1_single": 2, "left_hand_tap": 2, "blank": 1}
    assert audit["close_mixed_hands"]["bag_probabilities"] == {"r1_single": .4, "left_hand_tap": .4, "blank": .2}
    assert audit["close_mixed_hands"]["mapping_status"].startswith("Both input-to-animation")
    assert audit["close_mixed_attacks"]["candidate_observation_ids"] == {}
    row = next(row for row in audit["close_mixed_attacks"]["plan_and_observation_audit"]
               if row["event"] == "observed_local_animation_after_plan")
    assert row["family"] == "left_hand_tap" and row["animation_internal_id"] == 777001
    assert row["expected_id"] is True


def test_close_mixed_hands_guard_pending_blocks_a_duplicate_script_plan():
    from pvpbot2.frozen_opponents import CLOSE_MIXED_HANDS_STYLE, ScriptedAction

    opponent = FrozenOpponent(CLOSE_MIXED_HANDS_STYLE, FakeFrames())
    opponent.reset(32, 0.)
    opponent._next_attack_at = .01
    opponent._close_bag = ["left_hand_tap"]
    blocked = runtime()
    blocked["pending"]["guard"] = "active-left-hand-pulse"
    standing = slots(.01, distance=1.1)
    standing[0].update(animation_internal_id=2000000, animation_a=2000000)
    assert opponent.act(standing, .01, blocked) == ScriptedAction()
    assert opponent.private_metadata()["close_mixed_attacks"]["planned_input_counts"] == {}


def test_close_mixed_hands_v2_routes_heavy_tap_and_bounded_hold_without_changing_v1():
    from pvpbot2.frozen_opponents import (CLOSE_MIXED_HANDS_STYLE, CLOSE_MIXED_HANDS_V2_STYLE,
                                          CloseMixedHandsV2Config, ScriptedAction)

    v2 = FrozenOpponent(CLOSE_MIXED_HANDS_V2_STYLE, FakeFrames(),
                        config=CloseMixedHandsV2Config(start_delay_s=(.01, .01)))
    v2.reset(41, 0.)
    v2._next_attack_at, v2._close_bag = .01, ["r2_tap"]
    standing = slots(.01, distance=1.1)
    standing[0].update(animation_internal_id=2000000, animation_a=2000000)
    assert v2.act(standing, .01, runtime()) == ScriptedAction(tactic=3)

    held = FrozenOpponent(CLOSE_MIXED_HANDS_V2_STYLE, FakeFrames())
    held.reset(42, 0.)
    held._next_attack_at, held._close_bag = .01, ["r2_hold"]
    assert held.act(standing, .01, runtime()) == ScriptedAction(script_key="heavy", script_duration_s=1.6)
    metadata = held.private_metadata()
    assert metadata["version"] == "close-mixed-hands-v2-private-2each-r1-left-r2tap-r2hold-blank"
    assert metadata["close_mixed_hands_v2"]["bag_weights"] == {
        "r1_single": 2, "left_hand_tap": 2, "r2_tap": 2, "r2_hold": 2, "blank": 1}
    assert metadata["close_mixed_hands_v2"]["bag_probabilities"] == {
        "r1_single": 2 / 9, "left_hand_tap": 2 / 9, "r2_tap": 2 / 9, "r2_hold": 2 / 9, "blank": 1 / 9}

    v1 = FrozenOpponent(CLOSE_MIXED_HANDS_STYLE, FakeFrames())
    v1.reset(43, 0.)
    assert {v1._close_take_family() for _ in range(5)} == {"r1_single", "left_hand_tap", "blank"}


def test_existing_close_mixed_bag_seed_sequence_is_unchanged():
    import random

    opponent = FrozenOpponent(CLOSE_MIXED_ATTACKS_STYLE, FakeFrames())
    opponent.reset(991, 0.)
    expected_bag = ["blank", "r1_single", "r1_followup", "r2_tap", "r2_hold",
                    "run_r1", "run_r2", "roll_r1", "backstep_r1", "jump_r1", "jump_r2", "crouch_r1"]
    rng = random.Random(991)
    rng.uniform(.25, .70)  # reset consumes the original start-delay draw first.
    rng.shuffle(expected_bag)
    assert [opponent._close_take_family() for _ in range(12)] == [expected_bag.pop() for _ in range(12)]


def test_pressure_interval_and_mechanical_pending_without_duplicate_requests():
    opponent = FrozenOpponent("pressure", FakeFrames())
    opponent.reset(11, 0.)
    blocked = runtime()
    blocked["pending"]["light"] = "ongoing-request"
    assert opponent.act(slots(1.), 1., blocked)[2] == 0
    lights = []
    for tick in range(1, 241):
        now = 1. + tick * .05
        action = opponent.act(slots(now), now, runtime())
        if action[2] == 2:
            lights.append(now)
    assert 6 <= len(lights) <= 13
    assert all(b - a >= .95 - 1e-9 for a, b in zip(lights, lights[1:]))
    assert opponent.private_metadata()["requested_lights"] == len(lights)


def test_pressure_r1_followup_waits_for_observed_first_and_measured_combo_phase():
    config = PressureR1FollowupConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.))
    opponent = FrozenOpponent(PRESSURE_R1_FOLLOWUP_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    # The source visible before this script requests its first input cannot be
    # treated as its confirmed first attack.
    assert opponent.act(slots(.1, enemy_phase=.75), .1, runtime())[2] == 2
    # Real input/animation clocks can lag a 50 ms control sample. The pending
    # burst must not fall through to generic pressure and submit again.
    lag = slots(.15, enemy_phase=.1)
    lag[0].update(animation_internal_id=10000000, animation_a=10000000,
                  animation_b=10000000, animation_elapsed_seconds=.1)
    assert opponent.act(lag, .15, runtime())[2] == 0
    assert opponent.private_metadata()['requested_lights'] == 1
    assert opponent.act(slots(.2, enemy_phase=.5), .2, runtime())[2] == 0
    pending = runtime()
    pending['pending']['light'] = 'first-pulse-not-yet-released'
    # Do not bypass a real pending pulse, but do not wait for idle either.
    assert opponent.act(slots(.25, enemy_phase=.75), .25, pending)[2] == 0
    assert opponent.act(slots(.3, enemy_phase=.8), .3, runtime())[2] == 2
    # The second request is likewise a terminal burst state until its actual
    # animation appears, even though the original schedule is long overdue.
    assert opponent.act(slots(.35, enemy_phase=.8), .35, runtime())[2] == 0
    second = slots(.4, enemy_phase=.1)
    second[0].update(animation_internal_id=27032010, animation_a=27032010,
                     animation_elapsed_seconds=.05)
    assert opponent.act(second, .4, runtime())[2] == 0
    metadata = opponent.private_metadata()
    assert metadata['version'] == PRESSURE_R1_FOLLOWUP_VERSION
    assert metadata['requested_lights'] == 2
    assert metadata['r1_followup']['followup_requests'] == 1
    assert metadata['r1_followup']['observed_second_hits'] == 1
    # A completed burst waits its randomized inter-burst gap: it cannot emit a
    # third Light on the immediately following control tick.
    assert opponent.act(slots(.45, enemy_phase=.8), .45, runtime())[2] == 0


def test_pressure_r1_followup_never_invents_a_second_hit_when_first_is_not_observed():
    config = PressureR1FollowupConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.),
                                      first_attack_observation_timeout_s=.2)
    opponent = FrozenOpponent(PRESSURE_R1_FOLLOWUP_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    assert opponent.act(slots(.1), .1, runtime())[2] == 2
    missing = slots(.35)
    missing[0].update(animation_internal_id=10000000, animation_a=10000000,
                      animation_b=10000000, animation_elapsed_seconds=.1)
    assert opponent.act(missing, .35, runtime())[2] == 0
    metadata = opponent.private_metadata()['r1_followup']
    assert metadata['followup_requests'] == 0
    assert metadata['observed_second_hits'] == 0
    assert metadata['expired_first_attack_observations'] == 1


def test_committed_r1_followup_keeps_measured_second_after_roll_out_changes_geometry():
    base = dict(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.))
    regular = FrozenOpponent(PRESSURE_R1_FOLLOWUP_STYLE, FakeFrames(),
                             config=PressureR1FollowupConfig(**base))
    committed = FrozenOpponent(PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE, FakeFrames(),
                               config=PressureR1CommittedFollowupConfig(**base))
    for opponent in (regular, committed):
        opponent.reset(7, 0.)
        assert opponent.act(slots(.1, distance=1.2, enemy_phase=.1), .1, runtime())[2] == 2
        # The first attack is real, then the learner has moved/rolled through.
        assert opponent.act(slots(.15, distance=4., enemy_phase=.5), .15, runtime())[2] == 0
    roll_out = slots(.2, distance=4., enemy_phase=.75)
    roll_out[0]['facing_x'] = -1.  # valid locked pair, but no longer facing the target
    assert regular.act(roll_out, .2, runtime()) == (1, 0, 0)
    assert committed.act(roll_out, .2, runtime()) == (1, 0, 2)
    metadata = committed.private_metadata()
    assert metadata['version'] == PRESSURE_R1_COMMITTED_FOLLOWUP_VERSION
    assert metadata['r1_followup']['followup_requests'] == 1
    assert 'can whiff' in metadata['r1_followup']['second_request_geometry']


def test_stationary_r1_followup_starts_and_commits_second_without_chasing_or_range_gate():
    config = StationaryR1FollowupConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.),
                                        blank_probability=0.)
    opponent = FrozenOpponent(STATIONARY_R1_FOLLOWUP_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    # Far and facing away still has a fresh locked pair. This paper stays
    # still and starts the recorded R1 sequence instead of chasing with WASD.
    far = slots(.1, distance=8., enemy_phase=.1)
    far[0]['facing_x'] = -1.
    assert opponent.act(far, .1, runtime()) == (0, 0, 2)
    first = slots(.15, distance=8., enemy_phase=.5)
    first[0]['facing_x'] = -1.
    assert opponent.act(first, .15, runtime()) == (0, 0, 0)
    followup = slots(.2, distance=8., enemy_phase=.75)
    followup[0]['facing_x'] = -1.
    assert opponent.act(followup, .2, runtime()) == (0, 0, 2)
    second = slots(.25, distance=8., enemy_phase=.1)
    second[0].update(animation_internal_id=27032010, animation_a=27032010,
                     animation_b=27032010, animation_elapsed_seconds=.05, facing_x=-1.)
    assert opponent.act(second, .25, runtime()) == (0, 0, 0)
    metadata = opponent.private_metadata()
    assert metadata['version'] == STATIONARY_R1_FOLLOWUP_VERSION
    assert metadata['r1_followup']['requested_first_lights'] == 1
    assert metadata['r1_followup']['followup_requests'] == 1
    assert metadata['r1_followup']['observed_first_attacks'] == 1
    assert metadata['r1_followup']['observed_second_hits'] == 1
    assert metadata['r1_followup']['stationary_blank_opportunities'] == 0


def test_stationary_r1_followup_blank_consumes_due_start_without_chasing_or_catchup():
    config = StationaryR1FollowupConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.),
                                        blank_probability=1.)
    opponent = FrozenOpponent(STATIONARY_R1_FOLLOWUP_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    assert opponent.act(slots(.1, distance=8.), .1, runtime()) == (0, 0, 0)
    assert opponent.act(slots(.15, distance=8.), .15, runtime()) == (0, 0, 0)
    metadata = opponent.private_metadata()['r1_followup']
    assert metadata['stationary_opportunities'] == metadata['stationary_blank_opportunities'] == 1
    assert metadata['requested_first_lights'] == metadata['followup_requests'] == 0


def test_mixed_stationary_r1_keeps_committed_second_across_private_pursuit_and_audits_stages():
    config = StationaryR1FollowupMixedConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.),
                                             blank_probability=0., stationary_phase_s=(5., 5.), pursuit_phase_s=(1.5, 1.5))
    opponent = FrozenOpponent(STATIONARY_R1_FOLLOWUP_MIXED_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    assert opponent.act(slots(.1, distance=6., enemy_phase=.1), .1, runtime()) == (0, 0, 2)
    # Force a private phase boundary while the first attack is still observed.
    # The boundary changes movement only; it cannot erase the committed chain.
    opponent._mixed_phase_deadline = .15
    assert opponent.act(slots(.15, distance=6., enemy_phase=.5), .15, runtime()) == (1, 0, 0)
    assert opponent.act(slots(.2, distance=6., enemy_phase=.75), .2, runtime()) == (1, 0, 2)
    second = slots(.25, distance=6., enemy_phase=.1)
    second[0].update(animation_internal_id=27032010, animation_a=27032010,
                     animation_b=27032010, animation_elapsed_seconds=.05)
    assert opponent.act(second, .25, runtime()) == (1, 0, 0)
    opponent.finalize_private_audit(.3)
    metadata = opponent.private_metadata()
    assert metadata['version'] == STATIONARY_R1_FOLLOWUP_MIXED_VERSION
    phases = metadata['mixed_schedule']['phase_history']
    assert [(item['phase'], item['started_at'], item['ended_at']) for item in phases] == [
        ('stationary', 0., .15), ('pursuit', .15, .3)]
    assert phases[1]['movement_requests'] == 3
    assert metadata['mixed_schedule']['private_only'] is True
    assert metadata['r1_followup']['observed_first_attacks'] == metadata['r1_followup']['observed_second_hits'] == 1


def test_reengage_pursuit_suppresses_far_first_r1_until_observed_close_reentry():
    config = StationaryR1FollowupReengageConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.),
                                                blank_probability=0., stationary_phase_s=(5., 5.))
    opponent = FrozenOpponent(STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    # Enter pursuit at a controlled stationary boundary.  A due first R1 is
    # suppressed while far, rather than being retried after the old random
    # 1.5--3 s pursuit duration.
    opponent._reengage_phase_deadline = .1
    assert opponent.act(slots(.1, distance=6.), .1, runtime()) == (1, 0, 0)
    assert opponent.act(slots(.15, distance=6.), .15, runtime()) == (1, 0, 0)
    schedule = opponent.private_metadata()['reengage_schedule']
    assert schedule['phase_history'][-1]['phase'] == 'pursuit'
    assert schedule['phase_history'][-1]['ended_at'] is None
    # Only an observed close position returns to a stationary R1 period.
    assert opponent.act(slots(.2, distance=1.5), .2, runtime()) == (0, 0, 2)
    assert opponent.private_metadata()['version'] == STATIONARY_R1_FOLLOWUP_REENGAGE_VERSION


def test_reengage_keeps_observed_first_r1_followup_across_pursuit_transition():
    config = StationaryR1FollowupReengageConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.),
                                                blank_probability=0., stationary_phase_s=(5., 5.))
    opponent = FrozenOpponent(STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    assert opponent.act(slots(.1, distance=6., enemy_phase=.1), .1, runtime()) == (0, 0, 2)
    opponent._reengage_phase_deadline = .15
    assert opponent.act(slots(.15, distance=6., enemy_phase=.5), .15, runtime()) == (1, 0, 0)
    # This is the already observed R1's measured follow-up, not a new far R1.
    assert opponent.act(slots(.2, distance=6., enemy_phase=.75), .2, runtime()) == (1, 0, 2)
    audit = opponent.private_metadata()
    assert audit['r1_followup']['followup_requests'] == 1
    assert 'survives a private pursuit transition' in audit['r1_followup']['second_request_geometry']


def test_reengage_far_window_is_private_diagnostic_not_pursuit_end_or_worker_fault():
    config = StationaryR1FollowupReengageConfig(start_delay_s=(.1, .1), pressure_interval_s=(1., 1.),
                                                blank_probability=0., stationary_phase_s=(5., 5.),
                                                pursuit_diagnostic_after_s=.2)
    opponent = FrozenOpponent(STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE, FakeFrames(), config=config)
    opponent.reset(7, 0.)
    opponent._reengage_phase_deadline = .1
    assert opponent.act(slots(.1, distance=6.), .1, runtime()) == (1, 0, 0)
    assert opponent.act(slots(.31, distance=6.), .31, runtime()) == (1, 0, 0)
    schedule = opponent.private_metadata()['reengage_schedule']
    assert schedule['not_reached_within_window'] is True
    assert schedule['phase_history'][-1]['phase'] == 'pursuit'
    assert schedule['phase_history'][-1]['ended_at'] is None


@pytest.mark.parametrize('options', [
    {'light_animation_ids': (27032010,)}, {'first_attack_observation_timeout_s': .09},
    {'second_hit_observation_timeout_s': float('nan')},
])
def test_pressure_r1_followup_rejects_unmeasured_source_or_invalid_timeout(options):
    with pytest.raises(ValueError):
        PressureR1FollowupConfig(**options)


def test_spacing_only_punishes_after_all_observed_attack_segments():
    opponent = FrozenOpponent("spacing_punish", FakeFrames())
    opponent.reset(11, 0.)
    # The quiet gap before a second hit is not the end of the attack.
    assert opponent.act(slots(1., enemy_phase=.5), 1., runtime()) == (3, 0, 0)
    assert opponent.act(slots(1.05, enemy_phase=.75), 1.05, runtime())[2] == 2
    unknown_clock = slots(2.5, enemy_phase=.8)
    unknown_clock[1]["animation_clock_observed"] = False
    assert opponent.act(unknown_clock, 2.5, runtime()) == (3, 0, 0)


def test_private_plan_is_not_returned_or_read_from_injected_future_fields():
    original = FrozenOpponent("delay_mix", FakeFrames())
    injected = FrozenOpponent("delay_mix", FakeFrames())
    original.reset(29, 0.)
    injected.reset(29, 0.)
    intervals, last_light = [], None
    for tick in range(1, 1001):
        now = tick * .05
        raw, control = slots(now), runtime()
        extra, extra_control = deepcopy(raw), deepcopy(control)
        extra[1].update(future_action=2, learner_seed=9434, planned_attack_at=now)
        extra_control.update(learner_next_action=[0, 0, 2], seed=987)
        before_raw, before_control = deepcopy(extra), deepcopy(extra_control)
        action = original.act(raw, now, control)
        assert injected.act(extra, now, extra_control) == action
        assert extra == before_raw and extra_control == before_control
        assert isinstance(action, tuple) and len(action) == 3 and all(type(value) is int for value in action)
        if action[2] == 2:
            if last_light is not None:
                intervals.append(now - last_light)
            last_light = now
    assert any(.65 - 1e-9 <= interval <= 1.0 for interval in intervals)
    assert any(interval >= 1.3 for interval in intervals)
    metadata = original.private_metadata()
    assert metadata["seed"] == 29 and metadata["style"] == "delay_mix" and metadata["live_calibrated"] is False
    assert "next_attack_at" not in metadata and "rng_state" not in metadata


def test_reset_reproduces_frozen_script_and_runtime_disable_returns_none():
    opponent = FrozenOpponent("pressure", FakeFrames())

    def trace():
        opponent.reset(47, 0.)
        return [opponent.act(slots(tick * .05), tick * .05, runtime()) for tick in range(1, 201)]

    assert trace() == trace()
    assert opponent.act(slots(10.05, 6.), 10.05, {**runtime(), "enabled": False}) == NONE
    stale = slots(10.05, 6.)
    assert opponent.act(stale, 10.2, runtime()) == NONE


def test_defense_blank_consumes_one_opportunity_not_one_control_tick():
    config = DefenseRandomLightConfig(start_delay_s=(.1,.1), defense_interval_s=(1.,1.), blank_probability=1.)
    opponent = FrozenOpponent('defense_random_light',FakeFrames(),config=config)
    opponent.reset(7,0.)
    for tick in range(1,22):
        now = tick*.05
        assert opponent.act(slots(now),now,runtime()) == NONE
    metadata = opponent.private_metadata()
    assert (metadata['attempted_opportunities'],metadata['blank_opportunities'],metadata['requested_lights']) == (1,1,0)
    assert opponent.act(slots(1.1),1.1,runtime()) == NONE
    assert opponent.private_metadata()['attempted_opportunities'] == 2
    # Large delay consumes only one opportunity, with no catch-up loop.
    assert opponent.act(slots(50.),50.,runtime()) == NONE
    assert opponent.private_metadata()['attempted_opportunities'] == 3


def test_defense_waits_for_geometry_and_mechanical_availability_then_advances():
    config = DefenseRandomLightConfig(start_delay_s=(.1,.1),defense_interval_s=(1.,1.),blank_probability=0.)
    opponent = FrozenOpponent('defense_random_light',FakeFrames(),config=config)
    opponent.reset(7,0.)
    assert opponent.act(slots(1.,6.),1.,runtime()) == (1,0,0)
    assert opponent.private_metadata()['attempted_opportunities'] == 0
    blocked = {**runtime(),'pending':{'light':'existing'}}
    assert opponent.act(slots(1.05),1.05,blocked) == NONE
    assert opponent.private_metadata()['attempted_opportunities'] == 0
    assert opponent.act(slots(1.1),1.1,runtime()) == (0,0,2)
    assert opponent.act(slots(1.15),1.15,runtime()) == NONE
    assert opponent.private_metadata()['requested_lights'] == 1


@pytest.mark.parametrize('options', [
    {'blank_probability':True}, {'blank_probability':float('nan')}, {'blank_probability':1.01},
    {'defense_interval_s':(0.,1.)}, {'defense_interval_s':(2.,1.)},
])
def test_defense_rejects_invalid_frozen_configuration(options):
    with pytest.raises(ValueError):
        DefenseRandomLightConfig(**options)


def test_defense_rng_and_counts_repeat_without_reading_future_fields():
    pair = [FrozenOpponent('defense_random_light',FakeFrames()) for _ in range(2)]
    for opponent in pair:
        opponent.reset(29,0.)
    for tick in range(1,401):
        now=tick*.05
        raw, control = slots(now),runtime()
        extra, extra_control = deepcopy(raw),deepcopy(control)
        extra[1].update(future_action=2,learner_seed=123,planned_attack_at=now)
        extra_control['learner_next_action']=[0,0,1]
        assert pair[0].act(raw,now,control) == pair[1].act(extra,now,extra_control)
    assert pair[0].private_metadata() == pair[1].private_metadata()
    metadata=pair[0].private_metadata()
    assert metadata['attempted_opportunities'] == metadata['blank_opportunities']+metadata['requested_lights']
    assert metadata['blank_opportunities'] > 0 and metadata['requested_lights'] > 0
    assert 'next_attack_at' not in metadata and 'rng_state' not in metadata


@pytest.mark.parametrize('style,digest,rng_index,lights', [
    ('pressure','24c8e76072a428ed9f67523c9f7f04c37d462c857153a7c7db38c433fc59d9e5',58,28),
    ('spacing_punish','990f4105b85f0b283dcc2b83add670e503940f5b705b23bd5004756ce884549f',60,29),
    ('delay_mix','176f0b5bbd4f67cebcc91235efcc7029d3ebae98f5828cdb28a6edec13d7f540',74,27),
])
def test_existing_styles_match_pre_extension_action_and_rng_fixture(style,digest,rng_index,lights):
    """Digests captured before adding defense_random_light; CPU pure fixture."""
    import hashlib
    import json
    opponent=FrozenOpponent(style,FakeFrames());opponent.reset(729,0.)
    trace=[]
    for tick in range(1,801):
        now=tick*.05
        raw=slots(now,distance=6. if tick%90<20 else 1.2,enemy_phase=.8 if tick%60>15 else .4)
        state=runtime()
        if tick%23<4:
            state['pending']={'light':'pending'}
        trace.append(opponent.act(raw,now,state))
    assert hashlib.sha256(json.dumps(trace).encode()).hexdigest() == digest
    assert opponent._rng.getstate()[1][-1] == rng_index
    assert opponent.private_metadata()['requested_lights'] == lights
    assert opponent.private_metadata()['version'] == 'frozen-opponents-v1'
    assert 'blank_probability' not in opponent.private_metadata()['config']


def test_v2_shared_animation_keeps_exact_old_actions_and_rng():
    old=FrozenOpponent('spacing_punish',FakeFrames())
    new=FrozenOpponent(SPACING_V2_STYLE,FakeFrames())
    for opponent in (old,new):opponent.reset(729,0.)
    for tick in range(1,801):
        now=tick*.05
        raw=slots(now,distance=6. if tick%90<20 else 1.2,enemy_phase=.8 if tick%60>15 else .4)
        control=runtime()
        if tick%23<4:control['pending']={'light':'pending'}
        assert old.act(raw,now,control)==new.act(raw,now,control)
        assert old._rng.getstate()==new._rng.getstate()
    old_config=old.private_metadata()['config'];new_config=new.private_metadata()['config']
    assert {k for k in old_config if old_config[k]!=new_config[k]}=={'light_animation_ids','light_mapping_evidence'}
    assert new.private_metadata()['version']==SPACING_V2_VERSION
    assert new.private_metadata()['recovery_scope']['live_v2_calibrated'] is False


def test_v2_only_expands_real_known_light_recovery_with_same_final_segment_gate():
    from pathlib import Path
    from pvpbot2.frame_data import FrameData
    frames=FrameData.load(Path(__file__).resolve().parents[1]/'data/frame_data')
    old=FrozenOpponent('spacing_punish',frames)
    new=FrozenOpponent(SPACING_V2_STYLE,frames)
    for aid in SPACING_V2_LIGHT_IDS:
        description=frames.describe(aid,0.)
        end=max(w['end_seconds'] for w in description['attack_windows'])
        sample=slots(1.,enemy_phase=end-.001)[1]
        sample.update(animation_internal_id=aid,animation_a=aid)
        assert not new._observed_light_recovery(sample)
        sample['animation_elapsed_seconds']=end
        assert new._observed_light_recovery(sample)
        assert old._observed_light_recovery(sample)==(aid==27032000)
    # No numeric ID-range inference beyond the seven measured entries.
    sample.update(animation_internal_id=27032060,animation_a=27032060)
    assert not new._observed_light_recovery(sample)


@pytest.mark.parametrize('case', ['between_segments','unknown_animation','unknown_attack',
    'no_windows','projectile','projectile_history','bad_endpoint','unknown_clock','public_mismatch'])
def test_v2_unknown_multisegment_gap_and_projectiles_do_not_trigger_punish(case):
    description=FakeFrames().describe(27032000,0.)
    class Table:
        version='fixture'
        def describe(self,*args):return description
    opponent=FrozenOpponent(SPACING_V2_STYLE,Table());opponent.reset(7,0.)
    sample=slots(1.,enemy_phase=.8)
    sample[1].update(animation_internal_id=27032010,animation_a=27032010)
    if case=='between_segments':sample[1]['animation_elapsed_seconds']=.5
    if case=='unknown_animation':description['animation_known']=False
    if case=='unknown_attack':description['attacks_known']=False
    if case=='no_windows':description['attack_windows']=[]
    if case=='projectile':description['bullet_spawn_windows']=[{'start_seconds':.1}]
    if case=='projectile_history':description['bullet_spawn_history']=[{'start_seconds':.1}]
    if case=='bad_endpoint':description['attack_windows'][1]['end_seconds']=float('nan')
    if case=='unknown_clock':sample[1]['animation_clock_observed']=False
    if case=='public_mismatch':sample[1]['animation_a']=0
    assert opponent.act(sample,1.,runtime())==(3,0,0)


def test_v2_certificate_refs_match_existing_bytes_and_arbitrary_scope_is_rejected():
    import hashlib
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    metadata=FrozenOpponent(SPACING_V2_STYLE,FakeFrames()).private_metadata()['recovery_scope']
    for ref in metadata['evidence_refs']:
        assert hashlib.sha256((root/ref['path']).read_bytes()).hexdigest()==ref['sha256']
    with pytest.raises(ValueError,match='exact observed'):
        FrozenOpponent(SPACING_V2_STYLE,FakeFrames(),config=FrozenOpponentConfig(light_animation_ids=(27032010,)))
