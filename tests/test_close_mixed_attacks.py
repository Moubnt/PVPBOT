import pytest
from collections import Counter
from dataclasses import asdict

from pvpbot2.frozen_opponents import (
    CLOSE_MIXED_ATTACKS_STYLE, CLOSE_MIXED_ATTACKS_VERSION, CloseMixedAttacksConfig,
    CLOSE_MIXED_RELEASE_FOCUS_STYLE, CLOSE_MIXED_RELEASE_FOCUS_VERSION, CloseMixedReleaseFocusConfig,
    CLOSE_MIXED_TIMING_FOCUS_STYLE, CLOSE_MIXED_TIMING_FOCUS_VERSION, CloseMixedTimingFocusConfig,
    FrozenOpponent, ScriptedAction,
)


class Frames:
    version = "synthetic-close-mixed"

    def describe(self, animation_id, phase):
        return {"animation_known": True, "attacks_known": True,
                "attack_windows": [{"end_seconds": .4}],
                "cancels": [{"kind": "RightAttack", "regular": {"start_seconds": .3, "end_seconds": 1.8}}],
                "bullet_spawn_windows": [], "bullet_spawn_history": []}


def slots(now, *, own_id=10000000, own_phase=.1, distance=1.0):
    base = dict(valid=True, sample_ended=now, hp=1000., max_hp=1000., position_y=0., position_z=0.,
                facing_z=0., animation_clock_observed=True, animation_duration_seconds=1.5,
                animation_elapsed_seconds=own_phase, animation_internal_id=own_id,
                animation_a=own_id, animation_b=own_id)
    return [{**base, "local_id": 1, "position_x": 0., "facing_x": 1., "locked": True,
             "lock_target_observed": True, "lock_target_handle": 2},
            {**base, "local_id": 2, "position_x": distance, "facing_x": -1.,
             "animation_internal_id": 10000000, "animation_a": 10000000, "animation_b": 10000000}]


def runtime(*, held=(), pending=None):
    return {"enabled": True, "fault_reason": None, "held": list(held), "pending": pending or {}}


def opponent():
    config = CloseMixedAttacksConfig(start_delay_s=(.01, .01), inter_action_s=(.35, .35))
    result = FrozenOpponent(CLOSE_MIXED_ATTACKS_STYLE, Frames(), config=config)
    result.reset(17, 0.)
    return result


def release_focus_opponent():
    config = CloseMixedReleaseFocusConfig(start_delay_s=(.01, .01), inter_action_s=(.35, .35))
    result = FrozenOpponent(CLOSE_MIXED_RELEASE_FOCUS_STYLE, Frames(), config=config)
    result.reset(17, 0.)
    return result


def timing_focus_opponent():
    config = CloseMixedTimingFocusConfig(start_delay_s=(.01, .01), inter_action_s=(.35, .35))
    result = FrozenOpponent(CLOSE_MIXED_TIMING_FOCUS_STYLE, Frames(), config=config)
    result.reset(17, 0.)
    return result


@pytest.mark.parametrize("factory", [opponent, release_focus_opponent, timing_focus_opponent])
@pytest.mark.parametrize("family, expected", [
    ("blank", (0, 0, 0, None)),
    ("r1_single", (0, 0, 2, None)),
    ("r1_followup", (0, 0, 2, None)),
    ("r2_tap", (0, 0, 3, None)),
    ("r2_hold", (0, 0, 0, "heavy")),
    ("run_r1", (1, 1, 0, None)),
    ("run_r2", (1, 1, 0, None)),
    ("roll_r1", (1, 0, 1, None)),
    ("backstep_r1", (0, 0, 1, None)),
    ("jump_r1", (0, 0, 0, "jump")),
    ("jump_r2", (0, 0, 0, "jump")),
    ("crouch_r1", (0, 0, 0, "crouch")),
])
def test_each_private_bag_family_has_one_bounded_real_input_plan(family, expected, factory):
    paper = factory()
    paper._close_bag = [family]
    decision = paper.act(slots(.1), .1, runtime())
    assert isinstance(decision, ScriptedAction)
    assert (decision.direction, decision.sprint, decision.tactic, decision.script_key) == expected
    assert paper.private_metadata()["close_mixed_attacks"]["planned_input_counts"].get(family, 0) == 1
    if family == "r2_hold":
        assert decision.script_duration_s == 1.6


def test_bag_visits_every_family_once_before_reshuffling():
    paper = opponent()
    families = {paper._close_take_family() for _ in range(12)}
    assert families == {"blank", "r1_single", "r1_followup", "r2_tap", "r2_hold", "run_r1", "run_r2",
                        "roll_r1", "backstep_r1", "jump_r1", "jump_r2", "crouch_r1"}
    assert paper._close_bag_cycles == 1


def test_release_focus_bag_keeps_all_families_once_and_has_six_r2_taps():
    paper = release_focus_opponent()
    families = [paper._close_take_family() for _ in range(17)]
    assert families.count("r2_tap") == 6
    assert {family for family in families if family != "r2_tap"} == {
        "blank", "r1_single", "r1_followup", "r2_hold", "run_r1", "run_r2", "roll_r1",
        "backstep_r1", "jump_r1", "jump_r2", "crouch_r1"}
    metadata = paper.private_metadata()
    assert paper.version == CLOSE_MIXED_RELEASE_FOCUS_VERSION
    assert metadata["close_mixed_release_focus"]["bag_weights"] == {"r2_tap": 6}
    assert metadata["config"]["r2_tap_total_per_bag"] == 6


@pytest.mark.parametrize("seed", [17, 91017, 91073])
def test_timing_focus_has_exact_21_entry_private_bags(seed):
    paper = timing_focus_opponent()
    paper.reset(seed, 0.)
    expected = Counter({family: 1 for family in (
        "blank", "r1_single", "r1_followup", "r2_tap", "r2_hold", "run_r1", "run_r2",
        "roll_r1", "backstep_r1", "jump_r1", "jump_r2", "crouch_r1")})
    expected.update(backstep_r1=5, run_r1=2, r2_tap=2)
    for cycle in range(1, 4):
        assert Counter(paper._close_take_family() for _ in range(21)) == expected
        assert paper._close_bag_cycles == cycle
        assert paper._close_bag == []
    metadata = paper.private_metadata()
    assert paper.version == CLOSE_MIXED_TIMING_FOCUS_VERSION
    assert metadata["close_mixed_timing_focus"]["bag_weights"] == {"backstep_r1": 6, "run_r1": 3, "r2_tap": 3}
    assert metadata["close_mixed_timing_focus"]["total_entries_per_bag"] == 21
    assert metadata["close_mixed_timing_focus"]["private_only"] is True


def test_timing_focus_preserves_every_base_configuration_default():
    config = asdict(CloseMixedTimingFocusConfig())
    for key in ("backstep_r1_total_per_bag", "run_r1_total_per_bag", "r2_tap_total_per_bag"):
        config.pop(key)
    assert config == asdict(CloseMixedAttacksConfig())


@pytest.mark.parametrize("field,value", [("backstep_r1_total_per_bag", 5), ("run_r1_total_per_bag", 4),
    ("r2_tap_total_per_bag", 6), ("r2_tap_total_per_bag", 3.0), ("backstep_r1_total_per_bag", True)])
def test_timing_focus_version_rejects_other_weights(field, value):
    with pytest.raises(ValueError, match="close_mixed_timing_focus_v1 requires"):
        CloseMixedTimingFocusConfig(**{field: value})


@pytest.mark.parametrize("config", [CloseMixedAttacksConfig(), CloseMixedReleaseFocusConfig()])
def test_timing_focus_rejects_old_config_type(config):
    with pytest.raises(ValueError, match="requires CloseMixedTimingFocusConfig"):
        FrozenOpponent(CLOSE_MIXED_TIMING_FOCUS_STYLE, Frames(), config=config)


@pytest.mark.parametrize("style,seed,expected", [
    (CLOSE_MIXED_ATTACKS_STYLE, 91017, "jump_r2 run_r1 r2_tap run_r2 r1_followup r1_single backstep_r1 jump_r1 blank crouch_r1 r2_hold roll_r1 backstep_r1 r1_followup jump_r2 roll_r1 jump_r1 run_r1 crouch_r1 blank run_r2 r2_tap r1_single r2_hold"),
    (CLOSE_MIXED_ATTACKS_STYLE, 91073, "r2_hold roll_r1 run_r2 backstep_r1 crouch_r1 jump_r2 r1_followup blank r2_tap run_r1 jump_r1 r1_single blank jump_r1 run_r1 r1_followup crouch_r1 roll_r1 backstep_r1 r2_hold run_r2 r2_tap r1_single jump_r2"),
    (CLOSE_MIXED_RELEASE_FOCUS_STYLE, 91017, "run_r2 r2_tap jump_r2 r2_tap r1_followup roll_r1 r2_tap r2_tap blank r2_tap r1_single r2_tap jump_r1 r2_hold crouch_r1 run_r1 backstep_r1 r2_tap r2_hold jump_r1 blank r2_tap crouch_r1 jump_r2 run_r2 roll_r1 r2_tap backstep_r1 r2_tap r1_followup run_r1 r1_single r2_tap r2_tap"),
    (CLOSE_MIXED_RELEASE_FOCUS_STYLE, 91073, "r2_tap jump_r1 r2_tap run_r1 crouch_r1 r2_hold r2_tap run_r2 r2_tap blank r2_tap backstep_r1 roll_r1 r2_tap jump_r2 r1_single r1_followup r2_tap blank r1_single crouch_r1 r2_tap jump_r2 r2_tap r2_tap run_r2 r2_tap jump_r1 r1_followup run_r1 backstep_r1 r2_tap r2_hold roll_r1"),
])
def test_original_uniform_and_release_focus_seed_sequences_remain_exact(style, seed, expected):
    paper = FrozenOpponent(style, Frames())
    paper.reset(seed, 0.)
    assert [paper._close_take_family() for _ in expected.split()] == expected.split()


def test_original_close_mixed_seed_family_sequence_is_unchanged_by_release_focus_style():
    paper = opponent()
    assert [paper._close_take_family() for _ in range(12)] == [
        "r2_hold", "run_r1", "crouch_r1", "r1_followup", "jump_r1", "blank",
        "run_r2", "r1_single", "r2_tap", "backstep_r1", "roll_r1", "jump_r2",
    ]


def test_followup_uses_only_measured_r1_window_and_records_actual_body_separately():
    paper = opponent()
    paper._close_bag = ["r1_followup"]
    assert paper.act(slots(.1), .1, runtime()).tactic == 2
    assert paper.act(slots(.15, own_id=27032000, own_phase=.15), .15, runtime()).tactic == 0
    followup = paper.act(slots(.8, own_id=27032000, own_phase=.75), .8, runtime())
    assert followup.tactic == 2
    assert paper.act(slots(.85, own_id=27032010, own_phase=.05), .85, runtime()).tactic == 0
    audit = paper.private_metadata()["close_mixed_attacks"]
    assert audit["observed_local_animation_counts"] == {27032000: 1, 27032010: 1}
    assert [row["stage"] for row in audit["plan_and_observation_audit"] if row["event"] == "planned_input"] == [
        "r1_first", "r1_second"]


def test_run_attack_requires_calibrated_observed_space_hold_then_releases_separately():
    paper = opponent()
    paper._close_bag = ["run_r1"]
    assert paper.act(slots(.1), .1, runtime()).sprint == 1
    early = paper.act(slots(.15, own_id=10020210), .15, runtime(held=("w", "space")))
    assert (early.direction, early.sprint, early.tactic) == (1, 1, 0)
    running = paper.act(slots(1.40, own_id=10020210), 1.40, runtime(held=("w", "space")))
    assert (running.direction, running.sprint, running.tactic) == (1, 1, 2)
    release = paper.act(slots(1.45, own_id=10020210, own_phase=.15), 1.45, runtime(held=("w", "space")))
    assert (release.direction, release.sprint, release.tactic) == (0, 2, 0)
    assert release.script_key is None


def test_running_timeout_never_sends_attack_and_backstep_is_direction_none_dodge():
    paper = opponent()
    paper._close_bag = ["run_r2"]
    assert paper.act(slots(.1), .1, runtime()).sprint == 1
    timeout = paper.act(slots(2.11, own_id=10020210), 2.11, runtime(held=("w", "space")))
    assert (timeout.direction, timeout.sprint, timeout.tactic) == (0, 2, 0)
    assert paper.private_metadata()["close_mixed_attacks"]["no_observed_body_before_deadline"] == {"run_r2": 1}

    backstep = opponent()
    backstep._close_bag = ["backstep_r1"]
    decision = backstep.act(slots(.1), .1, runtime())
    assert (decision.direction, decision.sprint, decision.tactic) == (0, 0, 1)


def test_roll_light_waits_for_observed_roll_phase_and_unknown_context_times_out_without_followup():
    paper = opponent()
    paper._close_bag = ["roll_r1"]
    assert paper.act(slots(.1), .1, runtime()).tactic == 1
    followup = paper.act(slots(.2, own_id=27110, own_phase=.4), .2, runtime())
    assert (followup.direction, followup.tactic) == (0, 2)

    absent = opponent()
    absent._close_bag = ["jump_r1"]
    assert absent.act(slots(.1), .1, runtime()).script_key == "jump"
    assert absent.act(slots(.9), .9, runtime()).tactic == 0
    audit = absent.private_metadata()["close_mixed_attacks"]
    assert audit["no_observed_body_before_deadline"] == {"jump_r1": 1}


def test_backstep_followup_waits_for_observed_right_attack_cancel():
    paper = opponent()
    paper._close_bag = ["backstep_r1"]
    initial = paper.act(slots(.1), .1, runtime())
    assert (initial.direction, initial.tactic) == (0, 1)
    assert paper.act(slots(.2, own_id=10027010, own_phase=.033), .2, runtime()).tactic == 0
    assert paper.act(slots(.47, own_id=10027010, own_phase=.31), .47, runtime()).tactic == 2
    paper.act(slots(.52, own_id=27032400, own_phase=.02), .52, runtime())
    assert 27032400 in paper.private_metadata()["close_mixed_attacks"]["observed_local_animation_counts"]


def test_plan_and_later_body_are_not_equated_or_public_api_data():
    paper = opponent()
    paper._close_bag = ["r2_hold"]
    decision = paper.act(slots(.1), .1, runtime())
    assert decision.script_key == "heavy"
    paper.act(slots(.2, own_id=987654, own_phase=.02), .2, runtime())
    audit = paper.private_metadata()["close_mixed_attacks"]
    assert audit["planned_input_counts"] == {"r2_hold": 1}
    assert audit["observed_local_animation_counts"] == {987654: 1}
    assert audit["candidate_observation_ids"]["standing_light_chain"][0] != 987654
    assert paper.version == CLOSE_MIXED_ATTACKS_VERSION


def test_heavy_hold_waits_through_its_own_bounded_duration_and_idle_restart_is_no_jump_entry():
    charged = opponent()
    charged._close_bag = ["r2_hold"]
    assert charged.act(slots(.1), .1, runtime()).script_key == "heavy"
    charged.act(slots(.9), .9, runtime())
    assert charged.private_metadata()["close_mixed_attacks"]["no_observed_body_before_deadline"] == {}
    charged.act(slots(2.95), 2.95, runtime())
    assert charged.private_metadata()["close_mixed_attacks"]["no_observed_body_before_deadline"] == {"r2_hold": 1}

    jumping = opponent()
    jumping._close_bag = ["jump_r1"]
    assert jumping.act(slots(.1), .1, runtime()).script_key == "jump"
    # Same-id idle phase restart is not an observed jump body and cannot emit R1.
    decision = jumping.act(slots(.15, own_phase=.01), .15, runtime())
    assert decision.tactic == 0
    assert jumping.private_metadata()["close_mixed_attacks"]["observed_local_animation_counts"] == {}
