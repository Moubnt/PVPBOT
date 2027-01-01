"""Pure mobile mixed-hands paper tests; no game, node, or scheduler is started."""
from collections import Counter

import pytest

from pvpbot2.frozen_opponents import (
    CLOSE_MIXED_ATTACKS_STYLE,
    CLOSE_MIXED_HANDS_MOBILE_STYLE,
    CLOSE_MIXED_HANDS_MOBILE_VERSION,
    CloseMixedAttacksConfig,
    CloseMixedHandsMobileConfig,
    FrozenOpponent,
    ScriptedAction,
)
from tests.test_frozen_opponents import FakeFrames, runtime, slots


def make(seed=81):
    paper = FrozenOpponent(
        CLOSE_MIXED_HANDS_MOBILE_STYLE,
        FakeFrames(),
        config=CloseMixedHandsMobileConfig(start_delay_s=(.01, .01), inter_action_s=(.35, .35)),
    )
    paper.reset(seed, 0.)
    return paper


def standing(now, distance=1.1):
    value = slots(now, distance=distance)
    value[0].update(animation_internal_id=2000000, animation_a=2000000, animation_b=2000000)
    return value


def held_runtime(*keys):
    value = runtime()
    value["held"] = list(keys)
    return value


@pytest.mark.parametrize("family, expected", [
    ("blank", ScriptedAction()),
    ("r1_single", ScriptedAction(tactic=2)),
    ("r1_pair", ScriptedAction(tactic=2)),
    ("left_hand_tap", ScriptedAction(script_key="guard")),
    ("r2_tap", ScriptedAction(tactic=3)),
    ("r2_hold", ScriptedAction(script_key="heavy", script_duration_s=1.6)),
    ("run_r1", ScriptedAction(direction=1, sprint=1)),
    ("run_r2", ScriptedAction(direction=1, sprint=1)),
    ("roll_r1", ScriptedAction(direction=1, tactic=1)),
    ("crouch_r1", ScriptedAction(script_key="crouch")),
    ("backstep_r1", ScriptedAction(tactic=1)),
])
def test_mobile_bag_families_reuse_only_existing_bounded_sequences(family, expected):
    paper = make()
    paper._close_bag = [family]
    assert paper.act(standing(.01), .01, runtime()) == expected


def test_mobile_bag_is_high_pressure_but_has_blank_and_exact_weights():
    paper = make()
    actual = Counter(paper._close_take_family() for _ in range(14))
    assert actual == Counter({"r1_single": 2, "r1_pair": 2, "left_hand_tap": 2,
                              "r2_tap": 1, "r2_hold": 1, "run_r1": 1, "run_r2": 1,
                              "roll_r1": 1, "crouch_r1": 1, "backstep_r1": 1, "blank": 1})
    metadata = paper.private_metadata()
    assert paper.version == CLOSE_MIXED_HANDS_MOBILE_VERSION
    assert metadata["close_mixed_hands_mobile"]["private_only"] is True
    assert metadata["close_mixed_hands_mobile"]["total_entries_per_bag"] == 14
    assert metadata["close_mixed_hands_mobile"]["allowed_run_animation_ids"] == [2020210, 10020210]
    assert metadata["close_mixed_attacks"]["candidate_observation_ids"] == {}
    assert "27032000" not in str(metadata["close_mixed_hands_mobile"])


def test_stationary_pair_waits_for_distinct_observed_body_then_emits_one_second_light():
    paper = make()
    paper._close_bag = ["r1_pair"]
    assert paper.act(standing(.01), .01, runtime()) == ScriptedAction(tactic=2)

    first_body = standing(.10)
    first_body[0].update(animation_internal_id=771001, animation_a=771001,
                          animation_b=771001, animation_elapsed_seconds=.02)
    assert paper.act(first_body, .10, runtime()) == ScriptedAction()
    at_delay = standing(.30)
    at_delay[0].update(animation_internal_id=771001, animation_a=771001,
                        animation_b=771001, animation_elapsed_seconds=.22)
    assert paper.act(at_delay, .30, runtime()) == ScriptedAction()
    ready = standing(.36)
    ready[0].update(animation_internal_id=771001, animation_a=771001,
                    animation_b=771001, animation_elapsed_seconds=.28)
    assert paper.act(ready, .36, runtime()) == ScriptedAction(tactic=2)

    second_body = standing(.42)
    second_body[0].update(animation_internal_id=771002, animation_a=771002,
                           animation_b=771002, animation_elapsed_seconds=.02)
    assert paper.act(second_body, .42, runtime()) == ScriptedAction()
    audit = paper.private_metadata()["close_mixed_attacks"]
    assert audit["planned_input_counts"] == {"r1_pair": 1}
    assert audit["observed_local_animation_counts"] == {771001: 1, 771002: 1}
    assert [row["stage"] for row in audit["plan_and_observation_audit"] if row["event"] == "planned_input"] == [
        "mobile_pair_first", "mobile_pair_second"]


def test_completed_or_timed_out_standing_plan_returns_to_distance_pursuit():
    paper = make()
    paper._close_bag = ["r1_single"]
    assert paper.act(standing(.01), .01, runtime()) == ScriptedAction(tactic=2)
    observed = standing(.10, distance=2.)
    observed[0].update(animation_internal_id=772001, animation_a=772001,
                       animation_b=772001, animation_elapsed_seconds=.02)
    assert paper.act(observed, .10, runtime()) == ScriptedAction()
    assert paper.act(standing(.15, distance=2.), .15, runtime()) == ScriptedAction(direction=1, sprint=1)

    timeout = make()
    timeout._close_bag = ["r1_single"]
    assert timeout.act(standing(.01), .01, runtime()) == ScriptedAction(tactic=2)
    assert timeout.act(standing(1.22, distance=2.), 1.22, runtime()) == ScriptedAction()
    assert timeout.act(standing(1.27, distance=2.), 1.27, runtime()) == ScriptedAction(direction=1, sprint=1)
    assert timeout.private_metadata()["close_mixed_attacks"]["no_observed_body_before_deadline"] == {"r1_single": 1}


def test_mobile_default_fast_opening_uses_the_initial_aligned_standing_window_before_chase():
    config = CloseMixedHandsMobileConfig(start_delay_s=(.05, .05), inter_action_s=(.35, .35))
    paper = FrozenOpponent(CLOSE_MIXED_HANDS_MOBILE_STYLE, FakeFrames(), config=config)
    paper.reset(81, 0.)
    paper._close_bag = ["r1_single"]
    assert CloseMixedHandsMobileConfig().start_delay_s == (.02, .10)
    assert paper.act(standing(.04, distance=.95), .04, runtime()) == ScriptedAction()
    # The active close window is enough to draw a normal private family; it
    # must not begin a chase merely because the old inherited delay was long.
    assert paper.act(standing(.06, distance=.95), .06, runtime()) == ScriptedAction(tactic=2)
    metadata = paper.private_metadata()["close_mixed_hands_mobile"]
    assert metadata["opening_delay_s"] == [.05, .05]


def test_mobile_far_chase_requires_observed_1p4_second_space_hold_then_release_and_standing():
    paper = make()
    paper._close_bag = ["r1_single"]
    far = standing(.10, distance=3.)
    assert paper.act(far, .10, runtime()) == ScriptedAction(direction=1, sprint=1)

    # The physical hold, rather than the first request, starts the calibrated
    # duration.  Arrival near the learner does not shorten it.
    held_far = standing(.15, distance=3.)
    assert paper.act(held_far, .15, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    held_near_short = standing(1.54, distance=1.10)
    assert paper.act(held_near_short, 1.54, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    held_near_ready = standing(1.55, distance=1.10)
    assert paper.act(held_near_ready, 1.55, held_runtime("w", "space")) == ScriptedAction(sprint=2)

    # Release completion receives its own observed frame.  A running body
    # still cannot open a close family, and no Light shares the release tick.
    running_after_release = standing(1.60, distance=1.10)
    running_after_release[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    assert paper.act(running_after_release, 1.60, runtime()) == ScriptedAction()
    assert paper.act(running_after_release, 1.65, runtime()) == ScriptedAction()
    # A small retreat after release keeps exactly one earned close admission;
    # it is bounded at 1.35m and still needs a fresh standing body.
    assert paper.act(standing(1.70, distance=1.28), 1.70, runtime()) == ScriptedAction(tactic=2)

    audit = paper.private_metadata()["close_mixed_attacks"]["plan_and_observation_audit"]
    release = next(row for row in audit if row["event"] == "mobile_chase_release_requested")
    assert release["observed_hold_s"] >= 1.40
    assert [row["event"] for row in audit[:4]] == [
        "mobile_chase_started", "mobile_chase_space_observed", "mobile_chase_release_requested",
        "mobile_chase_release_observed"]




def test_mobile_chase_submits_one_reviewed_running_attack_before_release_and_waits_for_body():
    paper = make()
    # A normal far decision starts one physical W+Space chase; it does not
    # consume/reorder the standing bag.
    assert paper.act(standing(.10, distance=3.), .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    running = standing(.15, distance=2.0)
    running[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    attack = paper.act(running, .15, held_runtime("w", "space"))
    assert attack.direction == 1 and attack.sprint == 1 and attack.tactic in {2, 3}
    pending = paper._close_pending
    assert pending["stage"] == "mobile_running_attack"
    assert pending["family"] in {"pursuit_run_r1", "pursuit_run_r2"}

    # A running attack never falls into generic stale-Space cleanup.  It holds
    # until a later local body is observed, then still emits no release here.
    assert paper.act(running, .20, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    observed = standing(.25, distance=2.0)
    observed[0].update(animation_internal_id=26030000, animation_a=26030000, animation_b=26030000)
    assert paper.act(observed, .25, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    # This pending attempt cannot repeat every control tick.  Its observed
    # body releases only the per-attempt guard; the existing .35s schedule
    # still prevents an immediate second request.
    assert paper.act(observed, .30, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    later_running = standing(.61, distance=2.0)
    later_running[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    second = paper.act(later_running, .61, held_runtime("w", "space"))
    assert second.direction == 1 and second.sprint == 1 and second.tactic in {2, 3}
    audit = paper.private_metadata()["close_mixed_attacks"]
    assert sum(audit["planned_input_counts"].get(family, 0)
               for family in ("pursuit_run_r1", "pursuit_run_r2")) == 2
    assert audit["observed_local_animation_counts"] == {26030000: 1}
    assert paper._close_bag == []


def test_mobile_chase_running_attack_timeout_reopens_only_after_cooldown():
    paper = make()
    assert paper.act(standing(.10, distance=3.), .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    running = standing(.15, distance=2.)
    running[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    assert paper.act(running, .15, held_runtime("w", "space")).tactic in {2, 3}
    # No new body: the one pending plan times out at 1.35.  It keeps the run
    # and only reopens the guard; the 0.35s normal cooldown remains in force.
    timed_out = standing(1.36, distance=2.)
    timed_out[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    assert paper.act(timed_out, 1.36, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    cooling = standing(1.60, distance=2.)
    cooling[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    assert paper.act(cooling, 1.60, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    retry_at = standing(1.72, distance=2.)
    retry_at[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    retry = paper.act(retry_at, 1.72, held_runtime("w", "space"))
    assert retry.direction == 1 and retry.sprint == 1 and retry.tactic in {2, 3}
    audit = paper.private_metadata()["close_mixed_attacks"]
    assert audit["no_observed_body_before_deadline"]
    assert any(row["event"] == "mobile_chase_running_attack_resolved" and row["resolution"] == "timeout"
               for row in audit["plan_and_observation_audit"])


def test_mobile_chase_running_attack_keeps_facing_and_range_admission_exact():
    paper = make()
    assert paper.act(standing(.10, distance=3.), .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    too_far = standing(.15, distance=2.21)
    too_far[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    assert paper.act(too_far, .15, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    assert paper._close_pending is None

    side = make()
    assert side.act(standing(.10, distance=3.), .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    side_on = standing(.15, distance=2.)
    side_on[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210,
                      facing_x=0., facing_z=1.)
    assert side.act(side_on, .15, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    assert side._close_pending is None


def test_mobile_arrival_commit_does_not_admit_a_remote_plan_or_survive_its_short_window():
    paper = make()
    paper._close_bag = ["r1_single"]
    paper._mobile_arrival_commit = {"deadline": 1.90}
    assert paper.act(standing(1.70, distance=1.36), 1.70, runtime()) == ScriptedAction(direction=1, sprint=1)
    assert paper._mobile_arrival_commit is None

    expired = make()
    expired._close_bag = ["r1_single"]
    expired._mobile_arrival_commit = {"deadline": 1.60}
    assert expired.act(standing(1.70, distance=1.28), 1.70, runtime()) == ScriptedAction(direction=1, sprint=1)
    assert expired._mobile_arrival_commit is None


def test_mobile_chase_never_adds_space_while_a_combat_key_is_still_pending():
    paper = make()
    blocked = runtime()
    blocked["pending"] = {"heavy": {"request_id": "already-scheduled"}}
    assert paper.act(standing(.10, distance=3.), .10, blocked) == ScriptedAction()


@pytest.mark.parametrize("run_id", (2020210, 10020210))
def test_mobile_run_attack_accepts_only_the_two_reviewed_f02_or_f10_run_bodies(run_id):
    paper = make()
    paper._close_bag = ["run_r1"]
    assert paper.act(standing(.10), .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    running = standing(.15)
    running[0].update(animation_internal_id=run_id, animation_a=run_id, animation_b=run_id)
    assert paper.act(running, .15, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    running_at_attack = standing(1.40)
    running_at_attack[0].update(animation_internal_id=run_id, animation_a=run_id, animation_b=run_id)
    attack = paper.act(running_at_attack, 1.40, held_runtime("w", "space"))
    assert attack == ScriptedAction(direction=1, sprint=1, tactic=2)
    # The mobile variant keeps its running request alive for body evidence;
    # generic stale-Space cleanup must not immediately shorten this run.
    assert paper.act(running_at_attack, 1.45, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    assert paper.private_metadata()["close_mixed_attacks"]["plan_and_observation_audit"][-1]["baseline_animation"] == run_id


def test_mobile_does_not_restore_f10_standing_hardcode_or_expand_legacy_run_ids():
    mobile = make()
    mobile._close_bag = ["r1_single"]
    assert mobile.act(slots(.10, distance=1.1), .10, runtime()) == ScriptedAction()

    mobile._close_bag = ["run_r2"]
    assert mobile.act(standing(.20), .20, runtime()) == ScriptedAction(direction=1, sprint=1)
    unreviewed = standing(.25)
    unreviewed[0].update(animation_internal_id=2020200, animation_a=2020200, animation_b=2020200)
    assert mobile.act(unreviewed, .25, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    unreviewed_later = standing(1.50)
    unreviewed_later[0].update(animation_internal_id=2020200, animation_a=2020200, animation_b=2020200)
    assert mobile.act(unreviewed_later, 1.50, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)

    legacy = FrozenOpponent(CLOSE_MIXED_ATTACKS_STYLE, FakeFrames(),
                            config=CloseMixedAttacksConfig(start_delay_s=(.01, .01), inter_action_s=(.35, .35)))
    legacy.reset(91, 0.)
    legacy._close_bag = ["run_r1"]
    f10_standing = slots(.10, distance=1.)
    f10_standing[0].update(animation_internal_id=10000000, animation_a=10000000, animation_b=10000000)
    assert legacy.act(f10_standing, .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    old_f02 = slots(.15)
    old_f02[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    assert legacy.act(old_f02, .15, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    old_f02_later = slots(1.40)
    old_f02_later[0].update(animation_internal_id=2020210, animation_a=2020210, animation_b=2020210)
    assert legacy.act(old_f02_later, 1.40, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)


@pytest.mark.parametrize("field, value", [
    ("r1_pair_total_per_bag", 1), ("run_r2_total_per_bag", 2),
    ("blank_total_per_bag", 0), ("pair_followup_delay_s", .01),
    ("allowed_run_animation_ids", (2020210,)),
    ("chase_sprint_min_hold_s", 1.39),
    ("chase_arrival_commit_distance", 1.34),
    ("chase_arrival_commit_s", .39),
    ("chase_running_attack_distance", 2.19),
])
def test_mobile_config_rejects_unreviewed_distribution_or_pair_timing(field, value):
    with pytest.raises(ValueError):
        CloseMixedHandsMobileConfig(**{field: value})
