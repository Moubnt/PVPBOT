"""Pure f12 two-hand greatsword mobile paper tests; no game or scheduler starts."""
from collections import Counter

import pytest

from pvpbot2.frozen_opponents import (
    CLOSE_MIXED_HANDS_MOBILE_STYLE,
    CLOSE_MIXED_HANDS_MOBILE_VERSION,
    TWOHAND_GREATSWORD_MOBILE_STYLE,
    TWOHAND_GREATSWORD_MOBILE_VERSION,
    CloseMixedHandsMobileConfig,
    FrozenOpponent,
    ScriptedAction,
    TwohandGreatswordMobileConfig,
)
from tests.test_frozen_opponents import FakeFrames, runtime, slots


def make(seed=313):
    paper = FrozenOpponent(
        TWOHAND_GREATSWORD_MOBILE_STYLE, FakeFrames(),
        config=TwohandGreatswordMobileConfig(start_delay_s=(.01, .01), inter_action_s=(.35, .35)),
    )
    paper.reset(seed, 0.)
    return paper


def standing(now, distance=1.1):
    value = slots(now, distance=distance)
    value[0].update(animation_internal_id=12000000, animation_a=12000000, animation_b=12000000)
    return value


def held_runtime(*keys):
    value = runtime()
    value["held"] = list(keys)
    return value


@pytest.mark.parametrize("family, expected", [
    ("blank", ScriptedAction()),
    ("r1_single", ScriptedAction(tactic=2)),
    ("r1_pair", ScriptedAction(tactic=2)),
    ("r2_tap", ScriptedAction(tactic=3)),
    ("r2_hold", ScriptedAction(script_key="heavy", script_duration_s=1.6)),
    ("run_r1", ScriptedAction(direction=1, sprint=1)),
    ("run_r2", ScriptedAction(direction=1, sprint=1)),
    ("roll_r1", ScriptedAction(direction=1, tactic=1)),
    ("crouch_r1", ScriptedAction(script_key="crouch")),
    ("backstep_r1", ScriptedAction(tactic=1)),
])
def test_f12_mobile_bag_reuses_bounded_non_guard_input_sequences(family, expected):
    paper = make()
    paper._close_bag = [family]
    assert paper.act(standing(.01), .01, runtime()) == expected


def test_f12_mobile_bag_is_private_twelve_entry_mix_without_guard_or_jump():
    paper = make()
    actual = Counter(paper._close_take_family() for _ in range(12))
    assert actual == Counter({"r1_single": 2, "r1_pair": 2, "r2_tap": 1, "r2_hold": 1,
                              "run_r1": 1, "run_r2": 1, "roll_r1": 1, "crouch_r1": 1,
                              "backstep_r1": 1, "blank": 1})
    metadata = paper.private_metadata()
    assert paper.version == TWOHAND_GREATSWORD_MOBILE_VERSION
    scope = metadata["twohand_greatsword_mobile"]
    assert scope["private_only"] is True
    assert scope["total_entries_per_bag"] == 12
    assert scope["standing_animation_ids"] == [12000000]
    assert scope["allowed_run_animation_ids"] == [12020210]
    assert scope["observed_light_animation_ids"] == [26032000]
    assert scope["excluded_families"] == ["guard_or_left_hand_attack", "jump", "weapon_art", "projectile"]
    assert "left_hand_tap" not in scope["bag_weights"]
    assert "guard" not in str(scope["bag_weights"])
    assert metadata["close_mixed_attacks"]["candidate_observation_ids"]["running_readiness"] == [12020210]


def test_f12_mobile_run_entry_requires_only_static_reviewed_12020210_after_long_real_hold():
    paper = make()
    paper._close_bag = ["run_r1"]
    assert paper.act(standing(.10), .10, runtime()) == ScriptedAction(direction=1, sprint=1)

    running = standing(.15)
    running[0].update(animation_internal_id=12020210, animation_a=12020210, animation_b=12020210)
    assert paper.act(running, .15, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    at_attack = standing(1.40)
    at_attack[0].update(animation_internal_id=12020210, animation_a=12020210, animation_b=12020210)
    assert paper.act(at_attack, 1.40, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1, tactic=2)
    assert paper.act(at_attack, 1.45, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)

    old = make()
    old._close_bag = ["run_r1"]
    assert old.act(standing(.10), .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    unreviewed = standing(.15)
    unreviewed[0].update(animation_internal_id=10020210, animation_a=10020210, animation_b=10020210)
    assert old.act(unreviewed, .15, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)
    unreviewed_later = standing(1.40)
    unreviewed_later[0].update(animation_internal_id=10020210, animation_a=10020210, animation_b=10020210)
    assert old.act(unreviewed_later, 1.40, held_runtime("w", "space")) == ScriptedAction(direction=1, sprint=1)


def test_f12_mobile_chase_reuses_bounded_running_attack_without_releasing_space():
    paper = make()
    assert paper.act(standing(.10, distance=3.), .10, runtime()) == ScriptedAction(direction=1, sprint=1)
    running = standing(.15, distance=2.)
    running[0].update(animation_internal_id=12020210, animation_a=12020210, animation_b=12020210)
    attack = paper.act(running, .15, held_runtime("w", "space"))
    assert attack.direction == 1 and attack.sprint == 1 and attack.tactic in {2, 3}
    assert paper._close_pending["stage"] == "mobile_running_attack"
    assert paper._close_pending["family"] in {"pursuit_run_r1", "pursuit_run_r2"}
    assert "guard" not in paper._close_pending


def test_f12_mobile_does_not_change_old_hands_mobile_style_or_use_old_standing_id():
    old = FrozenOpponent(CLOSE_MIXED_HANDS_MOBILE_STYLE, FakeFrames(), config=CloseMixedHandsMobileConfig())
    old.reset(313, 0.)
    assert old.version == CLOSE_MIXED_HANDS_MOBILE_VERSION
    old._close_bag = ["r1_single"]
    assert old.act(standing(.10), .10, runtime()) == ScriptedAction()


def test_f12_arrival_after_real_long_hold_releases_before_another_running_attack():
    paper = make()
    paper._mobile_chase = dict(started_at=0., space_held_since=.1,
                              release_requested=False, running_attack_submitted=False)
    running = standing(1.6, distance=1.)
    running[0].update(animation_internal_id=12020210, animation_a=12020210, animation_b=12020210)
    assert paper.act(running, 1.6, held_runtime('w', 'space')) == ScriptedAction(0, 2, 0)
    assert paper._close_pending is None
    assert paper.act(standing(1.65), 1.65, runtime()) == ScriptedAction()
    # A recovery longer than the old .4s may still reach a standing attack.
    paper._close_bag = ['r2_hold']
    attack = paper.act(standing(2.3, distance=1.7), 2.3, runtime())
    assert attack.script_key == 'heavy'
    assert attack.script_duration_s == 1.6


def test_f12_backstep_followup_requires_its_observed_right_attack_cancel():
    from pvpbot2.frame_data import FrameData
    paper = make()
    paper._frames = FrameData.load()
    paper._close_bag = ['backstep_r1']
    assert paper.act(standing(.01), .01, runtime()).tactic == 1
    early = standing(.10)
    early[0].update(animation_internal_id=12027010, animation_a=12027010,
                    animation_b=12027010, animation_elapsed_seconds=.05)
    assert paper.act(early, .10, runtime()).tactic == 0
    desc = paper._frames.describe(12027010)
    cancel = next(c['regular'] for c in desc['cancels'] if c['kind'] == 'RightAttack')
    ready = standing(.45)
    ready[0].update(animation_internal_id=12027010, animation_a=12027010,
                    animation_b=12027010, animation_elapsed_seconds=cancel['start_seconds']+.01)
    assert paper.act(ready, .45, runtime()).tactic == 2


@pytest.mark.parametrize("field, value", [
    ("standing_animation_ids", (10000000,)),
    ("allowed_run_animation_ids", (10020210,)),
    ("light_animation_ids", (27032000,)),
    ("r1_pair_total_per_bag", 1),
    ("blank_total_per_bag", 0),
    ("chase_sprint_min_hold_s", 1.39),
])
def test_f12_mobile_config_rejects_setup_or_distribution_expansion(field, value):
    with pytest.raises(ValueError):
        TwohandGreatswordMobileConfig(**{field: value})
