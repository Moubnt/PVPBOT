import random
import time
from types import SimpleNamespace

import pytest

from pvpbot2.frozen_opponents import (FrozenOpponent, NONE, STYLES,
    STATIONARY_LIGHT_ROLL_STYLE, STATIONARY_LIGHT_ROLL_VERSION, STATIONARY_LIGHT_SPAM_STYLE)
from pvpbot2.input_runtime import ActionRequest, InputRuntime
from tests.test_frozen_opponents import FakeFrames, slots, runtime
from tests.test_input_runtime import FakeBackend, FakeLock, until


def make(seed=1931):
    opponent = FrozenOpponent(STATIONARY_LIGHT_ROLL_STYLE, FakeFrames())
    opponent.reset(seed, 0.)
    return opponent


def test_many_private_opportunities_have_reproducible_85_15_without_movement_or_timers():
    state = random.getstate()
    first, second = make(), make()
    counts = {1: 0, 2: 0}
    for index in range(10000):
        now = (index + 1) * .05
        current = slots(now, distance=99. if index % 2 else .7)
        current[0]["facing_x"] = -1.  # No facing threshold for requests.
        action = first.act(current, now, runtime())
        assert second.act(current, now, runtime()) == action
        assert action in ((0, 0, 2), (1, 0, 1))
        counts[action[2]] += 1
    assert .13 < counts[1] / 10000 < .17
    assert counts[1] + counts[2] == 10000
    audit = first.private_metadata()["stationary_light_roll"]
    assert audit["requested_rolls"] == counts[1]
    assert audit["requested_lights"] == counts[2]
    assert audit["attempted_opportunities"] == 10000
    assert not audit["distance_or_facing_gate"] and not audit["extra_schedule_delay"]
    assert random.getstate() == state
    first.reset(1931, 0.)
    assert first.private_metadata()["stationary_light_roll"]["attempted_opportunities"] == 0


@pytest.mark.parametrize("key", ["light", "heavy", "space"])
def test_pending_and_held_inputs_do_not_consume_random_opportunities(key):
    opponent, untouched = make(), make()
    assert opponent.act(slots(.05), .05, {**runtime(), "pending": {key: "existing"}}) == NONE
    held_action = opponent.act(slots(.1), .1, {**runtime(), "held": [key]})
    assert held_action == ((0, 2, 0) if key == "space" else NONE)
    assert opponent.act(slots(.15), .15, runtime()) == untouched.act(slots(.15), .15, runtime())
    assert opponent.private_metadata()["stationary_light_roll"]["attempted_opportunities"] == 1


@pytest.mark.parametrize("kind", ["invalid", "stale", "unknown_clock", "unknown_runtime", "disabled", "fault", "unlocked"])
def test_unreliable_observation_or_control_never_submits_new_tactic(kind):
    opponent = make()
    current, state = slots(.1), runtime()
    if kind == "invalid": current[0]["valid"] = False
    elif kind == "stale": current[0]["sample_ended"] = -.1
    elif kind == "unknown_clock": current[0]["animation_clock_observed"] = False
    elif kind == "unknown_runtime": state.pop("pending")
    elif kind == "disabled": state["enabled"] = False
    elif kind == "fault": state["fault_reason"] = "lease_expired"
    else: current[0]["locked"] = False
    assert opponent.act(current, .1, state) == NONE
    assert opponent.private_metadata()["stationary_light_roll"]["attempted_opportunities"] == 0


def test_roll_keeps_only_its_direction_during_pending_space_without_a_second_draw():
    opponent = make()
    opponent._rng = SimpleNamespace(random=lambda: .99)
    assert opponent.act(slots(.05), .05, runtime()) == (1, 0, 1)
    assert opponent.act(slots(.1), .1, {**runtime(), "pending": {"space": "roll"},
                                      "held": ["w", "space"]}) == (1, 0, 0)
    assert opponent.private_metadata()["stationary_light_roll"]["attempted_opportunities"] == 1
    opponent._rng = SimpleNamespace(random=lambda: 0.)
    assert opponent.act(slots(.15), .15, {**runtime(), "held": ["w"]}) == (0, 0, 2)


def test_owned_executor_applies_w_before_space_release_then_next_light_releases_w():
    backend = FakeBackend()
    executor = InputRuntime(backend, exclusive_lock=FakeLock(), heartbeat_timeout_s=1.)
    opponent = make()
    opponent._rng = SimpleNamespace(random=lambda: .99)
    executor.start()
    try:
        now = time.perf_counter()
        direction, sprint, tactic = opponent.act(slots(now), now, executor.snapshot())
        executor.submit(ActionRequest("new-style-roll", direction=direction, sprint=sprint, tactic=tactic))
        until(lambda: any(event[:2] == ("release", "space") for event in backend.events))
        assert backend.held == {"w"} and not executor.snapshot()["pending"]
        keys = [(event[0], event[1]) for event in backend.events]
        assert keys.index(("press", "w")) < keys.index(("press", "space")) < keys.index(("release", "space"))
        opponent._rng = SimpleNamespace(random=lambda: 0.)
        now = time.perf_counter()
        direction, sprint, tactic = opponent.act(slots(now), now, executor.snapshot())
        assert (direction, sprint, tactic) == (0, 0, 2)
        executor.submit(ActionRequest("new-style-light", direction=direction, sprint=sprint, tactic=tactic))
        until(lambda: any(event[:2] == ("release", "light") for event in backend.events))
        keys = [(event[0], event[1]) for event in backend.events]
        assert keys.index(("release", "space")) < keys.index(("release", "w")) < keys.index(("press", "light"))
    finally:
        executor.close("fixture_stop")
    assert not backend.held


def test_legacy_spam_and_all_style_registrations_stay_explicit():
    from pvpbot2.full_pvp_env import STYLES as LIVE_STYLES
    from scripts.game_worker import REACTIVE_STYLES, ReactiveFrozenScript
    from scripts.train_live import parser
    assert STATIONARY_LIGHT_ROLL_STYLE in STYLES and STATIONARY_LIGHT_ROLL_STYLE in LIVE_STYLES
    assert set(STYLES) == REACTIVE_STYLES
    args = parser().parse_args(["--opponent-styles", STATIONARY_LIGHT_ROLL_STYLE])
    assert args.opponent_styles == [STATIONARY_LIGHT_ROLL_STYLE]
    script = ReactiveFrozenScript(dict(style=STATIONARY_LIGHT_ROLL_STYLE, seed=1), 0., FakeFrames())
    assert script.policy_version == STATIONARY_LIGHT_ROLL_VERSION
    old = FrozenOpponent(STATIONARY_LIGHT_SPAM_STYLE, FakeFrames())
    old.reset(1, 0.)
    for index in range(50):
        now = (index + 1) * .05
        assert old.act(slots(now, distance=99.), now, runtime()) == (0, 0, 2)
    assert "stationary_light_roll" not in old.private_metadata()
