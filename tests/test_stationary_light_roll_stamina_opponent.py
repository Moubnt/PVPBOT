"""Own-node stamina recovery and worker interruption, with no game IO."""
from copy import deepcopy
import json

import pytest

from pvpbot2.frozen_opponents import (
    FrozenOpponent, NONE, STYLES, StationaryLightRollStaminaConfig,
    STATIONARY_LIGHT_ROLL_STYLE, STATIONARY_LIGHT_ROLL_STAMINA_STYLE,
    STATIONARY_LIGHT_ROLL_STAMINA_VERSION,
)
from tests.test_frozen_opponents import FakeFrames, runtime, slots
from tests.test_game_worker_reactive import Harness


def make(seed=1931):
    opponent = FrozenOpponent(STATIONARY_LIGHT_ROLL_STAMINA_STYLE, FakeFrames())
    opponent.reset(seed, 0.)
    return opponent


def stamina_slots(now, raw=100., maximum=100., **own_fields):
    current = slots(now, distance=99.)
    current[0].update(stamina_raw=raw, max_stamina=maximum, **own_fields)
    # Remote stamina must not influence the local script.
    current[1].update(stamina_raw=0., max_stamina=1.)
    return current


def recovery(opponent):
    return opponent.private_metadata()["stationary_light_roll"]["stamina_recovery"]


def test_low_stamina_draws_once_and_waits_for_observed_random_target():
    opponent = make()
    current = stamina_slots(.05, 24., stamina=100.)
    untouched = deepcopy(current)
    assert opponent.act(current, .05, runtime()) == NONE
    assert current == untouched
    target = recovery(opponent)["target_fraction"]
    assert .55 <= target <= .85
    # Neither elapsed time nor crossing 25% completes recovery.
    for now, fraction in ((.1, .26), (10., .5), (11., target - .001)):
        assert opponent.act(stamina_slots(now, fraction * 200., 200.), now, runtime()) == NONE
        assert recovery(opponent)["target_fraction"] == target
        assert recovery(opponent)["recovery_count"] == 1
    assert opponent.act(stamina_slots(11.05, target * 100.), 11.05, runtime()) in ((0, 0, 2), (1, 0, 1))
    state = recovery(opponent)
    assert state["target_fraction"] is None and state["recovered_count"] == 1
    assert state["recovery_history"][-1]["target_fraction"] == target
    assert state["recovery_history"][-1]["completed_at"] == 11.05
    assert opponent.private_metadata()["stationary_light_roll"]["attempted_opportunities"] == 1


def test_threshold_randomness_is_reproducible_and_resets_per_episode():
    targets = []
    for seed in range(12):
        opponent = make(seed)
        assert opponent.act(stamina_slots(.05, -5.), .05, runtime()) == NONE
        first = recovery(opponent)["target_fraction"]
        targets.append(first)
        opponent.reset(seed, 1.)
        assert recovery(opponent)["recovery_count"] == 0
        assert recovery(opponent)["target_fraction"] is None
        assert recovery(opponent)["recovery_history"] == []
        assert opponent.act(stamina_slots(1.05, 0.), 1.05, runtime()) == NONE
        assert recovery(opponent)["target_fraction"] == first
    assert len(set(targets)) == 12 and all(.55 <= target <= .85 for target in targets)


def test_healthy_v2_retains_seeded_v1_actions_and_low_trigger_is_strict():
    new = make()
    old = FrozenOpponent(STATIONARY_LIGHT_ROLL_STYLE, FakeFrames())
    old.reset(1931, 0.)
    for index in range(400):
        now = .05 * (index + 1)
        action = new.act(stamina_slots(now, 25.), now, runtime())
        # v1 ignores all stamina fields, including unknown/invalid values.
        assert action == old.act(stamina_slots(now, None, 0., stamina_raw_observed=False), now, runtime())
        assert action in ((0, 0, 2), (1, 0, 1))
    assert recovery(new)["recovery_count"] == 0
    assert "stamina_recovery" not in old.private_metadata()["stationary_light_roll"]


@pytest.mark.parametrize("fields", [
    {"stamina_raw": None}, {"stamina_raw": float("nan")}, {"stamina_raw": True},
    {"max_stamina": None}, {"max_stamina": 0.}, {"max_stamina": float("inf")},
    {"stamina_raw": 101.}, {"stamina_raw": -101.}, {"stamina_raw_observed": False},
    {"max_stamina_observed": False}, {"read_errors": {"stamina": "unreadable"}},
    {"read_errors": {"stamina_raw": "unreadable"}}, {"read_errors": {"max_stamina": "unreadable"}},
])
def test_unknown_raw_or_max_never_implies_recovery_and_faults_in_bounded_time(fields):
    opponent = make()
    for now in (.05, .3, .6):
        current = stamina_slots(now)
        current[0].update(fields)
        assert opponent.act(current, now, runtime()) == NONE
    assert opponent.observation_fault == "stationary_stamina_unavailable"
    assert recovery(opponent)["recovered_count"] == 0
    assert opponent.act(stamina_slots(.65), .65, runtime()) == NONE  # Fault latches.
    opponent.reset(1931, .7)
    assert opponent.observation_fault is None
    assert opponent.act(stamina_slots(.75), .75, runtime()) in ((0, 0, 2), (1, 0, 1))


def test_transient_unknown_preserves_target_and_does_not_consume_an_opportunity():
    opponent = make()
    assert opponent.act(stamina_slots(.05, 10.), .05, runtime()) == NONE
    target = recovery(opponent)["target_fraction"]
    assert opponent.act(stamina_slots(.1, None), .1, runtime()) == NONE
    assert opponent.act(stamina_slots(.2, 30.), .2, runtime()) == NONE
    assert recovery(opponent)["unknown_since"] is None
    assert recovery(opponent)["target_fraction"] == target
    assert opponent.observation_fault is None


def test_low_stamina_keeps_existing_roll_direction_until_pulse_finishes_then_releases():
    opponent = make(seed=2)  # First categorical sample after reset is Roll.
    assert opponent.act(stamina_slots(.05), .05, runtime()) == (1, 0, 1)
    assert opponent.act(stamina_slots(.1, 10.), .1,
                        {**runtime(), "held": ["w", "space"], "pending": {"space": "roll"}}) == (1, 0, 0)
    assert opponent.act(stamina_slots(.15, 10.), .15, {**runtime(), "held": ["w"]}) == NONE
    assert opponent.act(stamina_slots(.2, 10.), .2, {**runtime(), "held": ["space"]}) == (0, 2, 0)
    assert recovery(opponent)["recovery_count"] == 1
    assert opponent.private_metadata()["stationary_light_roll"]["attempted_opportunities"] == 1


def test_style_entrypoints_and_private_audit_are_registered():
    from pvpbot2.full_pvp_env import STYLES as LIVE_STYLES
    from scripts.game_worker import REACTIVE_STYLES, ReactiveFrozenScript
    from scripts.train_live import parser
    assert STATIONARY_LIGHT_ROLL_STAMINA_STYLE in LIVE_STYLES
    assert set(STYLES) == REACTIVE_STYLES
    args = parser().parse_args(["--opponent-styles", STATIONARY_LIGHT_ROLL_STAMINA_STYLE])
    assert args.opponent_styles == [STATIONARY_LIGHT_ROLL_STAMINA_STYLE]
    script = ReactiveFrozenScript(dict(style=STATIONARY_LIGHT_ROLL_STAMINA_STYLE,
        frozen_config={"recovery_stamina_fraction": [.6, .8]}), 0., FakeFrames())
    assert script.policy_version == STATIONARY_LIGHT_ROLL_STAMINA_VERSION
    assert script.step(.05, stamina_slots(.05, 5.), runtime()) == (NONE, "active")
    assert .6 <= recovery(script._opponent)["target_fraction"] <= .8


def test_worker_unknown_stamina_uses_interrupt_and_release_instead_of_trial_success():
    h = Harness()
    assert h.start(STATIONARY_LIGHT_ROLL_STAMINA_STYLE)
    h.runtime.held.add("w")
    for _ in range(12):
        h.tick()  # Valid pair but no stamina/max fields.
        if h.core.error:
            break
    assert h.core.error == "stationary_stamina_unavailable"
    assert h.core.should_stop
    assert not h.runtime.enabled and not h.runtime.held
    assert all(action.tactic == 0 for action in h.runtime.actions)
    assert h.core.terminal is None or h.core.terminal["kind"] != "trial_complete"
    audit = [row for row in h.private if row.get("event") == "stationary_light_roll_stamina_finished"]
    assert len(audit) == 1 and audit[0]["exclude_from_policy_inputs"]
    status = json.dumps(h.core.status({}))
    assert "target_fraction" not in status and "recovery_history" not in status


def test_worker_waits_without_chase_then_resumes_and_keeps_target_private():
    h = Harness()
    assert h.start(STATIONARY_LIGHT_ROLL_STAMINA_STYLE)
    h.tick(distance=99., mutate=lambda row: row["slots"][0].update(stamina_raw=20., max_stamina=100.))
    action = h.runtime.actions[-1]
    assert (action.direction, action.sprint, action.tactic) == NONE
    assert not h.runtime.held
    target = recovery(h.core._script._opponent)["target_fraction"]
    assert .55 <= target <= .85
    assert "target_fraction" not in json.dumps(h.core.status({}))
    h.tick(distance=99., mutate=lambda row: row["slots"][0].update(stamina_raw=90., max_stamina=100.))
    assert h.runtime.actions[-1].tactic in (1, 2)
    assert h.core.error is None
    assert recovery(h.core._script._opponent)["recovered_count"] == 1
    assert h.core.handle_command(h.command(3, "stop", round_id=1))
    assert not h.runtime.enabled and not h.runtime.held
    audits = [row for row in h.private if row.get("event") == "stationary_light_roll_stamina_finished"]
    history = audits[0]["frozen_metadata"]["stationary_light_roll"]["stamina_recovery"]["recovery_history"]
    assert history[0]["target_fraction"] == target and history[0]["completed_at"] is not None


@pytest.mark.parametrize("options", [
    {"low_stamina_fraction": 0.}, {"recovery_stamina_fraction": (.2, .8)},
    {"recovery_stamina_fraction": (.8, .7)}, {"recovery_stamina_fraction": (.5, 1.1)},
    {"stamina_unknown_timeout_s": 0.},
])
def test_invalid_recovery_configuration_rejected(options):
    with pytest.raises(ValueError):
        StationaryLightRollStaminaConfig(**options)
