import numpy as np
import pytest

from pvpbot2.light_wait_choice import (
    NAMES,
    SCHEMA,
    LightWaitChoice,
    LightWaitChoiceConfig,
)


def choice(duration=1.0):
    result = LightWaitChoice(LightWaitChoiceConfig(duration, "explicit"))
    result.observe(10.0, control_available=True, light_pending=False, choice_available=True)
    return result


def test_declared_schema_and_disabled_choice_preserve_legacy_masks_and_features():
    wait = LightWaitChoice(LightWaitChoiceConfig())
    base = np.array([True, False] * 8)
    assert SCHEMA == "pvpbot2_observation_v5_light_wait_choice"
    assert len(NAMES) == 4
    assert wait.features(10.0, control_available=True) == []
    np.testing.assert_array_equal(wait.mask(base, 10.0), base)
    assert wait.consume((0, 0, 0), 10.0, actual_light_available=True) is None


def test_explicit_wait_starts_once_only_when_light_was_actually_selectable():
    wait = choice()
    started = wait.consume((3, 1, 3), 10.0, actual_light_available=True, actual_wait_available=True)
    assert started["event"] == "light_wait_started"
    assert wait.deadline == 11.0
    assert wait.features(10.0, control_available=True) == [1.0, 1.0, 0.0, .5]
    # A second explicit wait is a valid policy label but cannot extend it.
    assert wait.consume((3, 1, 3), 10.0, actual_light_available=True, actual_wait_available=True) is None
    assert wait.deadline == 11.0

    forced = choice()
    assert forced.consume((0, 0, 3), 10.0, actual_light_available=False, actual_wait_available=False) is None
    pending = LightWaitChoice(LightWaitChoiceConfig(1.0, "explicit"))
    pending.observe(10.0, control_available=True, light_pending=True, choice_available=False)
    assert pending.consume((0, 0, 3), 10.0, actual_light_available=True, actual_wait_available=False) is None


def test_none_mode_retains_v146_implicit_none_contract_and_zero_remains_legacy():
    legacy = LightWaitChoice(LightWaitChoiceConfig(1.0, "none"))
    legacy.observe(10.0, control_available=True, light_pending=False, choice_available=True)
    assert legacy.enabled and not legacy.explicit
    started = legacy.consume((0, 0, 0), 10.0, actual_light_available=True,
                             actual_wait_available=False)
    assert started["reason"] == "sampled_none_while_light_available"
    legacy_base = np.ones(16, dtype=bool)
    legacy_base[15] = False
    legacy_mask = legacy.mask(legacy_base, 10.05)
    assert not legacy_mask[14] and not legacy_mask[15]
    zero = LightWaitChoice(LightWaitChoiceConfig(0., "none"))
    assert not zero.enabled
    explicit = choice()
    assert explicit.consume((0, 0, 0), 10.0, actual_light_available=True,
                            actual_wait_available=True) is None


def test_active_wait_masks_only_light_and_roll_does_not_interrupt_it():
    wait = choice()
    wait.consume((0, 0, 3), 10.0, actual_light_available=True, actual_wait_available=True)
    base = np.ones(16, dtype=bool)
    masked = wait.mask(base, 10.05)
    assert not masked[14]
    assert masked[13]  # the ordinary Roll gate remains the caller's decision
    assert not masked[15]
    assert masked[:14].all()
    assert wait.consume((4, 0, 1), 10.0, actual_light_available=True,
                        actual_wait_available=True) is None
    assert wait.deadline == 11.0


def test_expiry_control_loss_and_new_episode_clear_without_synthetic_key_events():
    wait = choice()
    wait.consume((0, 0, 3), 10.0, actual_light_available=True, actual_wait_available=True)
    completed = wait.observe(11.0, control_available=True, light_pending=False, choice_available=True)
    assert completed[0]["event"] == "light_wait_completed"
    assert not wait.active
    assert wait.features(11.0, control_available=True) == [0., 0., 1., .5]

    wait.consume((0, 0, 3), 11.0, actual_light_available=True, actual_wait_available=True)
    cleared = wait.observe(11.05, control_available=False, light_pending=False, choice_available=False)
    assert cleared[0]["event"] == "light_wait_cleared"
    assert not wait.active
    wait.reset()
    assert wait.episode_counts() == {"starts": 0, "completions": 0, "clears": 0}


def test_invalid_config_and_backwards_source_clock_fail_closed():
    for value in (-.01, 2.01, float("nan"), True):
        with pytest.raises(ValueError):
            LightWaitChoiceConfig(value)
    wait = choice()
    with pytest.raises(ValueError, match="backward"):
        wait.observe(9.95, control_available=True, light_pending=False, choice_available=True)
