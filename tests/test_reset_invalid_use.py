from types import SimpleNamespace

import pytest

from pvpbot.control import hard_rules


def reset_harness(monkeypatch, response):
    now = 0.0
    attempts = []
    samples = iter(())
    last_state = (10000000, 10000000, True)

    def sleep(interval):
        nonlocal now
        now += interval

    def issue(slot):
        nonlocal samples
        attempts.append(slot)
        samples = iter(response(len(attempts)))

    def read_slot(_):
        nonlocal last_state
        last_state = next(samples, last_state)
        a, b, valid = last_state
        return SimpleNamespace(animation_a=a, animation_b=b, valid=valid)

    monkeypatch.setattr(hard_rules, 'time', SimpleNamespace(perf_counter=lambda: now, sleep=sleep))
    controller = hard_rules.HardRuleController.__new__(hard_rules.HardRuleController)
    controller._focus_window = lambda: None
    controller.input = SimpleNamespace(release_all=lambda: None, inputs_permitted=True, use_e_number=issue)
    controller.reader = SimpleNamespace(read_slot=read_slot)
    controller.self_slot = 0
    return controller, attempts


def test_two_failed_e3_inputs_with_confirmed_invalid_use_select_reentry(monkeypatch):
    controller, attempts = reset_harness(monkeypatch, lambda _: [(50050, 50050, True)])
    with pytest.raises(TimeoutError, match='confirmed_invalid_use_50050'):
        controller.use_reset_items(slots=(3,))
    assert attempts == [3, 3]


def test_one_invalid_use_then_full_expected_cycle_completes(monkeypatch):
    def response(attempt):
        if attempt == 1:
            return [(50050, 50050, True)]
        return [(50180, 50180, True), (10000000, 10000000, True)]

    controller, attempts = reset_harness(monkeypatch, response)
    assert controller.use_reset_items(slots=(3,)) == ('E+3',)
    assert attempts == [3, 3]


def test_brief_prior_invalid_animation_is_insufficient_for_reentry(monkeypatch):
    controller, attempts = reset_harness(
        monkeypatch, lambda _: [(50050, 50050, True), (10000000, 10000000, True)])
    with pytest.raises(TimeoutError) as error:
        controller.use_reset_items(slots=(3,))
    assert 'reentry' not in str(error.value)
    assert attempts == [3, 3, 3]


@pytest.mark.parametrize('slot,state', [(3, (10000000, 10000000, True)), (3, (50050, 10000000, True)),
                                        (3, (50050, 50050, False)), (2, (50050, 50050, True)),
                                        (3, (50180, 50180, True))])
def test_unconfirmed_invalid_use_keeps_normal_retry_budget(monkeypatch, slot, state):
    controller, attempts = reset_harness(monkeypatch, lambda _: [state])
    with pytest.raises(TimeoutError) as error:
        controller.use_reset_items(slots=(slot,))
    assert 'reentry' not in str(error.value)
    assert attempts == [slot] * 3


def test_disabled_control_takes_precedence(monkeypatch):
    controller, attempts = reset_harness(monkeypatch, lambda _: [(50050, 50050, True)])
    controller.input.inputs_permitted = False
    with pytest.raises(RuntimeError, match='inputs disabled'):
        controller.use_reset_items(slots=(3,))
    assert attempts == []
