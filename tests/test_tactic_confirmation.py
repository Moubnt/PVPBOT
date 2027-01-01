import pytest

from pvpbot2.tactic_confirmation import TacticConfirmation


LIGHTS = {200, 201}
ROLLS = {300, 301}
HURTS = {5000, 5002}


def slot(animation=100, phase=.1, *, at=10., duration=2., valid=True, observed=True,
         status="observed", hp=100):
    return {"valid": valid, "animation_clock_observed": observed,
            "animation_clock_status": status, "animation_internal_id": animation,
            "animation_elapsed_seconds": phase, "animation_duration_seconds": duration,
            "sample_ended": at, "hp": hp}


def tracker(timeout=.35):
    return TacticConfirmation(LIGHTS, ROLLS, HURTS, timeout_s=timeout)


def test_does_not_confirm_same_id_continuation_but_confirms_same_id_restart():
    value = tracker()
    started = value.submit("a1", 2, slot(200, .4), 10., 10.01, expected_animation_id=200)
    assert started["event"] == "tactic_confirmation_started"
    assert value.pending_tactic == 2
    assert value.observe(slot(200, .5, at=10.05), 10.05) == []
    event, = value.observe(slot(200, .01, at=10.10), 10.10)
    assert event["event"] == "tactic_confirmed"
    assert event["onset_kind"] == "same_id_phase_restart"
    assert event["result_clock"]["animation_id"] == 200
    assert value.pending_tactic is None


def test_different_id_entry_confirms_and_exact_expected_mismatch_is_explicit():
    value = tracker()
    value.submit("r1", 1, slot(100), 10., 10.01, expected_animation_id=300)
    event, = value.observe(slot(301, .02, at=10.08), 10.08)
    assert event["event"] == "tactic_confirmation_mismatch"
    assert event["status"] == "confirmed_family_expected_mismatch"
    assert event["expected_animation_id"] == 300
    assert event["result_clock"]["animation_id"] == 301
    assert event["expected_match"] is False


def test_hurt_and_opposite_tactic_entry_interrupt_before_confirmation():
    for animation, reason in ((5002, "hurt_animation_entry"),
                              (300, "mutually_exclusive_tactic_animation_entry")):
        value = tracker(); value.submit("a", 2, slot(100), 10., 10.01, 200)
        event, = value.observe(slot(animation, .01, at=10.05), 10.05)
        assert event["event"] == "tactic_interrupted_before_confirmation"
        assert event["reason"] == reason
        assert value.pending_tactic is None


def test_death_with_unknown_clock_interrupts_without_fabricating_animation():
    value = tracker(); value.submit("a", 2, slot(100), 10., 10.01, 200)
    dead = slot(None, 0., at=10.05, duration=0., observed=False, hp=0)
    event, = value.observe(dead, 10.05)
    assert event["reason"] == "death_observed"
    assert event["result_clock"] is None


def test_locomotion_transition_is_not_rejection_and_later_target_confirms():
    value = tracker(); value.submit("a", 2, slot(100), 10., 10.01, 200)
    assert value.observe(slot(101, .01, at=10.06), 10.06) == []
    assert value.pending_tactic == 2
    event, = value.observe(slot(200, .01, at=10.11), 10.11)
    assert event["event"] == "tactic_confirmed"
    assert event["onset_kind"] == "animation_id_entry"


def test_unknown_clocks_never_confirm_and_timeout_is_unknown_not_rejection():
    value = tracker(timeout=.2)
    unknown = slot(100, .1, observed=False)
    value.submit("a", 2, unknown, 10., 10.01, 200)
    assert value.observe(slot(200, .02, at=10.10), 10.10) == []  # first reliable anchor only
    assert value.observe(slot(200, .08, at=10.19), 10.19) == []
    event, = value.observe(slot(200, .10, at=10.22), 10.22)
    assert event["event"] == "tactic_confirmation_timeout"
    assert event["status"] == "unconfirmed_timeout"
    assert event["reason"] == "unknown_not_rejection"
    assert not event["source_clock_reliable"]
    assert value.pending_tactic is None


def test_none_cannot_submit_and_does_not_create_a_hold():
    value = tracker()
    with pytest.raises(ValueError, match="only Roll tactic=1 or Light tactic=2"):
        value.submit("n", 0, slot(), 10., 10.01)
    assert value.pending_tactic is None
    assert value.observe(slot(at=10.05), 10.05) == []


def test_control_loss_and_explicit_clear_are_audited():
    value = tracker(); value.submit("a", 1, slot(), 10., 10.01, 300)
    event, = value.observe(slot(at=10.05), 10.05, control_available=False)
    assert event["event"] == "tactic_confirmation_cleared"
    assert event["reason"] == "control_unavailable"
    value.submit("b", 2, slot(at=11.), 11., 11.01, 200)
    event = value.clear("new_episode")
    assert event["action_id"] == "b" and event["reason"] == "new_episode"
    assert value.clear("already_clear") is None


def test_snapshot_is_detached_and_reset_clears_pending_and_time():
    value = tracker(); value.submit("a", 2, slot(), 10., 10.01, 200)
    state = value.snapshot()
    assert state["pending"] and state["blocks_new_light_and_roll"]
    assert state["pending_tactic"] == 2 and state["transaction"]["action_id"] == "a"
    state["transaction"]["action_id"] = "mutated"
    assert value.snapshot()["transaction"]["action_id"] == "a"
    event = value.reset("new_episode")
    assert event["action_id"] == "a" and event["reason"] == "new_episode"
    assert value.snapshot() == {"pending": False, "pending_tactic": None,
                                "blocks_new_light_and_roll": False, "transaction": None}
    # Reset forgets the prior source clock, so a new episode may use a lower local value.
    value.submit("b", 1, slot(at=1.), 1., 1.01, 300)
    assert value.pending_tactic == 1


def test_competing_submit_rejected_without_replacing_original_identity():
    value = tracker(); value.submit("original", 2, slot(), 10., 10.01, 200)
    with pytest.raises(RuntimeError, match="already pending"):
        value.submit("replacement", 1, slot(at=10.02), 10.02, 10.03, 300)
    assert value.pending_tactic == 2
    event = value.clear("test")
    assert event["action_id"] == "original" and event["tactic"] == 2


@pytest.mark.parametrize("bad", [0, -.1, float("nan"), float("inf"), True])
def test_invalid_timeout_rejected(bad):
    with pytest.raises(ValueError, match="timeout_s"):
        tracker(bad)


def test_backward_observation_and_invalid_clock_do_not_mutate_pending():
    value = tracker(); value.submit("a", 2, slot(), 10., 10.01, 200)
    with pytest.raises(ValueError, match="backward"):
        value.observe(slot(at=9.9), 9.9)
    assert value.pending_tactic == 2
    # A stale/invalid clock carries no confirmation evidence.
    assert value.observe(slot(200, .01, at=9., observed=True), 10.05) == []
    assert value.pending_tactic == 2
