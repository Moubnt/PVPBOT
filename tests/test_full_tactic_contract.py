import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.full_tactic_contract import FullTacticTracker, evaluate_gates


NOW = 100.0


def slot(animation, phase, *, at=NOW, duration=4., hp=100):
    return {"valid": True, "sample_ended": at, "animation_clock_observed": True,
            "animation_clock_status": "observed", "animation_internal_id": animation,
            "animation_elapsed_seconds": phase, "animation_duration_seconds": duration,
            "animation_speed": 1., "hp": hp}


def inputs(held=(), pending=(), *, known=True):
    return {"held_keys_observed": known, "held_keys": list(held),
            "pending_observed": known, "pending": list(pending)}


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


def test_release_is_not_blocked_by_cancel_window_or_pending_and_unknown_is_not_zero(frames):
    # Early R1 is before every relevant cancel, and the same heavy key is pending.
    proof = evaluate_gates(frames, slot(27032000, .1), NOW,
                           inputs(("heavy",), ("heavy",)))
    release = proof["actions"]["heavy_release"]
    assert release["allowed"] and release["cancel_window_bypassed"] and release["pending_bypassed"]
    assert proof["actions"]["heavy_hold"]["reason"] == "same_key_request_pending"
    unknown = evaluate_gates(frames, slot(27032000, .1), NOW, inputs(known=False))
    assert not unknown["actions"]["heavy_release"]["allowed"]
    assert unknown["actions"]["heavy_release"]["status"] == "unknown"
    assert unknown["actions"]["heavy_release"]["reason"] == "held_state_unknown"


def test_each_action_uses_its_own_cancel_kind_and_50ms_lead(frames):
    # On 2h R1 1 RightAttack opens at 18 TAE, Block at 22 TAE.
    proof = evaluate_gates(frames, slot(27032000, 17/30), NOW, inputs())
    assert proof["actions"]["light"]["allowed"]
    assert proof["actions"]["light"]["selected_kind"] == "RightAttack"
    assert not proof["actions"]["guard_hold"]["allowed"]
    assert proof["actions"]["guard_hold"]["selected_kind"] == "Block"
    near_block = evaluate_gates(frames, slot(27032000, 22/30-.04), NOW, inputs())
    assert near_block["actions"]["guard_hold"]["allowed"]
    assert near_block["actions"]["guard_hold"]["reason"] == "cancel_window_within_request_lead"


def test_guard_confirmation_finishes_and_does_not_own_or_block_followup_light():
    tracker = FullTacticTracker({10: {"family": {100}, "expected": {100}}})
    tracker.submit("guard-1", 10, slot(1, .2, at=10.), 10.)
    event, = tracker.observe(slot(100, .01, at=10.05), 10.05, inputs(("guard",)))
    assert event["status"] == "physical_request_confirmed"
    assert not tracker.snapshot()["pending"]
    assert tracker.snapshot()["guard_confirmation_never_owns_followup_light"]
    # A separate Light request is now admissible; there is no automatic macro.
    tracker.submit("light-2", 2, slot(100, .05, at=10.10), 10.10)
    assert tracker.snapshot()["transaction"]["action_id"] == "light-2"


def test_heavy_release_waits_for_release_attack_after_physical_key_release():
    tracker = FullTacticTracker({5: {"family": {505}, "release_attack": {505}}})
    tracker.submit("release-1", 5, slot(500, .2, at=10.), 10.)
    events = tracker.observe(slot(500, .25, at=10.05), 10.05, inputs())
    assert [e["event"] for e in events] == ["physical_release_confirmed"]
    assert tracker.snapshot()["pending"]
    event, = tracker.observe(slot(505, .01, at=10.10), 10.10, inputs())
    assert event["event"] == "attack_animation_confirmed"
    assert event["status"] == "confirmed_release_attack"
    assert event["physical_release_observed"]


def test_hold_charge_entry_is_physical_only_then_attack_window_settles_once(frames):
    tracker = FullTacticTracker({4: {"family": {27032500}, "charge_body": {27032500}}}, timeout_s=2.)
    tracker.submit("hold-original", 4, slot(10, .2, at=10.), 10.)
    event, = tracker.observe(slot(27032500, .01, at=10.05), 10.05, inputs(("heavy",)), frames=frames)
    assert event["event"] == "physical_request_confirmed"
    assert event["status"] == "charge_body_confirmed"
    assert tracker.snapshot()["pending"]
    assert tracker.observe(slot(27032500, 1.0, at=11.), 11., inputs(("heavy",)), frames=frames) == []
    event, = tracker.observe(slot(27032500, 1.1, at=11.1), 11.1, inputs(("heavy",)), frames=frames)
    assert event["event"] == "attack_animation_confirmed"
    assert event["status"] == "confirmed_full_charge_attack_window"
    assert event["action_id"] == "hold-original"
    assert tracker.observe(slot(27032500, 1.15, at=11.15), 11.15, inputs()) == []


def test_heavy_tap_keeps_same_request_from_charge_entry_to_release_attack():
    tracker = FullTacticTracker({3: {"family": {27032500}, "charge_body": {27032500},
                                     "release_attack": {27032505}}})
    tracker.submit("tap-original", 3, slot(10, .2, at=10.), 10.)
    physical, = tracker.observe(slot(27032500, .01, at=10.05), 10.05, inputs())
    assert physical["event"] == "physical_request_confirmed"
    assert tracker.pending_tactic == 3
    attack, = tracker.observe(slot(27032505, .01, at=10.35), 10.35, inputs())
    assert attack["event"] == "attack_animation_confirmed"
    assert attack["action_id"] == "tap-original"


def test_matching_release_supersedes_unconfirmed_hold_instead_of_throwing():
    tracker = FullTacticTracker({4: {"family": {27032500}},
                                 5: {"release_attack": {27032505}}})
    tracker.submit("hold", 4, slot(10, .2, at=10.), 10.)
    started = tracker.submit("release", 5, slot(10, .25, at=10.05), 10.05)
    assert started["replaced_transaction"] == {
        "action_id": "hold", "tactic": 4, "tactic_name": "heavy_hold",
        "reason": "superseded_by_matching_release"}
    assert tracker.pending_tactic == 5


@pytest.mark.parametrize("animation", (27032210, 27033230, 27033250))
def test_heavy_tap_non_charge_family_is_direct_attack(animation):
    tracker = FullTacticTracker({3: {"family": {animation}, "expected": {animation}}})
    tracker.submit("direct-r2", 3, slot(10, .2, at=10.), 10.)
    event, = tracker.observe(slot(animation, .01, at=10.05), 10.05, inputs())
    assert event["event"] == "attack_animation_confirmed"
    assert event["status"] == "attack_animation_confirmed"
    assert not tracker.snapshot()["pending"]


@pytest.mark.parametrize("original_tactic", (3, 4))
def test_charge_evade_supersedes_confirmed_charge_owner(original_tactic):
    tracker = FullTacticTracker({original_tactic: {"family": {500}, "charge_body": {500}},
                                 14: {"family": {950}, "expected": {950}}})
    tracker.submit("charge", original_tactic, slot(10, .2, at=10.), 10.)
    tracker.observe(slot(500, .01, at=10.05), 10.05, inputs(("heavy",)))
    started = tracker.submit("evade", 14, slot(500, .1, at=10.10), 10.10)
    assert started["replaced_transaction"] == {
        "action_id": "charge", "tactic": original_tactic,
        "tactic_name": "heavy_tap" if original_tactic == 3 else "heavy_hold",
        "reason": "superseded_by_charge_evade"}
    assert tracker.pending_tactic == 14


def test_charge_evade_does_not_take_over_unconfirmed_heavy():
    tracker = FullTacticTracker({3: {"family": {500}, "charge_body": {500}},
                                 14: {"family": {950}}})
    tracker.submit("heavy", 3, slot(10, .2, at=10.), 10.)
    with pytest.raises(RuntimeError, match="already pending"):
        tracker.submit("too-early", 14, slot(10, .3, at=10.05), 10.05)


def test_charge_evade_has_separate_identity_and_is_not_roll():
    tracker = FullTacticTracker({1: {"family": {300}}, 14: {"family": {950}, "expected": {950}}})
    tracker.submit("feint", 14, slot(500, .2, at=10.), 10.)
    event, = tracker.observe(slot(950, .01, at=10.05), 10.05, inputs(("heavy",)))
    assert event["tactic_name"] == "charge_evade"
    assert event["event"] == "attack_animation_confirmed"
    assert event["status"] == "attack_animation_confirmed"


def test_same_animation_phase_restart_confirms_using_shared_semantics():
    tracker = FullTacticTracker({3: {"family": {500}, "expected": {500}}})
    tracker.submit("heavy", 3, slot(500, .5, at=10.), 10.)
    assert tracker.observe(slot(500, .6, at=10.05), 10.05, inputs()) == []
    event, = tracker.observe(slot(500, .01, at=10.10), 10.10, inputs())
    assert event["event"] == "attack_animation_confirmed"
    assert event["onset_kind"] == "same_id_phase_restart"


def release_tracker():
    return FullTacticTracker({4: {"family": {27032500}, "charge_body": {27032500}},
                              5: {"release_attack": {27032505}}}, timeout_s=2.,
        state_flags={"charge": {27032500}, "guard": {10019000}, "free_action_source": {10000000}})


@pytest.mark.parametrize("phase", [36/30, 2.5])
def test_release_after_full_charge_attack_only_confirms_key_release_without_two_second_wait(frames, phase):
    tracker=release_tracker()
    tracker.submit("after-full-attack",5,slot(27032500,phase,at=10.),10.)
    events=tracker.observe(slot(27032500,phase+.05,at=10.05),10.05,inputs(),frames=frames)
    assert [event['event'] for event in events]==['physical_release_confirmed','physical_request_confirmed']
    assert events[-1]['status']=='confirmed_by_release'
    assert events[-1]['reason']=='full_charge_attack_already_complete_at_release_source'
    assert events[-1]['release_source_proof']['last_full_charge_attack_end_s']==pytest.approx(36/30)
    assert events[-1]['release_source_proof']['source_phase_s']==phase
    assert events[-1]['does_not_claim_attack_animation']
    assert not tracker.snapshot()['pending']
    assert not any(event['event']=='attack_animation_confirmed' for event in events)


@pytest.mark.parametrize("phase", [.5, 1.1, 36/30-.001])
def test_release_submitted_during_charge_or_active_attack_still_waits_for_release_animation(frames, phase):
    tracker=release_tracker()
    tracker.submit("during-charge",5,slot(27032500,phase,at=10.),10.)
    # The later observed phase must not reclassify an earlier release request.
    events=tracker.observe(slot(27032500,2.5,at=10.05),10.05,inputs(),frames=frames)
    assert [event['event'] for event in events]==['physical_release_confirmed']
    assert tracker.pending_tactic==5
    events=tracker.observe(slot(27032505,.01,at=10.10),10.10,inputs(),frames=frames)
    assert [event['event'] for event in events]==['attack_animation_confirmed']
    assert events[0]['status']=='confirmed_release_attack'


@pytest.mark.parametrize("source", [10000000,10019000,27032505])
def test_release_from_explicitly_known_noncharge_source_has_no_promised_attack(frames, source):
    tracker=release_tracker()
    tracker.submit("not-charging",5,slot(source,.3,at=10.),10.)
    events=tracker.observe(slot(source,.35,at=10.05),10.05,inputs(),frames=frames)
    assert events[-1]['status']=='confirmed_by_release'
    assert events[-1]['reason']=='verified_noncharge_source_physical_release'
    assert not tracker.snapshot()['pending']


def test_physical_only_release_still_requires_observed_key_up_and_reliable_source(frames):
    tracker=release_tracker()
    tracker.submit("still-held",5,slot(27032500,2.5,at=10.),10.)
    assert tracker.observe(slot(27032500,2.55,at=10.05),10.05,inputs(('heavy',)),frames=frames)==[]
    assert tracker.pending_tactic==5
    bad=slot(27032500,2.5,at=10.)
    bad['sample_ended']=9.8
    tracker=release_tracker()
    tracker.submit("stale-source",5,bad,10.)
    events=tracker.observe(slot(27032500,2.55,at=10.05),10.05,inputs(),frames=frames)
    assert [event['event'] for event in events]==['physical_release_confirmed']
    assert tracker.pending_tactic==5


def test_known_but_unconfigured_source_is_not_assumed_noncharge(frames):
    tracker=release_tracker()
    tracker.submit("not-in-candidate-source-set",5,slot(27032000,.2,at=10.),10.)
    events=tracker.observe(slot(27032000,.25,at=10.05),10.05,inputs(),frames=frames)
    assert [event['event'] for event in events]==['physical_release_confirmed']
    assert tracker.pending_tactic==5
