"""Source-only cancel-window gate tests; no controller or game process."""
from __future__ import annotations

import json

import pytest

from pvpbot2.action_window_gate import (DEFAULT_REQUEST_LEAD_S, DEFAULT_LIGHT_REQUEST_LEAD_S,
                                      evaluate_action_windows)
from pvpbot2.frame_data import FrameData


NOW = 100.02


def slot(animation_id, phase, *, stamp=100.0, duration=3.0, speed=1.0, observed=True, valid=True):
    return {
        "valid": valid, "sample_ended": stamp, "animation_clock_observed": observed,
        "animation_internal_id": animation_id, "animation_elapsed_seconds": phase,
        "animation_duration_seconds": duration, "animation_speed": speed,
        "animation_clock_status": "observed", "read_errors": {},
    }


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


def test_real_27032000_marks_light_too_early_then_within_one_tae_lead(frames):
    early = evaluate_action_windows(frames, slot(27032000, .5), NOW)
    assert early["light"]["status"] == "applicable"
    assert not early["light"]["allowed"]
    assert early["light"]["reason"] == "cancel_window_too_early"
    assert early["light"]["remaining_s"] == pytest.approx(.08)
    assert early["light"]["window"]["start_tae"] == pytest.approx(18)
    near = evaluate_action_windows(frames, slot(27032000, .55), NOW)
    assert near["light"]["allowed"]
    assert near["light"]["reason"] == "cancel_window_within_request_lead"
    assert near["light"]["remaining_s"] == pytest.approx(.03)
    json.dumps(near, allow_nan=False)


def test_real_27032010_and_5002_distinguish_current_rightattack_and_dodge(frames):
    combo = evaluate_action_windows(frames, slot(27032010, .55), NOW)
    assert combo["light"]["allowed"] and combo["light"]["reason"] == "cancel_window_active"
    assert not combo["roll"]["allowed"] and combo["roll"]["reason"] == "cancel_window_too_early"
    hurt = evaluate_action_windows(frames, slot(5002, .15, duration=1.0), NOW)
    assert not hurt["light"]["allowed"] and hurt["light"]["reason"] == "cancel_window_too_early"
    assert hurt["roll"]["allowed"] and hurt["roll"]["reason"] == "cancel_window_active"
    assert hurt["light"]["window"]["start_tae"] == pytest.approx(7)


def test_real_27110_exposes_separate_rightattack_and_dodge_windows(frames):
    proof = evaluate_action_windows(frames, slot(27110, .62, duration=2.0), NOW)
    assert proof["light"]["allowed"]
    assert not proof["roll"]["allowed"]
    assert proof["roll"]["remaining_s"] == pytest.approx(.06)
    active = evaluate_action_windows(frames, slot(27110, .72, duration=2.0), NOW)
    assert active["roll"]["allowed"] and active["roll"]["reason"] == "cancel_window_active"


@pytest.mark.parametrize('animation_id,kind', [(27032000,'light'), (27110,'roll'), (5002,'light')])
def test_33ms_lead_admits_last_decision_but_not_two_decisions_early(frames, animation_id, kind):
    period = 1 / 30
    initial = evaluate_action_windows(frames, slot(animation_id, 0, stamp=NOW), NOW)
    start = initial[kind]['window']['start_at'] - NOW
    for delta, allowed in [(period * 2, False), (period + .001, False), (period, True), (.001, True)]:
        proof = evaluate_action_windows(frames, slot(animation_id, start-delta, stamp=NOW), NOW,
                                        request_lead_s=period, light_request_lead_s=period)
        assert proof[kind]['allowed'] is allowed


def test_speed_and_source_stamp_change_absolute_window_not_table_seconds(frames):
    proof = evaluate_action_windows(frames, slot(27032000, .5, stamp=99.98, speed=2.0), NOW)
    window = proof["light"]["window"]
    assert window["start_at"] == pytest.approx(100.03)
    assert proof["light"]["remaining_s"] == pytest.approx(.01)
    assert proof["light"]["allowed"]


@pytest.mark.parametrize("animation_id", (10020110, 10020210))
def test_unknown_locomotion_preserves_existing_mask_but_records_unknown(frames, animation_id):
    proof = evaluate_action_windows(frames, slot(animation_id, .1), NOW)
    for tactic in ("light", "roll"):
        assert proof[tactic]["status"] == "unknown"
        assert proof[tactic]["allowed"]
        assert proof[tactic]["reason"] == "cancel_track_unknown_preserve_existing_mask"


def test_complete_track_without_requested_cancel_kind_is_known_unavailable(frames):
    proof = evaluate_action_windows(frames, slot(10022100, .1), NOW)
    for tactic in ("light", "roll"):
        assert proof[tactic]["status"] == "unavailable"
        assert not proof[tactic]["allowed"]
        assert proof[tactic]["reason"] == "cancel_kind_unavailable"


def test_expired_and_unreliable_source_close_distinctly(frames):
    expired = evaluate_action_windows(frames, slot(5002, .9, duration=1.0), NOW)
    assert expired["light"]["status"] == "expired" and not expired["light"]["allowed"]
    stale = evaluate_action_windows(frames, slot(27032000, .5, stamp=99.9), NOW)
    for tactic in ("light", "roll"):
        assert stale[tactic]["status"] == "source_unreliable"
        assert not stale[tactic]["allowed"]
        assert stale[tactic]["reason"] == "source_clock_stale_or_future"


def test_request_lead_validation_and_default_is_one_control_period(frames):
    assert DEFAULT_REQUEST_LEAD_S == pytest.approx(.05)
    assert DEFAULT_LIGHT_REQUEST_LEAD_S == pytest.approx(.05)
    with pytest.raises(ValueError):
        evaluate_action_windows(frames, slot(27032000, .5), NOW, request_lead_s=-.01)
    with pytest.raises(ValueError):
        evaluate_action_windows(frames, slot(27032000, .5), NOW, max_age_s=0)
    with pytest.raises(ValueError):
        evaluate_action_windows(frames, slot(27032000, .5), NOW, light_request_lead_s=float('nan'))


@pytest.mark.parametrize('animation_id,start_s', [(27110, 20/30), (27032000, 18/30), (5002, 7/30)])
@pytest.mark.parametrize('speed', [.5, 1., 2.])
def test_light_opens_on_last_decision_before_cancel_for_each_tick_alignment(frames, animation_id, start_s, speed):
    # Sweep alignment to the 50ms decision grid, including an exactly aligned
    # cancel. The preceding tick must open Light; the tick before that must not.
    for milliseconds in range(1, 51):
        remaining = milliseconds / 1000
        phase = start_s - remaining * speed
        current = slot(animation_id, phase, stamp=NOW, speed=speed)
        proof = evaluate_action_windows(frames, current, NOW)
        assert proof['light']['allowed'], (animation_id, speed, remaining)
        assert proof['light']['reason'] == 'cancel_window_within_request_lead'
        previous = slot(animation_id, phase - .05 * speed, stamp=NOW - .05, speed=speed)
        prior = evaluate_action_windows(frames, previous, NOW - .05)
        assert not prior['light']['allowed']
        # This change must not widen Dodge, including its boundary semantics.
        legacy = evaluate_action_windows(frames, current, NOW, light_request_lead_s=1/30)
        assert proof['roll'] == legacy['roll']


def test_roll_to_light_40ms_before_cancel_previously_missed_a_decision(frames):
    current = slot(27110, 20/30 - .04, stamp=NOW)
    legacy = evaluate_action_windows(frames, current, NOW, light_request_lead_s=1/30)
    fixed = evaluate_action_windows(frames, current, NOW)
    assert not legacy['light']['allowed']
    assert fixed['light']['allowed']
    assert not fixed['roll']['allowed']
    assert fixed['request_lead_s_by_tactic'] == {'light': .05, 'roll': .05}


@pytest.mark.parametrize('animation_id,start_s', [(27110, 21/30), (27032000, 22/30)])
def test_dodge_has_its_own_preceding_tick_independent_of_rightattack(frames, animation_id, start_s):
    for milliseconds in range(1, 51):
        phase = start_s - milliseconds / 1000
        current = slot(animation_id, phase, stamp=NOW)
        proof = evaluate_action_windows(frames, current, NOW)
        assert proof['roll']['allowed']
        assert proof['roll']['reason'] == 'cancel_window_within_request_lead'
        previous = slot(animation_id, phase - .05, stamp=NOW - .05)
        prior = evaluate_action_windows(frames, previous, NOW - .05)
        assert not prior['roll']['allowed']
        assert proof['light']['allowed']  # its earlier, separate cancel is eligible
