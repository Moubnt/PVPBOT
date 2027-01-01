"""Offline timing/ownership tests. No executor, game or recorded files needed."""
from math import cos, radians, sin

import pytest

from pvpbot2.roll_turn_sequence import RollTurnSequence


def frame(i=0, direction=3, *, animation=None, angle=None, space=None, elapsed=None):
    # 2232 manual sample 6928: start at 6908, Walk 6922, Run & turn
    # 6923, first key-up 6924, Walk 6926. Hold the selected direction fixed.
    if animation is None:
        animation = (27111 if i < 14 else 10020111 if i == 14
                     else 10020210 if i <= 17 else 10020110)
    if elapsed is None:
        elapsed = (.317 + i/30 if i < 14 else .017 + (i-14)/30)
    if angle is None:
        angle = 0 if i < 15 else 171
    if space is None:
        space = 0 < i <= 15
    t = 100 + i/30
    held = list({3: "s", 6: "sa", 7: "sd"}[direction])
    if space:
        held.append("space")
    own = dict(valid=True, local_id=11, hp=800, sample_ended=t-.001,
               locked=True, lock_target_observed=True, lock_target_handle=22,
               animation_speed=1., animation_internal_id=animation,
               animation_elapsed_seconds=elapsed, animation_duration_seconds=1.,
               animation_clock_observed=True, position_x=0., position_z=0.,
               facing_x=sin(radians(angle)), facing_z=cos(radians(angle)))
    foe = dict(valid=True, local_id=22, hp=900, sample_ended=t,
               position_x=0., position_z=3.)
    return dict(sequence=6908+i, read_ended=t, slots=[own, foe], external_gap=False,
                input=dict(enabled=True, held=held, pending={}, control_owner="policy"))


def start(seq, row=None, d=3, *, can_press=True, held_since=None):
    row = frame() if row is None else row
    return seq.start(row, d, now=row["read_ended"], control_available=True,
                     can_press=can_press, held_since=held_since)


def step(seq, row, *, light=True, preempted=False, control=True):
    return seq.step(row, now=row["read_ended"], control_available=control,
                    light_allowed=light, preempted=preempted)


def through(i):
    seq = RollTurnSequence()
    assert start(seq).status == "request"
    for j in range(1, i + 1):
        assert step(seq, frame(j)).status == ("request" if j == 15 else "continue")
    return seq


@pytest.mark.parametrize("d", (3, 6, 7))
@pytest.mark.parametrize("reuse", (True, False))
def test_release_only_after_real_run_choice_has_no_attack(d, reuse):
    seq = RollTurnSequence()
    results = [start(seq, frame(direction=d, space=reuse), d, can_press=not reuse,
                     held_since=99.78 if reuse else None)]
    results.extend(step(seq, frame(i, d)) for i in range(1, 19))
    assert [(i, r.action) for i, r in enumerate(results) if r.action] == [
        (0, (d, 0 if reuse else 1, 0)), (15, (d, 2, 0))]
    assert [r.status for r in results] == ["request"] + ["continue"] * 14 + [
        "request", "continue", "continue", "choice"]
    assert results[-1].action is None
    assert not seq.active
    assert step(seq, frame(19)).status == "aborted"


@pytest.mark.parametrize("d", (None, 0, 1, 2, 4, 5, 8, 9, 3.0, True))
def test_other_directions_never_take_ownership(d):
    assert start(RollTurnSequence(), d=d).status == "aborted"


@pytest.mark.parametrize("phase", (.01, .179, .48, .77, float("nan")))
def test_start_requires_mid_roll(phase):
    assert start(RollTurnSequence(), frame(elapsed=phase)).status == "aborted"


@pytest.mark.parametrize("stamp", (None, 99., 99.68, 100.1, float("nan")))
def test_cannot_reuse_old_or_ambiguous_space(stamp):
    result = start(RollTurnSequence(), frame(space=True), can_press=False, held_since=stamp)
    assert result.status == "aborted" and result.action is None


def test_no_synthetic_press_or_fallback():
    assert start(RollTurnSequence(), can_press=False).status == "aborted"
    assert start(RollTurnSequence(), held_since=99.8).status == "aborted"
    assert start(RollTurnSequence(), frame(animation=10020210)).status == "aborted"
    seq = through(0)
    for i in (1, 2):
        result = step(seq, frame(i, space=False))
        assert result.status == "continue" and result.action is None
    assert step(seq, frame(3, space=False)).status == "aborted"
    assert step(through(1), frame(2, space=False)).status == "aborted"


def test_short_hold_and_late_turn_require_more_than_one_sample():
    seq = through(0)
    assert step(seq, frame(1, space=False)).status == "continue"
    for i in range(2, 16):
        # True run on frame 15, observed hold still only 433 ms.
        assert step(seq, frame(i)).status == "continue"
    assert step(seq, frame(16, angle=74, space=True)).status == "continue"
    assert step(seq, frame(17, angle=134, space=True)).action == (3, 2, 0)
    assert step(seq, frame(18)).status == "continue"
    assert step(seq, frame(19)).status == "continue"
    assert step(seq, frame(20), light=False).status == "continue"
    assert step(seq, frame(21)).status == "choice"


@pytest.mark.parametrize("animation,angle", ((10020110, 176), (10020210, 58)))
def test_walk_only_or_unturned_run_never_release(animation, angle):
    seq = through(13)
    for i in range(14, 29):
        r = step(seq, frame(i, animation=animation, angle=angle, space=True))
        assert r.action is None
        if r.status == "aborted":
            break
    assert r.reason == "sprint_timeout" and not seq.active


def test_opponent_crossing_alone_is_not_turn_evidence():
    seq = through(14)
    value = frame(15, angle=0)
    value["slots"][1]["position_z"] = -3.
    assert step(seq, value).status == "continue"


@pytest.mark.parametrize("i,anim", ((1, 27113), (7, 27111), (15, 27111), (16, 27110),
                                    (7, 27032000), (16, 27032200), (17, 27032300)))
def test_restart_misroll_and_interrupt(i, anim):
    result = step(through(i-1), frame(i, animation=anim, elapsed=.01))
    assert result.status == "aborted" and result.action is None


def test_no_choice_if_run_persists_or_light_illegal_or_keys_repressed():
    for anim, light in ((10020210, True), (10020111, False)):
        seq = through(15)
        for i in range(16, 24):
            result = step(seq, frame(i, animation=anim), light=light)
            assert result.action is None
            assert result.status == ("aborted" if i == 23 else "continue")
    assert step(through(16), frame(17, space=True)).status == "aborted"
    seq = through(15)
    for i in (16, 17):
        assert step(seq, frame(i, space=True)).status == "continue"
    assert step(seq, frame(18, space=True)).status == "aborted"


@pytest.mark.parametrize("i", (2, 15, 18))
def test_explicit_preemption_before_any_request_or_choice(i):
    assert step(through(i-1), frame(i), preempted=True).reason == "preempted"
    assert step(through(i-1), frame(i), control=False).reason == "no_control"
    seq = through(i-1)
    assert seq.abort("roll_available").reason == "roll_available"
    assert step(seq, frame(i)).status == "aborted"


@pytest.mark.parametrize("section,changes", (
    ("row", dict(external_gap=True)), ("row", dict(missed_slots=1)),
    ("row", dict(sequence=7000)), ("row", dict(sequence=6922)),
    ("own", dict(local_id=12)), ("own", dict(locked=False)),
    ("own", dict(lock_target_handle=23)), ("own", dict(lock_target_observed=False)),
    ("foe", dict(local_id=23)), ("foe", dict(hp=0)), ("foe", dict(valid=False)),
    ("own", dict(facing_x=float("nan"))), ("foe", dict(position_z=None)),
    ("own", dict(sample_ended=100)), ("own", dict(animation_clock_observed=False)),
    ("own", dict(animation_clock_companion={"animation_id": 10019001})),
    ("input", dict(held=["s"])), ("input", dict(held=["s", "space", "guard"])),
    ("input", dict(held=["a", "s", "space"])), ("input", dict(pending={"space": "pulse"})),
    ("input", dict(enabled=False)), ("input", dict(control_owner="maintenance")),
    ("input", dict(fault_reason="expired")), ("input", dict(stop_light_pending={"id": 1})),
))
def test_bad_evidence_cannot_trigger_special_release(section, changes):
    value = frame(15)
    item = dict(row=value, own=value["slots"][0], foe=value["slots"][1],
                input=value["input"])[section]
    item.update(changes)
    result = step(through(14), value)
    assert result.status == "aborted" and result.action is None


def test_stale_missing_or_out_of_order_observation_aborts():
    for row, now in [(None, 101), (frame(1), 101), (frame(1), float("nan")),
                     (frame(0), 100), (frame(4), 100 + 4/30)]:
        result = through(0).step(row, now=now, control_available=True, light_allowed=True)
        assert result.status == "aborted" and result.action is None
