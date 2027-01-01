"""Bounded fake observations and fake input backend; no game or node access."""
from pathlib import Path
import json
import subprocess
import sys
import time

import pytest

from pvpbot2.sprint_light_probe import SprintLightProbe
from tests.test_roll_light_probe import row as base_row


def row(sequence, identity=10000000, *, held=(), pending=None, observed=True):
    value = base_row(sequence, identity, phase=.05, observed=observed)
    value.update(monotonic=value["read_ended"] - .001,
                 hp_micro={"complete": True},
                 input=dict(enabled=True, fault_reason=None, held=list(held), pending=pending or {}))
    return value


def advance(probe, sample):
    now = sample["read_ended"] + .005
    action = probe.observe(sample, now=now)
    probe.submitted(action[0], started_at=now + .001, returned_at=now + .002)
    return action


def edge(probe, request, operation, key, at):
    probe.record_input_events([dict(event="key_event", request_id=request,
                                   operation=operation, key=key, monotonic=at)])


def begin():
    probe = SprintLightProbe(row(0), now=.005)
    action = advance(probe, row(1))
    assert action[1:] == (1, 1, 0)
    edge(probe, action[0], "press", "space", .06)
    return probe


def release(probe):
    # Actual press .060 means the 1.300 source is still too early.
    for seq in range(2, 27):
        assert advance(probe, row(seq, SprintLightProbe.RUN, held=("w", "space")))[1:] == (1, 0, 0)
    action = advance(probe, row(27, SprintLightProbe.RUN, held=("w", "space")))
    assert action[1:] == (1, 2, 0)
    edge(probe, action[0], "release", "space", 1.36)
    return action


@pytest.mark.parametrize('identity,allowed', [(10026030, True), (27032000, False), (10390000, False)])
def test_running_probe_accepts_only_reviewed_passive_target_turn(identity, allowed):
    probe = begin()
    sample = row(2, SprintLightProbe.RUN, held=("w", "space"))
    sample['slots'][1].update(animation_internal_id=identity, animation_a=identity, animation_b=identity)
    if allowed:
        assert advance(probe, sample)[1:] == (1, 0, 0)
    else:
        with pytest.raises(RuntimeError, match='peer_not_idle'):
            advance(probe, sample)


def test_three_actual_holds_release_new_observation_and_first_R1_outcomes():
    probe = SprintLightProbe(row(0), now=.005)
    sequence = 0
    for attempt in range(3):
        sequence += 1
        held = advance(probe, row(sequence))
        assert held[1:] == (1, 1, 0)
        pressed = sequence * .05 + .01
        edge(probe, held[0], "press", "space", pressed)
        while True:
            sequence += 1
            action = advance(probe, row(sequence, SprintLightProbe.RUN, held=("w", "space")))
            if action[2] == 2:
                break
            assert action[1:] == (1, 0, 0)
            assert sequence * .05 - pressed < 1.25
        released = sequence * .05 + .01
        edge(probe, action[0], "release", "space", released)
        sequence += 1
        light = advance(probe, row(sequence, 10020110, held=("w",)))
        assert light[1:] == (1, 0, 2)
        light_pressed = sequence * .05 + .01
        edge(probe, light[0], "press", "light", light_pressed)
        sequence += 1
        assert advance(probe, row(sequence, 27032000))[1:] == (0, 0, 0)
        sequence += 1
        advance(probe, row(sequence))
    assert probe.done and len(probe.requests) == 9
    summary = probe.summary()
    assert all(t["complete"] and t["ordinary_first_R1_observed"] and not t["roll_observed"] for t in summary["trials"])
    assert all(t["actual_space_hold_s"] >= 1.25 for t in summary["trials"])
    assert all(t["light_press_to_first_observed_response_s"] == pytest.approx(.04) for t in summary["trials"])
    assert not summary["mapping_verified"] and summary["optimizer_steps"] == 0
    assert advance(probe, row(sequence + 1))[1:] == (0, 0, 0)
    assert len(probe.requests) == 9
    json.dumps(summary, allow_nan=False)


def test_actual_press_and_actual_run_are_both_required():
    probe = SprintLightProbe(row(0), now=.005)
    advance(probe, row(1))
    for seq in range(2, 28):
        assert advance(probe, row(seq, SprintLightProbe.RUN, held=("w", "space")))[2:] == (0, 0)
    assert len(probe.requests) == 1  # Request time cannot replace missing press evidence.
    edge(probe, probe.requests[0]["request_id"], "press", "space", .06)
    assert advance(probe, row(28, 10020110, held=("w", "space")))[2:] == (0, 0)
    assert advance(probe, row(29, SprintLightProbe.RUN, held=("w", "space")))[1:] == (1, 2, 0)


@pytest.mark.parametrize("condition", ["read_began_before_release", "space_still_held", "pending", "unknown_clock"])
def test_light_waits_for_new_released_reliable_observation(condition):
    probe = begin()
    release(probe)
    sample = row(28, SprintLightProbe.RUN, held=("w",))
    if condition == "read_began_before_release":
        sample["monotonic"] = 1.355
    elif condition == "space_still_held":
        sample["input"]["held"].append("space")
    elif condition == "pending":
        sample["input"]["pending"] = {"space": {"action": "release"}}
    else:
        sample["slots"][0]["animation_clock_observed"] = False
    assert advance(probe, sample)[1:] == (1, 0, 0)
    # A reliable RUN after actual release is deliberately tested, not guessed to be idle.
    action = advance(probe, row(29, SprintLightProbe.RUN, held=("w",)))
    assert action[1:] == (1, 0, 2)
    edge(probe, action[0], "press", "light", 1.46)
    advance(probe, row(30, 27032200))
    report = probe.summary()["trials"][0]
    assert report["first_response_after_light"]["id"] == 27032200
    assert report["ordinary_first_R1_observed"] is False


def test_release_roll_is_reported_and_light_skipped():
    probe = begin()
    release(probe)
    assert advance(probe, row(28, 27110, held=("w",)))[1:] == (0, 0, 0)
    advance(probe, row(29))
    report = probe.summary()["trials"][0]
    assert report["complete"] and report["roll_observed"]
    assert report["light_skipped_reason"] == "roll_observed_after_release"
    assert report["light_press_to_first_observed_response_s"] is None
    assert not any(r["role"] == "light" for r in probe.requests)


@pytest.mark.parametrize("fault", ["gap", "stale", "hp_gap", "identity", "dead", "space_released", "direction_released", "unlocked"])
def test_fault_aborts_before_further_action(fault):
    probe = begin()
    sample = row(2, SprintLightProbe.RUN, held=("w", "space"))
    if fault == "gap": sample["external_gap"] = True
    if fault == "stale": sample["read_ended"] -= .08
    if fault == "hp_gap": sample["hp_micro"]["complete"] = False
    if fault == "identity": sample["slots"][0]["local_id"] = 99
    if fault == "dead": sample["slots"][1]["hp"] = 0
    if fault == "space_released": sample["input"]["held"] = ["w"]
    if fault == "direction_released": sample["input"]["held"] = ["space"]
    if fault == "unlocked": sample["slots"][0]["locked"] = False
    with pytest.raises(RuntimeError):
        advance(probe, sample)
    assert len(probe.requests) == 1


def test_direction_release_between_release_and_light_aborts_the_trial():
    probe = begin()
    release(probe)
    with pytest.raises(RuntimeError, match="direction_hold_interrupted"):
        advance(probe, row(28, SprintLightProbe.RUN))
    assert not any(r["role"] == "light" for r in probe.requests)


def test_fake_runtime_exception_stop_releases_actual_hold_without_late_press():
    from pvpbot2.input_runtime import ActionRequest, InputRuntime
    from tests.test_input_runtime import FakeBackend, FakeLock, until
    backend, lock = FakeBackend(), FakeLock()
    runtime = InputRuntime(backend, exclusive_lock=lock, heartbeat_timeout_s=1.)
    probe = SprintLightProbe(row(0), now=.005)
    runtime.start()
    try:
        request_id, direction, sprint, tactic = advance(probe, row(1))
        runtime.submit(ActionRequest(request_id, direction=direction, sprint=sprint, tactic=tactic))
        until(lambda: backend.held == {"w", "space"})
        probe.record_input_events(runtime.drain_audit())
        assert probe.trials[0]["space_press_at"] > 0
        probe.stop("fixture_fault", at=.1)
        runtime.request_stop("fixture_fault")
        runtime.close("fixture_fault")
        stopped_at = time.perf_counter()
        assert not backend.held and not lock.acquired
        assert runtime.snapshot()["pending"] == {} and not runtime.snapshot()["enabled"]
        with pytest.raises(RuntimeError, match="after_stop"):
            advance(probe, row(2))
        time.sleep(.02)
        assert not [e for e in backend.events if e[0] == "press" and e[2] > stopped_at]
    finally:
        runtime.close("fixture_finally")


def test_invalid_cli_rejects_before_game_or_network_and_help_is_safe():
    root = Path(__file__).resolve().parents[1]
    for script in ("scripts/p0_worker.py", "scripts/run_p0_pair.py"):
        result = subprocess.run([sys.executable, script, "--help"], cwd=root, capture_output=True, text=True, timeout=5)
        assert result.returncode == 0
    for arguments in (
        ["scripts/p0_worker.py", "sprint_light", "--output", "UNUSED", "--seconds", "41"],
        ["scripts/p0_worker.py", "sprint_light", "--output", "UNUSED", "--direction-hold-s", ".1"],
        ["scripts/run_p0_pair.py", "--local", "sprint_light", "--remote", "pulse", "--name", "UNUSED"],
        ["scripts/run_p0_pair.py", "--remote", "sprint_light", "--name", "UNUSED"],
        ["scripts/run_p0_pair.py", "--local", "sprint_light", "--name", "UNUSED", "--seconds", "nan"],
    ):
        result = subprocess.run([sys.executable, *arguments], cwd=root, capture_output=True, text=True, timeout=5)
        assert result.returncode == 2 and "error:" in result.stderr
    assert not (root / "UNUSED").exists()
    assert not (root / "runs/p0/UNUSED").exists()
