"""Pure/fake-runtime P0 sprint-to-Roll calibration tests; no game/node access."""
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from pvpbot2.sprint_roll_probe import RetapGapSprintRollProbe, SprintRollProbe
from scripts.p0_worker import _normalize_sprint_roll_retap_gap as worker_retap_gap
from scripts.run_p0_pair import (
    _normalize_sprint_roll_retap_gap as pair_retap_gap,
    _retap_gap_worker_argument,
)
from tests.test_roll_light_probe import row as base_row


def row(sequence, own_id=10000000, phase=.05, *, held=(), pending=None, peer_id=2000000):
    value = base_row(sequence, own_id, phase=phase)
    value.update(monotonic=value["read_ended"] - .001, hp_micro={"complete": True},
                 input=dict(enabled=True, fault_reason=None, held=list(held), pending=pending or {}))
    value["slots"][0].update(read_started=value["read_ended"] - .009, sample_ended=value["read_ended"] - .006)
    peer = value["slots"][1]
    peer.update(animation_internal_id=peer_id, animation_a=peer_id, animation_b=peer_id,
                animation_elapsed_seconds=.05, animation_duration_seconds=2., animation_speed=1.,
                animation_clock_observed=True, animation_clock_status="observed", sample_ended=value["read_ended"])
    return value


def advance(probe, sample):
    now = sample["read_ended"] + .005
    action = probe.observe(sample, now=now)
    probe.submitted(action[0], started_at=now + .001, returned_at=now + .002)
    return action


def edge(probe, request_id, operation, at):
    probe.record_input_events([dict(event="key_event", request_id=request_id, operation=operation,
                                    key="space", monotonic=at, held_after=[])])


def one_trial(probe, sequence):
    hold = advance(probe, row(sequence))
    assert hold[1:] == (1, 1, 0)
    edge(probe, hold[0], "press", sequence * .05 + .001)
    press = sequence * .05 + .001
    while True:
        sequence += 1
        action = advance(probe, row(sequence, SprintRollProbe.RUN, .05, held=("w", "space")))
        if action[3] == 1:
            break
        assert action[1:] == (1, 0, 0)
    assert sequence * .05 - press >= SprintRollProbe.HOLD_S
    assert action[1:] == (1, 0, 1)
    edge(probe, action[0], "release", sequence * .05 + .002)
    edge(probe, action[0], "press", sequence * .05 + .007)
    edge(probe, action[0], "release", sequence * .05 + .037)
    sequence += 1
    settle = advance(probe, row(sequence, SprintRollProbe.ROLL, .032, held=("w",)))
    assert settle[1:] == (0, 0, 0)
    sequence += 1
    advance(probe, row(sequence, SprintRollProbe.ROLL, .082))
    sequence += 1
    next_action = advance(probe, row(sequence))
    return sequence, next_action


def test_four_actual_long_running_requests_record_27110_onsets_and_retap_edges():
    probe = SprintRollProbe(row(0), now=.005)
    sequence = 1
    for index in range(4):
        sequence, action = one_trial(probe, sequence)
        if index < 3:
            assert action[1:] == (0, 0, 0)
            sequence += 1
    assert probe.done
    report = probe.summary()
    assert len(report["trials"]) == 4
    assert all(item["actual_space_hold_before_roll_s"] >= 1.4 for item in report["trials"])
    assert all(item["actual_roll_onset"]["animation_id"] == 27110 for item in report["trials"])
    assert all(item["actual_roll_onset"]["onset_read_window_bracket_at"][0]
               < item["actual_roll_onset"]["estimated_onset_at"] for item in report["trials"])
    assert all(item["roll_space_release_repress_release_observed"] for item in report["trials"])
    assert all(request["action"] != [0, 0, 2] for request in report["requests"])
    json.dumps(report, allow_nan=False)


def test_rejects_unconfirmed_peer_AB_before_roll_request():
    probe = SprintRollProbe(row(0), now=.005)
    hold = advance(probe, row(1))
    edge(probe, hold[0], "press", .051)
    unsafe = row(2, SprintRollProbe.RUN, .05, held=("w", "space"), peer_id=27032000)
    with pytest.raises(RuntimeError, match="peer_not_confirmed_passive"):
        advance(probe, unsafe)
    assert not any(request["role"] == "roll" for request in probe.requests)


def test_allows_the_narrow_probe_confirmed_2026030_passive_peer_variant():
    probe = SprintRollProbe(row(0), now=.005)
    hold = advance(probe, row(1, peer_id=2026030))
    assert hold[1:] == (1, 1, 0)


def test_non_27110_after_the_fixed_running_roll_request_is_failure_not_substituted():
    probe = SprintRollProbe(row(0), now=.005)
    hold = advance(probe, row(1)); edge(probe, hold[0], "press", .051)
    action = None
    for sequence in range(2, 31):
        action = advance(probe, row(sequence, SprintRollProbe.RUN, .05, held=("w", "space")))
    assert action[1:] == (1, 0, 1)
    with pytest.raises(RuntimeError, match="expected_27110"):
        advance(probe, row(31, 27111, .03, held=("w",)))


def _enter_roll_pending(probe):
    hold = advance(probe, row(1))
    edge(probe, hold[0], "press", .051)
    action = None
    for sequence in range(2, 31):
        action = advance(probe, row(sequence, SprintRollProbe.RUN, .05, held=("w", "space")))
    assert action[1:] == (1, 0, 1)
    edge(probe, action[0], "release", 1.502)
    edge(probe, action[0], "press", 1.522)
    edge(probe, action[0], "release", 1.552)
    return 30


def test_explicit_retap_profile_accepts_observed_roll_family_and_records_actual_id():
    probe = RetapGapSprintRollProbe(row(0), now=.005)
    sequence = _enter_roll_pending(probe)
    settle = advance(probe, row(sequence + 1, 27113, 0., held=("w",)))
    assert settle[1:] == (0, 0, 0)
    report = probe.summary()
    assert report["acceptance_profile"] == "explicit_retap_gap_roll_family_27110_27113_v1"
    assert report["accepted_roll_animation_ids"] == [27110, 27111, 27112, 27113]
    assert report["confirmation_timeout_s"] == pytest.approx(.35)
    assert "expected_roll_animation_id" not in report
    assert report["trials"][0]["actual_roll_animation_id"] == 27113
    assert report["trials"][0]["actual_roll_onset"]["animation_id"] == 27113


def test_explicit_retap_profile_only_waits_for_known_locomotion_for_point_35_seconds():
    probe = RetapGapSprintRollProbe(row(0), now=.005)
    sequence = _enter_roll_pending(probe)
    for sequence in range(sequence + 1, 38):
        advance(probe, row(sequence, 10020111, .05, held=("w",)))
    with pytest.raises(RuntimeError, match="confirmation_timeout"):
        advance(probe, row(38, 10020111, .05, held=("w",)))


def test_explicit_retap_profile_rejects_reliable_attack_instead_of_waiting_or_assuming_roll():
    probe = RetapGapSprintRollProbe(row(0), now=.005)
    sequence = _enter_roll_pending(probe)
    with pytest.raises(RuntimeError, match="expected_27110"):
        advance(probe, row(sequence + 1, 5002, .03, held=("w",)))


def test_existing_input_runtime_running_roll_path_emits_release_repress_release_and_no_attack_key():
    from pvpbot2.input_runtime import ActionRequest, InputRuntime
    from tests.test_input_runtime import FakeBackend, FakeLock, until

    probe = SprintRollProbe(row(0), now=.005)
    hold = advance(probe, row(1))
    backend, lock = FakeBackend(), FakeLock()
    runtime = InputRuntime(backend, exclusive_lock=lock, heartbeat_timeout_s=1.)
    runtime.start()
    try:
        runtime.submit(ActionRequest(hold[0], direction=1, sprint=1, tactic=0, policy_version=probe.VERSION))
        until(lambda: backend.held == {"w", "space"})
        runtime.submit(ActionRequest("p0-sprint-roll-1-roll", direction=1, sprint=0, tactic=1,
                                     policy_version=probe.VERSION))
        time.sleep(.08)
        events = runtime.drain_audit()
        probe.record_input_events(events)
        roll_edges = [(event["operation"], event["key"]) for event in events
                      if event.get("event") == "key_event" and event.get("request_id") == "p0-sprint-roll-1-roll"]
        assert roll_edges == [("release", "space"), ("press", "space"), ("release", "space")]
        assert not [event for event in events if event.get("event") == "key_event"
                    and event.get("operation") == "press" and event.get("key") in ("light", "heavy", "skill")]
        assert probe.summary()["trials"][0]["roll_space_release_repress_release_observed"]
    finally:
        runtime.close("fixture_finally")


def test_invalid_cli_rejects_sprint_roll_before_devices_or_pairing():
    root = Path(__file__).resolve().parents[1]
    commands = (
        ["scripts/p0_worker.py", "sprint_roll", "--output", "UNUSED", "--seconds", "14"],
        ["scripts/run_p0_pair.py", "--local", "sprint_roll", "--name", "UNUSED", "--seconds", "19"],
    )
    for command in commands:
        result = subprocess.run([sys.executable, *command], cwd=root, capture_output=True, text=True, timeout=5)
        assert result.returncode == 2 and "error:" in result.stderr
    assert not (root / "UNUSED").exists()
    assert not (root / "runs/p0/UNUSED").exists()


def test_sprint_roll_retap_gap_is_an_explicit_two_value_p0_only_control():
    assert worker_retap_gap(None, mode="sprint_roll") is None
    assert worker_retap_gap(.010, mode="sprint_roll") == .010
    assert worker_retap_gap(.020, mode="sprint_roll") == .020
    assert pair_retap_gap(.010, has_sprint_roll=True) == .010
    assert pair_retap_gap(.020, has_sprint_roll=True) == .020
    assert _retap_gap_worker_argument(mode="sprint_roll", retap_gap_s=.020) == ["--retap-gap-s", "0.02"]
    assert _retap_gap_worker_argument(mode="release", retap_gap_s=.020) == []
    for value in (.015, float("nan")):
        with pytest.raises(ValueError, match="exactly"):
            worker_retap_gap(value, mode="sprint_roll")
        with pytest.raises(ValueError, match="exactly"):
            pair_retap_gap(value, has_sprint_roll=True)
    with pytest.raises(ValueError, match="only valid"):
        worker_retap_gap(.010, mode="release")
    with pytest.raises(ValueError, match="requires"):
        pair_retap_gap(.010, has_sprint_roll=False)


def test_sprint_roll_retap_gap_cli_rejects_before_device_or_pairing():
    root = Path(__file__).resolve().parents[1]
    commands = (
        ["scripts/p0_worker.py", "sprint_roll", "--output", "UNUSED", "--seconds", "20", "--retap-gap-s", ".015"],
        ["scripts/p0_worker.py", "release", "--output", "UNUSED", "--retap-gap-s", ".010"],
        ["scripts/run_p0_pair.py", "--local", "sprint_roll", "--remote", "release", "--name", "UNUSED", "--seconds", "20", "--retap-gap-s", ".015"],
        ["scripts/run_p0_pair.py", "--local", "release", "--remote", "release", "--name", "UNUSED", "--retap-gap-s", ".010"],
    )
    for command in commands:
        result = subprocess.run([sys.executable, *command], cwd=root, capture_output=True, text=True, timeout=5)
        assert result.returncode == 2 and "error:" in result.stderr
    assert not (root / "UNUSED").exists()
    assert not (root / "runs/p0/UNUSED").exists()
