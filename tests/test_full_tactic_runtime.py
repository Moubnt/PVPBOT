"""Physical execution semantics only: no game, networking, or policy learning."""

import time

import pytest

from pvpbot2.input_runtime import ActionRequest, InputRuntime
from pvpbot2.tactic_actions import (FULL_TACTIC_SCHEMA, LEGACY_TACTICS,
                                    TACTICS, Tactic)
from tests.test_input_runtime import FakeBackend, FakeLock, until


@pytest.fixture
def make_runtime():
    runtimes = []

    def make(**kwargs):
        backend = FakeBackend()
        runtime = InputRuntime(backend, exclusive_lock=FakeLock(), full_tactics=True,
                               **{"heartbeat_timeout_s": 1.0, **kwargs})
        runtime.start()
        runtimes.append(runtime)
        return runtime, backend

    yield make
    for runtime in runtimes:
        runtime.close()


def dispatched(runtime, request_id):
    # Read only under the audit condition; do not lose previous event evidence.
    with runtime._cv:
        return any(row.get("event") == "action_dispatched" and
                   row.get("request_id") == request_id for row in runtime._audit)


def test_schema_is_explicit_opt_in_and_first_four_slots_are_unchanged():
    assert TACTICS[:4] == LEGACY_TACTICS == ("none", "roll", "light", "heavy")
    assert len(TACTICS) == 15
    backend = FakeBackend()
    runtime = InputRuntime(backend, exclusive_lock=FakeLock())
    runtime.start()
    try:
        with pytest.raises(ValueError, match="index"):
            runtime.submit(ActionRequest("not-enabled", tactic=Tactic.HEAVY_HOLD))
        assert not backend.held
        assert runtime.snapshot()["tactic_count"] == 4
        for tactic in range(4):
            ActionRequest(f"legacy-{tactic}", tactic=tactic).validate()
        ActionRequest("full", tactic=Tactic.CHARGE_EVADE).validate(tactic_count=15)
    finally:
        runtime.close()


@pytest.mark.parametrize("hold,release,key", [
    (Tactic.HEAVY_HOLD, Tactic.HEAVY_RELEASE, "heavy"),
    (Tactic.SKILL_HOLD, Tactic.SKILL_RELEASE, "skill"),
    (Tactic.GUARD_HOLD, Tactic.GUARD_RELEASE, "guard"),
])
def test_persistent_hold_survives_none_and_release_is_idempotent(make_runtime, hold, release, key):
    runtime, backend = make_runtime(tap_s=.01)
    runtime.submit(ActionRequest("hold", tactic=hold))
    until(lambda: key in backend.held)
    runtime.submit(ActionRequest("keep", direction=1, tactic=Tactic.NONE))
    until(lambda: dispatched(runtime, "keep"))
    time.sleep(.025)
    assert backend.held == {key, "w"}
    assert runtime.snapshot()["pending"] == {}
    assert runtime.snapshot()["held_tactics"] == {key: "hold"}
    runtime.submit(ActionRequest("same-hold", direction=1, tactic=hold))
    until(lambda: dispatched(runtime, "same-hold"))
    assert sum(op == "press" and name == key for op, name, _ in backend.events) == 1
    runtime.submit(ActionRequest("release", tactic=release))
    until(lambda: dispatched(runtime, "release"))
    runtime.submit(ActionRequest("release-again", tactic=release))
    until(lambda: dispatched(runtime, "release-again"))
    assert not backend.held
    assert not runtime.snapshot()["held_tactics"]


@pytest.mark.parametrize("tactic,key", [
    (Tactic.HEAVY_TAP, "heavy"), (Tactic.SKILL_TAP, "skill"),
    (Tactic.GUARD_TAP, "guard"), (Tactic.JUMP, "jump"), (Tactic.CROUCH, "crouch"),
])
def test_new_taps_use_shared_nonblocking_scheduler_and_auto_release(make_runtime, tactic, key):
    runtime, backend = make_runtime(tap_s=.06)
    runtime.submit(ActionRequest("tap", tactic=tactic, sampled_log_prob=-.75))
    until(lambda: key in backend.held)
    runtime.submit(ActionRequest("move", direction=4))
    until(lambda: "d" in backend.held)
    until(lambda: key not in backend.held)
    assert backend.held == {"d"}
    assert [(op, name) for op, name, _ in backend.events if name == key] == [
        ("press", key), ("release", key)]
    sampled = next(row for row in runtime.drain_audit() if row["event"] == "action_sampled")
    assert sampled["request"]["tactic"] == tactic
    assert sampled["request"]["sampled_log_prob"] == -.75


@pytest.mark.parametrize("hold,tap,release,key", [
    (Tactic.HEAVY_HOLD, Tactic.HEAVY_TAP, Tactic.HEAVY_RELEASE, "heavy"),
    (Tactic.SKILL_HOLD, Tactic.SKILL_TAP, Tactic.SKILL_RELEASE, "skill"),
    (Tactic.GUARD_HOLD, Tactic.GUARD_TAP, Tactic.GUARD_RELEASE, "guard"),
])
def test_release_cancels_delayed_retap_and_never_generates_ghost_press(make_runtime, hold, tap, release, key):
    runtime, backend = make_runtime(retap_gap_s=.12)
    runtime.submit(ActionRequest("hold", tactic=hold))
    until(lambda: key in backend.held)
    runtime.submit(ActionRequest("retap", tactic=tap))
    until(lambda: dispatched(runtime, "retap"))
    assert key not in backend.held
    assert runtime.snapshot()["pending"] == {key: "retap"}
    runtime.submit(ActionRequest("release", tactic=release))
    until(lambda: dispatched(runtime, "release"))
    time.sleep(.16)
    assert key not in backend.held
    assert not runtime.snapshot()["pending"]
    assert sum(op == "press" and name == key for op, name, _ in backend.events) == 1
    cancelled = [row for row in runtime.drain_audit() if row["event"] == "key_schedule_cancelled"]
    assert cancelled[-1]["cancelled_operations"] == ["press"]


def test_hold_replaces_pending_tap_release_without_repressing(make_runtime):
    runtime, backend = make_runtime(tap_s=.07)
    runtime.submit(ActionRequest("tap", tactic=Tactic.HEAVY_TAP))
    until(lambda: "heavy" in backend.held)
    runtime.submit(ActionRequest("hold", tactic=Tactic.HEAVY_HOLD))
    until(lambda: dispatched(runtime, "hold"))
    time.sleep(.09)
    assert backend.held == {"heavy"}
    assert [(op, key) for op, key, _ in backend.events] == [("press", "heavy")]


@pytest.mark.parametrize("attack,key", [
    (Tactic.LIGHT, "light"), (Tactic.HEAVY_TAP, "heavy"),
    (Tactic.SKILL_TAP, "skill"), (Tactic.HEAVY_HOLD, "heavy"),
    (Tactic.SKILL_HOLD, "skill"),
])
def test_attack_releases_guard_before_attack_and_guard_does_not_own_tactic_queue(make_runtime, attack, key):
    runtime, backend = make_runtime()
    runtime.submit(ActionRequest("guard", tactic=Tactic.GUARD_HOLD))
    until(lambda: backend.held == {"guard"})
    runtime.submit(ActionRequest("attack", tactic=attack))
    until(lambda: dispatched(runtime, "attack"))
    audit = runtime.drain_audit()
    events = [(row["operation"], row["key"]) for row in audit
              if row["event"] == "key_event" and row["request_id"] == "attack"]
    assert events[:2] == [("release", "guard"), ("press", key)]
    assert "guard" not in runtime.snapshot()["held_tactics"]


def test_charge_evade_uses_release_retap_space_with_distinct_audit_and_keeps_charge_hold(make_runtime):
    runtime, backend = make_runtime(retap_gap_s=.02)
    runtime.submit(ActionRequest("charge-running", direction=1, sprint=1, tactic=Tactic.HEAVY_HOLD))
    until(lambda: backend.held == {"w", "space", "heavy"})
    runtime.submit(ActionRequest("charge-evade", direction=3, sprint=1, tactic=Tactic.CHARGE_EVADE))
    until(lambda: dispatched(runtime, "charge-evade"))
    until(lambda: not runtime.snapshot()["pending"])
    assert backend.held == {"s", "heavy"}
    audit = runtime.drain_audit()
    events = [row for row in audit if row["event"] == "key_event" and row["request_id"] == "charge-evade"]
    assert (events[0]["operation"], events[0]["key"]) == ("release", "space")
    space = [row for row in events if row["key"] == "space"]
    assert [row["operation"] for row in space] == ["release", "press", "release"]
    assert space[1]["monotonic"] - space[0]["monotonic"] >= .019
    evidence = next(row for row in audit if row["event"] == "charge_evade_requested")
    assert evidence["ordinary_roll_request"] is False
    assert evidence["held_charge_keys"] == ["heavy"]
    assert evidence["animation_confirmation"] == "required_upstream"
    assert any(row.get("result") == "replaced_by_charge_evade" for row in audit)


@pytest.mark.parametrize("stop_kind", ["heartbeat", "lease", "stop", "maintenance"])
def test_persistent_holds_always_release_on_watchdog_stop_or_handoff(make_runtime, stop_kind):
    lease = [True]
    runtime, backend = make_runtime(
        heartbeat_timeout_s=.12 if stop_kind == "heartbeat" else 1,
        lease_status=lambda: (lease[0], "test_revoke", 0))
    for index, tactic in enumerate((Tactic.HEAVY_HOLD, Tactic.SKILL_HOLD, Tactic.GUARD_HOLD)):
        runtime.submit(ActionRequest(f"hold-{index}", tactic=tactic))
        until(lambda: dispatched(runtime, f"hold-{index}"))
    assert backend.held == {"heavy", "skill", "guard"}
    assert runtime.snapshot()["tactic_schema"] == FULL_TACTIC_SCHEMA
    if stop_kind == "lease":
        lease[0] = False
    elif stop_kind == "stop":
        runtime.request_stop()
    elif stop_kind == "maintenance":
        runtime.pause_policy()
    until(lambda: not backend.held)
    assert not runtime.snapshot()["held_tactics"]
    assert not runtime.snapshot()["pending"]
    assert runtime.exclusive_lock.acquired
    if stop_kind == "maintenance":
        runtime.resume_policy()
        time.sleep(.04)
        assert not backend.held
    else:
        assert runtime.fault_reason is not None
        with pytest.raises(RuntimeError):
            runtime.submit(ActionRequest("after-stop", tactic=Tactic.HEAVY_HOLD))
