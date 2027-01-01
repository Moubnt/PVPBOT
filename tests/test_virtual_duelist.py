"""Virtual second-player contract. Never open a game window or an OS input backend."""
import itertools
import json
import threading
import time
from types import SimpleNamespace

import pytest

from pvpbot2 import duel_assist, input_runtime
from pvpbot2.input_runtime import ActionRequest
from pvpbot2.virtual_duelist import VirtualDuelError, VirtualDuelist, VirtualInputBackend


@pytest.fixture(autouse=True)
def forbid_desktop(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("virtual actor attempted to use a desktop device or mutex")

    monkeypatch.setattr(input_runtime, "WindowsControlMutex", forbidden)
    monkeypatch.setattr(input_runtime.LegacyInputBackend, "from_toml", forbidden)
    for method in ("attach", "foreground", "down", "verify_pool", "live_runtime"):
        monkeypatch.setattr(duel_assist, method, forbidden)


def frame():
    now = time.perf_counter()
    return [dict(slot=i, local_id=i+10, valid=True, hp=300, max_hp=400,
                 lock_target_observed=i == 0, locked=i == 0, lock_target_handle=11 if i == 0 else None,
                 sample_started=now, sample_ended=now) for i in (0, 1)]


def wait_for(test):
    until = time.perf_counter() + 1
    while not test():
        assert time.perf_counter() < until, "scheduler did not deliver the expected edge"
        time.sleep(.001)


class Agent:
    """Small stand-in for the policy only. Runtime, timers and virtual keys are real."""

    def __init__(self, *requests):
        self.requests = iter(requests)
        self.backend = SimpleNamespace(full_tactic_manager=SimpleNamespace(resource_tactics=False))
        self.rounds = []

    def bind(self, runtime, emit):
        self.runtime = runtime

    def reset(self, session, *, seed, identities, equipment):
        self.rounds.append(session)
        self.round_id = session
        self.ids = identities

    def observe(self, row, *, round_id, lifecycle):
        assert self.ids == tuple(s["local_id"] for s in row["slots"])
        assert self.round_id == round_id and row["read_ended"] == lifecycle.observed_at
        self.row = row

    def prepare(self, **kwargs):
        self.request = next(self.requests)
        if isinstance(self.request, Exception):
            raise self.request
        return {"request": self.request, "release_required": self.request is None}

    def submit(self):
        self.runtime.submit(self.request)


def test_backend_delivers_edges_only_and_never_releases_another_actor():
    events = []
    sink = lambda key, pressed, when: events.append((key, pressed))
    a, b = VirtualInputBackend(sink), VirtualInputBackend(sink)
    with pytest.raises(VirtualDuelError):
        a.press("w")
    a.enable()
    b.enable()
    a.press("w")
    a.press("w")
    b.press("a")
    a.release("a")
    a.disable()
    assert b.held == {"a"} and not a.held
    b.release_all()
    assert events == [("w", True), ("a", True), ("w", False), ("a", False)]


def test_early_exit_and_restart_do_not_issue_actions():
    agent = Agent()
    d = VirtualDuelist(lambda *args: pytest.fail("unexpected input"), agent=agent)
    d.stop()
    with pytest.raises(VirtualDuelError):
        d.observe(frame())
    for _ in range(2):
        d.start(frame())
        assert d.active
        d.stop()
        assert not d.held and not d.active
        d.stop()
    assert len(set(agent.rounds)) == 2


def test_invalid_start_or_preexisting_observation_never_arms_a_decision():
    agent = Agent()
    d = VirtualDuelist(lambda *args: pytest.fail("unexpected input"), agent=agent)
    bad = frame()
    bad[0]["locked"] = False
    with pytest.raises(VirtualDuelError):
        d.start(bad)
    assert not agent.rounds and not d.active
    old = frame()
    d.start(frame())
    with pytest.raises(VirtualDuelError, match="predates"):
        d.observe(old)
    assert not d.active and not d.held


def test_isolated_map_does_not_require_or_synthesize_a_physical_lock():
    agent = Agent(False)
    d = VirtualDuelist(lambda *args: pytest.fail("unexpected input"), agent=agent)
    pair = frame()
    pair[0].update(source_slot=1, locked=False, lock_target_observed=False, lock_target_handle=None,
                   target_binding="isolated_map_pair", virtual_target_id=pair[1]["local_id"])
    pair[1].update(source_slot=0)
    try:
        d.start(pair)
        d.observe(pair)
        assert agent.row["slots"] == pair
        with pytest.raises(VirtualDuelError, match="actor changed"):
            d.observe(frame())  # no silent change to the physical lock path
        assert not d.active
    finally:
        d.stop()


@pytest.mark.parametrize("changes", [
    {"virtual_target_id": 10}, {"virtual_target_id": 11.}, {"target_binding": "other"},
    {"source_slot": 0}, {"source_slot": True}, {"lock_target_handle": 12},
])
def test_bad_map_binding_does_not_fall_back_to_an_apparent_lock(changes):
    d = VirtualDuelist(lambda *args: pytest.fail("unexpected input"), agent=Agent())
    pair = frame()
    pair[0].update(source_slot=1, target_binding="isolated_map_pair", virtual_target_id=11)
    pair[1].update(source_slot=0)
    pair[0].update(changes)
    with pytest.raises(VirtualDuelError, match="isolated map"):
        d.start(pair)
    assert not d.active and not d.held


def test_run_to_roll_has_real_retap_and_delayed_release_without_next_observation():
    edges = []
    agent = Agent(ActionRequest("run", direction=1, sprint=1),
                  ActionRequest("roll", direction=1, tactic=1))
    d = VirtualDuelist(lambda *e: edges.append(e), agent=agent)
    try:
        first = frame()
        d.start(first)
        assert d.observe(first)
        wait_for(lambda: d.held == {"w", "space"})
        assert d.observe(frame())
        wait_for(lambda: len(edges) >= 5)
        space = [e for e in edges if e[0] == "space"]
        assert [e[1] for e in space] == [True, False, True, False]
        assert space[2][2] - space[1][2] >= .019
        assert space[3][2] - space[2][2] >= .029
        assert d.held == {"w"}
    finally:
        d.stop()
    assert edges[-1][:2] == ("w", False)
    assert not d.held


def test_stop_cancels_scheduled_repress():
    edges = []
    agent = Agent(ActionRequest("run", direction=1, sprint=1),
                  ActionRequest("roll", direction=1, tactic=1))
    d = VirtualDuelist(lambda *e: edges.append(e), agent=agent)
    d.start(frame())
    try:
        d.observe(frame())
        wait_for(lambda: d.held == {"w", "space"})
        d.observe(frame())
        wait_for(lambda: any(e[:2] == ("space", False) for e in edges))
    finally:
        d.stop()
    time.sleep(.045)
    assert [e[1] for e in edges if e[0] == "space"] == [True, False]
    assert not d.held


@pytest.mark.parametrize("failure", [
    "lock", "death", "stale", "repeat", "changed", "identity", "order", "slot", "unreliable",
    "clock", "error", "agent_abort",
])
def test_bad_frame_or_policy_failure_releases_every_virtual_key(failure):
    edges = []
    agent = Agent(ActionRequest("start", direction=5, sprint=1),
                  ValueError("broken policy") if failure == "error" else None)
    d = VirtualDuelist(lambda *e: edges.append(e), agent=agent)
    initial = frame()
    d.start(initial)
    d.observe(initial)
    wait_for(lambda: len(d.held) == 3)
    pair = frame()
    if failure == "lock":
        pair[0]["lock_target_observed"] = False
    elif failure == "death":
        pair[0]["animation_internal_id"] = 60502
    elif failure == "stale":
        pair[1]["sample_started"] -= .1
    elif failure == "repeat":
        pair[1] = initial[1]
    elif failure == "changed":
        pair[0]["lock_target_handle"] = pair[1]["local_id"] = 99
    elif failure == "identity":
        pair[1]["local_id"] = pair[0]["local_id"]
    elif failure == "order":
        pair.reverse()
    elif failure == "slot":
        pair.pop()
    elif failure == "unreliable":
        pair[1]["valid"] = False
    elif failure == "clock":
        pair[1]["sample_ended"] = float("nan")
    with pytest.raises(ValueError if failure == "error" else VirtualDuelError):
        d.observe(pair)
    assert agent.row["sequence"] == int(failure in ("error", "agent_abort"))
    assert not d.active and not d.held
    assert sorted(e[0] for e in edges if not e[1]) == ["a", "space", "w"]
    d.stop()


def test_failed_delivery_still_attempts_release():
    events = []
    def broken(key, pressed, when):
        events.append((key, pressed))
        if pressed:
            raise OSError("sink lost")
    d = VirtualDuelist(broken, agent=Agent(ActionRequest("walk", direction=1)))
    d.start(frame())
    d.observe(frame())
    wait_for(lambda: not d.active)
    with pytest.raises(VirtualDuelError, match="sink lost"):
        d.stop()
    assert events == [("w", True), ("w", False)] and not d.held


def test_release_failure_preserves_unconfirmed_key_for_retry():
    failing = True
    def sink(key, pressed, when):
        if failing and key == "w" and not pressed:
            raise OSError("unavailable")
    d = VirtualDuelist(sink, agent=Agent(ActionRequest("run", direction=1, sprint=1)))
    d.start(frame())
    d.observe(frame())
    wait_for(lambda: len(d.held) == 2)
    with pytest.raises(VirtualDuelError, match="release not confirmed"):
        d.stop()
    assert not d.active and d.held == {"w"}
    with pytest.raises(VirtualDuelError):
        d.start(frame())
    failing = False
    d.stop()
    assert not d.held


def test_silent_host_times_out_and_releases_without_new_frame():
    released = threading.Event()
    d = VirtualDuelist(lambda key, down, when: None if down else released.set(),
                       agent=Agent(ActionRequest("walk", direction=1)))
    d.start(frame())
    d.observe(frame())
    assert released.wait(1) and not d.active and not d.held
    with pytest.raises(VirtualDuelError, match="expired"):
        d.stop()


def test_frozen_v2223_archive_replay():
    path = duel_assist.ROOT / "runs/live/human86_retest_a2223/learner/samples.jsonl"
    if not (path.is_file() and (duel_assist.BUNDLE / "model.zip").is_file()):
        pytest.skip("requires local V2223 and private replay")
    with path.open(encoding="utf8") as stream:
        frames = list(itertools.islice((r["slots"] for r in map(json.loads, stream)
                                        if r["mode"] == "combat"), 25))
    edges = []
    d = VirtualDuelist(lambda *e: edges.append(e))
    for _ in range(2):
        edges.clear()
        try:
            origin = time.perf_counter()
            for i, old in enumerate(frames):
                # Rebase replay time only, never feed future frames to the actor.
                time.sleep(max(0., origin + i / 30 - time.perf_counter()))
                now = time.perf_counter()
                slots = [dict(s, sample_started=now, sample_ended=now,
                              read_started=now, read_ended=now) for s in old]
                if not i:
                    d.start(slots, seed=2223)
                assert d.observe(slots)
        finally:
            d.stop()
        assert edges and not d.held and not d.active
        assert len(frames) == 25
        assert {key for key, _, _ in edges} <= {"w", "a", "s", "d", "space", "light",
                                               "heavy", "skill", "guard", "jump", "crouch"}
