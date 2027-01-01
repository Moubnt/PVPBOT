"""No window, process reader or desktop input. Exercise only the policy boundary."""
from copy import deepcopy
import itertools
import json
import time

import pytest

from mods.PoolDuel import driver
from pvpbot2 import duel_assist, input_runtime


@pytest.fixture(autouse=True)
def forbid_desktop(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected desktop operation")

    monkeypatch.setattr(input_runtime, "WindowsControlMutex", forbidden)
    monkeypatch.setattr(input_runtime.LegacyInputBackend, "from_toml", forbidden)
    for method in ("attach", "foreground", "down", "verify_pool", "live_runtime"):
        monkeypatch.setattr(duel_assist, method, forbidden)


class Model:
    def __init__(self, sink, *, agent):
        self.send = sink
        self.active = False
        self.rows = []
        self.stops = 0

    def start(self, slots, *, seed):
        self.active = True
        self.seed = seed

    def observe(self, slots):
        self.rows.append(slots)

    def stop(self):
        self.stops += 1
        self.active = False


def pair(now):
    return [dict(slot=i, source_slot=1-i, local_id=37+9*i, hp=2012-i, max_hp=2612+i,
                 sample_started=now-.002, sample_ended=now, valid=True, locked=False,
                 lock_target_handle=None, lock_target_observed=True, read_errors={})
            for i in (0, 1)]


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(driver, "VirtualDuelist", Model)
    d = driver.LocalDriver(seconds=.1, seed=25)
    try:
        yield d
    finally:
        d.stop()


def test_binding_copies_actor_state_without_changing_physical_lock(session):
    rows = pair(1)
    before = deepcopy(rows)
    assert session.step(rows, 1) == 0
    assert rows == before
    assert session._model.seed == 25
    actor, human = session._model.rows[0]
    assert actor == dict(rows[0], target_binding="isolated_map_pair", virtual_target_id=46)
    assert human == rows[1]
    assert not session.done


def test_edges_arrive_between_policy_ticks_and_roll_is_a_pulse(session):
    session.step(pair(1), 1)
    send = session._model.send
    send("w", True, 1.001)
    send("space", True, 1.002)
    assert session.step(pair(1.01), 1.01) == 17
    send("space", False, 1.032)
    assert session.step(pair(1.034), 1.034) == 2049
    assert session.step(pair(1.042), 1.042) == 2049
    assert session.step(pair(1.068), 1.068) == 1
    assert session.decisions == 3
    assert session.step(pair(1.101), 1.101) == 0
    assert session.reason == "complete" and session.done
    assert session.step(pair(1.2), 1.2) == 0
    session.stop()
    assert session._model.stops == 1


def test_taps_survive_between_frames_but_released_axes_never_conflict(session):
    session.step(pair(1), 1)
    send = session._model.send
    send("a", True, 1.001)
    send("light", True, 1.002)
    send("a", False, 1.003)
    send("d", True, 1.004)
    send("light", False, 1.032)
    assert session.step(pair(1.033), 1.033) == 40
    assert session.step(pair(1.067), 1.067) == 8
    assert session.stop() == 0
    assert session.step(pair(1.070), 1.070) == 0
    assert session.reason == "stopped"


@pytest.mark.parametrize("index,change,reason", [
    (0, {"valid": False}, "lost"), (0, {"hp": 0}, "agent_dead"),
    (1, {"animation_internal_id": 60502}, "human_dead"),
    (1, {"hp": 0, "read_errors": {"hp": "unavailable"}}, "lost"),
    (0, {"local_id": 98}, "lost"), (1, {"local_id": 37}, "lost"),
    (0, {"source_slot": 0}, "lost"), (1, {"slot": 0}, "lost"),
    (0, {"locked": True, "lock_target_handle": 888}, "lost"),
    (1, {"sample_started": .9}, "timeout"), (0, {"sample_ended": 1.1}, "timeout"),
    (0, {"sample_ended": float("nan")}, "timeout"),
    (0, {"sample_started": .999, "sample_ended": 1.0}, "timeout"),
])
def test_stop_between_ticks_drops_pending_actions_and_latches(session, index, change, reason):
    session.step(pair(1), 1)
    session._model.send("heavy", True, 1.001)
    slots = pair(1.006)
    slots[index].update(change)
    assert session.step(slots, 1.006) == 0
    assert session.done and session.reason == reason
    assert session.decisions == 1 and session.step(pair(1.05), 1.05) == 0


def test_double_death_and_lost_capture(session):
    slots = pair(1)
    slots[0]["hp"] = slots[1]["hp"] = 0
    assert session.step(slots, 1) == 0
    assert session.reason == "both_dead"
    d = driver.LocalDriver()
    assert d.step(None, 1.) == 0 and d.reason == "lost"


def test_timeout_between_fresh_frames(session):
    session.step(pair(1), 1)
    assert session.step(pair(1.08), 1.08) == 0
    assert session.reason == "timeout"


def test_policy_exception_disarms_first(session):
    def fail(_):
        raise RuntimeError("offline fault")

    session._model.observe = fail
    with pytest.raises(RuntimeError, match="offline fault"):
        session.step(pair(1), 1)
    assert session.reason == "fault" and not session._model.active
    assert session.step(pair(1.005), 1.005) == 0


def test_archive_v2223_without_physical_lock():
    path = duel_assist.ROOT / "runs/live/human86_retest_a2223/learner/samples.jsonl"
    if not (path.is_file() and (duel_assist.BUNDLE / "model.zip").is_file()):
        pytest.skip("requires local V2223 and private replay")
    with path.open(encoding="utf8") as stream:
        frames = list(itertools.islice((r["slots"] for r in map(json.loads, stream)
                                        if r["mode"] == "combat"), 18))
    d = driver.LocalDriver(seconds=2, seed=2223)
    sent = []
    try:
        origin = time.perf_counter()
        for i, old in enumerate(frames):
            time.sleep(max(0., origin + i / 30 - time.perf_counter()))
            now = time.perf_counter()
            # Only the replay clock and isolated-map context are simulated.
            slots = [dict(r, source_slot=1-j, sample_started=now, sample_ended=now,
                          read_started=now, read_ended=now, locked=False,
                          lock_target_observed=False, lock_target_handle=None)
                     for j, r in enumerate(old)]
            sent.append(d.step(slots, now))
            assert not d.done, (d.reason, d.detail)
        assert any(sent) and all(0 <= b < 4096 for b in sent)
        assert d.decisions >= 16
    finally:
        d.stop()
    assert not d._model.held and not d._model.active
