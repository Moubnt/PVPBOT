from copy import deepcopy
import ctypes
from threading import Event
from types import SimpleNamespace

import pytest

from pvpbot2.live_io import LiveSampler
from scripts import game_worker
from scripts.game_worker import COMMAND_SCHEMA, WorkerCore
from tests.test_game_worker_reactive import FakeRuntime, Harness
from tests.test_trajectory_micro import history, sample


def simulate(delay, sequence=6, enable=True, stop=False, late=0.):
    sampler = LiveSampler.__new__(LiveSampler)
    sampler.rows = 7
    sampler.stop_event = Event()
    sampler.human_handoff = enable
    sampler.policy_pending = sequence
    sampler.max_gap_s = .050
    deadline = 1/30
    now = [deadline+late]
    if stop:
        sampler.stop_event.set()

    def sleep(dt):
        now[0] += dt
        if now[0] >= deadline+delay:
            sampler.policy_pending = None

    return sampler._handoff(0., deadline, clock=lambda: now[0], sleep=sleep)


def test_no_handoff_when_idle_stopped_or_other_mode():
    assert simulate(.010, sequence=None) == 0
    assert simulate(.010, sequence=4) == 0
    assert simulate(.010, enable=False) == 0
    assert simulate(.010, stop=True) == 0


def test_handoff_only_within_jitter_budget():
    assert .002 <= simulate(.002) < .0025
    assert .0129 < simulate(.2) <= .013001
    assert simulate(.20, late=.012) <= .00117
    assert simulate(.20, late=.014) == 0


@pytest.mark.parametrize("overrun", [.00118, .00174])
def test_slow_input_snapshot_does_not_cost_a_full_slot(tmp_path, overrun):
    s = LiveSampler(tmp_path, period_s=1/30, hp_micro=False)
    s.human_handoff = s.track_human_dispatch = True
    s.rows = 14
    row = s.latest = dict(sequence=13, mode="combat", external_gap=False)
    due = s.period_s
    now = [due + overrun]
    assert s._next_deadline(0., 0., now[0], row) == due
    def advance(dt):
        now[0] += dt
        if now[0] > due + .002:
            s.policy_claimed = s.policy_pending = 13
        if now[0] > due + .008:
            s.policy_pending = None
    s._handoff(0., due, clock=lambda: now[0], sleep=advance)
    assert due + .008 <= now[0] < .045
    assert s._next_deadline(due, now[0], now[0]+.003, row) == 2*due
    assert s._next_deadline(0., 0., .055, row) == 2*due
    assert s._next_deadline(0., 0., due+overrun, dict(row, mode="maintenance")) == 2*due
    s.track_human_dispatch = False
    assert s._next_deadline(0., 0., due+overrun, row) == 2*due


def partner():
    h = Harness()
    assert h.start("defense_random_light", duration_s=6., tail_s=.5)
    h.core.human_controlled = True
    return h


def jitter(row):
    row.update(external_gap=True, interval_s=.050412, hp_micro={"complete": True},
               input={"human_capture_phase": "human_combat"})


def test_late_human_camera_preserves_gap_and_only_tolerates_one():
    h = partner()
    row = h.tick(mutate=jitter)
    assert row["external_gap"] and h.core.error is None
    assert any(e["event"] == "human_recording_jitter" and not e["trainable"] for e in h.events)
    h.tick(mutate=jitter)
    assert h.core.error == "observation_external_interruption"


@pytest.mark.parametrize("condition", ["mechanical", "sequence", "timing", "health", "invalid"])
def test_missing_or_invalid_samples_still_stop(condition):
    h = partner()
    if condition == "mechanical":
        h.core.human_controlled = False
    if condition == "sequence":
        h.seq += 1

    def corrupt(row):
        jitter(row)
        if condition == "timing":
            row["interval_s"] = .07
        elif condition == "health":
            row["hp_micro"]["complete"] = False
        elif condition == "invalid":
            row["slots"][0]["valid"] = False
    h.tick(mutate=corrupt)
    assert h.core.error == "observation_external_interruption"


class Recording:
    """Inert partner with real arm/commit, HP windows and optional finite life."""

    def __init__(self, *, finite=True, changes=None):
        self.now = .011
        self.hp = history(changes)
        self.events = []
        self.core = c = WorkerCore(run_id="test", node_id="peer", runtime=FakeRuntime(),
            launch_maintenance=lambda *args: pytest.fail("unexpected maintenance"),
            cancel_maintenance=lambda: None, log=self.events.append,
            clock=lambda: self.now, human_controlled=True, input_quiet_evidence=lambda: {})
        c.on_sample(self.row(.011, enabled=False))
        c.phase, c.prepared_round = "ready", 0
        def send(seq, mode, **options):
            return c.handle_command(dict(schema=COMMAND_SCHEMA, run_id="test", command_seq=seq,
                round_id=1, mode=mode, args=dict(start_protocol="armed_commit_v2", trial_id="one",
                    start_token="token", **options)))
        assert send(1, "arm", style="human335_v1", require_terminal_receipt=True,
                    allow_time_limit=finite, duration_s=265, tail_s=1.5), c.error
        assert send(2, "commit", arm_seq=1), c.error
        c.on_sample(self.row(.045))
        assert c.phase == "opponent" and c._receipt_pending()

    def row(self, end=.0961797, *, gap=False, enabled=True):
        old = self.core.latest
        before = old["read_ended"] if old else .001
        self.now = end + .003081
        row = sample(self.hp, end, before, number=old["sequence"]+1 if old else 0)
        row.update(mode="opponent" if enabled else "ready", external_gap=gap,
                   interval_s=.0508714 if gap else 1/30, monotonic=end-.001,
                   input=dict(enabled=enabled, held=[], pending={}, maintenance_held=[],
                       control_owner="human" if enabled else "none", human_round=1 if enabled else 0,
                       human_capture_phase="human_combat" if enabled else "ready"))
        for i, slot in enumerate(row["slots"]):
            slot.update(animation_clock_observed=True, animation_internal_id=10000000,
                        animation_duration_seconds=3., animation_elapsed_seconds=.2,
                        lock_target_handle=12-i, locked=True, lock_target_observed=True)
        return row

    def notices(self):
        return [event for event in self.events if event["event"] == "human_recording_jitter"]


@pytest.mark.parametrize("finite", [True, False])
def test_committed_human_peer_keeps_real_gap_and_next_frame(finite):
    game = Recording(finite=finite, changes={15: (95, 100)})
    c = game.core
    row = game.row(gap=True)
    original, end = deepcopy(row), c._script.end
    c.on_sample(row)
    assert row == original and c.latest["external_gap"] is True
    assert c.phase == "opponent" and not c.error and c._receipt_pending()
    assert c._script.end == end and c.terminal is None
    notice, = game.notices()
    assert notice["trainable"] is False and notice["receipt_pending"] and notice["raw_external_gap"]
    assert notice["read_end_gap_s"] == pytest.approx(.0511797)
    c.on_sample(game.row(.1295))
    assert c.last_sample_seq == 3 and not c.should_stop and not c.runtime.actions
    if finite:
        assert c._finite_life.previous_sequence == 3
        assert len(c._finite_life.seen_events) == 1


@pytest.mark.parametrize("finite", [True, False])
def test_zero_then_auto_heal_during_late_read_still_requires_terminal_receipt(finite):
    game = Recording(finite=finite, changes={15: (100, 0), 16: (100, 100)})
    c = game.core
    row = game.row(gap=True)
    assert all(s["hp"] == 100 for s in row["slots"])
    c.on_sample(row)
    assert c.phase == "death_draining" and not c.runtime.enabled and not c.should_stop
    assert c.terminal["kind"] == "death" and c.terminal["dead_slots"] == [1]
    assert c._receipt_pending() and not c._receipt_boundary_complete()


@pytest.mark.parametrize("fault", ["repeat", "sequence", "late", "stale", "owner",
    "round", "phase", "incomplete", "stream", "identity", "clock", "closing", "disabled"])
def test_receipt_pending_does_not_hide_a_real_fault(fault):
    game = Recording()
    c = game.core
    row = game.row(gap=True)
    if fault == "repeat":
        c.on_sample(row)
        row = game.row(.14736, gap=True)
    elif fault == "sequence":
        row["sequence"] += 1
    elif fault == "late":
        row["interval_s"] = .066
    elif fault == "stale":
        game.now += .05
    elif fault == "owner":
        row["input"]["control_owner"] = "maintenance"
    elif fault == "round":
        row["input"]["human_round"] += 1
    elif fault == "phase":
        row["input"]["human_capture_phase"] = "armed"
    elif fault == "incomplete":
        row["hp_micro"]["complete"] = False
    elif fault == "stream":
        row["hp_micro"]["stream_id"] = "wrong"
    elif fault == "identity":
        row["slots"][1]["local_id"] += 3
    elif fault == "clock":
        row["hp_micro"]["from_at"] += .001
    elif fault == "closing":
        c._pending_close = {"receipt_id": "reject"}
    elif fault == "disabled":
        row["input"]["enabled"] = False
    c.on_sample(row)
    assert c.should_stop and not c.runtime.enabled and not c.runtime.actions
    assert len(game.notices()) == int(fault == "repeat")


@pytest.mark.parametrize("stop", ["stop_file_or_F10", "worker_time_limit"])
def test_stop_priority_over_human_jitter(stop):
    game = Recording()
    game.core.interrupt(stop)
    game.core.on_sample(game.row(gap=True))
    assert game.core.error == stop and not game.core.runtime.enabled
    assert not game.notices()


def test_human_jitter_does_not_extend_finite_horizon():
    game = Recording()
    c = game.core
    c._script.end, c._script.tail_end = .06, .09
    c.on_sample(game.row(gap=True))
    assert c.phase == "death_draining" and c.terminal["kind"] == "time_limit"
    assert not c.runtime.enabled and c._receipt_pending()


@pytest.mark.parametrize("begin_code", [0, 97])
def test_human_timer_has_no_priority_change_and_only_pairs_successful_request(monkeypatch, begin_code):
    calls = []
    timer = SimpleNamespace(timeBeginPeriod=lambda t: calls.append(("begin", t)) or begin_code,
                            timeEndPeriod=lambda t: calls.append(("end", t)) or 0)
    monkeypatch.setattr(game_worker, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: timer, raising=False)
    timing = game_worker._FrozenTiming(True, timer_only=True)
    timing.start()
    assert timing.priority is None and timing.report["timer_only"]
    timing.close()
    timing.close()
    expected = [("begin", 1)]
    if begin_code == 0:
        expected.append(("end", 1))
    assert calls == expected
