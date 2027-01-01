"""The human practice exception must never turn a discontinuity into training data."""
from types import SimpleNamespace

import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.live_io import frozen_human_jitter
from tests import test_full_pvp_env as fx
from tests.test_trajectory_micro import history, sample


def pair():
    def sample(n, t):
        return dict(sequence=n, monotonic=t, read_ended=t+.001, mode="combat",
                    input=dict(enabled=True, control_owner="policy", fault_reason=None),
                    slots=[dict(valid=True), dict(valid=True)])
    old, new = sample(91, 1.), sample(92, 1.051)
    new["hp_micro"] = dict(complete=True, from_at=old["read_ended"], through_at=new["read_ended"])
    return old, new


def classify(old, new):
    return frozen_human_jitter(new, old, .05, 1/30)


def test_single_late_observation_is_for_evaluation_only():
    old, new = pair()
    mark = classify(old, new)
    assert mark["source"] == 91 and mark["target"] == 92
    assert mark["trainable"] is False
    assert mark["start_s"] == pytest.approx(.051)


@pytest.mark.parametrize("fault", [
    "repeat", "sequence", "prior_gap", "long", "ordinary", "partial_hp", "clock",
    "read", "disabled", "fault", "maintenance", "actor", "mode",
])
def test_keep_standard_limits_when_continuity_is_unproven(fault):
    old, new = pair()
    if fault == "repeat":
        old["frozen_human_jitter"] = classify(old, new)
    elif fault == "sequence":
        new["sequence"] += 1
    elif fault == "prior_gap":
        old["external_gap"] = True
    elif fault in {"long", "ordinary"}:
        new["monotonic"] = 1.075 if fault == "long" else 1.033
        new["read_ended"] = new["hp_micro"]["through_at"] = new["monotonic"]+.001
    elif fault == "partial_hp":
        new["hp_micro"]["complete"] = False
    elif fault == "clock":
        new["hp_micro"]["from_at"] += .01
    elif fault == "read":
        new["hp_micro"]["through_at"] -= .005
    elif fault == "disabled":
        new["input"]["enabled"] = False
    elif fault == "fault":
        old["input"]["fault_reason"] = "test"
    elif fault == "maintenance":
        new["input"]["control_owner"] = "maintenance"
    elif fault == "actor":
        old["slots"][1]["valid"] = False
    elif fault == "mode":
        new["mode"] = "maintenance"
    assert classify(old, new) is None


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


@pytest.mark.parametrize("start_gap, read_gap", [
    (.0538201, .0540999),  # b, sequence 759
    (.0534910, .0539795),  # d, sequence 8328
])
def test_approved_edge_restarts_observer_without_losing_hp(frames, start_gap, read_gap):
    """Exercise the actual sampler check, D ledger and observer with fake devices."""
    source = fx.rows(enemy_death=None, count=3)
    hp = history({5: (75, 14), 15: (75, 9)}, initial=(100, 14))
    times = [.011, .011 + read_gap, .011 + read_gap + 1/30]
    for i, row in enumerate(source):
        raw = sample(hp, times[i], times[i-1] if i else None, number=i)
        row.update(read_ended=times[i], mode="combat", hp_micro=raw["hp_micro"],
                   monotonic=.010 + (start_gap if i else 0.) + (1/30 if i == 2 else 0.))
        row["input"].update(control_owner="policy", fault_reason=None)
        for slot, fresh in zip(row["slots"], raw["slots"]):
            slot.update(sample_ended=fresh["sample_ended"], hp=fresh["hp"])
    mark = source[1]["frozen_human_jitter"] = classify(*source[:2])
    assert mark and mark["trainable"] is False
    harness = fx.FullPVPTests()
    harness.frames = frames
    try:
        b = harness.backend(source, opponent_styles=("human335_v1",), control_period_s=1/30)
        b.opponent_style = "human335_v1"
        b.ledger.frozen_human_handoff = b.frozen_human_handoff = True
        b.local.sampler = SimpleNamespace(human_handoff=True, human_dispatch_cutoff=lambda _: None)
        first = harness.step(b)
        edge = b.ledger.transitions[-1]
        assert not edge.trainable and edge.frozen_human_jitter == mark
        assert edge.interruption_reason is None and not b.ledger.closed
        assert first.reward == pytest.approx(-.25)
        assert [t for t, _ in b.observer._short] == [times[1]]
        assert b.current.sampled_at == times[1]
        resumed = [e for e in b.events if e["event"] == "frozen_human_observation_restart"]
        assert len(resumed) == 1 and resumed[0]["sequence"] == 1
        assert resumed[0]["history_reset"] and not resumed[0]["trainable"]
        second = harness.step(b)
        assert second.reward == pytest.approx(.05)
        assert b.ledger.transitions[-1].trainable and b.current.sampled_at == times[2]
        assert b.episode_stats["damage_taken"] == 25 and b.episode_stats["damage_dealt"] == 5
        assert b.local.strict_reads == [True, True] and not b.local.stop_reason
    finally:
        harness.doCleanups()


@pytest.mark.parametrize("fault", [
    "backend_off", "ledger_off", "closed", "no_edge", "wrong_mode", "external_gap",
    "no_marker", "different_marker", "marked_trainable", "edge_trainable", "interrupted",
    "no_reward", "stale_endpoint", "invalid_endpoint", "wrong_episode", "wrong_sequence",
    "stale_read", "stale_observation", "invalid_observation", "other_reset",
])
def test_restart_requires_matching_accepted_ledger_edge_and_valid_endpoint(fault):
    old, row = pair()
    mark = row["frozen_human_jitter"] = classify(old, row)
    b = FullPVPBackend.__new__(FullPVPBackend)
    b.frozen_human_handoff, b.episode_id = True, "practice"
    after = SimpleNamespace(valid=True, sample_id="practice:92", sampled_at=row["read_ended"])
    edge = SimpleNamespace(frozen_human_jitter=mark.copy(), trainable=False,
                           interruption_reason=None, reward=0., after=after)
    ledger = b.ledger = SimpleNamespace(frozen_human_handoff=True, transitions=[edge],
                                        current=after, closed=False)
    observed = SimpleNamespace(valid=True, timestamp=row["read_ended"],
                               history_reset_reason="observation_gap")
    assert b._approved_observation_restart(row, observed)
    if fault == "backend_off":
        b.frozen_human_handoff = False
    elif fault == "ledger_off":
        ledger.frozen_human_handoff = False
    elif fault == "closed":
        ledger.closed = True
    elif fault == "no_edge":
        ledger.transitions.clear()
    elif fault == "wrong_mode":
        row["mode"] = "maintenance"
    elif fault == "external_gap":
        row["external_gap"] = True
    elif fault == "no_marker":
        del row["frozen_human_jitter"]
    elif fault == "different_marker":
        edge.frozen_human_jitter["source"] -= 1
    elif fault == "marked_trainable":
        mark["trainable"] = edge.frozen_human_jitter["trainable"] = True
    elif fault == "edge_trainable":
        edge.trainable = True
    elif fault == "interrupted":
        edge.interruption_reason = "user_stop"
    elif fault == "no_reward":
        edge.reward = None
    elif fault == "stale_endpoint":
        ledger.current = SimpleNamespace(**vars(after))
    elif fault == "invalid_endpoint":
        after.valid = False
    elif fault == "wrong_episode":
        b.episode_id = "other"
    elif fault == "wrong_sequence":
        row["sequence"] += 1
    elif fault == "stale_read":
        row["read_ended"] -= .001
    elif fault == "stale_observation":
        observed.timestamp -= .001
    elif fault == "invalid_observation":
        observed.valid = False
    elif fault == "other_reset":
        observed.history_reset_reason = "invalid_actor"
    assert not b._approved_observation_restart(row, observed)
