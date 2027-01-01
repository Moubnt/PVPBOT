"""Offline reproduction of the isolated post-death read overrun in human round four."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pvpbot2.boundary_ppo import ExternalInterruption
from pvpbot2.frame_data import FrameData
from pvpbot2.frozen_human_drain import FrozenHumanBackend, RELEASE_EDGE
from tests import test_full_pvp_env as fx
from tests.test_trajectory_micro import sample
from pvpbot2.hp_micro import HPHistory


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


@pytest.fixture
def build(frames):
    h = fx.FullPVPTests()
    h.frames = frames

    def setup(*, read=.054214, start=.0478275, death=True, cls=FrozenHumanBackend):
        src = fx.rows(enemy_death=1 if death else None)
        hp = HPHistory()
        for n in range(160):
            enemy = 14 if not death or n < 8 else 0 if n < 12 else 100
            hp.append(dict(sequence=n, at=n*.005, slots=[
                dict(hp=v, max_hp=100, identity=11+i, valid=True, read_at=n*.005-.0001)
                for i,v in enumerate((100 if n < 17 else 92, enemy))]))
        ends = [.011, .011+1/30] + [.011+1/30+read+i/30 for i in range(len(src)-2)]
        for i,row in enumerate(src):
            r = sample(hp, ends[i], ends[i-1] if i else None, number=i)
            row.update(mode="combat" if i < 2 or not death else "death_draining",
                       monotonic=(ends[1]-.001+start if i == 2 else ends[i]-.001),
                       hp_micro=r["hp_micro"], read_ended=ends[i])
            for slot,new in zip(row["slots"], r["slots"]):
                slot.update(hp=new["hp"], sample_ended=new["sample_ended"])
        with patch.object(fx, "FullPVPBackend", cls):
            b=h.backend(src, opponent_styles=("human335_v1",), control_period_s=1/30)
        b.opponent_style="human335_v1"
        b.ledger.frozen_human_handoff=b.frozen_human_handoff=True
        b.local.sampler=SimpleNamespace(human_handoff=True, human_dispatch_cutoff=lambda _:None)
        b.local.runtime.state.update(control_owner="policy", maintenance_inputs_permitted=False,
                                     maintenance_held=[], fault_reason=None)
        first=h.step(b)
        if death:
            assert first.reward == pytest.approx(.14) and b.ledger.draining
            b.local.runtime.state.update(control_owner="none")
        return h,b,src

    yield setup
    h.doCleanups()


def test_first_death_edge_advances_without_closing_or_creating_an_action(build):
    h,b,src=build()
    b.partner.written()
    result=h.step(b)
    edge=b.ledger.transitions[-1]
    assert not result.terminated and result.reward == pytest.approx(-.08)
    assert not edge.trainable and not edge.interruption_reason
    assert edge.dead_latched == (False,True)
    assert edge.frozen_human_jitter["scope"] == RELEASE_EDGE
    assert edge.frozen_human_jitter["read_s"] == pytest.approx(.054214)
    assert edge.frozen_human_jitter["release_proof_id"] == b._local_quiet["proof_id"]
    assert [(x.actor,x.kind,x.scope) for x in edge.hp_events] == [
        ("enemy","healing","post_terminal"),("self","damage","combat")]
    assert "frozen_human_jitter" not in b.local.row and "frozen_human_jitter" not in src[2]
    assert [t for t,_ in b.observer._short] == [src[2]["read_ended"]]
    assert len([e for e in b.events if e["event"] == "frozen_human_observation_restart"]) == 1
    for _ in range(4):
        assert not h.step(b).terminated
    assert not b.ledger.closed and b._final_receipt_id is None
    b.partner.publish(b.current.sampled_at-.001)
    # The first proof is more than 100 ms old, so refresh it before closure.
    assert not h.step(b).terminated
    assert len(b.local.quiesces)==2
    result=h.step(b)
    assert result.terminated and result.info["outcome"] == "win"
    assert b._final_receipt_id and b.partner.commands[-1][0] == "close_round"
    assert b.episodes[0]["damage_taken"] == 8 and b.episodes[0]["damage_dealt"] == 14
    assert len(b.local.runtime.submissions) == 1 and all(b.local.strict_reads)


@pytest.mark.parametrize("opts", [
    {"cls":fx.FullPVPBackend}, {"death":False}, {"read":.071}, {"start":.051},
])
def test_no_change_for_other_modes_or_long_gaps(build,opts):
    h,b,_=build(**opts)
    with pytest.raises(ExternalInterruption,match="observation_gap"):
        h.step(b)
    assert b.ledger.transitions[-1].truncated


@pytest.mark.parametrize("fault", [
    "missing_hp", "micro_gap", "stream", "sequence", "release", "stale_release",
    "prior_jitter", "runtime", "held", "pending", "maintenance", "wrong_owner",
    "marker_in_combat", "learner_stop", "ledger_off", "tail_mode", "external_gap",
])
def test_death_release_requires_evidence(build,fault):
    h,b,src=build()
    row=src[2]
    if fault=="missing_hp":row["hp_micro"]["complete"]=False
    elif fault=="micro_gap":row["hp_micro"]["max_gap_s"]=.031
    elif fault=="stream":row["hp_micro"]["stream_id"]="other"
    elif fault=="sequence":row["sequence"]+=1
    elif fault=="release":b._local_quiet["inputs_quiet"]=False
    elif fault=="stale_release":b._local_quiet["at"]=0.
    elif fault=="prior_jitter":b.local.row["frozen_human_jitter"]={"trainable":False}
    elif fault=="runtime":b.local.runtime.state["fault_reason"]="stopped"
    elif fault=="held":b.local.runtime.state["held"]=["s"]
    elif fault=="pending":b.local.runtime.state["pending"]={"light":1}
    elif fault=="maintenance":b.local.runtime.state["maintenance_inputs_permitted"]=True
    elif fault=="wrong_owner":b.local.runtime.state["control_owner"]="policy"
    elif fault=="marker_in_combat":row["mode"]="combat"
    elif fault=="learner_stop":b.local.stop_reason="user_stop"
    elif fault=="ledger_off":b.ledger.frozen_human_handoff=False
    elif fault=="tail_mode":b.local.row["mode"]="death_draining"
    elif fault=="external_gap":row["external_gap"]=True
    with pytest.raises(ExternalInterruption):
        h.step(b)
    assert b._final_receipt_id is None
    assert not b.episodes and b.local.stop_reason


def test_stop_during_strict_read_preempts_death_handoff(build):
    h,b,_=build()
    with patch.object(b.local, "tick", side_effect=RuntimeError("user_stop")):
        with pytest.raises(ExternalInterruption,match="user_stop"):
            h.step(b)
    assert not b.episodes and len(b.ledger.transitions)==1


def test_observed_release_overrun_when_original_archive_is_present(frames):
    """Replay the three observed frames through fake devices. Never resume the old run."""
    root = Path(__file__).resolve().parents[1] / "runs/live/human2228_v2228b"
    if not (root / "learner/samples.jsonl").exists():
        pytest.skip("local replay archive not installed")
    with (root / "learner/samples.jsonl").open("rb") as f:
        rows = [r for r in map(json.loads, f) if 7892 <= r["sequence"] <= 7894]
    with (root / "learner/input_events.jsonl").open("rb") as f:
        release = next(json.loads(line) for line in f if b'learner:7893:' in line)
    with (root / "transitions.jsonl").open("rb") as f:
        cut = next(json.loads(line) for line in f if b':4:7893"' in line and b'"observation_gap"' in line)
    assert cut["before"]["sample_id"].endswith(":4:7893")
    assert cut["action"]["sampled_action"] == [0, 0, 0] and not cut["action"]["key_log_refs"]
    assert release["inputs_quiet"] and not release["os_keys"]

    class ReplayLocal(fx.FakeLocal):
        def tick(self, *, strict=False):
            assert strict
            self.row = next(self.remaining)
            return self.row

        def quiesce_inputs(self, reason):
            assert release["reason"] == reason
            self.runtime.state = release["runtime"].copy()
            return release

    h = fx.FullPVPTests()
    h.frames = frames
    try:
        for cls in (fx.FullPVPBackend, FrozenHumanBackend):
            with patch.object(fx, "FullPVPBackend", cls), patch.object(fx, "FakeLocal", ReplayLocal):
                b = h.backend(rows, opponent_styles=("human335_v1",), control_period_s=1/30)
            b.deadline = rows[0]["read_ended"] + 10.
            b.opponent_style = "human335_v1"
            b.ledger.frozen_human_handoff = b.frozen_human_handoff = True
            b.local.sampler = SimpleNamespace(human_handoff=True, human_dispatch_cutoff=lambda _: None)
            # The fixture requests no keys. Only the released interval is under test.
            h.step(b)
            assert b.episode_stats["damage_dealt"] == 12
            action = np.array(cut["action"]["sampled_action"])
            b.record_policy_sample(action, 0., .2, b.action_masks(), "frozen", cut["action"]["sampled_at"])
            if cls is fx.FullPVPBackend:
                with pytest.raises(ExternalInterruption, match="observation_gap"):
                    b.step(action)
                continue
            result = b.step(action)
            edge = b.ledger.transitions[-1]
            assert result.reward == 0 and not edge.trainable
            assert b.ledger.draining and not b.episodes and not edge.interruption_reason
            assert edge.frozen_human_jitter["release_proof_id"] == release["proof_id"]
            assert edge.frozen_human_jitter["read_s"] == pytest.approx(.054214)
            assert [(e.kind, e.amount, e.scope) for e in edge.hp_events] == [
                ("healing", 2612, "post_terminal")]
            assert b.episode_stats["damage_dealt"] == 12 and b._final_receipt_id is None
    finally:
        h.doCleanups()
