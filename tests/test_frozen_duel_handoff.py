"""Offline only. The real D backend and recorder use fake reads and controllers."""
from pathlib import Path
from threading import Condition, Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pvpbot2.boundary_ppo import ExternalInterruption
from pvpbot2.frame_data import FrameData
from pvpbot2.frozen_duel_handoff import FrozenDuelBackend
from pvpbot2.live_io import LiveSampler
from tests import test_full_pvp_env as fx
from tests.test_frozen_human_miss import advance


@pytest.mark.parametrize("mode,opt_in,policies,expected", [
    ("evaluate", "1", ["model"], True),
    ("evaluate", "1", ["model", "noop"], False),
    ("evaluate", "0", ["model"], False),
    ("train", "1", ["model"], False),
])
def test_actual_cli_selects_only_frozen_duels(tmp_path, monkeypatch, mode, opt_in, policies, expected):
    from scripts.train_live import main

    class StopAtConstructor(Exception):
        pass

    (tmp_path / "bundle.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PVPBOT2_HUMAN_SAMPLE_HANDOFF", opt_in)
    monkeypatch.delenv("PVPBOT_TRAINING_ALTERNATE_FROZEN_BUNDLE", raising=False)
    argv = ["--root", str(tmp_path), "--output", str(tmp_path / "new"), "--validate-only",
            "--mode", mode, "--stage", "D_pvp", "--start-protocol", "armed_commit_v2",
            "--opponent-styles", "frozen_model", "--frozen-opponent-bundle", "bundle.json",
            "--control-period-seconds", str(1/30), "--max-step-gap-seconds", ".05",
            "--guard-break-cost-hp", "0", "--eval-policies", *policies]
    with (patch("scripts.train_live.require_cuda", return_value={}),
          patch("pvpbot2.frozen_model_assets.preflight_bundle", return_value={"dummy": True}),
          patch("pvpbot2.frozen_duel_handoff.FrozenDuelBackend", side_effect=StopAtConstructor) as duel,
          patch("pvpbot2.full_pvp_env.FullPVPBackend", side_effect=StopAtConstructor) as original,
          pytest.raises(StopAtConstructor)):
        main(argv)
    assert duel.called is expected and original.called is not expected
    assert not (tmp_path / "new").exists()


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


@pytest.fixture
def backend(frames, tmp_path):
    with (patch("pvpbot2.live_env.FrameData.load", return_value=frames),
          patch("pvpbot2.frozen_model_assets.preflight_bundle", return_value={"dummy": True})):
        bot = FrozenDuelBackend(
            Path(__file__).resolve().parents[1], tmp_path, "fixture", capture=False,
            opponent_styles=("frozen_model",), frozen_model_bundle={"dummy": True},
            start_protocol="armed_commit_v2", control_period_s=1/30, max_gap_s=.05,
            roll_attack_animation_gate=False)
    bot.started = True
    sampler = LiveSampler.__new__(LiveSampler)
    sampler.condition, sampler.stop_event = Condition(), Event()
    sampler.human_handoff, sampler.track_human_dispatch = True, False
    sampler.error = None
    bot.local = SimpleNamespace(sampler=sampler)
    return bot


@pytest.mark.parametrize("change", [
    {"training_opponent_index": 0}, {"opponent_styles": ("human335_v1",)},
    {"alternate_frozen_bundle": {}}, {"active": True}, {"control_period_s": .05},
    {"start_protocol": "legacy"}, {"paired_manifest": {"paired": True}},
    {"frozen_human_handoff": True},
])
def test_reject_unbound_mode(backend, change):
    vars(backend).update(change)
    with pytest.raises(ExternalInterruption, match="scope_mismatch"):
        backend._arm_frozen_duel()
    assert not backend.local.sampler.track_human_dispatch
    assert not backend.ledger.frozen_human_handoff


def begin(backend, gap=.036081, *, paired=False):
    # Preserve HP samples, clock interval, and the real number of decisions.
    times = [.011, .011 + gap] + [.011 + gap + i/30 for i in range(1, 14)]
    build = fx.sample
    with patch.object(fx, "sample", lambda h, at, prev, number:
                      build(h, times[number], times[number-1] if number else None, number=number)):
        source = fx.rows({5: (80, 14), 14: (80, 10)}, enemy_death=None)
    sampler = backend.local.sampler
    backend.local = fx.FakeLocal(source)
    backend.local.sampler = sampler
    backend.partner = fx.FakePartner(backend.local)
    backend._arm_frozen_duel()
    assert sampler.track_human_dispatch and backend.ledger.allow_short_miss_pair == paired
    backend.episode_id, backend.episode = "fixture:D_pvp:1", 1
    backend.opponent_style, backend.policy_version = "frozen_model", "frozen"
    backend.first_at, backend.deadline = source[0]["read_ended"], 180.
    backend.active = True
    backend.ledger.begin_episode(backend._combat_frame(source[0]), policy_version="frozen")
    backend.current = backend._frame(source[0])
    backend.episode_stats = dict(roll_requests=0, light_requests=0, controllable_steps=0, drain_steps=0,
        controllable_tactic_decisions=0, cancelled_sampled_actions=0, damage_taken=0., damage_dealt=0.)
    return source


@pytest.mark.parametrize("action", [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
@pytest.mark.parametrize("gap,late", [(.036081, .010184), (.04920, .00416), (.03300, -.0002)])
def test_one_late_choice_never_dispatched_and_next_tick_fresh(backend, action, gap, late):
    source = begin(backend, gap)
    edge = advance(backend, source, action=action, offset=late, checked=max(late, 0.) + .002)
    missed = backend.ledger.transitions[-1]
    assert edge.info["frozen_human_miss"] and not missed.trainable and not missed.interruption_reason
    assert missed.frozen_human_miss.actual_request_submitted is False
    assert missed.action.sampled_action == action
    assert missed.action.sampled_at == source[1]["read_ended"] + late
    assert missed.after.sampled_at == source[1]["read_ended"] and edge.reward == pytest.approx(-.2)
    assert not backend.local.runtime.submissions and backend._roll_input_commitment is None
    assert backend.episode_stats["cancelled_sampled_actions"] == 1
    with patch("pvpbot2.frozen_duel_handoff.time",
               SimpleNamespace(perf_counter=lambda: source[1]["read_ended"] + .007)):
        next_tick = advance(backend, source, action=(0, 0, 0), late=False)
    assert backend.local.strict_reads == [True, True]
    assert len(backend.local.runtime.submissions) == 1
    assert backend.ledger.transitions[-1].trainable
    assert next_tick.reward == pytest.approx(.04)


def test_second_late_choice_stops_without_keys(backend):
    source = begin(backend)
    advance(backend, source)
    with pytest.raises(ExternalInterruption, match="consecutive_frozen_human_miss"):
        advance(backend, source)
    assert backend.ledger.closed and backend.local.stop_reason
    assert not backend.local.runtime.submissions


def test_private_duel_pair_cancelled_not_replayed(backend, monkeypatch):
    monkeypatch.setenv('PVPBOT2_FROZEN_DROP_PAIR_V2','1')
    monkeypatch.setenv('PVPBOT2_FROZEN_2229','a'*64)
    source=begin(backend,.0337833,paired=True)
    assert backend.handoff_manifest()['consecutive_misses_allowed']==2
    for lag in (.0050614,.0075081):
        edge=advance(backend,source,action=(0,0,0),offset=lag-.001,checked=lag)
        assert edge.info['frozen_human_miss'] and not backend.ledger.transitions[-1].trainable
    assert not backend.local.runtime.submissions
    with pytest.raises(ExternalInterruption,match='consecutive_frozen_human_miss'):
        advance(backend,source)
    assert not backend.local.runtime.submissions


@pytest.mark.parametrize("fault", ["no_hp", "jitter", "late", "no_next_read", "stopped", "lost_row"])
def test_safety_guards_survive(backend, fault):
    source = begin(backend)
    match = {
        "no_hp": "incomplete_hp", "jitter": "observation_gap", "late": "out_of_bounds",
        "no_next_read": "stale_source", "stopped": "sampler_stopped", "lost_row": "out_of_bounds"
    }[fault]
    if fault == "no_hp":
        source[1]["hp_micro"]["complete"] = False
    if fault == "jitter":
        source[1]["frozen_human_jitter"] = {"trainable": False}
    if fault == "stopped":
        backend.local.sampler.stop_event.set()
    if fault == "lost_row":
        ts = source[1]["read_ended"]
        backend.local.sampler.human_dispatch_cutoff = lambda _: (2, ts, ts + .005)
    with (pytest.raises((RuntimeError, ExternalInterruption), match=match),
          patch("pvpbot2.frozen_duel_handoff.time",
                SimpleNamespace(perf_counter=lambda: source[0]["read_ended"] + .051))):
        advance(backend, source, late=fault != "no_next_read", checked=.04 if fault == "late" else .007)
    assert backend.local.stop_reason and not backend.local.runtime.submissions
