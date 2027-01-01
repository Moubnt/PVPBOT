"""Bounded real three-window replay; no device/model/optimizer access."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from pvpbot2.trajectory import (
    CombatFrame, DeathBoundaryConfig, PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM,
    RewardConfig, SampledAction, TrajectoryRecorder,
)
from tests.test_trajectory import action

EVIDENCE = Path(__file__).resolve().parents[1] / "runs/analysis/d_pressure_delay_two_window_001"


def fixture():
    rows = json.loads((EVIDENCE / "raw_transitions.json").read_text(encoding="utf-8"))[1:]
    return [deepcopy(rows[0]["before"])] + [deepcopy(r["after"]) for r in rows], [r["action"] for r in rows]


def replay(documents, actions, *, start=0, enabled=True, mechanism=PREVIOUS_WINDOW_FLOOR_REFILL_MECHANISM, max_gap=.075):
    frames = [CombatFrame(**d) for d in documents]
    recorder = TrajectoryRecorder(max_gap_s=max_gap,
        reward=RewardConfig(verified_mod_terminal_settlement=enabled, mechanism_id=mechanism if enabled else None),
        death_boundary=DeathBoundaryConfig(mode="drain_original_lives", max_tail_s=20, threat_coverage_id="fixture"))
    recorder.begin_episode(frames[start], policy_version=actions[0]["policy_version"])
    rows = []
    for i in range(start, len(actions)):
        rows.append(recorder.record(SampledAction(**actions[i]), frames[i+1]))
        if recorder.closed:
            break
    return recorder, rows


def test_real_refill_unknown_death_only_current_one_preserves_prior_records():
    docs, actions = fixture()
    raw = deepcopy(docs)
    recorder, rows = replay(docs, actions)
    assert all(t.trainable for t in rows)
    first, middle, last = rows
    assert [(e.kind, e.amount, e.source) for e in first.hp_events] == [("damage", 63, "hp_micro"), ("healing", 2374, "hp_micro")]
    assert middle.hp_events == () and middle.reward == 0
    assert middle.after.enemy_animation_clock == raw[2]["enemy_animation_clock"]
    assert middle.after.enemy_animation_clock["elapsed_s"] is None
    assert [(e.kind, e.amount, e.source) for e in last.hp_events] == [("damage", 1, "terminal_settlement")]
    assert first.reward + last.reward == pytest.approx(64/2375)
    assert last.newly_dead == last.dead_latched == (False, True)
    assert not last.terminated and not last.truncated and last.boundary_pending == "death"
    assert not last.terminal_hp_incomplete and last.outcome is None
    assert last.after.enemy_hp == 2375 and last.after.raw_full_hp[1] == 2375
    proof = last.hp_events[0].proof
    assert proof["variant"] == "death_floor_one_refilled_before_one_unavailable_clock"
    assert proof["previously_recorded_transition"] == first.transition_id
    assert proof["intervening_recorded_transition"] == middle.transition_id
    assert not proof["unavailable_clock_interpolated"] and not proof["observed_zero"]
    assert proof["prior_raw_healing_unchanged"] and proof["raw_micro_event"]["event_seq"] == 39961
    assert proof["observed_death_delay_after_refill_s"] == pytest.approx(.1019157)
    assert proof["refill_age_limit_s"] == pytest.approx(.046823+.0476913+1/30)
    assert proof["onset_late_allowance_s"] == pytest.approx(.0476913+1/30)
    assert docs == raw
    snapshots = [t.to_dict() for t in rows]
    row2001 = json.loads((EVIDENCE / "raw_sample_2001.json").read_text(encoding="utf-8"))
    fresh = CombatFrame.from_sample(row2001, episode_id=last.after.episode_id, mode="combat")
    later = recorder.record(action(last.after, maintenance=True, version=actions[0]["policy_version"]), fresh)
    assert later.trainable and later.reward == 0 and not later.newly_dead[1]
    assert not any(e.source == "terminal_settlement" for e in later.hp_events)
    assert [t.to_dict() for t in recorder.transitions[:3]] == snapshots


@pytest.mark.parametrize("fault", ["skip_refill", "skip_both", "disabled", "wrong_mechanism", "floor_two",
    "known_middle", "malformed_unknown", "unknown_current", "public_only_current", "old_death_anchor",
    "old_phase", "current_speed", "missing_speed", "stale_anchor", "refill_too_old", "onset_too_late",
    "refill_incomplete", "middle_incomplete", "current_incomplete", "actual_micro_gap", "control_gap",
    "external_gap", "identity_changed", "max_hp_changed", "stream_changed", "middle_hp_event", "current_hp_event"])
def test_rejects_any_extra_ambiguity_without_changing_past_rewards(fault):
    docs, actions = fixture()
    kwargs = {}
    if fault == "skip_refill": kwargs["start"] = 1
    elif fault == "skip_both": kwargs["start"] = 2
    elif fault == "disabled": kwargs["enabled"] = False
    elif fault == "wrong_mechanism": kwargs["mechanism"] = "unverified_other_profile"
    elif fault == "floor_two":
        docs[1]["hp_micro"]["events"][0]["new"] = 2
        docs[1]["hp_micro"]["events"][1]["old"] = 2
    elif fault == "known_middle":
        docs[2]["enemy_animation_clock"].update(observed=True, status="observed", internal_id=10000000, elapsed_s=.15, duration_s=3.)
    elif fault == "malformed_unknown": docs[2]["enemy_animation_clock"]["internal_id"] = 10000000
    elif fault == "unknown_current": docs[3]["enemy_animation_clock"]["observed"] = False
    elif fault == "public_only_current":
        docs[3]["enemy_animation_clock"].update(internal_id=10000000, animation_a=60502)
    elif fault == "old_death_anchor": docs[1]["enemy_animation_clock"]["internal_id"] = 60502
    elif fault == "old_phase": docs[3]["enemy_animation_clock"]["elapsed_s"] = .2
    elif fault == "current_speed": docs[3]["enemy_animation_clock"]["speed"] = 2.
    elif fault == "missing_speed": docs[2]["enemy_animation_clock"]["speed"] = 2.
    elif fault == "stale_anchor": docs[1]["enemy_animation_clock"]["sampled_at"] -= .2
    elif fault == "refill_too_old":
        events = docs[1]["hp_micro"]["events"]
        events[0].update(at=docs[0]["sampled_at"]+.01, previous_sample_at=docs[0]["sampled_at"]+.005)
        events[1].update(at=docs[0]["sampled_at"]+.02, previous_sample_at=docs[0]["sampled_at"]+.015)
    elif fault == "onset_too_late": docs[3]["enemy_animation_clock"]["elapsed_s"] = 0.
    elif fault.endswith("_incomplete"):
        docs[{"refill_incomplete": 1, "middle_incomplete": 2, "current_incomplete": 3}[fault]]["hp_micro"]["complete"] = False
    elif fault == "actual_micro_gap": docs[2]["hp_micro"]["max_gap_s"] = .021
    elif fault == "control_gap": kwargs["max_gap"] = .045
    elif fault == "external_gap": docs[2]["external_gap"] = True
    elif fault == "identity_changed": docs[2]["enemy_identity"] += 100
    elif fault == "max_hp_changed": docs[2]["enemy_max_hp"] += 1
    elif fault == "stream_changed": docs[2]["hp_micro"]["stream_id"] = "new-stream"
    elif fault in ("middle_hp_event", "current_hp_event"):
        i = 2 if fault == "middle_hp_event" else 3
        micro = docs[i]["hp_micro"]
        at = micro["from_at"]+.02
        old = docs[i]["self_hp"]
        micro["events"] = [dict(actor="self", old=old, new=old-1, max_hp=docs[i]["self_max_hp"],
            identity=docs[i]["self_identity"], at=at, previous_sample_at=at-.005, sample_sequence=19988,
            event_seq=39977, kind="damage", reliable_interval=True)]
        docs[i]["self_hp"] = micro["end"]["self"]["hp"] = old-1
        if i == 2:
            docs[3]["self_hp"] = docs[3]["hp_micro"]["start"]["self"]["hp"] = docs[3]["hp_micro"]["end"]["self"]["hp"] = old-1
    _, rows = replay(docs, actions, **kwargs)
    assert not any(e.source == "terminal_settlement" for t in rows for e in t.hp_events), fault
    assert not rows[-1].trainable or not rows[-1].newly_dead[1], fault


def test_more_than_one_unknown_is_not_a_history_search():
    docs, actions = fixture()
    # Use the actual next HP window, preserving a real complete HP chain.
    row2001 = json.loads((EVIDENCE / "raw_sample_2001.json").read_text(encoding="utf-8"))
    last = CombatFrame.from_sample(row2001, episode_id=docs[-1]["episode_id"], mode="combat")
    docs[3]["enemy_animation_clock"].update(observed=False, status="unavailable", internal_id=None,
        elapsed_s=None, duration_s=None)
    docs[3]["enemy_death_animation"] = False
    actions.append(asdict(action(CombatFrame(**docs[3]), version=actions[0]["policy_version"])))
    docs.append(asdict(last))
    _, rows = replay(docs, actions)
    assert all(t.trainable for t in rows[:-1])
    assert not rows[-1].trainable and rows[-1].terminal_hp_incomplete
    assert not any(e.source == "terminal_settlement" for t in rows for e in t.hp_events)


def test_prior_transition_must_be_consumed_and_same_original_life():
    docs, actions = fixture()
    for fault in ("not_trainable", "latched", "different_episode", "different_version"):
        recorder, rows = replay(docs[:3], actions[:2])
        first = recorder.transitions[-2]
        if fault == "not_trainable": first = replace(first, trainable=False)
        elif fault == "latched": first = replace(first, dead_latched=(False, True))
        elif fault == "different_episode": first = replace(first, before=replace(first.before, episode_id="other-life"))
        else: first = replace(first, action=replace(first.action, policy_version="different-policy"))
        recorder.transitions[-2] = first  # Pure adversarial fixture, never a production mutation.
        last = recorder.record(SampledAction(**actions[-1]), CombatFrame(**docs[-1]))
        assert not last.trainable and last.terminal_hp_incomplete, fault
        assert not any(e.source == "terminal_settlement" for e in last.hp_events), fault
