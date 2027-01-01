"""Actual, reliable self-clock turn-stumble costs stay separate from HP."""
import json

import pytest

from pvpbot2.trajectory import CombatFrame, RewardConfig, SampledAction, TrajectoryRecorder


TARGET = 10026250  # Explicit probe-verified test input; the ledger has no built-in IDs.


def clock(animation_id, elapsed, at, *, observed=True, status="observed"):
    return {
        "observed": observed,
        "internal_id": animation_id if observed else None,
        "elapsed_s": elapsed if observed else None,
        "duration_s": 1.0 if observed else None,
        "status": status,
        "source": "test.internal_clock",
        "sampled_at": at,
    }


def frame(index, *, hp=100, enemy=100, mode="combat", external_gap=False, self_clock=None, valid=True):
    at = index * .05
    return CombatFrame(f"turn:{index}", "turn", at, hp, enemy, 100, 100,
                       valid=valid, mode=mode, external_gap=external_gap,
                       self_animation_clock=self_clock)


def action(before, *, tactic=0, maintenance=False):
    mask = (True,) * 16 if not maintenance else (True,) + (False,) * 8 + (True, False, False) + (True, False, False, False)
    return SampledAction(f"action:{before.sample_id}", before.sample_id, before.sampled_at + .001,
                         (0, 0, tactic), 0. if maintenance else -.7, mask, "p1")


def recorder(first, **config):
    result = TrajectoryRecorder(reward=RewardConfig(**config))
    result.begin_episode(first, policy_version="p1")
    return result


def test_cost_once_per_reliable_entry_and_same_id_phase_reset_with_saved_proof(tmp_path):
    first = frame(0, self_clock=clock(10020210, .4, 0))
    path = tmp_path / "transitions.jsonl"
    r = TrajectoryRecorder(
        reward=RewardConfig(turn_stumble_onset_cost=.1, turn_stumble_animation_ids=(TARGET,)), output=path)
    r.begin_episode(first, policy_version="p1")

    entered = r.record(action(first), frame(1, self_clock=clock(TARGET, 0, .05)))
    continued = r.record(action(entered.after), frame(2, self_clock=clock(TARGET, .05, .1)))
    reset = r.record(action(continued.after), frame(3, self_clock=clock(TARGET, .01, .15)))
    later = r.record(action(reset.after), frame(4, self_clock=clock(TARGET, .06, .2)))

    assert [t.turn_stumble_onset_cost_applied for t in (entered, continued, reset, later)] == [.1, 0, .1, 0]
    assert [t.reward for t in (entered, continued, reset, later)] == [-.1, 0, -.1, 0]
    assert entered.turn_stumble_onset_proof == {
        "version": "self_reliable_internal_turn_stumble_onset_v1", "actor": "self",
        "onset_kind": "animation_id_entry", "animation_id": TARGET,
        "before": {"sample_id": "turn:0", "sampled_at": 0., "internal_id": 10020210,
                   "elapsed_s": .4, "duration_s": 1., "source": "test.internal_clock"},
        "after": {"sample_id": "turn:1", "sampled_at": .05, "internal_id": TARGET,
                  "elapsed_s": 0., "duration_s": 1., "source": "test.internal_clock"},
    }
    assert reset.turn_stumble_onset_proof["onset_kind"] == "same_id_phase_reset"
    assert continued.turn_stumble_onset_proof is later.turn_stumble_onset_proof is None
    saved = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert saved[0]["reward_config"]["turn_stumble_animation_ids"] == [TARGET]
    assert saved[1]["turn_stumble_onset_cost_applied"] == .1
    assert saved[1]["turn_stumble_onset_proof"] == entered.turn_stumble_onset_proof


@pytest.mark.parametrize("before_clock,after_clock", [
    (clock(10020210, .4, 0, observed=False), clock(TARGET, 0, .05)),
    (clock(10020210, .4, 0), clock(TARGET, 0, .05, observed=False)),
    (clock(TARGET, .1, 0), clock(TARGET, .1000001, .05)),
])
def test_unreliable_prefix_or_nonreset_same_id_never_invents_onset(before_clock, after_clock):
    first = frame(0, self_clock=before_clock)
    r = recorder(first, turn_stumble_onset_cost=.1, turn_stumble_animation_ids=(TARGET,))
    t = r.record(action(first), frame(1, self_clock=after_clock))
    assert t.trainable and t.reward == 0
    assert t.turn_stumble_onset_cost_applied == 0
    assert t.turn_stumble_onset_proof is None


def test_gap_reset_maintenance_and_invalid_edges_never_charge_cost():
    first = frame(0, self_clock=clock(10020210, .4, 0))
    cases = [
        frame(3, self_clock=clock(TARGET, 0, .15)),
        frame(1, mode="reset", self_clock=clock(TARGET, 0, .05)),
        frame(1, external_gap=True, self_clock=clock(TARGET, 0, .05)),
        frame(1, valid=False, self_clock=clock(TARGET, 0, .05)),
    ]
    for after in cases:
        r = recorder(first, turn_stumble_onset_cost=.1, turn_stumble_animation_ids=(TARGET,))
        t = r.record(action(first), after)
        assert not t.trainable and t.reward is None
        assert t.turn_stumble_onset_cost_applied == 0
        assert t.turn_stumble_onset_proof is None

    maintenance_first = frame(0, mode="maintenance_live", self_clock=clock(10020210, .4, 0))
    r = recorder(maintenance_first, turn_stumble_onset_cost=.1, turn_stumble_animation_ids=(TARGET,))
    t = r.record(action(maintenance_first, maintenance=True),
                 frame(1, mode="maintenance_live", self_clock=clock(TARGET, 0, .05)))
    assert t.trainable and t.reward == 0
    assert t.turn_stumble_onset_cost_applied == 0 and t.turn_stumble_onset_proof is None


def test_cost_keeps_observed_hp_and_death_accounting():
    first = frame(0, hp=20, enemy=7, self_clock=clock(10020210, .4, 0))
    r = recorder(first, turn_stumble_onset_cost=.1, turn_stumble_animation_ids=(TARGET,))
    t = r.record(action(first), frame(1, hp=0, enemy=0, self_clock=clock(TARGET, 0, .05)))
    assert t.terminated and t.outcome == "simultaneous_death"
    assert sorted(event.amount for event in t.hp_events) == [7, 20]
    assert t.reward_before_turn_stumble_onset_cost == pytest.approx(.07 - .2)
    assert t.reward == pytest.approx(.07 - .2 - .1)


def test_disabled_default_preserves_reward_and_does_not_emit_onset_proof():
    first = frame(0, self_clock=clock(10020210, .4, 0))
    t = recorder(first).record(action(first), frame(1, enemy=80, self_clock=clock(TARGET, 0, .05)))
    assert t.reward == pytest.approx(.2)
    assert t.reward_before_turn_stumble_onset_cost == pytest.approx(.2)
    assert t.turn_stumble_onset_cost_applied == 0
    assert t.turn_stumble_onset_proof is None


@pytest.mark.parametrize("kwargs", [
    {"turn_stumble_onset_cost": -.001, "turn_stumble_animation_ids": (TARGET,)},
    {"turn_stumble_onset_cost": 1.001, "turn_stumble_animation_ids": (TARGET,)},
    {"turn_stumble_onset_cost": float("nan"), "turn_stumble_animation_ids": (TARGET,)},
    {"turn_stumble_onset_cost": .1, "turn_stumble_animation_ids": ()},
    {"turn_stumble_onset_cost": .1, "turn_stumble_animation_ids": [TARGET]},
    {"turn_stumble_onset_cost": .1, "turn_stumble_animation_ids": (TARGET, TARGET)},
    {"turn_stumble_onset_cost": .1, "turn_stumble_animation_ids": (True,)},
])
def test_cost_requires_explicit_verified_id_tuple(kwargs):
    with pytest.raises(ValueError):
        RewardConfig(**kwargs)
