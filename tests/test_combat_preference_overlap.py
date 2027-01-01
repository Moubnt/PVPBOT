from pvpbot2 import combat_preferences as draft
from pvpbot2.combat_preferences import ConfirmedLight, ContinuousDamageEvent, PreferenceSample, SlotSnapshot


class Frames:
    def describe(self, animation_id, phase_seconds=None):
        if animation_id == 27032000:
            return {"animation_known": True, "attacks_known": True, "iframes_known": False, "labels": ["Attack"],
                    "attack_windows": [{"start_seconds": .10, "end_seconds": .20,
                                        "active_now": phase_seconds is not None and .10 <= phase_seconds < .20}], "iframes": []}
        if animation_id == 27110:
            return {"animation_known": True, "attacks_known": False, "iframes_known": True, "labels": ["Dodge"],
                    "attack_windows": [], "iframes": [{"start_seconds": .12, "end_seconds": .22, "optional": False}]}
        return {"animation_known": True, "attacks_known": False, "iframes_known": False, "labels": ["Idle"],
                "attack_windows": [], "iframes": []}


def sample(at, own_id=0, own_phase=0., enemy_id=0, enemy_phase=0., gap=False):
    own = SlotSnapshot(True, 0., 0., own_id, own_phase, 1.)
    enemy = SlotSnapshot(True, 1., 0., enemy_id, enemy_phase, 1.)
    return PreferenceSample(at, own, enemy, hp_complete=True, external_gap=gap)


def step(state, before, after, confirmations=(), damage=()):
    return draft.advance_preferences(state, before, after, Frames(), confirmed_lights=confirmations,
                                    damage_events=damage, config=draft.CombatPreferenceConfig(settlement_grace_s=.25))


def test_two_confirmed_lights_can_settle_while_the_second_is_already_active():
    state = draft.PreferenceState()
    result = step(state, sample(0.), sample(.05, 27032000, .15),
                  (ConfirmedLight("a1", 27032000, .05),))
    state = result.state
    result = step(state, sample(.05, 27032000, .15), sample(.10, 27032000, .25)); state = result.state
    # a1 is waiting for natural HP settlement.  The second confirmation must
    # bind instead of being dropped as "another_light_instance_already_pending".
    result = step(state, sample(.10, 27032000, .25), sample(.15, 27032000, .15),
                  (ConfirmedLight("a2", 27032000, .15),)); state = result.state
    assert {item.action_id for item in state.pending_whiffs} == {"a1", "a2"}
    assert not any(item.reason == "another_light_instance_already_pending" for item in result.evidence)
    result = step(state, sample(.15, 27032000, .15), sample(.20, 27032000, .25)); state = result.state
    final_ids, total_cost = [], 0.
    for at in (.25, .30, .35, .40, .45):
        result = step(state, sample(at - .05), sample(at)); state = result.state
        total_cost += result.cost
        final_ids.extend(item.decision_action_id for item in result.evidence if item.status == "whiff")
    # a1 settles at .35 and a2 at .45, each exactly once.
    assert final_ids == ["a1", "a2"]
    assert total_cost == -100.
    assert state.resolved_action_ids == frozenset({"a1", "a2"})
    assert state.pending_whiffs == ()


def test_replayed_confirmed_action_cannot_be_charged_twice():
    state = draft.PreferenceState(resolved_action_ids=frozenset({"already"}))
    result = step(state, sample(0.), sample(.05, 27032000, .15),
                  (ConfirmedLight("already", 27032000, .05),))
    assert result.cost == 0
    assert [item.reason for item in result.evidence if item.decision_action_id == "already"] == [
        "duplicate_or_already_resolved_light_action_id"]


def test_later_damage_is_conservatively_not_assigned_away_from_first_settlement():
    state = draft.PreferenceState()
    result = step(state, sample(0.), sample(.05, 27032000, .15), (ConfirmedLight("a1", 27032000, .05),)); state = result.state
    result = step(state, sample(.05, 27032000, .15), sample(.10, 27032000, .25)); state = result.state
    # a2's actual window begins at .10; attribution to a1's settlement is
    # deliberately unavailable, so this same-edge enemy damage protects a1.
    event = ContinuousDamageEvent("enemy", "damage", "combat", .11, .12, 100.)
    result = step(state, sample(.10, 27032000, .25), sample(.15, 27032000, .15),
                  (ConfirmedLight("a2", 27032000, .15),), (event,)); state = result.state
    a1_statuses = [item.status for item in result.evidence if item.decision_action_id == "a1"]
    for at in (.20, .25, .30, .35, .40, .45):
        result = step(state, sample(at - .05), sample(at)); state = result.state
        a1_statuses.extend(item.status for item in result.evidence if item.decision_action_id == "a1")
    assert "a1" in state.resolved_action_ids
    assert "damage_observed" in a1_statuses and "whiff" not in a1_statuses


def test_second_roll_exemption_does_not_move_first_fixed_attack_window_and_gap_clears_all():
    state = draft.PreferenceState()
    result = step(state, sample(0.), sample(.05, 27032000, .15), (ConfirmedLight("a1", 27032000, .05),)); state = result.state
    result = step(state, sample(.05, 27032000, .15), sample(.10, 27032000, .25)); state = result.state
    result = step(state, sample(.10, 27032000, .25), sample(.15, 27032000, .15, 27110, .15),
                  (ConfirmedLight("a2", 27032000, .15),)); state = result.state
    assert any(item.status == "evaded" and item.decision_action_id == "a2" for item in result.evidence)
    for at in (.20, .25, .30, .35):
        result = step(state, sample(at - .05), sample(at)); state = result.state
    assert any(item.status == "whiff" and item.decision_action_id == "a1" for item in result.evidence)

    state = draft.PreferenceState()
    result = step(state, sample(0.), sample(.05, 27032000, .15), (ConfirmedLight("g1", 27032000, .05),)); state = result.state
    result = step(state, sample(.05, 27032000, .15), sample(.10, 27032000, .25)); state = result.state
    result = step(state, sample(.10, 27032000, .25), sample(.15, 27032000, .15), (ConfirmedLight("g2", 27032000, .15),)); state = result.state
    assert {item.action_id for item in state.pending_whiffs} == {"g1", "g2"}
    result = step(state, sample(.15, 27032000, .15), sample(.20, 27032000, .18, gap=True))
    assert result.state.pending_whiffs == ()
    assert sum(item.reason == "external_gap" for item in result.evidence) >= 2
