"""Full-tactic whiff evidence stays separate from real HP reward events."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from pvpbot2.combat_preference_context import evaluate
from pvpbot2.combat_preferences import (CombatPreferenceConfig, ConfirmedAttack, ConfirmedLight,
                                      ContinuousDamageEvent, PreferenceState, advance_preferences)
from pvpbot2.trajectory import RewardConfig
from tests.test_combat_preferences import sample


CHARGE = 333301
RELEASE = 333302
MULTI = 333303
BULLET = 333304
CHARGE_ONLY = 333305
VERIFIED = frozenset((CHARGE, RELEASE, MULTI, BULLET, CHARGE_ONLY, 27032000))


class Frames:
    def describe(self, animation_id, phase_seconds=None):
        result = dict(animation_known=True, attacks_known=True, labels=[],
                      attack_windows=[], bullet_spawn_windows=[], iframes=[], iframes_known=False)
        if animation_id == CHARGE:
            windows = [(1., 1.1)]
        elif animation_id in (RELEASE, 27032000):
            windows = [(.1, .2)]
        elif animation_id == MULTI:
            windows = [(.1, .2), (.3, .4)]
        elif animation_id == BULLET:
            result['bullet_spawn_windows'] = [dict(start_seconds=.1, end_seconds=.2)]
            return result
        elif animation_id == 27110:
            result.update(labels=['Dodge'], iframes_known=True,
                          iframes=[dict(start_seconds=.0, end_seconds=.25, optional=False)])
            return result
        else:
            return result
        result['attack_windows'] = [dict(start_seconds=start, end_seconds=end)
            for start, end in windows if phase_seconds is None or end > phase_seconds]
        result['labels'] = ['Attack']
        return result


def point(at, identity=CHARGE, phase=None, **kwargs):
    source = sample(at, own_id=identity, own_phase=at if phase is None else phase, **kwargs)
    # Long charge bodies legitimately exceed the original fixture's one second.
    return replace(source, own=replace(source.own, duration_s=3.))


def advance(state, before, after, *, attacks=(), lights=(), damage=(), ids=VERIFIED):
    return advance_preferences(state, before, after, Frames(),
        confirmed_attacks=attacks, confirmed_lights=lights, damage_events=damage,
        config=CombatPreferenceConfig(far_cost_per_second=0., verified_attack_animation_ids=ids))


def settle(state, *, start=1., identity=CHARGE, damage=()):
    evidence, total = [], 0.
    before = point(start, identity)
    for index in range(1, 10):
        at = round(start + index * .05, 8)
        after = point(at, identity)
        result = advance(state, before, after, damage=damage if index == 1 else ())
        state, before = result.state, after
        total += result.cost
        evidence.extend(result.evidence)
    return state, total, evidence


def test_full_charge_confirmed_at_active_window_needs_no_animation_zero_phase():
    result = advance(PreferenceState(), point(.95), point(1.),
                     attacks=(ConfirmedAttack('charge1', CHARGE, 1.),))
    assert result.state.pending_whiff is not None
    assert result.state.pending_whiff.kind == 'attack_whiff'
    state, cost, evidence = settle(result.state)
    assert cost == -50
    assert len([item for item in evidence if item.status == 'whiff']) == 1
    assert state.resolved_action_ids == {'charge1'}


@pytest.mark.parametrize('previous_damage,previous_roll', [(False, False), (True, False), (False, True)])
def test_delivered_next_edge_confirmation_reuses_one_complete_evidence_edge_without_reissuing_hp(previous_damage, previous_roll):
    before = point(.95)
    active = point(1., enemy_id=27110 if previous_roll else 10000000,
                   enemy_phase=.05 if previous_roll else 0.)
    damage = (ContinuousDamageEvent('enemy', 'damage', 'combat', .99, 1., 80.),) if previous_damage else ()
    prior = advance(PreferenceState(), before, active, damage=damage)
    result = advance(prior.state, active, point(1.05),
                     attacks=(ConfirmedAttack('deferred-confirmation', CHARGE, 1.),))
    assert result.cost == 0
    state, cost, evidence = settle(result.state, start=1.05)
    combined = list(result.evidence) + evidence
    assert cost == (0 if previous_damage or previous_roll else -50)
    if previous_damage:
        assert any(item.status == 'damage_observed' for item in combined)
        assert prior.state.previous_edge.damage_events == damage
    if previous_roll:
        assert any(item.status == 'evaded' for item in combined)
    assert 'deferred-confirmation' in state.resolved_action_ids


def test_missing_previous_edge_or_already_past_window_stays_unknown():
    result = advance(PreferenceState(), point(1.), point(1.05),
                     attacks=(ConfirmedAttack('missing-prefix', CHARGE, 1.),))
    # The Attack begins exactly at source 1.0, so its entire damage interval is
    # still covered by this current reliable edge and is safe to bind.
    assert result.state.pending_whiff is not None
    late = advance(PreferenceState(), point(1.05), point(1.10),
                   attacks=(ConfirmedAttack('late', CHARGE, 1.10),))
    assert late.cost == 0 and not late.state.pending_whiffs
    assert any(item.reason == 'attack_started_before_complete_confirmation_edge' for item in late.evidence)
    multi = advance(PreferenceState(), point(.30, MULTI), point(.35, MULTI),
                    attacks=(ConfirmedAttack('past-first-hit', MULTI, .35),))
    assert multi.cost == 0 and not multi.state.pending_whiffs
    assert any(item.reason == 'attack_started_before_complete_confirmation_edge' for item in multi.evidence)


def test_enemy_iframe_seen_at_binding_source_is_not_lost_when_enemy_animation_changes():
    result = advance(PreferenceState(), point(.95, enemy_id=27110, enemy_phase=.10), point(1.),
                     attacks=(ConfirmedAttack('source-iframe', CHARGE, 1.),))
    assert result.cost == 0 and not result.state.pending_whiffs
    assert any(item.status == 'evaded' for item in result.evidence)


@pytest.mark.parametrize('bad_prefix', ['gap', 'incomplete', 'not_adjacent'])
def test_bad_previous_edge_cannot_be_used_to_invent_complete_attack_evidence(bad_prefix):
    before = point(.95)
    active = point(1.01)
    if bad_prefix == 'gap':
        active = replace(active, external_gap=True)
    elif bad_prefix == 'incomplete':
        active = replace(active, hp_complete=False)
    prior = advance(PreferenceState(), before, active)
    current_before = point(1.01 if bad_prefix != 'not_adjacent' else 1.02)
    result = advance(prior.state, current_before, point(1.06),
                     attacks=(ConfirmedAttack('bad-prefix', CHARGE, current_before.at),))
    assert result.cost == 0 and not result.state.pending_whiffs
    assert any(item.status == 'unknown' for item in result.evidence)


@pytest.mark.parametrize('identity,reason', [
    (BULLET, 'residual_attack_effect_track_not_verified_for_whiff'),
    (CHARGE_ONLY, 'no_actual_attack_window_observed'),
])
def test_bullet_or_charge_body_without_actual_attack_track_is_unknown_not_whiff(identity, reason):
    result = advance(PreferenceState(), point(.05, identity), point(.10, identity),
                     attacks=(ConfirmedAttack('not-direct', identity, .10),))
    assert result.cost == 0 and not result.state.pending_whiffs
    assert any(item.reason == reason and item.status == 'unknown' for item in result.evidence)


def test_unverified_actual_id_is_not_admitted_by_legacy_light_default():
    result = advance(PreferenceState(), point(.05, RELEASE), point(.10, RELEASE), ids=frozenset(),
                     attacks=(ConfirmedAttack('unverified', RELEASE, .10),))
    assert result.cost == 0
    assert any(item.reason == 'confirmed_animation_not_in_verified_attack_family' for item in result.evidence)


def test_duplicate_in_legacy_and_full_lists_is_charged_once():
    result = advance(PreferenceState(), point(.05, 27032000), point(.10, 27032000),
        attacks=(ConfirmedAttack('same-decision', 27032000, .10),),
        lights=(ConfirmedLight('same-decision', 27032000, .10),))
    assert len(result.state.pending_whiffs) == 1
    state, cost, evidence = settle(result.state, start=.10, identity=27032000)
    assert cost == -50
    assert len([item for item in evidence if item.status == 'whiff']) == 1
    repeated = advance(state, point(.60, 27032000), point(.65, 27032000),
                       attacks=(ConfirmedAttack('same-decision', 27032000, .10),))
    assert repeated.cost == 0 and not repeated.state.pending_whiffs


@pytest.mark.parametrize('hp_cost',[20.,50.])
def test_context_requires_real_confirmation_event_and_preserves_hp_units(hp_cost):
    config = RewardConfig(attack_whiff_cost_hp=hp_cost)
    state = None
    before = point(.05, RELEASE)
    total, evidence = 0., []
    for index in range(1, 11):
        after = point(round(.05 + index * .05, 8), RELEASE)
        event = dict(event='attack_animation_confirmed', action_id='release-decision',
                     result_clock=dict(animation_id=RELEASE), observed_at=.10)
        context = dict(before=before, after=after, frames=Frames(),
            verified_attack_animation_ids=[RELEASE], confirmed_attacks=[event] if index == 1 else [])
        result = evaluate(state, context,
            before=SimpleNamespace(sampled_at=before.at, self_max_hp=2000.),
            after=SimpleNamespace(sampled_at=after.at), events=(), config=config, reliable=True, terminal=False)
        state, before = result.state, after
        total += result.cost
        evidence.extend(result.evidence)
    assert total == pytest.approx(-hp_cost / 2000)
    assert len([item for item in evidence if item.status == 'whiff']) == 1
    context.update(before=point(.05, RELEASE), after=point(.10, RELEASE), confirmed_attacks=[
        dict(event='tactic_confirmed', tactic_name='heavy_hold', status='confirmed', action_id='charge-start',
             result_clock=dict(animation_id=RELEASE), observed_at=.10)])
    result = evaluate(None, context, before=SimpleNamespace(sampled_at=.05, self_max_hp=2000.),
                      after=SimpleNamespace(sampled_at=.10), events=(), config=config, reliable=True, terminal=False)
    assert not result.state.pending_whiffs and result.cost == 0
