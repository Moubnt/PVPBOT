"""Finite Flame Spear whiff contract; pure replay, no game/HP writes."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pvpbot2.combat_preferences import (
    CombatPreferenceConfig, ConfirmedAttack, ContinuousDamageEvent, PreferenceSample,
    PreferenceState, SlotSnapshot, advance_preferences, NEAR_BULLET_WHIFF_VERSION,
)
from pvpbot2.combat_preference_context import from_row
from pvpbot2.frame_data import FrameData


ROOT = Path(__file__).resolve().parents[1]
CONFIG = CombatPreferenceConfig(far_cost_per_second=0, whiff_cost=20,
    verified_attack_animation_ids=frozenset((884040000, 884040001, 884040005, 884040006)),
    near_bullet_whiff_version=NEAR_BULLET_WHIFF_VERSION)


@pytest.fixture(scope='module')
def frames():
    return FrameData.load()


def point(at, identity=884040001, phase=None, enemy_id=10000000, enemy_phase=None):
    return PreferenceSample(at, SlotSnapshot(True, 0, 0, identity, at if phase is None else phase, 20.),
        SlotSnapshot(True, 1, 0, enemy_id, at if enemy_phase is None else enemy_phase, 20.), hp_complete=True)


def run(rows, frames, *, damage_at=None, config=CONFIG, confirm_index=1):
    state = PreferenceState(); evidence = []; cost = 0.
    confirmation = ConfirmedAttack('finite_skill', rows[1].own.animation_id, rows[1].at)
    for index, (before, after) in enumerate(zip(rows, rows[1:]), 1):
        events = (ContinuousDamageEvent('enemy', 'damage', 'combat', after.at-.01, after.at, 147),) if index == damage_at else ()
        result = advance_preferences(state, before, after, frames, damage_events=events,
            confirmed_attacks=(confirmation,) if index == confirm_index else (), config=config)
        state = result.state; evidence.extend(result.evidence); cost += result.cost
    return state, evidence, cost


def ordinary_chain():
    rows = [point(0, 10000000)]
    for i in range(1, 44):
        at = i*.05
        identity = 884040000 if i <= 14 else 884040001
        phase = (i-1)*.05 if i <= 14 else (i-15)*.05
        rows.append(point(at, identity, phase))
    return rows


def test_opt_in_required_and_only_exact_static_source_supported(frames):
    rows = [point(0, 10000000), point(.05, phase=0), point(.10, phase=.05)]
    _, events, cost = run(rows, frames, config=replace(CONFIG, near_bullet_whiff_version=None))
    assert cost == 0 and any(e.reason == 'residual_attack_effect_track_not_verified_for_whiff' for e in events)
    with pytest.raises(ValueError):
        replace(CONFIG, near_bullet_whiff_version='all_bullets')

    class ChangedFrames:
        manifest = frames.manifest
        def describe(self, identity, phase=None):
            result = frames.describe(identity, phase)
            if identity == 884040001:
                result = dict(result, bullet_spawn_windows=[])
            return result
    _, events, cost = run(rows, ChangedFrames())
    assert cost == 0 and any(e.reason == 'near_bullet_static_contract_mismatch' for e in events)


def test_observed_startup_release_chain_charges_once_after_effect_and_game_time_tail(frames):
    state, events, cost = run(ordinary_chain(), frames)
    final = [e for e in events if e.status != 'pending']
    assert len(final) == 1 and final[0].status == 'whiff' and cost == -20
    assert state.resolved_action_ids == {'finite_skill'} and not state.pending_whiffs
    assert final[0].detail['observed_animation_ids'] == [884040000, 884040001]
    assert final[0].detail['damage_owner_inferred'] is False
    # A complete 001 attack through .4 is insufficient before .34 life + .25 grace.
    _, early, early_cost = run(ordinary_chain()[:29], frames)
    assert early_cost == 0 and not any(e.status == 'whiff' for e in early)


@pytest.mark.parametrize('damage_index', [22, 29, 32])
def test_real_damage_in_direct_window_bullet_life_or_tail_excludes_whiff(frames, damage_index):
    _, evidence, cost = run(ordinary_chain(), frames, damage_at=damage_index)
    assert cost == 0
    assert [e.status for e in evidence if e.status != 'pending'] == ['damage_observed']


@pytest.mark.parametrize('kind', ['hurt', 'clock_gap', 'unknown', 'restart', 'wrong_branch'])
def test_interruptions_unknowns_restarts_and_unreviewed_branches_never_charge(frames, kind):
    rows = ordinary_chain()
    i = 8 if kind == 'hurt' else 16
    if kind == 'hurt':
        rows[i] = point(rows[i].at, 5000, 0)
    elif kind == 'clock_gap':
        rows[i] = replace(rows[i], external_gap=True)
    elif kind == 'unknown':
        rows[i] = replace(rows[i], own=replace(rows[i].own, clock_reliable=False))
    elif kind == 'restart':
        i = 20; rows[i] = replace(rows[i], own=replace(rows[i].own, phase_s=0))
    else:
        rows[15] = replace(rows[15], own=replace(rows[15].own, animation_id=884040006))
    _, evidence, cost = run(rows, frames)
    assert cost == 0 and [e.status for e in evidence if e.status != 'pending'] == ['unknown']


def test_frozen_game_clocks_do_not_expire_bullet_by_wall_time(frames):
    rows = [point(0, 10000000)] + [point(i*.05, phase=(i-1)*.05) for i in range(1, 10)]
    # Both phases stop, but valid reads and HP observation continue for 2s.
    rows += [point(i*.05, phase=.4, enemy_phase=.45) for i in range(10, 50)]
    state, evidence, cost = run(rows, frames)
    assert cost == 0 and not any(e.status == 'whiff' for e in evidence)
    assert state.pending_whiff.near_bullet.remaining_game_s == pytest.approx(.34)


def test_actual_roll_during_possible_bullet_lifetime_prevents_whiff(frames):
    rows = ordinary_chain()
    rows[28] = point(rows[28].at, 884040001, rows[28].own.phase_s, 27110, .01)
    _, evidence, cost = run(rows, frames)
    assert cost == 0 and any(e.status == 'evaded' for e in evidence)


def test_original_long_startup_can_complete_its_own_bound_bullet_track(frames):
    rows = [point(0, 10000000)] + [point(i*.05, 884040000, (i-1)*.05) for i in range(1, 62)]
    _, evidence, cost = run(rows, frames)
    assert cost == -20 and [e.status for e in evidence if e.status != 'pending'] == ['whiff']


def test_source_exit_after_emission_keeps_finite_effect_and_hp_tail(frames):
    rows = [point(0, 10000000)]
    for i in range(1, 32):
        rows.append(point(i*.05, 884040001 if i < 12 else 10020111,
                          (i-1)*.05 if i < 12 else (i-12)*.05))
    _, evidence, cost = run(rows, frames)
    assert cost == -20 and len([e for e in evidence if e.status == 'whiff']) == 1


def test_delayed_confirmation_reuses_actual_edge_without_new_hp_reward(frames):
    _, evidence, cost = run(ordinary_chain(), frames, damage_at=1, confirm_index=2)
    assert cost == 0 and [e.status for e in evidence if e.status != 'pending'] == ['damage_observed']


def test_unverified_no_fp_successor_and_incomplete_hp_remain_unknown(frames):
    rows = ordinary_chain()
    no_fp = [replace(r, own=replace(r.own, animation_id={884040000:884040005,
        884040001:884040006}.get(r.own.animation_id, r.own.animation_id))) for r in rows]
    _, evidence, cost = run(no_fp, frames)
    assert cost == 0 and [e.status for e in evidence if e.status != 'pending'] == ['unknown']
    rows[26] = replace(rows[26], hp_complete=False)
    _, evidence, cost = run(rows, frames)
    assert cost == 0 and [e.reason for e in evidence if e.status != 'pending'] == ['hp_not_complete']


def test_own_attack_phase_freeze_never_completes_by_enemy_or_wall_progress(frames):
    rows = [point(0, 10000000)] + [point(i*.05, phase=(i-1)*.05) for i in range(1, 7)]
    rows += [point(i*.05, phase=.25) for i in range(7, 48)]
    state, evidence, cost = run(rows, frames)
    assert cost == 0 and state.pending_whiff is not None
    assert not state.pending_whiff.near_bullet.source_finished
    assert not any(e.status == 'whiff' for e in evidence)


def replay_recorded072(frames):
    selected = json.loads((ROOT/'runs/analysis/full_tactics_001/near_bullet_whiff072_audit/selected_chains.json').read_text(encoding='utf-8'))
    wanted = {r['sequence'] for c in selected['confirmed_chains'] for r in c['rows']}
    wanted |= {c['rows'][0]['sequence']-1 for c in selected['confirmed_chains']}
    raw = {}
    with (ROOT/selected['source']/'learner/samples.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sequence'] in wanted:
                raw[row['sequence']] = row
    def convert(row):
        sample = from_row(row, SimpleNamespace(sampled_at=row['read_ended'], mode='combat', external_gap=row['external_gap']))
        return replace(sample, hp_complete=row['hp_micro']['complete'])
    results = []
    for case in selected['confirmed_chains']:
        confirmation = case['confirmation']
        rows = [raw[case['rows'][0]['sequence']-1]] + [raw[r['sequence']] for r in case['rows']]
        state = PreferenceState(); evidence = []; total = 0.
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            before, after = convert(a), convert(b)
            events = tuple(ContinuousDamageEvent(**{k:e[k] for k in ContinuousDamageEvent.__dataclass_fields__})
                for e in case['raw_context_hp_events'] if before.at < e['interval_end'] <= after.at)
            confirmed = (ConfirmedAttack(confirmation['action_id'], confirmation['result_clock']['animation_id'],
                                         confirmation['observed_at']),) if i == 0 else ()
            result = advance_preferences(state, before, after, frames, damage_events=events,
                confirmed_attacks=confirmed, config=CONFIG)
            state = result.state; evidence.extend(result.evidence); total += result.cost
        final = [e.audit_dict() for e in evidence if e.status != 'pending']
        results.append(dict(action_id=confirmation['action_id'], cost=total, final=final,
            original_enemy_damage=sum(e['amount'] for e in case['raw_context_hp_events']
                if e['actor']=='enemy' and e['kind']=='damage')))
    return results


def test_recorded072_selected_five_damaging_two_interrupted_chains_get_no_whiff(frames):
    results = replay_recorded072(frames)
    assert len(results) == 7 and sum(r['cost'] for r in results) == 0
    assert sum(r['original_enemy_damage'] > 0 for r in results) == 5
    # a365 has an actual internal-clock gap before its eventual 156 HP hit.
    # The selected summary omitted the peer clock; raw rows remain decisive.
    assert Counter(e['status'] for r in results for e in r['final']) == {'damage_observed':4, 'unknown':3}
    reasons = Counter(e['reason'] for r in results for e in r['final'] if e['status']=='unknown')
    assert reasons == {'near_bullet_source_interrupted_or_successor_unverified':2,
                       'unreliable_animation_clock':1}
    assert all(len(r['final']) == 1 for r in results)
