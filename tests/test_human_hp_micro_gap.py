"""Passive human peer only. No input, clocks, RPC or game processes."""
from copy import deepcopy

import pytest

from pvpbot2.hp_micro import HPHistory
from pvpbot2.live_io import mark_human_micro_gap
from pvpbot2.trajectory import micro_hp_events
from tests.test_human_sample_jitter import Recording
from tests.test_partner_frozen_model import harness
from tests.test_trajectory_micro import history


def case(*, gap=.0201922, changes=None, repeat=False):
    game = Recording()
    # Preserve all real HPHistory semantics: positive timestamps, one delayed
    # sample and skipped schedule slots but consecutive emitted indices.
    data = HPHistory()
    data.stream_id = game.hp.stream_id
    for slot in history(changes).rows:
        idx = slot['sequence']
        if idx in (12, 13, 14) or (repeat and idx in (19, 20, 21)):
            continue
        if idx == 15 or (repeat and idx == 22):
            slot['at'] = (idx - 4) * .005 + gap
            for actor in slot['slots']:
                actor['read_at'] = slot['at'] - .0001
        slot['sequence'] = len(data.rows)
        data.append(slot)
    game.hp = data
    return game


def row(game, end=.081):
    sample = game.row(end)
    sample['missed_slots'] = 0
    mark_human_micro_gap(sample)
    return sample


def notices(game):
    return [e for e in game.events if e['event'] == 'human_hp_micro_gap']


def test_only_the_unknown_window_is_quarantined_and_next_damage_is_preserved():
    g = case(changes={19: (80, 100)})
    c = g.core
    bad = row(g)
    original = deepcopy(bad)
    c.on_sample(bad)
    assert c.phase == 'opponent' and c.error is None and c.terminal is None
    assert bad == original and bad['external_gap'] and not bad['hp_micro']['complete']
    assert not bad['trainable'] and c._finite_life.quarantined_sequence == 2
    _, _, reason, _ = micro_hp_events(None, c._finite_life.previous, scope='combat')
    assert reason == 'hp_micro_incomplete_window'
    event, = notices(g)
    assert event['damage_unknown'] and not event['trainable'] and 'self_damage' not in event
    assert not any(e['event'] == 'combat_transition' and e['next_sequence'] == 2 for e in g.events)
    good = row(g, .115)
    c.on_sample(good)
    assert c.phase == 'opponent' and not c.error and not c.runtime.actions
    assert c._finite_life.previous_sequence == 3 and len(c._finite_life.seen_events) == 1
    assert g.events[-1]['event'] == 'combat_transition' and g.events[-1]['self_damage'] == 20
    assert not good['external_gap'] and 'human_hp_micro_gap_only' not in good


def test_following_zero_and_heal_still_latch_death_and_block_control():
    g = case(changes={19: (100, 0), 20: (100, 100)})
    g.core.on_sample(row(g))
    g.core.on_sample(row(g, .115))
    assert g.core.phase == 'death_draining' and not g.core.runtime.enabled
    assert g.core.terminal['dead_slots'] == [1] and len(g.core._finite_life.seen_events) == 2
    assert g.core._receipt_pending()


@pytest.mark.parametrize('changes', [
    {15: (80, 100)}, {15: (100, 0)}, {15: (100, 0), 16: (100, 100)},
    {15: (100, 80), 16: (100, 100)}, {12: (90, 100), 15: (90, 100), 16: (100, 100)}])
def test_never_quarantine_an_hp_edge(changes):
    g = case(changes=changes)
    g.core.on_sample(row(g))
    assert g.core.should_stop and not g.core.runtime.enabled and not notices(g)
    assert g.core._finite_life.previous_sequence == 1
    assert g.core.observation_failure['last_accepted_sequence'] == 1
    assert g.core.observation_failure['rejected_sequence'] == 2
    if changes == {15: (100, 0)}:
        # Raw zero fails the worker's precheck before any life exception.
        assert g.core.error == 'observation_external_interruption'
    else:
        assert g.core.error == 'finite_life_observation:counter_life:hp_micro_incomplete_window'
        assert g.core.observation_failure['human_hp_micro_gap_rejected']


@pytest.mark.parametrize('fault', [
    'source_error', 'invalid_ranges', 'empty', 'zero', 'identity', 'raw_identity', 'raw_hp', 'raw_max',
    'refill', 'death', 'death_clock', 'read_error', 'unknown_clock', 'old_anchor', 'stream', 'stale',
    'limit', 'count', 'anchor_sequence', 'gap', 'interval', 'reasons', 'watermark', 'seq', 'missed_slots',
    'start', 'bot', 'mode', 'owner', 'receipt', 'clock', 'round', 'armed', 'stop', 'fault', 'prior_gap',
    'closing', 'horizon', 'disabled', 'lock_recovery', 'maintenance', 'pending', 'other_life', 'no_mark',
    'slot_read', 'refill_animation', 'death_secondary'])
def test_invalid_or_concurrent_faults_still_interrupt(fault):
    g = case()
    c = g.core
    r = row(g)
    m, a, s = r['hp_micro'], r['slots'][0], r['input']
    if fault == 'source_error': m['source_error'] = 'broken'
    elif fault == 'invalid_ranges': m['invalid_ranges'] = [{}]
    elif fault == 'empty': m['end'] = {}
    elif fault == 'zero': m['zero_hp_observed_actors'] = ['enemy']
    elif fault == 'identity': m['end']['self']['identity'] = 999
    elif fault == 'raw_identity': a['local_id'] += 1
    elif fault == 'raw_hp': a['hp'] -= 1
    elif fault == 'raw_max': a['max_hp'] += 1
    elif fault == 'refill': a['hp'] = m['end']['self']['hp'] = 99
    elif fault == 'death': a['animation_a'] = 60502
    elif fault == 'death_clock': a['animation_internal_id'] = 60502
    elif fault == 'read_error': a['read_errors'] = {'hp': 'unavailable'}
    elif fault == 'unknown_clock': a['animation_clock_observed'] = False
    elif fault == 'old_anchor': m['end']['self']['at'] -= .03
    elif fault == 'stream': m['stream_id'] = 'new'
    elif fault == 'stale': g.now += .06
    elif fault == 'limit': m['max_gap_limit_s'] = .022
    elif fault == 'count': m['sample_count'] += 1
    elif fault == 'anchor_sequence': m['end']['enemy']['sample_sequence'] += 1
    elif fault == 'gap': m['max_gap_s'] = .021001
    elif fault == 'interval': r['interval_s'] = .051
    elif fault == 'reasons': m['reasons'].append('other')
    elif fault == 'watermark': m['watermark_at'] = r['read_ended']
    elif fault == 'seq': r['sequence'] += 1
    elif fault == 'missed_slots': r['missed_slots'] = 1
    elif fault == 'start': m['start']['enemy']['at'] += .0001
    elif fault == 'bot': c.human_controlled = False
    elif fault == 'mode': r['mode'] = 'death_draining'
    elif fault == 'owner': s['control_owner'] = 'policy'
    elif fault == 'receipt': c.final_receipt_id = 'closed'
    elif fault == 'clock': m['from_at'] += .0001
    elif fault == 'round': s['human_round'] += 1
    elif fault == 'armed': c.phase = 'armed'
    elif fault == 'stop': c.interrupt('operator')
    elif fault == 'fault': c.runtime.fault_reason = 'disconnected'
    elif fault == 'prior_gap': c.latest['external_gap'] = True
    elif fault == 'closing': c._pending_close = {'receipt_id': 'closed'}
    elif fault == 'horizon': c._script.end = g.now
    elif fault == 'disabled': s['enabled'] = False
    elif fault == 'lock_recovery': c.lock_recovery = {'recovery_id': 'busy'}
    elif fault == 'maintenance': c.maintenance_active = True
    elif fault == 'pending': s['pending'] = {'attack': True}
    elif fault == 'other_life': c._finite_life.dead_latched = (False, True)
    elif fault == 'no_mark': del r['human_hp_micro_gap_only']
    elif fault == 'slot_read': m['end']['self']['slot_read_at'] -= .03
    elif fault == 'refill_animation': a['animation_internal_id'] = 55200
    elif fault == 'death_secondary': a['animation_b'] = 60502
    c.on_sample(r)
    assert c.should_stop and not c.runtime.enabled and not notices(g)
    assert c._finite_life.previous_sequence == 1 and not c.runtime.actions


def test_existing_camera_gap_cannot_be_reclassified_and_raw_ingest_still_rejects():
    g = case()
    r = g.row(.081)
    with pytest.raises(ValueError, match='incomplete_window'):
        g.core._finite_life.ingest(r)
    r['external_gap'] = True
    mark_human_micro_gap(r)
    assert 'human_hp_micro_gap_only' not in r
    g.core.on_sample(r)
    assert g.core.should_stop and not notices(g)


@pytest.mark.parametrize('end', [.115, .095])
def test_second_overrun_in_the_same_life_stops_even_after_recovery(end):
    g = case(repeat=True)
    c = g.core
    c.on_sample(row(g))
    if end < .115:
        c.on_sample(row(g, end))
        assert not c.error
    c.on_sample(row(g, .115))
    assert len(notices(g)) == 1 and c.should_stop and not c.runtime.enabled


def test_immediate_followup_still_checks_the_anchor():
    g = case()
    g.core.on_sample(row(g))
    followup = row(g, .115)
    followup['hp_micro']['start']['self']['sample_sequence'] += 1
    g.core.on_sample(followup)
    assert g.core.should_stop and 'start_does_not_match' in g.core.error


def test_human_start_syncs_worker_sampler_and_life_before_rpc(harness, monkeypatch):
    from pvpbot2 import reactive_assets
    partner, calls = harness

    def mock_sync(*args):
        calls.append(('sync', reactive_assets.CODE_PATHS))
        return {'complete': True}

    monkeypatch.setattr(reactive_assets, 'sync_reactive_assets', mock_sync)
    partner.start(capture=False, reactive_opponents=True, human_controlled=True, hp_micro_source='process')
    assert ('push', 'scripts/game_worker.py') in calls[:-1]
    assert ('push', 'pvpbot2/live_io.py') in calls[:-1]
    assert calls[-2][0] == 'sync' and 'pvpbot2/roll_counter_worker.py' in calls[-2][1]
    assert calls[-1][:2] == ('rpc', 'start_process')
    assert '--human-controlled' in calls[-1][2]['args']
