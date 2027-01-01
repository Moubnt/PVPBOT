from copy import deepcopy
from types import SimpleNamespace

import pytest

from pvpbot2.guarded_roll import VERSION, guarded_roll_source


def source():
    own = dict(local_id=1, hp=100, valid=True, sample_ended=10.,
        animation_clock_observed=True, animation_clock_status='observed',
        animation_internal_id=10020210, animation_elapsed_seconds=.1,
        animation_duration_seconds=1., animation_speed=1., read_errors={},
        animation_clock_companion=dict(animation_id=10019000, elapsed_seconds=.1, duration_seconds=.5))
    return dict(sequence=2, read_ended=10., slots=[own, dict(local_id=2, hp=100, valid=True, sample_ended=10.)],
        input=dict(enabled=True, held=['s','space','guard'], pending={}))


def test_source_requires_actual_guard_sprint_and_fresh_actor_observation():
    row = source()
    expected = dict(version=VERSION, actor_id=1, sequence=2, sampled_at=10.,
                    body_animation_id=10020210, guard_animation_id=10019000)
    assert guarded_roll_source(row, 10., VERSION) == expected
    assert guarded_roll_source(row, 10., None) is None
    assert guarded_roll_source(row, 10.1, VERSION) is None
    with pytest.raises(ValueError):
        guarded_roll_source(row, 10., 'unknown')
    for keys in (['s','space'], ['s','guard'], ['space','guard']):
        changed = deepcopy(row)
        changed['input']['held'] = keys
        # An observed release layer need not still physically hold Guard.
        assert (guarded_roll_source(changed, 10., VERSION) is not None) == (keys == ['s','space'])
    for patch in (dict(animation_speed=2.), dict(animation_internal_id=10000000),
                  dict(read_errors={'animation_clock': 'error'}), dict(hp=0),
                  dict(animation_clock_companion=None)):
        changed = deepcopy(row)
        changed['slots'][0].update(patch)
        assert guarded_roll_source(changed, 10., VERSION) is None
    row['input']['pending']['space'] = {'request_id':'old'}
    assert guarded_roll_source(row, 10., VERSION) is None


def test_release_layer_can_use_transition_but_unknown_layer_cannot():
    row = source()
    row['input']['held'].remove('guard')
    row['slots'][0]['animation_clock_companion']['animation_id'] = 10019002
    assert guarded_roll_source(row, 10., VERSION)['guard_animation_id'] == 10019002
    row['slots'][0]['animation_clock_companion']['animation_id'] = 10019500
    assert guarded_roll_source(row, 10., VERSION) is None


def test_backend_completion_preserves_raw_sample_and_clears_only_matching_transaction():
    from pvpbot2.full_pvp_env import FullPVPBackend
    from pvpbot2.tactic_confirmation import TacticConfirmation
    tracker = TacticConfirmation([27032000], [27110], [5000])
    row = source()
    tracker.submit('roll-1', 1, row['slots'][0], 10., 10.)
    events = []
    runtime = SimpleNamespace(observe_guard_roll_walk=lambda r, **k: dict(
        event='guard_roll_walk_cancelled',request_id='roll-1'),
        snapshot=lambda: dict(enabled=True, held=['s','guard'], pending={}))
    backend = object.__new__(FullPVPBackend)
    backend.roll_timing_config = SimpleNamespace(guarded_roll_transition_version=VERSION)
    backend.local = SimpleNamespace(runtime=runtime)
    backend.episode_id = 'test'
    backend._learner_recovery = None
    backend._tail_active = False
    backend.tactic_confirmation = tracker
    backend.attack_whiff_cost_hp = 0
    backend.emit = lambda *a, **k: events.append((a,k))
    result = backend._observe_guarded_roll_completion(row)
    assert result['input']['held'] == ['s','guard']
    assert row['input']['held'] == ['s','space','guard']
    assert not tracker.snapshot()['pending']
    assert len(events) == 2
