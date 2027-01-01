"""All tests use synthetic local logs. They do not open games or depend on runs/."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.desk.experience_data import Experience, check_arrays, targets
from scripts.desk import experience_frozen as frozen


def row(i):
    return dict(sequence=i, read_ended=i / 32, input=dict(enabled=True, held=[]),
                hp_micro=dict(complete=True, stream_id='local', events=[]),
                slots=[dict(local_id=1, hp=500, max_hp=500, valid=True),
                       dict(local_id=2, hp=1000, max_hp=1000, valid=True)])


def combat():
    rows = [row(i) for i in range(66)]
    for i, actor, hp, old, new in ((1, 'self', 500, 500, 450), (17, 'enemy', 1000, 1000, 800),
                                  (34, 'self', 500, 450, 350), (65, 'enemy', 1000, 800, 0)):
        rows[i]['hp_micro']['events'].append(dict(kind='damage', actor=actor, old=old, new=new,
              reliable_interval=True, event_seq=i, identity=1 if actor == 'self' else 2,
              max_hp=hp, at=rows[i]['read_ended']))
        for r in rows[i:]:
            r['slots'][0 if actor == 'self' else 1]['hp'] = new
    return rows


def test_outcomes_follow_local_clock_and_exclude_previous_damage():
    g, v, audit = targets(combat(), [1000, 150])
    assert audit['terminal_verified'] and v[:-1].all() and not v[-1].any()
    np.testing.assert_allclose(g[0], [[0, .1], [.2, .1], [.2, .3]])
    # Damage at t=1/32 belongs to the previous step. The horizon includes its right edge.
    np.testing.assert_allclose(g[1], [[.2, 0], [.2, 0], [1, .2]])
    np.testing.assert_allclose(g[-2], [[.8, 0]] * 3)


def test_unconfirmed_terminal_and_gaps_cannot_create_no_damage_labels():
    rows = combat()
    rows[17]['hp_micro']['complete'] = False
    _, v, audit = targets(rows, [1000, 151])
    assert not audit['terminal_verified']
    assert v[0].tolist() == [True, False, False]
    assert not v[17].any() and not v[-2].any()


def test_out_of_order_or_identity_change_is_not_joined():
    rows = combat()
    rows[2]['slots'][1]['local_id'] = 3
    with pytest.raises(ValueError, match='identity'):
        targets(rows, [1000, 150])
    rows = combat()
    rows[2]['sequence'] = 1
    with pytest.raises(ValueError, match='non-monotone'):
        targets(rows, [1000, 150])


def episode(num):
    ident = f'r:D_pvp:{num}'
    return dict(episode_id=ident, final_receipt_id=ident + ':receipt', policy_version=7, steps=10,
                terminal=True, truncated=False, boundary_kind='death', damage_dealt=1000, damage_taken=150,
                opponent_style='frozen_model', opponent_equipment_sha256='gear',
                opponent_arm_verified_sha='model', opponent_model_manifest_sha256='model')


def test_same_game_same_split_both_views_and_no_actor_targets(tmp_path):
    data = Experience()
    args = dict(seq=np.array([0, 1]), obs=np.zeros((2, 8822), np.float32), actions=np.zeros((2, 3), int),
                masks=np.ones((2, 28), bool), request=['a0', 'a1'], origin=['recorded_frozen_decision']*2,
                human=False)
    data.add(episode(1), combat(), **args, side=1, validation=True)
    with pytest.raises(ValueError, match='split'):
        data.add(episode(1), combat(), **args, side=0, validation=False)
    data.add(episode(1), combat(), **args, side=0, validation=True)
    path = tmp_path/'test.npz'
    data.save(path)
    with np.load(path, allow_pickle=False) as z:
        assert z['game_id'].tolist() == [0]*4 and z['side'].tolist() == [1, 1, 0, 0]
        assert z['validation'].all()
        assert not {'log_prob', 'value', 'advantage', 'reward'}.intersection(z.files)


@pytest.mark.parametrize('idx', [0, 9, 12])
def test_each_action_head_uses_recorded_mask(idx):
    masks = np.ones((1, 28), bool)
    masks[0, idx] = False
    with pytest.raises(ValueError, match='support'):
        check_arrays(np.zeros((1, 8822)), np.zeros((1, 3), int), masks)


def completed():
    episodes = [episode(i) for i in range(1, 15)]
    rollout = dict(optimizer_completed=True, status='complete_boundary', actual_steps=20,
                   eligible_for_training_steps=20, discarded_steps=0, rollout_inference={'policy_version': 7},
                   terminal_sample_id='r:D_pvp:8:8200')
    batch = dict(sampled_steps=20, rollout=rollout, frozen_opponent_bouts=[dict(e) for e in episodes[6:8]])
    summary = dict(mode='train', run_id='r', status='stopped_after_bounded_run', training_batches=[batch])
    return summary, episodes


def test_completed_optimizer_only_excludes_both_evaluations():
    summary, episodes = completed()
    assert frozen.optimized(summary, episodes) == episodes[6:8]
    summary['training_batches'][0]['rollout']['optimizer_completed'] = False
    with pytest.raises(ValueError, match='optimizer'):
        frozen.optimized(summary, episodes)


def test_duplicate_or_wrong_model_receipt_rejected():
    summary, episodes = completed()
    episodes[7]['opponent_arm_verified_sha'] = 'other'
    with pytest.raises(ValueError, match='receipts'):
        frozen.optimized(summary, episodes)
    with pytest.raises(ValueError, match='duplicate'):
        frozen.optimized(summary, episodes + episodes[:1])


def frozen_entries():
    aid = 'r:opponent:3:a0'
    config = dict(run_id='r', node_id='partner', round_id=3, opponent_config=dict(style='frozen_model',
        model_manifest_sha256='model', equipment_sha256='gear'),
        frozen_metadata=dict(model_manifest_sha256='model', policy_version=4))
    record = dict(run_id='r', decision_id=aid, decision_origin='frozen_policy', opponent_style='frozen_model',
        cancelled=False, request=dict(action_id=aid), observation_sequence=1, observation_at=1/32,
        observation_sha256='0'*64, policy_version=4, lifecycle=dict(maintenance_active=False, death_draining=False),
        sampled_action=[0, 0, 0], actual_mask=[True]*28, sampled_at=.04)
    entries = ({'r:D_pvp:1': config}, {3: 0}, {3: [record]}, {aid: ([0, 0, 0], [True]*28, .05)}, {})
    actor = dict(source={'policy_version': 4}, normalization={}, decision_period_s=.1)
    return entries, actor


@pytest.mark.parametrize('field,value', [('sampled_action', [2, 1, 0]), ('actual_mask', [False]*28),
    ('sampled_at', .06), ('observation_at', .02), ('decision_origin', 'script'), ('cancelled', True),
    ('policy_version', 5)])
def test_reject_action_or_mask_not_matching_actuator_and_frame(field, value):
    entries, actor = frozen_entries()
    entries[2][3][0][field] = value
    with pytest.raises(ValueError, match='unverified|unconfirmed'):
        frozen.add_frozen(Experience(), episode(1), combat(), actor, entries, None, False)


def test_declared_last_frame_offsets_and_no_future_rows(monkeypatch):
    seen = []
    class Observer:
        def __init__(self, frames, config):
            pass

        def build(self, slots, *, now, control):
            seen.append(now)
            return SimpleNamespace(valid=True, external_interrupt=False, short=[np.arange(232) + now])

        def schema_manifest(self):
            return {'sha256': 'test'}

    monkeypatch.setattr(frozen, 'ObservationRuntime', Observer)
    schema = dict(short_names=list(frozen.COLUMNS), config={}, sha256='test')
    obs, columns = frozen.rebuild(schema, None, combat(), [1, 3], {})
    assert seen == [i / 32 for i in range(4)]
    assert len(columns) == 25 and obs.shape == (2, 8822)
    np.testing.assert_array_equal(obs[0, 6960:6985], np.arange(25)+1/32)
    assert not obs[:, :6960].any() and not obs[:, 6985:].any()
