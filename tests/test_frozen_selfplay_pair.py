from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pvpbot2.full_opponent_resources import FullOpponentResources, FrozenSelfplayPair
from pvpbot2.full_pvp_env import FullPVPBackend


def resource(digest):
    actor = Mock(spec=FullOpponentResources)
    actor.manifest_sha256 = digest
    actor.equipment_sha256 = "identical equipment"
    actor.equipment = {"configuration_id": "mirror"}
    actor.active = None
    actor.adapter = Mock()
    actor.adapter.backend.full_tactic_manager.resource_tactics = True
    actor.adapter.actor.manifest = dict(weights_sha256=digest, decision_period_s=.1, learning=False)
    actor.adapters = {"frozen_model": actor.adapter}
    return actor


def test_only_one_verified_actor_can_own_each_round():
    a, b = resource("one"), resource("two")
    pair = FrozenSelfplayPair(a, b)
    args = dict(style="frozen_model", model_manifest_sha256="two")
    assert pair.new_round(args, round_id=1) is b.new_round.return_value
    assert pair.manifest_sha256 == "two"
    b.active = SimpleNamespace(retired=False)
    args["model_manifest_sha256"] = "one"
    with pytest.raises(ValueError):
        pair.new_round(args, round_id=2)
    a.new_round.assert_not_called()
    b.active.retired = True
    pair.new_round(args, round_id=2)
    assert pair.manifest_sha256 == "one"
    args["model_manifest_sha256"] = "unknown"
    with pytest.raises(ValueError):
        pair.new_round(args, round_id=3)


def test_primary_in_every_exam_and_after_an_interrupted_batch(tmp_path):
    env = object.__new__(FullPVPBackend)
    env.frozen_model_bundle = dict(manifest_sha256="one")
    env.alternate_frozen_bundle = dict(manifest_sha256="two")
    env.training_pair_versions = (1, 2)
    env.training_opponent_index = None
    env.run_id, env.output, env.episode, env.emit = "run", tmp_path, 0, Mock()
    assert env.select_frozen_opponent(10) is env.frozen_model_bundle
    with pytest.raises(InterruptedError), env.alternate_training_opponents(1):
        assert env.select_frozen_opponent(10) is env.alternate_frozen_bundle
        env.training_opponent_index += 1
        assert env.select_frozen_opponent(10) is env.frozen_model_bundle
        raise InterruptedError()
    assert env.select_frozen_opponent(10) is env.frozen_model_bundle
    assert env.training_opponent_index is None


def test_desk_shows_actual_training_opponent_and_restores_primary_for_exam(tmp_path):
    from pvpbot2 import desk_session as session, training_desk as desk
    source = tmp_path / "initial"
    run = tmp_path / "live"
    desk.save(source / "manifest.json", {"manifest": {"policy_version": 10}})
    desk.save(run / "frozen_pair_status.json", dict(mode="training", learner=10, opponent=2))
    state = dict(model=10, opponent_binding={"opponent_version": 1})
    progress = dict(current_run=str(run), fixed=dict(source_initial=str(source), skip_initial_evaluation=True))
    assert session.live_fields(progress, state)["opponent_version"] == 2
    desk.save(run / "candidates" / "updated" / "manifest.json", {"manifest": {"policy_version": 11}})
    out = session.live_fields(progress, state)
    assert (out["phase"], out["opponent_version"]) == ("冻结测试", 1)


from tests.test_armed_commit import backend, loaded


@pytest.mark.parametrize('observed', ['two', 'wrong'])
def test_armed_peer_must_report_loaded_actor_before_commit(backend, observed):
    from pvpbot2.boundary_ppo import ExternalInterruption
    backend.opponent_styles = ('frozen_model',)
    common = dict(equipment_sha256='equipment', configuration_id='mirror', deterministic=False)
    backend.frozen_model_bundle = dict(common, manifest_sha256='one')
    backend.alternate_frozen_bundle = dict(common, manifest_sha256='two')
    backend.training_pair_versions = (1, 2)
    backend.training_opponent_index = 1
    original = backend.partner.command

    def armed(mode, args, next_round=False):
        seq = original(mode, args, next_round=next_round)
        backend.partner.latest['frozen_model_identity'] = dict(common, manifest_sha256=observed)
        return seq

    backend.partner.command = armed
    if observed == 'wrong':
        with pytest.raises(ExternalInterruption, match='frozen_opponent_identity_mismatch'):
            backend.begin_next_episode(10)
        assert all(mode != 'commit' for mode, args in backend.partner.commands)
        assert not backend.local.runtime.state['enabled']
    else:
        backend.begin_next_episode(10)
        assert backend.episode_stats['opponent_arm_verified_sha'] == 'two'
        assert backend.episode_stats['opponent_model_manifest_sha256'] == 'two'
        assert backend.training_opponent_index == 2


def test_real_bout_and_step_counts_use_the_peer_arm_receipt(tmp_path):
    from pvpbot2.desk_metrics import frozen_pair_summary, training_throughput
    from pvpbot2.training_desk import save
    cfg = dict(frozen_model_opponent=dict(manifest_sha256='one'),
               training_only_opponent_pair=dict(alternate=dict(manifest_sha256='two'), versions=[1, 2]))
    rows = [dict(episode_id='e1', policy_version=10, opponent_model_manifest_sha256='one',
                 opponent_arm_verified_sha='one', outcome='win', terminal=True, truncated=False, steps=30),
            dict(episode_id='e2', policy_version=10, opponent_model_manifest_sha256='two',
                 opponent_arm_verified_sha='two', outcome='timeout', terminal=False, truncated=True, steps=20)]
    batch = dict(policy_version=11, sampled_steps=50, frozen_opponent_bouts=rows,
                 rollout=dict(terminal_sample_id='e2:20'))
    actual = frozen_pair_summary(batch, cfg)
    assert actual['both_sampled']
    second_first = dict(batch, batch=1, frozen_opponent_bouts=[
        dict(rows[0], opponent_model_manifest_sha256='two',opponent_arm_verified_sha='two'),
        dict(rows[1], opponent_model_manifest_sha256='one',opponent_arm_verified_sha='one')])
    assert frozen_pair_summary(second_first, cfg, seed=2)['opponents'][1]['steps']==30
    with pytest.raises(ValueError):
        frozen_pair_summary(second_first, cfg, seed=3)
    assert [p['steps'] for p in actual['opponents']] == [30, 20]
    assert actual['opponents'][1]['outcomes'] == {'timeout': 1}
    # The launcher only records the primary. The completed update's own
    # checkpoint contains both armed opponents, including after a retried run.
    run = tmp_path/'attempt2'
    target = run/'candidates'/'updated'
    batch['rollout'].update(optimizer_completed=True, status='complete_boundary', actual_steps=50)
    save(run/'configuration.json', dict(frozen_model_opponent=cfg['frozen_model_opponent']))
    save(run/'run_summary.json', dict(run_id='attempt2', latest_recoverable_candidate=str(target),
                                      training_batches=[batch]))
    manifest = dict(run_id='attempt2', policy_version=11, actual_live_configuration=cfg)
    save(target/'manifest.json', dict(manifest=manifest))
    completion = dict(started_at=1, finished_at=11, attempts=[dict(run=str(run))])
    assert training_throughput(completion, 11)['training_pair'] == actual
    save(target/'manifest.json', dict(manifest=dict(manifest, run_id='attempt1')))
    with pytest.raises(ValueError):
        training_throughput(completion, 11)
    rows[1]['opponent_arm_verified_sha'] = 'one'
    with pytest.raises(ValueError):
        frozen_pair_summary(batch, cfg)
