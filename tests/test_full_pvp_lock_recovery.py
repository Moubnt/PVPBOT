"""Lost lock must not manufacture a new life or discard real damage."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pvpbot2.boundary_ppo import ExternalInterruption
from pvpbot2.frame_data import FrameData
from pvpbot2.lock_recovery import LockRecoveryConfig
from tests import test_full_pvp_env as fixture


@pytest.fixture
def setup():
    helper = fixture.FullPVPTests()
    helper.frames = FrameData.load()
    def make(changes=None):
        source = fixture.rows(changes, enemy_death=None, count=25)
        source[1]['slots'][0].update(locked=False, lock_target_handle=None)
        source[2]['slots'][0].update(locked=False, lock_target_handle=None)
        backend = helper.backend(source, control_profile='mobile_defense_light', start_protocol='armed_commit_v2')
        local = backend.local
        local.runtime.pause_policy = lambda reason: local.runtime.state.update(enabled=False, held=[], pending={})
        local.maintenance = SimpleNamespace(input=SimpleNamespace(disable_inputs=Mock()))
        local.start_maintenance = Mock()
        local.cancel_maintenance = Mock()
        local.maintenance_done = Mock(return_value=False)
        local.finish_maintenance = Mock(return_value=dict(success=True, completed_at=.12))
        return helper, backend
    yield make
    helper.doCleanups()


def test_loss_masks_none_preserves_hp_then_resumes_on_fresh_correct_target(setup):
    helper, b = setup({15: (90, 14)})
    helper.step(b)
    assert b._learner_recovery is not None
    b.local.start_maintenance.assert_called_once_with('relock', deadline=b._learner_recovery['started_at']+LockRecoveryConfig().timeout_s)
    assert b.action_masks().nonzero()[0].tolist() == [0, 9, 12]
    submissions = len(b.local.runtime.submissions)
    second = helper.step(b)
    assert len(b.local.runtime.submissions) == submissions
    assert b.episode_stats['damage_taken'] == 10
    assert second.reward < 0
    assert not second.terminated and not second.truncated
    b.local.maintenance_done.return_value = True
    helper.step(b)
    assert b._learner_recovery is None
    assert b.local.runtime.state['enabled']
    # The just-read source row was disabled; only the next real row can reopen.
    assert b.action_masks().sum() == 3
    helper.step(b)
    assert b.action_masks().sum() > 3
    assert b.episode_stats['lock_recovery_count'] == 1
    assert b.episode_stats['maintenance_steps'] == 2
    assert b.ledger.dead_latched == [False, False] or tuple(b.ledger.dead_latched) == (False, False)


def test_backstab_exit_required_before_maintenance_keys(setup):
    helper, b = setup()
    # Modify the actual fixture's next row before reading it.
    remaining = list(b.local.remaining)
    remaining[0] = fixture.own_action_row(remaining[0], 70000, .1)
    b.local.remaining = iter(remaining)
    helper.step(b)
    b.local.start_maintenance.assert_not_called()
    assert b.action_masks().sum() == 3
    helper.step(b)
    b.local.start_maintenance.assert_called_once_with('relock', deadline=b._learner_recovery['started_at']+LockRecoveryConfig().timeout_s)


def test_wrong_target_does_not_resume_from_worker_success(setup):
    helper, b = setup()
    helper.step(b)
    b.local.maintenance_done.return_value = True
    row = dict(b.local.row, read_ended=.5, sequence=50)
    row['slots'] = [dict(s, sample_ended=.5) for s in row['slots']]
    row['slots'][0].update(locked=True, lock_target_handle=999)
    b._observe_learner_lock(row)
    assert b._learner_recovery is not None
    assert not b.local.runtime.state['enabled']
    row['read_ended'] = 13.
    b._observe_learner_lock(row)
    assert b._learner_recovery is not None
    assert not b.local.runtime.state['enabled']
    row['read_ended'] = 31.
    with pytest.raises(ExternalInterruption, match='D_relock_timeout'):
        b._observe_learner_lock(row)
    b.local.cancel_maintenance.assert_called_once_with('timeout')


def test_death_cancels_worker_before_quiesce_and_never_resumes(setup):
    helper, b = setup()
    helper.step(b)
    b._begin_drain('local_original_death')
    b.local.cancel_maintenance.assert_called_once_with('drain:local_original_death')
    assert b._learner_recovery is None
    assert b.local.quiesces[-1]['inputs_quiet']
    assert b.action_masks().sum() == 3
    assert not b.local.runtime.state['enabled']


def test_stop_cancels_late_worker(setup):
    helper, b = setup()
    helper.step(b)
    b._stop_diagnostics('test_stop')
    b.local.cancel_maintenance.assert_called_once_with('stop:test_stop')
    assert b._learner_recovery is None
    assert not b.local.runtime.state['enabled']


def test_terminal_waits_cancelled_worker_but_keeps_observing_death(setup):
    helper, b = setup()
    b.local.operation = 'relock'
    b.local.worker = SimpleNamespace(is_alive=lambda: True)
    b._observe_deaths = Mock(return_value={})
    frame = b._combat_frame(b.local.row)
    assert b._terminal_proof(b.local.row, frame, (False, True)) is None
    b._observe_deaths.assert_called_once()
