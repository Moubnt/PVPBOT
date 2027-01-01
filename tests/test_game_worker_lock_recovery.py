"""Same-round recovery with fake input ownership, clock and local observations."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from pvpbot2.lock_recovery import ENVIRONMENT_VERSION, LockRecoveryConfig
from tests.test_game_worker_reactive import Harness


def setup(*, duration=6, timeout=2):
    h = Harness()
    h.core.lock_recovery_config = LockRecoveryConfig(timeout_s=timeout)
    assert h.start('defense_random_light', duration_s=duration, tail_s=.5)
    return h


def tick(h, *, locked=False, own=10000000, enemy=10000000, hp=100., gap=False):
    def mutate(row):
        row['external_gap'] = gap
        for slot, identifier in zip(row['slots'], (own, enemy)):
            slot.update(animation_internal_id=identifier, animation_a=identifier,
                        animation_b=identifier, animation_elapsed_seconds=.2,
                        animation_duration_seconds=6.)
        row['slots'][0].update(locked=locked, lock_target_handle=2 if locked else None, hp=hp)
    return h.tick(mutate=mutate)


def finish(h, *, recovery_id=None, completed_at=None, success=True):
    recovery_id = recovery_id or h.core.lock_recovery['recovery_id']
    h.core.maintenance_finished(2, 'relock', dict(recovery_id=recovery_id, success=success,
        correct_lock=True, valid_pair=True, death_animations_clear=True,
        completed_monotonic=h.now if completed_at is None else completed_at))


def test_waits_for_both_observed_control_chains_then_restores_same_script_and_hp_timeline():
    h = setup()
    script = h.core._script
    script_end, rng_before = script.end, deepcopy(script._opponent._rng.getstate())
    tick(h, own=27031710, enemy=70000)
    assert h.core.phase == 'lock_recovery' and not h.runtime.enabled
    assert h.core.status([])['lock_recovery']['phase'] == 'waiting_control_exit'
    assert len(h.launched) == 1  # only the earlier episode prepare
    tick(h, own=10000000, enemy=70000, hp=97.)
    tick(h, enemy=27500, hp=97.)
    assert len(h.launched) == 1
    tick(h, hp=93.)
    assert h.launched[-1][0] == 'relock'
    assert h.launched[-1][1]['max_movement_steps'] == 3
    assert h.launched[-1][1]['max_movement_s'] == 3.
    assert h.core.maintenance_active and not h.runtime.enabled
    assert h.runtime.actions == []
    tick(h, hp=90.)
    assert len(h.launched) == 2
    transitions = [e for e in h.events if e['event'] == 'combat_transition']
    assert sum(t['self_damage'] for t in transitions) == 10
    assert len(transitions) == 5
    assert script._opponent._rng.getstate() == rng_before
    h.now += .01  # callback clock advances without inventing another sampled row
    finish(h)
    assert not h.runtime.enabled
    tick(h, locked=True, hp=90.)
    assert h.runtime.enabled and h.core.phase == 'opponent'
    assert h.core._script is script and script.end == script_end
    assert h.core.round_id == 1 and h.core.last_processed_seq == 2
    assert any(e['event'] == 'lock_recovery_end' for e in h.events)
    assert all(action.policy_version == 'defense-random-light-v1' for action in h.runtime.actions)


@pytest.mark.parametrize('mode', ['idle', 'stop'])
def test_new_command_cancels_maintenance_and_late_callback_cannot_resume(mode):
    h = setup()
    tick(h)
    recovery_id = h.core.lock_recovery['recovery_id']
    assert h.core.maintenance_active
    assert h.core.handle_command(h.command(3, mode, round_id=1))
    assert h.core.lock_recovery is None and not h.runtime.enabled
    finish(h, recovery_id=recovery_id)
    assert not h.core.maintenance_active and not h.runtime.enabled
    assert h.core.phase == ('stopping' if mode == 'stop' else 'idle')
    assert h.runtime.actions == []


def test_new_prepare_while_waiting_retires_recovery_without_restarting_old_script():
    h = setup()
    tick(h, own=27031710)
    assert not h.core.maintenance_active
    h.core.handle_command(h.command(3, 'prepare', round_id=1))
    assert h.core.lock_recovery is None and h.core._script is None
    assert h.launched[-1][0] == 'prepare' and not h.runtime.enabled


@pytest.mark.parametrize('receipt', [False, True])
def test_death_during_relock_records_last_hp_before_cancelling_and_never_resumes(receipt):
    h = setup()
    h.core.require_terminal_receipt = receipt
    tick(h, hp=17.)
    recovery_id = h.core.lock_recovery['recovery_id']
    tick(h, hp=0., own=60502)
    assert h.core.terminal['self_damage'] == 17
    assert h.core.terminal['dead_slots'] == [0]
    assert h.core.phase == ('death_draining' if receipt else 'terminal')
    events = [e['event'] for e in h.events]
    assert events.index('terminal_recorded') < events.index('lock_recovery_cancelled')
    finish(h, recovery_id=recovery_id)
    assert not h.runtime.enabled and h.core.lock_recovery is None
    assert not h.core.maintenance_active and h.runtime.actions == []


def test_tail_cancels_relock_without_extending_deadline_or_losing_tail_damage():
    h = setup(duration=1.0)
    script = h.core._script
    tick(h)
    recovery_id = h.core.lock_recovery['recovery_id']
    while h.now < script.end:
        tick(h)
    assert h.core.phase == 'draining' and h.core.lock_recovery is None
    finish(h, recovery_id=recovery_id)
    while h.now < script.tail_end:
        tick(h, hp=91.)
    assert h.core.phase == 'terminal' and h.core.terminal['kind'] == 'trial_complete'
    assert sum(e['self_damage'] for e in h.events if e['event'] == 'combat_transition') == 9
    assert not h.runtime.enabled and h.runtime.actions == []


def test_timeout_and_gap_do_not_turn_recovery_into_unlimited_training_blank():
    h = setup(timeout=.2)
    tick(h, own=27031710)
    for _ in range(5):
        if h.core.should_stop:
            break
        tick(h, own=27031710)
    assert h.core.error == 'lock_recovery_timeout' and not h.runtime.enabled
    h = setup()
    tick(h)
    tick(h, gap=True)
    assert h.core.error == 'observation_external_interruption'
    assert len([e for e in h.events if e['event'] == 'combat_transition']) == 1


def test_old_relock_callback_cannot_clear_new_job_or_enable_its_input_owner():
    h = setup()
    tick(h)
    old_id = h.core.lock_recovery['recovery_id']
    finish(h)
    tick(h, locked=True)
    assert h.runtime.enabled
    tick(h)
    new_id = h.core.lock_recovery['recovery_id']
    assert old_id != new_id and h.core.maintenance_active
    finish(h, recovery_id=old_id)
    assert h.core.maintenance_active and h.core._relock_job_id == new_id
    assert h.core.lock_recovery['recovery_id'] == new_id and not h.runtime.enabled


def test_recovery_status_is_observed_only_and_has_environment_version():
    h = setup()
    tick(h, own=27031710)
    status = h.core.status([])
    assert status['environment_version'] == ENVIRONMENT_VERSION
    assert status['runtime']['enabled'] is False and status['runtime']['held'] == []
    assert status['runtime']['pending'] == {} and status['maintenance_disabled'] is True
    serialized = json.dumps(status)
    assert all(secret not in serialized for secret in ('next_attack', 'tail_end', 'seed', 'rng'))


def test_identity_change_or_failed_fresh_lock_proof_cannot_resume():
    h = setup()
    tick(h)
    finish(h)
    tick(h)  # callback success but actual current handle is still unlocked
    assert h.core.error == 'relock_completion_did_not_restore_current_target'
    h = setup()
    tick(h, own=27031710)
    h.tick(mutate=lambda row: row['slots'][1].update(local_id=99))
    assert h.core.error == 'lock_recovery_pair_or_round_changed'


def test_spontaneous_correct_lock_still_waits_for_control_exit_but_needs_no_maintenance():
    h = setup()
    tick(h, own=27031710, enemy=70000)
    tick(h, locked=True, enemy=70000)
    assert not h.runtime.enabled
    tick(h, locked=True)
    assert h.runtime.enabled and len(h.launched) == 1


def test_completion_cannot_claim_a_future_time_or_precede_this_maintenance():
    for offset in (-.1, .1):
        h = setup()
        tick(h)
        finish(h, completed_at=h.now + offset)
        assert h.core.should_stop and not h.runtime.enabled
        assert h.core.error.startswith('relock_failed:')


def test_shutdown_join_proof_clears_stale_maintenance_metadata_without_resume():
    h = setup()
    tick(h)
    h.core.handle_command(h.command(3, 'stop', round_id=1))
    assert h.core.maintenance_active
    resume_count = sum(call[0] == 'resume' for call in h.runtime.calls)
    proof = h.core.finalize_stopped_maintenance(thread=SimpleNamespace(is_alive=lambda:False),
                                              controller=None, os_keys=[])
    assert proof['resume_callback_executed'] is False
    assert not h.core.maintenance_active and not h.runtime.enabled
    assert h.core.status([])['maintenance_disabled'] is True
    assert sum(call[0] == 'resume' for call in h.runtime.calls) == resume_count


@pytest.mark.parametrize('bad', ['alive_thread', 'permitted_controller', 'held_controller',
                               'enabled_runtime', 'held_runtime', 'pending_runtime', 'os_key', 'not_stopped'])
def test_shutdown_release_metadata_cannot_pass_without_actual_join_and_executor_proof(bad):
    h = setup()
    tick(h)
    h.core.handle_command(h.command(3, 'stop', round_id=1))
    thread = SimpleNamespace(is_alive=lambda:bad == 'alive_thread')
    controller = SimpleNamespace(input=SimpleNamespace(inputs_permitted=bad == 'permitted_controller',
        held_snapshot={'q':1} if bad == 'held_controller' else {}))
    if bad == 'enabled_runtime':h.runtime.enabled = True
    if bad == 'held_runtime':h.runtime.held.add('w')
    if bad == 'pending_runtime':h.runtime.pending['light'] = 'old'
    if bad == 'not_stopped':h.core.should_stop = False
    with pytest.raises(RuntimeError, match='release_not_proved'):
        h.core.finalize_stopped_maintenance(thread=thread, controller=controller,
                                           os_keys=['q'] if bad == 'os_key' else [])
    assert h.core.maintenance_active
