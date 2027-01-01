"""Observed internal death suppresses recovery; it does not invent a terminal."""
import pytest

from tests.test_game_worker_lock_recovery import setup, tick, finish


def hidden_death_row(h, *, actor=1, hp=1., internal=60502, observed=True, locked=False,
                     own_control=False, public=27110):
    def mutate(row):
        row['slots'][0].update(locked=locked, lock_target_handle=2 if locked else None)
        for slot in row['slots']:
            slot.update(animation_a=10000000, animation_b=10000000,
                        animation_internal_id=10000000, animation_elapsed_seconds=.2,
                        animation_duration_seconds=6.)
        if own_control:
            row['slots'][0]['animation_internal_id'] = 27031710
        row['slots'][actor].update(hp=hp, animation_internal_id=internal,
            animation_clock_observed=observed, animation_a=public, animation_b=public,
            animation_elapsed_seconds=0.)
    return h.tick(mutate=mutate)


@pytest.mark.parametrize('actor', [0, 1])
def test_hp_floor_internal_death_and_lagged_public_channels_never_launch_or_resume(actor):
    h = setup()
    initial_launches = len(h.launched)
    hidden_death_row(h, actor=actor)
    assert h.core.terminal is None and not h.core.should_stop
    assert h.core.lock_recovery['death_wait_reason'] == f'actor_{actor}_observed_internal_death'
    hidden_death_row(h, actor=actor, internal=10000000, observed=False, locked=True)
    hidden_death_row(h, actor=actor, internal=10000000, locked=True)
    assert len(h.launched) == initial_launches  # no focus/Q-capable job started
    assert not h.runtime.enabled and h.runtime.actions == []
    assert h.core.lock_recovery['phase'] == 'awaiting_terminal_after_internal_death'
    assert h.core.terminal is None
    # A later actually observed zero remains the last HP loss and real terminal.
    hidden_death_row(h, actor=actor, hp=0., public=60502)
    assert h.core.terminal['dead_slots'] == [actor]
    damage_key = 'self_damage' if actor == 0 else 'enemy_damage'
    assert h.core.terminal[damage_key] == 1.
    assert sum(e[damage_key] for e in h.events if e['event'] == 'combat_transition') == 100.
    assert h.core.lock_recovery is None and not h.runtime.enabled


@pytest.mark.parametrize('success', [False, True])
def test_internal_death_cancels_active_maintenance_and_late_result_cannot_reopen(success):
    h = setup()
    cancelled = []
    h.core.cancel_maintenance = lambda: cancelled.append(h.now)
    tick(h)
    recovery_id = h.core.lock_recovery['recovery_id']
    before_cancel = len(cancelled)
    hidden_death_row(h)
    assert len(cancelled) > before_cancel and not h.runtime.enabled
    finish(h, recovery_id=recovery_id, success=success)
    # Existing active-recovery lifecycle already recognizes internal death;
    # this patch must preserve it and still ignore either late callback result.
    assert not h.core.should_stop and h.core.terminal['kind'] == 'death'
    assert not h.core.maintenance_active
    assert h.core.lock_recovery is None
    hidden_death_row(h, internal=10000000, hp=100., locked=True)
    assert not h.runtime.enabled and len(h.launched) == 2
    assert not any(e['event'] == 'lock_recovery_end' for e in h.events)
    hidden_death_row(h, internal=60502, hp=100., public=60502)
    assert h.core.terminal['kind'] == 'death' and h.core.lock_recovery is None
    # Raw mod refill is not appended as new damage or a fabricated zero.
    assert sum(e['enemy_damage'] for e in h.events if e['event'] == 'combat_transition') == 99.


def test_success_proof_waiting_for_fresh_row_cannot_override_new_death_evidence():
    h = setup()
    tick(h)
    finish(h)
    assert h.core.lock_recovery['completed_result']
    hidden_death_row(h, locked=True)
    assert h.core.lock_recovery is None and not h.runtime.enabled
    assert h.core.terminal['kind'] == 'death'
    hidden_death_row(h, locked=True, internal=10000000)
    assert not h.runtime.enabled


def test_other_actor_control_chain_does_not_hide_a_reliable_death_to_be_latched():
    h = setup()
    hidden_death_row(h, actor=1, own_control=True)
    assert h.core.lock_recovery['death_wait_reason'] == 'actor_1_observed_internal_death'
    hidden_death_row(h, internal=10000000, locked=True)
    assert len(h.launched) == 1 and not h.runtime.enabled


def test_unknown_internal_clock_waits_but_is_not_promoted_to_death():
    h = setup()
    hidden_death_row(h, observed=False)
    assert not h.core.lock_recovery.get('death_wait_reason')
    assert len(h.launched) == 1
    hidden_death_row(h, internal=10000000, locked=True)
    assert h.runtime.enabled and h.core.lock_recovery is None


def test_new_idle_command_retires_death_gate_without_creating_own_terminal():
    h = setup()
    hidden_death_row(h)
    assert h.core.handle_command(h.command(3, 'idle', round_id=1))
    assert h.core.lock_recovery is None and h.core.terminal is None
    assert not h.runtime.enabled and len(h.launched) == 1
