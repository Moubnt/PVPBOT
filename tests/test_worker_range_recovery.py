"""Peer range wiring with fake inputs only; no game, migration or network."""
from copy import deepcopy
from types import SimpleNamespace
import threading

import pytest

from pvpbot2.maintenance_resources import MaintenanceResources
from scripts.game_worker import run_relock_range_recovery
from tests.test_maintenance_resources import FakeAudit, FakeInput, begin, setup
from tests.test_game_worker_lock_recovery import setup as worker_setup, tick


def pair():
    return [dict(valid=True, hp=100., local_id=i, animation_internal_id=10000000,
                 animation_a=10000000, animation_b=10000000) for i in (1, 2)]


def resources_with_pair():
    now, observed, reads = [10.], pair(), []

    def read_pair():
        reads.append(True)
        return deepcopy(observed)

    def controller(reader, *, focus_callback):
        return SimpleNamespace(input=FakeInput(now), read_pair=read_pair,
                               _focus_callback=focus_callback)

    resource = MaintenanceResources(lambda: SimpleNamespace(close=lambda: None),
        controller, FakeAudit, clock=lambda: now[0])
    return resource, now, observed, reads


def test_cancelled_finished_and_saved_job_enable_cannot_reopen_input():
    resource, _, _, _ = setup()
    cancellation = threading.Event()
    first = begin(resource, 'relock', cancellation=cancellation)
    saved_enable = resource.controller.input.enable_inputs
    saved_enable()
    cancellation.set()
    resource.controller.input.disable_inputs()
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        saved_enable()
    assert not resource.controller.input.inputs_permitted
    resource.finish(first)
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        resource.controller.input.enable_inputs()
    second = begin(resource, 'relock', seq=2)
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        saved_enable()
    assert not resource.controller.input.inputs_permitted
    resource.controller.input.enable_inputs()
    resource.finish(second)


def test_relock_read_binds_initial_pair_and_checks_after_the_read():
    resource, now, observed, reads = resources_with_pair()
    job = begin(resource, 'relock', deadline=11., expected_identities=(1, 2))
    saved_read = resource.controller.read_pair
    assert saved_read() == observed
    observed[1]['local_id'] = 3
    with pytest.raises(RuntimeError, match='identity_changed'):
        saved_read()
    observed[1]['local_id'] = 2
    now[0] = 11.
    with pytest.raises(RuntimeError, match='deadline_expired'):
        saved_read()
    assert len(reads) == 2
    with pytest.raises(RuntimeError, match='deadline_expired'):
        resource.controller.input.enable_inputs()
    resource.finish(job)
    with pytest.raises(RuntimeError, match='cancelled_or_stale'):
        saved_read()


@pytest.mark.parametrize('change', [dict(hp=0), dict(valid=False),
    dict(animation_internal_id=60502), dict(animation_a=60502), dict(local_id=None)])
def test_relock_reader_rejects_dead_invalid_or_unknown_pair(change):
    resource, _, observed, _ = resources_with_pair()
    job = begin(resource, 'relock')
    resource.controller.read_pair()
    observed[1].update(change)
    with pytest.raises(RuntimeError, match='pair_invalid_or_dead|identity_unknown'):
        resource.controller.read_pair()
    resource.finish(job)


def test_prepare_and_reset_keep_original_reader_semantics():
    resource, _, observed, _ = resources_with_pair()
    original = resource.controller.read_pair
    for seq, mode in enumerate(('prepare', 'reset'), 1):
        job = begin(resource, mode, seq=seq)
        observed[1]['hp'] = 0
        assert resource.controller.read_pair is original
        assert resource.controller.read_pair()[1]['hp'] == 0
        resource.finish(job)


def test_adapter_defers_focus_to_eligible_helper_and_preserves_scanner_budget():
    resource, _, now, _ = setup()
    job = begin(resource, 'relock', deadline=now[0] + 20)
    control = resource.controller
    calls = []
    control.read_pair = lambda: pair()
    control._focus_window = lambda: calls.append('focus')
    control.input._press_keyboard = lambda name, key: calls.append((name, key))
    control.input.release_all = lambda: calls.append('release')
    cancellation = threading.Event()
    proof = {}

    def recover(**kwargs):
        assert calls == []  # near/locked skip can return without focus
        assert kwargs['proof'] is proof
        kwargs['prepare_input']()
        for key in ('w', 'a', 's', 'd'):
            kwargs['press_direction'](key)
            kwargs['release_inputs']()
        with pytest.raises(ValueError, match='WASD'):
            kwargs['press_direction']('space')
        assert kwargs['wait'](0) is False
        proof.update(status='recovered', probes=4)
        return proof

    result = run_relock_range_recovery(control=control, resources=resource, job=job,
        cancellation=cancellation, runtime=SimpleNamespace(fault_reason=None),
        deadline=job.deadline, proof=proof, clock=lambda: now[0], recover=recover)
    assert result is proof and calls[0] == 'focus'
    assert job.movement == {'used_s': 0., 'steps': 0}
    control.input.enable_inputs()
    for _ in range(3):
        control.input.step_forward(hold_s=1.)
    assert job.movement == {'used_s': 3., 'steps': 3}
    resource.finish(job)


@pytest.mark.parametrize('fault', ['cancel', 'runtime', 'deadline'])
def test_adapter_rechecks_stop_before_each_press_and_preserves_failed_proof(fault):
    resource, _, now, _ = setup()
    cancellation = threading.Event()
    job = begin(resource, 'relock', cancellation=cancellation)
    control, calls, proof = resource.controller, [], {}
    control.read_pair = pair
    control._focus_window = lambda: None
    control.input._press_keyboard = lambda *args: calls.append(args)
    control.input.release_all = lambda: None
    runtime = SimpleNamespace(fault_reason=None)
    deadline = now[0] + 1.

    def recover(**kwargs):
        proof['probes'] = 1
        if fault == 'cancel':
            cancellation.set()
        elif fault == 'runtime':
            runtime.fault_reason = 'stop'
        else:
            now[0] = deadline
        kwargs['press_direction']('w')

    with pytest.raises(RuntimeError, match='cancelled|deadline'):
        run_relock_range_recovery(control=control, resources=resource, job=job,
            cancellation=cancellation, runtime=runtime, deadline=deadline,
            proof=proof, clock=lambda: now[0], recover=recover)
    assert calls == [] and proof == {'probes': 1}
    resource.finish(job)


def test_worker_passes_original_deadline_after_waiting_for_control_exit():
    harness = worker_setup(duration=30., timeout=20.)
    tick(harness, own=27031710)
    original_start = harness.core.lock_recovery['started_at']
    tick(harness, own=27031710)
    tick(harness)
    mode, options, *_ = harness.launched[-1]
    assert mode == 'relock'
    assert options['deadline'] == original_start + 20.
    assert options['expected_identities'] == [1, 2]
    assert options['max_movement_s'] == 3. and options['max_movement_steps'] == 3


@pytest.mark.parametrize('distance,expected_entered', [(30., True), (9.7221112606082, True),
    (8., True), (6.787858767792593, False)])
def test_real_shared_helper_peer_binding_keeps_range_and_scanner_budgets_separate(distance, expected_entered):
    resource, now, observed, _ = resources_with_pair()
    for index, slot in enumerate(observed):
        slot.update(position_x=0. if index == 0 else distance, position_z=0.,
            animation_clock_observed=True, animation_elapsed_seconds=.1,
            animation_duration_seconds=2., locked=False, lock_target_observed=True,
            lock_target_handle=None)
    pressed, focused, events = [], [], []
    input_ = resource.controller.input

    class Cancellation:
        def is_set(self):
            return False

        def wait(self, seconds):
            assert 0 <= seconds <= .025 + 1e-8
            now[0] += seconds
            if 'w' in input_.held_snapshot:
                observed[0]['position_x'] += 5. * seconds
            return False

    def press(name, key):
        assert input_.inputs_permitted and name == key
        input_.held_snapshot[name] = now[0]
        pressed.append(name)

    cancellation = Cancellation()
    job = begin(resource, 'relock', cancellation=cancellation, deadline=30., expected_identities=(1, 2))
    input_.enable_inputs()
    input_._press_keyboard = press
    input_.release_all = input_.held_snapshot.clear
    resource.controller._focus_window = lambda: focused.append(True)
    proof = {}
    run_relock_range_recovery(control=resource.controller, resources=resource, job=job,
        cancellation=cancellation, runtime=SimpleNamespace(fault_reason=None),
        deadline=job.deadline, proof=proof, clock=lambda: now[0], event=events.append)
    assert proof['entered'] is expected_entered
    assert bool(pressed) is expected_entered and bool(focused) is expected_entered
    assert set(pressed) <= {'w', 'a', 's', 'd'} and not input_.held_snapshot
    assert job.movement == {'used_s': 0., 'steps': 0}
    if expected_entered:
        assert proof['reason'] == 'target_range_reached' and proof['last_distance_m'] <= 6.5
        assert proof['movement']['used_s'] <= 8. and proof['movement']['steps'] <= 32
        started = next(row for row in events if row['event'] == 'relock_range_recovery_begin')
        assert started['movement']['steps'] == 0 and started['probes'] == []
    for _ in range(3):
        input_.step_forward(hold_s=1.)
    assert job.movement['steps'] == 3 and job.movement['used_s'] == pytest.approx(3., abs=1e-12)
    resource.finish(job)
