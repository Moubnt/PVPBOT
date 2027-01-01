"""Fake-only scanner feedback: real helpers/wrappers, no game or OS devices."""
import threading
from types import SimpleNamespace

import pytest

from test_relock_range_recovery import World
from test_local_game_live_relock import make_game, join, Slot


def probe(world, direction='w', budget=1., **kwargs):
    return world.run(_scanner_direction=direction, _scanner_budget_s=budget, **kwargs)


@pytest.mark.parametrize('distance', [6.445, 6.776749])
def test_recorded_distances_reverse_W_releases_early_then_tries_other_directions(distance):
    world = World(distance, rates={'w': -4., 'a': 0., 's': 4., 'd': 0.})
    result = probe(world)
    assert [k for _, k in world.presses[:3]] == ['w', 'a', 's']
    assert all(k == 's' for _, k in world.presses[2:])
    first = result['probes'][0]
    assert first['completed_at']-first['started_at'] <= .025+1e-9
    assert all(p['completed_at']-p['started_at'] <= .25+1e-9 for p in result['probes'])
    assert result['last_distance_m'] <= distance-1.+1e-9
    assert result['target_distance_m'] == distance-1. and result['deadline'] == 30.
    assert result['movement']['used_s'] <= 1. and result['movement']['requested_s'] <= 1.
    assert world.held is None


def test_left_request_starts_left_and_keeps_improving_direction_within_original_budget():
    world = World(6.7, rates={'a': 1.})
    result = probe(world, direction='a', budget=.65)
    assert [k for _, k in world.presses] == ['a', 'a', 'a']
    assert result['reason'] == 'scanner_probe_budget_return_to_scanner'
    assert result['movement']['used_s'] == pytest.approx(.65)
    assert result['movement']['requested_s'] == pytest.approx(.65)
    assert world.held is None and world.now <= 10.65+1e-9


def test_no_progress_budget_returns_to_scanner_instead_of_restart_or_long_walk():
    world = World(6.776749, rates={})
    result = probe(world)
    assert [k for _, k in world.presses] == ['w', 'a', 's', 'd']
    assert result['reason'] == 'scanner_probe_budget_return_to_scanner'
    assert world.now == pytest.approx(11.) and world.held is None


@pytest.mark.parametrize('fault', ['death', 'internal_death', 'identity', 'invalid', 'position',
                                  'stale', 'hp_read_error', 'position_read_error', 'lock_unknown', 'cancel'])
def test_bad_new_observation_or_cancellation_releases_by_next_poll(fault):
    world = World(6.7, rates={'w': .1})
    def mutation(w, slots):
        if w.now < 10.05-1e-9: return
        if fault == 'death': slots[1]['hp'] = 0
        elif fault == 'internal_death': slots[0]['animation_internal_id'] = 60502
        elif fault == 'identity': slots[1]['local_id'] = 9
        elif fault == 'invalid': slots[0]['valid'] = False
        elif fault == 'position': slots[1]['position_x'] = float('nan')
        elif fault == 'stale': slots[0]['sample_ended'] -= .1
        elif fault == 'hp_read_error': slots[0]['read_errors']['hp'] = 'read failed'
        elif fault == 'position_read_error': slots[0]['read_errors']['position_x'] = 'read failed'
        elif fault == 'lock_unknown': slots[0]['lock_target_observed'] = False
    world.mutation = mutation
    if fault == 'cancel':
        world.after_wait = lambda w: setattr(w, 'cancelled', w.now >= 10.05-1e-9)
    with pytest.raises(RuntimeError): probe(world)
    assert len(world.presses) == 1 and world.held is None
    assert world.proof['movement']['used_s'] <= .05+1e-9


def test_unknown_internal_clock_releases_then_expires_local_budget_without_new_key():
    world = World(6.7, rates={'w': .1})
    def mutation(w, slots):
        if w.now >= 10.05-1e-9: slots[0]['animation_clock_observed'] = False
    world.mutation = mutation
    result = probe(world, budget=.2)
    assert len(world.presses) == 1 and world.held is None
    assert result['movement']['used_s'] <= .05+1e-9
    assert result['reason'] == 'scanner_probe_budget_return_to_scanner' and world.now <= 10.2+1e-9


def test_original_deadline_still_preempts_local_budget_and_releases():
    world = World(6.7, rates={})
    with pytest.raises(TimeoutError, match='total_deadline'): probe(world, deadline=10.2)
    assert world.now <= 10.2+1e-9 and world.held is None


@pytest.mark.parametrize('change', ['correct_lock', 'wrong_target'])
def test_observed_target_change_during_probe_returns_without_further_movement(change):
    world = World(6.7, rates={})
    def mutation(w, slots):
        if w.now >= 10.05-1e-9:
            slots[0].update(locked=True, lock_target_handle=8 if change == 'correct_lock' else 9)
    world.mutation = mutation
    result = probe(world)
    assert result['status'] == 'complete' and len(world.presses) == 1 and world.held is None


def make_feedback_game(monkeypatch, rates):
    game, _ = make_game(monkeypatch)
    world = World(6.776749, rates=rates)
    inputs = game.maintenance.input
    original_press, original_release = inputs._press_keyboard, inputs.release_all
    def press(name, key):
        original_press(name, key); world.press(name)
    def release():
        original_release(); world.release()
    inputs._press_keyboard, inputs.release_all = press, release
    def read():
        slots = world.read_pair()
        return SimpleNamespace(self_state=Slot(**slots[0]), enemy_state=Slot(**slots[1]))
    game.maintenance.read_pair = read
    class Cancellation:
        def is_set(self): return world.cancelled
        def set(self): world.cancelled = True
        def wait(self, seconds): return world.wait(seconds)
    import pvpbot2.local_game as local
    monkeypatch.setattr(local, 'time', SimpleNamespace(perf_counter=lambda: world.now))
    monkeypatch.setattr(local, 'threading', SimpleNamespace(Event=Cancellation, Thread=threading.Thread))
    return game, world


def test_live_wrapper_uses_feedback_then_original_scanner_can_succeed_and_restores_wrappers(monkeypatch):
    game, world = make_feedback_game(monkeypatch, rates={'w': -4., 'a': 0., 's': 4.})
    inputs = game.maintenance.input
    originals = (inputs.step_forward, inputs.step_left, inputs.enable_inputs, game.maintenance.read_pair)
    def scanner(**kwargs):
        assert kwargs == dict(attempts=29, settle_s=.1, lock_stable_s=.15)
        assert not inputs.presses and game.sampler.mode == 'combat' and not game.runtime.enabled
        inputs.step_forward(hold_s=1.)
        assert not inputs.held_snapshot and world.distance < 6.776749
        world.mutation = lambda w, slots: slots[0].update(locked=True, lock_target_handle=8)
        return SimpleNamespace(success=True, attempts=31, attempt_log=[])
    game.maintenance.acquire_correct_lock = scanner
    game.start_maintenance('relock'); join(game)
    result = game.finish_maintenance()
    assert result['success'] and result['inputs_disabled'] and result['input_proof']['inputs_quiet']
    assert result['range_recovery']['reason'] == 'within_original_scan_range'
    assert result['movement']['steps'] == 1 and result['movement']['requested_s'] == 1.
    assert result['scanner_probes'][0]['first_direction'] == 'w' and not inputs.moves
    assert (inputs.step_forward, inputs.step_left, inputs.enable_inputs, game.maintenance.read_pair) == originals
    assert game.sampler.mode == 'combat' and game.runtime.resumes == 0


def test_live_three_fallback_requests_share_original_budget_without_reset(monkeypatch):
    game, world = make_feedback_game(monkeypatch, rates={})
    inputs = game.maintenance.input
    original = inputs.step_forward
    def scanner(**kwargs):
        for duration in (1., .65, 1., .65): inputs.step_forward(hold_s=duration)
        raise AssertionError('Fourth fallback must be rejected')
    game.maintenance.acquire_correct_lock = scanner
    game.start_maintenance('relock'); join(game)
    result = game.worker_result
    assert not result['success'] and 'budget_exhausted' in result['error']
    assert result['movement']['steps'] == 3
    assert result['movement']['requested_s'] == pytest.approx(2.65)
    assert result['movement']['used_s'] <= 2.65+1e-9
    assert len(result['scanner_probes']) == 3 and not inputs.moves
    assert inputs.step_forward == original and result['input_proof']['inputs_quiet'] and world.held is None


def test_live_oversized_request_is_clamped_to_original_three_second_total(monkeypatch):
    game, world = make_feedback_game(monkeypatch, rates={})
    inputs = game.maintenance.input
    def scanner(**kwargs):
        inputs.step_forward(hold_s=5.)
        inputs.step_left(hold_s=.2)
        raise AssertionError('Total budget must prevent the second request')
    game.maintenance.acquire_correct_lock = scanner
    game.start_maintenance('relock'); join(game)
    result = game.worker_result
    assert not result['success'] and 'budget_exhausted' in result['error']
    assert result['movement']['steps'] == 1 and result['movement']['requested_s'] == 3.
    assert result['movement']['used_s'] <= 3.+1e-9
    assert len(result['scanner_probes'][0]['probes']) <= 12
    assert result['input_proof']['inputs_quiet'] and world.held is None


def test_actual_legacy_scanner_falls_back_after_29_sweeps_then_uses_feedback(monkeypatch):
    import pvpbot.control.hard_rules as rules
    game, world = make_feedback_game(monkeypatch, rates={'w': -4., 'a': 0., 's': 4.})
    inputs = game.maintenance.input
    sweeps, q_presses = [], []
    inputs.mouse_sweep = lambda dx, dy: sweeps.append((dx, dy))
    def tap_q():
        q_presses.append(world.now)
        if world.distance < 6.65:
            world.mutation = lambda w, slots: slots[0].update(locked=True, lock_target_handle=8)
    inputs.tap_q = tap_q
    monkeypatch.setattr(rules, 'time', SimpleNamespace(perf_counter=lambda: world.now, sleep=world.wait))
    controller = rules.HardRuleController.__new__(rules.HardRuleController)
    controller.input = inputs; controller.read_pair = game.maintenance.read_pair
    controller._focus_callback = lambda **kwargs: None
    game.maintenance = controller
    game.start_maintenance('relock'); join(game)
    result = game.finish_maintenance()
    assert result['success'] and result['inputs_disabled'] and result['movement']['steps'] == 1
    assert len(sweeps) == 28 and len(q_presses) == 30 and result['attempts'] == 30
    assert result['attempt_log'][28]['phase'] == 'initial_mouse_search'
    assert result['attempt_log'][29]['phase'] == 'movement_1_w_then_search'
    assert [k for _, k in world.presses[:3]] == ['w', 'a', 's'] and not inputs.moves
    assert result['completed_at'] < result['deadline'] and game.sampler.mode == 'combat'


@pytest.mark.parametrize('fault', ['death', 'identity', 'cancel'])
def test_live_wrapper_failure_releases_restores_and_cannot_publish_success(monkeypatch, fault):
    game, world = make_feedback_game(monkeypatch, rates={'w': .1})
    inputs = game.maintenance.input
    originals = inputs.step_forward, inputs.step_left, inputs.enable_inputs, game.maintenance.read_pair
    def mutation(w, slots):
        if w.now >= 10.05-1e-9:
            if fault == 'death': slots[0]['hp'] = 0
            elif fault == 'identity': slots[1]['local_id'] = 9
    world.mutation = mutation
    if fault == 'cancel': world.after_wait = lambda w: game.cancel_maintenance('fake death') if w.now >= 10.05-1e-9 else None
    def scanner(**kwargs):
        inputs.step_forward(hold_s=1.)
        raise AssertionError('Guard failure must stop the scanner')
    game.maintenance.acquire_correct_lock = scanner
    game.start_maintenance('relock'); join(game)
    assert not game.worker_result['success'] and game.worker_result['input_proof']['inputs_quiet']
    assert (inputs.step_forward, inputs.step_left, inputs.enable_inputs, game.maintenance.read_pair) == originals
    assert len(world.presses) == 1 and not inputs.held_snapshot and world.held is None
