"""Precombat spacing controls remain bounded and outside policy/reward input."""
from types import SimpleNamespace
import threading

import pytest

from pvpbot2.local_game import LocalGame
from pvpbot2.live_env import LiveBackend


@pytest.mark.parametrize('target,distances,expected_key', [
    (2., [1., 1.5, 1.95], 's'), (2., [3., 2.5, 2.05], 'w'),
    (6., [4., 5., 5.95], 's'), (6., [7., 6.5, 6.05], 'w')])
def test_prepare_spacing_reaches_band_from_either_side_and_releases(target, distances, expected_key):
    game, events = fake_game(distances)
    game._start_maintenance_locked('prepare_spacing', target_distance=target)
    game.worker.join(2)
    assert not game.worker.is_alive()
    assert game.worker_result['success']
    assert abs(game.worker_result['distance_final'] - target) <= .15
    assert [x for x in events if x in ('s', 'w')] == [expected_key]
    assert events[-1] == 'disable'


def test_spacing_reverses_with_release_and_no_repeated_keydown():
    game, events = fake_game([1., 1.25, 1.75, 2.4, 2.23, 2.02])
    game._start_maintenance_locked('prepare_spacing', target_distance=2.)
    game.worker.join(2)
    assert not game.worker.is_alive() and game.worker_result['success']
    assert [e for e in events if e in ('s','w')] == ['s','w']
    assert 'release' in events[events.index('s')+1:events.index('w')]
    assert 'release' in events[events.index('w')+1:]
    assert events[-1] == 'disable'


def test_stop_cancels_spacing_and_disables_maintenance():
    game, events = fake_game([1., 1., 1.])
    def press(key, _):
        events.append(key)
        game.stopped.set()
    game.maintenance.input._press_keyboard = press
    game._start_maintenance_locked('prepare_spacing', target_distance=2.)
    game.worker.join(2)
    assert not game.worker.is_alive()
    assert not game.worker_result['success']
    assert 'cancelled' in game.worker_result['error']
    assert events[-1] == 'disable'


def test_far_pair_outer_wait_covers_distance_scaled_maintenance_deadline():
    waits = []
    fake = SimpleNamespace(defense_mode=True, _clear_roll_primitive=lambda _: None,
        _distance=lambda _:42., emit=lambda *args,**kwargs:None,
        _wait=lambda condition,timeout=30:waits.append(timeout),
        local=SimpleNamespace(row={},start_maintenance=lambda *args,**kwargs:None,
            maintenance_done=lambda:True,finish_maintenance=lambda:{}),
        partner=SimpleNamespace(round=0,command=lambda *args:1,reached=lambda *args:True))
    LiveBackend._prepare(fake,position=False)
    assert waits[0] >= 42./1.5+5.
    assert waits[0] <= 62.


def fake_game(distances):
    events = []
    game = LocalGame.__new__(LocalGame)
    game.worker = None
    game.stopped = threading.Event()
    game.focus_completed_at = 0.
    game.pause = lambda: None
    game._focus_window = lambda **kwargs: None
    game.runtime = SimpleNamespace(maintenance_call=lambda f: f(), fault_reason=None)
    values = iter(distances)
    def pair():
        d = next(values)
        return SimpleNamespace(
            self_state=SimpleNamespace(valid=True, hp=100, lock_target_handle=2, position_x=0., position_z=0.),
            enemy_state=SimpleNamespace(valid=True, hp=100, local_id=2, position_x=d, position_z=0.))
    game.maintenance = SimpleNamespace(read_pair=pair,
        acquire_correct_lock=lambda **kwargs: SimpleNamespace(success=True),
        input=SimpleNamespace(enable_inputs=lambda: None, release_all=lambda: events.append('release'),
            disable_inputs=lambda: events.append('disable'), _press_keyboard=lambda key, _: events.append(key)))
    return game, events


def wall_spacing_game(monkeypatch, *, escape_after=None, fault=None):
    """Fake25ms world; only uninterrupted lateral motion can leave its wall."""
    import pvpbot2.local_game as local_game
    game,events=fake_game([1.])
    state=dict(now=100.,key=None,held=set(),lateral_since=None,escaped=False,cancelled=False,waits=[])
    monkeypatch.setattr(local_game,'time',SimpleNamespace(perf_counter=lambda:state['now']))
    def wait(seconds):
        assert 0<seconds<=.025
        state['waits'].append(seconds);state['now']+=seconds
        if (escape_after is not None and state['lateral_since'] is not None
                and state['now']-state['lateral_since']>=escape_after):state['escaped']=True
        if fault=='stop' and state['lateral_since'] is not None:state['cancelled']=True
        return state['cancelled']
    game.stopped=SimpleNamespace(is_set=lambda:state['cancelled'],wait=wait)
    def press(key,_):
        if key in ('a','d') and state['lateral_since'] is None:
            state['lateral_since']=state['now']
        state['held'].add(key)
        state['key']=key;events.append((state['now'],key))
    def release():state['key']=None;state['held'].clear();state['lateral_since']=None;events.append('release')
    game.maintenance.input._press_keyboard=press
    game.maintenance.input.release_all=release
    game.maintenance.input.disable_inputs=lambda:(release(),events.append('disable'))
    def pair():
        side=state['lateral_since'] is not None
        own=SimpleNamespace(valid=not(side and fault=='invalid'),hp=0 if side and fault=='death' else 100,
            lock_target_handle=None if side and fault=='lock' else 2,position_x=0.,position_z=0.)
        enemy=SimpleNamespace(valid=True,hp=100,local_id=2,
            position_x=1.95 if state['escaped'] else 1.,position_z=0.)
        return SimpleNamespace(self_state=own,enemy_state=enemy)
    game.maintenance.read_pair=pair
    return game,events,state


def test_wall_side_probe_can_exceed_old_half_second_but_exits_immediately_at_target(monkeypatch):
    game,events,state=wall_spacing_game(monkeypatch,escape_after=1.)
    game._start_maintenance_locked('prepare_spacing',target_distance=2.);game.worker.join(2)
    assert not game.worker.is_alive() and game.worker_result['success']
    probe=game.worker_result['spacing_probes'][0]
    assert probe['key']=='a' and probe['max_hold_s']==1.8
    assert game.worker_result['spacing_side_probe_max_s']==1.8
    assert 1. <= state['now']-probe['at'] <= 1.025+1e-9
    assert state['now'] < probe['probe_deadline_at']  # Never waits out1.8s after reaching target.
    assert len(game.worker_result['spacing_probes'])==1
    assert state['key'] is None and events[-1]=='disable'


def test_permanent_wall_retains_original_eight_second_spacing_deadline(monkeypatch):
    game,events,state=wall_spacing_game(monkeypatch)
    game._start_maintenance_locked('prepare_spacing',target_distance=2.);game.worker.join(2)
    assert not game.worker.is_alive() and not game.worker_result['success']
    assert 'positioning distance unavailable' in game.worker_result['error']
    assert 8. <= state['now']-100. <= 8.025+1e-9
    for p in game.worker_result['spacing_probes']:
        assert p['probe_deadline_at'] <= p['positioning_deadline_at']==108.
        assert p['probe_deadline_at']-p['at'] <= 1.8+1e-9
    assert state['key'] is None and events[-1]=='disable'


def test_strafe_that_changes_range_retries_the_radial_key_from_its_endpoint(monkeypatch):
    game,events,state=wall_spacing_game(monkeypatch)
    read_pair = game.maintenance.read_pair
    passed_corner = False
    def pair():
        nonlocal passed_corner
        value = read_pair()
        if state['key'] == 'a':
            passed_corner = True
            value.enemy_state.position_x = 1.15
        elif passed_corner and state['key'] == 's':
            value.enemy_state.position_x = 1.95
        return value
    game.maintenance.read_pair = pair
    game._start_maintenance_locked('prepare_spacing',target_distance=2.)
    game.worker.join(2)
    assert game.worker_result['success']
    probes = game.worker_result['spacing_probes']
    assert len(probes) == 1
    assert probes[0]['radial_key'] == 's'
    assert probes[0]['radial_retry_at'] >= probes[0]['probe_deadline_at']
    assert state['key'] is None and events[-1] == 'disable'


@pytest.mark.parametrize('fault',['death','lock','invalid','stop'])
def test_lateral_probe_keeps_source_checks_and_stop_every_25ms(monkeypatch,fault):
    game,events,state=wall_spacing_game(monkeypatch,fault=fault)
    game._start_maintenance_locked('prepare_spacing',target_distance=2.);game.worker.join(2)
    assert not game.worker.is_alive() and not game.worker_result['success']
    probe=game.worker_result['spacing_probes'][0]
    assert state['now']-probe['at'] <= .025+1e-9
    assert state['key'] is None and events[-1]=='disable'


def test_corner_helper_moves_peer_for_far_training_opening(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path

    module = Path(__file__).resolve().parents[1]/"runs/analysis/full_tactics_001/spacing163/recover_corner265_peer.py"
    spec = importlib.util.spec_from_file_location("spacing_corner_recovery", module)
    recovery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recovery)
    monkeypatch.setattr(recovery, "ROOT", tmp_path)
    prefix = "spacing328_deskabc123_r002"
    out = tmp_path/"runs/p0"/(prefix+"_corner_a05")
    run = tmp_path/"runs/live"/(prefix+"_s01_a05")
    run.mkdir(parents=True)
    (run/"configuration.json").write_text(json.dumps({"arguments": {"training_start_distances_m": [3.5,5,6]}}))
    chain = tmp_path/"runs/jobs"/(prefix+"_chain")
    chain.mkdir(parents=True)
    progress = {"pending_corner_recovery": {"run": str(run), "attempt": 5}}
    (chain/"progress.json").write_text(json.dumps(progress))
    required = recovery.registered_spacing(out)
    assert required == 6
    assert recovery.partner_clearance(4.83, required) == 6.35
    assert recovery.partner_clearance(6.4, required) is None
    assert recovery.partner_clearance(4.83, None) is None
    assert recovery.registered_spacing(out.with_name(prefix+"_corner_a06")) is None
