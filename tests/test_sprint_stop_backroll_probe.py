"""Pure state-machine, fake runtime and pre-device CLI checks; no node access."""
import ast
import json
from pathlib import Path
import sys

import pytest

from pvpbot2.sprint_stop_backroll_probe import SprintStopBackrollProbe
from pvpbot2.sprint_turn_guard import DIRECTIONS
from tests.test_sprint_roll_probe import advance, edge, row


def withdraw(probe=None, sequence=1, *, record_releases=True):
    probe = probe or SprintStopBackrollProbe(row(0), now=.005)
    hold = advance(probe, row(sequence))
    direction = probe.HOLD_DIRECTION
    assert hold[1:] == (direction, 1, 0)
    edge(probe, hold[0], 'press', sequence*.05+.001)
    while True:
        sequence += 1
        action = advance(probe, row(sequence, probe.RUN, held=(*DIRECTIONS[direction], 'space')))
        if probe.stage == 'wait_stop':
            assert action[1:] == (0, 0, 0)
            assert action[0].endswith('-withdraw_direction')
            assert not any(r['role'] == 'roll' and r['trial'] == len(probe.trials) for r in probe.requests)
            if record_releases:
                release_direction(probe, at=sequence*.05+.009)
            return probe, sequence



def release_direction(probe, *, at, request_id=None, keys=None):
    trial=probe.trials[-1]
    keys=list(DIRECTIONS[trial['hold_direction']]) if keys is None else list(keys)
    held=set(DIRECTIONS[trial['hold_direction']]) | {'space'}
    events=[]
    for index,key in enumerate(keys):
        held.discard(key)
        events.append(dict(event='key_event',operation='release',key=key,
            monotonic=at+index*.001,request_id=request_id or trial['request_prefix']+'-withdraw_direction',
            held_after=sorted(held)))
    probe.record_input_events(events)

def test_six_exact_stop_sources_and_phases_preserve_roll_timing_and_key_evidence():
    probe = SprintStopBackrollProbe(row(0), now=.005)
    sequence = 1
    for index, (direction, threshold) in enumerate(probe.PLAN):
        roll_direction = probe.ROLL_DIRECTIONS[index]
        probe, sequence = withdraw(probe, sequence)
        for phase in (.017, .067, .117, .167, .217):
            sequence += 1
            action = advance(probe, row(sequence, probe.STOP_BODY, phase, held=('space',)))
            if action[3] == 1:
                assert phase >= threshold and action[1:] == (roll_direction, 0, 1)
                break
            assert action[1:] == (0, 0, 0)
        assert probe.trials[-1]['roll_source_clock'][0] == 10022200
        edge(probe, action[0], 'release', sequence*.05+.007)
        edge(probe, action[0], 'press', sequence*.05+.017)
        edge(probe, action[0], 'release', sequence*.05+.047)
        sequence += 1
        pending_body = 10020011 if roll_direction == 3 else 10020110
        pending = advance(probe, row(sequence, pending_body, .017, held=DIRECTIONS[roll_direction]))
        assert pending[1:] == (roll_direction, 0, 0)
        sequence += 1
        confirmed = advance(probe, row(sequence, 27111 if roll_direction == 3 else 27110, .017, held=DIRECTIONS[roll_direction]))
        assert confirmed[1:] == (0, 0, 0)
        sequence += 1
        advance(probe, row(sequence))
        sequence += 1
    report = probe.summary()
    assert report['done'] and report['requested_attempts'] == 6 and report['all_six_sources_observed']
    assert report['optimizer_steps'] == 0 and report['changes_training_mask'] is False
    assert [t['hold_direction'] for t in report['trials']] == [1, 1, 1, 8, 8, 8]
    assert all(t['source_requirement_satisfied'] for t in report['trials'])
    assert [t['actual_roll_animation_id'] for t in report['trials']] == [27110,27110,27111,27110,27110,27111]
    assert [t['roll_request_direction'] for t in report['trials']] == list(probe.ROLL_DIRECTIONS)
    assert all(t['direction_none_proof_at_roll']['qualified_for_reverse'] for t in report['trials'] if t['roll_request_direction'] == 3)
    assert all(t['roll_space_release_repress_release_observed'] for t in report['trials'])
    assert all(t['roll_decision_to_estimated_onset_s'] > 0 for t in report['trials'])
    assert all([o['clock'][0] for o in t['post_request_body_observations']] ==
               ([10020011,27111] if t['roll_request_direction']==3 else [10020110,27110])
               for t in report['trials'])
    assert all(not t['immediate_cancel_or_buffered_followup_inferred'] for t in report['trials'])
    requests = [r for r in report['requests'] if r['role'] == 'roll']
    assert len(requests) == 6 and all(r['input']['held'] == ['space'] for r in requests)
    assert [r['action'] for r in requests] == [[d,0,1] for d in probe.ROLL_DIRECTIONS]
    json.dumps(report, allow_nan=False)


def test_RUN_and_public_stop_AB_cannot_substitute_for_internal_10022200():
    probe, seq = withdraw()
    with pytest.raises(RuntimeError, match='10022200_phase_not_observed'):
        for n in range(seq+1, seq+15):
            sample = row(n, probe.RUN, held=('space',))
            sample['slots'][0].update(animation_a=10022200, animation_b=10022200)
            advance(probe, sample)
    assert not any(r['role'] == 'roll' for r in probe.requests)
    assert not probe.summary()['all_six_sources_observed'] and not probe.done


@pytest.mark.parametrize('bad_id', [10026250, 123456, 27111])
def test_other_bodies_before_target_abort_without_request(bad_id):
    probe, seq = withdraw()
    with pytest.raises(RuntimeError, match='unexpected_body_before_10022200'):
        advance(probe, row(seq+1, bad_id, held=('space',)))
    assert not any(r['role'] == 'roll' for r in probe.requests)


def test_stop_source_requires_actual_direction_release_and_continuous_space():
    probe, seq = withdraw()
    action = advance(probe, row(seq+1, 10022200, .017, held=('w', 'space')))
    assert action[1:] == (0, 0, 0) and not any(r['role'] == 'roll' for r in probe.requests)
    with pytest.raises(RuntimeError, match='Space_hold'):
        advance(probe, row(seq+2, 10022200, .067, held=()))


@pytest.mark.parametrize('later_id,phase,error', [(10000000, .017, 'exited'), (10022200, .01, 'restarted')])
def test_target_instance_exit_or_restart_cannot_supply_later_phase(later_id, phase, error):
    class Late(SprintStopBackrollProbe): PLAN = ((1, .20),)*6
    probe, seq = withdraw(Late(row(0), now=.005))
    advance(probe, row(seq+1, 10022200, .10, held=('space',)))
    with pytest.raises(RuntimeError, match=error): advance(probe, row(seq+2, later_id, phase, held=('space',)))
    assert not any(r['role'] == 'roll' for r in probe.requests)


@pytest.mark.parametrize('fault', ['HP', 'identity', 'lock', 'gap', 'stale', 'clock', 'peer_attack'])
def test_inherited_safety_guards_preempt_source_request(fault):
    probe, seq = withdraw()
    sample = row(seq+1, 10022200, .017, held=('space',))
    if fault == 'HP': sample['slots'][0]['hp'] -= 1
    elif fault == 'identity': sample['slots'][1]['local_id'] += 1
    elif fault == 'lock': sample['slots'][0]['locked'] = False
    elif fault == 'gap': sample['hp_micro']['complete'] = False
    elif fault == 'stale': sample['slots'][0]['sample_ended'] -= .2
    elif fault == 'clock': sample['slots'][0]['animation_clock_observed'] = False
    else: sample['slots'][1]['animation_a'] = 27032000
    with pytest.raises(RuntimeError): advance(probe, sample)
    assert not any(r['role'] == 'roll' for r in probe.requests)


def test_roll_failure_is_bounded_and_never_claims_completion():
    probe, seq = withdraw()
    advance(probe, row(seq+1, 10022200, .017, held=('space',)))
    with pytest.raises(RuntimeError, match='confirmation_timeout'):
        for n in range(seq+2, seq+16): advance(probe, row(n, 10020011, .1, held=('s',)))
    report = probe.summary()
    assert not report['done'] and report['trials'][0]['actual_roll_animation_id'] is None
    assert report['trials'][0]['source_requirement_satisfied']


@pytest.mark.parametrize('roll_direction',[1,3])
def test_fake_runtime_withdraws_WD_preserving_Space_then_direction_qualified_roll_and_final_release(roll_direction):
    from pvpbot2.input_runtime import InputRuntime, ActionRequest
    from tests.test_input_runtime import FakeBackend, FakeLock, until
    backend, lock = FakeBackend(), FakeLock()
    runtime = InputRuntime(backend, exclusive_lock=lock, heartbeat_timeout_s=1., retap_gap_s=.010)
    runtime.start()
    try:
        runtime.submit(ActionRequest('hold', direction=8, sprint=1))
        until(lambda: backend.held == {'w', 'd', 'space'})
        runtime.drain_audit()
        runtime.submit(ActionRequest('withdraw', direction=0, sprint=0, tactic=0))
        until(lambda: backend.held == {'space'})
        events = runtime.drain_audit()
        assert not any(e.get('key') == 'space' and e.get('event') == 'key_event' for e in events)
        if roll_direction==3:
            import time
            last_release=max(e['monotonic'] for e in events if e.get('event')=='key_event' and e.get('operation')=='release')
            until(lambda:time.perf_counter()-last_release>=.150)
        runtime.submit(ActionRequest('roll', direction=roll_direction, sprint=0, tactic=1))
        until(lambda: backend.held == set(DIRECTIONS[roll_direction]) and not runtime.snapshot()['pending'])
        events = runtime.drain_audit()
        edges = [(e['operation'], e['key']) for e in events if e.get('event') == 'key_event'
                 and e.get('key') == 'space' and e.get('request_id') == 'roll']
        assert edges == [('release', 'space'), ('press', 'space'), ('release', 'space')]
    finally:
        runtime.close('fake_stop')
    assert not backend.held and runtime.snapshot()['enabled'] is False


@pytest.mark.parametrize('script', ['run_p0_pair', 'p0_worker'])
def test_cli_rejects_invalid_combination_and_STOP_before_device_or_node_access(monkeypatch, tmp_path, script):
    import importlib
    module = importlib.import_module('scripts.'+script)
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    if script == 'run_p0_pair':
        valid = ['--name', 'unused', '--local', 'sprint_roll', '--remote', 'release']
        monkeypatch.setattr(module, 'verified_link', lambda: pytest.fail('must not contact a node'))
    else:
        valid = ['sprint_roll', '--output', 'unused']
    argv = [script, *valid, '--sprint-stop-backroll', '--seconds', '40', '--retap-gap-s', '.010']
    monkeypatch.setattr(sys, 'argv', [*argv, '--reverse-roll'])
    with pytest.raises(SystemExit) as error: module.main()
    assert error.value.code == 2
    (tmp_path/'runs').mkdir(); (tmp_path/'runs/STOP').touch()
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit) as error: module.main()
    assert error.value.code == 2 and not (tmp_path/'unused').exists()


def test_worker_registration_constructs_only_explicit_subclass_without_devices():
    from scripts import p0_worker
    tree = ast.parse(Path(p0_worker.__file__).read_text(encoding='utf-8'))
    branches = [n for n in ast.walk(tree) if isinstance(n, ast.If)
                and isinstance(n.test, ast.Attribute) and n.test.attr == 'sprint_stop_backroll'
                and any(isinstance(x, ast.ImportFrom) and x.module == 'pvpbot2.sprint_stop_backroll_probe' for x in n.body)]
    assert len(branches) == 1
    namespace = dict(row=row(0), start=.005)
    exec(compile(ast.Module(body=branches[0].body, type_ignores=[]), '<probe-selection>', 'exec'), namespace)
    assert isinstance(namespace['roll_probe'], SprintStopBackrollProbe)


def test_pair_forwards_explicit_flag_only_to_local_and_syncs_probe_asset():
    from types import SimpleNamespace
    from scripts import run_p0_pair
    tree = ast.parse(Path(run_p0_pair.__file__).read_text(encoding='utf-8'))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'worker_args')
    options = SimpleNamespace(name='offline_only', seconds=40, tactic=2, direction=0, capture=True,
        script_key=None, os_key_trace=True, direction_hold_s=None, retap_gap_s=.010,
        reverse_roll=False, sprint_stop_backroll=True)
    namespace = dict(args=options, _retap_gap_worker_argument=run_p0_pair._retap_gap_worker_argument)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<worker-arguments>', 'exec'), namespace)
    local = namespace['worker_args']('sprint_roll', 'local')
    peer = namespace['worker_args']('release', 'remote')
    assert '--sprint-stop-backroll' in local and '--sprint-stop-backroll' not in peer
    assert '--retap-gap-s' in local and '--retap-gap-s' not in peer
    assert '--os-key-trace' in local and '--capture' in local
    assert any(isinstance(n, ast.Constant) and n.value == 'pvpbot2/sprint_stop_backroll_probe.py'
               for n in ast.walk(tree))


def test_valid_pair_command_reaches_pairing_boundary_then_fake_aborts_without_IO(monkeypatch, tmp_path):
    from scripts import run_p0_pair
    monkeypatch.setattr(run_p0_pair, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['run_p0_pair', '--name', 'offline_only', '--local', 'sprint_roll',
        '--remote', 'release', '--seconds', '40', '--retap-gap-s', '.010', '--sprint-stop-backroll'])
    def stopped_before_pairing(): raise RuntimeError('offline_pairing_boundary')
    monkeypatch.setattr(run_p0_pair, 'verified_link', stopped_before_pairing)
    with pytest.raises(RuntimeError, match='offline_pairing_boundary'): run_p0_pair.main()
    assert not list(tmp_path.iterdir())


def test_S_request_waits_for_actual_release_150ms_not_phase_or_command_time():
    class Late(SprintStopBackrollProbe):
        PLAN = ((1,.20),)*6
        ROLL_DIRECTIONS = (3,)*6
    probe,seq=withdraw(Late(row(0),now=.005),record_releases=False)
    release_direction(probe,at=seq*.05+.051)
    for offset,phase in enumerate((.017,.067,.117,.217),start=1):
        action=advance(probe,row(seq+offset,10022200,phase,held=('w','space') if offset==1 else ('space',)))
        assert action[1:]==(0,0,0)
    assert probe.trials[-1]['direction_none_proof']['observed_none_s']==pytest.approx(.149)
    action=advance(probe,row(seq+5,10022200,.267,held=('space',)))
    assert action[1:]==(3,0,1)
    proof=probe.trials[-1]['direction_none_proof_at_roll']
    assert proof['observed_none_s']==pytest.approx(.199) and proof['qualified_for_reverse']
    assert proof['direction_none_since_at']!=probe.trials[-1]['direction_withdraw_at']


@pytest.mark.parametrize('bad_evidence',['absent','wrong_request','missing_WD_key','held_after_not_neutral','before_command'])
def test_missing_or_wrong_actual_release_evidence_never_allows_S(bad_evidence):
    class LateWD(SprintStopBackrollProbe):
        PLAN=((8,.20),)*6
        ROLL_DIRECTIONS=(3,)*6
    probe,seq=withdraw(LateWD(row(0),now=.005),record_releases=False)
    if bad_evidence!='absent':
        release_direction(probe,at=seq*.05+(.009 if bad_evidence!='before_command' else -.1),
            request_id='old_trial-withdraw_direction' if bad_evidence=='wrong_request' else None,
            keys=['w'] if bad_evidence=='missing_WD_key' else None)
        if bad_evidence=='held_after_not_neutral': probe.input_events[-1]['held_after']=['space','d']
    for offset,phase in enumerate((.017,.067,.117,.217,.267),start=1):
        action=advance(probe,row(seq+offset,10022200,phase,held=('space',)))
        assert action[1:]==(0,0,0)
    assert not any(r['role']=='roll' for r in probe.requests)


@pytest.mark.parametrize('key,operation',[('w','press'),('d','press'),('space','release')])
def test_hidden_key_interruption_invalidates_continuous_neutral_interval(key,operation):
    class Late(SprintStopBackrollProbe):
        PLAN=((1,.20),)*6
        ROLL_DIRECTIONS=(3,)*6
    probe,seq=withdraw(Late(row(0),now=.005))
    probe.record_input_events([dict(event='key_event',key=key,operation=operation,
        monotonic=seq*.05+.02,request_id='unexpected',held_after=['space'])])
    with pytest.raises(RuntimeError,match='key_interval_interrupted'):
        advance(probe,row(seq+1,10022200,.217,held=('space',)))
    assert not any(r['role']=='roll' for r in probe.requests)


def test_pair_summary_metadata_reports_each_actual_direction_instead_of_all_S():
    from scripts import run_p0_pair
    tree=ast.parse(Path(run_p0_pair.__file__).read_text(encoding='utf-8'))
    block=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
        and isinstance(n.test,ast.Attribute) and n.test.attr=='sprint_stop_backroll'
        and any(isinstance(x,ast.ImportFrom) and x.module=='pvpbot2.sprint_stop_backroll_probe' for x in n.body))
    namespace=dict(summary={'sprint_roll':{'requested_action':[3,0,1]}})
    exec(compile(ast.Module(body=block.body,type_ignores=[]),'<pair-summary>','exec'),namespace)
    report=namespace['summary']['sprint_roll']
    assert report['requested_action'] is None
    assert report['requested_actions_by_trial']==[[d,0,1] for d in (1,1,3,1,1,3)]
    assert [p['roll_direction'] for p in report['direction_phase_plan']]==[1,1,3,1,1,3]
