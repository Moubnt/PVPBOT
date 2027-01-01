"""Offline only: fake sampler, maintenance keys, worker and coordinator."""
from copy import deepcopy
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from pvpbot2.opening_flame_spear import run_opening, validate_pair
from scripts.game_worker import WorkerCore, COMMAND_SCHEMA


def row(n, *, hp=(100,100), buff=0., animation=10000000):
    at=1.+n*.05
    slots=[]
    for i in range(2):
        a=animation if i==0 else 10000000
        slots.append(dict(valid=True,local_id=11+i,name=['learner','peer'][i],hp=hp[i],max_hp=100,
            sample_ended=at,lock_target_handle=12-i,animation_a=a,animation_b=a,
            animation_internal_id=a,animation_clock_observed=True,
            animation_elapsed_seconds=.1,animation_duration_seconds=10.,
            fire_spear_buff_observed=True,fire_spear_buff_remaining=buff if i==0 else 0.))
    return dict(sequence=n,read_ended=at,slots=slots,hp_micro=dict(complete=True,events=[]),input=dict(enabled=False,held=[],pending={}))


def run(source, *, fail_check=None):
    state=[1.]
    samples=iter(source)
    tap,release=Mock(),Mock()
    def read(sequence,timeout):
        result=next(samples)
        state[0]=result['read_ended']
        return result
    check=Mock(side_effect=fail_check)
    result=run_opening(read_next=read,tap=tap,release=release,check=check,clock=lambda:state[0])
    return result,tap,release


def success_rows():
    return [row(0),row(1,buff=40,animation=884040001),
            *[row(n,hp=(100,70),buff=39.) for n in range(2,7)]]


def test_real_effect_idle_hp_damage_and_exactly_one_tap():
    proof,tap,release=run(success_rows())
    assert proof['initial_hp']==[100,70] and proof['opening_damage']==[0,30]
    assert proof['effect_confirmed'] and proof['idle_confirmed'] and proof['hp_stable']
    assert proof['preparation_reward_excluded'] and proof['tap_count']==1
    tap.assert_called_once()
    assert release.call_count==2


@pytest.mark.parametrize('kind', ['clock_rollover', 'positioning'])
def test_preparation_waits_for_fresh_idle_without_tapping_early(kind):
    source = success_rows()
    pending = row(-1)
    if kind == 'clock_rollover':
        pending['slots'][0].update(animation_clock_observed=False,
            animation_internal_id=None, animation_elapsed_seconds=None,
            animation_duration_seconds=None)
    else:
        pending['slots'][1].update(animation_a=10020111, animation_b=10020111,
            animation_internal_id=10020111)
    # Sequence remains monotonic and nonnegative, while simulated time remains
    # fresh. The only tap must happen after the subsequent verified idle row.
    source.insert(0, pending)
    for n, sample in enumerate(source):
        sample['sequence'] = n
    now = [pending['read_ended']]
    samples = iter(source)
    tapped_at = []
    def read(sequence, timeout):
        sample = next(samples)
        now[0] = sample['read_ended']
        return sample
    proof = run_opening(read_next=read, tap=lambda:tapped_at.append(now[0]),
        release=lambda:None, check=lambda:None, clock=lambda:now[0])
    assert tapped_at == [source[1]['read_ended']]
    assert proof['readiness_wait_s'] == pytest.approx(.05)
    assert len(proof['readiness_skipped']) == 1
    assert proof['opening_damage'] == [0,30]


def test_persistent_unproved_idle_times_out_with_no_tap():
    now=[1.]; n=[-1]; tap,release=Mock(),Mock()
    def read(sequence,timeout):
        n[0]+=1
        sample=row(n[0],animation=10020111)
        now[0]=sample['read_ended']
        return sample
    with pytest.raises(RuntimeError,match='timeout'):
        run_opening(read_next=read,tap=tap,release=release,check=lambda:None,
            clock=lambda:now[0],timeout_s=.3)
    tap.assert_not_called()
    release.assert_called_once()


def test_readiness_wait_does_not_hide_identity_fault():
    pending=row(0,animation=10020111)
    changed=row(1)
    changed['slots'][1]['local_id']=999
    now=[1.]; samples=iter([pending,changed]); tap,release=Mock(),Mock()
    def read(sequence,timeout):
        sample=next(samples);now[0]=sample['read_ended'];return sample
    with pytest.raises(RuntimeError,match='identity_or_lock_changed'):
        run_opening(read_next=read,tap=tap,release=release,check=lambda:None,clock=lambda:now[0])
    tap.assert_not_called()
    release.assert_called_once()


@pytest.mark.parametrize('kind',['unknown_buff','identity','dead','stale','gap','lock','sequence'])
def test_faults_release_without_a_second_tap(kind):
    source=success_rows()
    bad=source[1]
    if kind=='unknown_buff':bad['slots'][0]['fire_spear_buff_observed']=False
    if kind=='identity':bad['slots'][1]['local_id']=999
    if kind=='dead':bad['slots'][1]['hp']=0
    if kind=='stale':bad['slots'][1]['sample_ended']-=1
    if kind=='gap':bad['external_gap']=True
    if kind=='lock':bad['slots'][0]['lock_target_handle']=999
    if kind=='sequence':bad['sequence']=0
    samples=iter(source);now=[1.];tap=Mock();release=Mock()
    def read(sequence,timeout):
        item=next(samples);now[0]=item['read_ended'];return item
    with pytest.raises(RuntimeError):
        run_opening(read_next=read,tap=tap,release=release,check=lambda:None,clock=lambda:now[0])
    tap.assert_called_once();assert release.call_count==2


def test_lease_fault_before_press_releases_and_does_not_tap():
    tap,release=Mock(),Mock()
    with pytest.raises(RuntimeError,match='lease'):
        run_opening(read_next=Mock(),tap=tap,release=release,
            check=Mock(side_effect=RuntimeError('lease_expired')))
    tap.assert_not_called();release.assert_called_once()


def test_no_effect_timeout_releases_without_retry():
    now=[1.];n=[-1];tap,release=Mock(),Mock()
    def read(sequence,timeout):
        n[0]+=1;result=row(n[0]);now[0]=result['read_ended'];return result
    with pytest.raises(RuntimeError,match='timeout'):
        run_opening(read_next=read,tap=tap,release=release,check=lambda:None,
                    clock=lambda:now[0],timeout_s=.3)
    tap.assert_called_once();assert release.call_count==2


def core():
    runtime=SimpleNamespace(fault_reason=None,pause_policy=Mock(),request_stop=Mock(),
        snapshot=lambda:dict(enabled=False,held=[],pending={},fault_reason=None))
    launch=Mock()
    worker=WorkerCore(run_id='run',node_id='peer',runtime=runtime,
        launch_maintenance=launch,cancel_maintenance=Mock(),log=Mock(),clock=lambda:1.)
    worker.latest=row(0);worker.prepared_round=0;worker.phase='ready'
    worker.maintenance_proof=dict(correct_lock=True)
    return worker,launch


def command(n):
    return dict(schema=COMMAND_SCHEMA,run_id='run',round_id=0,command_seq=n,
                mode='opening_flame_spear',args={'expected_identities':[11,12]})


def test_worker_duplicate_sequence_and_second_attempt_never_resend():
    worker,launch=core()
    assert worker.handle_command(command(1))
    assert not worker.handle_command(command(1))
    proof,_,_=run(success_rows());proof['inputs_released']=True
    worker.maintenance_finished(1,'opening_flame_spear',proof)
    assert worker.phase=='ready'
    assert worker.status([])['opening_flame_spear_proof']['effect_confirmed']
    assert not worker.handle_command(command(2))
    launch.assert_called_once()


def test_worker_refuses_unproved_completion():
    worker,launch=core();assert worker.handle_command(command(1))
    worker.maintenance_finished(1,'opening_flame_spear',dict(success=True))
    assert worker.should_stop and worker.phase!='ready'


def test_cli_default_false_explicit_true():
    from scripts.train_live import parser
    assert not parser().parse_args([]).opponent_opening_flame_spear
    assert parser().parse_args(['--opponent-opening-flame-spear']).opponent_opening_flame_spear


@pytest.mark.parametrize('bad_binding',[None,'wrong_name','duplicate_names','stale','wrong_round',
    'brief_stale','brief_stale_timeout','brief_stale_user_stop','brief_stale_wrong_name'])
def test_coordinator_uses_reduced_hp_and_peer_proof_without_reset(bad_binding):
    from pvpbot2.full_pvp_env import FullPVPBackend
    backend=object.__new__(FullPVPBackend)
    before=row(0)
    after=row(2,hp=(70,100));after['slots'][1]['fire_spear_buff_remaining']=39.
    proof,_,_=run(success_rows());proof.update(command_seq=1,round_id=0,identities=[11,12],inputs_released=True)
    peer_row=row(0)
    for slot,name in zip(peer_row['slots'],['peer','learner']):slot['name']=name
    if bad_binding=='wrong_name':peer_row['slots'][1]['name']='stranger'
    if bad_binding=='duplicate_names':
        before['slots'][1]['name']='learner'
        for slot in peer_row['slots']:slot['name']='learner'
    backend.local=SimpleNamespace(row=before)
    backend.partner=SimpleNamespace(round=0,condition=threading.Condition(),last_received_at=-1. if bad_binding=='stale' else 1.,
        latest=dict(opening_flame_spear_proof=proof,latest_observation=peer_row,
                    updated_monotonic=1.,phase='ready',round_id=1 if bad_binding=='wrong_round' else 0),
        command=Mock(return_value=1),reached=Mock(return_value=True))
    backend.emit=Mock();backend.stop=Mock()
    if bad_binding and bad_binding.startswith('brief_stale'):
        backend.partner.last_received_at=-.1
    def wait(condition,timeout):
        if timeout == .5:
            from pvpbot2.live_env import ExternalInterruption
            assert not condition()
            backend.partner.command.assert_not_called()
            if bad_binding=='brief_stale_user_stop':raise ExternalInterruption('user_stop')
            if bad_binding=='brief_stale_timeout':raise ExternalInterruption('paired_condition_timeout')
            backend.partner.last_received_at=backend.local.row['read_ended']
            if bad_binding=='brief_stale_wrong_name':
                backend.partner.latest['latest_observation']['slots'][1]['name']='stranger'
            assert condition()
            return backend.local.row
        for n in range(2,8):
            current=deepcopy(after);current['sequence']=n;current['read_ended']=1.+n*.05
            for slot in current['slots']:slot['sample_ended']=current['read_ended']
            backend.local.row=current
            if condition():return current
        raise AssertionError('no stable opening')
    backend._wait=wait
    with patch('pvpbot2.full_pvp_env.time.perf_counter',side_effect=lambda:backend.local.row['read_ended']):
        if bad_binding and bad_binding != 'brief_stale':
            from pvpbot2.live_env import ExternalInterruption
            expected='user_stop' if bad_binding=='brief_stale_user_stop' else 'opening_peer_pair_binding_failed'
            with pytest.raises(ExternalInterruption,match=expected):
                backend._prepare_opponent_opening_flame_spear()
            backend.partner.command.assert_not_called()
            backend.stop.assert_called_once()
            return
        result=backend._prepare_opponent_opening_flame_spear()
    assert result['learner_initial_hp']==[70,100]
    assert result['learner_opening_damage']==[30,0]
    backend.partner.command.assert_called_once_with('opening_flame_spear',{'expected_identities':[11,12]})
    backend.stop.assert_not_called()


@pytest.mark.parametrize('result', ['success', 'still_unlocked', 'identity_changed', 'user_stop'])
def test_opening_recovers_peer_lock_once_before_tap_and_preserves_stop(result):
    from pvpbot2.full_pvp_env import FullPVPBackend
    from pvpbot2.live_env import ExternalInterruption
    backend = object.__new__(FullPVPBackend)
    backend.local = SimpleNamespace(row=row(0))
    peer = row(0)
    for slot, name in zip(peer['slots'], ['peer', 'learner']):
        slot['name'] = name
    peer['slots'][0]['lock_target_handle'] = None
    proof, _, _ = run(success_rows())
    proof.update(command_seq=2, round_id=0, identities=[11,12], inputs_released=True)
    backend.partner = SimpleNamespace(round=0, condition=threading.Condition(), last_received_at=1.,
        latest=dict(opening_flame_spear_proof=proof, latest_observation=peer,
                    updated_monotonic=1., phase='ready', round_id=0),
        command=Mock(side_effect=[1,2]), reached=Mock(return_value=True))
    backend.emit, backend.stop = Mock(), Mock()
    def wait(condition, timeout):
        if backend.partner.command.call_count == 1:
            if result == 'user_stop':
                raise ExternalInterruption('operator_stop_F10')
            fixed = deepcopy(peer)
            if result != 'still_unlocked':
                fixed['slots'][0]['lock_target_handle'] = 12
            if result == 'identity_changed':
                fixed['slots'][0]['local_id'] = 99
            backend.partner.latest['latest_observation'] = fixed
            assert condition()
            return backend.local.row
        for n in range(2,8):
            current = row(n, hp=(70,100))
            current['slots'][1]['fire_spear_buff_remaining'] = 39.
            backend.local.row = current
            if condition():
                return current
        raise AssertionError('opening never stabilized')
    backend._wait = wait
    with patch('pvpbot2.full_pvp_env.time.perf_counter', side_effect=lambda: backend.local.row['read_ended']):
        if result == 'success':
            actual = backend._prepare_opponent_opening_flame_spear()
            assert actual['learner_opening_damage'] == [30,0]
            assert backend.partner.command.call_count == 2
            backend.partner.command.assert_called_with('opening_flame_spear', {'expected_identities':[11,12]})
            backend.stop.assert_not_called()
        else:
            error = 'operator_stop_F10' if result == 'user_stop' else 'opening_identity_or_lock_changed'
            with pytest.raises((RuntimeError, ExternalInterruption), match=error):
                backend._prepare_opponent_opening_flame_spear()
            backend.partner.command.assert_called_once_with('prepare', {'max_movement_s':0})
            backend.stop.assert_called_once()


def test_begin_episode_places_opening_before_actual_ledger_baseline():
    from tests.test_full_pvp_env import FullPVPTests, rows
    fixture=FullPVPTests()
    FullPVPTests.setUpClass()
    try:
        backend=fixture.backend(opponent_opening_flame_spear=True,start_protocol='armed_commit_v2')
        backend.active=False;backend.episode=0;backend.need_reset=False
        backend._new_ledger()
        after=rows({0:(70,14)},enemy_death=None)[0]
        after['slots'][1].update(fire_spear_buff_observed=True,fire_spear_buff_remaining=39.)
        order=[]
        backend._stop_pump=Mock()
        backend._prepare=lambda **kwargs:order.append('prepare')
        def opening():
            order.append('opening');backend.local.row=after
            return dict(learner_opening_damage=[30,0],learner_initial_hp=[70,14])
        backend._prepare_opponent_opening_flame_spear=opening
        backend._arm_for_baseline=lambda args:after
        backend._dispatch_start_commit=lambda current:order.append('commit')
        backend.begin_next_episode('frozen')
        assert order==['prepare','opening','commit']
        assert backend.ledger.current.self_hp==70
        assert backend.episode_stats['initial_hp']==[70,14]
        assert backend.episode_stats['opening_damage']==[30,0]
        assert backend.episode_stats['damage_taken']==0
    finally:
        fixture.doCleanups()
