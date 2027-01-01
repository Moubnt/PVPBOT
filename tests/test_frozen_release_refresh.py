"""Offline only. No real backend, key, game, process or named mutex."""
import json
import sys
import threading
from types import SimpleNamespace as NS
import pytest
from tests.test_frozen_human_arm_dispatch import rig

DEATH = 'D_death_draining:local_original_death'
FINAL = 'D_final_release_refresh'

def owner(monkeypatch, **kwargs):
    g, keys = rig(monkeypatch, **kwargs)
    rt, ip = g.runtime, g.maintenance.input
    rt._lock_acquired = g.owned = True
    g.stop_reason = None
    g._maintenance_cancel = None
    g._focus_window = lambda **kw: None
    g.focus_completed_at = 0
    g.on_failure = lambda reason: None
    rt.emergency_release = g._emergency_release
    ip.enable_inputs = lambda: setattr(ip,'inputs_permitted',True)
    rt.resume_policy()
    rt.backend.sweeps = 0
    return g, rt, ip, keys

def advance(g):
    g.row['sequence'] += 1
    g.runtime.heartbeat()
    return g.quiesce_inputs(FINAL)

@pytest.mark.parametrize('reason', [DEATH, 'D_death_draining:time_limit',
                                    'D_final_alive_settlement_release', 'D_alive_settlement_fault_or_notice'])
def test_fresh_proof_does_not_replay_release(monkeypatch, reason):
    g,rt,ip,_ = owner(monkeypatch)
    calls = []
    sys.modules['win32api'].GetAsyncKeyState = lambda k: calls.append(k) or 0
    first = g.quiesce_inputs(reason)
    assert ip.sweeps == rt.backend.sweeps == 1
    assert not first.get('release_rechecked') and first['inputs_quiet']
    assert len(set(calls)) == 18
    def prohibited():
        raise AssertionError('unexpected duplicate sweep')
    rt.backend.disable = ip.disable_inputs = prohibited
    prev = first
    for _ in range(3):
        calls.clear()
        live = advance(g)
        assert len(set(calls)) == 18 and 1 in calls and 2 in calls
        assert live['release_rechecked'] and live['policy_release_proof_id'] == first['proof_id']
        assert live['proof_id'] != prev['proof_id'] and live['at'] > prev['at']
        assert live['proof_id'].startswith('learner:'+str(g.row['sequence'])+':')
        assert live['inputs_disabled'] and live['inputs_quiet']
        assert not live['runtime']['enabled'] and live['os_keys'] == []
        assert not rt.backend.enabled and not ip.inputs_permitted
        prev = live
    assert json.loads(g.events.getvalue().splitlines()[-1]) == live

@pytest.mark.parametrize('case', ['training','no_tracking','no_handoff','bad_first','wrong_first',
                                  'wrong_mode','new_pause','new_resume','os_left','os_right','os_key',
                                  'held','permission','unknown_permission','maintenance_held','queue','scheduled',
                                  'pending','held_tactic','cleanup','chord','worker_changed','expired','heartbeat',
                                  'no_ownership','stop','closing','backend_enabled','cancelled','dispatch','space'])
def test_doubt_restores_real_sweep(monkeypatch,case):
    g,rt,ip,keys = owner(monkeypatch,frozen=case!='training')
    if case == 'bad_first': keys.add(1)
    g.quiesce_inputs('D_arm_before_baseline' if case=='wrong_first' else DEATH)
    keys.clear()
    if case == 'no_tracking': g.sampler.track_human_dispatch=False
    if case == 'no_handoff': g.sampler.human_handoff=False
    if case == 'wrong_mode': g.sampler.mode='combat'
    if case == 'new_pause': rt.pause_policy('new_owner')
    if case == 'new_resume': g.resume()
    if case == 'os_left': keys.add(1)
    if case == 'os_right': keys.add(2)
    if case == 'os_key': keys.add(0x45)
    if case == 'held': rt.backend._held.add('light')
    if case == 'permission': ip.inputs_permitted=True
    if case == 'unknown_permission': ip.inputs_permitted=None
    if case == 'maintenance_held': ip.held_snapshot['mouse_right']=True
    if case == 'queue': rt._queue.append(1)
    if case == 'scheduled': rt._scheduled.append(1)
    if case == 'pending': rt._pending['guard']='a4'
    if case == 'held_tactic': rt._held_tactics['guard']='a4'
    if case == 'cleanup': rt._mouse_cleanup={'key':'guard','request_id':'a4'}
    if case == 'chord': rt._two_hand_left_request_id='a4'
    if case == 'worker_changed':
        old=ip
        ip=g.maintenance.input=NS(inputs_permitted=False,held_snapshot={},sweeps=0)
        ip.disable_inputs=lambda: setattr(ip,'sweeps',ip.sweeps+1)
    if case == 'expired': rt.lease_status=lambda:(False,'lease_invalid',1)
    if case == 'heartbeat': rt._last_heartbeat -= 10
    if case == 'no_ownership': rt._lock_acquired=False
    if case == 'stop': g.stopped.set()
    if case == 'closing': rt._closing.set()
    if case == 'backend_enabled': rt.backend.enabled=True
    if case == 'cancelled': g.cancel_maintenance('forced_cancel')
    if case == 'dispatch': rt._mouse_dispatch_view={'dispatch_in_flight':{}}
    if case == 'space': rt._space_pulse_kind='roll'
    prior=ip.sweeps,rt.backend.sweeps
    live=g.quiesce_inputs(FINAL)
    assert (ip.sweeps,rt.backend.sweeps)==(prior[0]+1,prior[1]+1)
    assert not live.get('release_rechecked') and not rt.backend.enabled and not ip.inputs_permitted
    if case.startswith('os_'): assert not live['inputs_quiet'] and live['os_keys']

def test_os_error_never_suppresses_release(monkeypatch):
    g,rt,ip,_=owner(monkeypatch)
    g.quiesce_inputs(DEATH)
    def bad(_): raise OSError('cannot read')
    sys.modules['win32api'].GetAsyncKeyState=bad
    with pytest.raises(OSError,match='cannot read'): advance(g)
    assert ip.sweeps==rt.backend.sweeps==2
    assert g._drain_release is None

def test_stop_emergency_release_after_terminal_recheck(monkeypatch):
    g,rt,ip,_=owner(monkeypatch)
    g.quiesce_inputs(DEATH)
    assert advance(g)['release_rechecked']
    g.stop('F10')
    assert g.stopped.is_set() and rt.fault_reason=='F10'
    assert ip.sweeps==rt.backend.sweeps==2 and not rt.backend.enabled and not ip.inputs_permitted
    assert g._drain_release is None
    with pytest.raises(RuntimeError): g.resume()

def test_changed_runtime_during_os_check(monkeypatch):
    g,rt,ip,_=owner(monkeypatch)
    g.quiesce_inputs(DEATH)
    seen=threading.Event()
    def read(k):
        if not seen.is_set():
            seen.set()
            rt._queue.append(1)
        return 0
    sys.modules['win32api'].GetAsyncKeyState=read
    assert not advance(g).get('release_rechecked')
    assert not rt._queue and ip.sweeps==rt.backend.sweeps==2

def test_maintenance_chain_releases_on_exit_and_before_arming(monkeypatch):
    g,rt,ip,_=owner(monkeypatch)
    g.quiesce_inputs(DEATH)
    assert advance(g)['release_rechecked']
    g.pause()
    assert g.sampler.mode=='maintenance' and ip.sweeps==rt.backend.sweeps==1
    slots=[NS(hp=100,local_id=i,valid=True,animation_a=0,animation_b=0,lock_target_handle=3-i) for i in (1,2)]
    g.maintenance.read_pair=lambda:NS(self_state=slots[0],enemy_state=slots[1])
    def fake_reset(**kw):
        assert not rt.backend.enabled and ip.inputs_permitted and g._drain_release is None
        ip.held_snapshot['e']=True
        return 3
    g.maintenance.use_reset_items=fake_reset
    for i,kind in enumerate(('prepare_reset','reset','focus'),start=2):
        g.start_maintenance(kind)
        g.worker.join(1)
        assert g.finish_maintenance()['success']
        assert ip.sweeps==i and rt.backend.sweeps==1
        assert not ip.inputs_permitted and not ip.held_snapshot and not rt.backend.enabled
    arm=g.quiesce_inputs('D_arm_before_baseline')
    assert not arm.get('release_rechecked') and ip.sweeps==5 and rt.backend.sweeps==2
    g.resume()
    assert rt.backend.enabled and not ip.inputs_permitted and g._drain_release is None
    assert rt.backend.sweeps==2 and ip.sweeps==5

def test_stop_during_maintenance_releases_and_cannot_restore_old_pause(monkeypatch):
    g,rt,ip,_=owner(monkeypatch)
    g.quiesce_inputs(DEATH)
    g.pause()
    entered,proceed=threading.Event(),threading.Event()
    def fake_focus(**kw):
        entered.set()
        assert proceed.wait(1)
    g._focus_window=fake_focus
    g.start_maintenance('focus')
    assert entered.wait(1)
    with pytest.raises(RuntimeError,match='cannot_drain_during_maintenance'): advance(g)
    g.stop('disconnected')
    assert not ip.inputs_permitted and not rt.backend.enabled and rt.fault_reason=='disconnected'
    proceed.set()
    g.worker.join(1)
    assert not g.worker.is_alive() and g._drain_release is None
    assert ip.sweeps==3 and rt.backend.sweeps==2
    with pytest.raises(RuntimeError): g.finish_maintenance()
