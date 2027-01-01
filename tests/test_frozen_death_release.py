"""Deterministic scheduler handoff tests using fake hardware and FakeLock."""
from contextlib import contextmanager
import sys
import threading
import time
from types import SimpleNamespace as NS

import pytest
from pvpbot2.input_runtime import ActionRequest
from pvpbot2.full_pvp_env import _quiet
from tests.test_frozen_human_arm_dispatch import rig

DEATH='D_death_draining:local_original_death'

class Maintenance:
    def __init__(self):
        self.lock=threading.RLock()
        self.permitted=False
        self.held={}
        self.sweeps=0

    @property
    def held_snapshot(self):
        with self.lock:return dict(self.held)

    @property
    def inputs_permitted(self):
        with self.lock:return self.permitted

    def disable_inputs(self):
        with self.lock:
            self.permitted=False
            self.held.clear()
            self.sweeps+=1

    def enable_inputs(self):
        with self.lock:self.permitted=True

@contextmanager
def running(monkeypatch, *, delay='maintenance', failure=False):
    g,keys=rig(monkeypatch)
    rt=g.runtime
    g.maintenance.input=ip=Maintenance()
    g._maintenance_snapshot_lock=threading.Lock()
    g._maintenance_cancel=None
    g.stop_reason=None
    g.on_failure=lambda reason:None
    g.owned=True
    rt._started=False
    rt.heartbeat_timeout_s=.75
    rt.observe_mouse_dispatch=True
    rt.emergency_release=g._emergency_release
    rt.start()
    rt.resume_policy()
    rt.backend._held.update(('w','space','d'))
    rt.backend.sweeps=ip.sweeps=0
    entry,proceed=threading.Event(),threading.Event()
    target,attr=(rt.backend,'disable') if delay=='policy' else (ip,'disable_inputs')
    original=getattr(target,attr)
    def delayed():
        with target.lock:
            if threading.current_thread() is rt._thread and not entry.is_set():
                entry.set()
                if not proceed.wait(1.5):raise AssertionError('release stalled')
                if failure:raise OSError('fake_hw_failed')
            original()
    setattr(target,attr,delayed)
    try:
        yield g,rt,ip,keys,entry,proceed
    finally:
        proceed.set()
        setattr(target,attr,original)
        rt.stop('offline_done')

@pytest.mark.parametrize('delay',['policy','maintenance'])
def test_blocked_physical_sweep_still_observed_and_cannot_arm(monkeypatch,delay):
    with running(monkeypatch,delay=delay) as (g,rt,ip,keys,entry,proceed):
        pending=g.begin_death_release(DEATH)
        assert entry.wait(.25)
        assert pending['inputs_quiet'] is False and not pending.get('proof_id')
        assert g.sampler.mode=='death_draining' and not rt._enabled
        samples=[]
        reader=threading.Thread(target=lambda:samples.append(g._input_snapshot()))
        reader.start()
        reader.join(.25)
        assert not reader.is_alive() and not proceed.is_set()
        state=samples[0]
        assert not _quiet(state) and not state['enabled'] and state['control_owner']=='none'
        assert state['release_in_flight']['stage']==delay and state['maintenance_held']==[]
        assert not state['maintenance_inputs_permitted']
        if delay=='policy':
            assert not state['held_observed'] and state['held']==['d','space','w']
        else:
            assert state['held_observed'] and state['held']==[]
        assert g.poll_death_release() is None
        for op in (g.resume,g.pause,lambda:g.start_maintenance('reset'),
                   lambda:g.quiesce_inputs('D_arm_before_baseline'),lambda:g.begin_death_release(DEATH),
                   rt.resume_policy,rt.pause_policy,lambda:rt.maintenance_call(ip.enable_inputs),
                   lambda:rt.submit(ActionRequest('no_attack',direction=1,tactic=2))):
            with pytest.raises(RuntimeError):op()
        assert not ip.permitted and not rt._enabled
        proceed.set()
        assert g._drain_job['ready'].wait(.3)
        with pytest.raises(RuntimeError):rt.resume_policy()
        with pytest.raises(RuntimeError):rt.maintenance_call(ip.enable_inputs)
        live=g.poll_death_release()
        assert live['scheduled_release'] and live['at']>=pending['started_at']
        assert live['inputs_quiet'] and live['inputs_disabled'] and _quiet(g._input_snapshot())
        assert ip.sweeps==rt.backend.sweeps==1 and not ip.inputs_permitted
        assert g.quiesce_inputs('D_final_release_refresh')['release_rechecked']
        assert ip.sweeps==rt.backend.sweeps==1
        assert g.quiesce_inputs('D_arm_before_baseline')['inputs_quiet']
        assert ip.sweeps==rt.backend.sweeps==2

@pytest.mark.parametrize('delay',['policy','maintenance'])
@pytest.mark.parametrize('reason',['F10','peer_disconnected'])
def test_stop_preempts_release_and_never_reopens(monkeypatch,delay,reason):
    with running(monkeypatch,delay=delay) as (g,rt,ip,_,entry,proceed):
        g.begin_death_release(DEATH)
        assert entry.wait(.3)
        stopper=threading.Thread(target=g.stop,args=(reason,))
        stopper.start()
        assert rt._closing.wait(.3)
        proceed.set()
        stopper.join(.5)
        assert not stopper.is_alive() and rt.fault_reason==reason
        assert not rt.backend.enabled and not rt.backend.held and not ip.inputs_permitted
        assert rt.backend.sweeps>=1 and ip.sweeps>=1 and not g._drain_job['ready'].is_set()
        with pytest.raises(RuntimeError):g.poll_death_release()
        assert not any(e['event']=='key_event' and e.get('operation')=='press' for e in rt.drain_audit())

@pytest.mark.parametrize('delay',['policy','maintenance'])
def test_os_failure_enters_emergency_release(monkeypatch,delay):
    with running(monkeypatch,delay=delay,failure=True) as (g,rt,ip,_,entry,proceed):
        g.begin_death_release(DEATH)
        assert entry.wait(.3)
        proceed.set()
        assert rt._halt.wait(.3)
        rt._thread.join(.5)
        assert 'fake_hw_failed' in rt.fault_reason
        assert ip.sweeps>=1 and rt.backend.sweeps>=1
        assert not rt.backend.held and not rt.backend.enabled and not ip.inputs_permitted
        with pytest.raises(RuntimeError):g.poll_death_release()

@pytest.mark.parametrize('case',['os_left','os_right','os_keyboard','status_changed','new_command','worker','stale','changed_owner'])
def test_invalid_receipt_never_becomes_quiet(monkeypatch,case):
    with running(monkeypatch) as (g,rt,ip,keys,entry,proceed):
        g.begin_death_release(DEATH)
        assert entry.wait(.3)
        if case=='os_left':keys.add(1)
        if case=='os_right':keys.add(2)
        if case=='os_keyboard':keys.add(0x57)
        if case=='worker':g.worker=NS(is_alive=lambda:True)
        proceed.set()
        assert g._drain_job['ready'].wait(.35)
        if case=='status_changed':ip.permitted=True
        if case=='new_command':rt._emit("unexpected_input")
        if case=='stale':g._drain_job['started_at']-=1
        if case=='changed_owner':g.maintenance.input=Maintenance()
        with pytest.raises(RuntimeError):g.poll_death_release()
        with pytest.raises(RuntimeError):rt.resume_policy()
        with pytest.raises(RuntimeError):g.start_maintenance('focus')
        assert not rt.backend.enabled and not rt.backend.held

@pytest.mark.parametrize('case',['no_tracking','other_evaluator','other_reason','live_worker',
                                 'active_maintenance','held_maintenance','runtime_disabled','other_mode'])
def test_nonmatching_scope_falls_back_to_original_protocol(monkeypatch,case):
    with running(monkeypatch) as (g,rt,ip,keys,entry,proceed):
        reason=DEATH
        if case=='no_tracking':g.sampler.track_human_dispatch=False
        if case=='other_evaluator':g.sampler.human_handoff=False
        if case=='other_reason':reason='D_arm_before_baseline'
        if case=='live_worker':g.worker=NS(is_alive=lambda:True)
        if case=='active_maintenance':ip.permitted=True
        if case=='held_maintenance':ip.held['q']=True
        if case=='runtime_disabled':rt.pause_policy()
        if case=='other_mode':g.sampler.mode='maintenance'
        assert g.begin_death_release(reason) is None
        assert not entry.is_set() and not getattr(g,'_drain_job',None)

def test_pending_cleanup_and_scheduled_presses_cancelled(monkeypatch):
    with running(monkeypatch,delay='policy') as (g,rt,ip,keys,entry,proceed):
        with rt._state_lock:
            rt._held_tactics['guard']='guard_owner'
            rt.backend._held.add('guard')
            rt._mouse_cleanup={'key':'guard','request_id':'old'}
            rt._pending.update(guard='old',light='light')
            rt._schedule(rt.clock()+.5,'press','light','light')
            rt._schedule(rt.clock()+.5,'mouse_cleanup','guard','old')
            g.begin_death_release(DEATH)
        assert entry.wait(.3)
        assert not rt._pending and not rt._held_tactics and not rt._scheduled and not rt._queue
        assert rt._mouse_cleanup is None
        proceed.set()
        assert g._drain_job['ready'].wait(.3)
        assert g.poll_death_release()['inputs_quiet']
        assert not any(e['event']=='key_event' for e in rt.drain_audit())

def test_watchdog_expires_release_even_with_heartbeats(monkeypatch):
    with running(monkeypatch) as (g,rt,ip,keys,entry,proceed):
        g.begin_death_release(DEATH)
        assert entry.wait(.25)
        with rt._cv:rt._drain_deadline=rt.clock()-.001
        rt.heartbeat()
        assert rt._closing.wait(.3)
        proceed.set()
        rt._watchdog.join(.5)
        assert rt.fault_reason=='death_release_timeout'
        assert not rt.backend.held and not rt.backend.enabled and not ip.inputs_permitted
        assert ip.sweeps>=1 and rt.backend.sweeps>=1
