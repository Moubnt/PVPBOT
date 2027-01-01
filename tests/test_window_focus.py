"""CPU-only fake Windows calls and fake input backend; no game IO or CUDA."""
import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pvpbot2.input_runtime import InputRuntime, ControlBusyError
from pvpbot2.local_game import LocalGame
from pvpbot2.window_focus import FocusCancelled, focus_paused_window, post_focus_reasons
from tests.test_input_runtime import FakeBackend, FakeLock


class FakeWindows:
    def __init__(self, *, block=None, acquire=True, lose_after_verify=False):
        self.calls=[];self.block=block;self.entered=threading.Event()
        self.acquire=acquire;self.fg=2;self.verifications=0
        self.lose_after_verify=lose_after_verify
        self.cursor=(-500,-500);self.pointed_root=1;self.cursor_moves=[]
    def find_window(self):self.calls.append('find');return 1
    def restore(self, hwnd):
        self.calls.append('restore');self.entered.set()
        if self.block is not None:assert self.block.wait(2)
    def current_thread(self):self.calls.append('thread');return 10
    def foreground(self):
        self.calls.append('foreground');self.verifications+=1
        if self.lose_after_verify and self.verifications>=3:return 2
        return self.fg
    def window_thread(self, hwnd):return 11+hwnd
    def attach(self, current, target, enabled):self.calls.append(('attach',enabled))
    def bring_to_top(self, hwnd):self.calls.append('bring')
    def set_foreground(self, hwnd):
        self.calls.append('set_foreground')
        if self.acquire:self.fg=hwnd
    def set_active(self, hwnd):self.calls.append('active')
    def set_focus(self, hwnd):self.calls.append('focus')
    def client_rect(self, hwnd):self.calls.append('client_rect');return (0,0,800,600)
    def client_to_screen(self, hwnd, point):return (point[0]+100,point[1]+200)
    def cursor_position(self):self.calls.append('cursor_position');return self.cursor
    def set_cursor_position(self, point):
        self.calls.append('set_cursor');self.cursor=point;self.cursor_moves.append(point)
    def window_from_point(self, point):return 123
    def root_window(self, hwnd):return self.pointed_root


@pytest.mark.parametrize('appears_after_settle', [False, True])
def test_covered_centre_uses_verified_uncovered_client_point(appears_after_settle):
    value=runtime();api=FakeWindows();events=[]
    def window(point):
        covered = point == (500, 500) and (not appears_after_settle or api.verifications >= 3)
        return 999 if covered else 1
    api.window_from_point=window
    api.root_window=lambda hwnd:hwnd
    try:
        result=focus_paused_window(value,api=api,settle_s=0,move_cursor=True,event=events.append)
        assert result['cursor']['final'] == (300, 350)
        assert result['cursor']['final_pointed_root'] == 1
        assert any(e['event']=='focus_cursor_overlay_avoided' for e in events)
        assert not any(e[0]=='press' for e in value.backend.events)
    finally:
        value.close()


def runtime(**kwargs):
    value=InputRuntime(FakeBackend(),exclusive_lock=FakeLock(),heartbeat_timeout_s=.75,**kwargs)
    value.start();value.pause_policy()
    return value


def worker_for(value, api, **kwargs):
    result=[]
    def invoke():
        try:result.append(focus_paused_window(value,api=api,settle_s=0,**kwargs))
        except BaseException as exc:result.append(exc)
    thread=threading.Thread(target=invoke)
    thread.start();assert api.entered.wait(1)
    return thread,result


def test_400ms_focus_preserves_50ms_snapshot_and_heartbeat():
    value=runtime();gate=threading.Event();api=FakeWindows(block=gate)
    thread,result=worker_for(value,api,move_cursor=True)
    reads=[]
    try:
        until=time.perf_counter()+.4
        while time.perf_counter()<until:
            start=time.perf_counter();state=value.snapshot();value.heartbeat()
            reads.append(time.perf_counter()-start)
            assert state['enabled'] is False and state['held']==[]
            time.sleep(.05)
        assert len(reads)>=7 and max(reads)<.05 and thread.is_alive()
        gate.set();thread.join(1)
        assert isinstance(result[0],dict) and result[0]['cursor_moved'] is True
        assert result[0]['cursor']['actual']==(500,500)
        assert not any(e[0]=='press' for e in value.backend.events)
    finally:gate.set();thread.join(1);value.close()


@pytest.mark.parametrize('kind',['stop','lease','heartbeat'])
def test_blocked_focus_cannot_delay_release_or_continue_after_revocation(kind):
    lease_valid=threading.Event();lease_valid.set()
    released=threading.Event()
    value=runtime(lease_status=lambda:(lease_valid.is_set(),'test',0),emergency_release=released.set)
    released.clear();gate=threading.Event();api=FakeWindows(block=gate)
    thread,result=worker_for(value,api,move_cursor=True)
    try:
        began=time.perf_counter()
        if kind=='stop':value.request_stop('test_stop')
        elif kind=='lease':lease_valid.clear()
        else:
            # Avoid a 750ms test sleep: age the fake heartbeat without changing
            # production threshold, then let the real watchdog poll it.
            with value._cv:value._last_heartbeat-=1
        assert released.wait(.15)
        assert time.perf_counter()-began<.15
        assert value.snapshot()['fault_reason'] and not value.backend.held
        assert thread.is_alive() and value.exclusive_lock.acquired
        with pytest.raises(ControlBusyError):value.exclusive_lock.acquire()
        gate.set();thread.join(1)
        assert isinstance(result[0],FocusCancelled)
        assert api.calls==['find','restore']
        assert not any(e[0]=='press' for e in value.backend.events)
    finally:gate.set();thread.join(1);value.close()


def test_local_stop_while_windows_blocked_and_close_retains_mutex_until_worker_exit():
    value=runtime();gate=threading.Event();api=FakeWindows(block=gate)
    game=LocalGame.__new__(LocalGame)
    game.runtime=value;game.handoff_lock=threading.RLock();game.stopped=threading.Event()
    game.owned=True;game.stop_reason=None;game.events=io.StringIO();game.video=None
    game.sampler=SimpleNamespace(close=Mock());game.reader=SimpleNamespace(close=Mock())
    game.audit=SimpleNamespace(drain_audit=lambda:[])
    thread,result=worker_for(value,api,cancelled=game.stopped.is_set)
    class StillRunning:
        def join(self, timeout):pass
        def is_alive(self):return thread.is_alive()
    game.worker=StillRunning()
    try:
        began=time.perf_counter();game.stop('test_stop')
        assert time.perf_counter()-began<.1
        with pytest.raises(RuntimeError,match='maintenance alive; retaining mutex'):game.close()
        assert value.exclusive_lock.acquired and game.owned
        gate.set();thread.join(1);game.worker=thread;game.close()
        assert not value.exclusive_lock.acquired and not game.owned
        assert isinstance(result[0],FocusCancelled)
    finally:gate.set();thread.join(1);value.close()


@pytest.mark.parametrize('acquire,lose,error',[
    (False,False,'foreground_not_acquired'),(True,True,'foreground_lost')])
def test_no_alt_fallback_and_foreground_must_hold_after_settle(acquire,lose,error):
    value=runtime();api=FakeWindows(acquire=acquire,lose_after_verify=lose)
    logs=[]
    try:
        with pytest.raises(RuntimeError,match=error):
            focus_paused_window(value,api=api,settle_s=0,move_cursor=True,event=logs.append)
        assert logs[-1]['event']=='focus_failed'
        assert value.snapshot()['fault_reason'].startswith('maintenance_focus_failed:')
        assert not any(e[0]=='press' for e in value.backend.events)
        assert ('attach',False) in api.calls
    finally:value.close()


@pytest.mark.parametrize("completed", [True, False, None])
def test_asynchronous_activation_keeps_keyboard_and_cursor_quiet(completed):
    owner = runtime()
    api = FakeWindows(acquire=False)
    now = [0.]
    cancelled = [False]
    def tick(dt):
        now[0] += dt
        if now[0] <= .015:
            assert not api.cursor_moves
        if now[0] >= .010:
            if completed is True:
                api.fg = 1
            if completed is None:
                cancelled[0] = True
    def focus():
        return focus_paused_window(owner, api=api, move_cursor=True,
            cancelled=lambda:cancelled[0], clock=lambda:now[0], sleep=tick)
    try:
        if completed is True:
            assert focus()['hwnd'] == 1
        elif completed is False:
            with pytest.raises(RuntimeError,match="foreground_not_acquired"):
                focus()
        else:
            with pytest.raises(FocusCancelled):
                focus()
        assert api.calls.count('set_foreground') == 1
        if not completed:
            assert not api.cursor_moves and now[0] <= .051
        assert not any(e[0]=='press' for e in owner.backend.events)
    finally:
        owner.close()


def test_stop_during_attach_still_detaches_but_never_activates():
    value=runtime();api=FakeWindows();original=api.attach
    def attach(current,target,enabled):
        original(current,target,enabled)
        if enabled:value.request_stop('stop_during_attach')
    api.attach=attach
    try:
        with pytest.raises(FocusCancelled):focus_paused_window(value,api=api,settle_s=0)
        assert api.calls.count(('attach',True))==api.calls.count(('attach',False))==1
        assert 'bring' not in api.calls
    finally:value.close()


def test_failed_thread_detach_stops_owner_instead_of_reporting_success():
    value=runtime();api=FakeWindows();original=api.attach
    def attach(current,target,enabled):
        if not enabled:raise OSError('fake detach failed')
        return original(current,target,enabled)
    api.attach=attach
    try:
        with pytest.raises(RuntimeError,match='thread_detach_failed'):
            focus_paused_window(value,api=api,settle_s=0)
        assert value.snapshot()['fault_reason']
    finally:value.close()


def test_focus_refuses_active_or_disabled_maintenance_owner():
    value=runtime();api=FakeWindows()
    try:
        with pytest.raises(FocusCancelled):
            focus_paused_window(value,api=api,maintenance_input=SimpleNamespace(inputs_permitted=False))
        value.resume_policy()
        with pytest.raises(FocusCancelled):focus_paused_window(value,api=api)
        assert api.calls==[]
    finally:value.close()


def test_default_does_not_move_pointer_and_explicit_request_has_actual_client_proof():
    value=runtime();api=FakeWindows();logs=[]
    try:
        result=focus_paused_window(value,api=api,settle_s=0,event=logs.append)
        assert result['cursor_moved'] is False and result['cursor'] is None
        assert api.cursor_moves==[] and 'client_rect' not in api.calls
        result=focus_paused_window(value,api=api,settle_s=0,move_cursor=True,event=logs.append)
        assert api.cursor_moves==[(500,500)]
        assert result['cursor']['before']==(-500,-500)
        assert result['cursor']['final_pointed_root']==1
        assert result['cursor']['final']==(500,500)
        assert any(r['event']=='focus_cursor_positioned' and r['click_injection'] is False for r in logs)
        assert not any(e[0]=='press' for e in value.backend.events)
    finally:value.close()


@pytest.mark.parametrize('invalid',['outside','covered','moves_during_settle'])
def test_cursor_proof_refuses_outside_or_covered_game_client(invalid):
    value=runtime();api=FakeWindows();reads=0
    if invalid=='outside':
        api.set_cursor_position=lambda point:None
    elif invalid=='covered':
        api.pointed_root=999
    else:
        original=api.cursor_position
        def cursor_position():
            nonlocal reads
            reads+=1
            return (-500,-500) if reads>=3 else original()
        api.cursor_position=cursor_position
    try:
        with pytest.raises(RuntimeError,match='cursor_.*game_client'):
            focus_paused_window(value,api=api,settle_s=0,move_cursor=True)
        assert value.snapshot()['enabled'] is False
        assert value.snapshot()['fault_reason'].startswith('maintenance_focus_failed:')
        assert not any(e[0]=='press' for e in value.backend.events)
    finally:value.close()


@pytest.mark.parametrize('cancel_stage',['before_cursor','during_cursor'])
def test_cursor_cancellation_never_launches_a_later_os_operation(cancel_stage):
    value=runtime();api=FakeWindows();logs=[]
    if cancel_stage=='before_cursor':
        original=api.cursor_position
        def read_and_cancel():
            result=original();value.request_stop('test_before_cursor');return result
        api.cursor_position=read_and_cancel
    else:
        original=api.set_cursor_position
        def move_and_cancel(point):
            original(point);value.request_stop('test_during_cursor')
        api.set_cursor_position=move_and_cancel
    try:
        with pytest.raises(FocusCancelled):
            focus_paused_window(value,api=api,settle_s=0,move_cursor=True,event=logs.append)
        assert len(api.cursor_moves)==(0 if cancel_stage=='before_cursor' else 1)
        assert api.calls[-1]==('cursor_position' if cancel_stage=='before_cursor' else 'set_cursor')
        assert not any(r['event']=='focus_complete' for r in logs)
        assert not any(e[0]=='press' for e in value.backend.events)
        assert value.exclusive_lock.acquired
    finally:value.close()


def fresh_row(sequence,start,*,gap=False):
    return dict(sequence=sequence,monotonic=start,read_ended=start+.0004,external_gap=gap,
                slots=[dict(valid=True,read_started=start),dict(valid=True,read_started=start+.0002)])


def test_real_read_start_is_required_and_local_start_skips_old_and_gap_rows():
    now=time.perf_counter();completed=now-.04
    old=fresh_row(1,completed-.001);gap=fresh_row(2,now-.002,gap=True);good=fresh_row(3,now-.001)
    assert post_focus_reasons(old,completed_at=completed,now=now)==['read_before_focus_complete_or_unknown']
    assert post_focus_reasons(gap,completed_at=completed,now=now)==['gap_or_unknown']
    assert post_focus_reasons(good,completed_at=completed,now=now)==[]
    game=LocalGame.__new__(LocalGame);game.focus_completed_at=completed
    game.stopped=threading.Event();game.row={'sequence':0};game.events=io.StringIO()
    game.sampler=SimpleNamespace(wait_next=Mock(side_effect=[old,gap,good]))
    game.runtime=SimpleNamespace(heartbeat=Mock(),fault_reason=None)
    assert game._fresh_after_focus() is good
    assert game.runtime.heartbeat.call_count==3
    assert game.events.getvalue().count('startup_focus_row_skipped')==2
    assert 'post_focus_baseline' in game.events.getvalue()
