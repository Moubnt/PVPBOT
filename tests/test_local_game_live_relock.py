"""Fake-only live relock: cancellation, ownership and continuous sampling."""
import io
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from pvpbot2.local_game import LocalGame
from pvpbot2.lock_recovery import LockRecoveryConfig


class Inputs:
    def __init__(self):
        self._input_lock=threading.RLock()
        self._inputs_permitted=False
        self.held={}
        self.presses=[]
        self.moves=[]
        self.enables=0
    @property
    def inputs_permitted(self):
        with self._input_lock:return self._inputs_permitted
    @property
    def held_snapshot(self):
        with self._input_lock:return dict(self.held)
    def enable_inputs(self):
        with self._input_lock:
            self._inputs_permitted=True
            self.enables+=1
    def disable_inputs(self):
        with self._input_lock:
            self._inputs_permitted=False
            self.held.clear()
    def release_all(self):
        with self._input_lock:self.held.clear()
    def _press_keyboard(self,name,key):
        with self._input_lock:
            if not self._inputs_permitted:raise RuntimeError('inputs disabled')
            self.held[name]=time.perf_counter()
            self.presses.append(name)
    def step_forward(self,*,hold_s):
        self._press_keyboard('w','w');self.moves.append(('w',hold_s));self.release_all()
    def step_left(self,*,hold_s):
        self._press_keyboard('a','a');self.moves.append(('a',hold_s));self.release_all()


class Runtime:
    fault_reason=None
    def __init__(self):
        self.enabled=True
        self.pause_reasons=[]
        self.resumes=0
    def pause_policy(self,reason='maintenance'):
        self.enabled=False;self.pause_reasons.append(reason)
    def maintenance_call(self,callback):
        assert not self.enabled and self.fault_reason is None
        return callback()
    def snapshot(self):return dict(enabled=self.enabled,held=[],pending={},fault_reason=self.fault_reason)
    def resume_policy(self):self.enabled=True;self.resumes+=1


class Slot(SimpleNamespace):
    def to_dict(self):return vars(self).copy()


def make_game(monkeypatch):
    inputs=Inputs()
    monkeypatch.setitem(sys.modules,'win32api',SimpleNamespace(GetAsyncKeyState=lambda code:
        0x8000 if code==0x57 and 'w' in inputs.held_snapshot else 0))
    game=LocalGame.__new__(LocalGame)
    game.worker=None;game.worker_result={};game.operation=None
    game.stopped=threading.Event();game.handoff_lock=threading.RLock()
    game.runtime=Runtime();game.sampler=SimpleNamespace(mode='combat')
    game.events=io.StringIO();game.row={'sequence':4};game.focus_completed_at=10.
    game._maintenance_cancel=None;game._maintenance_cancel_reason=None;game._relock_job=None
    pair=SimpleNamespace(self_state=Slot(valid=True,hp=100,local_id=1,lock_target_handle=2,
        animation_a=10000000,animation_b=10000000,animation_internal_id=10000000),
        enemy_state=Slot(valid=True,hp=100,local_id=2,animation_a=10000000,animation_b=10000000))
    game.maintenance=SimpleNamespace(input=inputs,read_pair=lambda:pair)
    game.maintenance.acquire_correct_lock=lambda **kwargs:SimpleNamespace(success=True,attempts=2,attempt_log=[])
    return game,pair


def join(game):
    game.worker.join(2)
    assert not game.worker.is_alive()


def test_relock_uses_full_scanner_parameters_stays_combat_and_requires_explicit_resume(monkeypatch):
    game,_=make_game(monkeypatch)
    calls=[]
    def scanner(**kwargs):
        calls.append(kwargs)
        assert game.sampler.mode=='combat' and not game.runtime.enabled
        game.maintenance.input._press_keyboard('w','w')
        snapshot=game._input_snapshot()
        assert snapshot['control_owner']=='maintenance' and snapshot['maintenance_held']==['w']
        return SimpleNamespace(success=True,attempts=2,attempt_log=[{'success':True}])
    game.maintenance.acquire_correct_lock=scanner
    game.start_maintenance('relock');join(game)
    proof=game.finish_maintenance()
    assert calls==[dict(attempts=29,settle_s=.1,lock_stable_s=.15)]
    assert proof['success'] and proof['correct_lock'] and proof['inputs_disabled']
    assert proof['input_proof']['inputs_quiet'] and proof['input_proof']['os_keys']==[]
    assert proof['completed_at']>=proof['started_at'] and not proof['cancelled']
    assert game.sampler.mode=='combat' and not game.runtime.enabled and game.runtime.resumes==0
    game.resume()
    assert game.runtime.resumes==1 and game._input_snapshot()['control_owner']=='policy'


def test_default_relock_deadline_uses_the_shared_bounded_recovery_config(monkeypatch):
    game,_=make_game(monkeypatch)
    before=time.perf_counter()
    game.start_maintenance('relock');join(game)
    after=time.perf_counter()
    result=game.finish_maintenance()
    assert before+LockRecoveryConfig().timeout_s <= result['deadline'] <= after+LockRecoveryConfig().timeout_s
    assert result['success'] and result['inputs_disabled']


def test_036_successful_6p787m_path_still_skips_range_and_uses_original_scanner(monkeypatch):
    game,pair=make_game(monkeypatch)
    for slot,x in ((pair.self_state,0.),(pair.enemy_state,6.787858767792593)):
        slot.position_x=x;slot.position_z=0.
        slot.lock_target_observed=True;slot.locked=False;slot.lock_target_handle=None
    calls=[]
    def scanner(**kwargs):
        assert game.sampler.mode=='combat' and not game.runtime.enabled
        assert not game.maintenance.input.presses and not game.maintenance.input.moves
        calls.append(kwargs)
        pair.self_state.lock_target_handle=pair.enemy_state.local_id
        pair.self_state.locked=True
        return SimpleNamespace(success=True,attempts=3,attempt_log=[])
    game.maintenance.acquire_correct_lock=scanner
    game.start_maintenance('relock');join(game)
    proof=game.finish_maintenance()
    assert proof['range_recovery']['status']=='skipped' and not proof['range_recovery']['entered']
    assert proof['range_recovery']['distance_initial_m']==6.787858767792593
    assert calls==[dict(attempts=29,settle_s=.1,lock_stable_s=.15)]
    assert proof['correct_lock'] and proof['inputs_disabled'] and game.sampler.mode=='combat'
    assert game.runtime.resumes==0 and pair.self_state.hp==pair.enemy_state.hp==100


@pytest.mark.parametrize('quiesce',(False,True))
def test_cancel_is_nonjoining_blocks_late_enable_key_and_success_and_new_owners(monkeypatch,quiesce):
    game,_=make_game(monkeypatch)
    entered,release=threading.Event(),threading.Event()
    rejected=[]
    def scanner(**kwargs):
        game.maintenance.input._press_keyboard('w','w');entered.set()
        assert release.wait(2)
        for operation in (game.maintenance.input.enable_inputs,
                          lambda:game.maintenance.input._press_keyboard('q','q')):
            try:operation()
            except RuntimeError:rejected.append(True)
        return SimpleNamespace(success=True,attempts=1,attempt_log=[])
    game.maintenance.acquire_correct_lock=scanner
    game.start_maintenance('relock');assert entered.wait(1)
    try:
        began=time.perf_counter()
        proof=game.quiesce_inputs('death') if quiesce else game.cancel_maintenance('death')
        assert time.perf_counter()-began<.2 and game.worker.is_alive()
        assert proof['inputs_quiet'] and proof['inputs_disabled'] and proof['os_keys']==[]
        assert proof['maintenance_worker_alive']
        assert game.sampler.mode==('death_draining' if quiesce else 'combat')
        with pytest.raises(RuntimeError,match='maintenance already active'):game.start_maintenance('reset')
        with pytest.raises(RuntimeError,match='cannot_resume_during_maintenance'):game.resume()
    finally:release.set();join(game)
    assert rejected==[True,True] and game.maintenance.input.presses==['w']
    assert not game.worker_result['success'] and game.worker_result['cancelled']
    with pytest.raises(RuntimeError,match='cancelled'):game.finish_maintenance()
    with pytest.raises(RuntimeError,match='cancelled_or_failed'):game.resume()
    assert game.runtime.resumes==0 and not game.maintenance.input.inputs_permitted


def test_cancel_during_focus_propagates_independent_job_token(monkeypatch):
    game,_=make_game(monkeypatch)
    entered,release=threading.Event(),threading.Event()
    def focus(runtime,*,cancelled,**kwargs):
        assert not cancelled();entered.set();assert release.wait(2)
        assert cancelled()
        raise RuntimeError('focus_cancelled')
    monkeypatch.setattr('pvpbot2.local_game.focus_paused_window',focus)
    game.maintenance.acquire_correct_lock=lambda **kwargs:game._focus_window(move_cursor=True,settle_s=.05)
    game.start_maintenance('relock');assert entered.wait(1)
    try:game.cancel_maintenance('end_of_life')
    finally:release.set();join(game)
    assert game.worker_result['cancelled'] and 'focus_cancelled' in game.worker_result['error']
    assert not game.maintenance.input.presses


@pytest.mark.parametrize('holds,expected', [([1.,.65,1.,.65],[1.,.65,1.]),([5.,.2],[3.])])
def test_relock_movement_is_bounded_and_wrappers_do_not_leak_into_next_job(monkeypatch,holds,expected):
    game,_=make_game(monkeypatch)
    inputs=game.maintenance.input
    original_forward,original_left=inputs.step_forward,inputs.step_left
    from pvpbot2 import relock_range_recovery
    recover=relock_range_recovery.recover_relock_range
    feedback=[]
    def probe(**kwargs):
        if kwargs.get('_scanner_direction') is None:return recover(**kwargs)
        feedback.append((kwargs['_scanner_direction'],kwargs['_scanner_budget_s']))
    monkeypatch.setattr(relock_range_recovery,'recover_relock_range',probe)
    def scanner(**kwargs):
        for i,hold in enumerate(holds):
            (inputs.step_forward if i%2==0 else inputs.step_left)(hold_s=hold)
        raise AssertionError('movement budget must prevent this point')
    game.maintenance.acquire_correct_lock=scanner
    game.start_maintenance('relock');join(game)
    assert 'budget_exhausted' in game.worker_result['error']
    assert [value for _,value in feedback]==expected
    assert not inputs.moves
    assert game.worker_result['movement']['steps']==len(expected)<=3
    assert game.worker_result['movement']['requested_s']<=3.
    assert inputs.step_forward==original_forward and inputs.step_left==original_left
    game.maintenance.acquire_correct_lock=lambda **kwargs:SimpleNamespace(success=True,attempts=1,attempt_log=[])
    game.start_maintenance('relock');join(game)
    assert game.finish_maintenance()['movement']['steps']==0


@pytest.mark.parametrize('field,value', [('hp',0),('valid',False),('animation_internal_id',60502),
                                      ('local_id',2),('lock_target_handle',3)])
def test_scanner_success_cannot_override_dead_invalid_or_wrong_target_pair(monkeypatch,field,value):
    game,pair=make_game(monkeypatch)
    setattr(pair.self_state,field,value)
    game.start_maintenance('relock');join(game)
    assert not game.worker_result['success'] and game.worker_result['inputs_disabled']
    with pytest.raises(RuntimeError):game.finish_maintenance()


def test_completed_job_cancelled_before_handoff_cannot_publish_success_or_resume(monkeypatch):
    game,_=make_game(monkeypatch)
    game.start_maintenance('relock');join(game)
    assert game.worker_result['success']
    game.cancel_maintenance('late_death_notice')
    with pytest.raises(RuntimeError,match='cancelled'):game.finish_maintenance()
    with pytest.raises(RuntimeError,match='cancelled_or_failed'):game.resume()


def test_other_active_maintenance_still_refuses_death_drain(monkeypatch):
    game,_=make_game(monkeypatch)
    game.operation='reset';game.worker=SimpleNamespace(is_alive=lambda:True)
    with pytest.raises(RuntimeError,match='cannot_drain_during_maintenance'):game.quiesce_inputs()


def test_cancelled_relock_can_quiesce_even_after_runtime_fault(monkeypatch):
    game,_=make_game(monkeypatch)
    entered,release=threading.Event(),threading.Event()
    def scanner(**kwargs):
        entered.set();assert release.wait(2)
        return SimpleNamespace(success=True,attempts=1,attempt_log=[])
    game.maintenance.acquire_correct_lock=scanner
    game.start_maintenance('relock');assert entered.wait(1)
    try:
        game.runtime.fault_reason='watchdog';game.runtime.enabled=False
        assert game.quiesce_inputs()['inputs_quiet']
    finally:release.set();join(game)
    assert not game.worker_result['success']


def test_real_legacy_scanner_uses_injected_focus_and_audited_input_gate_with_fake_devices(monkeypatch):
    import pvpbot.control.hard_rules as rules
    game,pair=make_game(monkeypatch)
    inputs=game.maintenance.input
    pair.self_state.lock_target_handle=None
    clock=[0.]
    monkeypatch.setattr(rules,'time',SimpleNamespace(perf_counter=lambda:clock[0],
        sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds)))
    focused=[]
    def focus(**kwargs):
        focused.append(kwargs)
        assert game.sampler.mode=='combat' and not game.runtime.enabled
    def tap_q():
        inputs._press_keyboard('q','q');inputs.release_all()
        pair.self_state.lock_target_handle=2
    inputs.tap_q=tap_q
    inputs.mouse_sweep=lambda *args:pytest.fail('first Q should restore the lock in this fixture')
    # Construct without controllers/readers: actual scanner code executes only
    # against the fake pair and keyboard, with its unchanged injected focus.
    controller=rules.HardRuleController.__new__(rules.HardRuleController)
    controller.input=inputs;controller.read_pair=lambda:pair;controller._focus_callback=focus
    game.maintenance=controller
    game.start_maintenance('relock');join(game)
    result=game.finish_maintenance()
    assert focused==[dict(move_cursor=True,settle_s=.05)]
    assert inputs.presses==['q'] and inputs.enables==1
    assert result['correct_lock'] and result['attempts']==1 and result['inputs_disabled']
    assert result['attempt_log'][0]['phase']=='initial_mouse_search'
    assert result['attempt_log'][0]['success']


def test_live_relock_reaches_last_vertical_sweep_before_blind_movement(monkeypatch):
    """188 regression: a target outside the 12-entry prefix must be searched."""
    import pvpbot.control.hard_rules as rules
    game,pair=make_game(monkeypatch)
    inputs=game.maintenance.input
    pair.self_state.lock_target_handle=None
    clock=[0.]
    monkeypatch.setattr(rules,'time',SimpleNamespace(perf_counter=lambda:clock[0],
        sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds)))
    sweeps=[]
    inputs.mouse_sweep=lambda dx,dy:sweeps.append((dx,dy))
    def tap_q():
        inputs._press_keyboard('q','q');inputs.release_all()
        if sweeps and sweeps[-1]==rules.RELOCK_VERTICAL_SWEEPS[-1]:
            pair.self_state.lock_target_handle=2
    inputs.tap_q=tap_q
    controller=rules.HardRuleController.__new__(rules.HardRuleController)
    controller.input=inputs;controller.read_pair=lambda:pair
    controller._focus_callback=lambda **kwargs:None
    game.maintenance=controller
    game.start_maintenance('relock');join(game)
    result=game.finish_maintenance()
    expected=(*rules.RELOCK_HORIZONTAL_SWEEPS,*rules.RELOCK_VERTICAL_SWEEPS)
    assert sweeps==[p for p in expected if p!=(0,0)]
    assert result['correct_lock'] and result['attempts']==len(expected)
    assert not inputs.moves and result['movement']['steps']==0
    assert result['inputs_disabled'] and not inputs.held
    assert game.sampler.mode=='combat' and game.runtime.resumes==0
