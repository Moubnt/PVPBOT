"""Offline runner check with a synthetic two-person duel and virtual keys."""
import gzip
import json
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import patch
import portable_binding as binding
from pvpbot2 import duel_assist as da
from pvpbot2.duel_target import DuelTargetError

class VirtualKeys:
    def __init__(self):
        self.held=set()
        self.enabled=False
        self.events=0
    def enable(self):self.enabled=True
    def press(self,key):
        assert self.enabled
        self.held.add(key)
        self.events+=1
    def release(self,key):self.held.discard(key)
    def disable(self):
        self.enabled=False
        self.release_all()
    def release_all(self):self.held.clear()

class VirtualMutex:
    locked=False
    def acquire(self):
        assert not self.locked
        self.locked=True
    def close(self):self.locked=False

class TestGuard:
    quit_event=threading.Event()
    reason=None
    pid=0
    def check(self):pass
    def lease(self):return True,"ok",None

def simulated(seq=0):
    def slot(i):
        return dict(slot=i,local_id=1+i,name='DO_NOT_SHARE',hp=2200,max_hp=2200,fp=100,max_fp=100,
            stamina=120,stamina_raw=120,max_stamina=135,locked=True,lock_target_observed=True,
            lock_target_handle=2-i,valid=True,current_poise=67.,position_x=4.2*i,position_y=0.,position_z=0.,
            facing_x=1.-2*i,facing_z=0.,read_errors={},animation_a=0,animation_b=0,
            animation_internal_id=0,animation_clock_observed=True,animation_clock_status='observed',
            animation_speed=1.,animation_elapsed_seconds=(seq%30)/30.,animation_duration_seconds=1.,
            animation_play_time2_seconds=(seq%30)/30.,fire_spear_buff_observed=True,
            fire_spear_buff_remaining=0.,fire_spear_buff_duration=0.,roll_iframe_effect_observed=True,
            roll_iframe_effect_present=False,endure_effect_observed=True,endure_effect_present=False,
            action_modifier_flags_observed=True,action_modifier_flags=0,dodging_action_flag=False,
            jump_lower_body_iframe_action_flag=False)
    return [slot(0),slot(1)]

class Playback:
    source_slot=1
    def __init__(self,rows):
        self.rows=rows
        self.pos=0
    def read(self):
        if self.pos>=len(self.rows):raise DuelTargetError('duel_actor_invalid_or_dead')
        data=self.rows[self.pos]
        self.pos+=1
        start=time.perf_counter()
        return [dict(s,sample_started=start,read_started=start,sample_ended=start,read_ended=start) for s in data]
    def bind(self):return self.read()
    def verify(self):pass
    def terminal_hp(self,*args,**kwargs):return [117,0]

def playback(actor,rows,folder,record=True):
    keys,mutex=VirtualKeys(),VirtualMutex()
    runtime=da.InputRuntime(keys,exclusive_lock=mutex,full_tactics=True,retap_gap_s=.020,
        resource_tactics=bool(actor.backend.full_tactic_manager.resource_tactics))
    info=da.run_duel(actor,Playback(rows),TestGuard(),lambda *a:None,
                        runtime=runtime,seed=47,out=folder,record=record)
    assert (info['released'] and not mutex.locked and not keys.held and not keys.enabled)
    assert info['frames']==len(rows)-2,info
    assert info['outcome']=='模型胜',info
    assert runtime._guard_reset_execution.allow_directional
    if record:
        assert info['recording']['status']=='saved',info
        path=next((folder/'模型对战数据').glob(f'*_{info["round"]:04d}_host_*.jsonl.gz'))
        raw=gzip.decompress(path.read_bytes())
        assert b'DO_NOT_SHARE' not in raw and b'local_id' not in raw and b'position_x' in raw
        items=[json.loads(s) for s in raw.splitlines()]
        header,tail=items[0],items[-1]
        assert header['schema']=='duel_local_v2' and header['version']==actor.version and header['side']=='host'
        assert header['round']==info['round'] and header['session_code']==info['session_code']
        assert header['manifest']==binding.VERSIONS[actor.version] and header['frozen']
        assert tail['released'] and tail['terminal_confirmed'] and tail['terminal_hp']==[117,0]
        frames=[r for r in items if r['kind']=='frame']
        assert len(frames)==tail['frames']==info['frames']
        assert frames[0]['t_us']==0 and all(y['t_us']>x['t_us'] for x,y in zip(frames,frames[1:]))
        assert all(len(r['mask'])==28 and len(r['action'])==3 and r['submit_t'] is not None for r in frames)
    return dict(version=actor.version,round=info['round'],frames=info['frames'],submitted=info['submissions'],
                simulated_presses=keys.events,released=info['released'],record=info.get('recording'))

def test_stop_transition():
    from types import SimpleNamespace
    from pvpbot2.stop_light_execution import StopLightExecution
    presses=[]
    now=[0.]
    rt=SimpleNamespace(clock=lambda:now[0],backend=SimpleNamespace(held=set()),
        _pending={"light":"test"},_lease_ok=lambda:(True,"ok"),tap_s=.03,
        _schedule=lambda *args:None,_emit=lambda *args,**kw:None,
        _key=lambda *args:presses.append(args),_enabled=True,
        _halt=threading.Event(),_tactic_epoch=1)
    gate=StopLightExecution(rt)
    gate.commitment={}
    gate.wait=dict(request_id="test",source=dict(actor_id=1,sequence=1,sampled_at=0.),
                   tactic_epoch=1,space_held=False,direct_idle=False,
                   prefix_deadline_at=.25,scheduled_light_at=1/30)
    for i,(body,phase) in enumerate([(10020110,.035),(10026020,0.),(10026020,.067),(10026020,.117)]):
        now[0]=gate.wait["scheduled_light_at"]
        gate.latest=dict(kind="allowed",body_animation_id=body,clock=dict(elapsed_s=phase),
                         sequence=i+1,actor_id=1,sampled_at=now[0],oldest_slot_at=now[0])
        gate.scheduled("stop_light_press","test")
        assert len(presses)==int(i==3)
    gate.scheduled("stop_light_press","test")
    assert presses==[("press","light","test")]

def test_direction_return():
    from pvpbot2.input_runtime import ActionRequest
    for case in ("transition","hurt","stale","running","turn","timeout","cancel"):
        now=[1.]
        keys=VirtualKeys()
        keys.enable()
        keys.held.add("space")
        rt=da.InputRuntime(keys,exclusive_lock=VirtualMutex(),clock=lambda:now[0],full_tactics=True)
        rt._enabled=True
        def observe(body,phase):
            rt._stop_light_execution.latest=dict(kind="allowed",body_animation_id=body,
                sampled_at=now[0],oldest_slot_at=now[0],actor_id=1,clock=dict(elapsed_s=phase))
        observe(10020210,.097)
        rt._apply(ActionRequest("test",direction=8,tactic=2),1.,rt._tactic_epoch)
        assert "light" not in keys.held and rt.try_execution_pending()
        now[0]+=.04
        if case!="stale":observe(10026020,.033)
        if case=="hurt":rt._tactic_epoch+=1
        if case=="turn":keys.held.discard("d")
        if case=="timeout":now[0]+=1
        if case=="cancel":rt._cancel_key_schedule("light","test","test")
        rt._return_light_tick("test")
        assert "light" not in keys.held
        now[0]+=.1
        observe(10020210 if case=="running" else 10026020,.117)
        rt._return_light_tick("test")
        count=keys.events
        rt._return_light_tick("test")
        assert keys.events==count
        assert ("light" in keys.held)==(case in ("transition","running")),case
        if "light" not in keys.held:assert "light" not in rt._pending

def main():
    test_direction_return()
    test_stop_transition()
    checks=[]
    timing=da.Timing(lambda _,data:checks.append(data))
    for _ in range(15):timing.measure(.006,.009,1/30)
    assert not checks[-1][0]
    for _ in range(15):timing.measure(.042,.045,.046)
    assert checks[-1][0] and timing.slow==15
    for _ in range(30):timing.measure(.004,.006,.050)
    assert checks[-1][0] and "循环" in checks[-1][1]
    import win32gui,win32process,pymem,pynput,psutil
    from pvpbot.memory.elden_ring import EldenRingMemoryReader
    from pvpbot.input.action_executor import ActionExecutor
    assert binding.outcome([0,0])=='同归' and binding.outcome([0,1])=='玩家胜' and binding.outcome(None)=='未判定'
    try:binding.validate_actor(0)
    except ValueError:pass
    else:raise AssertionError("unknown model accepted")
    for v in binding.VERSIONS:
        da.session_config=binding.Session(v,"CHECK7",1)
        actor=da.load_agent()
        with tempfile.TemporaryDirectory() as work:
            for enabled in (False,True):
                result=playback(actor,[simulated(i) for i in range(18)],Path(work),enabled)
                if not enabled:assert not (Path(work)/'模型对战数据').exists()
                print(json.dumps(result,ensure_ascii=False),flush=True)
    print("PASS · 离线加载、冻结推理、虚拟按键释放与本地文件回读通过。未连接游戏。",flush=True)

if __name__=='__main__':main()
