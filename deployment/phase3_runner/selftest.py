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
    def read_execution(self):
        now=time.perf_counter()
        return [dict(s,sample_started=now,read_started=now,sample_ended=now,read_ended=now)
                for s in self.rows[self.pos-1]]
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
    assert info['frames']==len(rows)-3,info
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
    for i,(body,phase) in enumerate([(10020210,.035),(10026020,0.),(10026020,.067),(10026020,.117)]):
        now[0]=gate.wait["scheduled_light_at"]
        gate.latest=dict(kind="allowed",body_animation_id=body,clock=dict(elapsed_s=phase),
                         sequence=i+1,actor_id=1,sampled_at=now[0],oldest_slot_at=now[0])
        gate.scheduled("stop_light_press","test")
        assert len(presses)==int(i==3)
    gate.scheduled("stop_light_press","test")
    assert presses==[("press","light","test")]

def test_execution_snapshot():
    """Compare training runtime sources after normalizing platform newlines."""
    import hashlib
    expected = {'live_io': '06acde8bc399fe23aef5b46347d9bc44c4c73556872fc07e519ce4ba0b6a2eba',
                'input_runtime': 'c65b864dd6d47563e39c1f954e7d4768d92f2b15d220353c3b06686f4dde06d0',
                'stop_light_execution': 'ccd30cb76db70b3d6eab1ac0f16b735271921939ccdd3bc6fb26daecd07794e1',
                'guard_reset_execution': 'fd913b5818b803d5485cbe5beb5fabcacfed8d034c45f01506827103f1940ab1',
                'full_tactics': '80b4f0b67841ffcea9b6e1ecbd288a33a47cffefd9e64da6608526a30a797818',
                'full_opponent_backend': '926ee1dd9d3269f1ff6003d3a29eb9676d840ac05863060f0f3a5fe0f9125d47',
                'frozen_model_opponent': '31c204c7646bc2ab1c870597f0d80110e3bac8312846f7b53ed43f2521c5b75e'}
    for name,digest in expected.items():
        src=(Path(__file__).parent/'pvpbot2'/(name+'.py')).read_text(encoding='utf8')
        if name == 'live_io':
            hook = "self.reader_factory() if hasattr(self,'reader_factory') else "
            assert src.count(hook) == 1
            src = src.replace(hook, '')
            reader = ("        if hasattr(self, 'primary_reader'):\n            retry_clock = True\n"
                      "            primary_pair = self.primary_reader\n        elif retry_clock:")
            assert src.count(reader) == 1
            src = src.replace(reader, '        if retry_clock:')
        if hashlib.sha256(src.encode()).hexdigest()!=digest:
            raise RuntimeError('Execution snapshot mismatch: '+name)

def test_sampler_clock():
    from types import SimpleNamespace
    calls=[]
    from pvpbot2.duel_core import DuelSampler,LocalGame
    target=Playback([simulated(),simulated()])
    first=target.bind()
    start=time.perf_counter()
    state={"enabled":True,"fault_reason":None}
    runtime=SimpleNamespace(try_execution_pending=lambda:True,
        combat_input_snapshot=lambda:dict(state),
        observe_guard_reset_source=lambda row,**kw:calls.append(("guard",row["sequence"],kw)),
        observe_stop_light_observation=lambda row,**kw:calls.append(("light",row["sequence"],kw)))
    runtime.observe_mouse_dispatch=True
    temporary=tempfile.TemporaryDirectory()
    local=LocalGame(Path(temporary.name),runtime,TestGuard(),1/30)
    clock=local.sampler=DuelSampler(local,target,live=False)
    clock.mode="combat"
    stamps=[]
    clock.execution_log_writer=SimpleNamespace(check=lambda:None,
        enqueue=lambda line,**kw:stamps.append(kw["observed_at"]))
    row=dict(sequence=0,monotonic=start,read_ended=start,slots=first,mode="combat",
             interval_s=None,input=clock.input_snapshot(),external_gap=False)
    clock.latest=row
    clock.rows=1
    clock.human_read_completed=(0,start)
    assert clock.human_dispatch_cutoff(0) is None
    t=[start]
    def sleep(dt):
        t[0]+=dt
    with patch.object(da.time,"perf_counter",lambda:t[0]):
        clock._wait_with_execution_proofs(target,start+.012,clock=lambda:t[0],sleeper=sleep)
        assert len(stamps)==1 and abs(stamps[0]-start-.005)<1e-7
        assert clock.execution_deadline_skips==1 and target.pos==1
        assert [x[:2] for x in calls]==[("guard",0),("light",0)]
        assert not calls[0][2]["consume_result"]
        state["dispatch_in_flight"]=dict(key="light")
        clock._wait_with_execution_proofs(target,start+.024,clock=lambda:t[0],sleeper=sleep)
        assert len(calls)==2
        clock._finish_human_read()
        assert clock.human_dispatch_cutoff(0) is not None and clock.latest is row
        # Exercise the actual learner's late-action path without issuing input.
        from pvpbot2.full_pvp_env import FullPVPBackend
        local.row=row
        backend=SimpleNamespace(local=local,frozen_human_handoff=True,opponent_style='human335_v1',
            training_opponent_index=None,ledger=SimpleNamespace(draining=False),_learner_recovery=None,
            sample=SimpleNamespace(action_id="test:a0"))
        assert FullPVPBackend._human_missed_decision(backend).action_id=="test:a0"
    temporary.cleanup()

def test_training_backend():
    from duel_keys import Layout
    from runner_keys import MappedBackend
    from pvpbot2.input_runtime import LegacyInputBackend
    layout = Layout("runner")
    backend = MappedBackend.from_toml(da.ROOT/"configs/actions/base_actions.toml")
    backend.configure(layout)
    assert backend.training_keys
    with patch.object(LegacyInputBackend, "press") as press, patch.object(LegacyInputBackend, "release") as release:
        backend.press("light")
        backend.release("light")
        press.assert_called_once_with("light")
        release.assert_called_once_with("light")
    backend.configure(Layout("runner",dict(layout.values,heavy="LShift+LMB",crouch="X")))
    assert not backend.training_keys

def test_terminal_pair():
    from pvpbot2.duel_core import observed_finish
    live=dict(read_ended=1.,slots=[dict(local_id=i,hp=617 if i==1 else 265,max_hp=2612) for i in (1,2)])
    def micro(i, hp, target=2):
        return dict(sequence=i,at=1+i*.005,slots=[
            dict(valid=True,slot=k,identity=x,max_hp=2612,hp=hp[k]) for k,x in enumerate((1,target))])
    last=micro(1,[617,265])
    dead=micro(2,[617,0])
    assert observed_finish(live,[last,dead],1.012)==[617,0]
    assert observed_finish(live,[last,dead,micro(3,[0,0])],1.016)==[0,0]
    assert observed_finish(live,[last,dead,micro(3,[617,2612])],1.016)==[617,0]
    for invalid in ([last],[last,micro(2,[617,0],3)],[last,micro(2,[2612,0])],
                    [last,micro(2,[617,200]),micro(3,[617,201])],[last,micro(7,[617,0])]):
        assert observed_finish(live,invalid,1.06) is None
    assert observed_finish(live,[last,dead],1.6) is None

def main():
    test_training_backend()
    test_terminal_pair()
    test_sampler_clock()
    test_execution_snapshot()
    test_stop_transition()
    checks=[]
    timing=da.Timing(lambda _,data:checks.append(data))
    for _ in range(15):timing.measure(.006,.009,1/30)
    assert not checks[-1][0]
    for _ in range(15):timing.measure(.042,.045,.046)
    assert checks[-1][0] and timing.slow==15
    for _ in range(30):timing.measure(.004,.006,.050)
    assert checks[-1][0] and "循环" in checks[-1][1]
    assert "50.0" in checks[-1][1] and timing.loop_warning
    timing=da.Timing(lambda _,data:checks.append(data))
    for _ in range(3):timing.measure(.040,.042,.043)
    assert checks[-1][0] and "40.0" in checks[-1][1] and timing.cpu_warning
    for _ in range(42):timing.measure(.005,.008,1/30)
    assert not checks[-1][0]
    timing.measure(.082,.085,.033)
    assert checks[-1][0] and "82.0" in checks[-1][1]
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
