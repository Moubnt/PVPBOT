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
    with patch.object(da,'verify_pool',return_value=None):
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

def test_pool_paths():
    files=json.loads(binding.checked(binding.ROOT/'configs/pool_files.json',binding.COMMON['configs/pool_files.json']))['files']
    base=(Path.cwd()/'离线 测试'/'Mod folder').absolute()
    required=[Path(x['path']) for x in files if x['require_loaded']]
    paths=[base/r for r in required]
    assert paths and binding.locate_pool(files,paths+[base/'unrelated.dll'])==base
    for bad in ([],paths[1:],paths+[paths[0]],paths[:-1]+[base/'other'/required[-1]],
                paths[:-1]+[base/required[-1].name]):
        try:binding.locate_pool(files,bad)
        except ValueError:pass
        else:raise AssertionError('ambiguous or incomplete pool accepted')
    from pvpbot2 import game_semantics,practice_pool
    with patch.object(game_semantics,'_running_game_modules',return_value={'pid':7}):
        try:binding.configure_pool(8)
        except ValueError:pass
        else:raise AssertionError('wrong process accepted')
    assert practice_pool.pool_home is None and game_semantics.active_profile is None

def main():
    test_pool_paths()
    import win32gui,win32process,pymem,pynput,psutil
    from pvpbot.memory.elden_ring import EldenRingMemoryReader
    from pvpbot.input.action_executor import ActionExecutor
    from pvpbot2 import game_semantics,practice_pool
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
