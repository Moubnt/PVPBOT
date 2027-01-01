"""Human-only learner combat; reuse paired preparation/reset/terminal lifecycle.

No PPO or imitation labels are produced. Virtual None transitions advance the
existing lifecycle only; the separate physical input journal is authoritative.
"""
from __future__ import annotations
import argparse
import ctypes as C
from ctypes import wintypes as W
import json
import queue
import sys
import threading
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

KEYS={'w':87,'a':65,'s':83,'d':68,'space':32,'light':1,'guard':2,
      'heavy':37,'skill':39,'e':69,'q':81,'f':70,'shift':16,'r':82,
      'ctrl':17,'jump_f':70,'crouch_x':88,'1':49,'2':50,'3':51,'4':52}

class HumanJournal:
    def __init__(self,path):
        self.path=Path(path);self.q=queue.SimpleQueue();self.ready=threading.Event()
        self.error=None;self.count=0;self.thread_id=None;self.phase='starting'
        self.round=0;self.latest_sample=None
    def start(self):
        self.writer=threading.Thread(target=self._write,daemon=True);self.writer.start()
        self.thread=threading.Thread(target=self._hooks,daemon=True);self.thread.start()
        if not self.ready.wait(5) or self.error:raise RuntimeError('human_hooks:'+str(self.error))
    def _write(self):
        with self.path.open('w',encoding='utf-8',buffering=1) as f:
            while True:
                row=self.q.get()
                if row is None:return
                f.write(json.dumps(row,separators=(',',':'))+'\n');self.count+=1
    def _hooks(self):
        try:
            import win32gui,win32process
            from pvpbot.input.action_executor import find_game_window
            hwnd = find_game_window()
            if not hwnd:raise RuntimeError('Elden Ring window unavailable')
            game_pid=win32process.GetWindowThreadProcessId(hwnd)[1]
            u=C.WinDLL('user32',use_last_error=True);k=C.WinDLL('kernel32',use_last_error=True)
            callback=C.WINFUNCTYPE(C.c_ssize_t,C.c_int,W.WPARAM,W.LPARAM)
            class KB(C.Structure):
                _fields_=[('vk',W.DWORD),('scan',W.DWORD),('flags',W.DWORD),('time',W.DWORD),('extra',C.c_size_t)]
            class Mouse(C.Structure):
                _fields_=[('point',W.POINT),('data',W.DWORD),('flags',W.DWORD),('time',W.DWORD),('extra',C.c_size_t)]
            u.SetWindowsHookExW.argtypes=[C.c_int,callback,W.HINSTANCE,W.DWORD];u.SetWindowsHookExW.restype=W.HANDLE
            u.CallNextHookEx.argtypes=[W.HANDLE,C.c_int,W.WPARAM,W.LPARAM];u.CallNextHookEx.restype=C.c_ssize_t
            u.UnhookWindowsHookEx.argtypes=[W.HANDLE];u.UnhookWindowsHookEx.restype=W.BOOL
            k.GetModuleHandleW.argtypes=[W.LPCWSTR];k.GetModuleHandleW.restype=W.HMODULE
            self.thread_id=k.GetCurrentThreadId();self.api=u
            last_move=[0.]
            def receive(code,message,address,kind):
                if code>=0:
                    try:
                        hwnd=win32gui.GetForegroundWindow()
                        if win32process.GetWindowThreadProcessId(hwnd)[1]==game_pid:
                            now=time.perf_counter();obj=C.cast(address,C.POINTER(KB if kind=='keyboard' else Mouse)).contents
                            selected=(kind=='mouse' or obj.vk in set(KEYS.values())|{119,121})
                            if selected and (message!=0x200 or now-last_move[0]>=.010):
                                event=dict(at=now,kind=kind,message=int(message),os_ms=obj.time,
                                    flags=obj.flags,injected=bool(obj.flags&(0x10 if kind=='keyboard' else 1)),
                                    phase=self.phase,round=self.round,source_sample=self.latest_sample)
                                if kind=='keyboard':event.update(vk=obj.vk,scan=obj.scan)
                                else:event.update(x=obj.point.x,y=obj.point.y,data=obj.data)
                                self.q.put(event)
                                if message==0x200:last_move[0]=now
                    except Exception as exc:self.error=repr(exc)
                return u.CallNextHookEx(None,code,message,address)
            self.kb=callback(lambda c,m,a:receive(c,m,a,'keyboard'))
            self.mouse=callback(lambda c,m,a:receive(c,m,a,'mouse'))
            handles=[u.SetWindowsHookExW(13,self.kb,k.GetModuleHandleW(None),0),u.SetWindowsHookExW(14,self.mouse,k.GetModuleHandleW(None),0)]
            if not all(handles):raise C.WinError(C.get_last_error())
            self.ready.set()
            try:
                msg=W.MSG()
                while u.GetMessageW(C.byref(msg),None,0,0)>0:
                    u.TranslateMessage(C.byref(msg));u.DispatchMessageW(C.byref(msg))
            finally:
                for h in handles:u.UnhookWindowsHookEx(h)
        except Exception as exc:self.error=repr(exc);self.ready.set()
    def snapshot(self):
        import win32api
        return sorted(k for k,v in KEYS.items() if win32api.GetAsyncKeyState(v)&0x8000)
    def close(self):
        if self.thread_id and hasattr(self,'api'):
            self.api.PostThreadMessageW(self.thread_id,0x12,0,0)
        if hasattr(self,'thread'):self.thread.join(3)
        self.q.put(None)
        if hasattr(self,'writer'):self.writer.join(3)

def suppress_policy_request(request):
    if (request.direction,request.sprint,request.tactic)!=(0,0,0):
        raise RuntimeError('human session rejected non-None policy request')
    return None

def record(model,env,backend,*,episodes,stop_file,**unused):
    import numpy as np
    from copy import deepcopy
    from pvpbot2.boundary_ppo import ExternalInterruption
    output=Path(backend.output);journal=backend.human_journal
    before=(model.num_timesteps,model._n_updates)
    original_submit=backend.local.runtime.submit;original_mask=backend.action_masks
    backend.local.runtime.submit=suppress_policy_request
    def masks():
        # Retain normal observation/proof updates; no policy owns human choices.
        original_mask()
        out=np.zeros(27,dtype=bool);out[[0,9,12]]=True
        return out
    backend.action_masks=masks
    results=[];began=time.perf_counter()
    backend.emit('execution_mode',mode='human_demonstration',model_controls=False,PPO=False,
        virtual_None_is_not_human_decision=True,input_journal='human_inputs.jsonl')
    try:
        with (output/'human_timeline.jsonl').open('w',encoding='utf-8',buffering=1) as f:
            for trial in range(episodes):
                journal.round=trial+1;journal.phase='preparation'
                env.begin_next_episode(model.boundary_policy_version)
                journal.phase='human_combat';backend.emit('human_round_started',round=trial+1)
                while True:
                    if stop_file.exists() or time.perf_counter()-began>1800 or journal.error:
                        raise ExternalInterruption('human_recording_stop:'+str(journal.error))
                    frame=env.latest_frame;journal.latest_sample=frame.sample_id
                    mask=env.action_masks()[0].copy();action=np.zeros(3,dtype=np.int64)
                    f.write(json.dumps(dict(round=trial+1,source_sample_id=frame.sample_id,
                        source_at=frame.sampled_at,recorded_at=time.perf_counter(),
                        human_os_held=journal.snapshot(),virtual_action_only=True),separators=(',',':'))+'\n')
                    backend.record_policy_sample(action,0.,0.,mask,model.boundary_policy_version,env.clock())
                    _,_,done,_=env.step(action[None,:])
                    if done[0]:
                        journal.phase='round_finished'
                        results.append(dict(policy_kind='human',trial=trial,not_model_evaluation=True,
                            actual_metrics=deepcopy(backend.episodes[-1])))
                        break
            return [dict(policy_kind='human',episodes=len(results),rows=results,not_model_evaluation=True)]
    finally:
        journal.phase='closing';backend.local.runtime.submit=original_submit;backend.action_masks=original_mask
        (output/'human_result.json').write_text(json.dumps(dict(episodes=results,
            human_inputs_are_authoritative=True,virtual_transitions_not_training_data=True,
            optimizer_unchanged=(before==(model.num_timesteps,model._n_updates))),ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    from scripts import train_live
    from pvpbot2.full_pvp_env import FullPVPBackend
    from pvpbot2.local_game import LocalGame
    p=argparse.ArgumentParser();p.add_argument('--template',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=5);p.add_argument('--validate-only',action='store_true')
    a=p.parse_args();out=a.output.resolve();job=ROOT/'runs/jobs'/out.name
    if out.exists() or job.exists():raise ValueError('new output/job required')
    argv=json.loads(a.template.read_text(encoding='utf-8'))['arguments'][1:]
    def setarg(flag,value):
        if flag in argv:
            i=argv.index(flag);argv[i+1]=str(value)
        else:argv.extend([flag,str(value)])
    for flag in ('--skip-initial-evaluation','--export-first-rollout-diagnostics'):
        if flag in argv:argv.remove(flag)
    for flag in ('--entropy-coef','--gae-lambda','--learning-rate'):
        if flag in argv:
            i=argv.index(flag);del argv[i:i+2]
    for k,v in {'--mode':'evaluate','--resume':a.source.resolve(),'--output':out,
                '--eval-episodes':a.episodes,'--defense-seconds':180,'--max-round-seconds':240}.items():setarg(k,v)
    if '--opponent-opening-flame-spear' not in argv:argv.append('--opponent-opening-flame-spear')
    if a.validate_only:argv.append('--validate-only')
    job.mkdir(parents=True);(job/'job.json').write_text(json.dumps(dict(arguments=argv,
        human_controls=True,training=False,episodes=a.episodes,source=str(a.source)),indent=2),encoding='utf-8')
    original_start=FullPVPBackend.start;original_local_start=LocalGame.start;original_eval=train_live.evaluate_frozen
    journals=[]
    def start(backend):
        j=HumanJournal(Path(backend.output)/'human_inputs.jsonl');journals.append(j);backend.human_journal=j
        j.start()
        return original_start(backend)
    def local_start(local):
        j=journals[-1]
        if local.video:local.video.fps=30.
        original_snapshot=local.sampler.input_snapshot
        def snapshot():
            state=original_snapshot();state['human_os_held']=j.snapshot()
            if state.get('control_owner')=='policy':state['control_owner']='human'
            return state
        local.sampler.input_snapshot=snapshot
        return original_local_start(local)
    FullPVPBackend.start=start;LocalGame.start=local_start;train_live.evaluate_frozen=record
    code=1
    try:code=train_live.main(argv);return code
    finally:
        FullPVPBackend.start=original_start;LocalGame.start=original_local_start;train_live.evaluate_frozen=original_eval
        for j in journals:j.close()
        summary=json.loads((out/'run_summary.json').read_text(encoding='utf-8')) if (out/'run_summary.json').exists() else {}
        completion=dict(returncode=code,status=summary.get('status'),error=summary.get('error'),
            finished_at=time.time(),input_events=sum(j.count for j in journals),
            journal_errors=[j.error for j in journals],human_controls=True,PPO_updates=0)
        (job/'completion.json').write_text(json.dumps(completion,indent=2),encoding='utf-8')
        print(json.dumps(completion),flush=True)

if __name__=='__main__':raise SystemExit(main())
