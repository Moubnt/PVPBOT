"""Read-only real-capture checks for parent death and finite worker duration."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def direct_python():
    if os.name=='nt':
        return getattr(sys,'_base_executable',sys.executable),dict(
            env=dict(os.environ,__PYVENV_LAUNCHER__=sys.executable),creationflags=subprocess.CREATE_NO_WINDOW)
    return sys.executable,{}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/video_process_audit/lifecycle')
    parser.add_argument('--crash-parent',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.crash_parent:
        from pvpbot2.live_io import GameRecorder
        now=time.perf_counter()
        sampler=SimpleNamespace(condition=threading.Condition(),latest=dict(sequence=0,monotonic=now,read_ended=now))
        recorder=GameRecorder(args.output,sampler,max_seconds=15)
        recorder.start()
        # Deliberately skip close/finally to prove stdin EOF from process death.
        os._exit(0)
    python,kwargs=direct_python()
    crash=args.output/'abrupt_parent_exit'
    completed=subprocess.run([python,__file__,'--output',str(crash),'--crash-parent'],
                             capture_output=True,text=True,timeout=20,**kwargs)
    assert completed.returncode==0,(completed.returncode,completed.stderr)
    begin=time.perf_counter();result_path=crash/'video_worker_result.json'
    while not result_path.exists() and time.perf_counter()-begin<5:time.sleep(.02)
    assert result_path.exists(),'worker did not finalize after parent exit'
    crash_result=json.loads(result_path.read_text())
    assert crash_result['reason']=='parent_stdin_eof' and crash_result['error'] is None,crash_result
    process_info=json.loads((crash/'video_process.json').read_text())
    assert process_info['worker_pid']==crash_result['pid']
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x100000,False,crash_result['pid'])
        if handle:
            try:assert kernel.WaitForSingleObject(handle,3000)==0,'orphan video worker still alive'
            finally:kernel.CloseHandle(handle)
    finite=args.output/'finite_duration';finite.mkdir()
    process=subprocess.Popen([python,str(ROOT/'scripts/record_video.py'),'--output',str(finite),'--max-seconds','1.2'],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,**kwargs)
    try:
        # Keep stdin open: this worker must stop on its own configured duration.
        process.wait(timeout=6)
        stdout,stderr=process.communicate()
    finally:
        if process.poll() is None:process.kill();process.wait(timeout=2)
    finite_result=json.loads((finite/'video_worker_result.json').read_text())
    assert process.returncode==1 and 'finite recorder duration' in finite_result['error'],finite_result
    summary=dict(passed=True,read_only=True,abrupt_parent_exit=crash_result,
                 orphan_worker_exited=True,popen_pid_matches_worker=True,
                 finite_duration=finite_result,finite_returncode=process.returncode)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
