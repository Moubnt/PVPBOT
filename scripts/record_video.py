"""Read-only WGC/encoding worker; stdin EOF means its parent has stopped.

Only observation sequence/timestamp metadata crosses the pipe. Pixel processing
stays in this interpreter. Use GameRecorder rather than launching it unattended.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def stdin_lines(stop):
    """Poll the Windows pipe without a blocking CRT stdin read during imports.

    On this host a blocked text stdin reader stalls NumPy native initialization
    until another pipe message arrives. PeekNamedPipe avoids that lock interaction
    and detects parent EOF even when it sends no more observation metadata.
    """
    if os.name!='nt':
        yield from sys.stdin
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    peek=kernel.PeekNamedPipe
    peek.argtypes=[wintypes.HANDLE,wintypes.LPVOID,wintypes.DWORD,
                   ctypes.POINTER(wintypes.DWORD),ctypes.POINTER(wintypes.DWORD),ctypes.POINTER(wintypes.DWORD)]
    peek.restype=wintypes.BOOL
    descriptor=sys.stdin.fileno();handle=msvcrt.get_osfhandle(descriptor);pending=b''
    while not stop.is_set():
        available=wintypes.DWORD()
        if not peek(handle,None,0,None,ctypes.byref(available),None):
            error=ctypes.get_last_error()
            if error in (109,232):break  # ERROR_BROKEN_PIPE / ERROR_NO_DATA
            raise ctypes.WinError(error)
        if not available.value:
            stop.wait(.01)
            continue
        chunk=os.read(descriptor,min(4096,available.value))
        if not chunk:break
        pending+=chunk
        while b'\n' in pending:
            line,pending=pending.split(b'\n',1)
            yield line.decode('utf-8')
        if len(pending)>65536:raise ValueError('oversized video metadata message')
    if pending:raise ValueError('incomplete video metadata message at EOF')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fps',type=float,default=5)
    parser.add_argument('--max-seconds',type=float,default=14400)
    args=parser.parse_args()
    if not 0<args.fps<=60:parser.error('fps must be in (0, 60]')
    if not 0<args.max_seconds<=86400:parser.error('max-seconds must be in (0, 86400]')
    args.output.mkdir(parents=True,exist_ok=True)
    stop=threading.Event();finished=threading.Event()
    metadata_lock=threading.Lock();observations=deque(maxlen=256)
    state={'reason':None,'error':None}
    began=time.perf_counter();stages=[]

    def stage(name):
        stages.append(dict(stage=name,at=time.perf_counter()))

    def emit(message):
        try:print(json.dumps(message),flush=True)
        except (OSError,ValueError):state['reason']='parent_status_pipe_closed';stop.set()

    def receive():
        try:
            for line in stdin_lines(stop):
                message=json.loads(line)
                if message.get('event')=='observation':
                    message['received_at']=time.perf_counter()
                    with metadata_lock:observations.append(message)
                elif message.get('event')=='stop':break
        except (OSError,ValueError) as exc:
            state['error']=f'metadata input: {exc!r}'
        finally:
            if state['reason'] is None:state['reason']='parent_stdin_eof'
            stop.set()

    receiver=threading.Thread(target=receive,name='parent_liveness_and_metadata',daemon=True)
    receiver.start()

    def watchdog():
        if not stop.wait(max(0,began+args.max_seconds-time.perf_counter())):
            state['reason']='finite_duration';state['error']='finite recorder duration reached'
            emit(dict(event='error',error=state['error']));stop.set()
        if not finished.wait(3):
            # Covers a main thread stuck during startup or capture cleanup after
            # its parent has died. Normal closure flushes the MP4 in finally.
            result=dict(pid=os.getpid(),frames=index,started_at=began,ended_at=time.perf_counter(),
                        forced_exit=True,video_may_be_incomplete=True,stages=stages,**state)
            (args.output/'video_worker_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
            os._exit(2)

    capture=None;writer=None;index=0
    threading.Thread(target=watchdog,name='finite_video_lifetime',daemon=True).start()
    try:
        stage('imports_started')
        import cv2
        from pvpbot.capture.screen import BetterCamWindowCapture,resize_for_model
        stage('imports_finished')
        # Avoid the encoder creating a large competing OpenCV CPU pool.
        cv2.setNumThreads(1)
        if not stop.is_set():
            stage('capture_starting')
            capture=BetterCamWindowCapture()
            stage('capture_started')
            writer=cv2.VideoWriter(str(args.output/'review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(960,540))
            if not writer.isOpened():raise RuntimeError('VideoWriter could not open review.mp4')
        with (args.output/'video_index.jsonl').open('w',encoding='utf-8',buffering=1) as stream:
            while not stop.is_set():
                started=time.perf_counter()
                if started-began>=args.max_seconds:
                    raise TimeoutError('finite recorder duration reached')
                with capture.wgc_condition:
                    frame=capture.grab()
                    arrived=capture.wgc_latest_arrived_at;sequence=capture.wgc_frame_sequence
                grabbed_at=time.perf_counter()
                with metadata_lock:available=list(observations)
                latest=next((row for row in reversed(available) if row['read_ended']<=grabbed_at),None)
                at_capture=next((row for row in reversed(available)
                                 if arrived is not None and row['read_ended']<=arrived),None)
                writer.write(resize_for_model(frame,width=960,height=540))
                row=dict(video_frame=index,read_at=grabbed_at,capture_arrived_at=arrived,
                         capture_sequence=sequence,capture_age_s=None if arrived is None else grabbed_at-arrived,
                         observation_sequence=None if latest is None else latest['sequence'],
                         observation_monotonic=None if latest is None else latest['monotonic'],
                         observation_read_ended=None if latest is None else latest['read_ended'],
                         observation_metadata_received_at=None if latest is None else latest['received_at'],
                         observation_age_s=None if latest is None else grabbed_at-latest['read_ended'],
                         capture_observation_sequence=None if at_capture is None else at_capture['sequence'],
                         capture_observation_read_ended=None if at_capture is None else at_capture['read_ended'],
                         encoded_at=time.perf_counter(),worker_pid=os.getpid(),
                         clock='local_host_perf_counter',alignment='latest_received_completed_observation')
                stream.write(json.dumps(row)+'\n')
                if index==0:emit(dict(event='ready',pid=os.getpid(),**row))
                index+=1
                stop.wait(max(0,min(1/args.fps-(time.perf_counter()-started),
                                    began+args.max_seconds-time.perf_counter())))
    except BaseException as exc:
        state['error']=repr(exc);state['reason']='capture_or_encode_error'
        traceback.print_exc(file=sys.stderr)
        emit(dict(event='error',error=repr(exc)))
    finally:
        stop.set()
        if writer is not None:writer.release()
        if capture is not None:capture.close()
        result=dict(pid=os.getpid(),frames=index,started_at=began,ended_at=time.perf_counter(),stages=stages,**state)
        (args.output/'video_worker_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        finished.set()
        emit(dict(event='closed',**result))
    return 1 if state['error'] else 0


if __name__=='__main__':
    raise SystemExit(main())
