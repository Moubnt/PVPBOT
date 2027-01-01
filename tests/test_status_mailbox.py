"""Worker/controller transport under partial reads, blocked creates and stale frames."""
import base64
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import pytest
from pvpbot2 import partner, status_mailbox as box
from scripts.game_worker import AsyncStatusPublisher, LiveStatusWriter, StatusFileWriter, StatusPublicationError


def message(k, phase="running"):
    return json.dumps(dict(seq=k, run_id="x", phase=phase, note="测试",
                           updated_monotonic=float(k), last_processed_seq=k), ensure_ascii=False)


def test_two_separate_digests_split_reads_and_rollback(tmp_path):
    path=tmp_path/box.FILENAME
    s=box.Slots()
    s.start(path)
    try:
        with pytest.raises(ValueError):
            box.latest(path.read_bytes())
        for k in range(1, 4):
            frame=box.encode(k, message(k).encode())
            s.put(frame)
            if k==2:
                old=path.read_bytes()
        data=path.read_bytes()
        for index in range(len(frame)+1):
            for mixed in (data[:index]+old[index:], old[:index]+data[index:]):
                number,raw=box.latest(mixed)
                assert number in (2,3) and raw==message(number).encode()
        with pytest.raises(ValueError):
            box.latest(old,minimum=3)
        for byte in (0,4,13,19,22,box._HEAD,len(frame)-1):
            corrupt=bytearray(data)
            corrupt[byte]^=1
            assert box.latest(corrupt)[0]==2
            with pytest.raises(ValueError):
                box.latest(corrupt,minimum=3)
        with pytest.raises(ValueError):
            box.latest(data[:-1])
        with pytest.raises(FileExistsError):
            box.Slots().start(path)
    finally:
        s.close()


def test_long_payloads_on_either_slot_preserve_last_receipt(tmp_path):
    path=tmp_path/box.FILENAME
    s=box.Slots()
    s.start(path)
    try:
        previous=None
        for k,size in enumerate((30,30,30000,68000,50000,box.MAX_BYTES),1):
            payload=os.urandom(size)
            s.put(box.encode(k,payload))
            data=bytearray(path.read_bytes())
            assert box.latest(data)==(k,payload)
            if previous:
                data[(k-1)%2*s.width]^=1
                assert box.latest(data)==(k-1,previous)
            previous=payload
        with pytest.raises(ValueError):
            box.encode(k+1,b'a'*(box.MAX_BYTES+1))
    finally:
        s.close()


def test_slow_create_only_at_setup_not_on_publish(tmp_path,monkeypatch):
    # Replay the reported create/open duration without making the test sleep.
    now=[1.0]
    opens=[]
    saved=Path.open
    def slow(path,mode,*a,**kw):
        if mode=='xb':
            now[0]+=1.2668811
            opens.append(path)
        return saved(path,mode,*a,**kw)
    path=tmp_path/'status.json'
    with monkeypatch.context() as patch:
        patch.setattr(Path,'open',slow)
        old=StatusFileWriter(clock=lambda:now[0])
        old(path,message(0))
        assert old.snapshot()['max_wall_s']['open']>.75
        new=LiveStatusWriter(clock=lambda:now[0])
        new.start(tmp_path)
        try:
            for k in range(1,1385):
                new(path,message(k))
        finally:
            new.slots.close()
    assert len(opens)==2
    d=new.snapshot()
    assert d['max_wall_s']['open_before_control']>.75
    assert d['max_wall_s']['write']==0 and d['successes']==d['serial']==1384
    assert box.latest((tmp_path/box.FILENAME).read_bytes())==(1384,message(1384).encode())


def test_io_stall_still_expires_and_never_resumes(tmp_path,monkeypatch):
    now=[1.]
    gate=threading.Event()
    entered=threading.Event()
    wr=LiveStatusWriter(clock=lambda:now[0])
    wr.start(tmp_path)
    def blocked(frame):
        entered.set()
        assert gate.wait(3)
    monkeypatch.setattr(wr.slots,'put',blocked)
    pub=AsyncStatusPublisher(tmp_path/'status.json',write=wr,clock=lambda:now[0])
    pub.start()
    try:
        pub.publish(dict(seq=1))
        assert entered.wait(1)
        now[0]+=.751
        with pytest.raises(StatusPublicationError,match="io_timeout"):
            pub.check()
        assert pub.snapshot()['timeout_snapshot']['io']['active']['stage']=='write'
    finally:
        gate.set()
        with pytest.raises(StatusPublicationError,match="io_timeout"):
            pub.close()
        wr.slots.close()
    assert not pub.snapshot()['writer_alive']
    with pytest.raises(StatusPublicationError):
        pub.publish(dict(seq=2))


def test_concurrent_rpc_style_reads_no_mixed_snapshots(tmp_path):
    path=tmp_path/box.FILENAME
    writer=LiveStatusWriter()
    writer.start(tmp_path)
    errors=[]
    def publish():
        try:
            for k in range(1,1601):
                writer(None,message(k))
                if k%100==0:
                    time.sleep(.0005)
        except Exception as exc:
            errors.append(exc)
    wr=threading.Thread(target=publish)
    wr.start()
    try:
        seen=0
        while wr.is_alive():
            try:
                index,raw=box.latest(path.read_bytes(),minimum=seen)
            except ValueError:
                continue
            assert index>=seen and raw==message(index).encode()
            seen=index
        wr.join()
        assert not errors and box.latest(path.read_bytes(),minimum=seen)[0]==1600
    finally:
        wr.join()
        writer.slots.close()


@pytest.mark.parametrize('last',['stopped','external_interrupt','stale','wrong_run'])
def test_active_partner_monitor(tmp_path,monkeypatch,last):
    clock=[10.]
    calls=[]
    fails=[]
    wr=LiveStatusWriter()
    wr.start(tmp_path)
    path=tmp_path/box.FILENAME
    class Stop:
        def wait(self,seconds):
            clock[0]+=seconds
            assert clock[0]<13.
        def set(self): pass
        def is_set(self): return False
    def rpc(*args,**kwargs):
        assert args[2]=='read_file' and args[3]['path']=='p/'+box.FILENAME
        calls.append(clock[0])
        if len(calls)==1:
            wr(None,message(1))
        if len(calls)==3 and last!='stale':
            text=message(2,last)
            wr(None,text if last!='wrong_run' else text.replace('"x"','"another"'))
        d=path.read_bytes()
        return dict(content_b64=base64.b64encode(d),sha256=hashlib.sha256(d).hexdigest())
    monkeypatch.setattr(partner,'time',SimpleNamespace(perf_counter=lambda:clock[0]))
    monkeypatch.setattr(partner,'rpc',rpc)
    obj=SimpleNamespace(live_status=True,host='',config=None,folder='p',condition=threading.Condition(),
        run_id='x',stop_event=Stop(),error=None,latest=None,closing=True,on_failure=fails.append,
        renewer=SimpleNamespace(stop_event=Stop(),raise_if_failed=lambda:None))
    try:
        partner.Partner._monitor(obj)
        if last=='stopped':
            assert not fails and obj.latest['last_processed_seq']==2
        elif last=='external_interrupt':
            assert fails and obj.latest['phase']==last
        else:
            assert fails and obj.last_received_at==10. and obj.latest['last_processed_seq']==1
            assert ('no longer advancing'if last=='stale'else 'run mismatch')in obj.error
    finally:
        wr.slots.close()
