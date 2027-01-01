"""No window focus or hardware key backend may be used here."""
import gzip
import json
import threading
import time
from types import SimpleNamespace

import pytest

from pvpbot2 import duel_assist as d


class NoKeys:
    def __init__(self):
        self.held = set()
        self.down = []
        self.enabled = False

    def enable(self):
        self.enabled = True

    def press(self, key):
        assert self.enabled
        self.down.append(key)
        self.held.add(key)

    def release(self, key):
        self.held.discard(key)

    def disable(self):
        self.enabled = False
        self.held.clear()

    def release_all(self):
        self.held.clear()


class Mutex:
    locked = False

    def acquire(self):
        assert not self.locked
        self.locked = True

    def close(self):
        self.locked = False


class Playback:
    source_slot = 2

    def __init__(self, rows):
        self.rows, self.i = rows, 0

    def read(self):
        slots = self.rows[self.i]["slots"]
        self.i += 1
        now = time.perf_counter()
        return [dict(s, sample_started=now, read_started=now, read_ended=now, sample_ended=now)
                for s in slots]

    def bind(self):
        return self.read()

    def verify(self):
        pass


@pytest.fixture()
def guard(monkeypatch):
    monkeypatch.setattr(d, 'verify_pool', lambda pid: None)
    monkeypatch.setattr(d, 'foreground', lambda pid: True)
    monkeypatch.setattr(d, 'down', lambda vk: False)
    return d.StopGuard(45, threading.Event())


def test_frozen_cpu_replay(guard, tmp_path):
    path = d.ROOT / 'runs/live/human86_retest_a2223/learner/samples.jsonl'
    if not (path.is_file() and (d.BUNDLE/'model.zip').is_file()):
        pytest.skip("private V2223 archive and replay required")
    rows = []
    with path.open(encoding="utf8") as file:
        for row in map(json.loads, file):
            if row.get("mode") == "combat":
                rows.append(row)
                if len(rows) == 26:
                    break
    frozen = d.load_agent()
    assert not frozen.policy.training
    assert not any(p.requires_grad for p in frozen.policy.parameters())
    for idx in range(2):
        target, keys, lock = Playback(rows), NoKeys(), Mutex()
        runtime = d.InputRuntime(keys, exclusive_lock=lock, full_tactics=True, retap_gap_s=.02,
                                 resource_tactics=bool(frozen.backend.full_tactic_manager.resource_tactics))
        result = d.run_duel(frozen, target, guard, lambda *args: None, check=lambda:target.i >= len(rows),
                            runtime=runtime, seed=2223, out=tmp_path, record=bool(idx))
        assert result['released'] and not lock.locked and not keys.held
        assert result['submissions'] == len(rows)-2 and result['slot'] == 2
        assert keys.down and not {'e','item4','q'}.intersection(keys.down)
        folder = tmp_path / 'local_records'
        if not idx:
            assert not folder.exists()
            continue
        [path] = folder.glob("*.jsonl.gz")
        with gzip.open(path, "rt") as f:
            replay = list(map(json.loads, f))
        frames = [r for r in replay if r["kind"] == "frame"]
        assert result['recording']['status'] == 'saved'
        assert replay[0]["manifest"] == d.MANIFEST and replay[-1]["released"]
        assert len(frames) == len(rows)-2 == replay[-1]["frames"]
        assert [r["action_index"] for r in frames] == list(range(len(frames)))
        for row in frames:
            assert row["slot"] == 2 and len(row["action"]) == 3 and any(row["mask"])
            assert row["t"] <= row["read_t"] <= row["decision_t"] <= row["submit_t"]
            assert "name" not in row["target"] and "local_id" not in row["self"]
        assert [r["key"] for r in replay if r["kind"] == "key" and r["op"] == "press"] == keys.down



@pytest.mark.parametrize('kind', ['focus', 'F10', 'window', 'foreground_error'])
def test_latch_until_new_session(guard, monkeypatch, kind):
    def bad(pid):
        raise OSError("gone")
    if kind == 'window':
        guard.quit_event.set()
    elif kind == 'F10':
        monkeypatch.setattr(d, 'down', lambda key:key==d.F10)
    else:
        monkeypatch.setattr(d, 'foreground', bad if kind=='foreground_error' else lambda pid:False)
    with pytest.raises(d.Stopped):
        guard.check()
    reason = guard.reason
    monkeypatch.setattr(d, 'foreground', lambda pid: True)
    monkeypatch.setattr(d, 'down', lambda key:False)
    guard.quit_event.clear()
    assert guard.lease()[:2] == (False, reason)


@pytest.mark.parametrize('stop', ['focus', 'storage'])
def test_recorder_boundary_does_not_own_or_delay_release(stop, guard, monkeypatch, tmp_path):
    from pvpbot2 import duel_recording as rec
    if stop == "storage":
        monkeypatch.setattr(rec, "CAP_BYTES", 0)
    keys, lock = NoKeys(), Mutex()
    runtime = d.InputRuntime(keys, exclusive_lock=lock)
    history = []
    def prepare(**kw):
        if stop == "focus":
            monkeypatch.setattr(d, "foreground", lambda _: False)
        return {"request": True, "decision": SimpleNamespace(
            decision_id="test:a1", sampled_action=(0, 0, 0), actual_mask=(True,) * 28,
            sampled_at=time.perf_counter(), log_probability=-0.1)}
    agent = SimpleNamespace(round_id="test", bind=lambda *args:None,
                            reset=lambda *args,**kw:None, observe=lambda *args,**kw:None,
                            prepare=prepare, submit=lambda:history.append(1))
    rows = [{"slots": [{"local_id": i, "hp": 77} for i in (1, 3)]}] * 5
    info = d.run_duel(agent, Playback(rows), guard, lambda *_:None,
                      check=lambda:bool(history), runtime=runtime, out=tmp_path, record=True)
    assert info["released"] and not keys.held and not lock.locked
    if stop == "storage":
        assert history == [1] and info["recording"]["status"] == "incomplete"
    else:
        assert info["stopped"] == "游戏失去前台" and not history
        [path] = (tmp_path / "local_records").glob("*.jsonl.gz")
        with gzip.open(path,'rt') as file:
            frame = next(x for x in map(json.loads, file) if x["kind"] == "frame")
        assert frame["submit_t"] is None and frame["action"] == [0, 0, 0]


@pytest.mark.parametrize('when', ['bind','verify','reset','post_reset','fight','check','during','pre_submit',
                                   'model','stop_and_hold','aborted','busy','cancel','late','expired'])
def test_every_exit_releases_owned_inputs(guard, tmp_path, monkeypatch, when):
    lock, keys = Mutex(), NoKeys()
    runtime = d.InputRuntime(keys, exclusive_lock=lock)
    events = []
    def fail(stage, value=None):
        if when == stage:
            raise d.DuelTargetError('duel_'+stage)
        return value

    def verify():
        fail('verify' if 'read' not in events else 'pre_submit')

    def read():
        fail('post_reset' if 'read' not in events else 'during')
        if events and when=="late":
            time.sleep(.082)
        events.append('read')
        return [{'local_id':i, 'hp':2000} for i in [9,12]]

    def prepare(**kw):
        if when=='expired':
            time.sleep(.082)
        if when=='model':
            raise RuntimeError("model failure")
        if when=='cancel':
            guard.quit_event.set()
        return {'release_required':when=='aborted','request':True}

    def check():
        keys.press('w')
        fail("check")
        return when=='stop_and_hold'

    if when=='busy':
        lock.locked = True
        keys.held.add('other')
    fake = SimpleNamespace(round_id='x', bind=lambda *args:None, reset=lambda *args,**kwargs:fail("reset"),
                           observe=lambda *a, **kw:None, prepare=prepare, submit=lambda:pytest.fail("stale action"))
    target = SimpleNamespace(source_slot=3, bind=lambda:fail('bind',[{'local_id':1},{'local_id':2}]),
                             read=read, verify=verify)
    def go():
        return d.run_duel(fake,target,guard,lambda *args:None,runtime=runtime,check=check,
                          fight=lambda:fail("fight"),out=tmp_path)
    if when=='busy':
        with pytest.raises(AssertionError):
            go()
        assert lock.locked and keys.held == {'other'}
        return
    if when=='model':
        with pytest.raises(RuntimeError,match="model failure"):
            go()
    else:
        info = go()
        assert info['submissions']==0
    assert not keys.held and not lock.locked and not keys.enabled


def test_broken_bundle(tmp_path):
    (tmp_path/'manifest.json').write_bytes(b'{}')
    with pytest.raises(ValueError):
        d.verified_bundle(tmp_path)
    if (d.BUNDLE/'manifest.json').exists():
        (tmp_path/'manifest.json').write_bytes((d.BUNDLE/'manifest.json').read_bytes())
        (tmp_path/'model.zip').write_bytes(b'bad')
        with pytest.raises(ValueError):
            d.verified_bundle(tmp_path)



@pytest.mark.parametrize('vk', [0x1b,ord("G")])
def test_open_menu(guard, monkeypatch, vk):
    monkeypatch.setattr(d, 'down', lambda key: key==vk)
    assert not guard.lease()[0]
    with pytest.raises(d.Stopped):
        guard.check()


def test_deferred_press_rechecks_target_and_always_permits_release(guard):
    calls = []
    def invalid_target():
        raise d.DuelTargetError("duel_lock_changed")
    keys = d.GuardedKeys(SimpleNamespace(_press_logical=lambda k:calls.append(('press', k)),
                                         _release_logical=lambda k:calls.append(('release', k))))
    keys.guard = guard
    keys.target = SimpleNamespace(verify=lambda:None)
    keys.press("w")
    keys.target = SimpleNamespace(verify=invalid_target)
    with pytest.raises(d.DuelTargetError):
        keys.press("light")
    guard.quit_event.set()
    keys.release("w")
    assert calls==[('press','w'),('release','w')]


def test_controlled_release_failure_is_fatal(guard, tmp_path):
    keys = NoKeys()
    mutex = Mutex()
    runtime = d.InputRuntime(keys,exclusive_lock=mutex)
    slots = [{'local_id':i} for i in (1,2)]
    target = SimpleNamespace(read=lambda: slots, bind=lambda:slots, verify=lambda:None)
    fake = SimpleNamespace(bind=lambda *args:None, reset=lambda *args,**kwargs:None)
    def break_release():
        keys.press('w')
        def bad_disable():
            raise OSError("test")
        keys.disable = bad_disable
        return True
    with pytest.raises(d.ReleaseFailure):
        d.run_duel(fake,target,guard,lambda *args:None,runtime=runtime,check=break_release,out=tmp_path)
    assert not keys.held and not mutex.locked


def test_double_panel_does_not_start_another_agent(monkeypatch):
    def busy():
        raise d.ControlBusyError("mock")
    monkeypatch.setattr(d, 'WindowsControlMutex',lambda _:SimpleNamespace(acquire=busy))
    monkeypatch.setattr(d,'load_agent',lambda:pytest.fail("loaded twice"))
    notices=[]
    d.panel_loop(threading.Event(), lambda *a:notices.append(a))
    assert len(notices)==1 and notices[0][0]=='error'


def test_hotkey_requires_new_edge_after_load_stop_and_restart(guard, monkeypatch):
    import psutil
    class Loop:
        def __init__(self):
            self.i=0
        def wait(self, seconds):
            self.i+=1
            return self.i>11
    loop = Loop()
    process=SimpleNamespace(info={"name":"eldenring.exe","num_threads":12},pid=45)
    close=[]
    calls=[]
    monkeypatch.setattr(psutil,'process_iter',lambda fields: [process])
    monkeypatch.setattr(d,'load_agent',lambda:object())
    monkeypatch.setattr(d,'attach',lambda pid: SimpleNamespace(close=lambda:close.append(pid)))
    monkeypatch.setattr(d,'DuelTarget',lambda reader: object())
    monkeypatch.setattr(d,'down',lambda key:loop.i in ({1,2,4,5,6,8,9,11} if key==d.F11 else {8}))
    def duel(*args,**kw):
        calls.append(loop.i)
        return {'stopped':'done'}
    monkeypatch.setattr(d,'run_duel',duel)
    d._panel_loop(loop,lambda *args:None)
    assert calls==[4,11] and close==[45]



@pytest.mark.parametrize("gap,expected", [
    (.034, 'ok'), (.051,'fresh'), (.066,'fresh'), (.078,'stop'), (.51,'stop'), (-.01,'stop')
])
def test_jitter_only_restarts_fresh_observer(gap,expected):
    resets = []
    observer=SimpleNamespace(config=SimpleNamespace(max_gap_s=.05),reset=resets.append)
    a=SimpleNamespace(current=SimpleNamespace(sampled_at=1.),identities=(1,3),
                      backend=SimpleNamespace(observer=observer))
    slots=[dict(valid=True,local_id=i,hp=88,sample_started=1.+gap-.001,sample_ended=1.+gap) for i in (1,3)]
    stats={}
    if expected=='stop':
        with pytest.raises(d.Stopped):
            d.check_spacing(a,slots,1.+gap,55,stats)
        assert not resets
    else:
        d.check_spacing(a,slots,1.+gap,55,stats)
        if expected=='ok':
            assert not resets
        else:
            assert len(resets)==1
            with pytest.raises(d.Stopped):
                d.check_spacing(a,slots,1.+gap,56,stats)
            assert len(resets)==1


@pytest.mark.parametrize('bad', [{'valid':False},{'hp':0},{'local_id':6},{'sample_started':.99},
                                 {'sample_ended':1.09}])
def test_invalid_actor_during_jitter_cannot_continue(bad):
    observer=SimpleNamespace(config=SimpleNamespace(max_gap_s=.05),reset=lambda _:pytest.fail("invalid reset"))
    a=SimpleNamespace(current=SimpleNamespace(sampled_at=1.),identities=(1,3),
                      backend=SimpleNamespace(observer=observer))
    pair=[dict(valid=True,local_id=i,hp=88,sample_started=1.059,sample_ended=1.06) for i in (1,3)]
    pair[1].update(bad)
    with pytest.raises(d.Stopped):
        d.check_spacing(a,pair,1.06,55,{})
