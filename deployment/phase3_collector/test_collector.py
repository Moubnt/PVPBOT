"""All tests use fabricated game state. No access to a window, game process or network."""
import copy
import gzip
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import zipfile
from contextlib import contextmanager
import duel_session
import duel_data

if not sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from pvpbot2.duel_target import DuelTarget, DuelTargetError

@contextmanager
def patched(module,key,value):
    old=getattr(module,key)
    setattr(module,key,value)
    try:yield
    finally:setattr(module,key,old)

from duel_data import ACTIONS, LOCAL, Record, SCHEMA, encoded, export_local, identify, read_local, save_local, validate
from duel_session import End, Game, capture
from pair_review import compare, load

TEST_CODE="N87DWT"

def actors(a=2600,b=2600):
    return [dict(hp=hp,max_hp=2600,valid=True,animation_a=27032000,animation_clock_observed=True,
                 animation_internal_id=27032000,animation_elapsed_seconds=.0008,position_x=300.+1.5*i,
                 position_z=-280.+2*i,facing_x=.8,facing_z=.6, name="UNSHAREABLE", local_id="UNSHAREABLE",
                 account="UNSHAREABLE",note="UNSHAREABLE")for i,hp in enumerate((a,b))]

def duel():
    h=[dict(kind="start",schema=SCHEMA,session_code=TEST_CODE,round=1,side="host",frozen=True,version=2253)]
    p=Record(TEST_CODE,1)
    for i in range(125):
        t=i*33000
        states=actors(2600-320*(i>=9)-230*(i>=103),2600-170*(i>=81))
        h.append(dict(kind="frame",seq=i,t_us=t+int(i>0)*1000,self={"hp":states[1]["hp"]},target={"hp":states[0]["hp"]}))
        p.frame(t,1500,states)
        p.poll(t+1500, ["back","sprint_roll"]if i<4 else ["light"]if i<=7 else [])
    h.append(dict(kind="end",frames=125,released=True,terminal_confirmed=False))
    return h,p.finish(t+6000,"manual")

class Clock:
    t=1_000_000
    flag=False
    def __call__(self):return self.t
    def wait(self,seconds):self.t+=round(seconds*1e6)
    def is_set(self):return self.flag
    def set(self):self.flag=True

class FakeDuel:
    def __init__(self,clock,reason,at):
        self.clock=clock
        self.reason=reason
        self.at=at
        self.held=[True,True,False,True]
        self.activations=self.polls=self.frames=0
        self.closed=False
    def start_pressed(self):
        return self.held.pop(0)
    def stop_pressed(self):
        return False
    def attach(self):
        if self.activations:raise End('manual')
        self.activations+=1
        if self.reason=="failed_bind":raise End("not_ready")
    def observe(self,first):
        assert first==(self.frames==0)
        self.frames+=1
        return actors()
    def guard(self):
        if self.polls>=self.at:
            if self.reason=="gap":self.clock.t+=500_000
            elif self.reason=="manual":self.clock.flag=True
            elif self.reason=="ended":raise End("ended",[0,2600])
            elif self.reason=="error":raise RuntimeError("UNSHAREABLE")
            else:raise End(self.reason)
    def actions(self):
        self.polls+=1
        return ["right","sprint_roll","guard"]
    def close(self):self.closed=True

class CollectorChecks(unittest.TestCase):
    def setUp(self):
        self.workspace=tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.temp=Path(self.workspace.name)
    def test_rejects_bad_pair(self):
        for v in ["abc","ABC123&","../123456","A"*13,"用户输入",123456]:
            with self.assertRaises(ValueError):identify(v,1)
        for n in [0,10000,True,1.2,"1"]:
            with self.assertRaises(ValueError):identify(TEST_CODE,n)
    def test_game_pid_needs_only_one_exact_running_process(self):
        from types import SimpleNamespace
        import pymem.process
        def entry(pid,name=b"ELDENRING.EXE",threads=1):
            return SimpleNamespace(th32ProcessID=pid,szExeFile=name,cntThreads=threads)
        unavailable=[entry(40,b"eldenring.exe.bak"),entry(41,b"xeldenring.exe"),entry(50,threads=0)]
        def forbidden(*args,**kwargs):self.fail("standby attempted game access")
        with patched(pymem.process,"open",forbidden),patched(pymem.process,"module_from_name",forbidden):
            for group in ([],unavailable,[entry(20),entry(21)],[entry(0)]):
                with patched(pymem.process,"list_processes",lambda:iter(group)):
                    with self.assertRaises(End)as exc:duel_session.game_pid()
                    self.assertEqual(exc.exception.reason,"game")
            with patched(pymem.process,"list_processes",lambda:iter([entry(20),*unavailable,entry(20)])):
                self.assertEqual(duel_session.game_pid(),20)
    def simulate(self,g):
        alerts=[]
        reason,n=capture(self.temp,g.clock,lambda *m:alerts.append(m),factory=lambda:g,clock=g.clock)
        return reason,n,alerts
    def test_no_fresh_f11_no_recording(self):
        g=FakeDuel(Clock(),"error",2)
        def held():
            if g.clock.t>1_500_000:g.clock.flag=True
            return True
        g.start_pressed=held
        self.assertEqual(self.simulate(g)[:2],("cancel",0))
        self.assertEqual((g.activations,g.polls),(0,0))
        self.assertFalse(list(self.temp.iterdir()))
        self.assertTrue(g.closed)
    def test_f10_while_saving(self):
        g=FakeDuel(Clock(),"ended",4)
        writing=threading.Event()
        observed=threading.Event()
        def press():
            if not writing.is_set():return False
            observed.set()
            return True
        g.stop_pressed=press
        def write(rows,directory):
            writing.set()
            if not observed.wait(1):raise AssertionError
            return save_local(rows,directory)
        with patched(duel_session,"save_local",write):
            self.assertEqual(self.simulate(g)[:2],("manual",1))
        self.assertTrue(g.clock.is_set())
        self.assertEqual(read_local(next(self.temp.glob("*.jsonl.gz")))[-1]["reason"],"ended")
    def test_stop_conditions(self):
        for why in ["manual","focus","menu","unlock","error","failed_bind","gap","ended"]:
            target=self.temp/why
            clock=Clock()
            game=FakeDuel(clock,why,64)
            alerts=[]
            reason,count=capture(target,clock,lambda *m:alerts.append(m),factory=lambda:game,clock=clock)
            self.assertTrue(game.closed)
            if why=="failed_bind":
                self.assertEqual((reason,count),("manual",0))
                self.assertIn(("pause",("not_ready",0)),alerts)
                self.assertFalse(list(target.iterdir()))
                self.assertEqual(game.polls,0)
                continue
            self.assertEqual(count,1)
            rows=read_local(next(target.glob("*.jsonl.gz")))
            self.assertEqual(rows[-1]["reason"],why)
            self.assertTrue(any(a[0]=="live"for a in alerts))
            self.assertEqual(game.activations,1)
            self.assertEqual(rows[-1]["terminal_confirmed"],why=="ended")
            self.assertLessEqual(rows[-1]["input_polls"],64)
            self.assertLessEqual(rows[-1]["max_poll_gap_us"],8001)
    def test_f11_before_first_lock(self):
        class Delayed(FakeDuel):
            def attach(self):
                self.activations+=1
                if self.activations==2:raise End("focus")
            def observe(self,first):
                if self.activations<=6:
                    if self.polls or not first:raise AssertionError
                    raise End("not_ready")
                return super().observe(first)
        g=Delayed(Clock(),"manual",12)
        reason,count,alerts=self.simulate(g)
        self.assertEqual((reason,count,g.activations),("manual",1,7))
        keys=[k for k,value in alerts]
        self.assertEqual(keys.count("start"),1)
        self.assertLess(keys.index("pause"),keys.index("live"))
        self.assertIn(("pause",("focus",0)),alerts)
        rows=read_local(next(self.temp.glob("*.jsonl.gz")))
        self.assertEqual((rows[0]["round"],rows[1]["t_us"],rows[-1]["input_polls"]),(1,0,12))
    def test_segment_advancing_clock_first_frame_is_origin(self):
        class AdvancingClock(Clock):
            # Real clocks progress between setup and the first loop iteration.
            def __call__(self):
                self.t+=17
                return self.t
        clock=AdvancingClock()
        game=FakeDuel(clock,"ended",16)
        record=Record(TEST_CODE,1)
        with self.assertRaises(End) as end:
            duel_session.segment(game,record,clock,lambda *m:None,clock)
        self.assertEqual(end.exception.reason,"ended")
        rows=validate(record.finish(record.last,"ended",end.exception.hp))
        frames=[r for r in rows if r["kind"]=="frame"]
        intents=[r for r in rows if r["kind"]=="intent"]
        self.assertGreaterEqual(len(frames),3)
        self.assertEqual(frames[0]["t_us"],0)
        self.assertGreater(frames[0]["read_us"],0)
        self.assertGreaterEqual(intents[0]["t_us"],frames[0]["read_us"])
        self.assertGreater(frames[1]["t_us"],intents[0]["t_us"])
        self.assertEqual(read_local(save_local(rows,self.temp)),rows)
    def test_timeout(self):
        g=FakeDuel(Clock(),"error",100000)
        with patched(duel_session,"MAX_SECONDS",1):
            self.assertEqual(self.simulate(g)[:2],("manual",1))
        end=read_local(next(self.temp.glob("*.jsonl.gz")))[-1]
        self.assertEqual(end["reason"],"timeout")
        self.assertLessEqual(end["t_us"],1_000_000)
    def test_capacity_end(self):
        g=FakeDuel(Clock(),"error",100000)
        with patched(duel_data,"MAX_ROWS",100):
            self.assertEqual(self.simulate(g)[:2],("manual",1))
        rows=read_local(next(self.temp.glob("*.jsonl.gz")))
        self.assertEqual(rows[-1]["reason"],"limit")
        self.assertEqual(len(rows),100)
    def test_continuous_session(self):
        class Series(FakeDuel):
            def attach(self):
                self.activations+=1
                self.frames=self.polls=0
                if self.activations%2==0:raise End("not_ready")
                self.reason=next(self.outcomes)
        g=Series(Clock(),"",12)
        results=["ended"]*22+["focus","unlock","manual"]
        g.outcomes=iter(results)
        reason,count,alerts=self.simulate(g)
        self.assertEqual((reason,count),("manual",25))
        self.assertEqual([a[0] for a in alerts].count("start"),1)
        self.assertEqual([a[0] for a in alerts].count("saving"),25)
        self.assertEqual(g.activations,49)
        self.assertEqual(g.held,[])
        self.assertTrue(g.closed)
        files=list(self.temp.glob("*.jsonl.gz"))
        self.assertEqual(len(files),25)
        path=duel_data.export_session(files,self.temp)
        with zipfile.ZipFile(path) as archive:
            self.assertEqual(len(archive.namelist()),25)
            for i,member in enumerate(archive.infolist(),1):
                rows=[json.loads(b) for b in gzip.decompress(archive.read(member)).splitlines()]
                validate(rows)
                start=rows[0]
                code=start["session_code"]
                self.assertEqual(path.name,code+"_player.zip")
                self.assertEqual(member.filename,f"{code}_R{i:04d}_player.jsonl.gz")
                self.assertEqual((start["side"],start["round"]),("player",i))
                self.assertEqual(rows[1]["t_us"],0)
                self.assertEqual(rows[-1]["reason"],results[i-1])
                self.assertEqual(rows[-1]["input_polls"],12)
        with self.assertRaises(FileExistsError):duel_data.export_session(files,self.temp)
    def test_reject_session_mix_or_private_fields(self):
        _,rows=duel()
        first=save_local(rows,self.temp)
        rows[0]["session_code"]="ABC999"
        second=save_local(rows,self.temp)
        for group in ([first,second],[first,first],[]):
            with self.assertRaises(ValueError):duel_data.export_session(group,self.temp)
        rows[2]["personal"]="UNSHAREABLE"
        second.write_bytes(gzip.compress(b"".join(map(encoded,rows))))
        with self.assertRaises(ValueError):duel_data.export_session([second],self.temp)
        self.assertFalse(list(self.temp.glob("*.zip")))
        self.assertFalse(list(self.temp.glob("*.part")))
    def test_pair(self):
        h,p=duel()
        r=compare(h,p)
        self.assertEqual(r["status"],"diagnostic_only")
        self.assertEqual(r["offset_us"],1000)
        self.assertFalse(r["training_approved"])
        h[0]["round"]=2
        with self.assertRaises(ValueError):compare(h,p)
        h[0]["round"]=1;h[0]["session_code"]="AB1234"
        with self.assertRaises(ValueError):compare(h,p)
    def test_weak_or_divergent_pair(self):
        h,p=duel()
        for x in h[100:-1]:x["t_us"]+=2000000
        self.assertIsNone(compare(h,p)["offset_us"])
        h,p=duel()
        h[-1]["released"]=False
        with self.assertRaises(ValueError):compare(h,p)
    def test_export(self):
        _,rows=duel()
        p=save_local(rows,self.temp)
        self.assertTrue(LOCAL.fullmatch(p.name))
        values=read_local(p)
        self.assertEqual(values,rows)
        self.assertEqual(values[1]["distance"],2.5)
        self.assertEqual(values[1]["self"]["rel_z"],0.0)
        self.assertNotIn("position_x",values[1]["self"])
        self.assertNotIn("UNSHAREABLE",json.dumps(rows))
        dest=export_local(p,self.temp)
        self.assertEqual(load(dest),rows)
        data=dest.read_bytes()
        self.assertEqual(data[3:8],bytes(5))
        with self.assertRaises(FileExistsError):export_local(p,self.temp)
        self.assertEqual(data,dest.read_bytes())
        self.assertFalse(list(self.temp.glob("*.part")))
    def test_export_fails_closed(self):
        _,rows=duel()
        p=save_local(rows,self.temp)
        for i,key,v in [(0,"personal","x"),(1,"field","x"),(2,"held",["comment"]),(1,"seq",2),(-1,"terminal_hp",[0,123]),(-1,"frames",7)]:
            bad=copy.deepcopy(rows)
            bad[i][key]=v
            p.write_bytes(gzip.compress(b"".join(map(encoded,bad))))
            with self.assertRaises(ValueError):export_local(p,self.temp)
        self.assertEqual([p],list(self.temp.iterdir()))
    def test_gesture_filter(self):
        # A synthetic Windows adapter, no system input API calls.
        class Target:
            source_slot=1
            def verify(self):pass
        class U:
            def GetAsyncKeyState(self,k):
                return -32768 if k in (0x57,0x44,0x20,0x42,1,2,16) else 0
        game=object.__new__(Game)
        game.target=Target()
        game.foreground=lambda:23
        game.ui=U()
        self.assertEqual(game.actions(),["forward","right","sprint_roll","crouch","light","guard"])
        k=duel_session.duel_keys
        game.layout=k.Layout("player",dict(k.defaults("player"),crouch="X",heavy="Shift+LMB",skill="Shift+RMB"))
        self.assertEqual(game.actions(),["forward","right","sprint_roll","heavy","skill","modifier"])
        game.foreground=lambda:None
        game.ui=None
        with self.assertRaises(End):game.actions()
        self.assertIsNone(game.start_pressed())
        def fail():
            raise DuelTargetError("duel_actor_instance_changed")
        game.foreground=lambda:23
        game.ui=U()
        game.target.verify=fail
        with self.assertRaises(End):game.actions()
    def test_nonfinite_data(self):
        r=Record(TEST_CODE,1)
        states=actors();states[0]["position_z"]=float("nan")
        with self.assertRaises(ValueError):r.frame(0,0,states)
        states=actors()
        states[0]["read_errors"]={"position_x":"unavailable"}
        with self.assertRaises(ValueError):r.frame(0,0,states)
    def test_bound_game_reader(self):
        class Memory:
            def __init__(self):
                self.hp=2100
                self.lock=42
            def configure_policy_signal_slots(self,*s):pass
            configure_roll_iframe_signal_slots=configure_policy_signal_slots
            configure_action_modifier_signal_slots=configure_policy_signal_slots
            def read_slot_lock_target_handle(self,i):return self.lock
            def read_slot_local_id(self,i):return 40+i
            def read_slot_character_pointer(self,i):return 1+i
            def read_slot(self,i):
                slot=actors(2600,self.hp)[int(bool(i))]
                slot.update(slot=i,lock_target_observed=True,locked=True,
                            lock_target_handle=self.lock,local_id=self.read_slot_local_id(i))
                class Item:
                    def to_dict(self):return slot.copy()
                return Item()
        g=object.__new__(Game)
        g.guard=lambda:None
        g.identity=None
        memory=Memory()
        g.target=DuelTarget(memory)
        rec=Record(TEST_CODE,1)
        rec.frame(0,1000,g.observe(True))
        self.assertEqual(g.target.source_slot,2)
        rec.poll(2000,["forward"])
        g._checked(check_only=True)
        # Lifting the modifier first may not create a second attack. Conversely,
        # a fresh segment must not inherit ownership of a held mouse button.
        from types import SimpleNamespace
        keys=duel_session.duel_keys
        g.layout=keys.Layout("player",dict(keys.defaults("player"),crouch="X",heavy="Shift+LMB"))
        held={1,16}
        g.ui=SimpleNamespace(GetAsyncKeyState=lambda key:-32768 if key in held else 0)
        self.assertEqual(g.actions(),["heavy","modifier"])
        held.remove(16)
        self.assertEqual(g.actions(),["heavy"])
        g.reader=memory
        g.menu_pause=False
        g.attach()
        g.observe(True)
        self.assertEqual(g.actions(),["light"])
        memory.hp=0
        with self.assertRaises(End)as event:g.observe(False)
        self.assertEqual(event.exception.reason,"ended")
        self.assertEqual(event.exception.hp,[2600,0])
        rows=validate(rec.finish(4000,"ended",event.exception.hp))
        self.assertNotIn("UNSHAREABLE",json.dumps(rows))
        self.assertNotIn("local_id",json.dumps(rows))
        memory.hp=1000
        g.target=DuelTarget(memory)
        g.observe(True)
        memory.lock=43
        with self.assertRaises(End)as event:g._checked(check_only=True)
        self.assertEqual(event.exception.reason,"unlock")
        self.assertIsNone(g.target.source_slot)
        g.target=DuelTarget(memory)
        with self.assertRaises(End)as event:g.observe(True)
        self.assertEqual(event.exception.reason,"unlock")
    def test_menu_focus_and_no_hidden_inputs(self):
        class UI:
            def __init__(self,pressed):self.pressed=pressed;self.calls=[]
            def GetAsyncKeyState(self,k):
                self.calls.append(k)
                return -32768 if k==self.pressed else 0
        class Target:
            source_slot=2
            def verify(self):pass
        g=object.__new__(Game)
        g.target=Target()
        g.foreground=lambda:1
        for k in (0x1b,0x09,0x12,0x5b,0x5c,0x0d,0x47,0x79):
            g.ui=UI(k)
            with self.assertRaises(End)as end:g.actions()
            self.assertEqual(end.exception.reason,"manual" if k==0x79 else "menu")
            self.assertNotIn(0x57,g.ui.calls)
        for k in (0x76,0x77,0x7a,0x79):
            g.ui=UI(k)
            self.assertEqual(g.start_pressed(),{0x7a:True,0x79:None}.get(k,False))
            if k!=0x79:self.assertEqual(g.actions(),[])
        g.ui=UI(0x57)
        windows=iter([1,1,None])
        g.foreground=lambda:next(windows)
        with self.assertRaises(End)as end:g.actions()
        self.assertEqual(end.exception.reason,"focus")

if __name__=="__main__":unittest.main(verbosity=2)
