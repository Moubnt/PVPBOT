"""Foreground-only, opt-in sessions of isolated duel segments. Never sends actions."""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
from contextlib import contextmanager
import threading
import time
import uuid
from pathlib import Path

if Path(__file__).resolve().parent.name=="app":
    import duel_keys
else:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"phase3_runner"))
    import duel_keys

from duel_data import (ACTIONS, LOCAL, MAX_GAP, MAX_SECONDS, Record, SizeLimit,
                       folder_ok, save_local, summary)

assert tuple(duel_keys.LABELS) + ("modifier",) == ACTIONS

class End(Exception):
    def __init__(self,reason,hp=None):
        self.reason=reason
        self.hp=hp

def game_pid():
    """Standby uses only the process list. Never read game state before F11."""
    import pymem.process
    # Consume the full iterator to close its snapshot and collapse repeated PIDs.
    matches={int(p.th32ProcessID) for p in pymem.process.list_processes()
             if p.szExeFile.lower()==b"eldenring.exe" and p.cntThreads>0}
    if len(matches)!=1 or 0 in matches:raise End("game")
    return matches.pop()

class Game:
    """Standby reads only the private game identity and its two foreground hotkeys."""
    layout=duel_keys.Layout("player")

    def __init__(self,layout=None):
        if layout is not None:self.layout=layout
        self.pid=game_pid()
        self.reader=self.target=self.window=None
        self.identity=None
        self.menu_pause=False
        self.ui=C.WinDLL("user32",use_last_error=True)
        self.ui.GetForegroundWindow.restype=W.HWND
        self.ui.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
        self.ui.GetWindowThreadProcessId.restype=W.DWORD
        self.ui.GetAsyncKeyState.argtypes=[C.c_int]
        self.ui.GetAsyncKeyState.restype=C.c_short

    def foreground(self):
        window=self.ui.GetForegroundWindow()
        if not window or self.window is not None and window!=self.window:return None
        p=W.DWORD(0)
        self.ui.GetWindowThreadProcessId(window,C.byref(p))
        return window if p.value==self.pid else None

    def start_pressed(self):
        if not self.foreground():return None
        if self.ui.GetAsyncKeyState(self.layout.stop)&0x8000:return None
        return bool(self.ui.GetAsyncKeyState(self.layout.start)&0x8000)

    def stop_pressed(self):
        return bool(self.foreground() and self.ui.GetAsyncKeyState(self.layout.stop)&0x8000)

    def guard(self):
        if not self.foreground():
            self.menu_pause=False
            raise End("focus")
        state=self.ui.GetAsyncKeyState
        if state(self.layout.stop)&0x8000:raise End("manual")
        # Stop on common menu, text-input and overlay shortcuts. Never store these.
        if any(state(k)&0x8000 for k in self.layout.menu) or (state(0x12)&0x8000 and state(0x09)&0x8000):
            self.menu_pause=True
            raise End("menu")

    def attach(self):
        from pvpbot.memory.elden_ring import EldenRingMemoryReader
        from pvpbot2.duel_target import DuelTarget
        self.guard()
        if self.reader is None:
            self.window=self.foreground()
            if not self.window:raise End("focus")
            if game_pid()!=self.pid:raise End("game")
            self.reader=EldenRingMemoryReader(trusted_initial_full_slots=())
            if self.reader.pm.process_id!=self.pid:raise End("game")
        if self.menu_pause:
            # Releasing a menu key alone does not prove the menu has closed.
            if self.identity and self.reader.read_slot_lock_target_handle(0)==self.identity[1][0]:
                raise End("menu")
            self.menu_pause=False
        self.guard()
        self.target=DuelTarget(self.reader)
        self._input_owners={}

    def _checked(self,first=False,check_only=False):
        from pvpbot2.duel_target import DuelTargetError
        self.guard()
        source=self.target.source_slot
        try:
            if check_only:
                self.target.verify()
                pair=None
            else:
                pair=self.target.bind() if first else self.target.read()
        except DuelTargetError as exc:
            if first:raise End("not_ready") from None
            if str(exc) in ("duel_not_locked","duel_lock_unknown_or_changed","duel_actor_invalid_or_dead"):
                interrupted=[]
                def live():
                    try:self.guard()
                    except End as error:
                        interrupted.append(error)
                        return False
                    return True
                hp=self.target.terminal_hp(source,available=live)
                if interrupted:raise interrupted[0]
                if hp is not None:raise End("ended",list(hp)) from None
                raise End("unlock") from None
            if str(exc) in ("duel_lock_changed","duel_target_missing","duel_actor_instance_changed",
                            "duel_actor_name_changed","duel_actor_identity_unknown_or_changed",
                            "duel_pair_changed_during_read","duel_lock_changed_during_read",
                            "duel_target_read_failed"):
                raise End("unlock") from None
            raise End("error") from None
        self.guard()
        if first:
            # Compare identities in RAM only. A new lock after respawn must still
            # refer to these players before any fixed combat control is sampled.
            identity=tuple((row["local_id"],row["name"]) for row in pair)
            if self.identity is None:self.identity=identity
            elif self.identity!=identity:raise End("unlock")
        return pair

    def observe(self,first):
        return self._checked(first=first)

    def actions(self):
        # Configured combat controls only, limited to an already bound and locked live pair.
        if self.target is None or self.target.source_slot is None:raise End("not_ready")
        self._checked(check_only=True)
        if getattr(self,"_input_layout",None) is not self.layout:
            self._input_layout=self.layout
            self._input_owners={}
        intents=self.layout.actions(self.ui.GetAsyncKeyState,self._input_owners)
        self.guard()
        return intents

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader=self.target=None

def micros():
    return time.perf_counter_ns()//1000

@contextmanager
def stop_listener(game,stop):
    """A foreground F10 remains effective during a file flush or lock pause."""
    done=threading.Event()
    def listen():
        try:
            while not done.is_set():
                if game.stop_pressed():
                    stop.set()
                    return
                done.wait(.01)
        except Exception:
            stop.set()
    thread=threading.Thread(target=listen,name="player_stop",daemon=False)
    thread.start()
    try:yield
    finally:
        done.set()
        thread.join()

def segment(game,record,stop,notify,clock=micros):
    game.attach()
    origin=next_view=next_poll=last_poll=clock()
    last_ui=-150_000
    while True:
        now=clock()
        if stop.is_set():raise End("manual")
        if now-origin>=MAX_SECONDS*1_000_000:raise End("timeout")
        due=min(next_poll,next_view)
        if now<due:
            stop.wait((due-now)/1_000_000)
            continue
        if now-last_poll>MAX_GAP:raise End("gap")
        game.guard()
        if now>=next_view:
            # The first sample is the segment origin. The loop can start
            # several microseconds after the initial scheduler clock read.
            if not record.frames:
                origin=next_view=next_poll=last_poll=now
            slots=game.observe(not record.frames)
            done=clock()
            if done-last_poll>MAX_GAP:raise End("gap")
            record.frame(now-origin,done-now,slots)
            next_view=max(next_view+33_333,done+1)
        if stop.is_set():raise End("manual")
        if clock()<next_poll:continue
        intents=game.actions()
        done=clock()
        if stop.is_set():raise End("manual")
        if done-last_poll>MAX_GAP:raise End("gap")
        record.poll(done-origin,intents)
        last_poll=done
        next_poll=next_poll+8000 if next_poll+8000>done else done+8000
        if done-origin-last_ui>=150_000:
            notify("live",(record.rows[0]["round"],(done-origin)//1_000_000))
            last_ui=done-origin

def new_code(directory):
    folder_ok(directory)
    used=set()
    for path in directory.iterdir():
        if LOCAL.fullmatch(path.name):
            try:used.add(summary(path)["session_code"])
            except (OSError,ValueError,EOFError,KeyError,TypeError):pass
    while True:
        code=uuid.uuid4().hex[:12].upper()
        if code not in used:return code

def record_session(directory,game,stop,notify,clock=micros):
    """An explicit F11 covers one session. Close each uninterrupted span separately."""
    try:code=new_code(directory)
    except (OSError,ValueError):return "storage",0
    notify("start",code)
    saved=0
    paused=None
    while not stop.is_set():
        record=Record(code,saved+1)
        hp=None
        try:segment(game,record,stop,notify,clock)
        except End as event:reason,hp=event.reason,event.hp
        except SizeLimit:reason="limit"
        except Exception:reason="error"
        if record.intents:
            notify("saving",saved+1)
            try:
                rows=record.finish(max(record.last,record.prev_poll),reason,hp)
                save_local(rows,directory)
                del rows
            except Exception:return "storage",saved
            saved+=1
            paused=None
        if stop.is_set() or reason=="manual":return "manual",saved
        if reason not in ("ended","focus","menu","unlock","not_ready","gap","timeout","limit"):
            return reason,saved
        if saved==9999:return "limit",saved
        # An F11 in the foreground starts the session even before the first lock.
        # A failed bind leaves no samples or empty files and consumes no segment ID.
        if reason!=paused:
            notify("pause",(reason,saved))
            paused=reason
        # No retained combat state or key polling between segments. A fresh
        # guarded bind is required even when the same target is already locked.
        stop.wait(.08)
    return "manual",saved

def capture(directory,stop,notify,*,factory=Game,clock=micros):
    """Wait for one F11 edge inside the verified game. F10 ends that session."""
    ready=None
    while not stop.is_set():
        try:game=factory()
        except Exception:
            if ready is not False:notify("waiting",0)
            ready=False
            stop.wait(1)
            continue
        try:
            if not ready:notify("armed",0)
            ready=True
            prev=None
            last_seen=clock()
            while not stop.is_set():
                down=game.start_pressed()
                if down and prev is False:
                    if stop.is_set():break
                    with stop_listener(game,stop):
                        return record_session(directory,game,stop,notify,clock)
                prev=down
                if down is not None:last_seen=clock()
                elif clock()-last_seen>5_000_000:break  # e.g. game relaunched
                stop.wait(.015)
        finally:
            game.close()
    return "cancel",0
