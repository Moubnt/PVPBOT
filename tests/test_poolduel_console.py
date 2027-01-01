"""Deterministic offline PoolDuel watch tests. No window, device or game access."""
from io import StringIO
from queue import Queue
import sys
from types import SimpleNamespace

import pytest

from mods.PoolDuel import console, panel


F6, F7, F8, F10 = 0x75, 0x76, 0x77, 0x79
ESC = 0x1B
ATTACK, TURN = 32, 1 << 16


@pytest.mark.parametrize("flags,present,absent", [
    (None, "确认", "已开启"),
    ((True, False), "盈满之壶", "玛莉卡"),
    ((False, True), "玛莉卡", "盈满之壶"),
    ((False, False), "原地复活", "已开启"),
    ((True, True), "已开启", "使用一次"),
])
def test_tip_does_not_tell_user_to_switch_off_enabled_items(flags, present, absent):
    tip = console.player_tip(flags)
    assert present in tip and absent not in tip


def pair(a=900, b=900):
    return [dict(hp=hp, max_hp=1000, local_id=100+i) for i, hp in enumerate((a, b))]


class Room:
    """Model only the public map-reader interface and the hide latch."""
    def __init__(self, sim):
        self.sim = sim
        self.pm = SimpleNamespace(process_id=333)
        self.channel = None
        self.closed = False

    def verify(self):
        if not self.sim.valid:
            raise RuntimeError("房间已变化")

    def capture(self):
        self.verify()
        return pair(*self.sim.hp)

    def idle(self):
        self.verify()

    def markers(self):
        self.verify()
        return {10 + int(self.sim.hidden), 20} if self.sim.complete else {10}

    def send(self, bits, beat, *, show=False):
        self.verify()
        self.channel = 1
        if show:
            self.sim.hidden = False
        elif bits & self.sim.HIDE:
            self.sim.hidden = True
        self.sim.sent.append((self.sim.t, bits, beat, show))

    def close(self):
        self.closed = True


class Driver:
    def __init__(self, sim):
        self.sim = sim
        self.stops = self.calls = 0
        self.done = False
        self.reason = None
        self.detail = ""

    def step(self, slots, now):
        self.calls += 1
        if self.sim.step_hook:
            self.sim.step_hook(self)
        return ATTACK

    def stop(self):
        self.stops += 1
        self.done = True


class Sim:
    """Every sleep and clock read advances time, including retry loops."""
    MENU = ((10, 11),)
    KEYS = ((10, 11), (20, 21))
    HIDE, RESET = 4096, 8192

    def __init__(self, root):
        self.ROOT = root
        self.q = Queue()
        self.keys = set()
        self.agent = object()
        self.t = 0.
        self.focus = self.valid = self.complete = True
        self.hidden = False
        self.hp = (900, 900)
        self.step_hook = None
        self.events, self.drivers, self.rooms, self.sent, self.notes = [], [], [], [], []

    def games(self):
        return [333]

    def LocalDuel(self):
        self.rooms.append(Room(self))
        return self.rooms[-1]

    def factory(self, *, seconds, agent):
        assert seconds > 0 and agent is self.agent
        self.drivers.append(Driver(self))
        return self.drivers[-1]

    def facing_command(self, slots):
        return TURN

    def perf_counter(self):
        self.t += .001
        if self.t > 10:
            pytest.fail("controller missed a scheduled exit")
        while self.events and self.events[0][0] <= self.t:
            _, cmd, update = self.events.pop(0)
            vars(self).update(update)
            if cmd:
                self.q.put(cmd)
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def at(self, t, cmd=None, **update):
        self.events.append((t, cmd, update))

    @property
    def attacks(self):
        return [t for t, bits, _, _ in self.sent if bits & ATTACK]

    def run(self, end=.8):
        self.at(end, "quit")
        self.events.sort(key=lambda row: row[0])
        console.run(self, self.q, self.agent, self.factory)
        assert all(r.closed for r in self.rooms)
        assert all(d.stops == 1 for d in self.drivers)
        if self.sent and self.valid:
            assert self.sent[-1][1:3] == (0, 0)


@pytest.fixture
def sim(monkeypatch, tmp_path):
    game = Sim(tmp_path)
    poll = lambda key: 0x8000 if key in game.keys else 0
    fake = SimpleNamespace(windll=SimpleNamespace(user32=SimpleNamespace(GetAsyncKeyState=poll)))
    monkeypatch.setattr(console, "ctypes", fake)
    monkeypatch.setattr(console, "time", game)
    monkeypatch.setattr(console, "pid", lambda: 333 if game.focus else 999)
    monkeypatch.setattr(console, "note", game.notes.append)
    return game


def test_pipe_recognizes_only_supported_commands_and_quits_on_eof(monkeypatch):
    q = Queue()
    monkeypatch.setattr(console, "sys", SimpleNamespace(stdin=StringIO(
        "toggle\nreset\nfight\nunknown\nstart\nstop\n")))
    console.read_pipe(q)
    assert [q.get_nowait() for _ in range(5)] == ["toggle", "reset", "fight", "stop", "quit"]
    assert q.empty()


@pytest.mark.parametrize("commands,expected", [
    ([], None), (["fight", "stop", "toggle"], "stop"),
    (["quit", "fight", "stop"], "quit"), (["stop", "quit", "fight"], "quit"),
])
def test_command_priority(commands, expected):
    q = Queue()
    for command in commands:
        q.put(command)
    assert console.pending(q) == expected
    assert console.pending(q) is None


def test_idle_attachment_and_ignored_f9_do_not_start_combat(sim):
    sim.at(.12, keys={0x78})
    sim.run()
    assert len(sim.rooms) == 1
    assert not sim.drivers and not sim.sent


def test_f8_edge_pause_and_restart_reuse_frozen_policy_in_fresh_drivers(sim):
    sim.at(.10, keys={F8})
    sim.at(.23, keys=set())
    sim.at(.30, keys={F8})
    sim.at(.42, keys=set())
    sim.at(.55, keys={F8})
    sim.run()
    assert len(sim.drivers) == 2 and all(d.calls > 2 for d in sim.drivers)
    assert sim.attacks[0] < .20 < .6 < sim.attacks[-1]
    assert not any(.34 < t < .55 for t in sim.attacks)
    assert {b for _, b, _, _ in sim.sent if b} == {ATTACK | TURN}
    assert {beat for _, bits, beat, _ in sim.sent if bits} == {0, 1}


def test_f10_cancels_pending_start_and_holding_it_blocks_rearming(sim):
    sim.focus = False
    sim.at(.10, "fight")
    sim.at(.18, keys={F10})
    sim.at(.26, "fight", focus=True, keys={F8, F10})
    sim.at(.37, keys=set())
    sim.at(.54, "fight")
    sim.at(.65, keys={F10})
    sim.run()
    assert len(sim.drivers) == 1 and sim.attacks
    assert all(.54 <= t < .66 for t in sim.attacks)


def test_escape_pauses_and_closing_menu_never_rearms_without_a_new_f8(sim):
    sim.at(.10, "fight")
    sim.at(.20, keys={ESC})
    sim.at(.26, keys=set())
    sim.at(.32, keys={ESC})
    sim.at(.42, keys=set())
    sim.at(.60, keys={F8})
    sim.run()
    assert len(sim.drivers) == 2 and sim.attacks[0] < .20 and sim.attacks[-1] > .60
    assert not any(.21 <= t < .60 for t in sim.attacks)
    assert sum("Esc" in msg for msg in sim.notes) == 1


@pytest.mark.parametrize("refocus", [.2, .4])
def test_escape_cancels_panel_start_before_or_on_refocus(sim, refocus):
    sim.focus = False
    sim.at(.10, "fight")
    sim.at(.20, keys={ESC})
    sim.at(refocus, focus=True)
    sim.at(.30, keys=set())
    sim.run()
    assert not sim.drivers and not sim.attacks
    assert any("Esc" in msg and "取消" in msg for msg in sim.notes)


def test_escape_blocks_simultaneous_f8_and_queued_panel_fight_even_on_release(sim):
    sim.at(.10, keys={ESC, F8})
    sim.at(.19, "fight")
    sim.at(.27, keys={F8})
    sim.at(.43, keys=set())
    sim.run()
    assert not sim.drivers and not sim.attacks


def test_escape_alone_never_issues_any_action_or_translates_to_fight(sim):
    sim.at(.10, keys={ESC})
    sim.at(.30, keys=set())
    sim.run()
    assert not sim.drivers and not sim.sent


@pytest.mark.parametrize("command", ["fight", "quit"])
def test_escape_while_deciding_cancels_competing_fight_and_preserves_quit(sim, command):
    def interrupt(driver):
        sim.keys.add(ESC)
        sim.q.put(command)
        sim.step_hook = None
    sim.step_hook = interrupt
    sim.at(.10, "fight")
    sim.at(.20, keys=set())
    sim.run()
    assert len(sim.drivers) == 1 and not sim.attacks
    assert (sim.t < .2) == (command == "quit")


def test_f10_still_has_priority_over_escape_and_f8(sim):
    sim.at(.1, "fight")
    sim.at(.21, keys={ESC, F8, F10})
    sim.at(.32, keys=set())
    sim.run()
    assert len(sim.drivers) == 1 and max(sim.attacks) < .22
    assert any("已停止" in msg for msg in sim.notes)


def test_focus_loss_latches_until_explicit_restart(sim):
    sim.at(.10, "fight")
    sim.at(.20, focus=False)
    sim.at(.25, keys={F8})
    sim.at(.35, focus=True)
    sim.at(.43, keys=set())
    sim.at(.60, "fight")
    sim.run()
    assert len(sim.drivers) == 2 and sim.attacks
    assert not any(.21 <= t < .60 for t in sim.attacks)


@pytest.mark.parametrize("back,expected", [(.35, True), (6.4, False)])
def test_panel_fight_waits_for_game_focus_then_expires(sim, back, expected):
    sim.focus = False
    sim.at(.10, "fight")
    sim.at(back, focus=True)
    sim.run(back + .3)
    assert bool(sim.attacks) == expected
    assert all(t >= back for t in sim.attacks)


@pytest.mark.parametrize("event", ["F10", "focus", "stop", "quit"])
def test_stop_while_deciding_suppresses_the_pending_attack(sim, event):
    def interrupt(driver):
        if event == "F10":
            sim.keys.add(F10)
        elif event == "focus":
            sim.focus = False
        else:
            sim.q.put(event)
    sim.step_hook = interrupt
    sim.at(.1, "fight")
    sim.run()
    assert len(sim.drivers) == 1 and not sim.attacks


def test_hide_blocks_reset_and_fight_until_explicit_show(sim):
    sim.at(.10, keys={F6})
    sim.at(.25, keys=set())
    sim.at(.31, "reset")
    sim.at(.42, "fight")
    sim.at(.52, "toggle")
    sim.at(.70, keys={F7})
    sim.at(.85, keys=set())
    sim.at(.94, "fight")
    sim.run(1.1)
    assert not sim.hidden and len(sim.drivers) == 1 and sim.attacks[0] >= .94
    assert [bits for _, bits, _, _ in sim.sent if bits in (sim.HIDE, sim.RESET)] == [sim.HIDE, sim.RESET]
    assert sum(show for _, _, _, show in sim.sent) == 1


@pytest.mark.parametrize("command,bit", [("toggle", Sim.HIDE), ("reset", Sim.RESET)])
def test_panel_command_arriving_on_focus_loss_is_not_lost(sim, command, bit):
    sim.at(.10, "fight")
    sim.at(.26, command, focus=False)
    sim.at(.60, focus=True)
    sim.run()
    assert sim.attacks and max(sim.attacks) < .27
    assert any(bits == bit for _, bits, _, _ in sim.sent)


@pytest.mark.parametrize("reason", ["timeout", "complete", "lost", "agent_dead", "fault"])
def test_driver_stop_never_sends_last_request_or_restarts_automatically(sim, reason):
    def completed(driver):
        if driver.calls == 3:
            driver.reason = reason
            driver.done = True
    sim.step_hook = completed
    sim.at(.1, "fight")
    sim.run()
    assert len(sim.drivers) == 1 and len(sim.attacks) == 2


def test_attach_rejects_missing_markers_and_disconnect_requires_fresh_start(sim):
    sim.complete = False
    sim.at(.1, "fight")
    sim.at(.4, complete=True)
    sim.at(1.35, "fight")
    sim.at(1.55, valid=False)
    sim.at(1.72, valid=True)
    sim.at(2.95, "fight")
    sim.run(3.1)
    assert len(sim.rooms) >= 3 and len(sim.drivers) == 2
    assert sim.attacks[0] >= 1.35 and sim.attacks[-1] > 2.95
    assert not any(1.57 <= t < 2.95 for t in sim.attacks)
    # Exercise the controller's actual messages through the panel gate.
    transitions = ["loading"]
    for message in sim.notes:
        new = panel.control_state(transitions[-1], message)
        if new != transitions[-1]:
            transitions.append(new)
    assert transitions == ["loading", "waiting", "watch", "waiting", "watch"]


def test_panel_waits_for_map_and_preserves_f10_restart():
    state = panel.control_state("loading", "正在载入冻结的 V2223，等待大书库测试角色。")
    assert state == "loading"
    assert panel.control_state(state, "请先启动本机隔离版。") == "waiting"
    state = panel.control_state(state, "大书库已就绪。F8 开战，F10 停止。")
    assert state == "watch"
    assert panel.control_state(state, "已停止，F8 可重新开始。") == "watch"
    assert panel.control_state(state, "已停控。") == "waiting"
    assert panel.control_state(state, "正在等待重新进入大书库。") == "waiting"


def test_recovery_recognizes_death_on_first_frame_but_not_a_normal_heal():
    assert not console.recovery(None, pair())
    assert not console.recovery(pair(200), pair(500))
    assert console.recovery(pair(200), pair(1000))
    assert console.recovery(None, pair(900, 1))
    for field in ("animation_internal_id", "animation_a", "animation_b"):
        now = pair()
        now[0][field] = 60502
        assert console.recovery(None, now)


def test_death_does_not_resume_when_hp_returns(sim):
    sim.at(.10, "fight")
    sim.at(.21, hp=(1000, 1))
    sim.at(.36, hp=(1000, 1000))
    sim.run()
    assert len(sim.drivers) == 1 and sim.attacks and sim.attacks[-1] < .22


@pytest.mark.parametrize("flag", ["STOP", "PAUSE"])
def test_project_stop_arriving_during_decision_is_honored_before_send(sim, flag):
    def mark(driver):
        path = sim.ROOT / "runs" / flag  # pytest's private temp directory
        path.parent.mkdir()
        path.touch()
    sim.step_hook = mark
    sim.at(.1, "fight")
    sim.run()
    assert not sim.attacks and sim.t < .5


@pytest.mark.parametrize("load_error", [False, True])
def test_watch_releases_control_on_queued_quit_or_load_failure(sim, monkeypatch, load_error):
    from pvpbot2 import duel_assist

    events = []
    sim.WindowsControlMutex = lambda: SimpleNamespace(
        acquire=lambda: events.append("acquire"), close=lambda: events.append("release"))
    monkeypatch.setitem(sys.modules, "driver", SimpleNamespace(LocalDriver=sim.factory))
    monkeypatch.setattr(console, "sys", SimpleNamespace(stdin=StringIO("quit\n")))

    def immediate_reader(*, target, args, daemon):
        return SimpleNamespace(start=lambda: target(*args))

    def load():
        if load_error:
            raise RuntimeError("offline load failure")
        return sim.agent

    monkeypatch.setattr(console, "threading", SimpleNamespace(Thread=immediate_reader))
    monkeypatch.setattr(duel_assist, "load_agent", load)
    if load_error:
        with pytest.raises(RuntimeError, match="offline load failure"):
            console.watch(sim)
    else:
        console.watch(sim)
    assert events == ["acquire", "release"]
    assert not sim.rooms and not sim.sent
