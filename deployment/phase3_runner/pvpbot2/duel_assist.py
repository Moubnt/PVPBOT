"""Frozen one-shot, local, manually armed duels in the private practice pool."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import gc
import sys
import ctypes
import hashlib
import io
import json
from pathlib import Path
import secrets
import time
import uuid

from .duel_target import DuelTarget, DuelTargetError
from .duel_recording import LocalRecording
from .input_runtime import ControlBusyError, InputRuntime, WindowsControlMutex
from runner_keys import MappedBackend
from duel_keys import Layout

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/duel"
from portable_binding import VERSIONS, load_actor, outcome
session_config = None
PERIOD = 1 / 30
DEFAULT_KEYS = Layout("runner")

def keys_for_session():
    return getattr(session_config, "layout", DEFAULT_KEYS)


class Stopped(RuntimeError):
    pass


class ReleaseFailure(RuntimeError):
    """Do not allow another session after uncertain key release."""


def load_agent():
    return load_actor(session_config.version)


def foreground(pid):
    import win32gui
    import win32process
    hwnd = win32gui.GetForegroundWindow()
    return bool(hwnd and win32process.GetWindowThreadProcessId(hwnd)[1] == pid)


def down(vk):
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class StopGuard:
    """Latch the first stop, even if focus returns before the next sample."""
    def __init__(self, pid, quit_event):
        self.pid, self.quit_event = pid, quit_event
        self.reason = None
        self.layout = keys_for_session()

    def lease(self):
        try:
            if not self.reason:
                if self.quit_event.is_set():
                    self.reason = "关闭面板"
                elif down(self.layout.stop):
                    self.reason = "手动停止"
                elif down(0x1B) or down(self.layout.map):
                    self.reason = "打开菜单或地图"
                elif not foreground(self.pid):
                    self.reason = "游戏失去前台"
        except Exception:
            self.reason = "无法确认游戏窗口"
        return not self.reason, self.reason or "ok", None

    def check(self):
        if not self.lease()[0]:
            raise Stopped(self.reason)
        if (ROOT / "runs/STOP").exists() or (ROOT / "runs/PAUSE").exists():
            self.reason = "项目已停止或暂停"
            raise Stopped(self.reason)


class GuardedKeys(MappedBackend):
    target = None

    def check_live(self):
        if not self.guard.lease()[0]:
            raise Stopped(self.guard.reason)
        if self.target is not None:
            self.target.verify()
            if not self.guard.lease()[0]:
                raise Stopped(self.guard.reason)

    def press(self, key):
        self.check_live()
        super().press(key)


def live_runtime(adapter, guard, target):
    keys = GuardedKeys.from_toml(ROOT / "configs/actions/base_actions.toml")
    keys.configure(guard.layout)
    keys.guard = guard
    keys.target = target
    return InputRuntime(keys, full_tactics=True, retap_gap_s=.020,
                        resource_tactics=bool(adapter.backend.full_tactic_manager.resource_tactics),
                        lease_status=guard.lease)


def attach(pid):
    from pvpbot.memory.elden_ring import EldenRingMemoryReader
    reader = EldenRingMemoryReader(trusted_initial_full_slots=())
    if reader.pm.process_id != pid:
        reader.close()
        raise Stopped("游戏进程已变化")
    return reader


def current_game_pid():
    """Foreground precondition for the paired test harness."""
    import win32gui
    import win32process
    import psutil
    hwnd = win32gui.GetForegroundWindow()
    if hwnd:
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        if psutil.Process(pid).name().casefold() == "eldenring.exe":
            return pid
    raise Stopped("请切回游戏，锁定玩家后按 F11")


def check_spacing(adapter, slots, end, seq, stats):
    """Only bridge isolated scheduler jitter using a fresh, history-free pair.

    This runs solely in the one-shot player, with no training transitions.
    Identity, monotonic raw stamps and both actors' health are checked again.
    Never replay a skipped decision or carry velocity across a missing frame.
    """
    prev = getattr(adapter, "current", None)
    if prev is None:
        return
    gap = end - prev.sampled_at
    stats["max_interval_ms"] = max(stats.get("max_interval_ms", 0), round(gap * 1000, 3))
    if gap <= 0 or gap > .075:
        raise Stopped("观察时间不连续")
    observer = adapter.backend.observer
    if gap <= observer.config.max_gap_s:
        return
    if (seq - stats.get("last_jitter_frame", -30) < 30
            or tuple(s["local_id"] for s in slots) != adapter.identities
            or not all(s.get("valid") and s["hp"] > 0 and
                       prev.sampled_at < s["sample_started"] <= s["sample_ended"] <= end
                       for s in slots)):
        raise Stopped("观察连续迟到或数据不完整")
    observer.reset("standalone_duel_fresh_pair_after_jitter")
    stats["last_jitter_frame"] = seq
    stats["history_restarts"] = stats.get("history_restarts", 0) + 1


def wait_for_decision(deadline, previous, runtime, target, guard, stats, execution,
                      *, clock=time.perf_counter, sleeper=time.sleep):
    """Supply pending Light execution with fresh observations between policy ticks.

    Same 5 ms checks and read reserve as the original control sampler. A probe
    never advances policy history, consumes results, or samples an action.
    """
    next_check = clock() + .005
    while True:
        now = clock()
        if now >= deadline:
            return
        if now < next_check:
            sleeper(min(.005, next_check - now, deadline - now))
            continue
        guard.check()
        next_check = now + .005
        execution["checks"] += 1
        pending = runtime.try_execution_pending()
        if pending is None:
            execution["busy"] += 1
        if not pending:
            continue
        if deadline - clock() <= execution["read_budget"] + .001:
            execution["deadline_skips"] += 1
            while True:
                remaining = deadline - clock()
                if remaining <= 0:
                    return
                sleeper(min(.005, remaining))
                guard.check()
        began = clock()
        slots = target.read()
        ended = clock()
        state = runtime.combat_input_snapshot()
        guard.check()
        if clock() - previous > .075:
            raise Stopped("执行观察已过期，已停止")
        if not state["enabled"] or state["fault_reason"]:
            raise Stopped(state["fault_reason"] or "控制权已释放")
        state.update(control_owner="policy", maintenance_held=[])
        row = dict(sequence=stats["frames"] - 1, execution_sequence=execution["reads"],
                   execution_only=True, trainable=False, monotonic=began,
                   read_ended=ended, slots=slots, input=state, mode="combat",
                   external_gap=False, primary_deadline=deadline)
        execution["reads"] += 1
        if not state.get("dispatch_in_flight"):
            runtime.observe_guard_reset_source(row, control_available=True, consume_result=False)
            runtime.observe_stop_light_observation(row, control_available=True)
            execution["delivered"] += 1
        completed = clock()
        execution["read_budget"] = max(execution["read_budget"], (completed - began) * 1.25)
        if completed > deadline:
            execution["overruns"] += 1


class Timing:
    """Measure real wall time. Never change sampling, action masks or scheduling."""
    def __init__(self, report):
        from collections import deque
        self.window=deque(maxlen=30)
        self.report=report
        self.count=self.slow=self.late=0
        self.peak=0.
        self.warning=False

    def measure(self, model, elapsed, interval):
        self.count+=1
        self.slow+=int(model>PERIOD)
        late=elapsed>PERIOD or (interval or 0)>.040
        self.late+=int(late)
        self.peak=max(model,self.peak)
        self.window.append((model,late))
        if self.count%15 and model<.075 and elapsed<.075:return
        slow=sum(x>PERIOD for x,_ in self.window)>=3 or model>=.075
        lag=sum(y for _,y in self.window)>=3 or elapsed>=.075
        self.warning|=slow or lag
        label="CPU 推理超时，出招可能延迟" if slow else "对战循环延迟，请检查系统负载" if lag else "CPU 决策"
        times=sorted(x for x,_ in self.window)
        self.report("performance",(slow or lag,f"{label} · P90 {times[(9*len(times)-1)//10]*1000:.1f} / 33.3 ms"))

    def summary(self):
        return dict(samples=self.count,slow_decisions=self.slow,late_ticks=self.late,
                    peak_decision_ms=round(self.peak*1000,3),warned=self.warning)


def sample(adapter, runtime, target, seq, previous, deadline, guard, stats, recorder=None, timing=None):
    from .frozen_model_opponent import LifecycleObservation
    begin = time.perf_counter()
    slots = target.read()
    end = time.perf_counter()
    wall = time.time()
    state = runtime.combat_input_snapshot()
    guard.check()
    interval = None if previous is None else begin - previous
    if time.perf_counter() - begin > .075 or (interval is not None and interval > .100):
        raise Stopped("读取中断，已停止")
    if not state["enabled"] or state["fault_reason"]:
        raise Stopped(state["fault_reason"] or "控制权已释放")
    check_spacing(adapter, slots, end, seq, stats)
    if "execution_probes" in stats:
        probe = stats["execution_probes"]
        probe["read_budget"] = max(.002, probe["read_budget"] * .75, (end - begin) * 1.25)
    state.update(control_owner="policy", maintenance_held=[])
    hp = [s["hp"] for s in slots]
    stats.setdefault("initial_hp", hp)
    stats["last_hp"] = hp
    stats["slot"] = target.source_slot
    stats["frames"] = seq + 1
    row = dict(sequence=seq, monotonic=begin, read_ended=end, wall_time=wall,
               slots=slots, input=state, mode="opponent", external_gap=False,
               interval_s=interval, deadline_lateness_s=max(0., begin-deadline),
               missed_slots=0 if interval is None else max(0, round(interval/PERIOD)-1))
    import torch
    intent = {}
    compute_time = None
    submitted_at = None
    source = stats["slot"]
    try:
        # The shared backend consumes each primary sample once, after hurt
        # arbitration. Only between-tick reads go to the execution hooks directly.
        compute_start=time.perf_counter()
        adapter.observe(row, round_id=adapter.round_id, lifecycle=LifecycleObservation(end))
        with torch.inference_mode():
            intent = adapter.prepare(now=time.perf_counter(), deterministic=False, blocked=False)
        compute_time=time.perf_counter()-compute_start
        if intent.get("release_required"):
            raise Stopped("模型请求释放输入")
        if intent.get("request"):
            target.verify()
            guard.check()
            if time.perf_counter() - begin > .075:
                raise Stopped("动作已过期，已丢弃")
            adapter.submit()
            submitted_at = time.perf_counter()
            stats["submissions"] += 1
    finally:
        if timing and compute_time is not None:
            timing.measure(compute_time,time.perf_counter()-begin,interval)
        # Focus or lock can disappear after a valid read. Preserve the last
        # observation; a null submit_t never claims the decision was executed.
        if recorder is not None:
            recorder.frame(row, intent.get("decision"), submitted_at, source,
                           stats.get("last_jitter_frame") == seq)
    return begin



def collect(runtime, stats, recorder=None):
    for item in runtime.drain_audit():
        if recorder is not None and item["event"] == "key_event":
            recorder.key(item)
        if item["event"] == "key_event" and item["operation"] == "press":
            stats["presses"][item["key"]] += 1
        event = item["event"]
        if event.startswith(("stop_light_", "guard_reset_light_", "run_return_light_")):
            events = stats.setdefault("execution_counts", {})
            events[event] = events.get(event, 0) + 1
            if event=="stop_light_commitment_released":
                reasons=stats.setdefault("stop_light_results",{})
                name=str(item.get("reason","unknown"))
                reasons[name]=reasons.get(name,0)+1
            if event.endswith(("_cancelled", "_rejected")):
                reasons = stats.setdefault("execution_reasons", {})
                name = str(item.get("reason", "unknown"))
                reasons[name] = reasons.get(name, 0) + 1
        if item["event"] == "input_stopped":
            stats["release_errors"] = item["errors"]


@contextmanager
def _frozen_duel_timing():
    """Match the measured training process only for this duel, including on errors."""
    original, automatic = sys.getswitchinterval(), gc.isenabled()
    try:
        sys.setswitchinterval(.001)
        if automatic:
            gc.disable()
        yield
    finally:
        sys.setswitchinterval(original)
        if automatic:
            gc.enable()


@_frozen_duel_timing()
def run_duel(agent, target, guard, report, *, check=None, fight=None, runtime=None,
             out=OUTPUT, seed=None, process_started=None, record=False, record_report=None):
    """Bind once. Enter control only after both lock and environment are verified."""
    session = uuid.uuid4().hex
    stats = dict(version=agent.version, manifest=VERSIONS[agent.version], session=session, started=time.time(),
                 submissions=0, presses=Counter(), frames=0, armed=False, stopped="error")
    timing=Timing(report)
    started = False
    recorder = None
    try:
        guard.check()
        slots = target.bind()
        if process_started is not None:
            import psutil
            if psutil.Process(guard.pid).create_time()!=process_started:
                raise Stopped("游戏进程已变化")
        elif runtime is None:
            raise Stopped("游戏进程已变化")
        guard.check()
        target.verify()
        if runtime is None:
            runtime = live_runtime(agent, guard, target)
        agent.bind(runtime, lambda record: None)
        agent.reset(session, seed=secrets.randbits(31) if seed is None else seed,
                    identities=tuple(s["local_id"] for s in slots), equipment=None)
        target.read()
        guard.check()
        if session_config.next > 9999:
            raise Stopped("请重新载入模型以开始新会话")
        runtime.observe_mouse_dispatch = True
        runtime.start()
        started = stats["armed"] = True
        runtime.resume_policy()
        stats.update(session_config.allocate())
        if record and out is not None:
            try:
                recorder = LocalRecording(out / "模型对战数据", stats, record_report)
            except Exception:
                stats["recording"] = {"status": "unavailable"}
                if record_report:
                    record_report("记录未保存 · 无法启动写入")
        if fight:
            fight()
        deadline = time.perf_counter()
        previous = None
        execution = dict(read_budget=.002, checks=0, reads=0, delivered=0,
                         busy=0, deadline_skips=0, overruns=0)
        stats["execution_probes"] = execution
        while True:
            guard.check()
            if previous is not None:
                wait_for_decision(deadline, previous, runtime, target, guard, stats, execution)
                guard.check()
            if check and check():
                raise Stopped("实测结束")
            runtime.heartbeat()
            seq = stats["frames"]
            previous = sample(agent, runtime, target, seq, previous, deadline, guard, stats, recorder, timing)
            collect(runtime, stats, recorder)
            if seq % 10 == 0:
                own, other = stats["last_hp"]
                report("active", f"正在接管　我方 {own} HP　对方 {other} HP\n按 F10 立即交还控制。")
            deadline = max(deadline + PERIOD, previous + .5 * PERIOD)
    except (Stopped, DuelTargetError) as exc:
        stats["stopped"] = guard.reason or str(exc)
    except BaseException as exc:
        stats["stopped"] = guard.reason or f"{type(exc).__name__} {str(exc)[:170]}"
        if not guard.reason:
            raise
    finally:
        if started:
            try:
                runtime.close(stats["stopped"])
            except Exception as exc:
                if recorder is not None:
                    recorder.finish(stats)
                raise ReleaseFailure("停止执行器失败，请检查按键状态并关闭面板") from exc
            collect(runtime, stats, recorder)
            s = runtime.snapshot()
            stats["released"] = not any((s["enabled"], s["held"], s["pending"], s["held_tactics"],
                                         stats.get("release_errors", True)))
        stats["ended"] = time.time()
        stats["performance"]=timing.summary()
        if stats["stopped"] in ("读取中断，已停止","动作已过期，已丢弃","观察时间不连续","观察连续迟到或数据不完整"):
            report("performance",(True,"出招时序异常，已停控。请检查系统负载和游戏状态。"))
        elif timing.warning:
            report("performance",(True,f"上次对战出现延迟 · CPU 峰值 {timing.peak*1000:.1f} ms"))
        if started:
            terminal_hp = None
            if (stats.get("released") and stats.get("slot") and
                    stats["stopped"] in ("duel_not_locked", "duel_actor_invalid_or_dead")
                    and hasattr(target, "terminal_hp")):
                terminal_hp = target.terminal_hp(stats["slot"], available=lambda: guard.lease()[0])
            stats.update(terminal_hp=terminal_hp, outcome=outcome(terminal_hp))
            if recorder is not None:
                stats["recording"] = recorder.finish(stats, terminal_hp)
        try:
            if out is not None:
                out.mkdir(parents=True, exist_ok=True)
                (out / f"duel_{session}.json").write_text(
                    json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
        except OSError:
            stats["summary_failed"] = True
        finally:
            if started and not stats["released"]:
                raise ReleaseFailure("未能确认全部松键，请检查设备并关闭面板")
    return stats


def user_reason(reason):
    if reason == "手动停止":return "F10 手动停止"
    if reason == "duel_actor_invalid_or_dead":
        return "角色已倒下或状态不可读"
    if reason.startswith("duel_"):
        return "未锁定有效玩家，或锁定的对象已变化"
    return reason


def panel_loop(quit_event, report, *, record_enabled=None, record_report=None):
    # Do not let two idle launchers race the same F11 edge. InputRuntime
    # separately owns the shared game mutex only while actually controlling.
    gate = WindowsControlMutex(r"Global\PVPBOT2_DUEL_PANEL_V2223")
    try:
        gate.acquire()
    except ControlBusyError:
        report("error", "已有一个陪练面板在运行，请使用原窗口。")
        return
    try:
        _panel_loop(quit_event, report, record_enabled=record_enabled, record_report=record_report)
    finally:
        gate.close()


def _panel_loop(quit_event, report, *, record_enabled=None, record_report=None):
    import psutil
    report("loading", f"正在验证并加载本机 V{session_config.version} 冻结模型。")
    agent = load_agent()
    from probe_policy import benchmark
    ms=benchmark.median_ms
    label="CPU 推理较慢，出招可能延迟" if ms>=PERIOD*1000 else "CPU 推理自检"
    report("performance",(ms>=PERIOD*1000,f"{label} · {ms:.1f} / 33.3 ms"))
    frames = agent.backend.frames
    report("frames", f"帧表 {frames.version}   ·   已载入   ·   {len(frames.raw_entries):,} 条动画")
    # Warm the read-only handle before accepting F11. A hotkey held during
    # launch, startup verification or game restart must never arm a session.
    layout = keys_for_session()
    held = down(layout.start)
    process = reader = None
    report("loading", "模型已加载，等待游戏。")
    try:
        while not quit_event.wait(.012):
            if reader is None:
                try:
                    games = [p for p in psutil.process_iter(["name", "num_threads"])
                             if (p.info["name"] or "").casefold() == "eldenring.exe"
                             and (p.info["num_threads"] or 0) > 0]
                    if len(games) != 1:
                        report("loading", "请只打开一个游戏窗口。")
                        quit_event.wait(.75)
                        continue
                    process = games[0]
                    pid = process.pid
                    process_started = process.create_time()
                    reader = attach(pid)
                except Exception as exc:
                    report("loading", "无法读取游戏，正在重试。请检查游戏是否启动及操作权限。")
                    quit_event.wait(3)
                    continue
                held = down(layout.start)
                next_poll = time.monotonic() + 1
                report("ready", "锁定对方玩家后，在游戏窗口内按 F11。")
            if time.monotonic() >= next_poll:
                next_poll = time.monotonic() + 1
                if not process.is_running():
                    reader.close()
                    reader = None
                    report("loading", "游戏已退出，正在等待重新启动。")
                    continue
            key = down(layout.start)
            edge, held = key and not held, key
            if not edge or down(layout.stop) or not foreground(pid):
                continue
            try:
                guard = StopGuard(pid, quit_event)
                record = record_enabled is not None and record_enabled.is_set()
                info = run_duel(agent, DuelTarget(reader), guard, report, process_started=process_started,
                                record=record, record_report=record_report)
                warning = "摘要未保存。" if info.get("summary_failed") else ""
                if info["armed"]:
                    report("result", (info["round"], info["outcome"], info["terminal_hp"], info.get("recording")))
                reason = info["stopped"]
                if info["armed"] and reason in ("duel_not_locked", "duel_lock_changed",
                        "duel_lock_unknown_or_changed", "duel_lock_changed_during_read",
                        "duel_actor_invalid_or_dead"):
                    result = info["outcome"] if info["terminal_hp"] is not None else "胜负未判定"
                    report("stopped", f"本局已结束，{result}。{warning}模型仍已载入，重新锁定后按 F11。")
                else:
                    report("stopped", f"{user_reason(reason)}。{warning}重新锁定后按 F11。")
            except ControlBusyError:
                report("stopped", "已有程序控制游戏。先停止其他控制器，再按 F11。")
            except ReleaseFailure:
                raise
            except Exception as exc:
                report("stopped", f"接管已中止。{str(exc)[:110]}")
            held = down(layout.start)
    finally:
        if reader is not None:
            reader.close()
