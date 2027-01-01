"""V2223 one-shot, local, manually armed duels in the private practice pool."""
from __future__ import annotations

from collections import Counter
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
from .input_runtime import ControlBusyError, InputRuntime, LegacyInputBackend, WindowsControlMutex

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/duel2223"
BUNDLE = ROOT / "runs/analysis/merge86/duel/v2223_8e9c3e982876"
MANIFEST = "6e4385a854082ce0ba6d7888710d9f86e38aaa2aa56e06de5d816f46da464f10"
PERIOD = 1 / 30
F10, F11 = 0x79, 0x7A


class Stopped(RuntimeError):
    pass


class ReleaseFailure(RuntimeError):
    """Do not allow another session after uncertain key release."""


def verified_bundle(path=BUNDLE):
    raw = (path / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("V2223 清单校验失败")
    meta = json.loads(raw)
    weights = (path / "model.zip").read_bytes()
    if (meta["source"]["policy_version"] != 2223 or meta.get("paired_sampling")
            or hashlib.sha256(weights).hexdigest() != meta["weights_sha256"]):
        raise ValueError("V2223 权重或配置校验失败")
    return meta, weights


def load_agent():
    meta, weights = verified_bundle()
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    from .full_opponent_backend import FullOpponentBackend
    from .frozen_model_opponent import LifecycleObservation  # preload before any control
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model = MaskablePPO.load(io.BytesIO(weights), env=None, device="cpu", force_reset=True)
    model.policy.set_training_mode(False)
    model.policy.requires_grad_(False)
    frozen = FullOpponentBackend(ROOT, OUTPUT / "adapter", meta, policy=model.policy)
    if (model.observation_space != frozen.backend.observation_space
            or not np.array_equal(model.action_space.nvec, frozen.backend.action_space.nvec)
            or abs(frozen.period_s - PERIOD) > 1e-7):
        raise ValueError("模型输入、动作或决策周期不一致")
    mask = np.zeros(sum(model.action_space.nvec), dtype=bool)
    mask[[0, 9, 12]] = True
    with torch.no_grad():
        model.policy(torch.zeros((1, model.observation_space.shape[0])),
                     deterministic=True, action_masks=mask.reshape(1, -1))
    return frozen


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

    def lease(self):
        try:
            if not self.reason:
                if self.quit_event.is_set():
                    self.reason = "关闭面板"
                elif down(F10):
                    self.reason = "F10 手动停止"
                elif down(0x1B) or down(ord("G")):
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


class GuardedKeys(LegacyInputBackend):
    target = None

    def press(self, key):
        if not self.guard.lease()[0]:
            raise Stopped(self.guard.reason)
        if self.target is not None:
            self.target.verify()
            if not self.guard.lease()[0]:
                raise Stopped(self.guard.reason)
        super().press(key)


def live_runtime(adapter, guard, target):
    keys = GuardedKeys.from_toml(ROOT / "configs/actions/base_actions.toml")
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


def verify_pool(pid):
    from .game_semantics import verify_game_semantics
    info = verify_game_semantics(ROOT, manual_duel=True)
    if (not info.get("verified") or not info.get("enabled")
            or (info.get("loaded_game") or {}).get("pid") != pid
            or not info.get("pool_edition")):
        raise Stopped("请使用泳池 2.0.3 普通版或配套训练版")
    return info["pool_edition"]["process_started"]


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


def sample(adapter, runtime, target, seq, previous, deadline, guard, stats, recorder=None):
    from .frozen_model_opponent import LifecycleObservation
    begin = time.perf_counter()
    slots = target.read()
    state = runtime.snapshot(include_timing=True)
    end = time.perf_counter()
    guard.check()
    interval = None if previous is None else begin - previous
    if end - begin > .075 or (interval is not None and interval > .100):
        raise Stopped("读取中断，已停止")
    if not state["enabled"] or state["fault_reason"]:
        raise Stopped(state["fault_reason"] or "控制权已释放")
    check_spacing(adapter, slots, end, seq, stats)
    state.update(control_owner="policy", maintenance_held=[])
    hp = [s["hp"] for s in slots]
    stats.setdefault("initial_hp", hp)
    stats["last_hp"] = hp
    stats["slot"] = target.source_slot
    stats["frames"] = seq + 1
    row = dict(sequence=seq, monotonic=begin, read_ended=end, wall_time=time.time(),
               slots=slots, input=state, mode="opponent", external_gap=False,
               interval_s=interval, deadline_lateness_s=max(0., begin-deadline), missed_slots=0)
    intent = {}
    submitted_at = None
    source = stats["slot"]
    try:
        runtime.observe_guard_reset_source(row, control_available=True, consume_result=False)
        runtime.observe_stop_light_observation(row, control_available=True)
        adapter.observe(row, round_id=adapter.round_id, lifecycle=LifecycleObservation(end))
        intent = adapter.prepare(now=time.perf_counter(), deterministic=False, blocked=False)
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
        if item["event"] == "input_stopped":
            stats["release_errors"] = item["errors"]


def run_duel(agent, target, guard, report, *, check=None, fight=None, runtime=None,
             out=OUTPUT, seed=None, pool_started=None, record=False, record_report=None):
    """Bind once. Enter control only after both lock and environment are verified."""
    session = uuid.uuid4().hex
    stats = dict(version=2223, manifest=MANIFEST, session=session, started=time.time(),
                 submissions=0, presses=Counter(), frames=0, armed=False, stopped="error")
    started = False
    recorder = None
    try:
        guard.check()
        slots = target.bind()
        if pool_started is None:
            verify_pool(guard.pid)
        else:
            import psutil
            if psutil.Process(guard.pid).create_time() != pool_started:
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
        runtime.start()
        started = stats["armed"] = True
        if record and out is not None:
            try:
                recorder = LocalRecording(out / "local_records", stats, record_report)
            except Exception:
                stats["recording"] = {"status": "unavailable"}
                if record_report:
                    record_report("记录未保存 · 无法启动写入")
        if fight:
            fight()
        deadline = time.perf_counter()
        previous = None
        while True:
            guard.check()
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                guard.quit_event.wait(min(.008, remaining))
                continue
            if check and check():
                raise Stopped("实测结束")
            runtime.heartbeat()
            seq = stats["frames"]
            previous = sample(agent, runtime, target, seq, previous, deadline, guard, stats, recorder)
            collect(runtime, stats, recorder)
            if seq % 10 == 0:
                own, other = stats["last_hp"]
                report("active", f"目标槽位 {target.source_slot}　我方 {own} HP　对方 {other} HP\n按 F10 立即交还控制。")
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
        if recorder is not None:
            terminal_hp = None
            if (stats.get("released") and stats.get("slot") and
                    stats["stopped"] in ("duel_not_locked", "duel_actor_invalid_or_dead")
                    and hasattr(target, "terminal_hp")):
                terminal_hp = target.terminal_hp(stats["slot"], available=lambda: guard.lease()[0])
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
    report("loading", "正在验证并加载本机 V2223 冻结模型。")
    agent = load_agent()
    # Warm the read-only handle before accepting F11. A hotkey held during
    # launch, startup verification or game restart must never arm a session.
    held = down(F11)
    process = reader = None
    report("loading", "模型已加载。请打开泳池 2.0.3 普通版或训练版，等待面板就绪。")
    try:
        while not quit_event.wait(.012):
            if reader is None:
                try:
                    games = [p for p in psutil.process_iter(["name", "num_threads"])
                             if (p.info["name"] or "").casefold() == "eldenring.exe"
                             and (p.info["num_threads"] or 0) > 0]
                    if len(games) != 1:
                        report("loading", "请只打开一个泳池游戏窗口。")
                        quit_event.wait(.75)
                        continue
                    process = games[0]
                    pid = process.pid
                    pool_started = verify_pool(pid)
                    reader = attach(pid)
                except Exception as exc:
                    report("error", f"等候泳池环境就绪，稍后自动重查。{str(exc)[:95]}")
                    quit_event.wait(3)
                    continue
                held = down(F11)
                next_poll = time.monotonic() + 1
                report("ready", "锁定对方玩家后，在游戏窗口内按 F11。")
            if time.monotonic() >= next_poll:
                next_poll = time.monotonic() + 1
                if not process.is_running():
                    reader.close()
                    reader = None
                    continue
            key = down(F11)
            edge, held = key and not held, key
            if not edge or down(F10):
                continue
            try:
                guard = StopGuard(pid, quit_event)
                record = record_enabled is not None and record_enabled.is_set()
                info = run_duel(agent, DuelTarget(reader), guard, report, pool_started=pool_started,
                                record=record, record_report=record_report)
                warning = "摘要未保存。" if info.get("summary_failed") else ""
                report("stopped", f"{user_reason(info['stopped'])}。{warning}重新锁定后按 F11。")
            except ControlBusyError:
                report("error", "已有程序控制游戏。先停止其他控制器，再按 F11。")
            except ReleaseFailure:
                raise
            except Exception as exc:
                report("error", f"接管已中止。{str(exc)[:110]}")
            held = down(F11)
    finally:
        if reader is not None:
            reader.close()
