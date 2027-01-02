"""Opt-in, bounded local replay for the one-shot, frozen duel controller.

Only copies a projection of the controller's local observations. No game reader,
screen recorder, keyboard listener or network client belongs in this module.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import queue
import re
import shutil
import threading
import time


CAP_BYTES = 5_000_000_000
RESERVE_BYTES = 10_000_000_000
_WRITER = threading.Lock()
_KEYS = frozenset("w a s d space light heavy jump guard skill crouch e item4".split())
# Never dump raw slots, a policy vector, audit payloads or exception messages.
# In particular: no handles, names, memory addresses or other party's inputs.
_FIELDS = """
hp max_hp fp max_fp stamina stamina_raw max_stamina current_poise
position_x position_y position_z facing_x facing_z
animation_a animation_b animation_internal_id animation_speed
animation_clock_observed animation_elapsed_seconds animation_duration_seconds
animation_play_time2_seconds fire_spear_buff_observed fire_spear_buff_remaining
fire_spear_buff_duration roll_iframe_effect_observed roll_iframe_effect_present
roll_iframe_effect_remaining roll_iframe_effect_duration endure_effect_observed
endure_effect_present endure_effect_remaining endure_effect_duration
action_modifier_flags_observed action_modifier_flags dodging_action_flag
jump_lower_body_iframe_action_flag valid
""".split()


def _actor(slot):
    return {key: v for key in _FIELDS if type(v := slot.get(key)) in (int, bool)
            or (type(v) is float and math.isfinite(v))}


def _action_number(request):
    match = re.search(r":a([0-9]{1,12})(?:\D|$)", str(request))
    return int(match[1]) if match else None


def _stop_kind(reason):
    if reason == "duel_not_locked":
        return "unlocked"
    if reason == "duel_actor_invalid_or_dead":
        return "invalid_or_dead"
    if reason in ("手动停止", "F10 手动停止", "关闭面板", "打开菜单或地图", "游戏失去前台"):
        return "manual_or_focus"
    return "interrupted"


class _Limit(Exception):
    pass


class LocalRecording:
    """One bounded non-blocking producer and one gzip writer per takeover."""

    def __init__(self, folder, stats, report=None):
        self.root = Path(folder)
        self.report = report
        self.origin = time.perf_counter()
        self.items = queue.Queue(maxsize=512)
        self.done = threading.Event()
        self.error = ""
        self.saved = 0
        self.frames = 0
        self.bytes_written = 0
        self.footer = None
        self.header = dict(kind="start", schema="duel_local_v2", side="host", session_code=stats["session_code"], round=stats["round"], t_us=0, session=stats["session"],
                           version=stats["version"], manifest=stats["manifest"],
                           hz=30, local_only=True, frozen=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(stats["started"]))
        self.path = self.root / f'{stats["session_code"]}_{stats["round"]:04d}_host_{stats["session"][:10]}.jsonl.gz' 
        self.thread = threading.Thread(target=self._write, name="duel_local_writer", daemon=True)
        self.thread.start()

    def _notify(self, text):
        if self.report:
            try:
                self.report(text)
            except Exception:
                pass  # No UI failure may change the duel lifecycle.

    def _offer(self, data):
        try:
            data["t_us"] = round(data["t"] * 1_000_000)
            self.items.put_nowait(data)
        except queue.Full:
            self.error = "写入跟不上，已停录"
            self.done.set()

    def frame(self, row, decision, submitted_at, source, reset):
        if self.done.is_set():
            return
        try:
            if not self.frames:
                self.origin = row["monotonic"]
            event = dict(kind="frame", seq=row["sequence"], t=row["monotonic"]-self.origin,
                         read_t=row["read_ended"]-self.origin, reset=reset,
                         self=_actor(row["slots"][0]), target=_actor(row["slots"][1]),
                         slot=source, held=[k for k in row["input"]["held"] if k in _KEYS])
            if decision is not None:
                event.update(action_index=_action_number(decision.decision_id),
                             action=decision.sampled_action, mask=decision.actual_mask,
                             logp=decision.log_probability, decision_t=decision.sampled_at-self.origin)
            event["submit_t"] = None if submitted_at is None else submitted_at-self.origin
            self._offer(event)
            self.frames += 1
        except Exception:
            self.error = "采样字段异常"
            self.done.set()

    def key(self, item):
        if self.done.is_set():
            return
        try:
            if item["key"] in _KEYS and item["operation"] in ("press", "release"):
                self._offer(dict(kind="key", key=item["key"], op=item["operation"],
                                 t=item["monotonic"]-self.origin,
                                 start_t=item["key_started_at"]-self.origin,
                                 action_index=_action_number(item["request_id"])))
        except Exception:
            self.error = "按键记录异常"
            self.done.set()

    def finish(self, stats, terminal_hp=None):
        # Called only after the controller has relinquished its keys.
        self.footer = dict(kind="end", frames=self.frames, reason=_stop_kind(stats["stopped"]),
                           released=bool(stats.get("released")), t=time.perf_counter()-self.origin,
                           terminal_confirmed=terminal_hp is not None, terminal_hp=terminal_hp)
        self.footer.update(t_us=round(self.footer["t"]*1_000_000), result=stats.get("outcome","未判定"))
        if not stats.get("released") or self.frames != stats["frames"]:
            self.error = self.error or "记录有缺口"
        self.done.set()
        self.thread.join(timeout=1.)
        if self.thread.is_alive():
            self.error = self.error or "写入超时"
        if self.saved and not self.error:
            self._notify(f"已保存本局 · {self.saved / 1000:.1f} KB")
        elif not self.error:
            self._notify("记录未保存 · 没有有效帧")
        elif self.thread.is_alive():
            self._notify("记录不完整 · 写入超时")
        return dict(status="incomplete" if self.error or not self.saved else "saved",
                    frames=self.frames, bytes=self.saved, reason=self.error)

    def _space(self, addition):
        if self.used + self.bytes_written + addition > CAP_BYTES:
            raise _Limit("记录已达 5 GB 上限")
        if shutil.disk_usage(self.root).free < RESERVE_BYTES + addition:
            raise _Limit("磁盘需预留 10 GB")

    def _flush(self, stream, plain):
        # Concatenated gzip members are supported by gzip.open. Check the
        # exact compressed size before writing, even in the middle of a duel.
        block = gzip.compress(plain, compresslevel=1, mtime=0)
        self._space(len(block))
        if stream.write(block) != len(block):
            raise OSError("short local replay write")
        stream.flush()
        self.bytes_written += len(block)
        plain.clear()

    def _write(self):
        if not _WRITER.acquire(blocking=False):
            self.error = "上一局仍在写入"
            self.done.set()
            self._notify("记录未保存 · 上一局仍在写入")
            return
        partial = self.path.with_suffix(".gz.part")
        created = False
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.used = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
            self._space(1)
            if self.error:
                return
            self._notify("本局正在记录")
            plain = bytearray()
            def append(event):
                plain.extend(json.dumps(event, separators=(",", ":"), allow_nan=False).encode("ascii"))
                plain.extend(b"\n")
            append(self.header)
            with partial.open("xb") as stream:
                created = True
                while True:
                    try:
                        event = self.items.get(timeout=.04)
                    except queue.Empty:
                        if self.done.is_set() and self.items.empty():
                            break
                        continue
                    append(event)
                    if len(plain) >= 192 * 1024:
                        self._flush(stream, plain)
                if not self.error and self.frames and self.footer:
                    append(self.footer)
                if self.frames:
                    self._flush(stream, plain)
            if self.error or not self.frames or not self.footer:
                return
            partial.rename(self.path)
            self.saved = self.bytes_written
        except _Limit as exc:
            self.error = str(exc)
        except Exception:
            self.error = "写入失败"
        finally:
            self.done.set()
            _WRITER.release()
            if created and not self.saved and not self.bytes_written:
                try:
                    if partial.stat().st_size == 0:
                        partial.unlink()
                except OSError:
                    pass
            if self.error:
                message = "记录不完整" if self.bytes_written else "记录未保存"
                self._notify(f"{message} · {self.error}")
