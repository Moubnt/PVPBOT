"""Read-only observation audit. This is not the deleted actor's input encoder.

No control, remote, training or screen-capture modules are imported here.
Animation phase uses an observed internal clock, never elapsed wall-clock time.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
import math
from pathlib import Path
import time
from typing import Any, Mapping

from pvpbot.v5.frame_data import AnimationIdentity, FrameDataCatalog, TAE_FRAME_RATE_HZ

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "configs/v5/frame_data_1.14.1_bullet_v5.json.gz"
PHASE_REASON = "本次内部动画时钟未成功读取；不能从 A/B 或墙钟时间猜测当前帧。"
MISSING = [
    "最终 actor 输入张量、字段顺序、维度、归一化、动画编码方式及历史堆叠：已删除，无法核实。",
    "旧动画事务和同 ID 重启动作实例账本：未恢复；当前面板仅呈现本次内部时钟快照。",
    "输入是否一定被游戏接受、预输入缓冲及取消后实际动作：只读帧表窗口不能证明。",
    "旧策略的相对移动特征、候选动作预测、接触/预计 HP、按键/事务状态及其他派生输入：实现已删除。",
    "对手机器的权威锁定/资源状态：本面板只读本机复制数据，不连接远端。",
    "当前装备/持握/负重及武器完整属性：现存读取器不提供，帧表 weapon_ids 只是静态适用武器。",
]
NOTES = [
    "本工具新建于归档后，展示现存读取器的全部快照字段及帧表；不是上一期模型完整输入的复刻。",
    "唯一历史结论源：本期项目测试结论.md。工具字段存在不能证明该字段最终进入 actor。",
    "当前 TAE 帧由成功读取的内部动画秒数计算；A/B 身份尚未对齐或已到内部片段末端时保留时钟，但不判断表内窗口。",
    "TAE 帧率为 30 Hz；若拥有可靠已播放秒数，TAE 帧 = 秒数 × 30。A/B 交接不能当作两个动作。",
    "动画帧表区间使用 [start, end)，右端不包含；静态 Bullet 窗口是生成窗，不是真实弹体位置/寿命观测。",
    "读取器 valid 只表示 HP/max_HP 读到，不表示所有字段可靠。false 必须结合 observed 与 read_errors。",
    "raw 表示读取器快照输出；stamina 已含旧修正，stamina_raw 才是同次内存原值。",
    "帧表快照版本 1.14.1；本次本机内部时钟及手动动作归零已抽样验证，当前版本差异与敌方复制字段仍未完整标定。",
    "双方顺序读取，不是原子同帧快照。50ms 是目标采样间隔，实际读取耗时单独展示。SpEffect 缺席检查可缓存 100ms。",
    "韧性数值不等于完整有效韧性；帧表霸体窗口与内存 Endure 分别展示，不自动证明常驻韧性可信。",
    "取消窗按帧表 normal/light 两种负重分别计算；未提供轻负重覆盖时沿用普通窗。表内开放不保证实际按键成功。",
    "派生有效窗口以内部实读动画总长为上限；原始帧表窗口仍完整保留。达到片段总长时等待交接，不延长取消许可。",
]

CANCEL_KINDS = ("Dodge", "Block", "RightAttack", "Move")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def window_state(intervals: list[dict], frame: float | None, *, duration_frames: float | None = None) -> dict:
    """Evaluate a union of [start,end) windows; missing table data stays unknown."""
    intervals = sorted((dict(item) for item in intervals
                        if _number(item.get("start")) and _number(item.get("end"))
                        and item["end"] > item["start"]), key=lambda item: item["start"])
    effective = [{"start": item["start"], "end": min(item["end"], duration_frames)}
                 for item in intervals if item["start"] < duration_frames] if duration_frames is not None else intervals
    state = {"intervals": intervals, "effective_intervals": effective, "status": "unknown", "open_now": None,
             "frames_until_open": None, "frames_until_close": None}
    if frame is None or not intervals:
        return state
    if not effective:
        state.update(status="outside_clip", open_now=False)
        return state
    intervals = effective
    active = [item for item in intervals if item["start"] <= frame < item["end"]]
    upcoming = [item for item in intervals if item["start"] > frame]
    if active:
        # Adjacent/overlapping intervals are one continuous open window.
        end = max(item["end"] for item in active)
        for item in intervals:
            if item["start"] <= end:
                end = max(end, item["end"])
        state.update(status="open", open_now=True, frames_until_open=0.0,
                     frames_until_close=round(end - frame, 6))
    elif upcoming:
        state.update(status="not_yet" if frame < intervals[0]["start"] else "between_windows",
                     open_now=False, frames_until_open=round(upcoming[0]["start"] - frame, 6))
    else:
        state.update(status="closed", open_now=False)
    return state


def _attack_stage(intervals: list[dict], frame: float | None, *, duration_frames: float | None = None) -> str:
    if frame is None or not intervals:
        return "unknown"
    state = window_state(intervals, frame, duration_frames=duration_frames)
    return {"open": "attack_active", "not_yet": "before_first_attack",
            "between_windows": "between_attacks", "closed": "after_last_attack"}.get(state["status"], "unknown")


def json_safe(value: Any) -> Any:
    """Strict JSON; preserve unreadable/non-finite data as null, never NaN."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value)]
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


@lru_cache(maxsize=1)
def load_catalog() -> FrameDataCatalog:
    return FrameDataCatalog.from_compact_json(CATALOG_PATH)


def validate_options(self_slot: int, opponent_slot: int, update_ms: int) -> None:
    if not 0 <= self_slot <= 5 or not 0 <= opponent_slot <= 5:
        raise ValueError("双方槽位必须在 0–5 之间。")
    if self_slot == opponent_slot:
        raise ValueError("双方槽位不能相同。")
    if update_ms < 20:
        raise ValueError("采样间隔至少为 20ms。")


class ObservationBuilder:
    def __init__(self, *, self_slot: int = 0, opponent_slot: int = 1, update_ms: int = 50):
        validate_options(self_slot, opponent_slot, update_ms)
        self.self_slot = self_slot
        self.opponent_slot = opponent_slot
        self.update_ms = update_ms
        self.catalog = load_catalog()
        self._records: dict[int, dict] = {}

    def animation_record(self, animation_id: Any) -> dict:
        result = {"id": animation_id, "table_id": None, "record": None, "lookup_status": "unavailable"}
        if animation_id is None:
            return result
        # The historic bridge takes abs(); a negative memory sentinel is NOT a real ID.
        if isinstance(animation_id, bool) or not isinstance(animation_id, int) or animation_id < 0 or animation_id >= 10**9:
            result["lookup_status"] = "invalid_id"
            return result
        identity = AnimationIdentity.from_model_id(animation_id)
        result["table_id"] = identity.frame_table_id
        entry = self.catalog.lookup(animation_id)
        if entry is None:
            result["lookup_status"] = "not_in_catalog"
            return result
        if animation_id not in self._records:
            self._records[animation_id] = json_safe(asdict(entry))
        result.update(record=self._records[animation_id], lookup_status="found")
        return result

    def animation_phase(self, raw: Mapping[str, Any]) -> dict:
        internal_id = raw.get("animation_internal_id")
        elapsed = raw.get("animation_elapsed_seconds")
        duration = raw.get("animation_duration_seconds")
        entry = self.animation_record(internal_id)
        matching = [key for key in ("a", "b") if raw.get("animation_" + key) == internal_id
                    and internal_id is not None]
        phase = {
            "internal_animation_id": internal_id, "elapsed_seconds": elapsed,
            "duration_seconds": duration if _number(duration) and duration > 0 else None,
            "tae_frame": None, "duration_tae_frames": None, "known": False, "reason": PHASE_REASON,
            "clock_observed": raw.get("animation_clock_observed") is True,
            "clock_status": raw.get("animation_clock_status"), "clock_source": raw.get("animation_clock_source"),
            "matching_public_slots": matching, "table": entry, "table_phase_known": False,
            "stage": "unknown", "active_now": None, "bullet_generation_now": None,
            "iframe_now": None, "optional_iframe_now": None, "cancel_open_now": None,
            "hyperarmour_now": None, "superarmour_now": None,
        }
        if not raw.get("valid"):
            phase["reason"] = "角色本次基础读数不可用；不沿用之前相位。"
        elif not phase["clock_observed"]:
            pass
        elif entry["lookup_status"] in {"invalid_id", "unavailable"} or not _number(elapsed) or elapsed < 0:
            phase["reason"] = "内部动画身份或已播放秒数无效。"
        else:
            phase.update(known=True, reason=None, tae_frame=float(elapsed) * TAE_FRAME_RATE_HZ)
            if phase["duration_seconds"] is not None:
                phase["duration_tae_frames"] = phase["duration_seconds"] * TAE_FRAME_RATE_HZ
        frame = phase["tae_frame"]
        duration_frames = phase["duration_tae_frames"]
        reached_end = frame is not None and duration_frames is not None and frame >= duration_frames
        record = entry.get("record") or {}
        phase["table_phase_known"] = phase["known"] and bool(matching) and bool(record) and not reached_end
        if phase["known"] and not matching:
            phase["reason"] = "内部时钟已读到；内部动画 ID 与本次 A/B 尚未对齐，可能处于交接，暂不判断取消窗。"
        elif phase["known"] and reached_end:
            phase["reason"] = "内部时钟已到当前动画片段末端；保留原生进度，等待新片段后再判断取消窗。"
        elif phase["known"] and not record:
            phase["reason"] = "内部当前帧已读到；此动画未收录于帧表，窗口未知。"
        table_frame = frame if phase["table_phase_known"] else None
        attacks = [item["interval"] for item in record.get("active_frames", []) if item["kind"] == "Attack"]
        bullets = [item["interval"] for item in record.get("active_frames", []) if item["kind"] == "Bullet"]
        phase["attack_windows"] = window_state(attacks, table_frame, duration_frames=duration_frames)
        phase["bullet_generation_windows"] = window_state(bullets, table_frame, duration_frames=duration_frames)
        phase["active_now"] = phase["attack_windows"]["open_now"]
        phase["bullet_generation_now"] = phase["bullet_generation_windows"]["open_now"]
        phase["stage"] = _attack_stage(attacks, table_frame, duration_frames=duration_frames)
        optional = record.get("optional_iframe_indices", [])
        phase["iframe_windows"] = window_state([item for index, item in enumerate(record.get("iframes", []))
                                               if index not in optional], table_frame, duration_frames=duration_frames)
        phase["optional_iframe_windows"] = window_state([item for index, item in enumerate(record.get("iframes", []))
                                                        if index in optional], table_frame, duration_frames=duration_frames)
        phase["iframe_now"] = phase["iframe_windows"]["open_now"]
        phase["optional_iframe_now"] = phase["optional_iframe_windows"]["open_now"]
        for mode in ("hyperarmour", "superarmour"):
            phase[mode + "_windows"] = window_state([item["interval"] for item in record.get("action_poise_windows", [])
                                                      if item["mode"] == mode], table_frame, duration_frames=duration_frames)
            phase[mode + "_now"] = phase[mode + "_windows"]["open_now"]
        cancels = record.get("cancels", [])
        kinds = list(dict.fromkeys((*CANCEL_KINDS, *(item["kind"] for item in cancels))))
        phase["cancels"] = {}
        for kind in kinds:
            rows = [item for item in cancels if item["kind"] == kind]
            regular = [item["regular"] for item in rows if item.get("regular")]
            light = [item.get("light_equip_load") or item.get("regular") for item in rows
                     if item.get("light_equip_load") or item.get("regular")]
            regular_state = window_state(regular, table_frame, duration_frames=duration_frames)
            light_state = window_state(light, table_frame, duration_frames=duration_frames)
            regular_state["interval_source"] = "regular" if regular else "not_in_catalog"
            light_state["interval_source"] = ("light_override" if rows and all(item.get("light_equip_load") for item in rows)
                                                else "mixed_override_and_regular" if any(item.get("light_equip_load") for item in rows)
                                                else "regular_fallback" if light else "not_in_catalog")
            phase["cancels"][kind] = {"regular": regular_state, "light_equip_load": light_state}
        # Equip load is not read: do not collapse normal/light into a universal permission.
        phase["cancel_open_now"] = None
        phase["input_success_guaranteed"] = False
        return phase

    def build(self, snapshots: Mapping[int, Any], *, mode: str = "offline", error: str | None = None,
              duration_ms: float = 0.0, observed_interval_ms: float | None = None) -> dict:
        characters = {}
        for slot in (self.self_slot, self.opponent_slot):
            snapshot = snapshots.get(slot)
            raw = snapshot.to_dict() if hasattr(snapshot, "to_dict") else dict(snapshot or {})
            raw.setdefault("slot", slot)
            raw.setdefault("valid", False)
            raw = json_safe(raw)
            valid = bool(raw.get("valid"))
            read_errors = raw.get("read_errors") or {}
            remote = slot != 0  # The actual local machine player is slot 0, regardless of UI perspective.
            notes = []
            if remote:
                notes.append("本机的远端角色复制值；对手锁定非权威，血精蓝需复核同步情况。")
            if raw.get("stamina_raw") != raw.get("stamina"):
                notes.append("原始精力与修正精力不同：保留读取器进行了精力修正。")
            if not valid:
                notes.append("角色数据不可用；不沿用之前快照。")
            phase = self.animation_phase(raw)
            notes.append("帧表窗口只表示表内条件；负重、精力、持握与预输入未完全确认，不保证当前按键一定成功。")
            if phase["reason"]:
                notes.append(phase["reason"])
            characters[str(slot)] = {
                "raw": raw,
                "quality": {
                    "status": "unavailable" if not valid else ("partial" if read_errors else "readable_unverified"),
                    "memory_local_slot": slot == 0,
                    "lock_target_authority": "replicated_unverified" if remote else "local_if_observed",
                    "passive_poise_read_trusted": None,
                    "notes": notes,
                },
                "animation": {
                    "a": self.animation_record(raw.get("animation_a")),
                    "b": self.animation_record(raw.get("animation_b")),
                    "phase": phase,
                },
            }
        a, b = (characters[str(slot)]["raw"] for slot in (self.self_slot, self.opponent_slot))
        distance = height = None
        if a.get("valid") and b.get("valid"):
            if all(isinstance(item.get(key), (int, float)) for item in (a, b) for key in ("position_x", "position_z")):
                distance = math.hypot(b["position_x"] - a["position_x"], b["position_z"] - a["position_z"])
            if all(isinstance(item.get("position_y"), (int, float)) for item in (a, b)):
                height = b["position_y"] - a["position_y"]
        available = sum(bool(item["raw"].get("valid")) for item in characters.values())
        status = "unavailable" if error or not available else ("partial" if available < 2 else "ok")
        if status == "ok" and any(item["quality"]["status"] == "partial" for item in characters.values()):
            status = "partial"
        return json_safe({
            "schema": "pvpbot_observation_audit_v2",
            "mode": mode,
            "acquisition": {"status": status, "error": error},
            "sampled_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "timing": {"requested_interval_ms": self.update_ms, "sample_duration_ms": round(duration_ms, 3),
                       "observed_interval_ms": observed_interval_ms, "tae_frame_rate_hz": TAE_FRAME_RATE_HZ,
                       "simultaneous_snapshot": False},
            "frame_catalog": {"version": self.catalog.version, "path": str(CATALOG_PATH),
                              "entry_count": len(self.catalog.entries), "current_game_version_verified": False,
                              "source_url": self.catalog.source_url, "source_sha256": self.catalog.source_sha256},
            "self_slot": self.self_slot, "opponent_slot": self.opponent_slot,
            "pair": {"distance_xz_m": distance, "height_delta_m": height},
            "provenance": {"historical_model_input_recovered": False, "history_evidence": str(ROOT / "本期项目测试结论.md"),
                           "notes": NOTES, "missing": MISSING},
            "characters": characters,
        })


class ReadOnlyObservationSource:
    def __init__(self, *, self_slot: int = 0, opponent_slot: int = 1, update_ms: int = 50):
        self.builder = ObservationBuilder(self_slot=self_slot, opponent_slot=opponent_slot, update_ms=update_ms)
        self.reader = None
        self._retry_at = 0.0
        self._last_error: str | None = None
        self._last_sample_at: float | None = None

    def _connect(self):
        from pvpbot.memory.elden_ring import EldenRingMemoryReader
        reader = EldenRingMemoryReader(trusted_initial_full_slots=(0,))
        try:
            slots = (self.builder.self_slot, self.builder.opponent_slot)
            reader.configure_policy_signal_slots(*slots)
            reader.configure_roll_iframe_signal_slots(*slots)
            reader.configure_endure_signal_slots(*slots)
            reader.configure_action_modifier_signal_slots(*slots)
        except Exception:
            reader.close()
            raise
        return reader

    def sample(self) -> dict:
        started = time.perf_counter()
        interval = None if self._last_sample_at is None else round((started - self._last_sample_at) * 1000, 3)
        self._last_sample_at = started
        if self.reader is None and started < self._retry_at:
            return self.builder.build({}, mode="unavailable", error=self._last_error, observed_interval_ms=interval)
        try:
            if self.reader is None:
                self.reader = self._connect()
            snapshots = {slot: self.reader.read_slot(slot) for slot in (self.builder.self_slot, self.builder.opponent_slot)}
            if not any(snapshot.valid for snapshot in snapshots.values()):
                self.close()
                self._retry_at = time.perf_counter() + 2.0
                self._last_error = "所选双方槽位不可读；可能尚未进入游戏、角色未加载或地址已变化。"
                return self.builder.build(snapshots, mode="unavailable", error=self._last_error,
                                          duration_ms=(time.perf_counter() - started) * 1000, observed_interval_ms=interval)
            self._last_error = None
            return self.builder.build(snapshots, mode="live", duration_ms=(time.perf_counter() - started) * 1000,
                                      observed_interval_ms=interval)
        except Exception as exc:
            self.close()
            self._last_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, ModuleNotFoundError):
                self._last_error += "；请运行 安装只读面板依赖.ps1。"
            self._retry_at = time.perf_counter() + 2.0
            return self.builder.build({}, mode="unavailable", error=self._last_error,
                                      duration_ms=(time.perf_counter() - started) * 1000, observed_interval_ms=interval)

    def close(self) -> None:
        if self.reader is not None:
            reader, self.reader = self.reader, None
            reader.close()


class DemoObservationSource:
    """Synthetic illustration; never attaches to a process or claims historical data."""
    def __init__(self, *, self_slot: int = 0, opponent_slot: int = 1, update_ms: int = 50):
        self.builder = ObservationBuilder(self_slot=self_slot, opponent_slot=opponent_slot, update_ms=update_ms)

    def sample(self) -> dict:
        snapshots = {}
        for side, slot in enumerate((self.builder.self_slot, self.builder.opponent_slot)):
            snapshots[slot] = {
                "slot": slot, "local_id": 100 + side, "name": "演示我方" if side == 0 else "演示对手",
                "hp": 1600 - side * 320, "max_hp": 1900, "max_hp_alt": 1900, "base_max_hp": 1900,
                "fp": 110 - side * 35, "max_fp": 150, "stamina": 88 - side * 20, "max_stamina": 130,
                "stamina_raw": 88 - side * 20, "animation_a": 27032000 if side == 0 else 27110,
                "animation_b": 27032000 if side == 0 else 27110, "animation_speed": 1.0,
                "animation_internal_id": 27032000 if side == 0 else 27110,
                "animation_elapsed_seconds": 0.76 if side == 0 else 0.35,
                "animation_duration_seconds": None, "animation_clock_observed": True,
                "animation_clock_status": "synthetic_demo", "animation_clock_source": "synthetic_demo",
                "position_x": 3.8 * side, "position_y": 0.0, "position_z": 0.0,
                "lock_target_handle": 101 - side, "lock_target_observed": True, "locked": True, "valid": True,
                "current_poise": 83.0 + side * 6, "facing_x": 1.0 - 2 * side, "facing_z": 0.0,
                "fire_spear_buff_remaining": 22.0 if side == 0 else 0.0,
                "fire_spear_buff_duration": 40.0 if side == 0 else 0.0, "fire_spear_buff_observed": True,
                "roll_iframe_effect_remaining": 0.0, "roll_iframe_effect_duration": 0.0,
                "roll_iframe_effect_observed": True, "roll_iframe_effect_present": side == 1,
                "endure_effect_remaining": 0.0, "endure_effect_duration": 0.0,
                "endure_effect_observed": True, "endure_effect_present": False,
                "action_modifier_flags": 2 if side == 1 else 0, "action_modifier_flags_observed": True,
                "dodging_action_flag": side == 1, "jump_lower_body_iframe_action_flag": False, "read_errors": {},
            }
        result = self.builder.build(snapshots, mode="demo")
        result["provenance"]["demo_notice"] = "人工构造界面示例，包括人工动画时钟；不是真实游戏读数，不是历史训练数据。"
        return result

    def close(self) -> None:
        pass


def create_source(*, self_slot: int = 0, opponent_slot: int = 1, update_ms: int = 50, demo: bool = False):
    cls = DemoObservationSource if demo else ReadOnlyObservationSource
    return cls(self_slot=self_slot, opponent_slot=opponent_slot, update_ms=update_ms)
