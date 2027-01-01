from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
import tomllib
from typing import Literal

from pynput import keyboard, mouse
import win32api
import win32con
import win32gui
import win32process


Direction = Literal["KEEP", "NONE", "F", "B", "L", "R", "FL", "FR", "BL", "BR"]
Op = Literal["KEEP", "HOLD", "RELEASE", "TAP", "-"]


DIRECTION_KEYS: dict[str, object] = {
    "w": keyboard.KeyCode.from_char("w"),
    "a": keyboard.KeyCode.from_char("a"),
    "s": keyboard.KeyCode.from_char("s"),
    "d": keyboard.KeyCode.from_char("d"),
}

LOGICAL_KEYS: dict[str, object] = {
    **DIRECTION_KEYS,
    "space": keyboard.Key.space,
    "light": mouse.Button.left,
    "jump": keyboard.KeyCode.from_char("f"),
    "crouch": keyboard.Key.shift,
    "heavy": keyboard.Key.left,
    "guard": mouse.Button.right,
    "skill": keyboard.Key.right,
    "drink": keyboard.KeyCode.from_char("r"),
    "spell": keyboard.KeyCode.from_char("1"),
    "e": keyboard.KeyCode.from_char("e"),
    "item4": keyboard.KeyCode.from_char("4"),
}

DIRECTION_MAP: dict[Direction, set[str]] = {
    "KEEP": set(),
    "NONE": set(),
    "F": {"w"},
    "B": {"s"},
    "L": {"a"},
    "R": {"d"},
    "FL": {"w", "a"},
    "FR": {"w", "d"},
    "BL": {"s", "a"},
    "BR": {"s", "d"},
}


@dataclass(frozen=True)
class ActionSpec:
    id: int
    name: str
    direction: Direction
    space: Op
    light: Op
    jump: Op
    crouch: Op
    heavy: Op
    guard: Op
    skill: Op
    drink: Op
    spell: Op
    item4: Op
    tags: tuple[str, ...]


@dataclass(frozen=True)
class ActionTiming:
    tap_s: float
    retap_gap_s: float
    e_combo_pre_s: float
    e_combo_number_s: float
    e_combo_release_settle_s: float
    max_action_s: float


@dataclass(frozen=True)
class ActionResult:
    action_id: int
    name: str
    elapsed_ms: float
    planned_pulse_ms: float
    pressed_after: tuple[str, ...]


class ActionExecutor:
    """Stateful action_id executor for Elden Ring key/mouse input.

    A single action must never spend a whole 50ms decision tick holding a TAP.
    The default timings are intentionally conservative:

    - TAP: press -> 30ms -> release
    - HOLD then TAP: release -> 10ms -> press -> 30ms -> release

    The second case is the "human immediately let go and tap once" behavior
    needed for roll while running or re-tapping a held heavy/guard/skill key.
    """

    def __init__(self, actions: dict[int, ActionSpec], timing: ActionTiming) -> None:
        self.actions = actions
        self.timing = timing
        self.keyboard = keyboard.Controller()
        self.mouse = mouse.Controller()
        self.held_logical: set[str] = set()
        self.held_since: dict[str, float] = {}
        self._input_lock = threading.RLock()
        self._inputs_permitted = True
        self._validate_timings()

    @classmethod
    def from_toml(cls, path: Path) -> "ActionExecutor":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        timing_data = data.get("timing", {})
        timing = ActionTiming(
            tap_s=float(timing_data.get("tap_ms", 30)) / 1000.0,
            retap_gap_s=float(timing_data.get("retap_gap_ms", 10)) / 1000.0,
            e_combo_pre_s=float(timing_data.get("e_combo_pre_ms", 5)) / 1000.0,
            e_combo_number_s=float(timing_data.get("e_combo_number_ms", 15)) / 1000.0,
            e_combo_release_settle_s=float(timing_data.get("e_combo_release_settle_ms", 10)) / 1000.0,
            max_action_s=float(timing_data.get("max_action_ms", 50)) / 1000.0,
        )
        actions: dict[int, ActionSpec] = {}
        for item in data["actions"]:
            spec = ActionSpec(
                id=int(item["id"]),
                name=str(item["name"]),
                direction=item["dir"],
                space=item["space"],
                light=item["light"],
                jump=item["jump"],
                crouch=item["crouch"],
                heavy=item["heavy"],
                guard=item["guard"],
                skill=item["skill"],
                drink=item["drink"],
                spell=item["spell"],
                item4=item.get("item4", "-"),
                tags=tuple(item.get("tags", [])),
            )
            if spec.id in actions:
                raise ValueError(f"Duplicate action id {spec.id}")
            actions[spec.id] = spec
        return cls(actions, timing)

    def execute(self, action_id: int) -> ActionResult:
        spec = self.actions[action_id]
        self._release_e_combo_keys()
        planned_pulse_s = self._planned_pulse_s(spec)
        if planned_pulse_s > self.timing.max_action_s:
            raise RuntimeError(
                f"Action {spec.id} {spec.name} plans {planned_pulse_s * 1000:.1f}ms, "
                f"over {self.timing.max_action_s * 1000:.1f}ms"
            )

        started = time.perf_counter()
        try:
            item4_release_settle = self._item4_releases_held_e_combo_sensitive_input(spec)
            if item4_release_settle:
                # E plus mouse-left/right or keyboard-left/right changes the
                # weapon/hand stance.  A stale held-state ledger is therefore
                # not safe enough: send physical key-up events for the entire
                # input surface before every E+4 chord.  KEEP below now means
                # "remain neutral", never "continue the earlier hold".
                self.release_all()
            # A roll requested while Space is already held is a retap, not a
            # running turn.  Release sprint *before* changing WASD; otherwise
            # an opposite/diagonal roll command briefly presents the game
            # with "held sprint + reversed direction" and can realize the
            # measured Pivot Stumble (26250) before the Space tap arrives.
            # Attack/roll pre-input remains one bounded action and the total
            # pulse stays below the 50 ms controller slot.
            running_roll_retap = bool(
                spec.space == "TAP" and "space" in self.held_logical
            )
            if running_roll_retap:
                self._release_logical("space")
            self._apply_direction(spec.direction)
            if running_roll_retap:
                time.sleep(self.timing.retap_gap_s)
            self._apply_holdable("space", spec.space)
            self._tap_only("light", spec.light)
            self._tap_only("jump", spec.jump)
            self._tap_only("crouch", spec.crouch)
            self._apply_holdable("heavy", spec.heavy)
            self._apply_holdable("guard", spec.guard)
            self._apply_holdable("skill", spec.skill)
            self._tap_only("drink", spec.drink)
            self._tap_only("spell", spec.spell)
            if item4_release_settle:
                time.sleep(self.timing.retap_gap_s)
            self._tap_e_number("item4", spec.item4, number=4)
        except Exception:
            self._release_e_combo_keys()
            raise
        self._release_e_combo_keys()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return ActionResult(
            action_id=spec.id,
            name=spec.name,
            elapsed_ms=round(elapsed_ms, 3),
            planned_pulse_ms=round(planned_pulse_s * 1000.0, 3),
            pressed_after=tuple(sorted(self.held_logical)),
        )

    def release_all(self) -> None:
        with self._input_lock:
            # Release every known physical input even when held_logical is
            # stale after focus loss, an interrupted pulse or a watchdog.
            for logical in LOGICAL_KEYS:
                self._release_logical(logical)
            self.held_logical.clear()
            self.held_since.clear()

    def disable_inputs(self) -> None:
        """Atomically prevent future presses and release every known input."""

        with self._input_lock:
            self._inputs_permitted = False
            self.release_all()

    def enable_inputs(self) -> None:
        with self._input_lock:
            self._inputs_permitted = True

    def release_logicals(self, *logicals: str) -> None:
        """Release selected logical inputs without disturbing unrelated holds."""

        for logical in logicals:
            self._release_logical(logical)

    def _release_e_combo_keys(self) -> None:
        self._release_logical("item4", LOGICAL_KEYS["item4"])
        self._release_logical("e", LOGICAL_KEYS["e"])

    def _validate_timings(self) -> None:
        if self.timing.tap_s <= 0:
            raise ValueError("tap_s must be positive")
        if self.timing.retap_gap_s < 0:
            raise ValueError("retap_gap_s cannot be negative")
        if self.timing.tap_s > self.timing.max_action_s:
            raise ValueError("tap_s exceeds max_action_s")
        if self.timing.tap_s + self.timing.retap_gap_s > self.timing.max_action_s:
            raise ValueError("tap_s + retap_gap_s exceeds max_action_s")
        if self.timing.e_combo_pre_s < 0:
            raise ValueError("e_combo_pre_s cannot be negative")
        if self.timing.e_combo_number_s <= 0:
            raise ValueError("e_combo_number_s must be positive")
        if self.timing.e_combo_release_settle_s < 0:
            raise ValueError("e_combo_release_settle_s cannot be negative")
        if (
            self.timing.e_combo_pre_s
            + self.timing.e_combo_number_s
            + self.timing.e_combo_release_settle_s
            + self.timing.retap_gap_s
            > self.timing.max_action_s
        ):
            raise ValueError("neutralized E+number combo timing exceeds max_action_s")

    def _planned_pulse_s(self, spec: ActionSpec) -> float:
        max_pulse = 0.0
        for logical, op in (
            ("space", spec.space),
            ("heavy", spec.heavy),
            ("guard", spec.guard),
            ("skill", spec.skill),
        ):
            if op == "TAP":
                max_pulse = max(
                    max_pulse,
                    self.timing.tap_s + (self.timing.retap_gap_s if logical in self.held_logical else 0.0),
                )
        for op in (spec.light, spec.jump, spec.crouch, spec.drink, spec.spell):
            if op == "TAP":
                max_pulse = max(max_pulse, self.timing.tap_s)
        if spec.item4 == "TAP":
            combo_s = (
                self.timing.e_combo_pre_s
                + self.timing.e_combo_number_s
                + self.timing.e_combo_release_settle_s
                + self.timing.retap_gap_s
            )
            max_pulse = max(
                max_pulse,
                combo_s,
            )
        return max_pulse

    def _apply_direction(self, direction: Direction) -> None:
        if direction == "KEEP":
            return
        desired = DIRECTION_MAP[direction]
        for logical in ("w", "a", "s", "d"):
            if logical in desired:
                self._press_logical(logical)
            else:
                self._release_logical(logical)

    def _apply_holdable(self, logical: str, op: Op) -> None:
        if op in ("KEEP", "-"):
            return
        if op == "HOLD":
            self._press_logical(logical)
            return
        if op == "RELEASE":
            self._release_logical(logical)
            return
        if op == "TAP":
            if logical in self.held_logical:
                self._release_logical(logical)
                time.sleep(self.timing.retap_gap_s)
            self._press_logical(logical)
            time.sleep(self.timing.tap_s)
            self._release_logical(logical)
            return
        raise ValueError(f"unknown operation {op!r}")

    def _tap_only(self, logical: str, op: Op) -> None:
        if op in ("-", "KEEP"):
            return
        if op != "TAP":
            raise ValueError(f"{logical} only supports TAP/-/KEEP, got {op}")
        self._press_logical(logical)
        time.sleep(self.timing.tap_s)
        self._release_logical(logical)

    def _tap_e_number(self, logical: str, op: Op, *, number: int) -> None:
        if op in ("-", "KEEP"):
            return
        if op != "TAP":
            raise ValueError(f"{logical} only supports TAP/-/KEEP, got {op}")
        e_key = keyboard.KeyCode.from_char("e")
        number_key = keyboard.KeyCode.from_char(str(number))
        self._release_logical("e", e_key)
        self._release_logical(logical, number_key)
        # Keep E+number well below one 50ms tick. If E is released too close to
        # a later combat key, Elden Ring may read that key as an E-combo.
        self._press_logical("e", e_key)
        try:
            time.sleep(self.timing.e_combo_pre_s)
            self._press_logical(logical, number_key)
            time.sleep(self.timing.e_combo_number_s)
        finally:
            self._release_logical(logical, number_key)
            self._release_logical("e", e_key)
            time.sleep(self.timing.e_combo_release_settle_s)

    def _item4_releases_held_e_combo_sensitive_input(self, spec: ActionSpec) -> bool:
        return spec.item4 == "TAP"

    def _press_logical(self, logical: str, key: object | None = None) -> None:
        with self._input_lock:
            if logical in self.held_logical:
                return
            key = key if key is not None else LOGICAL_KEYS[logical]
            self._press(key)
            self.held_logical.add(logical)
            self.held_since[logical] = time.perf_counter()

    def _release_logical(self, logical: str, key: object | None = None) -> None:
        with self._input_lock:
            key = key if key is not None else LOGICAL_KEYS.get(logical)
            if key is None:
                return
            self._release(key)
            self.held_logical.discard(logical)
            self.held_since.pop(logical, None)

    def _press(self, key: object) -> None:
        with self._input_lock:
            if not self._inputs_permitted:
                raise RuntimeError("inputs disabled by safety controller")
            if isinstance(key, mouse.Button):
                self.mouse.press(key)
            else:
                self.keyboard.press(key)

    def _release(self, key: object) -> None:
        with self._input_lock:
            if isinstance(key, mouse.Button):
                self.mouse.release(key)
            else:
                self.keyboard.release(key)


def find_game_window() -> int:
    matches: list[int] = []

    def callback(hwnd: int, _: object) -> bool:
        if win32gui.IsWindowVisible(hwnd) and "ELDEN RING" in win32gui.GetWindowText(hwnd).upper():
            matches.append(hwnd)
        return True

    win32gui.EnumWindows(callback, None)
    if not matches:
        raise RuntimeError("ELDEN RING window not found")
    return matches[0]


def focus_game_window(*, move_cursor: bool = False, settle_s: float = 0.15) -> int:
    """Bring Elden Ring to foreground and optionally move the cursor inside it.

    Windows sometimes refuses a simple SetForegroundWindow call after the user
    clicked the console.  Attaching input threads plus the short Alt-key nudge
    makes this reliable enough for manual action verification.
    """

    hwnd = find_game_window()
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

    current_thread = win32api.GetCurrentThreadId()
    foreground = win32gui.GetForegroundWindow()
    target_thread, _ = win32process.GetWindowThreadProcessId(hwnd)
    foreground_thread, _ = win32process.GetWindowThreadProcessId(foreground) if foreground else (0, 0)
    attached: list[int] = []
    for thread_id in {target_thread, foreground_thread}:
        if thread_id and thread_id != current_thread:
            try:
                win32process.AttachThreadInput(current_thread, thread_id, True)
                attached.append(thread_id)
            except Exception:
                pass

    try:
        try:
            win32gui.BringWindowToTop(hwnd)
        except Exception:
            pass
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
        try:
            win32gui.SetActiveWindow(hwnd)
            win32gui.SetFocus(hwnd)
        except Exception:
            pass
    finally:
        for thread_id in attached:
            try:
                win32process.AttachThreadInput(current_thread, thread_id, False)
            except Exception:
                pass

    if win32gui.GetForegroundWindow() != hwnd:
        win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
        try:
            try:
                win32gui.SetForegroundWindow(hwnd)
            except Exception:
                pass
        finally:
            win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)

    if move_cursor:
        _move_cursor_inside_game_window(hwnd)

    time.sleep(settle_s)
    return hwnd


def _move_cursor_inside_game_window(hwnd: int) -> None:
    """Move the cursor when Windows permits it, without weakening focus safety.

    A long model prewarm can outlive the launcher process that originally
    received interactive-desktop cursor permission.  In that case Windows may
    reject ``SetCursorPos`` even though the game window was successfully brought
    to the foreground.  Keyboard/mouse injection remains valid for the already
    focused game, so only that exact case is safe to tolerate.  If focus did not
    succeed, keep failing closed.
    """

    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    x = (left + right) // 2
    y = (top + bottom) // 2
    target = (
        (x, y)
        if _point_in_virtual_desktop(x, y)
        else _virtual_desktop_center()
    )
    try:
        win32api.SetCursorPos(target)
    except Exception:
        if win32gui.GetForegroundWindow() != hwnd:
            raise


def _point_in_virtual_desktop(x: int, y: int) -> bool:
    left = win32api.GetSystemMetrics(76)
    top = win32api.GetSystemMetrics(77)
    width = win32api.GetSystemMetrics(78)
    height = win32api.GetSystemMetrics(79)
    return left <= x < left + width and top <= y < top + height


def _virtual_desktop_center() -> tuple[int, int]:
    left = win32api.GetSystemMetrics(76)
    top = win32api.GetSystemMetrics(77)
    width = win32api.GetSystemMetrics(78)
    height = win32api.GetSystemMetrics(79)
    return (left + width // 2, top + height // 2)
