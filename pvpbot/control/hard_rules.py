from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Callable, Iterable

from pynput import keyboard, mouse
import win32api
import win32con

from pvpbot.input.action_executor import focus_game_window
from pvpbot.memory.elden_ring import CharacterMemorySnapshot, EldenRingMemoryReader


DEATH_ANIMATION_ID = 60502
INVALID_USE_ANIMATION_ID = 50050
DEFAULT_STILL_ANIMATION_IDS = frozenset({10000000})
RESET_ITEM_ANIMATION_IDS = {
    1: 55200,
    2: 50210,
    3: 50180,
}
RELOCK_HORIZONTAL_SWEEPS = (
    (0, 0),
    (180, 0),
    (-360, 0),
    (560, 0),
    (-760, 0),
    (1040, 0),
    (-1320, 0),
    (1660, 0),
    (-2020, 0),
    (2420, 0),
    (-2860, 0),
)
RELOCK_VERTICAL_SWEEPS = (
    (900, -160),
    (-900, -160),
    (900, 160),
    (-900, 160),
    (1800, -200),
    (-1800, -200),
    (1800, 200),
    (-1800, 200),
    (2800, -240),
    (-2800, -240),
    (2800, 240),
    (-2800, 240),
    (3600, -280),
    (-3600, -280),
    (3600, 280),
    (-3600, 280),
    (0, -320),
    (0, 320),
)


def relock_movement_schedule(
    *, aw_cycles: int = 5, w_hold_s: float = 1.0, a_hold_s: float = 0.65
) -> tuple[tuple[str, float], ...]:
    """Return the verified W then five A/W search movements."""

    schedule: list[tuple[str, float]] = [("w", float(w_hold_s))]
    for _ in range(max(0, int(aw_cycles))):
        schedule.extend((("a", float(a_hold_s)), ("w", float(w_hold_s))))
    return tuple(schedule)


@dataclass(frozen=True)
class PairSnapshot:
    self_state: CharacterMemorySnapshot
    enemy_state: CharacterMemorySnapshot


@dataclass(frozen=True)
class RelockResult:
    success: bool
    attempts: int
    lock_target_handle: int | None
    enemy_local_id: int | None
    attempt_log: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class AttackUntilDeathResult:
    death_role: str | None
    clicks_done: int
    enemy_hp: int | None


@dataclass(frozen=True)
class RoundResetResult:
    role: str
    relock: RelockResult | None
    item_steps: tuple[str, ...]


class DeathDetectedDuringRelock(RuntimeError):
    def __init__(
        self,
        pair: PairSnapshot,
        *,
        role: str | None = None,
        evidence: str | None = None,
    ) -> None:
        super().__init__("death/zero HP detected while acquiring lock")
        self.pair = pair
        self.role = role
        self.evidence = evidence


class HardRuleInput:
    """Keyboard/mouse inputs used only by hard-rule recovery flows."""

    def __init__(self) -> None:
        self.keyboard = keyboard.Controller()
        self.mouse = mouse.Controller()
        self._input_lock = threading.RLock()
        self._inputs_permitted = True
        self._held_since: dict[str, float] = {}

    def _press_keyboard(self, name: str, key: object) -> None:
        with self._input_lock:
            if not self._inputs_permitted:
                raise RuntimeError("inputs disabled by safety controller")
            self.keyboard.press(key)
            self._held_since[name] = time.perf_counter()

    @staticmethod
    def _keyboard_name(key: object) -> str:
        char = getattr(key, "char", None)
        if char:
            return str(char).lower()
        return str(key)

    def _release_keyboard(self, name: str, key: object) -> None:
        with self._input_lock:
            try:
                self.keyboard.release(key)
            finally:
                self._held_since.pop(name, None)

    def _press_mouse(self, name: str, button: object) -> None:
        with self._input_lock:
            if not self._inputs_permitted:
                raise RuntimeError("inputs disabled by safety controller")
            self.mouse.press(button)
            self._held_since[name] = time.perf_counter()

    def _release_mouse(self, name: str, button: object) -> None:
        with self._input_lock:
            try:
                self.mouse.release(button)
            finally:
                self._held_since.pop(name, None)

    @property
    def held_snapshot(self) -> dict[str, float]:
        with self._input_lock:
            return dict(self._held_since)

    @property
    def inputs_permitted(self) -> bool:
        with self._input_lock:
            return bool(self._inputs_permitted)

    def disable_inputs(self) -> None:
        with self._input_lock:
            self._inputs_permitted = False
            self.release_all()

    def enable_inputs(self) -> None:
        with self._input_lock:
            self._inputs_permitted = True

    def release_all(self) -> None:
        for name, key in (
            ("w", keyboard.KeyCode.from_char("w")),
            ("a", keyboard.KeyCode.from_char("a")),
            ("s", keyboard.KeyCode.from_char("s")),
            ("d", keyboard.KeyCode.from_char("d")),
            ("space", keyboard.Key.space),
            ("shift", keyboard.Key.shift),
            ("heavy", keyboard.Key.left),
            ("skill", keyboard.Key.right),
            ("e", keyboard.KeyCode.from_char("e")),
            ("q", keyboard.KeyCode.from_char("q")),
            ("r", keyboard.KeyCode.from_char("r")),
            ("f", keyboard.KeyCode.from_char("f")),
            ("1", keyboard.KeyCode.from_char("1")),
            ("2", keyboard.KeyCode.from_char("2")),
            ("3", keyboard.KeyCode.from_char("3")),
            ("4", keyboard.KeyCode.from_char("4")),
        ):
            try:
                self._release_keyboard(self._keyboard_name(key), key)
            except Exception:
                pass
        for name, button in (
            ("mouse_left", mouse.Button.left),
            ("mouse_right", mouse.Button.right),
        ):
            try:
                self._release_mouse(name, button)
            except Exception:
                pass

    def tap_key(self, key: keyboard.Key | keyboard.KeyCode, *, hold_s: float = 0.08) -> None:
        name = self._keyboard_name(key)
        self._press_keyboard(name, key)
        try:
            time.sleep(hold_s)
        finally:
            self._release_keyboard(name, key)

    def tap_q(self) -> None:
        self.tap_key(keyboard.KeyCode.from_char("q"), hold_s=0.08)

    def use_e_number(
        self,
        number: int,
        *,
        e_pre_s: float = 0.12,
        number_hold_s: float = 0.08,
        e_post_s: float = 0.18,
    ) -> None:
        """Human-like E+number item input using the main keyboard number row."""

        if number not in (1, 2, 3):
            raise ValueError(f"supported hard-rule item slots are 1/2/3, got {number}")
        e_key = keyboard.KeyCode.from_char("e")
        n_key = keyboard.KeyCode.from_char(str(number))
        e_name = self._keyboard_name(e_key)
        number_name = self._keyboard_name(n_key)
        self._press_keyboard(e_name, e_key)
        try:
            time.sleep(e_pre_s)
            self._press_keyboard(number_name, n_key)
            try:
                time.sleep(number_hold_s)
            finally:
                self._release_keyboard(number_name, n_key)
            time.sleep(e_post_s)
        finally:
            self._release_keyboard(e_name, e_key)

    def mouse_sweep(self, dx: int, dy: int = 0) -> None:
        with self._input_lock:
            if not self._inputs_permitted:
                raise RuntimeError("inputs disabled by safety controller")
            win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, dx, dy, 0, 0)

    def step_forward(self, *, hold_s: float = 0.90) -> None:
        """Walk forward before another relock sweep when the target is off camera."""

        w_key = keyboard.KeyCode.from_char("w")
        name = self._keyboard_name(w_key)
        self._press_keyboard(name, w_key)
        try:
            time.sleep(hold_s)
        finally:
            self._release_keyboard(name, w_key)

    def step_left(self, *, hold_s: float = 0.65) -> None:
        """Move left before repeating the complete relock camera search."""

        a_key = keyboard.KeyCode.from_char("a")
        name = self._keyboard_name(a_key)
        self._press_keyboard(name, a_key)
        try:
            time.sleep(hold_s)
        finally:
            self._release_keyboard(name, a_key)

    def tap_left(self, *, hold_s: float = 0.04) -> None:
        self._press_mouse("mouse_left", mouse.Button.left)
        try:
            time.sleep(hold_s)
        finally:
            self._release_mouse("mouse_left", mouse.Button.left)

    def spam_left_clicks(self, *, clicks: int, hold_s: float = 0.04, interval_s: float = 0.35) -> None:
        for _ in range(clicks):
            self.tap_left(hold_s=hold_s)
            time.sleep(interval_s)


class HardRuleController:
    """Highest-priority controller for death reset and lock recovery.

    Policy actions must be paused while this controller is active.  This is
    stronger than an action mask: it owns the keyboard/mouse until the arena is
    back in a valid fighting state.
    """

    def __init__(
        self,
        reader: EldenRingMemoryReader,
        *,
        self_slot: int = 0,
        enemy_slot: int = 1,
        still_animation_ids: Iterable[int] = DEFAULT_STILL_ANIMATION_IDS,
        focus_callback: Callable[..., object] | None = None,
    ) -> None:
        self.reader = reader
        self.self_slot = self_slot
        self.enemy_slot = enemy_slot
        self.input = HardRuleInput()
        self.still_animation_ids = frozenset(still_animation_ids)
        # PVPBOT 2.0 injects its short input-owner guard here. Focus can issue
        # an ALT fallback and must therefore obey stop just like other input.
        self._focus_callback = focus_callback or focus_game_window

    def _focus_window(self) -> None:
        if not self.input.inputs_permitted:
            raise RuntimeError("inputs disabled before maintenance focus")
        self._focus_callback(move_cursor=True, settle_s=0.05)

    def read_pair(self) -> PairSnapshot:
        return PairSnapshot(
            self_state=self.reader.read_slot(self.self_slot),
            enemy_state=self.reader.read_slot(self.enemy_slot),
        )

    def locked_on_enemy(self) -> bool:
        pair = self.read_pair()
        return (
            pair.self_state.lock_target_handle is not None
            and pair.enemy_state.local_id is not None
            and pair.self_state.lock_target_handle == pair.enemy_state.local_id
        )

    def lock_debug_snapshot(self) -> dict[str, object]:
        """Return a diagnostic map of which slot the local lock handle targets.

        This does not change hard-rule behavior.  It is intentionally used only
        in logs/tests so a future "visually locked but not accepted" case can
        be resolved by checking whether the configured enemy slot, the locked
        target slot, or the local controlled slot is wrong.
        """

        slots: list[CharacterMemorySnapshot] = []
        for slot in range(6):
            slots.append(self.reader.read_slot(slot))
        local_id_to_slot = {
            snapshot.local_id: snapshot.slot
            for snapshot in slots
            if snapshot.local_id is not None
        }
        self_state = slots[self.self_slot] if 0 <= self.self_slot < len(slots) else self.reader.read_slot(self.self_slot)
        enemy_state = (
            slots[self.enemy_slot]
            if 0 <= self.enemy_slot < len(slots)
            else self.reader.read_slot(self.enemy_slot)
        )
        target_slot = (
            local_id_to_slot.get(self_state.lock_target_handle)
            if self_state.lock_target_handle is not None
            else None
        )
        return {
            "self_slot": self.self_slot,
            "enemy_slot": self.enemy_slot,
            "self_name": self_state.name,
            "enemy_name": enemy_state.name,
            "self_valid": self_state.valid,
            "enemy_valid": enemy_state.valid,
            "self_lock_target_handle": _hex_or_none(self_state.lock_target_handle),
            "enemy_local_id": _hex_or_none(enemy_state.local_id),
            "self_lock_target_slot": target_slot,
            "configured_enemy_is_locked_target": target_slot == self.enemy_slot,
            "slots": [
                {
                    "slot": snapshot.slot,
                    "valid": snapshot.valid,
                    "name": snapshot.name,
                    "hp": snapshot.hp,
                    "local_id": _hex_or_none(snapshot.local_id),
                    "lock_target_handle": _hex_or_none(snapshot.lock_target_handle),
                    "lock_target_slot": (
                        local_id_to_slot.get(snapshot.lock_target_handle)
                        if snapshot.lock_target_handle is not None
                        else None
                    ),
                }
                for snapshot in slots
            ],
        }

    def death_role(self) -> str | None:
        pair = self.read_pair()
        self_dead = is_death_or_zero_hp(pair.self_state)
        enemy_dead = is_death_or_zero_hp(pair.enemy_state)
        if self_dead and enemy_dead:
            return "both_dead"
        if self_dead:
            return "self_dead"
        if enemy_dead:
            return "enemy_dead"
        return None

    def wait_pair_ready(self, *, timeout_s: float = 30.0, stable_s: float = 0.8) -> PairSnapshot:
        """Wait until neither side is in death animation and both are still."""

        deadline = time.perf_counter() + timeout_s
        stable_started: float | None = None
        last_signature: tuple[object, ...] | None = None
        last_pair: PairSnapshot | None = None

        while time.perf_counter() < deadline:
            pair = self.read_pair()
            if (
                not is_death_animation(pair.self_state)
                and not is_death_animation(pair.enemy_state)
                and is_still(pair.self_state, self.still_animation_ids)
                and is_still(pair.enemy_state, self.still_animation_ids)
            ):
                signature = pair_signature(pair)
                if signature == last_signature:
                    stable_started = stable_started if stable_started is not None else time.perf_counter()
                    if time.perf_counter() - stable_started >= stable_s:
                        return pair
                else:
                    stable_started = time.perf_counter()
                    last_signature = signature
            else:
                stable_started = None
                last_signature = None
            last_pair = pair
            time.sleep(0.05)

        raise TimeoutError(f"pair did not become ready in {timeout_s}s; last={last_pair}")

    def wait_death_over(
        self,
        *,
        timeout_s: float = 30.0,
        require_animation_cycle: bool = False,
        ignore_zero_hp: bool = False,
    ) -> PairSnapshot:
        """Wait until the current death sequence is safely over.

        When death reset is triggered by HP reaching zero, the 60502 animation
        can arrive a few samples later.  With require_animation_cycle=True, do
        not return during that pre-animation gap; wait until a death animation
        has appeared and then disappeared.
        With ignore_zero_hp=True, HP<=0 is only an entry signal; the wait only
        blocks on an already-active 60502 animation and does not wait for a
        future 60502 to appear.
        """

        deadline = time.perf_counter() + timeout_s
        last_pair: PairSnapshot | None = None
        saw_death_signal = False
        saw_death_animation = False

        while time.perf_counter() < deadline:
            pair = self.read_pair()
            death_animation_active = (
                is_death_animation(pair.self_state) or is_death_animation(pair.enemy_state)
            )
            death_or_zero_active = False if ignore_zero_hp else pair_has_death_or_zero_hp(pair)
            saw_death_signal = saw_death_signal or death_or_zero_active
            saw_death_animation = saw_death_animation or death_animation_active
            if not death_animation_active and not death_or_zero_active:
                if not require_animation_cycle or saw_death_animation or not saw_death_signal:
                    return pair
            last_pair = pair
            time.sleep(0.05)

        raise TimeoutError(f"death animation did not end in {timeout_s}s; last={last_pair}")

    def wait_self_still(self, *, timeout_s: float = 12.0, stable_s: float = 0.45) -> CharacterMemorySnapshot:
        deadline = time.perf_counter() + timeout_s
        stable_started: float | None = None
        last_signature: tuple[object, ...] | None = None
        last_state: CharacterMemorySnapshot | None = None

        while time.perf_counter() < deadline:
            state = self.reader.read_slot(self.self_slot)
            if not is_death_animation(state) and is_still(state, self.still_animation_ids):
                signature = slot_signature(state)
                if signature == last_signature:
                    stable_started = stable_started if stable_started is not None else time.perf_counter()
                    if time.perf_counter() - stable_started >= stable_s:
                        return state
                else:
                    stable_started = time.perf_counter()
                    last_signature = signature
            else:
                stable_started = None
                last_signature = None
            last_state = state
            time.sleep(0.05)

        raise TimeoutError(f"self slot did not become still in {timeout_s}s; last={last_state}")

    def acquire_correct_lock(
        self,
        *,
        attempts: int = 36,
        settle_s: float = 0.18,
        skip_forward_attempt: bool = False,
        abort_on_death: bool = False,
        forward_attempts: int = 7,
        forward_hold_s: float = 0.90,
        lock_stable_s: float = 0.45,
        death_reference_pair: PairSnapshot | None = None,
        external_death_probe: (
            Callable[[], tuple[str | None, str | None] | None] | None
        ) = None,
    ) -> RelockResult:
        self._focus_window()
        self.input.release_all()
        last_pair = self.read_pair()
        # Keep the caller-owned lock-loss frame so zero HP, 60502, or a fresh
        # residual-to-full edge can preempt relock. The in-game low-HP recovery
        # buff restores only 20% and therefore cannot produce known full HP.
        death_previous_pair = death_reference_pair or last_pair
        detected_death_role: str | None = None
        detected_death_evidence: str | None = None
        attempt_log: list[dict[str, object]] = []

        def death_during_relock(pair: PairSnapshot) -> bool:
            """Keep death-edge history while Q/mouse relock blocks the agent loop."""

            nonlocal death_previous_pair
            nonlocal detected_death_role
            nonlocal detected_death_evidence

            self_evidence = death_evidence_kind(
                pair.self_state,
                previous_state=death_previous_pair.self_state,
            )
            enemy_evidence = death_evidence_kind(
                pair.enemy_state,
                previous_state=death_previous_pair.enemy_state,
            )
            self_dead = is_death_or_zero_hp(
                pair.self_state,
                previous_state=death_previous_pair.self_state,
            )
            enemy_dead = is_death_or_zero_hp(
                pair.enemy_state,
                previous_state=death_previous_pair.enemy_state,
            )
            death_previous_pair = pair
            if self_dead and enemy_dead:
                detected_death_role = "both_dead"
                detected_death_evidence = (
                    f"self:{self_evidence};enemy:{enemy_evidence}"
                )
            elif self_dead:
                detected_death_role = "self_dead"
                detected_death_evidence = f"self:{self_evidence}"
            elif enemy_dead:
                detected_death_role = "enemy_dead"
                detected_death_evidence = f"enemy:{enemy_evidence}"
            else:
                detected_death_role = None
                detected_death_evidence = None
            return bool(self_dead or enemy_dead)

        def raise_if_death(pair: PairSnapshot) -> None:
            if not abort_on_death:
                return
            if death_during_relock(pair):
                self.input.release_all()
                raise DeathDetectedDuringRelock(
                    pair,
                    role=detected_death_role,
                    evidence=detected_death_evidence,
                )
            if external_death_probe is None:
                return
            external = external_death_probe()
            if external is None:
                return
            external_role, external_evidence = external
            self.input.release_all()
            raise DeathDetectedDuringRelock(
                pair,
                role=external_role,
                evidence=external_evidence,
            )

        raise_if_death(last_pair)

        def lock_stays_correct() -> bool:
            nonlocal last_pair
            deadline = time.perf_counter() + max(0.0, float(lock_stable_s))
            while time.perf_counter() < deadline:
                pair = self.read_pair()
                last_pair = pair
                raise_if_death(pair)
                if not (
                    pair.enemy_state.local_id is not None
                    and pair.self_state.lock_target_handle
                    == pair.enemy_state.local_id
                ):
                    return False
                time.sleep(0.05)
            pair = self.read_pair()
            last_pair = pair
            raise_if_death(pair)
            return bool(
                pair.enemy_state.local_id is not None
                and pair.self_state.lock_target_handle == pair.enemy_state.local_id
            )

        # Verified in-game against the 67-attempt failure captured in
        # runs/v2/xiaoci/20260714_050158/events.ndjson. Candidate evidence is
        # under captures/hard_rule_tests/relock_candidate_aw_20260714_*.
        def scan(phase: str) -> RelockResult | None:
            nonlocal last_pair
            pattern = (*RELOCK_HORIZONTAL_SWEEPS, *RELOCK_VERTICAL_SWEEPS)
            if skip_forward_attempt and not attempt_log:
                pattern = pattern[1:]
            for dx, dy in pattern[: max(1, int(attempts))]:
                pair = self.read_pair()
                last_pair = pair
                raise_if_death(pair)
                if (
                    pair.enemy_state.local_id is not None
                    and pair.self_state.lock_target_handle == pair.enemy_state.local_id
                ):
                    if lock_stays_correct():
                        return RelockResult(
                            True,
                            len(attempt_log),
                            pair.self_state.lock_target_handle,
                            pair.enemy_state.local_id,
                            tuple(attempt_log),
                        )
                before_lock = pair.self_state.lock_target_handle
                if before_lock is not None and before_lock != pair.enemy_state.local_id:
                    self.input.tap_q()
                    time.sleep(settle_s)
                if dx or dy:
                    self.input.mouse_sweep(dx, dy)
                    time.sleep(0.08)
                self.input.tap_q()
                time.sleep(settle_s)
                after_pair = self.read_pair()
                last_pair = after_pair
                raise_if_death(after_pair)
                locked_once = bool(
                    after_pair.enemy_state.local_id is not None
                    and after_pair.self_state.lock_target_handle
                    == after_pair.enemy_state.local_id
                )
                success = bool(locked_once and lock_stays_correct())
                attempt_log.append(
                    {
                        "attempt": len(attempt_log) + 1,
                        "phase": phase,
                        "dx": dx,
                        "dy": dy,
                        "before_lock": (
                            hex(before_lock) if before_lock is not None else None
                        ),
                        "after_lock": (
                            hex(after_pair.self_state.lock_target_handle)
                            if after_pair.self_state.lock_target_handle is not None
                            else None
                        ),
                        "enemy_local_id": (
                            hex(after_pair.enemy_state.local_id)
                            if after_pair.enemy_state.local_id is not None
                            else None
                        ),
                        "success": success,
                        "transient_lock": bool(locked_once and not success),
                    }
                )
                if success:
                    return RelockResult(
                        True,
                        len(attempt_log),
                        after_pair.self_state.lock_target_handle,
                        after_pair.enemy_state.local_id,
                        tuple(attempt_log),
                    )
            return None

        result = scan("initial_mouse_search")
        if result is not None:
            return result

        for movement_index, (direction, hold_s) in enumerate(
            relock_movement_schedule(
                aw_cycles=5,
                w_hold_s=max(1.0, float(forward_hold_s)),
                a_hold_s=0.65,
            ),
            start=1,
        ):
            self.input.release_all()
            last_pair = self.read_pair()
            raise_if_death(last_pair)
            if direction == "w":
                self.input.step_forward(hold_s=hold_s)
            else:
                self.input.step_left(hold_s=hold_s)
            time.sleep(0.15)
            last_pair = self.read_pair()
            raise_if_death(last_pair)
            result = scan(f"movement_{movement_index}_{direction}_then_search")
            if result is not None:
                return result

        pair = last_pair
        self.input.release_all()
        return RelockResult(
            False,
            len(attempt_log),
            pair.self_state.lock_target_handle,
            pair.enemy_state.local_id,
            tuple(attempt_log),
        )

    def attack_until_death(
        self,
        *,
        max_clicks: int,
        hold_s: float = 0.04,
        interval_s: float = 0.35,
        poll_s: float = 0.05,
    ) -> AttackUntilDeathResult:
        """Tap left repeatedly, but stop immediately once any death is detected."""

        for click_index in range(1, max_clicks + 1):
            role = self.death_role()
            if role is not None:
                self.input.release_all()
                pair = self.read_pair()
                return AttackUntilDeathResult(role, click_index - 1, pair.enemy_state.hp)

            self.input.tap_left(hold_s=hold_s)
            deadline = time.perf_counter() + interval_s
            while time.perf_counter() < deadline:
                role = self.death_role()
                if role is not None:
                    self.input.release_all()
                    pair = self.read_pair()
                    return AttackUntilDeathResult(role, click_index, pair.enemy_state.hp)
                time.sleep(poll_s)

        pair = self.read_pair()
        return AttackUntilDeathResult(self.death_role(), max_clicks, pair.enemy_state.hp)

    def use_reset_items(
        self,
        *,
        slots: tuple[int, ...] = (1, 2, 3),
        post_item_s: float = 0.2,
        animation_timeout_s: float = 1.4,
        animation_end_timeout_s: float = 5.0,
        max_attempts_per_slot: int = 3,
    ) -> tuple[str, ...]:
        self._focus_window()
        completed: list[str] = []
        for slot in slots:
            if not self.input.inputs_permitted:
                raise RuntimeError("inputs disabled by safety controller")
            expected_animation = RESET_ITEM_ANIMATION_IDS[slot]
            completed_cycle = False
            invalid_e3_attempts = 0
            for attempt in range(1, max_attempts_per_slot + 1):
                self.input.release_all()
                time.sleep(0.15)
                self.input.use_e_number(slot)
                observed = set()
                if self.wait_self_animation_cycle(
                    expected_animation,
                    appear_timeout_s=animation_timeout_s,
                    end_timeout_s=animation_end_timeout_s,
                    observed=observed,
                ):
                    completed.append(f"E+{slot}")
                    completed_cycle = True
                    break
                if slot == 3 and INVALID_USE_ANIMATION_ID in observed and expected_animation not in observed:
                    invalid_e3_attempts += 1
                    if invalid_e3_attempts >= 2:
                        raise TimeoutError(
                            f"E+3 did not show and finish animation_a={expected_animation}; "
                            "repeated_reset_item_reentry_required: confirmed_invalid_use_50050")
                time.sleep(0.25)
            if not completed_cycle:
                raise TimeoutError(f"E+{slot} did not show and finish animation_a={expected_animation}")
            time.sleep(post_item_s)
        return tuple(completed)

    def wait_self_animation_cycle(
        self,
        animation_id: int,
        *,
        appear_timeout_s: float = 1.4,
        end_timeout_s: float = 5.0,
        observed: set[int] | None = None,
    ) -> bool:
        appear_deadline = time.perf_counter() + appear_timeout_s
        invalid_use_since = None
        last_invalid_use_at = None
        while time.perf_counter() < appear_deadline:
            if not self.input.inputs_permitted:
                raise RuntimeError("inputs disabled by safety controller")
            state = self.reader.read_slot(self.self_slot)
            if observed is not None:
                if state.valid and state.animation_a == state.animation_b == INVALID_USE_ANIMATION_ID:
                    last_invalid_use_at = time.perf_counter()
                    if invalid_use_since is None:
                        invalid_use_since = last_invalid_use_at
                else:
                    invalid_use_since = None
            if state.animation_a == animation_id:
                if observed is not None:
                    observed.add(animation_id)
                end_deadline = time.perf_counter() + end_timeout_s
                while time.perf_counter() < end_deadline:
                    if not self.input.inputs_permitted:
                        raise RuntimeError("inputs disabled by safety controller")
                    state = self.reader.read_slot(self.self_slot)
                    if state.animation_a != animation_id:
                        return True
                    time.sleep(0.03)
                return False
            time.sleep(0.03)
        # The previous input can still be visible just after issuing E+3. Only
        # receipt the refusal when it persists through the end of this attempt.
        if (observed is not None and invalid_use_since is not None and last_invalid_use_at is not None
                and last_invalid_use_at - invalid_use_since >= appear_timeout_s / 2):
            observed.add(INVALID_USE_ANIMATION_ID)
        return False

    def handle_death_reset(self, *, timeout_s: float = 45.0) -> RoundResetResult | None:
        role = self.death_role()
        if role is None:
            return None

        self.input.release_all()
        death_reset_started_at = time.perf_counter()
        self.wait_death_over(timeout_s=timeout_s, require_animation_cycle=True)
        relock_ready_at = death_reset_started_at + 2.0
        remaining = relock_ready_at - time.perf_counter()
        if remaining > 0.0:
            time.sleep(remaining)
        relock = self.acquire_correct_lock()
        if not relock.success:
            raise RuntimeError(f"failed to relock correct target after {relock.attempts} attempts")
        item_steps = self.use_reset_items(slots=(1, 2, 3))
        time.sleep(4.0)
        return RoundResetResult(role, relock, item_steps)


def is_death_animation(state: CharacterMemorySnapshot) -> bool:
    # animation_b leads animation_a by one or more samples in this build.
    # Death must preempt policy output at the first observable signal.
    return (
        state.animation_a == DEATH_ANIMATION_ID
        or state.animation_b == DEATH_ANIMATION_ID
    )


def is_full_hp_restore_edge(
    state: CharacterMemorySnapshot,
    previous_state: CharacterMemorySnapshot | None,
) -> bool:
    """Return a fresh residual-to-known-full edge for the same character.

    XiaoCi's low-HP recovery buff triggers below 30% and restores 20% max HP,
    so it cannot produce this edge. Requiring stable known maximum HP, positive
    previous HP, and stable local identity also rejects zero-to-full reset
    continuation and slot replacement.
    """

    if previous_state is None or state.hp is None or previous_state.hp is None:
        return False
    current_maximum = max(
        (
            int(value)
            for value in (state.max_hp, state.max_hp_alt, state.base_max_hp)
            if value is not None and int(value) > 0
        ),
        default=None,
    )
    previous_maximum = max(
        (
            int(value)
            for value in (
                previous_state.max_hp,
                previous_state.max_hp_alt,
                previous_state.base_max_hp,
            )
            if value is not None and int(value) > 0
        ),
        default=None,
    )
    if current_maximum is None or previous_maximum is None:
        return False
    if current_maximum != previous_maximum:
        return False
    if (
        state.local_id is not None
        and previous_state.local_id is not None
        and state.local_id != previous_state.local_id
    ):
        return False
    return bool(
        0 < int(previous_state.hp) < previous_maximum
        and int(state.hp) >= current_maximum
    )


def death_evidence_kind(
    state: CharacterMemorySnapshot,
    *,
    previous_state: CharacterMemorySnapshot | None = None,
) -> str | None:
    if state.hp is not None and state.hp <= 0:
        return "hp_zero"
    if is_full_hp_restore_edge(state, previous_state):
        return "residual_to_full_hp_edge"
    if is_death_or_zero_hp(state, previous_state=previous_state):
        return "death_animation_60502"
    return None


def is_death_or_zero_hp(
    state: CharacterMemorySnapshot,
    *,
    previous_state: CharacterMemorySnapshot | None = None,
) -> bool:
    """True when policy output must stop immediately for a round death.

    HP can hit zero a few samples before the 60502 death animation reaches
    animation_a.  Use this for *entering* death reset and for aborting relock.
    Waiting for death to finish still uses is_death_animation(), because the
    reset flow must not resume just because the mod has already restored HP.

    A fresh positive residual-to-known-full edge for the same character is also
    death evidence even when 60502 was missed. The low-HP recovery buff cannot
    create it because it restores only 20% max HP. Zero-to-full is not a second
    edge because zero already entered the same death transaction.

    After E+1/E+2/E+3 completes, either animation channel can briefly replay
    60502 even though memory already shows a fully restored character. That is
    a stale reset animation, not a new death. A full-HP 60502 is accepted only
    when the immediately previous frame was partial and not already a death
    animation. Reset-item E1 remains non-evidence.
    """

    if state.hp is not None and state.hp <= 0:
        return True
    if is_full_hp_restore_edge(state, previous_state):
        return True
    if not is_death_animation(state):
        return False

    maximum_hp_candidates = (
        state.max_hp,
        state.max_hp_alt,
        state.base_max_hp,
    )
    known_maximum_hp = max(
        (
            int(value)
            for value in maximum_hp_candidates
            if value is not None and int(value) > 0
        ),
        default=None,
    )
    if (
        state.hp is not None
        and known_maximum_hp is not None
        and int(state.hp) >= known_maximum_hp
    ):
        if previous_state is not None:
            previous_hp = previous_state.hp
            previous_maximum_hp = max(
                (
                    int(value)
                    for value in (
                        previous_state.max_hp,
                        previous_state.max_hp_alt,
                        previous_state.base_max_hp,
                    )
                    if value is not None and int(value) > 0
                ),
                default=None,
            )
            if (
                previous_hp is not None
                and previous_maximum_hp is not None
                and 0 < int(previous_hp) < previous_maximum_hp
                and not is_death_animation(previous_state)
            ):
                return True
        return False
    return True


def pair_has_death_or_zero_hp(pair: PairSnapshot) -> bool:
    return is_death_or_zero_hp(pair.self_state) or is_death_or_zero_hp(pair.enemy_state)


def is_still(state: CharacterMemorySnapshot, still_animation_ids: frozenset[int]) -> bool:
    return state.animation_a in still_animation_ids or state.animation_b in still_animation_ids


def slot_signature(state: CharacterMemorySnapshot) -> tuple[object, ...]:
    return (
        state.animation_a,
        state.animation_b,
        rounded_position(state.position_x),
        rounded_position(state.position_y),
        rounded_position(state.position_z),
    )


def pair_signature(pair: PairSnapshot) -> tuple[object, ...]:
    return (*slot_signature(pair.self_state), *slot_signature(pair.enemy_state))


def rounded_position(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, 2)


def _hex_or_none(value: int | None) -> str | None:
    return hex(value) if value is not None else None
