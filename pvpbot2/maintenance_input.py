"""Audit adapter for the legacy HardRuleInput; no input or imports at import time."""

from __future__ import annotations

from functools import wraps
import threading
import time
from typing import Callable


class MaintenanceInputAudit:
    """Instrument an existing HardRuleInput without changing its key semantics.

    Attach before its first use. Methods still use the original input lock and
    disable flag. Runtime emergency_release must target input.disable_inputs.
    Drain records in the sampler/control loop and persist them with policy
    audit. No filesystem or networking runs on the input thread.

    Camera sweeps are audited here; focus_game_window's independent focus/ALT
    fallback is outside HardRuleInput and should be separately instrumented or
    reported by its caller. In-game animation remains execution confirmation.
    """

    def __init__(self, hard_rule_input: object, *, clock: Callable[[], float] = time.perf_counter) -> None:
        if getattr(hard_rule_input, "_pvpbot2_input_audit", None) is not None:
            raise ValueError("maintenance input is already audited")
        self.input = hard_rule_input
        self.clock = clock
        self._lock = threading.Lock()
        self._events: list[dict] = []
        self._sequence = 0
        self._originals = {}
        for name, device, operation in (
            ("_press_keyboard", "keyboard", "press"),
            ("_release_keyboard", "keyboard", "release"),
            ("_press_mouse", "mouse", "press"),
            ("_release_mouse", "mouse", "release"),
            ("mouse_sweep", "mouse", "move"),
        ):
            original = getattr(hard_rule_input, name)
            self._originals[name] = original
            setattr(hard_rule_input, name, self._wrap(original, device, operation))
        hard_rule_input._pvpbot2_input_audit = self

    def _wrap(self, original: Callable, device: str, operation: str) -> Callable:
        @wraps(original)
        def audited(*args, **kwargs):
            started = self.clock()
            error = None
            try:
                return original(*args, **kwargs)
            except BaseException as exc:
                error = f"{type(exc).__name__}:{exc}"
                raise
            finally:
                completed = self.clock()
                payload = {"source": "maintenance", "device": device, "operation": operation,
                           "started_monotonic": started, "completed_monotonic": completed,
                           "error": error, "held_after": sorted(self.input.held_snapshot)}
                if operation == "move":
                    payload.update(dx=args[0] if args else kwargs.get("dx"),
                                   dy=args[1] if len(args) > 1 else kwargs.get("dy", 0))
                else:
                    payload.update(key=args[0] if args else kwargs.get("name"),
                                   physical_key=str(args[1] if len(args) > 1 else
                                                    kwargs.get("key", kwargs.get("button"))))
                with self._lock:
                    self._sequence += 1
                    self._events.append({"maintenance_event_seq": self._sequence, **payload})
        return audited

    def drain_audit(self) -> list[dict]:
        with self._lock:
            result, self._events = self._events, []
            return result

    def detach(self) -> None:
        """Only detach after the owning maintenance thread has stopped."""
        for name, original in self._originals.items():
            setattr(self.input, name, original)
        self.input._pvpbot2_input_audit = None
