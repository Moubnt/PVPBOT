"""Pure, source-observed action masking for sprint turn-stumble prevention.

This module has no input-runtime dependency and never submits or relabels an
action.  Call :meth:`observe` with the exact source control snapshot used for a
policy observation, then apply :meth:`mask` before sampling that observation.
"""
from __future__ import annotations

import math
from copy import deepcopy

import numpy as np


# Must remain in the live public direction order, but is local data so importing
# the guard cannot construct an input runtime or acquire a Windows input mutex.
DIRECTIONS = ((), ("w",), ("a",), ("s",), ("d",), ("w", "a"),
              ("s", "a"), ("s", "d"), ("d", "w"))
_DIRECTION_BY_HELD = {frozenset(keys): index for index, keys in enumerate(DIRECTIONS)}
_RING = (1, 5, 2, 6, 3, 7, 4, 8)  # W, WA, A, SA, S, SD, D, DW
_NEIGHBORS = {direction: {_RING[(index - 1) % len(_RING)], direction, _RING[(index + 1) % len(_RING)]}
              for index, direction in enumerate(_RING)}
# Exact logical-key vocabulary exposed by LegacyInputBackend/InputRuntime via
# ActionExecutor.LOGICAL_KEYS. Non-movement keys are valid observations but do
# not take part in sprint-heading inference. Raw aliases such as ``q`` or
# ``ctrl`` are deliberately not accepted: the runtime does not expose them.
_RUNTIME_LOGICAL_KEYS = frozenset(("w", "a", "s", "d", "space", "light", "jump", "crouch",
                                   "heavy", "guard", "skill", "drink", "spell", "e", "item4"))
_MOVEMENT_KEYS = frozenset(("w", "a", "s", "d", "space"))
_TURN_SETTLE_SECONDS = .150


class SprintTurnGuard:
    """Permit only a held direction and its two 45-degree neighbours while sprinting.

    Distinct neutral source periods and at least 150 ms release the guard.
    A brief Space release retains the last sprint heading: physical inertia
    does not end with that key-up. Faster render samples or repeated IDs cannot
    shorten the measured clearance. Invalid sources fail closed to None.
    """

    def __init__(self, *, enabled: bool = False, neutral_frames: int = 3,
                 control_period_s: float = .05) -> None:
        if type(enabled) is not bool:
            raise ValueError("enabled must be boolean")
        if type(neutral_frames) is not int or neutral_frames < 1:
            raise ValueError("neutral_frames must be a positive integer")
        if (isinstance(control_period_s, bool) or not isinstance(control_period_s, (int, float))
                or not math.isfinite(control_period_s) or control_period_s <= 0):
            raise ValueError("control_period_s must be finite and positive")
        self.enabled = enabled
        self.neutral_frames = neutral_frames
        self.control_period_s = float(control_period_s)
        self.reset()

    def reset(self) -> None:
        self._reference_direction: int | None = None
        self._neutral_ticks = 0
        self._last_sample_id: str | None = None
        self._last_source_at: float | None = None
        self._neutral_anchor_at: float | None = None
        self._neutral_initial_credit = 0
        self._neutral_source_rows = 0
        self._running = False
        self._space_release_at: float | None = None
        self._fail_closed = False
        self._reason = "reset"
        self._pending_keys: tuple[str, ...] = ()
        self._last_mask_proof: dict | None = None

    def configuration(self) -> dict:
        return {"schema": "pvpbot2_sprint_turn_guard_v3", "enabled": self.enabled,
                "neutral_frames": self.neutral_frames, "control_period_s": self.control_period_s,
                "minimum_neutral_seconds": max(_TURN_SETTLE_SECONDS, self.neutral_frames * self.control_period_s),
                "space_release_guard_seconds": _TURN_SETTLE_SECONDS,
                "legacy_reference": {"observation_tick_ms": 50, "running_turn_guard_ms": 150},
                "directions": [list(keys) for keys in DIRECTIONS],
                "mechanism": "source_held_space_and_WASD_with_short_keyup_clearance; no_action_rewrite"}

    def observe(self, sample_id, now, state, *, control_available: bool) -> None:
        """Consume one source snapshot; repeated source IDs are idempotent."""
        if not self.enabled:
            self.reset()
            self._reason = "disabled"
            return
        if type(control_available) is not bool or control_available is False:
            self.reset()
            self._reason = "control_unavailable"
            return
        if not isinstance(sample_id, str) or not sample_id:
            self._fail("invalid_sample_id")
            return
        if sample_id == self._last_sample_id:
            self._reason = "duplicate_source_sample"
            return
        if (isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now)
                or (self._last_source_at is not None and now <= self._last_source_at)):
            self._fail("invalid_or_nonmonotonic_source_clock")
            return
        parsed = self._parse_state(state)
        if parsed is None:
            self._fail("malformed_or_opposing_held_keys")
            return
        held, pending, runtime_enabled = parsed
        self._last_sample_id, self._last_source_at = sample_id, float(now)
        self._pending_keys = pending
        if not runtime_enabled:
            self.reset()
            self._last_sample_id, self._last_source_at = sample_id, float(now)
            self._reason = "runtime_disabled"
            return
        self._running = "space" in held
        self._fail_closed = False
        direction = _DIRECTION_BY_HELD[frozenset((held & _MOVEMENT_KEYS) - {"space"})]
        if not self._running:
            if self._space_release_at is None and self._reference_direction is not None:
                # The first observed key-up is a conservative start, not the
                # last Space-down row or an inferred unobserved key event.
                self._space_release_at = float(now)
            if (self._space_release_at is None
                    or float(now) - self._space_release_at >= _TURN_SETTLE_SECONDS - 1e-9):
                self._reference_direction = None
                self._space_release_at = None
                self._neutral_ticks = 0
                self._neutral_anchor_at = float(now)
                self._neutral_initial_credit = 0
                self._neutral_source_rows = 0
                self._reason = "space_release_clearance_complete"
                return
        else:
            self._space_release_at = None
        if direction:
            if self._running:
                self._reference_direction = direction
            # During key-up clearance, walking must not overwrite the last
            # sprint heading and thereby authorize another large turn.
            self._neutral_ticks = 0
            self._neutral_anchor_at = float(now)
            self._neutral_initial_credit = 0
            self._neutral_source_rows = 0
            self._reason = "running_direction_observed" if self._running else "space_release_clearance_pending"
            return
        # Count from the last directional source, rather than from the prior
        # slightly-early render row. This admits .0499 jitter as one 50 ms
        # control tick, but needs three distinct neutral rows and never turns
        # a single long-gap row into several unobserved control ticks.
        if self._neutral_anchor_at is None:
            self._neutral_anchor_at = float(now)
            self._neutral_initial_credit = 1
            self._neutral_source_rows = 1
        else:
            self._neutral_source_rows += 1
        tolerance = min(.001, self.control_period_s * .02)
        elapsed_ticks = int(math.floor((float(now) - self._neutral_anchor_at + tolerance) / self.control_period_s))
        eligible = self._neutral_initial_credit + max(0, elapsed_ticks)
        self._neutral_ticks = min(self.neutral_frames, eligible, self._neutral_source_rows)
        if self._neutral_complete():
            # Clearance is final for this sprint heading. A later walking row
            # must not reset the counter and resurrect the already-cleared
            # reference while Space's separate key-up timer is still pending.
            self._reference_direction = None
            self._space_release_at = None
        self._reason = "neutral_control_tick" if self._neutral_ticks else "neutral_before_next_control_tick"

    def _neutral_complete(self) -> bool:
        if self._neutral_ticks < self.neutral_frames or self._neutral_anchor_at is None or self._last_source_at is None:
            return False
        tolerance = min(.001, self.control_period_s * .02)
        required = max(_TURN_SETTLE_SECONDS, self.neutral_frames * self.control_period_s)
        return self._last_source_at - self._neutral_anchor_at + tolerance >= required

    def mask(self, base_mask) -> np.ndarray:
        """Return a bool copy, changing only the nine-direction head."""
        base = np.asarray(base_mask)
        if base.shape != (16,) or base.dtype != np.bool_:
            raise ValueError("base_mask must be a bool [16] array")
        result = base.copy()
        proof = {"base_direction_legal": np.flatnonzero(base[:9]).astype(int).tolist(),
                 "guard_applied": False, "cadence_intersection_empty": False,
                 "none_injected": False}
        if not self.enabled:
            proof["reason"] = "disabled"
        elif self._fail_closed:
            result[:9] = False
            result[0] = True
            proof.update(guard_applied=True, reason=self._reason, allowed_directions=[0],
                         fail_closed=True)
        elif not self._running and self._space_release_at is None:
            proof["reason"] = self._reason
        elif self._neutral_complete():
            proof["reason"] = "neutral_release_complete"
        elif self._reference_direction is None:
            result[:9] = False
            result[0] = True
            proof.update(guard_applied=True, reason="no_running_reference_safe_none", allowed_directions=[0],
                         fail_closed=True)
        else:
            allowed = {0, *_NEIGHBORS[self._reference_direction]}
            result[:9] &= np.array([index in allowed for index in range(9)], dtype=bool)
            proof.update(guard_applied=True, reason="running_turn_limited" if self._running else "space_release_turn_limited",
                         allowed_directions=sorted(allowed))
            if not result[:9].any():
                result[:9] = False
                result[0] = True
                proof.update(cadence_intersection_empty=True, none_injected=True,
                             reason="cadence_intersection_empty_safe_none")
        self._last_mask_proof = proof
        return result

    def proof(self) -> dict:
        result = self.configuration()
        result.update(reference_direction=self._reference_direction, neutral_control_ticks=self._neutral_ticks,
                      running_space_held=self._running, fail_closed=self._fail_closed, reason=self._reason,
                      source_sample_id=self._last_sample_id, source_at=self._last_source_at,
                      neutral_anchor_at=self._neutral_anchor_at, neutral_source_rows=self._neutral_source_rows,
                      space_release_started_at=self._space_release_at,
                      space_release_pending=self._space_release_at is not None,
                      neutral_release_complete=self._neutral_complete(),
                      pending_keys=list(self._pending_keys), last_mask=deepcopy(self._last_mask_proof))
        return result

    def neutral_roll_direction(self) -> int | None:
        """Source-only opt-in for the executor's otherwise implicit W roll.

        Does not choose Roll or change a sampled action. The held reference is
        supplied only while W would violate this same observed turn rule.
        """
        if (not self.enabled or (not self._running and self._space_release_at is None) or self._fail_closed
                or self._reference_direction is None or self._neutral_complete()):
            return None
        return self._reference_direction if 1 not in _NEIGHBORS[self._reference_direction] else None

    def _fail(self, reason: str) -> None:
        self._reference_direction = None
        self._neutral_ticks = 0
        self._neutral_anchor_at = None
        self._neutral_initial_credit = 0
        self._neutral_source_rows = 0
        self._running = True
        self._space_release_at = None
        self._fail_closed = True
        self._reason = reason
        self._pending_keys = ()
        self._last_mask_proof = None

    @staticmethod
    def _parse_state(state):
        if not isinstance(state, dict) or "held" not in state or "pending" not in state:
            return None
        held, pending = state["held"], state["pending"]
        if not isinstance(held, (list, tuple, set, frozenset)) or not isinstance(pending, dict):
            return None
        if any(type(key) is not str or key not in _RUNTIME_LOGICAL_KEYS for key in held):
            return None
        held = set(held)
        if ("w" in held and "s" in held) or ("a" in held and "d" in held):
            return None
        if any(type(key) is not str or key not in _RUNTIME_LOGICAL_KEYS or type(value) is not str
               for key, value in pending.items()):
            return None
        runtime_enabled = state.get("enabled", True)
        if type(runtime_enabled) is not bool:
            return None
        return held, tuple(sorted(pending)), runtime_enabled
