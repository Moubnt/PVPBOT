"""Pure audit state for one issued Light or Roll awaiting animation evidence.

Key release is deliberately outside this state machine.  A caller may use
``pending_tactic`` to mask new Light and Roll choices until observation closes
the transaction.  This module performs no I/O, masking, reward, or boundary
work.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from numbers import Integral, Real
import math


PHASE_RESTART_DROP_S = .025


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _animation_ids(name, values):
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of animation IDs")
    result = frozenset(values)
    if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0
           for value in result):
        raise ValueError(f"{name} must contain nonnegative integer animation IDs")
    return frozenset(int(value) for value in result)


def _clock(slot, source_at):
    """Return one reliable local internal clock, independently of public A/B."""
    if not isinstance(slot, Mapping) or slot.get("valid") is not True or not _finite(source_at):
        return None
    identifier = slot.get("animation_internal_id")
    elapsed = slot.get("animation_elapsed_seconds")
    duration = slot.get("animation_duration_seconds")
    stamp = slot.get("sample_ended", slot.get("read_ended"))
    if (slot.get("animation_clock_observed") is not True
            or slot.get("animation_clock_status") not in (None, "observed")
            or not isinstance(identifier, Integral) or isinstance(identifier, bool) or identifier < 0
            or not _finite(elapsed) or not _finite(duration) or not 0 <= elapsed < duration
            or not _finite(stamp) or not 0 <= source_at - stamp <= .1):
        return None
    return {"animation_id": int(identifier), "elapsed_s": float(elapsed),
            "duration_s": float(duration), "sample_ended": float(stamp)}


def _new_instance(previous, current):
    if previous is None or current is None:
        return None
    if current["animation_id"] != previous["animation_id"]:
        return "animation_id_entry"
    if current["elapsed_s"] + PHASE_RESTART_DROP_S < previous["elapsed_s"]:
        return "same_id_phase_restart"
    return None


class TacticConfirmation:
    """Track exactly one Light/Roll request until observed evidence or timeout."""

    def __init__(self, light_animation_ids, roll_animation_ids, hurt_animation_ids,
                 timeout_s=.35):
        self.light_animation_ids = _animation_ids("light_animation_ids", light_animation_ids)
        self.roll_animation_ids = _animation_ids("roll_animation_ids", roll_animation_ids)
        self.hurt_animation_ids = _animation_ids("hurt_animation_ids", hurt_animation_ids)
        if self.light_animation_ids & self.roll_animation_ids:
            raise ValueError("Light and Roll animation families must be disjoint")
        if self.hurt_animation_ids & (self.light_animation_ids | self.roll_animation_ids):
            raise ValueError("hurt animations must be disjoint from tactic animations")
        if not _finite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.timeout_s = float(timeout_s)
        self._pending = None
        self._last_source_at = None

    @property
    def pending_tactic(self):
        return None if self._pending is None else self._pending["tactic"]

    def snapshot(self):
        """Return detached state suitable for the existing pending observation/audit."""
        return {"pending": self._pending is not None,
                "pending_tactic": self.pending_tactic,
                "blocks_new_light_and_roll": self._pending is not None,
                "transaction": deepcopy(self._pending)}

    def submit(self, action_id, tactic, source_slot, source_at, submitted_at,
               expected_animation_id=None):
        if self._pending is not None:
            raise RuntimeError("a tactic confirmation transaction is already pending")
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a nonempty string")
        if not isinstance(tactic, Integral) or isinstance(tactic, bool) or int(tactic) not in (1, 2):
            raise ValueError("only Roll tactic=1 or Light tactic=2 may be submitted")
        if not _finite(source_at) or not _finite(submitted_at) or submitted_at < source_at:
            raise ValueError("source_at/submitted_at must be finite same-clock ordered times")
        if (expected_animation_id is not None
                and (not isinstance(expected_animation_id, Integral)
                     or isinstance(expected_animation_id, bool) or expected_animation_id < 0)):
            raise ValueError("expected_animation_id must be a nonnegative integer or None")
        source_clock = _clock(source_slot, source_at)
        self._pending = {
            "action_id": action_id.strip(), "tactic": int(tactic),
            "tactic_name": "roll" if int(tactic) == 1 else "light",
            "source_at": float(source_at), "submitted_at": float(submitted_at),
            "deadline_at": float(submitted_at) + self.timeout_s,
            "expected_animation_id": (None if expected_animation_id is None
                                      else int(expected_animation_id)),
            "source_clock": source_clock, "last_reliable_clock": source_clock,
            "source_clock_reliable": source_clock is not None,
        }
        self._last_source_at = float(source_at)
        return self._event("tactic_confirmation_started", source_at,
                           status="pending", result_clock=source_clock)

    def observe(self, slot, source_at, control_available=True):
        if not _finite(source_at):
            raise ValueError("source_at must be finite")
        source_at = float(source_at)
        if self._last_source_at is not None and source_at < self._last_source_at:
            raise ValueError("source observation time moved backward")
        self._last_source_at = source_at
        if self._pending is None:
            return []
        if type(control_available) is not bool:
            raise ValueError("control_available must be bool")
        if not control_available:
            return [self._finish("tactic_confirmation_cleared", source_at,
                                 status="cleared", reason="control_unavailable")]

        current = _clock(slot, source_at)
        previous = self._pending["last_reliable_clock"]
        onset = _new_instance(previous, current)
        if current is not None:
            self._pending["last_reliable_clock"] = current
        if onset is not None:
            identifier = current["animation_id"]
            family = (self.roll_animation_ids if self.pending_tactic == 1
                      else self.light_animation_ids)
            opposite = (self.light_animation_ids if self.pending_tactic == 1
                        else self.roll_animation_ids)
            if identifier in family:
                expected = self._pending["expected_animation_id"]
                mismatch = expected is not None and identifier != expected
                return [self._finish(
                    "tactic_confirmation_mismatch" if mismatch else "tactic_confirmed",
                    source_at, status="confirmed_family_expected_mismatch" if mismatch else "confirmed",
                    onset_kind=onset, result_clock=current, expected_match=not mismatch)]
            if (identifier in self.hurt_animation_ids or identifier in opposite
                    or self._death_observed(slot)):
                return [self._finish("tactic_interrupted_before_confirmation", source_at,
                                     status="interrupted_before_confirmation",
                                     onset_kind=onset, result_clock=current,
                                     reason=self._interrupt_reason(identifier, opposite, slot))]

        # A death flag/zero HP is decisive even if its animation clock is unknown.
        if self._death_observed(slot):
            return [self._finish("tactic_interrupted_before_confirmation", source_at,
                                 status="interrupted_before_confirmation", result_clock=current,
                                 reason="death_observed")]
        if source_at >= self._pending["deadline_at"]:
            return [self._finish("tactic_confirmation_timeout", source_at,
                                 status="unconfirmed_timeout", reason="unknown_not_rejection",
                                 result_clock=current)]
        return []

    def clear(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("clear reason must be a nonempty string")
        if self._pending is None:
            return None
        at = self._last_source_at if self._last_source_at is not None else self._pending["source_at"]
        return self._finish("tactic_confirmation_cleared", at, status="cleared",
                            reason=reason.strip())

    def reset(self, reason="reset"):
        """Clear an episode/run transaction with an audit event, then forget time."""
        event = self.clear(reason)
        self._last_source_at = None
        return event

    @staticmethod
    def _death_observed(slot):
        if not isinstance(slot, Mapping):
            return False
        hp = slot.get("hp")
        return bool(slot.get("death_animation") is True or slot.get("self_death_animation") is True
                    or (_finite(hp) and hp <= 0))

    def _interrupt_reason(self, identifier, opposite, slot):
        if self._death_observed(slot):
            return "death_observed"
        if identifier in self.hurt_animation_ids:
            return "hurt_animation_entry"
        if identifier in opposite:
            return "mutually_exclusive_tactic_animation_entry"
        return "interrupted_animation_entry"

    def _event(self, event, observed_at, **result):
        pending = self._pending
        return {
            "event": event, "action_id": pending["action_id"],
            "tactic": pending["tactic"], "tactic_name": pending["tactic_name"],
            "source_at": pending["source_at"], "submitted_at": pending["submitted_at"],
            "deadline_at": pending["deadline_at"], "observed_at": float(observed_at),
            "expected_animation_id": pending["expected_animation_id"],
            "source_clock": pending["source_clock"],
            "source_clock_reliable": pending["source_clock_reliable"],
            **result,
        }

    def _finish(self, event, observed_at, **result):
        audit = self._event(event, observed_at, **result)
        self._pending = None
        return audit
