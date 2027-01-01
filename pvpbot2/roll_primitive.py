"""Pure, versioned arbitration for the declared None-direction roll.

No input, thread, clock read, sleep, or network operation occurs here. The caller
supplies local monotonic time and sends the returned direction to InputRuntime.

By default, for ``hold_s`` after a None-direction roll, the primitive owns W.
The caller may explicitly opt into a guarded neutral-roll mapping by passing
``neutral_roll_direction`` for that request.  That mapping is only consumed
when a new None-direction Roll starts, and then owns the supplied direction for
the bounded interval.  A later direction=None is an arbitration exception
until that primitive finishes; tactic=None still means no new tactic. Ordinary
None outside the primitive remains None. An explicit non-None direction
immediately overrides/cancels the primitive.

The sampled action, its log probability, and its actual mask must remain intact.
Save this decision separately as execution evidence, and expose actual held keys
through the existing observation. Call clear() on pause/stop/new-trial; clear is
state bookkeeping, so the caller must still release physical keys itself.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


# The default execution contract remains the v2 forward-roll primitive.  The
# guarded mapping is an additive, per-call opt-in described by its own version.
ACTUATOR_VERSION = "fixed_forward_roll_hold_v2"
DEFAULT_SOURCE_EVIDENCE = "runs/roll_hold_calibration_001/analysis/evidence.json"
GUARDED_NEUTRAL_ROLL_MAPPING_VERSION = "guarded_neutral_roll_direction_v1"


@dataclass(frozen=True)
class RollPrimitiveDecision:
    raw_direction: int
    raw_tactic: int
    direction: int
    tactic: int
    source: str
    active: bool
    started_at: float | None
    deadline: float | None
    fixed_roll_started: bool
    duplicate_roll_request: bool
    expired: bool
    cancelled_by_direction: bool
    neutral_roll_direction: int | None
    direction_mapping_version: str

    def as_dict(self) -> dict:
        return asdict(self)


class FixedForwardRollPrimitive:
    """One bounded direction-ownership interval; repeated rolls do not extend it.

    This helper does not suppress tactical requests or modify a mask. A repeated
    roll during ownership is passed through to the existing runtime unchanged;
    its selected direction and deadline are unchanged.  ``neutral_roll_direction``
    is an explicit, per-request opt-in execution contract for a new neutral Roll;
    it does not change the raw sampled direction, tactic, log probability, or mask.
    Any future duplicate-request mask must be applied before sampling and saved
    with that actual sample.

    Light/heavy/None tactics do not cancel the direction ownership interval.
    They pass through unchanged. Explicit direction, expiry, or clear cancels
    ownership. Expiry is realized at the next control submission, not by a
    hidden timer thread. Consequently actual hold can exceed hold_s by the
    observed control interval and scheduling latency; record physical events.
    """

    def __init__(self, *, hold_s: float = .100,
                 actuator_version: str = ACTUATOR_VERSION,
                 source_evidence: str = DEFAULT_SOURCE_EVIDENCE):
        if not math.isfinite(hold_s) or hold_s <= 0:
            raise ValueError("hold_s must be finite and positive")
        if not actuator_version or not source_evidence:
            raise ValueError("actuator version and source evidence are required")
        self.hold_s = float(hold_s)
        self.actuator_version = actuator_version
        self.source_evidence = source_evidence
        self._started_at: float | None = None
        self._deadline: float | None = None
        self._owned_direction: int | None = None
        self._guarded_mapping_active = False
        self._last_now: float | None = None
        self._last_clear_reason: str | None = None

    def configuration(self) -> dict:
        return dict(
            actuator_version=self.actuator_version, hold_s=self.hold_s,
            source_evidence=self.source_evidence, fixed_direction=1,
            direction_none_during_primitive="primitive_owns_W_until_deadline",
            guarded_neutral_roll_direction_opt_in=(
                "resolve(neutral_roll_direction=1..8)_only_on_new_None_Roll"),
            guarded_neutral_roll_mapping_version=GUARDED_NEUTRAL_ROLL_MAPPING_VERSION,
            explicit_non_none_direction="immediate_override_and_cancel",
            expiry="release_on_next_control_submission",
            repeated_roll="pass_tactic_through_without_extending_direction_deadline",
            other_tactics="pass_through_without_cancelling_direction_ownership",
            old_execution_conditions_equivalent=False,
        )

    def clear(self, reason: str) -> None:
        if not reason:
            raise ValueError("clear reason is required")
        self._started_at = self._deadline = None
        self._owned_direction = None
        self._guarded_mapping_active = False
        self._last_clear_reason = reason

    def snapshot(self) -> dict:
        return dict(started_at=self._started_at, deadline=self._deadline,
                    owned_direction=self._owned_direction,
                    guarded_mapping_active=self._guarded_mapping_active,
                    last_resolved_at=self._last_now,
                    last_clear_reason=self._last_clear_reason)

    def resolve(self, direction: int, tactic: int, *, now: float,
                neutral_roll_direction: int | None = None) -> RollPrimitiveDecision:
        if isinstance(direction, bool) or not isinstance(direction, int) or not 0 <= direction < 9:
            raise ValueError("direction must be one of the existing nine integer slots")
        if isinstance(tactic, bool) or not isinstance(tactic, int) or not 0 <= tactic < 4:
            raise ValueError("tactic must be one of the existing four integer slots")
        if (neutral_roll_direction is not None and
                (isinstance(neutral_roll_direction, bool)
                 or not isinstance(neutral_roll_direction, int)
                 or not 1 <= neutral_roll_direction < 9)):
            raise ValueError("neutral_roll_direction must be None or a non-None direction slot")
        if not math.isfinite(now) or self._last_now is not None and now < self._last_now:
            raise ValueError("now must be finite, nondecreasing local monotonic time")

        self._last_now = now
        expired = self._deadline is not None and now >= self._deadline
        if expired:
            self._started_at = self._deadline = None
            self._owned_direction = None
            self._guarded_mapping_active = False
        cancelled = direction != 0 and self._deadline is not None
        started = duplicate = False
        if direction != 0:
            self._started_at = self._deadline = None
            self._owned_direction = None
            self._guarded_mapping_active = False
            actual_direction = direction
            source = "explicit_direction_override" if cancelled else "sampled_direction"
        else:
            if tactic == 1:
                duplicate = self._deadline is not None
                if not duplicate:
                    self._started_at = now
                    self._deadline = now + self.hold_s
                    self._owned_direction = (neutral_roll_direction
                                             if neutral_roll_direction is not None else 1)
                    self._guarded_mapping_active = neutral_roll_direction is not None
                    started = True
            actual_direction = self._owned_direction if self._deadline is not None else 0
            source = ("guarded_neutral_roll_direction_started" if started and self._guarded_mapping_active else
                      "fixed_forward_roll_started" if started else
                      "guarded_neutral_roll_duplicate_direction_hold" if duplicate and self._guarded_mapping_active else
                      "fixed_forward_roll_duplicate_direction_hold" if duplicate else
                      "guarded_neutral_roll_direction_hold" if self._deadline is not None and self._guarded_mapping_active else
                      "fixed_forward_roll_direction_hold" if self._deadline is not None else
                      "sampled_direction")
        return RollPrimitiveDecision(
            raw_direction=direction, raw_tactic=tactic, direction=actual_direction,
            tactic=tactic, source=source, active=self._deadline is not None,
            started_at=self._started_at, deadline=self._deadline,
            fixed_roll_started=started, duplicate_roll_request=duplicate,
            expired=expired, cancelled_by_direction=cancelled,
            neutral_roll_direction=(self._owned_direction if self._deadline is not None else None),
            direction_mapping_version=(GUARDED_NEUTRAL_ROLL_MAPPING_VERSION
                                       if self._deadline is not None and self._guarded_mapping_active
                                       else "fixed_forward_roll_v2_compatible"),
        )
