"""Current-source cancel-window eligibility for the next Light or Roll request.

This is deliberately a small table/clock adapter.  It neither sends input nor
predicts a successor animation, damage, or a successful game-side cancel.
Unknown table mechanics preserve the caller's existing mask; a reliable source
clock failure closes both requests because no current-window claim is possible.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping

from .frame_data import TAE_HZ
from .roll_timing_gate import MAX_SOURCE_AGE_S, _absolute_window, _clock, _describe


VERSION = "action_window_gate_v3_per_action_decision_period"
DEFAULT_REQUEST_LEAD_S = .05
DEFAULT_LIGHT_REQUEST_LEAD_S = .05


def _finite(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _base(kind: str) -> dict:
    return {
        "kind": kind,
        "status": "unknown",
        # ``True`` means leave the pre-existing mask unchanged, not that the
        # game-side cancel was established.
        "allowed": True,
        "reason": "uninitialized",
        "window": None,
        "remaining_s": None,
    }


def _result(kind: str, desc: Mapping[str, Any], clock: Mapping[str, Any], now: float,
            request_lead_s: float) -> dict:
    result = _base(kind)
    result["cancel_selection"] = "regular"
    if not desc.get("animation_known"):
        result.update(reason="animation_unknown_preserve_existing_mask")
        return result
    if not desc.get("cancels_known"):
        result.update(reason="cancel_track_unknown_preserve_existing_mask")
        return result
    if any(desc.get(name) for name in ("truncated", "cancels_overflow", "cancel_windows_truncated")):
        result.update(reason="cancel_windows_incomplete_preserve_existing_mask")
        return result
    cancels = desc.get("cancels")
    if not isinstance(cancels, list):
        result.update(reason="cancel_windows_malformed_preserve_existing_mask")
        return result

    windows = []
    for cancel in cancels:
        if not isinstance(cancel, Mapping) or str(cancel.get("kind", "")).casefold() != kind.casefold():
            continue
        raw = cancel.get("regular")
        if not isinstance(raw, Mapping):
            # A known load-dependent window is not silently substituted for
            # regular equipment: the current load selection is not an input.
            continue
        start, end = raw.get("start_seconds"), raw.get("end_seconds")
        if not (_finite(start) and _finite(end) and 0 <= float(start) < float(end)):
            result.update(reason="cancel_window_malformed_preserve_existing_mask")
            return result
        absolute = _absolute_window(clock, float(start), float(end))
        windows.append({
            "kind": kind,
            "selection": "regular",
            "start_tae": float(start) * TAE_HZ,
            "end_tae": float(end) * TAE_HZ,
            **absolute,
        })

    if not windows:
        # The table is complete but explicitly has no requested cancel kind.
        # This is a known unavailable capability, unlike an absent track.
        result.update(status="unavailable", allowed=False, reason="cancel_kind_unavailable")
        return result

    active = [window for window in windows if window["start_at"] <= now < window["end_at"]]
    if active:
        chosen = max(active, key=lambda window: window["end_at"])
        result.update(status="applicable", allowed=True, reason="cancel_window_active", window=chosen,
                      remaining_s=max(0.0, chosen["end_at"] - now))
        return result

    future = [window for window in windows if window["start_at"] > now and window["end_at"] > now]
    if future:
        chosen = min(future, key=lambda window: window["start_at"])
        until_start = chosen["start_at"] - now
        allowed = until_start <= request_lead_s or math.isclose(
            until_start, request_lead_s, rel_tol=0., abs_tol=1e-9)
        result.update(status="applicable", allowed=allowed,
                      reason="cancel_window_within_request_lead" if allowed else "cancel_window_too_early",
                      window=chosen, remaining_s=until_start)
        return result

    # There was a complete requested track, but every listed window ended.
    chosen = max(windows, key=lambda window: window["end_at"])
    result.update(status="expired", allowed=False, reason="cancel_window_expired", window=chosen,
                  remaining_s=0.0)
    return result


def evaluate_action_windows(frames: Any, source_slot: Mapping[str, Any], source_timestamp: float,
                            request_lead_s: float = DEFAULT_REQUEST_LEAD_S,
                            max_age_s: float = MAX_SOURCE_AGE_S, *,
                            light_request_lead_s: float = DEFAULT_LIGHT_REQUEST_LEAD_S) -> dict:
    """Evaluate current/next RightAttack and Dodge cancel windows from one slot.

    ``request_lead_s`` is a mechanical, explicit anti-preinput lead.  The
    default is one nominal decision period (50 ms) for Dodge. RightAttack uses
    its own lead and cancel window, also 50 ms by default. Thus the last
    decision before each cancel window can choose that action independently.
    Dodge still needs the separate damage-avoidance gate. Neither lead guarantees physical arrival
    under scheduling jitter; animation confirmation remains required.
    A result with ``status == 'unknown'`` deliberately leaves the existing
    tactic mask available; callers must record that it was not table-verified.
    """
    if not _finite(source_timestamp):
        raise ValueError("source_timestamp must be finite")
    if not _finite(request_lead_s) or request_lead_s < 0:
        raise ValueError("request_lead_s must be finite and nonnegative")
    if not _finite(light_request_lead_s) or light_request_lead_s < 0:
        raise ValueError("light_request_lead_s must be finite and nonnegative")
    if not _finite(max_age_s) or max_age_s <= 0:
        raise ValueError("max_age_s must be finite and positive")
    now = float(source_timestamp)
    lead = float(request_lead_s)
    clock, clock_reason = _clock(source_slot, now, float(max_age_s))
    result = {
        "version": VERSION,
        "source_timestamp": now,
        "request_lead_s": lead,
        "request_lead_tae_frames": lead * TAE_HZ,
        "request_lead_s_by_tactic": {"light": float(light_request_lead_s), "roll": lead},
        "tae_hz": TAE_HZ,
        "source_clock": clock,
        "light": _base("RightAttack"),
        "roll": _base("Dodge"),
    }
    if clock_reason:
        for item in (result["light"], result["roll"]):
            item.update(status="source_unreliable", allowed=False, reason="source_" + clock_reason)
        return result

    desc, describe_reason = _describe(frames, clock["animation_id"])
    if describe_reason:
        for item in (result["light"], result["roll"]):
            item.update(reason="frame_data_" + describe_reason + "_preserve_existing_mask")
        return result
    result["frame_table"] = {"animation_id": clock["animation_id"], "table_id": desc.get("table_id"),
                             "animation_known": bool(desc.get("animation_known")),
                             "cancels_known": bool(desc.get("cancels_known"))}
    result["light"] = _result("RightAttack", desc, clock, now, float(light_request_lead_s))
    result["roll"] = _result("Dodge", desc, clock, now, lead)
    return result
