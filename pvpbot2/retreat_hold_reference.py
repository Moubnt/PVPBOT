"""Current-observation, mask-respecting retreat reference; evaluation only."""
from __future__ import annotations

import math

import numpy as np


TARGET_DISTANCE_M = 5.0
FORWARD_DIRECTIONS = (1, 5, 8)  # Existing W, WA, WD slots.


def metadata():
    return dict(fixed_reference="retreat_hold_5m_v1",
        reference_definition="S_below_5m_else_direction_None_when_legal; "
            "forced_direction_preserved; legal_W_WA_WD_fallback; "
            "SprintHold_while_moving_else_Keep; tactic_None_only",
        reference_target_distance_m=TARGET_DISTANCE_M,
        reference_is_training_policy=False, reference_action_rng_draws=0,
        source_binding="backend_local_row_exact_current_decision_sample",
        existing_action_masks_unchanged=True, guaranteed_safe_distance=False)


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def current_distance(row, *, sample_id, sampled_at, episode_id):
    """Read only the positions belonging to the already constructed frame."""
    if (not isinstance(row, dict) or not _finite(row.get("read_ended"))
            or row["read_ended"] != sampled_at
            or "sequence" not in row
            or f'{episode_id}:{row["sequence"]}' != sample_id):
        raise ValueError("retreat_hold_source_not_current_decision_sample")
    slots = row.get("slots", [])
    if not isinstance(slots, (list, tuple)) or len(slots) != 2 or row.get("external_gap"):
        raise ValueError("retreat_hold_distance_unknown")
    for slot in slots:
        if (not isinstance(slot, dict) or slot.get("valid") is not True
                or not _finite(slot.get("sample_ended"))
                or not 0 <= row["read_ended"] - slot["sample_ended"] <= .075
                or any(not _finite(slot.get(key)) for key in ("position_x", "position_z"))
                or any(key in (slot.get("read_errors") or {}) for key in ("position_x", "position_z"))):
            raise ValueError("retreat_hold_distance_unknown")
    a, b = slots
    distance = math.hypot(a["position_x"] - b["position_x"], a["position_z"] - b["position_z"])
    if not math.isfinite(distance):
        raise ValueError("retreat_hold_distance_unknown")
    return distance


def action(masks, *, distance_m):
    """One deterministic legal action; no timer, attack, roll or key release."""
    if not _finite(distance_m) or distance_m < 0:
        raise ValueError("retreat_hold_distance_unknown")
    masks = np.asarray(masks, dtype=bool)
    if masks.shape not in ((16,), (27,)):
        raise ValueError("retreat_hold_requires_16_or_27_slot_mask")
    directions = np.flatnonzero(masks[:9])
    if not len(directions) or not masks[12]:
        raise ValueError("retreat_hold_no_legal_direction_or_tactic_None")
    if len(directions) == 1:
        direction = int(directions[0])  # Cadence/maintenance owns this choice.
    elif distance_m < TARGET_DISTANCE_M and masks[3]:
        direction = 3
    elif masks[0]:
        direction = 0
    else:
        direction = next((value for value in FORWARD_DIRECTIONS if masks[value]), None)
        if direction is None:
            raise ValueError("retreat_hold_no_legal_direction_fallback")
    if direction != 0 and masks[10]:
        sprint = 1
    elif masks[9]:
        sprint = 0
    else:
        # Do not invent a SprintRelease (which can become a game roll).
        raise ValueError("retreat_hold_no_legal_sprint_keep_or_hold")
    return np.asarray((direction, sprint, 0), dtype=np.int64)
