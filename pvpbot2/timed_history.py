"""Shared actual-time selection for structured and categorical histories.

This resamples features, never environment transitions. No row is interpolated
or reused in several slots, and every current slot contains the latest sample.
"""
from __future__ import annotations

import math

ACTUAL_TIME_HISTORY_V1 = "actual_time_50ms_bins_v1"


def sampling_manifest(*, control_period_s, period_s=.05, horizon_s=1.5):
    return {"version": ACTUAL_TIME_HISTORY_V1, "control_period_s": control_period_s,
            "slot_period_s": period_s, "horizon_s": horizon_s,
            "selection": "nearest_actual_sample_in_disjoint_half_slot_age_bins_current_pinned",
            "missing": "zero_presence_no_interpolation_no_sample_reuse",
            "event_features": "any_observed_change_or_restart_in_selected_age_bin",
            "velocity": "actual_consecutive_source_samples_and_elapsed_time"}


def select_actual_history(rows, *, now, count, period_s, horizon_s, event_offsets=()):
    """Return oldest-first slots, including None for genuinely empty age bins.

    Each past target age is i*period, and half-way ties belong to the older
    target. Selection minimizes target-age error, breaking ties toward the
    newest real sample. Event flags survive even when another sample represents
    that bin. The event flags therefore mean bin presence, not exact onset.
    """
    buckets = [[] for _ in range(count)]
    for stamp, values in rows:
        age = now - stamp
        if age < -1e-9 or age > horizon_s + 1e-6:
            continue
        index = int(math.floor(max(0., age) / period_s + .5 + 1e-9))
        if index < count:
            buckets[index].append((stamp, values))
    selected = []
    for index, bucket in reversed(list(enumerate(buckets))):
        if not bucket:
            selected.append(None)
            continue
        stamp, values = (max(bucket, key=lambda row: row[0]) if index == 0 else
                         min(bucket, key=lambda row: (abs(now-row[0]-index*period_s), -row[0])))
        values = list(values)
        for offset in event_offsets:
            values[offset] = max(row[1][offset] for row in bucket)
        selected.append((stamp, values))
    return selected
