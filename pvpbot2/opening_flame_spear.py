"""One maintenance Skill tap, confirmed from fresh real buff/idle observations.

No game IO at import. Opening damage is deliberately outside the combat ledger.
"""
from __future__ import annotations

import math
import time

VERSION = "opponent_opening_flame_spear_v2"
IDLE_IDS = frozenset((10000000, 2000000, 12000000))
SKILL_ID = 884040001


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_pair(row, *, now, identities=None, require_lock=True):
    slots = row.get("slots", ())
    stamp = row.get("read_ended")
    if (len(slots) != 2 or row.get("external_gap") or not finite(stamp)
            or not 0 <= now - stamp <= .075):
        raise RuntimeError("opening_invalid_or_stale_pair")
    for slot in slots:
        sampled = slot.get("sample_ended")
        if (slot.get("valid") is not True or slot.get("local_id") is None
                or not finite(slot.get("hp")) or slot["hp"] <= 0
                or not finite(sampled) or not 0 <= stamp - sampled <= .075
                or 60502 in (slot.get("animation_a"), slot.get("animation_b"),
                             slot.get("animation_internal_id"))):
            raise RuntimeError("opening_invalid_or_dead_actor")
    actual = tuple(s["local_id"] for s in slots)
    if (actual[0] == actual[1] or identities is not None and actual != identities
            or require_lock and slots[0].get("lock_target_handle") != actual[1]):
        raise RuntimeError("opening_identity_or_lock_changed")
    return actual


def buff_remaining(slot):
    value = slot.get("fire_spear_buff_remaining")
    if slot.get("fire_spear_buff_observed") is not True or not finite(value) or value < 0:
        raise RuntimeError("opening_buff_observation_unknown")
    return float(value)


def idle(row):
    for slot in row["slots"]:
        elapsed, duration = slot.get("animation_elapsed_seconds"), slot.get("animation_duration_seconds")
        if (slot.get("animation_clock_companion") is not None
                or slot.get("animation_clock_observed") is not True
                or slot.get("animation_internal_id") not in IDLE_IDS
                or slot.get("animation_a") not in IDLE_IDS or slot.get("animation_b") not in IDLE_IDS
                or not finite(elapsed) or not finite(duration) or not 0 <= elapsed < duration):
            return False
    return True


def run_opening(*, read_next, tap, release, check, clock=time.perf_counter, timeout_s=8., expected_identities=None):
    """Injected callbacks preserve the existing exclusive maintenance/lease owner.

    read_next must return strictly newer samples. Cancellation/lease faults are
    checked around every read and before input. No retry or reset follows a tap.
    """
    deadline = clock() + timeout_s
    sequence = -1
    identities = None if expected_identities is None else tuple(expected_identities)
    def read():
        nonlocal sequence, identities
        check()
        if clock() >= deadline:
            raise RuntimeError("opening_effect_or_idle_timeout")
        row = read_next(sequence, min(.25, deadline - clock()))
        check()
        if clock() >= deadline:
            raise RuntimeError("opening_effect_or_idle_timeout")
        if type(row.get("sequence")) is not int or row["sequence"] <= sequence:
            raise RuntimeError("opening_nonfresh_sequence")
        sequence = row["sequence"]
        identities = validate_pair(row, now=clock(), identities=identities)
        return row
    try:
        before = read()
        readiness_started = before["read_ended"]
        readiness_skipped = []
        # Preparation/repositioning and an idle animation's ring rollover can
        # leave a fresh, valid pair without a usable idle clock for one sample.
        # Await real idle within the existing deadline; never tap on that row
        # or loosen identity, death, freshness, or lease checks.
        while not idle(before):
            if len(readiness_skipped) < 16:
                readiness_skipped.append(dict(sequence=before["sequence"], slots=[
                    {k: slot.get(k) for k in ("animation_a", "animation_b",
                        "animation_internal_id", "animation_clock_observed")}
                    for slot in before["slots"]]))
            before = read()
        readiness_wait_s = before["read_ended"] - readiness_started
        initial_buff = buff_remaining(before["slots"][0])
        check()
        if clock() >= deadline:
            raise RuntimeError("opening_effect_or_idle_timeout")
        tap()  # SkillTap = Right arrow, once; not mouse right/Guard.
        release()
        seen_skill = False
        stable_at = None
        stable_hp = None
        while True:
            row = read()
            own = row["slots"][0]
            seen_skill |= SKILL_ID in (own.get("animation_a"), own.get("animation_b"),
                                       own.get("animation_internal_id"))
            remaining = buff_remaining(own)
            refreshed = remaining > initial_buff + .1
            hp = [s["hp"] for s in row["slots"]]
            micro = row.get("hp_micro") or {}
            if (remaining > 0 and (seen_skill or refreshed) and idle(row)
                    and micro.get("complete") is True and micro.get("events") == []):
                if hp != stable_hp:
                    stable_hp, stable_at = hp, row["read_ended"]
                elif row["read_ended"] - stable_at >= .1:
                    return dict(success=True, version=VERSION, effect_confirmed=True,
                        idle_confirmed=True, hp_stable=True, valid_pair=True, correct_lock=True,
                        death_animations_clear=True, tap_count=1, skill_animation_seen=seen_skill,
                        buff_remaining_s=remaining, identities=list(identities),
                        pre_opening_hp=[s["hp"] for s in before["slots"]], initial_hp=hp,
                        opening_damage=[max(0, s["hp"]-h) for s,h in zip(before["slots"],hp)],
                        readiness_wait_s=readiness_wait_s, readiness_skipped=readiness_skipped,
                        completion_sequence=sequence, completed_at=row["read_ended"],
                        preparation_reward_excluded=True)
            else:
                stable_hp = stable_at = None
    finally:
        release()
