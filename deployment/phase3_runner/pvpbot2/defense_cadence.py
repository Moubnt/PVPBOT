"""Opt-in slower movement decisions with a continuous 20 Hz tactical clock.

This is a declared temporal action abstraction, not a threat-dependent rule.
Intermediate direction samples have a singleton mask containing the selected
direction; sprint has singleton Keep. Every real transition keeps HP/value/GAE.
The four appended observations expose the decision clocks. Stop/drain always
preempts this object; it never owns keys or delays a release itself.
"""
from __future__ import annotations

import math

import numpy as np


NAMES = ("direction_decision_remaining_fraction", "sprint_decision_remaining_fraction",
         "direction_decision_available", "sprint_decision_available")
SCHEMA = "pvpbot2_observation_v4_defense_cadence"


class DefenseCadence:
    def __init__(self, direction_seconds=0., sprint_seconds=0., *, sprint_mode="periodic",
                 direction_each_step=False):
        periods = (direction_seconds, sprint_seconds)
        if any(not math.isfinite(p) or p < 0 or p > 2 for p in periods):
            raise ValueError("cadence periods must be finite in [0,2] seconds")
        if bool(direction_seconds) != bool(sprint_seconds):
            raise ValueError("enable both movement clocks together")
        if sprint_mode not in {"periodic", "hold_dwell"}:
            raise ValueError("unsupported sprint cadence mode")
        if sprint_mode == "hold_dwell" and (not direction_seconds or sprint_seconds < 1.4):
            raise ValueError("hold_dwell needs movement cadence and a conservative dwell of at least 1.4s")
        self.sprint_mode = sprint_mode
        if type(direction_each_step) is not bool:
            raise ValueError("direction_each_step must be boolean")
        self.direction_each_step = direction_each_step
        self.periods = tuple(float(p) for p in periods)
        self.reset()

    @property
    def enabled(self):
        return self.periods[0] > 0

    def reset(self):
        self.deadlines = [None, None]
        self.direction = 0
        self._input_at = None
        self._space_held = False
        self._space_pending = False
        self._hold_requested = False
        self._input_enabled = False
        self._direction_override_at = None

    def observe_direction_override(self, now, *, enabled):
        """One source's explicit environment rule; shared by features/mask/consume."""
        if not math.isfinite(now) or type(enabled) is not bool:
            raise ValueError('invalid observed direction override')
        self._direction_override_at = now if enabled else None

    def observe_input(self, now, state, *, control_available, confirmed_at=None):
        """Use only the exact source row's input snapshot, before its features.

        A new Hold is provisional until Space is actually observed held. Start
        at confirmed_at, captured AFTER reading the row's input snapshot. The
        sampler's read_ended precedes that snapshot and cannot prove key-down.
        Roll pulses, disabled control and new episodes cannot carry hold age.
        """
        if self.sprint_mode == "periodic":
            return
        if (not math.isfinite(now) or confirmed_at is None or not math.isfinite(confirmed_at)
                or confirmed_at < now or self._input_at is not None and now < self._input_at
                or not isinstance(state, dict) or type(state.get("enabled")) is not bool
                or not isinstance(state.get("held"), (list, tuple, set, frozenset))
                or not isinstance(state.get("pending"), dict)):
            raise ValueError("hold_dwell needs a valid monotonic source input snapshot")
        if self._input_at == now:
            return  # Never accumulate or restart dwell by rereading one row.
        live = bool(control_available and state["enabled"])
        if not live:
            self.reset()
        self._input_at, self._input_enabled = now, live
        self._space_pending = live and "space" in state["pending"]
        held = live and not self._space_pending and "space" in state["held"]
        if held and not self._space_held:
            self.deadlines[1] = confirmed_at + self.periods[1]
            self._hold_requested = False
        elif self._space_pending or not live:
            self.deadlines[1] = None
            self._hold_requested = False
        elif not held and not self._hold_requested:
            self.deadlines[1] = None
        self._space_held = held

    def available(self, index, now):
        if index == 0 and (self.direction_each_step or self._direction_override_at == now):
            return True
        if index == 1 and self.sprint_mode == "hold_dwell":
            if self._input_at != now or not self._input_enabled or self._space_pending:
                return False
        deadline = self.deadlines[index]
        return deadline is None or now >= deadline - 1e-8

    def features(self, now, *, control_available):
        if not self.enabled:
            return []
        remaining = [0. if d is None else max(0., min(1., (d-now)/p))
                     for d, p in zip(self.deadlines, self.periods)]
        if self.direction_each_step or self._direction_override_at == now:
            remaining[0] = 0.
        if self.sprint_mode == "hold_dwell" and (self._input_at != now or self._space_pending):
            remaining[1] = 1.  # Unknown current hold / pulse: no Release choice.
        return remaining + [float(control_available and self.available(i, now)) for i in (0, 1)]

    def mask(self, mask, now):
        result = np.asarray(mask, dtype=bool).copy()
        if not self.enabled:
            return result
        if not self.available(0, now):
            result[:9] = False
            result[self.direction] = True
        if not self.available(1, now):
            result[9:12] = (True, False, False)
        return result

    def consume(self, action, now, *, allow_guarded_direction_stop=False):
        """Use the source observation's clock, identical to features/masking."""
        if type(allow_guarded_direction_stop) is not bool:
            raise ValueError("allow_guarded_direction_stop must be boolean")
        if not self.enabled:
            return
        if not math.isfinite(now):
            raise ValueError("finite observation time required")
        direction, sprint, tactic = (int(x) for x in action)
        direction_available = self.available(0, now)
        if allow_guarded_direction_stop and (direction != 0 or direction_available):
            raise ValueError("guarded direction stop only accepts None during a closed direction clock")
        if not direction_available and direction != self.direction and not allow_guarded_direction_stop:
            raise ValueError("direction changed outside declared decision clock")
        roll_preempts = self.sprint_mode == "hold_dwell" and tactic == 1
        if not roll_preempts and not self.available(1, now) and sprint != 0:
            raise ValueError("new sprint request outside declared decision clock")
        for i in ((0, 1) if self.sprint_mode == "periodic" else (0,)):
            if self.available(i, now):
                self.deadlines[i] = now + self.periods[i]
        if self.sprint_mode == "hold_dwell":
            if roll_preempts or sprint == 2:
                self.deadlines[1] = None
                self._hold_requested = self._space_held = False
                self._space_pending = roll_preempts
            elif sprint == 1 and direction != 0 and not self._space_held:
                self.deadlines[1] = now + self.periods[1]
                self._hold_requested = True
            # Keep and redundant Hold of an observed held key never rearm.
        self.direction = direction

    def configuration(self):
        result = dict(version="defense_movement_cadence_v1", enabled=self.enabled,
                    direction_seconds=self.periods[0], sprint_seconds=self.periods[1],
                    tactic_seconds=.05, source_clock="current_policy_observation",
                    intermediate_direction="singleton_previous_sampled_direction",
                    intermediate_sprint="singleton_keep", threat_conditioned=False,
                    stop_preempts_immediately=True,
                    guarded_direction_stop="source_matched_turn_guard_singleton_None_keeps_original_deadline",
                    sprint_period_is_experimental_not_verified_game_threshold=True)
        if self.sprint_mode == "hold_dwell":
            result.update(version="defense_movement_cadence_hold_dwell_v2", sprint_mode=self.sprint_mode,
                sprint_seconds_meaning="minimum_observed_continuous_hold_before_policy_release",
                sprint_start="new_Hold_provisional_then_time_after_first_Space_held_snapshot_without_Space_pending",
                sprint_keep_or_redundant_hold_restarts=False,
                actual_input_snapshot_required=True, observations=NAMES,
                stationary_new_hold="executor_defers_without_direction; no_provisional_dwell",
                sprint_availability="current_input_observed_and_no_Space_pending_and_dwell_due",
                physical_keydown_before_observed_hold=True,
                roll_arbitration_preempts_dwell=True, light_is_not_automatically_submitted=True)
        if self.direction_each_step:
            result.update(direction_each_control_step=True,
                          intermediate_direction="every_source_control_step_before_turn_guard")
        return result
