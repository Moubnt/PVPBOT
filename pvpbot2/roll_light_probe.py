"""Pure, finite Roll -> Light mapping probe. No game/input imports or training.

One forward roll is requested after an initial .2s None period. One Light may
follow only in that first reliably observed internal 27110 instance. The phase
trial begins at an actual request from newly observed idle, not at startup.
Post-request clock holes, a restart or an exit invalidate the phase request.
"""
from __future__ import annotations

from copy import deepcopy
import math


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def compact_p0_console(value):
    """Omit bulky evidence only from console; caller still writes full JSON files."""
    detail_keys = frozenset(("input_events", "final_sample", "traceback", "observations", "events",
        "animation_instances", "unknown_clock_observations", "clock_unknown_observations",
        "startup_observations", "probe_baseline", "observation", "observed", "initial", "final"))
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in detail_keys:
                if isinstance(item, list):
                    result[key + "_count"] = len(item)
                elif item is not None:
                    result[key + "_details_in_file"] = True
            else:
                result[key] = compact_p0_console(item)
        return result
    if isinstance(value, list):
        return [compact_p0_console(item) for item in value]
    return value


class RollLightProbe:
    VERSION = "p0-roll-light-mapping-v2-phase-boundary"
    HOLD_S = .100
    INITIAL_NONE_S = .200
    MAX_AGE_S = .075
    # Exact movement IDs already covered by this project's fixed D scope
    # evidence; this probe does not modify D's registry or infer other IDs.
    ROLL_ENTRY_WALK_IDS = frozenset((10020010, 10020110))
    ROLL_ENTRY_SCOPE_EVIDENCE = "runs/d_coverage_audit/fixed_scope_evidence.json"
    ROLL_ENTRY_SCOPE_SHA256 = "2ea2ff46e32538b83f57ae202ba4164e62e0c9ee0ca2134d84cac3744db1d83f"

    def __init__(self, baseline, *, now, light_phase_s):
        if not finite(light_phase_s) or not 0 <= light_phase_s <= 1.5:
            raise ValueError("Light phase must be finite in [0,1.5] seconds")
        self._valid_pair(baseline)
        own, enemy = baseline["slots"]
        self._identities = (own.get("local_id"), enemy.get("local_id"))
        clock = self._clock(own, now)
        if (clock is None or clock[0] != 10000000
                or not finite(own.get("stamina_raw")) or not finite(own.get("max_stamina"))
                or not 0 < own["stamina_raw"] <= own["max_stamina"]
                or own.get("lock_target_observed") is not True or own.get("locked") is not True
                or own.get("lock_target_handle") != enemy.get("local_id")
                or any(type(i) is not int for i in self._identities)):
            raise RuntimeError("roll_light_baseline_requires_reliable_idle_positive_raw_SP_and_correct_lock")
        if (not finite(now) or not finite(baseline.get("read_ended"))
                or not 0 <= now - baseline["read_ended"] <= self.MAX_AGE_S
                or baseline.get("external_gap") is not False):
            raise RuntimeError("roll_light_baseline_not_fresh")
        self.started_at = self.last_now = now
        self.light_phase_s = float(light_phase_s)
        self.last_sequence, self.last_end = baseline["sequence"], baseline["read_ended"]
        self._previous_clock, self._previous_at = clock, self.last_end
        self._clock_hole = False
        self._first_roll_seen = False
        self.first_exited = False
        self.phase_chain_valid = True
        self.phase_window_start = None
        self.startup_unknown_clock_count = 0
        self.disqualifications = []
        self.hold_deadline = None
        self.stopped = False
        self.stop_reason = None
        self.requests, self.events, self.animation_instances, self.unknown_clocks = [], [], [], []
        self.initial = self._observation(baseline)
        self.initial["checked_at"] = now
        self.observations = [self.initial]
        self.final = self.initial

    @staticmethod
    def _valid_pair(row):
        slots = row.get("slots", [])
        if (len(slots) != 2 or any(s.get("valid") is not True or not finite(s.get("hp"))
                or s["hp"] <= 0 or 60502 in (s.get("animation_a"), s.get("animation_b"),
                    s.get("animation_internal_id") if s.get("animation_clock_observed") else None) for s in slots)):
            raise RuntimeError("roll_light_pair_invalid_or_death")

    @classmethod
    def _clock(cls, slot, now):
        identifier, phase, duration, speed, stamp = (slot.get(k) for k in
            ("animation_internal_id", "animation_elapsed_seconds", "animation_duration_seconds",
             "animation_speed", "sample_ended"))
        if (slot.get("animation_clock_observed") is not True or slot.get("animation_clock_status") != "observed"
                or type(identifier) is not int or not 0 <= identifier < 10**9
                or not finite(phase) or not finite(duration) or not 0 <= phase < duration
                or not finite(speed) or abs(speed - 1.) > 1e-6
                or not finite(stamp) or not 0 <= now - stamp <= cls.MAX_AGE_S):
            return None
        return identifier, float(phase), float(duration)

    @staticmethod
    def _observation(row):
        fields = ("local_id", "hp", "max_hp", "stamina_raw", "max_stamina", "animation_internal_id",
            "animation_elapsed_seconds", "animation_duration_seconds", "animation_clock_observed",
            "animation_clock_status", "animation_a", "animation_b", "animation_speed", "sample_ended",
            "read_started", "read_ended", "sample_started", "position_x", "position_y", "position_z",
            "locked", "lock_target_handle")
        return dict(sequence=row["sequence"], read_ended=row["read_ended"],
            slots=[{k: s.get(k) for k in fields} for s in row["slots"]])

    def _disqualify(self, reason, observed):
        self.phase_chain_valid = False
        if reason not in self.disqualifications:
            self.disqualifications.append(reason)
            self.events.append(dict(event="roll_light_phase_trial_disqualified", reason=reason, observed=observed))

    def observe(self, row, *, now):
        if self.stopped:
            return f"p0-roll-light-stopped-{row.get('sequence')}", 0, 0
        self._valid_pair(row)
        if (tuple(s.get("local_id") for s in row["slots"]) != self._identities
                or not finite(now) or now <= self.last_now or row["sequence"] != self.last_sequence + 1
                or not 0 < row["read_ended"] - self.last_end <= .075
                or not 0 <= now - row["read_ended"] <= self.MAX_AGE_S or row.get("external_gap") is not False):
            raise RuntimeError("roll_light_observation_discontinuity_or_identity_change")
        self.last_now, self.last_sequence, self.last_end = now, row["sequence"], row["read_ended"]
        observed = self._observation(row)
        observed["checked_at"] = now
        self.observations.append(observed)
        self.final = observed
        clock, previous = self._clock(row["slots"][0], now), self._previous_clock
        if clock is None:
            self._clock_hole = True
            self.unknown_clocks.append(observed)
            if not self.requests:
                self.startup_unknown_clock_count += 1
                self.events.append(dict(event="roll_light_startup_clock_unknown", observed=observed,
                                        phase_trial_started=False, phase_filled=False))
            elif len(self.requests) == 1:
                self._disqualify("unknown_clock_before_light", observed)
        else:
            reliable_link = previous is not None and not self._clock_hole
            restart = reliable_link and previous[0] == clock[0] and previous[1] - clock[1] > .025
            changed = previous is None or previous[0] != clock[0]
            if changed or restart or self._clock_hole:
                instance = dict(index=len(self.animation_instances) + 1, internal_id=clock[0], phase_s=clock[1],
                    kind="same_id_phase_restart" if restart else "identity_after_clock_hole" if self._clock_hole else "animation_entry",
                    reliable_link=reliable_link, observation=observed,
                    previous_reliable_pair_read_ended=self._previous_at, current_pair_read_ended=row["read_ended"],
                    actual_onset_interval=None, exact_onset_known=False)
                self.animation_instances.append(instance)
                self.events.append(dict(event="roll_light_observed_animation_instance", **instance))
                if clock[0] == 27110:
                    if not self.requests or self.requests[0]["submit_started_at"] is None:
                        raise RuntimeError("roll_light_unrequested_forward_roll")
                    if self._first_roll_seen and reliable_link and (restart or changed):
                        if len(self.requests) < 2:
                            self._disqualify("first_roll_restarted_before_light", observed)
                    elif not self._first_roll_seen:
                        entry_in_window = clock[1] <= row["read_ended"] - self._previous_at + 1 / 30 + .005
                        self._first_roll_seen = reliable_link and entry_in_window
                        if not self._first_roll_seen and len(self.requests) < 2:
                            self._disqualify("forward_roll_entry_not_reliably_localized", observed)
            if self._first_roll_seen and clock[0] != 27110:
                self.first_exited = True
            if (len(self.requests) == 1 and not self._first_roll_seen
                    and clock[0] not in (10000000, 27110)):
                roll = self.requests[0]
                short_walk = (clock[0] in self.ROLL_ENTRY_WALK_IDS and roll["submit_started_at"] is not None
                              and row["read_ended"] <= roll["hold_deadline"] + self.MAX_AGE_S)
                if short_walk:
                    self.events.append(dict(event="roll_light_verified_W_entry_transition", observed=observed,
                        scope_evidence=self.ROLL_ENTRY_SCOPE_EVIDENCE, scope_sha256=self.ROLL_ENTRY_SCOPE_SHA256,
                        transition_guard_end=roll["hold_deadline"] + self.MAX_AGE_S,
                        guard_is_probe_eligibility_not_game_buffer_expiry=True))
                else:
                    self._disqualify("unexpected_stage_before_forward_roll", observed)
            if (reliable_link and previous[0] == clock[0] and not restart
                    and (abs(clock[2] - previous[2]) > .025
                         or clock[1] - previous[1] > row["read_ended"] - self._previous_at + 1 / 30 + .005)):
                if len(self.requests) == 1:
                    self._disqualify("unreliable_same_id_phase_progression", observed)
            self._previous_clock, self._previous_at, self._clock_hole = clock, row["read_ended"], False
        if self.hold_deadline is not None and now >= self.hold_deadline:
            self.events.append(dict(event="roll_light_direction_release_decision", at=now,
                                    deadline=self.hold_deadline, sequence=row["sequence"]))
            self.hold_deadline = None
        tactic = 0
        if not self.requests and now - self.started_at >= self.INITIAL_NONE_S:
            if clock is not None and clock[0] != 10000000:
                raise RuntimeError("roll_light_first_request_requires_observed_idle")
            if clock is not None:
                tactic = 1
                self.hold_deadline = now + self.HOLD_S
        elif (len(self.requests) == 1 and self.requests[0]["submit_started_at"] is not None
                and self._first_roll_seen and not self.first_exited and self.phase_chain_valid
                and clock is not None and clock[0] == 27110 and clock[1] >= self.light_phase_s):
            tactic = 2
        direction = int(self.hold_deadline is not None)
        if tactic:
            request_id = "p0-roll-light-roll" if tactic == 1 else "p0-roll-light-light"
            request = dict(request_id=request_id, index=len(self.requests) + 1, action=[direction, 0, tactic],
                decision_at=now, observation=observed, observation_age_s=now - row["read_ended"],
                target_roll_phase_s=self.light_phase_s if tactic == 2 else None,
                actual_roll_phase_s=clock[1] if tactic == 2 else None,
                submit_started_at=None, submit_returned_at=None, hold_deadline=self.hold_deadline)
            self.requests.append(request)
            self.events.append(dict(event="roll_light_request_decision", **deepcopy(request)))
            return request_id, direction, tactic
        return f"p0-roll-light-none-{row['sequence']}", direction, 0

    def submitted(self, request_id, *, started_at, returned_at):
        for request in self.requests:
            if request["request_id"] == request_id:
                if request["submit_started_at"] is not None:
                    raise RuntimeError("duplicate roll_light request submission")
                if (self.stopped or not finite(started_at) or not finite(returned_at)
                        or not request["decision_at"] <= started_at <= returned_at):
                    raise RuntimeError("roll_light submission after stop or invalid times")
                request.update(submit_started_at=started_at, submit_returned_at=returned_at)
                if request["action"][2] == 1:
                    self.hold_deadline = started_at + self.HOLD_S
                    request["hold_deadline"] = self.hold_deadline
                    self.phase_window_start = dict(sequence=request["observation"]["sequence"],
                        read_ended=request["observation"]["read_ended"], submit_started_at=started_at,
                        internal_id=10000000, startup_unknown_clocks_outside_window=self.startup_unknown_clock_count,
                        earlier_unknown_phases_filled=False)
                    self.events.append(dict(event="roll_light_phase_window_started", **self.phase_window_start))
                self.events.append(dict(event="roll_light_request_submitted", **deepcopy(request)))
                return

    def stop(self, reason, *, at):
        self.stopped, self.stop_reason, self.hold_deadline = True, reason, None
        self.events.append(dict(event="roll_light_probe_stopped", at=at, reason=reason,
                                actual_input_release_is_runtime_obligation=True))

    def summary(self):
        light = next((r for r in self.requests if r["action"][2] == 2 and r["submit_started_at"] is not None), None)
        ids = sorted({o["slots"][0]["animation_internal_id"] for o in self.observations
            if light is not None and o["read_ended"] > light["submit_started_at"]
            and self._clock(o["slots"][0], o["checked_at"]) is not None})
        return deepcopy(dict(version=self.VERSION, diagnostic_only=True, optimizer_steps=0,
            initial_none_s=self.INITIAL_NONE_S, light_roll_phase_s=self.light_phase_s,
            initial=self.initial, final=self.final, requests=self.requests, observations=self.observations,
            animation_instances=self.animation_instances, unknown_clock_observations=self.unknown_clocks,
            first_forward_roll_reliably_observed=self._first_roll_seen, first_roll_exited=self.first_exited,
            phase_chain_valid=self.phase_chain_valid, phase_window_start=self.phase_window_start,
            startup_unknown_clock_count=self.startup_unknown_clock_count, disqualifications=self.disqualifications,
            light_submitted=light is not None, post_light_observed_internal_ids=ids,
            outcome="one_light_submitted_observe_actual_response" if light else "light_phase_not_tested",
            mapping_verified=False, stopped=self.stopped, stop_reason=self.stop_reason,
            actuator=dict(forward_hold_s=self.HOLD_S, hold_from="actual_roll_submit_started_at",
                release_semantics="first subsequent control observation at or after deadline",
                light_does_not_extend_direction_hold=True, changes_training_mask=False,
                request_to_roll_walk_ids=sorted(self.ROLL_ENTRY_WALK_IDS),
                request_to_roll_walk_guard="100ms hold plus at most one 75ms control observation",
                walk_scope_evidence=self.ROLL_ENTRY_SCOPE_EVIDENCE, walk_scope_sha256=self.ROLL_ENTRY_SCOPE_SHA256),
            claim_limit="Temporal observed mapping evidence only; no forced Rolling R1, unique ownership or hidden-buffer inference.",
            events=self.events))
