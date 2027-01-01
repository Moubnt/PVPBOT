"""Finite, pure Light -> Roll (+ optional Light) execution diagnostic.

No input, memory, network or model imports. Timed requests are observations of
intent, never evidence that an input buffered, overwrote or cleared a buffer.
"""
from copy import deepcopy

from pvpbot2.roll_light_probe import RollLightProbe, finite


class LightRollProbe:
    VERSION = "p0-light-roll-single-followup-v1"
    HOLD_S = .100
    INITIAL_NONE_S = .200
    MAX_AGE_S = .075
    IDLE = 10000000
    LIGHT = 27032000
    # Exact IDs already individually covered by the fixed D scope. 27500 is
    # deliberately absent; this list is diagnostic, never a training mask.
    ROLL_IDS = frozenset((27110, 27111, 27112, 27113))
    _clock = RollLightProbe._clock
    _valid_pair = staticmethod(RollLightProbe._valid_pair)
    _observation = staticmethod(RollLightProbe._observation)

    def __init__(self, baseline, *, now, roll_phase_s, followup_light_delay_s=None):
        if not finite(roll_phase_s) or not 0 <= roll_phase_s <= 1.5:
            raise ValueError("Roll phase must be finite in [0,1.5] seconds")
        if (followup_light_delay_s is not None and
                (not finite(followup_light_delay_s) or not .05 <= followup_light_delay_s <= .5)):
            raise ValueError("Followup Light delay must be absent or finite in [.05,.5] seconds")
        guard = RollLightProbe(baseline, now=now, light_phase_s=0.)
        if any(self._clock(s, now) is None or self._clock(s, now)[0] != self.IDLE
               or s.get("animation_a") != self.IDLE or s.get("animation_b") != self.IDLE
               for s in baseline["slots"]):
            raise RuntimeError("light_roll_baseline_requires_reliable_idle_pair")
        self.started_at = self.last_now = now
        self.roll_phase_s = float(roll_phase_s)
        self.followup_light_delay_s = followup_light_delay_s
        self.initial, self.final = deepcopy(guard.initial), deepcopy(guard.initial)
        self.identities = tuple(s["local_id"] for s in baseline["slots"])
        self.last_sequence, self.last_end = baseline["sequence"], baseline["read_ended"]
        self.previous_clock = self._clock(baseline["slots"][0], now)
        self.previous_at = self.last_end
        self.clock_hole = False
        self.first_light_seen = self.first_light_exited = False
        self.phase_chain_valid = self.observation_chain_valid = True
        self.followup_suppressed = False
        self.hold_deadline = None
        self.stopped, self.stop_reason = False, None
        self.requests, self.events, self.animation_instances, self.unknown_clocks = [], [], [], []
        self.runtime_key_events = []
        self.observations, self.disqualifications = [deepcopy(self.initial)], []

    def _request(self, role):
        return next((r for r in self.requests if r["role"] == role), None)

    def _disqualify(self, reason, observed):
        self.phase_chain_valid = False
        if reason not in self.disqualifications:
            self.disqualifications.append(reason)
            self.events.append(dict(event="light_roll_phase_disqualified", reason=reason, observed=observed))

    def observe(self, row, *, now):
        if self.stopped:
            return f"p0-light-roll-stopped-{row.get('sequence')}", 0, 0
        self._valid_pair(row)
        if (tuple(s.get("local_id") for s in row["slots"]) != self.identities
                or not finite(now) or now <= self.last_now or row["sequence"] != self.last_sequence + 1
                or not 0 < row["read_ended"] - self.last_end <= self.MAX_AGE_S
                or not 0 <= now - row["read_ended"] <= self.MAX_AGE_S
                or row.get("external_gap") is not False):
            raise RuntimeError("light_roll_observation_discontinuity_or_identity_change")
        self.last_now, self.last_sequence, self.last_end = now, row["sequence"], row["read_ended"]
        observed = self._observation(row)
        observed["checked_at"] = now
        self.observations.append(observed)
        self.final = observed
        clock, previous = self._clock(row["slots"][0], now), self.previous_clock
        first, roll = self._request("initial_light"), self._request("roll")
        link_valid = False
        if clock is None:
            self.clock_hole = True
            self.unknown_clocks.append(observed)
            if first is not None:
                self.observation_chain_valid = False
                if roll is None:self._disqualify("unknown_clock_before_roll", observed)
            self.events.append(dict(event="light_roll_unknown_clock", observed=observed,
                                    phase_trial_started=first is not None, phase_filled=False))
        else:
            link_valid = previous is not None and not self.clock_hole
            restart = link_valid and previous[0] == clock[0] and previous[1] - clock[1] > .025
            changed = previous is None or previous[0] != clock[0]
            phase_local = clock[1] <= row["read_ended"] - self.previous_at + 1 / 30 + .005
            if changed or restart or self.clock_hole:
                instance = dict(index=len(self.animation_instances)+1, internal_id=clock[0], phase_s=clock[1],
                    kind="same_id_phase_restart" if restart else "identity_after_clock_hole" if self.clock_hole else "animation_entry",
                    reliable_link=link_valid, entry_phase_localized=phase_local,
                    observation=observed, previous_pair_read_ended=self.previous_at,
                    current_pair_read_ended=row["read_ended"], exact_onset_known=False,
                    strict_new_roll=clock[0] in self.ROLL_IDS and link_valid and phase_local)
                if roll is not None and roll["submit_started_at"] is not None:
                    instance["after_roll_request"] = row["read_ended"] > roll["submit_started_at"]
                    instance["request_to_observed_entry_s"] = row["read_ended"]-roll["submit_started_at"]
                self.animation_instances.append(instance)
                self.events.append(dict(event="light_roll_observed_animation_instance", **deepcopy(instance)))
                if clock[0] == self.LIGHT:
                    if first is None or first["submit_started_at"] is None:
                        raise RuntimeError("light_roll_unrequested_initial_attack")
                    if not self.first_light_seen:
                        self.first_light_seen = link_valid and phase_local
                        if not self.first_light_seen:self._disqualify("initial_light_entry_not_localized", observed)
                    elif roll is None:
                        self._disqualify("initial_light_restarted_before_roll", observed)
            if self.first_light_seen and clock[0] != self.LIGHT:self.first_light_exited = True
            if first is not None and roll is None and not self.first_light_seen and clock[0] not in (self.IDLE,self.LIGHT):
                self._disqualify("unexpected_animation_before_initial_light", observed)
            if (link_valid and previous[0] == clock[0] and not restart and
                    (abs(clock[2]-previous[2]) > .025 or
                     clock[1]-previous[1] > row["read_ended"]-self.previous_at+1/30+.005)):
                self.observation_chain_valid = False
                if roll is None:self._disqualify("unreliable_same_id_phase_progression", observed)
            self.previous_clock, self.previous_at, self.clock_hole = clock, row["read_ended"], False
        if self.hold_deadline is not None and now >= self.hold_deadline:
            self.events.append(dict(event="light_roll_direction_release_decision", at=now,
                                    deadline=self.hold_deadline, sequence=row["sequence"]))
            self.hold_deadline = None
        role, tactic = None, 0
        if first is None and now-self.started_at >= self.INITIAL_NONE_S and clock is not None:
            own, enemy = row["slots"]
            if (clock[0] != self.IDLE or not finite(own.get("stamina_raw")) or own["stamina_raw"] <= 0
                    or own.get("locked") is not True or own.get("lock_target_observed") is not True
                    or own.get("lock_target_handle") != enemy.get("local_id")):
                raise RuntimeError("light_roll_initial_request_requires_idle_positive_SP_correct_lock")
            role, tactic = "initial_light", 2
        elif (first is not None and first["submit_started_at"] is not None and roll is None
                and self.first_light_seen and not self.first_light_exited and self.phase_chain_valid
                and clock is not None and clock[0] == self.LIGHT and clock[1] >= self.roll_phase_s):
            role, tactic = "roll", 1
            self.hold_deadline = now+self.HOLD_S
        elif (roll is not None and roll["submit_started_at"] is not None
                and self.followup_light_delay_s is not None and self._request("followup_light") is None
                and not self.followup_suppressed and now >= roll["submit_started_at"]+self.followup_light_delay_s):
            target = roll["submit_started_at"]+self.followup_light_delay_s
            if clock is None or not self.observation_chain_valid or now-target > self.MAX_AGE_S:
                self.followup_suppressed = True
                self.events.append(dict(event="light_roll_followup_suppressed", at=now, target=target,
                    reason="unknown_or_unreliable_clock_or_late_observation", observed=observed))
            else:role, tactic = "followup_light", 2
        direction = int(self.hold_deadline is not None)
        if role is None:return f"p0-light-roll-none-{row['sequence']}", direction, 0
        request_id = "p0-light-roll-"+role
        request = dict(request_id=request_id, role=role, action=[direction,0,tactic], decision_at=now,
            observation=observed, observation_age_s=now-row["read_ended"],
            actual_internal_id=clock[0], actual_phase_s=clock[1],
            target_light_phase_s=self.roll_phase_s if role == "roll" else None,
            target_after_roll_delay_s=self.followup_light_delay_s if role == "followup_light" else None,
            decision_after_roll_submit_s=None if role != "followup_light" else now-roll["submit_started_at"],
            submit_started_at=None, submit_returned_at=None, hold_deadline=self.hold_deadline)
        self.requests.append(request)
        self.events.append(dict(event="light_roll_request_decision", **deepcopy(request)))
        return request_id, direction, tactic

    def submitted(self, request_id, *, started_at, returned_at):
        for request in self.requests:
            if request["request_id"] != request_id:continue
            if request["submit_started_at"] is not None:raise RuntimeError("duplicate light_roll request submission")
            if (self.stopped or not finite(started_at) or not finite(returned_at)
                    or not request["decision_at"] <= started_at <= returned_at):
                raise RuntimeError("light_roll submission after stop or invalid times")
            request.update(submit_started_at=started_at, submit_returned_at=returned_at)
            if request["role"] == "roll":
                self.hold_deadline = started_at+self.HOLD_S
                request["hold_deadline"] = self.hold_deadline
            if request["role"] == "followup_light":
                request["actual_submit_after_roll_s"] = started_at-self._request("roll")["submit_started_at"]
            self.events.append(dict(event="light_roll_request_submitted", **deepcopy(request)))
            return

    def stop(self, reason, *, at):
        self.stopped, self.stop_reason, self.hold_deadline = True, reason, None
        self.events.append(dict(event="light_roll_probe_stopped", at=at, reason=reason,
                                actual_input_release_is_runtime_obligation=True))

    def record_input_events(self, events):
        """Post-hoc executor evidence; never used as a guessed buffer state."""
        self.runtime_key_events.extend(deepcopy([e for e in events if e.get("event") == "key_event"]))

    def summary(self):
        roll = self._request("roll")
        submitted = roll is not None and roll["submit_started_at"] is not None
        strict_rolls = [a for a in self.animation_instances if a["strict_new_roll"] and a.get("after_roll_request")]
        request_evidence = deepcopy(self.requests)
        for request in request_evidence:
            request["runtime_key_events"] = [deepcopy(e) for e in self.runtime_key_events
                                            if e.get("request_id") == request["request_id"]]
        def press(role,key):
            request=self._request(role)
            return next((e["monotonic"] for e in self.runtime_key_events if request is not None and
                e.get("request_id")==request["request_id"] and e.get("key")==key and e.get("operation")=="press"),None)
        space_at,follow_at=press("roll","space"),press("followup_light","light")
        final_clock = self._clock(self.final["slots"][0], self.final["checked_at"])
        final_idle = (final_clock is not None and final_clock[0] == self.IDLE and
                      all(self.final["slots"][0].get(k) == self.IDLE for k in ("animation_a","animation_b")))
        return deepcopy(dict(version=self.VERSION, diagnostic_only=True, optimizer_steps=0,
            roll_light_phase_s=self.roll_phase_s, followup_light_delay_s=self.followup_light_delay_s,
            initial_none_s=self.INITIAL_NONE_S, initial=self.initial, final=self.final,
            requests=request_evidence, observations=self.observations, events=self.events,
            animation_instances=self.animation_instances, unknown_clock_observations=self.unknown_clocks,
            first_light_reliably_observed=self.first_light_seen, first_light_exited=self.first_light_exited,
            phase_chain_valid=self.phase_chain_valid, post_request_observation_chain_valid=self.observation_chain_valid,
            disqualifications=self.disqualifications, roll_submitted=submitted,
            followup_light_suppressed=self.followup_suppressed,
            strict_new_roll_lower_bound=len(strict_rolls), strict_new_rolls=strict_rolls,
            strict_new_rolls_by_id={str(i):sum(a["internal_id"]==i for a in strict_rolls) for i in sorted(self.ROLL_IDS)},
            final_self_reliable_idle=final_idle, action_chain_exit_observed=bool(self.first_light_seen and
                final_idle and self.observation_chain_valid),
            outcome="roll_requested_observe_response" if submitted else "roll_phase_not_tested",
            followup_timing=dict(scheduled_from="roll_submit_started_at_not_physical_Space",
                runtime_space_press_at=space_at, runtime_followup_light_press_at=follow_at,
                runtime_press_delay_s=None if space_at is None or follow_at is None else follow_at-space_at,
                roll_submit_to_runtime_space_s=None if space_at is None else space_at-roll["submit_started_at"],
                OS_edges_source="os_keys.jsonl; independently sampled intervals, not exact 5ms"),
            mapping_verified=False, cache_clear_proof_generated=False, stopped=self.stopped, stop_reason=self.stop_reason,
            actuator=dict(direction=1,forward_hold_s=self.HOLD_S,hold_from="actual_roll_submit_started_at",
                release_semantics="first subsequent control observation at or after deadline",
                followup_light_does_not_extend_direction_hold=True,changes_training_mask=False),
            claim_limit="Observed sequence and execution only. No roll is not proof of rejection; a later roll is not unique buffer ownership or clear proof."))
