"""Finite P0 running-to-Roll calibration; pure state machine, no device imports."""
from copy import deepcopy

from .roll_light_probe import RollLightProbe, finite
from .sprint_turn_guard import DIRECTIONS


class SprintRollProbe:
    """Four W+Space holds followed by the executor's existing running-Roll path.

    This deliberately sends only ``(direction=1, sprint=0, tactic=1)`` after
    a real observed running state.  It records execution evidence; it does
    not claim that a particular key edge uniquely caused an observed Roll.
    """

    VERSION = "p0-sprint-to-roll-v1"
    TRIALS = 4
    HOLD_S = 1.4
    HOLD_DIRECTION = 1
    ROLL_REQUEST_DIRECTION = 1
    ACCEPTED_ROLL_IDS = frozenset((27110,))
    PENDING_BODY_IDS = frozenset((10020210,))
    # The established fixed-forward P0 has no separate confirmation deadline:
    # retain its original single-ID behavior unless an explicit derived probe
    # opts in to a different, bounded acceptance contract.
    CONFIRMATION_TIMEOUT_S = None
    ACCEPTANCE_PROFILE = "fixed_forward_27110_only_v1"
    ROLL_ONSET_KEY = "first_reliable_27110"
    IDLE = 10000000
    RUN = 10020210
    ROLL = 27110
    # 2000000 was confirmed in this pair's preflight.  The remaining entries
    # are narrowly observed non-attacking stationary/passive variants already
    # accepted by the earlier P0 probes; anything else stops before input.
    PASSIVE_PEER_IDS = frozenset((10000000, 10026020, 10026030, 2000000, 2026020, 2026030))

    def __init__(self, baseline, *, now):
        RollLightProbe._valid_pair(baseline)
        own, peer = baseline["slots"]
        clock = RollLightProbe._clock(own, now)
        if (clock is None or clock[0] != self.IDLE
                or own.get("animation_a") != self.IDLE or own.get("animation_b") != self.IDLE):
            raise RuntimeError("sprint_roll_requires_reliable_own_idle")
        self._require_passive_peer(peer, now)
        if own.get("locked") is not True or own.get("lock_target_handle") != peer.get("local_id"):
            raise RuntimeError("sprint_roll_requires_lock")
        self.initial = RollLightProbe._observation(baseline)
        self.identities = tuple(slot.get("local_id") for slot in baseline["slots"])
        self.baseline_hp = tuple(slot.get("hp") for slot in baseline["slots"])
        self.started_at = self.stage_at = now
        self.stage = "ready"
        self.last_sequence, self.last_end = baseline["sequence"], baseline["read_ended"]
        self.final = self.initial
        self.trials, self.requests, self.events, self.input_events = [], [], [], []
        self.done = self.stopped = False
        self.stop_reason = None

    @classmethod
    def _require_passive_peer(cls, peer, now):
        if any(peer.get(key) not in cls.PASSIVE_PEER_IDS for key in ("animation_a", "animation_b")):
            raise RuntimeError("sprint_roll_peer_not_confirmed_passive_AB")
        clock = RollLightProbe._clock(peer, now)
        if clock is not None and clock[0] not in cls.PASSIVE_PEER_IDS:
            raise RuntimeError("sprint_roll_peer_clock_not_confirmed_passive")
        return clock

    @staticmethod
    def _input_valid(state):
        return (isinstance(state, dict) and state.get("enabled") is True and not state.get("fault_reason")
                and isinstance(state.get("held"), list) and isinstance(state.get("pending"), dict))

    def _request(self, role, row, now, action):
        trial = self.trials[-1]
        request_id = trial["request_prefix"] + "-" + role
        if any(item["request_id"] == request_id for item in self.requests):
            raise RuntimeError("sprint_roll_duplicate_request")
        self.requests.append(dict(request_id=request_id, role=role, trial=trial["trial"], action=list(action),
            decision_at=now, source_sequence=row["sequence"], source_read_ended=row["read_ended"],
            source_observation=RollLightProbe._observation(row), input=deepcopy(row["input"]),
            submit_started_at=None, submit_returned_at=None))
        if role == "roll":
            trial["roll_decision_at"] = now
            trial["roll_request_id"] = request_id
        return (request_id, *action)

    @staticmethod
    def _roll_observation(row, own, clock):
        """Infer from the slot's clock timestamp, retaining read-time uncertainty."""
        sample_ended, read_started = own.get("sample_ended"), own.get("read_started")
        onset = sample_ended - clock[1]
        lower = None if not finite(read_started) else read_started - clock[1]
        return dict(sequence=row["sequence"], observed_at=row["read_ended"], clock_sample_ended_at=sample_ended,
            clock_read_started_at=read_started, animation_id=clock[0], phase_s=clock[1], duration_s=clock[2],
            estimated_onset_at=onset, onset_read_window_bracket_at=[lower, onset],
            source="reliable_internal_clock_slot_sample_ended_minus_phase")

    def submitted(self, request_id, *, started_at, returned_at):
        request = next((item for item in self.requests if item["request_id"] == request_id), None)
        if request is None:
            return
        if (self.stopped or request["submit_started_at"] is not None
                or not request["decision_at"] <= started_at <= returned_at):
            raise RuntimeError("sprint_roll_invalid_or_duplicate_submission")
        request.update(submit_started_at=started_at, submit_returned_at=returned_at)

    def record_input_events(self, events):
        for event in events:
            if event.get("event") == "key_event" and event.get("operation") == "press" and event.get("key") in ("light", "heavy", "skill"):
                raise RuntimeError("sprint_roll_unexpected_attack_key")
            self.input_events.append(deepcopy(event))
            if event.get("event") != "key_event" or event.get("key") != "space" or event.get("operation") not in ("press", "release"):
                continue
            stamp = event.get("monotonic")
            if not finite(stamp):
                continue
            for trial in self.trials:
                prefix = trial["request_prefix"]
                request_id = event.get("request_id")
                if request_id == prefix + "-hold" and event["operation"] == "press":
                    trial.setdefault("space_hold_press_at", stamp)
                elif request_id == prefix + "-roll":
                    trial.setdefault("roll_space_events", []).append(dict(operation=event["operation"], at=stamp,
                        request_id=request_id, held_after=deepcopy(event.get("held_after"))))

    def _validate(self, row, now):
        RollLightProbe._valid_pair(row)
        if (row["sequence"] != self.last_sequence + 1 or row.get("external_gap") is not False
                or not 0 < row["read_ended"] - self.last_end <= .075
                or not 0 <= now - row["read_ended"] <= .075
                or row.get("hp_micro", {}).get("complete") is not True):
            raise RuntimeError("sprint_roll_observation_or_HP_gap")
        own, peer = row["slots"]
        if (tuple(slot.get("local_id") for slot in row["slots"]) != self.identities
                or tuple(slot.get("hp") for slot in row["slots"]) != self.baseline_hp
                or own.get("locked") is not True or own.get("lock_target_handle") != peer.get("local_id")
                or not finite(own.get("stamina_raw")) or own["stamina_raw"] <= 0
                or not self._input_valid(row.get("input"))):
            raise RuntimeError("sprint_roll_identity_HP_lock_stamina_or_input_invalid")
        peer_clock = self._require_passive_peer(peer, now)
        own_clock = RollLightProbe._clock(own, now)
        if own_clock is None:
            raise RuntimeError("sprint_roll_own_clock_unreliable")
        self.last_sequence, self.last_end = row["sequence"], row["read_ended"]
        self.final = RollLightProbe._observation(row)
        return own_clock, peer_clock

    def observe(self, row, *, now):
        if self.stopped:
            raise RuntimeError("sprint_roll_observe_after_stop")
        own_clock, peer_clock = self._validate(row, now)
        none = ("p0-sprint-roll-none-" + str(row["sequence"]), 0, 0, 0)
        if self.done:
            return none
        if now - self.started_at > 30. or now - self.stage_at > 6.:
            raise RuntimeError("sprint_roll_bounded_stage_timeout:" + self.stage)
        own, peer = row["slots"]
        held, pending = row["input"]["held"], row["input"]["pending"]
        peer_evidence = dict(sequence=row["sequence"], at=row["read_ended"], animation_a=peer.get("animation_a"),
            animation_b=peer.get("animation_b"), clock=None if peer_clock is None else list(peer_clock))
        if self.stage == "ready":
            idle = own_clock[0] == self.IDLE and own.get("animation_a") == own.get("animation_b") == self.IDLE
            if idle and not held and not pending:
                number = len(self.trials) + 1
                self.trials.append(dict(trial=number, request_prefix="p0-sprint-roll-" + str(number),
                    peer_at_hold=peer_evidence, roll_observations=[], roll_space_events=[]))
                self.stage, self.stage_at = "hold", now
                return self._request("hold", row, now, (self.HOLD_DIRECTION, 1, 0))
            return none
        trial = self.trials[-1]
        if self.stage == "hold":
            press = trial.get("space_hold_press_at")
            if press is not None and row["read_ended"] > press and (not {*DIRECTIONS[self.HOLD_DIRECTION], "space"} <= set(held) or pending):
                raise RuntimeError("sprint_roll_actual_hold_interrupted")
            if (press is not None and own_clock[0] == self.RUN and {*DIRECTIONS[self.HOLD_DIRECTION], "space"} <= set(held) and not pending
                    and row["read_ended"] - press >= self.HOLD_S):
                trial.update(roll_source_sequence=row["sequence"], roll_source_read_ended=row["read_ended"],
                    roll_source_clock=list(own_clock), actual_space_hold_before_roll_s=row["read_ended"] - press,
                    peer_at_roll=peer_evidence)
                self.stage, self.stage_at = "roll_pending", now
                # This is intentionally the verified current-running arbitration path.
                return self._request("roll", row, now, (self.ROLL_REQUEST_DIRECTION, 0, 1))
            return (none[0], self.HOLD_DIRECTION, 0, 0)
        if self.stage == "roll_pending":
            if own_clock[0] in self.ACCEPTED_ROLL_IDS:
                record = self._roll_observation(row, own, own_clock)  # _clock admitted exactly 1x speed.
                trial["roll_observations"].append(record)
                trial.setdefault(self.ROLL_ONSET_KEY, record)
                self.stage, self.stage_at = "settle", now
                return self._request("settle", row, now, (0, 0, 0))
            if (self.CONFIRMATION_TIMEOUT_S is not None
                    and now-self.stage_at > self.CONFIRMATION_TIMEOUT_S + 1e-9):
                raise RuntimeError("sprint_roll_confirmation_timeout")
            if own_clock[0] not in self.PENDING_BODY_IDS:
                raise RuntimeError("sprint_roll_expected_27110_not_observed")
            return (none[0], self.HOLD_DIRECTION, 0, 0)
        if self.stage == "settle":
            if own_clock[0] in self.ACCEPTED_ROLL_IDS:
                trial["roll_observations"].append(self._roll_observation(row, own, own_clock))
            idle = own_clock[0] == self.IDLE and own.get("animation_a") == own.get("animation_b") == self.IDLE
            if idle and not held and not pending:
                trial["recovered_idle_at"] = row["read_ended"]
                trial["peer_at_recovery"] = peer_evidence
                trial["complete"] = True
                self.done = len(self.trials) == self.TRIALS
                self.stage, self.stage_at = ("done" if self.done else "ready"), now
            return none
        raise RuntimeError("sprint_roll_unknown_stage")

    def stop(self, reason, *, at):
        self.stopped, self.stop_reason = True, reason
        self.events.append(dict(event="probe_stopped", at=at, reason=reason))

    def summary(self):
        trials = deepcopy(self.trials)
        for trial in trials:
            edge_ops = [event["operation"] for event in trial.get("roll_space_events", [])]
            trial["roll_space_release_repress_release_observed"] = edge_ops == ["release", "press", "release"]
            onset = trial.get(self.ROLL_ONSET_KEY)
            trial["actual_roll_onset"] = onset
            trial["actual_roll_animation_id"] = None if onset is None else onset["animation_id"]
            if onset is not None:
                decision = trial.get("roll_decision_at")
                releases = [event["at"] for event in trial.get("roll_space_events", []) if event["operation"] == "release"]
                trial["roll_decision_to_estimated_onset_s"] = None if decision is None else onset["estimated_onset_at"] - decision
                trial["last_roll_space_release_to_estimated_onset_s"] = None if not releases else onset["estimated_onset_at"] - releases[-1]
        return dict(version=self.VERSION, diagnostic_only=True, optimizer_steps=0, requested_attempts=self.TRIALS,
            actual_space_hold_minimum_s=self.HOLD_S, required_roll_action=[self.ROLL_REQUEST_DIRECTION, 0, 1], expected_roll_animation_id=self.ROLL,
            expected_roll_animation_ids=sorted(self.ACCEPTED_ROLL_IDS), hold_direction=self.HOLD_DIRECTION,
            acceptance_profile=self.ACCEPTANCE_PROFILE, confirmation_timeout_s=self.CONFIRMATION_TIMEOUT_S,
            pending_locomotion_animation_ids=sorted(self.PENDING_BODY_IDS),
            passive_peer_animation_ids=sorted(self.PASSIVE_PEER_IDS), done=self.done, stage=self.stage,
            stopped=self.stopped, stop_reason=self.stop_reason, initial=self.initial, final=self.final,
            trials=trials, requests=self.requests, input_events=self.input_events,
            mapping_verified=False, claim_limit="Four finite mechanics only. Reliable 27110 timing and key edges document observation, not unique key causality or all-context behavior; Light/Heavy/Skill are forbidden.")


class RetapGapSprintRollProbe(SprintRollProbe):
    """Explicit P0-only Roll-family confirmation for the retap-gap A/B test.

    It changes neither the sampled action nor the input scheduler.  The
    profile only recognizes the already-observed Dodge family after an
    explicit ``--retap-gap-s`` choice, while keeping a short bounded pending
    interval and rejecting any reliable non-locomotion body state.
    """

    VERSION = "p0-sprint-to-roll-retap-gap-family-v1"
    ACCEPTED_ROLL_IDS = frozenset((27110, 27111, 27112, 27113))
    PENDING_BODY_IDS = frozenset((10020210, 10020110, 10020111, 10020112, 10020113))
    CONFIRMATION_TIMEOUT_S = .35
    ACCEPTANCE_PROFILE = "explicit_retap_gap_roll_family_27110_27113_v1"
    ROLL_ONSET_KEY = "first_reliable_roll"

    def summary(self):
        result = super().summary()
        # This profile has no verified direction-to-ID mapping; preserve the
        # observed ID on every trial and do not describe 27110 as mandatory.
        result.pop("expected_roll_animation_id", None)
        result["accepted_roll_animation_ids"] = sorted(self.ACCEPTED_ROLL_IDS)
        result["claim_limit"] = (
            "Four finite explicit-retap-gap mechanics. A reliable observed "
            "27110..27113 ID confirms this P0 request only within the "
            "bounded pending interval; it does not establish a fixed "
            "direction-to-ID mapping or all-context behavior."
        )
        return result


class ReverseSprintRollProbe(RetapGapSprintRollProbe):
    """P0-only W running -> S Roll; never relax the production turn mask."""

    VERSION = "p0-running-W-to-S-roll-v1"
    ROLL_REQUEST_DIRECTION = 3
    ACCEPTANCE_PROFILE = "explicit_reverse_roll_family_v1"
    # Reviewed backward walking body in sprint_attack_gate.py; observed on
    # the W release -> S press transition in reverse174_retry1. Not a Roll.
    PENDING_BODY_IDS = RetapGapSprintRollProbe.PENDING_BODY_IDS | frozenset((10020011,))

    def observe(self, row, *, now):
        action = super().observe(row, now=now)
        # Keep the requested S through input acceptance. The original forward
        # probe held W here because its run and Roll headings were identical.
        if self.stage == "roll_pending" and action[3] == 0:
            return (action[0], self.ROLL_REQUEST_DIRECTION, action[2], action[3])
        return action

    def summary(self):
        result = super().summary()
        result["claim_limit"] = (
            "Four P0 W-running to S-Roll attempts only. Inspect physical key "
            "order and actual displacement; no production mask change, learned "
            "behavior, or universal turn-stumble safety is claimed."
        )
        return result
