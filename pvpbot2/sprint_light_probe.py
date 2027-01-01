"""Three diagnostic run/release/Light attempts, with no game/input imports."""
from copy import deepcopy

from .roll_light_probe import RollLightProbe, finite


class SprintLightProbe:
    VERSION = "sprint-release-next-observation-light-probe-v2-passive-turn"
    TRIALS = 3
    HOLD_S = 1.25
    IDLE = 10000000
    RUN = 10020210
    # The release-only target can turn as the runner passes it. This exact
    # non-attacking turn was observed in probe001 and is in the fixed scope.
    PASSIVE_TARGET_IDS = frozenset((10000000, 10026030))
    ROLL_IDS = frozenset((27110, 27111, 27112, 27113, 10027010))
    RESPONSE_IDS = frozenset((27032000, 27032010, 27032020, 27032030,
                             27032040, 27032050, 27032200, 27032300, 27031710, 27031719))

    def __init__(self, baseline, *, now):
        guard = RollLightProbe(baseline, now=now, light_phase_s=0.)
        if any(RollLightProbe._clock(s, now) is None
               or RollLightProbe._clock(s, now)[0] != self.IDLE
               or s.get("animation_a") != self.IDLE or s.get("animation_b") != self.IDLE
               for s in baseline["slots"]):
            raise RuntimeError("sprint_light_requires_idle_pair")
        self.initial = guard.initial
        self.identities = tuple(s["local_id"] for s in baseline["slots"])
        self.started_at = self.stage_at = now
        self.stage = "ready"
        self.last_sequence = baseline["sequence"]
        self.last_end = baseline["read_ended"]
        self.final = self.initial
        self.trials, self.requests, self.events, self.input_events = [], [], [], []
        self.stopped = False
        self.stop_reason = None
        self.done = False

    def record_input_events(self, events):
        for event in events:
            if event.get("event") != "key_event":
                continue
            self.input_events.append(deepcopy(event))
            for trial in self.trials:
                prefix = trial["request_prefix"]
                stamp = event.get("monotonic")
                if not finite(stamp):
                    continue
                request = event.get("request_id")
                if request == prefix + "-hold" and event.get("key") == "space" and event.get("operation") == "press":
                    trial.setdefault("space_press_at", stamp)
                elif request == prefix + "-release" and event.get("key") == "space" and event.get("operation") == "release":
                    trial.setdefault("space_release_at", stamp)
                elif request == prefix + "-light" and event.get("key") == "light" and event.get("operation") == "press":
                    trial.setdefault("light_press_at", stamp)

    def _request(self, role, row, now, direction, sprint, tactic):
        trial = self.trials[-1]
        request_id = trial["request_prefix"] + "-" + role
        self.requests.append(dict(request_id=request_id, role=role, trial=trial["trial"],
            action=[direction, sprint, tactic], decision_at=now,
            observation=RollLightProbe._observation(row), input=deepcopy(row["input"]),
            submit_started_at=None, submit_returned_at=None))
        trial[role + "_source_sequence"] = row["sequence"]
        trial[role + "_source_read_ended"] = row["read_ended"]
        return request_id, direction, sprint, tactic

    def submitted(self, request_id, *, started_at, returned_at):
        request = next((r for r in self.requests if r["request_id"] == request_id), None)
        if request is not None:
            if (self.stopped or request["submit_started_at"] is not None
                    or not request["decision_at"] <= started_at <= returned_at):
                raise RuntimeError("sprint_light_invalid_or_duplicate_submission")
            request.update(submit_started_at=started_at, submit_returned_at=returned_at)

    def observe(self, row, *, now):
        if self.stopped:
            raise RuntimeError("sprint_light_observe_after_stop")
        RollLightProbe._valid_pair(row)
        if (row["sequence"] != self.last_sequence + 1 or row.get("external_gap") is not False
                or not 0 < row["read_ended"] - self.last_end <= .075
                or not 0 <= now - row["read_ended"] <= .075
                or row.get("hp_micro", {}).get("complete") is not True):
            raise RuntimeError("sprint_light_observation_or_HP_gap")
        own, enemy = row["slots"]
        if tuple(s.get("local_id") for s in row["slots"]) != self.identities:
            raise RuntimeError("sprint_light_identity_changed")
        if (own.get("locked") is not True or own.get("lock_target_handle") != enemy.get("local_id")
                or not finite(own.get("stamina_raw")) or own["stamina_raw"] <= 0):
            raise RuntimeError("sprint_light_lock_or_stamina_invalid")
        state = row.get("input", {})
        if state.get("enabled") is not True or state.get("fault_reason") or not isinstance(state.get("held"), list) or not isinstance(state.get("pending"), dict):
            raise RuntimeError("sprint_light_input_state_invalid")
        held, pending = state["held"], state["pending"]
        clock = RollLightProbe._clock(own, now)
        enemy_clock = RollLightProbe._clock(enemy, now)
        self.last_sequence, self.last_end = row["sequence"], row["read_ended"]
        self.final = RollLightProbe._observation(row)
        trial = self.trials[-1] if self.trials and not self.done else None
        if trial is not None:
            if clock is None:
                trial["clock_unknown_sequences"].append(row["sequence"])
            elif clock[0] in self.ROLL_IDS:
                trial["roll_observations"].append(dict(sequence=row["sequence"], at=row["read_ended"], id=clock[0], phase=clock[1]))
            if self.stage == "response" and clock is not None and clock[0] in self.RESPONSE_IDS:
                trial["responses"].append(dict(sequence=row["sequence"], at=row["read_ended"], id=clock[0], phase=clock[1]))
        none = (f"p0-sprint-light-none-{row['sequence']}", 0, 0, 0)
        if self.done:
            return none
        if now - self.stage_at > (4. if self.stage in ("hold", "released") else 9.):
            raise RuntimeError("sprint_light_stage_timeout:" + self.stage)
        idle_pair = (clock is not None and enemy_clock is not None
                     and clock[0] == enemy_clock[0] == self.IDLE
                     and all(s.get("animation_a") == s.get("animation_b") == self.IDLE for s in row["slots"]))
        if self.stage == "ready":
            if idle_pair and not held and not pending:
                number = len(self.trials) + 1
                self.trials.append(dict(trial=number, request_prefix=f"p0-sprint-light-{number}",
                    clock_unknown_sequences=[], roll_observations=[], responses=[]))
                self.stage, self.stage_at = "hold", now
                return self._request("hold", row, now, 1, 1, 0)
            return none
        if self.stage == "hold":
            if (enemy_clock is None or enemy_clock[0] not in self.PASSIVE_TARGET_IDS
                    or any(enemy.get(k) not in self.PASSIVE_TARGET_IDS for k in ("animation_a", "animation_b"))):
                raise RuntimeError("sprint_light_peer_not_idle_during_run")
            press = trial.get("space_press_at")
            if press is not None and row["read_ended"] > press and "space" not in held:
                raise RuntimeError("sprint_light_space_hold_interrupted")
            if press is not None and row["read_ended"] > press and "w" not in held:
                raise RuntimeError("sprint_light_direction_hold_interrupted")
            if trial["roll_observations"]:
                raise RuntimeError("sprint_light_roll_before_release")
            if (press is not None and row["read_ended"] - press >= self.HOLD_S
                    and clock is not None and clock[0] == self.RUN and "space" in held and "w" in held and not pending):
                trial["release_source_run_clock"] = list(clock)
                trial["observed_hold_before_release_s"] = row["read_ended"] - press
                trial["w_held_at_release_source"] = True
                self.stage, self.stage_at = "released", now
                return self._request("release", row, now, 1, 2, 0)
            return none[0], 1, 0, 0
        if self.stage == "released":
            release = trial.get("space_release_at")
            if "w" not in held:
                raise RuntimeError("sprint_light_direction_hold_interrupted")
            if trial["roll_observations"]:
                trial["light_skipped_reason"] = "roll_observed_after_release"
                self.stage, self.stage_at = "response", now
                return none
            if (release is not None and finite(row.get("monotonic")) and row["monotonic"] > release
                    and row["sequence"] > trial["release_source_sequence"]
                    and "space" not in held and not pending and clock is not None):
                trial["light_source_clock"] = list(clock)
                trial["w_held_before_light"] = True
                self.stage, self.stage_at = "response", now
                # Keep the same direction for Light: isolate releasing Space,
                # then drop direction on the following control observation.
                return self._request("light", row, now, 1, 0, 2)
            return none[0], 1, 0, 0
        if self.stage == "response":
            if trial["responses"] or trial.get("light_skipped_reason"):
                if idle_pair and not held and not pending:
                    trial["idle_pair_after_at"] = row["read_ended"]
                    self.done = len(self.trials) == self.TRIALS
                    self.stage, self.stage_at = ("done" if self.done else "ready"), now
            return none
        raise RuntimeError("sprint_light_unknown_stage")

    def stop(self, reason, *, at):
        self.stopped, self.stop_reason = True, reason
        self.events.append(dict(event="probe_stopped", at=at, reason=reason))

    def summary(self):
        trials = deepcopy(self.trials)
        for trial in trials:
            press, release, light = (trial.get(k) for k in ("space_press_at", "space_release_at", "light_press_at"))
            response = next((r for r in trial["responses"] if light is not None and r["at"] >= light), None)
            trial.update(actual_space_hold_s=None if press is None or release is None else release - press,
                release_to_light_press_s=None if release is None or light is None else light - release,
                first_response_after_light=response,
                light_press_to_first_observed_response_s=None if response is None else response["at"] - light,
                ordinary_first_R1_observed=response is not None and response["id"] == 27032000,
                roll_observed=bool(trial["roll_observations"]),
                complete="idle_pair_after_at" in trial)
        return dict(version=self.VERSION, diagnostic_only=True, optimizer_steps=0,
            requested_attempts=self.TRIALS, hold_minimum_from_actual_key_event_s=self.HOLD_S,
            done=self.done, stage=self.stage, stopped=self.stopped, stop_reason=self.stop_reason,
            initial=self.initial, final=self.final, trials=trials, requests=self.requests,
            input_events=self.input_events, mapping_verified=False,
            claim_limit="Three mechanical attempts only; key events are API edges, OS trace independently bounds physical edges. No training macro or guarantee for all contexts.")
