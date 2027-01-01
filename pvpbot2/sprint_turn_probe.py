"""Bounded real running direction changes; pure state machine, no device IO."""
from copy import deepcopy
from math import hypot

from .sprint_roll_probe import SprintRollProbe
from .sprint_turn_guard import DIRECTIONS


class SprintTurnProbe(SprintRollProbe):
    VERSION = "p0-sprint-turn-angles-v1"
    # User examples, mirrors, a 45-degree negative and 180-degree positive control.
    PLAN = ((3, 4, 90), (6, 5, 90), (1, 4, 90), (3, 2, 90),
            (7, 8, 90), (1, 2, 90), (3, 6, 45), (3, 1, 180)) * 2
    TRIALS = len(PLAN)
    STUMBLE = 10026250

    def observe(self, row, *, now):
        if self.stopped:
            raise RuntimeError("sprint_turn_observe_after_stop")
        clock, _ = self._validate(row, now)
        own = row["slots"][0]
        held = set(row["input"]["held"])
        pending = row["input"]["pending"]
        none = ("p0-turn-none-" + str(row["sequence"]), 0, 0, 0)
        if self.done:
            return none
        if now - self.started_at > 110 or now - self.stage_at > 10:
            raise RuntimeError("sprint_turn_bounded_timeout:" + self.stage)
        if self.stage == "ready":
            if clock[0] == self.IDLE and not held and not pending:
                number = len(self.trials)
                before, after, angle = self.PLAN[number]
                self.trials.append(dict(trial=number + 1, request_prefix=f"p0-turn-{number+1}",
                    from_direction=before, to_direction=after, angle_degrees=angle,
                    turn_observations=[], running_positions=[]))
                self.stage, self.stage_at = "hold", now
                return self._request("hold", row, now, (before, 1, 0))
            return none
        trial = self.trials[-1]
        before, after = trial["from_direction"], trial["to_direction"]
        if self.stage == "hold":
            press = trial.get("space_hold_press_at")
            if press is not None and row["read_ended"] > press:
                if held != {*DIRECTIONS[before], "space"} or pending:
                    raise RuntimeError("sprint_turn_actual_hold_interrupted")
            if clock[0] == self.RUN:
                trial["running_positions"].append([row["read_ended"], own["position_x"], own["position_z"]])
            if press is not None and row["read_ended"] - press >= self.HOLD_S and clock[0] == self.RUN:
                recent = [p for p in trial["running_positions"] if p[0] >= row["read_ended"] - .30]
                displacement = (hypot(recent[-1][1]-recent[0][1], recent[-1][2]-recent[0][2])
                                if len(recent) >= 3 else 0.)
                if displacement < .20:
                    raise RuntimeError("sprint_turn_no_verified_movement_possible_arena_edge")
                trial.update(turn_at=now, turn_source_sequence=row["sequence"],
                    actual_space_hold_s=row["read_ended"]-press,
                    preturn_displacement=displacement, source_clock=list(clock))
                self.stage, self.stage_at = "turn", now
                return self._request("turn", row, now, (after, 0, 0))
            return (none[0], before, 0, 0)
        if self.stage == "turn":
            if "space" not in held or pending:
                raise RuntimeError("sprint_turn_space_not_continuous")
            trial["turn_observations"].append(dict(sequence=row["sequence"], at=row["read_ended"],
                clock=list(clock), held=sorted(held), position=[own["position_x"], own["position_z"]]))
            if clock[0] == self.STUMBLE:
                trial.setdefault("stumble_first_at", row["read_ended"])
            if now - self.stage_at >= .8:
                self.stage, self.stage_at = "settle", now
                return self._request("release", row, now, (0, 2, 0))
            return (none[0], after, 0, 0)
        if self.stage == "settle":
            if clock[0] == self.IDLE and not held and not pending:
                trial.update(complete=True, recovered_idle_at=row["read_ended"])
                self.done = len(self.trials) == self.TRIALS
                self.stage, self.stage_at = ("done" if self.done else "ready"), now
            return none
        raise RuntimeError("sprint_turn_unknown_stage")

    def summary(self):
        return dict(version=self.VERSION, diagnostic_only=True, optimizer_steps=0,
            done=self.done, stage=self.stage, stopped=self.stopped, stop_reason=self.stop_reason,
            initial=self.initial, final=self.final, trials=deepcopy(self.trials),
            requests=deepcopy(self.requests), input_events=deepcopy(self.input_events),
            requested_attempts=self.TRIALS, stumble_id=self.STUMBLE,
            claim_limit="Measured locked running turns only; edge-blocked attempts invalid. No learned-policy claim.")
