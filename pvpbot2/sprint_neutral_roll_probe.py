"""P0: a sampled None+Roll must preserve a restricted sprint heading."""
from .sprint_roll_probe import SprintRollProbe


class SprintNeutralRollProbe(SprintRollProbe):
    VERSION = "p0-sprint-neutral-roll-source-heading-v1"
    TRIALS = 6
    DIRECTIONS = (3, 6, 1, 3, 6, 1)
    ROLL_REQUEST_DIRECTION = 0
    ACCEPTED_ROLL_IDS = frozenset((27110, 27111, 27112, 27113))
    # Observed SA run->10020110->27111 in probe001; these exact locomotion
    # clocks are already covered by the measured dodge-cancel calibration.
    PENDING_BODY_IDS = frozenset((10020210,10020110,10020111,10020112,10020113))

    def observe(self, row, *, now):
        if self.stage == "roll_pending" and now-self.stage_at > .30:
            raise RuntimeError("sprint_neutral_roll_confirmation_timeout")
        return super().observe(row,now=now)

    @property
    def HOLD_DIRECTION(self):
        index = len(self.trials) if self.stage == "ready" else max(0, len(self.trials)-1)
        return self.DIRECTIONS[min(index, len(self.DIRECTIONS)-1)]

    def summary(self):
        result = super().summary()
        result.pop("expected_roll_animation_id", None)
        result["direction_plan"] = list(self.DIRECTIONS)
        result["claim_limit"] = "Six finite source-heading None+Roll mechanics; not learned policy or all-context guarantee."
        for trial in result["trials"]:
            trial["first_reliable_roll"] = trial.pop("first_reliable_27110", None)
        return result
