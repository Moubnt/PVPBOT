"""Opt-in explicit Light-abstention choice on the source-observation clock.

The object has no game IO, key submission, policy probabilities, rewards, or
future-opponent data.  In explicit mode it opens tactic slot 3 only after the
existing Light mask and its current observed mapping are both valid.  A slot-3
sample is later executed as physical tactic None by the environment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


NAMES = (
    "light_wait_remaining_fraction",
    "light_wait_active",
    "light_wait_choice_available",
    "light_wait_configured_duration_over_2",
)
SCHEMA = "pvpbot2_observation_v5_light_wait_choice"


@dataclass(frozen=True)
class LightWaitChoiceConfig:
    """The explicit, bounded choice to abstain from a currently legal Light."""

    duration_s: float = 0.
    mode: str = "none"

    def __post_init__(self):
        duration_s = self.duration_s
        if (isinstance(duration_s, bool) or not isinstance(duration_s, (int, float))
                or not math.isfinite(duration_s) or not 0 <= duration_s <= 2.):
            raise ValueError("light wait duration must be finite in [0,2] seconds")
        object.__setattr__(self, "duration_s", float(duration_s))
        if self.mode not in {"none", "explicit"}:
            raise ValueError("light wait mode must be 'none' or 'explicit'")


class LightWaitChoice:
    """One non-extendable, source-clock wait per explicit tactic-3 choice."""

    def __init__(self, config=LightWaitChoiceConfig()):
        if not isinstance(config, LightWaitChoiceConfig):
            raise TypeError("LightWaitChoice needs LightWaitChoiceConfig")
        self.config = config
        self.duration_s = config.duration_s
        self.mode = config.mode
        self.reset()

    @property
    def enabled(self):
        # ``none`` with a nonzero duration is the v146 implicit-None
        # contract.  It remains a versioned 7930-column compatibility path;
        # only zero duration is the original 7926-column legacy behavior.
        return self.duration_s > 0.

    @property
    def explicit(self):
        return self.mode == "explicit" and self.enabled

    @property
    def active(self):
        return self.deadline is not None

    def reset(self):
        self.deadline = None
        self.observed_at = None
        self.control_available = False
        self.light_pending = False
        self.choice_available = False
        self.starts = 0
        self.completions = 0
        self.clears = 0

    def clear(self, *, now=None, reason="cleared"):
        """Clear an active wait for a lifecycle hand-off; return one audit row."""
        if self.deadline is None:
            return None
        event = dict(event="light_wait_cleared", at=now, reason=reason,
                     deadline=self.deadline, duration_s=self.duration_s)
        self.deadline = None
        self.clears += 1
        return event

    def observe(self, now, *, control_available, light_pending, choice_available=False):
        """Advance/clear only from a fresh local policy source observation."""
        if (not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now)
                or type(control_available) is not bool or type(light_pending) is not bool
                or type(choice_available) is not bool):
            raise ValueError("light wait needs finite source time and boolean control/pending state")
        if self.observed_at is not None and now < self.observed_at:
            raise ValueError("light wait source observation clock moved backward")
        if self.observed_at == now:
            return []
        self.observed_at = float(now)
        self.control_available, self.light_pending = control_available, light_pending
        self.choice_available = choice_available
        if not self.enabled:
            return []
        if not control_available:
            event = self.clear(now=now, reason="control_unavailable")
            return [] if event is None else [event]
        if self.deadline is not None and now >= self.deadline:
            event = dict(event="light_wait_completed", at=now, deadline=self.deadline,
                         duration_s=self.duration_s)
            self.deadline = None
            self.completions += 1
            return [event]
        return []

    def features(self, now, *, control_available):
        if not self.enabled:
            return []
        if (not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now)
                or type(control_available) is not bool):
            raise ValueError("light wait feature source must be finite and controlled")
        active = self.deadline is not None and now < self.deadline
        remaining = ((self.deadline - now) / self.duration_s) if active else 0.
        available = control_available and not active and self.choice_available
        return [max(0., min(1., remaining)), float(active), float(available), self.duration_s / 2.]

    def mask(self, mask, now):
        """Hide only Light while an already-started wait remains active."""
        result = np.asarray(mask, dtype=bool).copy()
        if not self.enabled:
            return result
        if self.deadline is not None and now < self.deadline:
            result[14] = False
            if self.explicit:
                result[15] = False
        elif self.explicit:
            result[15] = bool(result[14] and self.choice_available)
        return result

    def consume(self, action, now, *, actual_light_available, actual_wait_available=False):
        """Start once after an actually selectable explicit wait; never extend it."""
        if not self.enabled:
            return None
        if (self.observed_at != now or not self.control_available or self.light_pending
                or self.deadline is not None or actual_light_available is not True):
            return None
        if not isinstance(action, (tuple, list, np.ndarray)) or len(action) != 3:
            raise ValueError("light wait consumes one three-part action")
        tactic = int(action[2])
        if self.explicit:
            accepted = self.choice_available and actual_wait_available is True and tactic == 3
        else:
            # Compatibility mode intentionally retains the v146 implicit
            # choice: ordinary tactic None starts the wait after actual Light.
            accepted = tactic == 0
        if not accepted:
            return None
        self.deadline = float(now) + self.duration_s
        self.starts += 1
        if self.explicit:
            return dict(event="light_wait_started", at=now, deadline=self.deadline,
                        duration_s=self.duration_s, reason="sampled_explicit_wait_while_light_available",
                        sampled_tactic=3, physical_tactic=0)
        return dict(event="light_wait_started", at=now, deadline=self.deadline,
                    duration_s=self.duration_s, reason="sampled_none_while_light_available",
                    sampled_tactic=0, physical_tactic=0)

    def configuration(self):
        start = ("sampled_WaitLight_slot3_with_actual_Light_and_verified_mapping" if self.explicit
                 else "sampled_None_with_actual_Light_mask")
        effect = "mask_Light_and_WaitLight_until_deadline" if self.explicit else "mask_Light_only_until_deadline"
        action_mapping = (dict(sampled_tactic=3, physical_tactic=0,
                               sampled_label_and_probability_preserved=True)
                          if self.explicit else
                          dict(sampled_tactic=0, physical_tactic=0,
                               v146_implicit_compatibility=True))
        return dict(version="light_wait_choice_v3_explicit_and_v146_implicit_compat", mode=self.mode, enabled=self.enabled,
                    duration_s=self.duration_s, source_clock="current_policy_observation",
                    start=start, effect=effect, cannot_extend=True,
                    roll_and_movement_masks="unchanged", stop_preempts_immediately=True,
                    action_mapping=action_mapping,
                    observations=NAMES)

    def episode_counts(self):
        return dict(starts=self.starts, completions=self.completions, clears=self.clears)
