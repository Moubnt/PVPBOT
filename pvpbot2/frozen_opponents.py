"""Pure, versioned opponent decisions for future D/F integration.

No game reads, networking, input submission, sleeping, or learning happen here.
The caller supplies *this opponent node's* slot 0/self and slot 1/enemy and the
same FrameData semantics available to the learner. ``act`` returns only the
three action integers; private audit metadata must never enter actor features.

The worker still owns permission, observation deadlines, death/reset, and key
release. A returned None action is not a replacement for a worker fail-closed
stop. Defaults are uncalibrated scripts, not validated strong opponents.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import math
import random
from typing import TYPE_CHECKING

from .random_mobile_opponent import (
    VERSION as RANDOM_MOBILE_LIGHT_ROLL_VERSION,
    JUMP_VERSION as RANDOM_MOBILE_LIGHT_ROLL_JUMP_VERSION,
    NO_CHASE_VERSION as RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_VERSION,
    RETREAT_VERSION as RANDOM_MOBILE_RETREAT_ROLL_VERSION,
    RandomMobileOpponent,
    RandomMobileOpponentConfig,
    RandomMobileLightRollJumpConfig,
    RandomMobileLightRollNoChaseConfig,
    RandomMobileRetreatRollConfig,
)

if TYPE_CHECKING:
    from .frame_data import FrameData


VERSION = "frozen-opponents-v1"
LEGACY_STYLES = ("pressure", "spacing_punish", "delay_mix")
SPACING_V2_STYLE = "spacing_punish_v2"
SPACING_V2_VERSION = "spacing-punish-v2-f27-recovery-ids-only"
SPACING_V2_LIGHT_IDS = (27032000, 27032010, 27032020, 27032030, 27032040, 27032050, 27032300)
SPACING_V2_EVIDENCE = (
    ("runs/light_mapping_20260916/light_mapping.json", "9d313c5429081ec5d4e35e7bf1b7b50039e2ec41723c26450acc31ff9dbdb1a8"),
    ("runs/roll_light_mapping_20260917/rolling_light_mapping.json", "b51bec5c407b73891216d2bd6a2f0e407b94fd2137cb3f4dd372e73d6795b60d"),
)
DEFENSE_STYLE = "defense_random_light"
DEFENSE_VERSION = "defense-random-light-v1"
PRESSURE_R1_FOLLOWUP_STYLE = "pressure_r1_followup"
PRESSURE_R1_FOLLOWUP_VERSION = "pressure-r1-followup-v1-observed-27032000-to-27032010"
PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE = "pressure_r1_followup_committed"
PRESSURE_R1_COMMITTED_FOLLOWUP_VERSION = "pressure-r1-followup-committed-v1-observed-27032000-to-27032010"
STATIONARY_R1_FOLLOWUP_STYLE = "stationary_r1_followup"
STATIONARY_R1_FOLLOWUP_VERSION = "stationary-r1-followup-v1-observed-27032000-to-27032010"
STATIONARY_R1_FOLLOWUP_MIXED_STYLE = "stationary_r1_followup_mixed"
STATIONARY_R1_FOLLOWUP_MIXED_VERSION = "stationary-r1-followup-mixed-v1-private-5to9-1p5to3"
STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE = "stationary_r1_followup_reengage"
STATIONARY_R1_FOLLOWUP_REENGAGE_VERSION = "stationary-r1-followup-reengage-v1-close-1p5-diagnostic-12"
STATIONARY_LIGHT_SPAM_STYLE = "stationary_light_spam_v1"
STATIONARY_LIGHT_SPAM_VERSION = "stationary-light-spam-v1-direction-none-no-distance-delay-private-observed-body"
STATIONARY_LIGHT_ROLL_STYLE = "stationary_light_roll_v1"
STATIONARY_LIGHT_ROLL_VERSION = "stationary-light-roll-v1-private-85-light-15-forward-roll-no-chase-delay"
STATIONARY_LIGHT_ROLL_STAMINA_STYLE = "stationary_light_roll_stamina_v2"
STATIONARY_LIGHT_ROLL_STAMINA_VERSION = "stationary-light-roll-stamina-v2-own-raw-low25-private-recover55to85"
STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_STYLE = "stationary_light_roll_distance_stamina_v3"
STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_VERSION = "stationary-light-roll-distance-stamina-v3-far4-random45-check0p8to1p6-max3"
STAMINA_STYLES = (STATIONARY_LIGHT_ROLL_STAMINA_STYLE, STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_STYLE)
STATIONARY_LIGHT_ROLL_STYLES = (STATIONARY_LIGHT_ROLL_STYLE, *STAMINA_STYLES)
CLOSE_MIXED_ATTACKS_STYLE = "close_mixed_attacks"
CLOSE_MIXED_ATTACKS_VERSION = "close-mixed-attacks-v2-observed-backstep-cancel"
CLOSE_MIXED_RELEASE_FOCUS_STYLE = "close_mixed_release_focus_v1"
CLOSE_MIXED_RELEASE_FOCUS_VERSION = "close-mixed-release-focus-v1-r2-tap-x6-private-bag"
CLOSE_MIXED_TIMING_FOCUS_STYLE = "close_mixed_timing_focus_v1"
CLOSE_MIXED_TIMING_FOCUS_VERSION = "close-mixed-timing-focus-v1-backstep-x6-run-r1-x3-r2-tap-x3-private-bag"
CLOSE_BACKSTEP_R1_ONLY_STYLE = "close_backstep_r1_only_v1"
CLOSE_BACKSTEP_R1_ONLY_VERSION = "close-backstep-r1-only-v1-backstep-x4-blank-x1-private-bag"
CLOSE_MIXED_HANDS_STYLE = "close_mixed_hands_v1"
CLOSE_MIXED_HANDS_VERSION = "close-mixed-hands-v1-private-2r1-2left-blank"
CLOSE_MIXED_HANDS_V2_STYLE = "close_mixed_hands_v2"
CLOSE_MIXED_HANDS_V2_VERSION = "close-mixed-hands-v2-private-2each-r1-left-r2tap-r2hold-blank"
CLOSE_MIXED_HANDS_MOBILE_STYLE = "close_mixed_hands_mobile_v1"
CLOSE_MIXED_HANDS_MOBILE_VERSION = "close-mixed-hands-mobile-v5-private-aggressive-hands-fast-opening-chase-running-reattack-f02-run-2020210-f10-run-10020210"
TWOHAND_GREATSWORD_MOBILE_STYLE = "twohand_greatsword_mobile_v1"
TWOHAND_GREATSWORD_MOBILE_VERSION = "twohand-greatsword-mobile-v2-f12-backstep-arrival-release-priority-1p8s-2m"
RANDOM_MOBILE_LIGHT_ROLL_STYLE = "random_mobile_light_roll_v1"
RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE = "random_mobile_light_roll_jump_v1"
RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE = "random_mobile_light_roll_no_chase_v1"
RANDOM_MOBILE_RETREAT_ROLL_STYLE = "random_mobile_retreat_roll_v1"
R1_FOLLOWUP_EVIDENCE = "runs/light_mapping_20260916/light_mapping.json"
R1_FOLLOWUP_SOURCE_ID = 27032000
R1_FOLLOWUP_OBSERVED_ID = 27032010
R1_FOLLOWUP_PHASE_S = (.7166638851165771, .8999961614608765)
R1_FOLLOWUP_STYLES = (PRESSURE_R1_FOLLOWUP_STYLE, PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE,
                      STATIONARY_R1_FOLLOWUP_STYLE, STATIONARY_R1_FOLLOWUP_MIXED_STYLE,
                      STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE)
STYLES = (*LEGACY_STYLES, DEFENSE_STYLE, SPACING_V2_STYLE, *R1_FOLLOWUP_STYLES, STATIONARY_LIGHT_SPAM_STYLE, *STATIONARY_LIGHT_ROLL_STYLES,
          CLOSE_MIXED_ATTACKS_STYLE, CLOSE_MIXED_RELEASE_FOCUS_STYLE, CLOSE_MIXED_TIMING_FOCUS_STYLE,
          CLOSE_BACKSTEP_R1_ONLY_STYLE, CLOSE_MIXED_HANDS_STYLE, CLOSE_MIXED_HANDS_V2_STYLE,
          CLOSE_MIXED_HANDS_MOBILE_STYLE, TWOHAND_GREATSWORD_MOBILE_STYLE,
          RANDOM_MOBILE_LIGHT_ROLL_STYLE, RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE,
          RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE, RANDOM_MOBILE_RETREAT_ROLL_STYLE)
CLOSE_MIXED_STYLES = frozenset((CLOSE_MIXED_ATTACKS_STYLE, CLOSE_MIXED_RELEASE_FOCUS_STYLE,
                                CLOSE_MIXED_TIMING_FOCUS_STYLE, CLOSE_BACKSTEP_R1_ONLY_STYLE,
                                CLOSE_MIXED_HANDS_STYLE, CLOSE_MIXED_HANDS_V2_STYLE,
                                CLOSE_MIXED_HANDS_MOBILE_STYLE, TWOHAND_GREATSWORD_MOBILE_STYLE))
CLOSE_MIXED_MOBILE_STYLES = frozenset((CLOSE_MIXED_HANDS_MOBILE_STYLE, TWOHAND_GREATSWORD_MOBILE_STYLE))
NONE = (0, 0, 0)


@dataclass(frozen=True)
class ScriptedAction:
    """One pure opponent decision with an optional bounded script-only key.

    This stays outside the learner action tuple.  ``script_key`` is consumed
    only by the worker's existing owned input runtime; it is never exposed in
    a policy observation or treated as an accepted game action.
    """

    direction: int = 0
    sprint: int = 0
    tactic: int = 0
    script_key: str | None = None
    script_duration_s: float | None = None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class FrozenOpponentConfig:
    """Frozen per-instance parameters, recorded in the coordinator audit only."""

    # Only this standing light mapping is currently backed by project evidence.
    # Other weapons need an explicit validated mapping, not an ID range guess.
    light_animation_ids: tuple[int, ...] = (27032000,)
    light_mapping_evidence: str = "runs/p0/light_001"
    max_age_s: float = .075
    approach_distance: float = 1.4
    light_distance: float = 1.65
    spacing_near: float = 2.0
    spacing_far: float = 2.6
    facing_cosine_for_light: float = .5
    start_delay_s: tuple[float, float] = (.2, .8)
    pressure_interval_s: tuple[float, float] = (.95, 1.5)
    punish_interval_s: tuple[float, float] = (.85, 1.25)
    burst_interval_s: tuple[float, float] = (.65, .95)
    pause_interval_s: tuple[float, float] = (1.3, 2.4)
    diagnostic_wait_first_self_damage: bool = False

    def __post_init__(self):
        if type(self.diagnostic_wait_first_self_damage) is not bool:
            raise ValueError("diagnostic_wait_first_self_damage must be bool")
        for name in ("max_age_s", "approach_distance", "light_distance", "spacing_near", "spacing_far"):
            if not _finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"invalid {name}")
        if not self.approach_distance <= self.light_distance < self.spacing_near < self.spacing_far:
            raise ValueError("distance bands must be ordered")
        if not _finite(self.facing_cosine_for_light) or not -1 <= self.facing_cosine_for_light <= 1:
            raise ValueError("invalid facing threshold")
        for name in ("start_delay_s", "pressure_interval_s", "punish_interval_s", "burst_interval_s", "pause_interval_s"):
            interval = getattr(self, name)
            if (not isinstance(interval, tuple) or len(interval) != 2 or not all(_finite(x) for x in interval)
                    or not 0 < interval[0] <= interval[1]):
                raise ValueError(f"invalid {name}")
        if (not isinstance(self.light_animation_ids, tuple) or not self.light_animation_ids
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in self.light_animation_ids)):
            raise ValueError("validated light animation IDs are required")


@dataclass(frozen=True)
class StationaryLightRollStaminaConfig(FrozenOpponentConfig):
    """Own-node raw stamina hysteresis; elapsed waiting never proves recovery."""

    low_stamina_fraction: float = .25
    recovery_stamina_fraction: tuple[float, float] = (.55, .85)
    stamina_unknown_timeout_s: float = .5

    def __post_init__(self):
        super().__post_init__()
        interval = self.recovery_stamina_fraction
        if (not _finite(self.low_stamina_fraction) or not 0 < self.low_stamina_fraction < 1
                or not isinstance(interval, tuple) or len(interval) != 2
                or not all(_finite(value) for value in interval)
                or not self.low_stamina_fraction < interval[0] <= interval[1] <= 1):
            raise ValueError("invalid stamina recovery thresholds")
        if not _finite(self.stamina_unknown_timeout_s) or not .1 <= self.stamina_unknown_timeout_s <= 5.:
            raise ValueError("invalid stamina_unknown_timeout_s")


@dataclass(frozen=True)
class DefenseRandomLightConfig(FrozenOpponentConfig):
    """Only the continuous-defense style consumes these opportunity settings.

    An opportunity is geometrically eligible and free of input pending/held
    conflicts. This is not a claim that the game accepted a light or it hit.
    Blank consumes the opportunity, so it cannot be retried every control tick.
    """

    start_delay_s: tuple[float, float] = (.25, 2.8)
    defense_interval_s: tuple[float, float] = (.95, 1.5)
    blank_probability: float = .2

    def __post_init__(self):
        super().__post_init__()
        interval = self.defense_interval_s
        if (not isinstance(interval, tuple) or len(interval) != 2
                or not all(_finite(value) for value in interval)
                or not 0 < interval[0] <= interval[1]):
            raise ValueError("invalid defense_interval_s")
        if not _finite(self.blank_probability) or not 0 <= self.blank_probability <= 1:
            raise ValueError("invalid blank_probability")


@dataclass(frozen=True)
class PressureR1FollowupConfig(FrozenOpponentConfig):
    """Evidence-scoped, at-most-two-input pressure burst.

    The second request is conditional on seeing this node's first standing
    light and is only submitted during the measured source-animation range.
    It does not claim that either request was accepted or hit; the next burst
    remains spaced after a missing first or second observation.
    """

    first_attack_observation_timeout_s: float = 1.2
    second_hit_observation_timeout_s: float = 1.2

    def __post_init__(self):
        super().__post_init__()
        for name in ("first_attack_observation_timeout_s", "second_hit_observation_timeout_s"):
            value = getattr(self, name)
            if not _finite(value) or not .1 <= value <= 5.:
                raise ValueError(f"invalid {name}")
        if self.light_animation_ids != (R1_FOLLOWUP_SOURCE_ID,):
            raise ValueError("pressure_r1_followup requires the observed standing R1 source ID")


@dataclass(frozen=True)
class PressureR1CommittedFollowupConfig(PressureR1FollowupConfig):
    """Same measured R1 chain, with the observed first attack committing it.

    Only the second-request geometry differs from ``pressure_r1_followup``:
    once this node has actually observed its first R1, distance and facing no
    longer cancel the already committed second input. The local valid/lock
    checks, measured source phase and input-conflict checks remain mandatory.
    The second attack can therefore whiff and must not be called a watch-roll.
    """


@dataclass(frozen=True)
class StationaryR1FollowupConfig(PressureR1CommittedFollowupConfig):
    """A fixed-position two-R1 paper with random starts, gaps and blanks."""

    blank_probability: float = .15

    def __post_init__(self):
        super().__post_init__()
        if not _finite(self.blank_probability) or not 0 <= self.blank_probability <= 1:
            raise ValueError("invalid blank_probability")


@dataclass(frozen=True)
class StationaryR1FollowupMixedConfig(StationaryR1FollowupConfig):
    """Private alternating stationary/pursuit schedule for one frozen paper."""

    stationary_phase_s: tuple[float, float] = (5., 9.)
    pursuit_phase_s: tuple[float, float] = (1.5, 3.)

    def __post_init__(self):
        super().__post_init__()
        for name, low, high in (("stationary_phase_s", 5., 9.), ("pursuit_phase_s", 1.5, 3.)):
            interval = getattr(self, name)
            if (not isinstance(interval, tuple) or len(interval) != 2 or not all(_finite(x) for x in interval)
                    or not low <= interval[0] <= interval[1] <= high):
                raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class StationaryR1FollowupReengageConfig(StationaryR1FollowupConfig):
    """Stationary two-R1 periods separated by observed-distance re-engagement.

    Pursuit has no random completion timer: it ends only on a fresh locked
    observation at ``reengage_close_distance``.  A finite private diagnostic
    is recorded if it remains far for its configured window, but pursuit
    continues until the normal trial horizon.  It deliberately walks only.  Sprint hold/release has not been
    mechanically verified for this script, particularly beside a Light pulse.
    """

    stationary_phase_s: tuple[float, float] = (5., 9.)
    reengage_close_distance: float = 1.5
    pursuit_diagnostic_after_s: float = 12.

    def __post_init__(self):
        super().__post_init__()
        interval = self.stationary_phase_s
        if (not isinstance(interval, tuple) or len(interval) != 2 or not all(_finite(x) for x in interval)
                or not 5. <= interval[0] <= interval[1] <= 9.):
            raise ValueError("invalid stationary_phase_s")
        if not _finite(self.reengage_close_distance) or not .5 <= self.reengage_close_distance <= self.light_distance:
            raise ValueError("invalid reengage_close_distance")
        if not _finite(self.pursuit_diagnostic_after_s) or not .1 <= self.pursuit_diagnostic_after_s <= 12.:
            raise ValueError("invalid pursuit_diagnostic_after_s")


@dataclass(frozen=True)
class CloseMixedAttacksConfig(FrozenOpponentConfig):
    """Bounded close-range input families for a frozen opponent paper.

    The members are *input plans*, not weapon mappings.  The only accepted
    action evidence is a later observed local animation body retained in the
    private audit.  The standing-light two-input branch is separately limited
    to the existing measured 27032000 -> 27032010 window; every other family
    remains an uncalibrated mechanical probe.
    """

    approach_distance: float = 1.05
    light_distance: float = 1.15
    start_delay_s: tuple[float, float] = (.25, .70)
    inter_action_s: tuple[float, float] = (.35, .65)
    entry_timeout_s: float = .75
    response_timeout_s: float = 1.20
    heavy_hold_s: float = 1.60
    run_hold_before_attack_s: float = 1.25
    run_entry_timeout_s: float = 2.00
    roll_direction_hold_s: float = .10
    roll_light_phase_s: tuple[float, float] = (.316, .516)
    standing_animation_ids: tuple[int, ...] = (10000000,)

    def __post_init__(self):
        super().__post_init__()
        for name in ("inter_action_s", "roll_light_phase_s"):
            interval = getattr(self, name)
            if (not isinstance(interval, tuple) or len(interval) != 2 or not all(_finite(x) for x in interval)
                    or interval[0] < 0 or interval[0] > interval[1]):
                raise ValueError(f"invalid {name}")
        if not 0 < self.inter_action_s[0]:
            raise ValueError("invalid inter_action_s")
        if not _finite(self.entry_timeout_s) or not .1 <= self.entry_timeout_s <= 2.:
            raise ValueError("invalid entry_timeout_s")
        if not _finite(self.response_timeout_s) or not .1 <= self.response_timeout_s <= 3.:
            raise ValueError("invalid response_timeout_s")
        if not _finite(self.heavy_hold_s) or not .05 <= self.heavy_hold_s <= 2.:
            raise ValueError("invalid heavy_hold_s")
        if not _finite(self.run_hold_before_attack_s) or not 1.25 <= self.run_hold_before_attack_s <= 2.:
            raise ValueError("invalid run_hold_before_attack_s")
        if (not _finite(self.run_entry_timeout_s) or self.run_entry_timeout_s < 2.
                or self.run_entry_timeout_s > 4. or self.run_entry_timeout_s < self.run_hold_before_attack_s):
            raise ValueError("invalid run_entry_timeout_s")
        if not _finite(self.roll_direction_hold_s) or not .05 <= self.roll_direction_hold_s <= .25:
            raise ValueError("invalid roll_direction_hold_s")
        if not (0 <= self.roll_light_phase_s[0] <= self.roll_light_phase_s[1] <= 1.5):
            raise ValueError("invalid roll_light_phase_s")
        if (not isinstance(self.standing_animation_ids, tuple) or not self.standing_animation_ids
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                       for value in self.standing_animation_ids)):
            raise ValueError("standing_animation_ids must be nonempty integer IDs")


@dataclass(frozen=True)
class CloseMixedReleaseFocusConfig(CloseMixedAttacksConfig):
    """Training-only close-mixed schedule with extra early-release R2 probes.

    It retains every ordinary close-mixed family once and adds five more
    ``r2_tap`` entries, for six total per private shuffled bag.  Input
    semantics, geometry, timing, and lifecycle remain those of the frozen
    close-mixed paper.
    """

    r2_tap_total_per_bag: int = 6

    def __post_init__(self):
        super().__post_init__()
        if self.r2_tap_total_per_bag != 6:
            raise ValueError("close_mixed_release_focus requires exactly six r2_tap plans per bag")


@dataclass(frozen=True)
class CloseMixedTimingFocusConfig(CloseMixedAttacksConfig):
    """Private training distribution; all close-mixed execution semantics stay fixed."""

    backstep_r1_total_per_bag: int = 6
    run_r1_total_per_bag: int = 3
    r2_tap_total_per_bag: int = 3

    def __post_init__(self):
        super().__post_init__()
        for name, expected in (("backstep_r1_total_per_bag", 6), ("run_r1_total_per_bag", 3),
                               ("r2_tap_total_per_bag", 3)):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f"close_mixed_timing_focus_v1 requires {name}={expected}")


@dataclass(frozen=True)
class CloseBackstepR1OnlyConfig(CloseMixedAttacksConfig):
    """One existing attack family plus blanks; no new execution semantics."""

    backstep_r1_total_per_bag: int = 4
    blank_total_per_bag: int = 1

    def __post_init__(self):
        super().__post_init__()
        for name, expected in (("backstep_r1_total_per_bag", 4), ("blank_total_per_bag", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f"close_backstep_r1_only_v1 requires {name}={expected}")


@dataclass(frozen=True)
class CloseMixedHandsConfig(CloseMixedAttacksConfig):
    """Private five-entry paper for a slow right-hand R1 and left-hand tap.

    Mouse-right is a local script-only guard pulse.  Its game animation mapping
    is intentionally unbound until it is observed on the configured equipment.
    """

    r1_single_total_per_bag: int = 2
    left_hand_tap_total_per_bag: int = 2
    blank_total_per_bag: int = 1
    # P0 observed the new opponent's stationary body as 2000000.  This is a
    # readiness identity only; attack inputs remain audited by their later
    # observed local animation rather than an inherited f27 mapping.
    standing_animation_ids: tuple[int, ...] = (2000000,)

    def __post_init__(self):
        super().__post_init__()
        for name, expected in (("r1_single_total_per_bag", 2),
                               ("left_hand_tap_total_per_bag", 2),
                               ("blank_total_per_bag", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f"close_mixed_hands_v1 requires {name}={expected}")


@dataclass(frozen=True)
class CloseMixedHandsV2Config(CloseMixedHandsConfig):
    """Private nine-entry mixed-hands distribution with bounded Heavy probes."""

    r2_tap_total_per_bag: int = 2
    r2_hold_total_per_bag: int = 2

    def __post_init__(self):
        super().__post_init__()
        for name, expected in (("r2_tap_total_per_bag", 2), ("r2_hold_total_per_bag", 2)):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f"close_mixed_hands_v2 requires {name}={expected}")


@dataclass(frozen=True)
class CloseMixedHandsMobileConfig(CloseMixedHandsConfig):
    """High-pressure private bag for the current greatsword/left-thrust setup.

    This changes only the opponent's private plan schedule.  Every family is
    an existing close-script key sequence and still requires a later local
    observed body before its plan is considered complete.  The pair family
    submits its second Light only after a distinct observed body and a bounded
    local separation; it does not claim that either input produced a combo.
    """

    # The mobile paper opens from an already-valid close state.  The first
    # eval showed the inherited .25-.70s wait consumed the whole aligned
    # 0.89-1.04m standing window before this script even drew a family.
    # This is a private schedule parameter; it neither labels nor forces an
    # accepted attack.
    start_delay_s: tuple[float, float] = (.02, .10)
    r1_pair_total_per_bag: int = 2
    r2_tap_total_per_bag: int = 1
    r2_hold_total_per_bag: int = 1
    run_r1_total_per_bag: int = 1
    run_r2_total_per_bag: int = 1
    roll_r1_total_per_bag: int = 1
    crouch_r1_total_per_bag: int = 1
    backstep_r1_total_per_bag: int = 1
    pair_followup_delay_s: float = .25
    # f02's reviewed run body mirrors f10's 10020210 at 2020210.  This is a
    # narrow observed-state admission list for the run-input branch, not an
    # input-to-animation mapping or a cancellation claim.
    allowed_run_animation_ids: tuple[int, ...] = (2020210, 10020210)
    # Mobile-only re-engagement holds a real observed Space state for this
    # calibrated minimum before it may release near the learner.  This is
    # separate from a run-attack plan and never admits an attack itself.
    chase_sprint_min_hold_s: float = 1.40
    # A release can be followed by one near-plan admission only inside this
    # short range/time envelope.  It prevents a learner's small retreat on the
    # release observation from starving the already-earned close opportunity.
    chase_arrival_commit_distance: float = 1.35
    chase_arrival_commit_s: float = .40
    # A chase has one extra in-motion attack admission.  It is constrained by
    # a directly observed run body, actual held Space, facing, and this fixed
    # near-combat distance.  It reuses the existing Light/Heavy tactics.
    chase_running_attack_distance: float = 2.20

    def __post_init__(self):
        super().__post_init__()
        for name, expected in (("r1_pair_total_per_bag", 2), ("r2_tap_total_per_bag", 1),
                               ("r2_hold_total_per_bag", 1), ("run_r1_total_per_bag", 1),
                               ("run_r2_total_per_bag", 1), ("roll_r1_total_per_bag", 1),
                               ("crouch_r1_total_per_bag", 1), ("backstep_r1_total_per_bag", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f"close_mixed_hands_mobile_v1 requires {name}={expected}")
        if not _finite(self.pair_followup_delay_s) or not .05 <= self.pair_followup_delay_s <= .5:
            raise ValueError("invalid pair_followup_delay_s")
        if self.allowed_run_animation_ids != (2020210, 10020210):
            raise ValueError("close_mixed_hands_mobile_v1 requires reviewed f02/f10 run IDs")
        if self.chase_sprint_min_hold_s != 1.40:
            raise ValueError("close_mixed_hands_mobile_v1 requires chase_sprint_min_hold_s=1.40")
        if self.chase_arrival_commit_distance != 1.35 or self.chase_arrival_commit_s != .40:
            raise ValueError("close_mixed_hands_mobile_v1 requires reviewed arrival commit envelope")
        if self.chase_running_attack_distance != 2.20:
            raise ValueError("close_mixed_hands_mobile_v1 requires chase_running_attack_distance=2.20")


@dataclass(frozen=True)
class TwohandGreatswordMobileConfig(CloseMixedAttacksConfig):
    """Private mobile bag for the observed f12 two-hand greatsword state.

    This reuses the bounded mobile chase and close-plan executor.  Mouse-right
    is deliberately absent: it is now a defensive input, not a left-hand
    attack plan.  Families describe submitted inputs only; later local bodies
    remain the sole execution evidence.
    """

    light_animation_ids: tuple[int, ...] = (26032000,)
    light_mapping_evidence: str = "runs/analysis/mixed_hands_001/scope_review/f12_twohand_greatsword_mobile_static_001"
    standing_animation_ids: tuple[int, ...] = (12000000,)
    start_delay_s: tuple[float, float] = (.02, .10)
    r1_single_total_per_bag: int = 2
    r1_pair_total_per_bag: int = 2
    r2_tap_total_per_bag: int = 1
    r2_hold_total_per_bag: int = 1
    run_r1_total_per_bag: int = 1
    run_r2_total_per_bag: int = 1
    roll_r1_total_per_bag: int = 1
    crouch_r1_total_per_bag: int = 1
    backstep_r1_total_per_bag: int = 1
    blank_total_per_bag: int = 1
    pair_followup_delay_s: float = .25
    allowed_run_animation_ids: tuple[int, ...] = (12020210,)
    chase_sprint_min_hold_s: float = 1.40
    # The v1 live probe exhausted its .4s standing-entry opportunity during
    # running-attack recovery, producing only running attacks. Keep this
    # new opponent's finite nearby opportunity across the recovery instead.
    chase_arrival_commit_distance: float = 2.0
    chase_arrival_commit_s: float = 1.8
    chase_running_attack_distance: float = 2.20

    def __post_init__(self):
        super().__post_init__()
        for name, expected in (("r1_single_total_per_bag", 2), ("r1_pair_total_per_bag", 2),
                               ("r2_tap_total_per_bag", 1), ("r2_hold_total_per_bag", 1),
                               ("run_r1_total_per_bag", 1), ("run_r2_total_per_bag", 1),
                               ("roll_r1_total_per_bag", 1), ("crouch_r1_total_per_bag", 1),
                               ("backstep_r1_total_per_bag", 1), ("blank_total_per_bag", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f"twohand_greatsword_mobile_v1 requires {name}={expected}")
        if self.standing_animation_ids != (12000000,):
            raise ValueError("twohand_greatsword_mobile_v1 requires observed f12 standing ID 12000000")
        if self.allowed_run_animation_ids != (12020210,):
            raise ValueError("twohand_greatsword_mobile_v1 requires reviewed f12 run ID 12020210")
        if self.light_animation_ids != (26032000,):
            raise ValueError("twohand_greatsword_mobile_v1 requires observed f12 Light ID 26032000")
        if not _finite(self.pair_followup_delay_s) or not .05 <= self.pair_followup_delay_s <= .5:
            raise ValueError("invalid pair_followup_delay_s")
        if self.chase_sprint_min_hold_s != 1.40:
            raise ValueError("twohand_greatsword_mobile_v1 requires chase_sprint_min_hold_s=1.40")
        if self.chase_arrival_commit_distance != 2.0 or self.chase_arrival_commit_s != 1.8:
            raise ValueError("twohand_greatsword_mobile_v1 requires reviewed arrival commit envelope")
        if self.chase_running_attack_distance != 2.20:
            raise ValueError("twohand_greatsword_mobile_v1 requires chase_running_attack_distance=2.20")


class FrozenOpponent:
    """One frozen opponent; call reset once per new episode, act once per frame.

    ``slots`` accepts two dictionaries or reader snapshots with ``to_dict``.
    ``now`` and each ``sample_ended`` must use the same local monotonic clock.
    Runtime fields read are enabled/fault_reason/held/pending only. There is no
    peer RPC, learner policy state, future-action argument, or planned-hit label.
    Movement assumes verified lock-on W/S semantics; lost/unknown locks return
    None for the worker to handle.  Legacy styles return only the original
    tuple.  ``close_mixed_attacks`` additionally returns a bounded script-key
    description for the worker-owned scheduler; it is never a learner action.
    The random-mobile styles delegate only the current slot/runtime snapshot to
    a separate pure source and return its ordinary triple.  The explicit jump
    variant alone adds a script-only key for the worker-owned scheduler.
    """

    def __init__(self, style: str, frames: FrameData, *,
                 config: FrozenOpponentConfig | RandomMobileOpponentConfig | RandomMobileLightRollJumpConfig | RandomMobileLightRollNoChaseConfig | None = None):
        if style not in STYLES:
            raise ValueError(f"unsupported frozen opponent style: {style}")
        self._style = style
        self._frames = frames
        self._config = config or (RandomMobileRetreatRollConfig() if style == RANDOM_MOBILE_RETREAT_ROLL_STYLE else
                                  StationaryLightRollStaminaConfig() if style in STAMINA_STYLES else
                                  RandomMobileLightRollNoChaseConfig() if style == RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE else
                                  RandomMobileLightRollJumpConfig() if style == RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE else
                                  RandomMobileOpponentConfig() if style == RANDOM_MOBILE_LIGHT_ROLL_STYLE else
                                  DefenseRandomLightConfig() if style == DEFENSE_STYLE else
                                  CloseBackstepR1OnlyConfig() if style == CLOSE_BACKSTEP_R1_ONLY_STYLE else
                                  TwohandGreatswordMobileConfig() if style == TWOHAND_GREATSWORD_MOBILE_STYLE else
                                  CloseMixedHandsMobileConfig() if style == CLOSE_MIXED_HANDS_MOBILE_STYLE else
                                  CloseMixedHandsV2Config() if style == CLOSE_MIXED_HANDS_V2_STYLE else
                                  CloseMixedHandsConfig() if style == CLOSE_MIXED_HANDS_STYLE else
                                  CloseMixedTimingFocusConfig() if style == CLOSE_MIXED_TIMING_FOCUS_STYLE else
                                  CloseMixedReleaseFocusConfig() if style == CLOSE_MIXED_RELEASE_FOCUS_STYLE else
                                  CloseMixedAttacksConfig() if style == CLOSE_MIXED_ATTACKS_STYLE else
                                  StationaryR1FollowupReengageConfig() if style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE else
                                  StationaryR1FollowupMixedConfig() if style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE else
                                  StationaryR1FollowupConfig() if style == STATIONARY_R1_FOLLOWUP_STYLE else
                                  PressureR1CommittedFollowupConfig() if style == PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE else
                                  PressureR1FollowupConfig() if style == PRESSURE_R1_FOLLOWUP_STYLE else
                                  FrozenOpponentConfig())
        if (getattr(self._config, "diagnostic_wait_first_self_damage", False)
                and style != STATIONARY_LIGHT_SPAM_STYLE):
            raise ValueError("diagnostic_wait_first_self_damage requires stationary_light_spam_v1")
        if (style == DEFENSE_STYLE) != isinstance(self._config, DefenseRandomLightConfig):
            raise ValueError("defense_random_light requires its separate DefenseRandomLightConfig")
        if (style in STAMINA_STYLES) != isinstance(self._config, StationaryLightRollStaminaConfig):
            raise ValueError("stationary_light_roll_stamina_v2 requires its separate StationaryLightRollStaminaConfig")
        if style == PRESSURE_R1_FOLLOWUP_STYLE and type(self._config) is not PressureR1FollowupConfig:
            raise ValueError("pressure_r1_followup requires its separate PressureR1FollowupConfig")
        if style == PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE and type(self._config) is not PressureR1CommittedFollowupConfig:
            raise ValueError("pressure_r1_followup_committed requires its separate PressureR1CommittedFollowupConfig")
        if style == STATIONARY_R1_FOLLOWUP_STYLE and type(self._config) is not StationaryR1FollowupConfig:
            raise ValueError("stationary_r1_followup requires its separate StationaryR1FollowupConfig")
        if (style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE) != isinstance(self._config, StationaryR1FollowupMixedConfig):
            raise ValueError("stationary_r1_followup_mixed requires its separate StationaryR1FollowupMixedConfig")
        if style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE and type(self._config) is not StationaryR1FollowupReengageConfig:
            raise ValueError("stationary_r1_followup_reengage requires its separate StationaryR1FollowupReengageConfig")
        if style == CLOSE_MIXED_ATTACKS_STYLE and type(self._config) is not CloseMixedAttacksConfig:
            raise ValueError("close_mixed_attacks requires its separate CloseMixedAttacksConfig")
        if style == CLOSE_MIXED_RELEASE_FOCUS_STYLE and type(self._config) is not CloseMixedReleaseFocusConfig:
            raise ValueError("close_mixed_release_focus_v1 requires CloseMixedReleaseFocusConfig")
        if style == CLOSE_MIXED_TIMING_FOCUS_STYLE and type(self._config) is not CloseMixedTimingFocusConfig:
            raise ValueError("close_mixed_timing_focus_v1 requires CloseMixedTimingFocusConfig")
        if (style == CLOSE_BACKSTEP_R1_ONLY_STYLE) != (type(self._config) is CloseBackstepR1OnlyConfig):
            raise ValueError("close_backstep_r1_only_v1 requires its separate CloseBackstepR1OnlyConfig")
        if style == CLOSE_MIXED_HANDS_STYLE and type(self._config) is not CloseMixedHandsConfig:
            raise ValueError("close_mixed_hands_v1 requires its separate CloseMixedHandsConfig")
        if style == CLOSE_MIXED_HANDS_V2_STYLE and type(self._config) is not CloseMixedHandsV2Config:
            raise ValueError("close_mixed_hands_v2 requires its separate CloseMixedHandsV2Config")
        if style == CLOSE_MIXED_HANDS_MOBILE_STYLE and type(self._config) is not CloseMixedHandsMobileConfig:
            raise ValueError("close_mixed_hands_mobile_v1 requires CloseMixedHandsMobileConfig")
        if style == TWOHAND_GREATSWORD_MOBILE_STYLE and type(self._config) is not TwohandGreatswordMobileConfig:
            raise ValueError("twohand_greatsword_mobile_v1 requires TwohandGreatswordMobileConfig")
        if style == RANDOM_MOBILE_LIGHT_ROLL_STYLE and type(self._config) is not RandomMobileOpponentConfig:
            raise ValueError("random_mobile_light_roll_v1 requires RandomMobileOpponentConfig")
        if (style == RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE
                and type(self._config) is not RandomMobileLightRollJumpConfig):
            raise ValueError("random_mobile_light_roll_jump_v1 requires RandomMobileLightRollJumpConfig")
        if (style == RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE
                and type(self._config) is not RandomMobileLightRollNoChaseConfig):
            raise ValueError("random_mobile_light_roll_no_chase_v1 requires RandomMobileLightRollNoChaseConfig")
        if style == RANDOM_MOBILE_RETREAT_ROLL_STYLE and type(self._config) is not RandomMobileRetreatRollConfig:
            raise ValueError("random_mobile_retreat_roll_v1 requires RandomMobileRetreatRollConfig")
        if style == SPACING_V2_STYLE:
            if self._config.light_animation_ids not in ((27032000,), SPACING_V2_LIGHT_IDS):
                raise ValueError("spacing_punish_v2 requires the exact observed f27 recovery set")
            # Only the observed enemy recovery ID set changes. The same
            # distance, timing, RNG and action implementation is used below.
            self._config = replace(self._config, light_animation_ids=SPACING_V2_LIGHT_IDS,
                light_mapping_evidence=" + ".join(path for path, _ in SPACING_V2_EVIDENCE))
        self.version = (RANDOM_MOBILE_RETREAT_ROLL_VERSION if style == RANDOM_MOBILE_RETREAT_ROLL_STYLE else
                        RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_VERSION if style == RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE else
                        RANDOM_MOBILE_LIGHT_ROLL_JUMP_VERSION if style == RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE else
                        RANDOM_MOBILE_LIGHT_ROLL_VERSION if style == RANDOM_MOBILE_LIGHT_ROLL_STYLE else
                        STATIONARY_LIGHT_SPAM_VERSION if style == STATIONARY_LIGHT_SPAM_STYLE else
                        STATIONARY_LIGHT_ROLL_VERSION if style == STATIONARY_LIGHT_ROLL_STYLE else
                        STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_VERSION if style == STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_STYLE else
                        STATIONARY_LIGHT_ROLL_STAMINA_VERSION if style == STATIONARY_LIGHT_ROLL_STAMINA_STYLE else
                        DEFENSE_VERSION if style == DEFENSE_STYLE else
                        CLOSE_BACKSTEP_R1_ONLY_VERSION if style == CLOSE_BACKSTEP_R1_ONLY_STYLE else
                        TWOHAND_GREATSWORD_MOBILE_VERSION if style == TWOHAND_GREATSWORD_MOBILE_STYLE else
                        CLOSE_MIXED_HANDS_MOBILE_VERSION if style == CLOSE_MIXED_HANDS_MOBILE_STYLE else
                        CLOSE_MIXED_HANDS_VERSION if style == CLOSE_MIXED_HANDS_STYLE else
                        CLOSE_MIXED_HANDS_V2_VERSION if style == CLOSE_MIXED_HANDS_V2_STYLE else
                        CLOSE_MIXED_TIMING_FOCUS_VERSION if style == CLOSE_MIXED_TIMING_FOCUS_STYLE else
                        CLOSE_MIXED_RELEASE_FOCUS_VERSION if style == CLOSE_MIXED_RELEASE_FOCUS_STYLE else
                        CLOSE_MIXED_ATTACKS_VERSION if style == CLOSE_MIXED_ATTACKS_STYLE else
                        STATIONARY_R1_FOLLOWUP_VERSION if style == STATIONARY_R1_FOLLOWUP_STYLE else
                        STATIONARY_R1_FOLLOWUP_REENGAGE_VERSION if style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE else
                        STATIONARY_R1_FOLLOWUP_MIXED_VERSION if style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE else
                        PRESSURE_R1_COMMITTED_FOLLOWUP_VERSION if style == PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE else
                        PRESSURE_R1_FOLLOWUP_VERSION if style == PRESSURE_R1_FOLLOWUP_STYLE else
                        SPACING_V2_VERSION if style == SPACING_V2_STYLE else VERSION)
        self._seed = None
        self._rng = None
        self._last_now = None
        self._next_attack_at = None
        self._burst_remaining = 0
        self._requested_lights = 0
        self._attempted_opportunities = 0
        self._blank_opportunities = 0
        self._combo_state = "ready"
        self._combo_deadline = None
        self._followup_requests = 0
        self._observed_first_attacks = 0
        self._observed_second_hits = 0
        self._expired_first_attacks = 0
        self._expired_second_hits = 0
        self._stationary_opportunities = 0
        self._stationary_blank_opportunities = 0
        self._spam_last_body = None
        self._spam_observed_body_count = 0
        self._spam_observed_animation_ids = {}
        self._spam_body_audit = []
        self._first_damage_diagnostic = self._new_first_damage_diagnostic()
        self._stationary_roll_inflight = False
        self._stationary_requested_rolls = 0
        self._stationary_stamina = self._new_stationary_stamina()
        self.observation_fault = None
        self._mixed_phase = None
        self._mixed_phase_deadline = None
        self._mixed_phase_history = []
        self._reengage_phase = None
        self._reengage_phase_deadline = None
        self._reengage_not_reached_within_window = False
        self._reengage_not_reached_windows = 0
        self._reengage_phase_history = []
        self._close_bag = []
        self._close_bag_cycles = 0
        self._close_pending = None
        self._close_plan_counts = {}
        self._close_observed_counts = {}
        self._close_unobserved_counts = {}
        self._close_audit = []
        self._mobile_chase = None
        self._mobile_arrival_commit = None
        self._random_mobile = (RandomMobileOpponent(config=self._config)
                               if style in {RANDOM_MOBILE_LIGHT_ROLL_STYLE, RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE,
                                            RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE, RANDOM_MOBILE_RETREAT_ROLL_STYLE}
                               else None)

    def reset(self, seed: int, now: float):
        if isinstance(seed, bool) or not isinstance(seed, int) or not _finite(now):
            raise ValueError("reset requires an integer private seed and finite local time")
        self._seed = seed
        if self._random_mobile is not None:
            self._random_mobile.reset(seed, now)
            self._last_now = None
            return
        self._rng = random.Random(seed)
        self._last_now = None
        self._next_attack_at = now + self._rng.uniform(*self._config.start_delay_s)
        self._burst_remaining = 0
        self._requested_lights = 0
        self._attempted_opportunities = 0
        self._blank_opportunities = 0
        self._combo_state = "ready"
        self._combo_deadline = None
        self._followup_requests = 0
        self._observed_first_attacks = 0
        self._observed_second_hits = 0
        self._expired_first_attacks = 0
        self._expired_second_hits = 0
        self._stationary_opportunities = 0
        self._stationary_blank_opportunities = 0
        self._spam_last_body = None
        self._spam_observed_body_count = 0
        self._spam_observed_animation_ids = {}
        self._spam_body_audit = []
        self._first_damage_diagnostic = self._new_first_damage_diagnostic()
        self._stationary_roll_inflight = False
        self._stationary_requested_rolls = 0
        self._stationary_stamina = self._new_stationary_stamina()
        self.observation_fault = None
        if self._style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE:
            self._mixed_phase = "stationary"
            self._mixed_phase_deadline = now + self._rng.uniform(*self._config.stationary_phase_s)
            self._mixed_phase_history = [{"phase": "stationary", "started_at": now,
                                          "ended_at": None, "movement_requests": 0}]
        if self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE:
            self._reengage_phase = "stationary"
            self._reengage_phase_deadline = now + self._rng.uniform(*self._config.stationary_phase_s)
            self._reengage_not_reached_within_window = False
            self._reengage_not_reached_windows = 0
            self._reengage_phase_history = [{"phase": "stationary", "started_at": now,
                                             "ended_at": None, "movement_requests": 0}]
        if self._style in CLOSE_MIXED_STYLES:
            self._close_bag = []
            self._close_bag_cycles = 0
            self._close_pending = None
            self._close_plan_counts = {}
            self._close_observed_counts = {}
            self._close_unobserved_counts = {}
            self._close_audit = []
            self._mobile_chase = None
            self._mobile_arrival_commit = None

    def shift_schedule(self, delta_s: float):
        """Move private due times when the worker arms at a later boundary."""
        if not _finite(delta_s):
            raise ValueError("finite schedule shift required")
        if self._random_mobile is not None:
            # The pure source keeps both values private and has no timer/thread;
            # this is the adapter's one-time arm-boundary clock translation.
            self._random_mobile._next_tactic_at += delta_s
            self._random_mobile._next_move_at += delta_s
            if self._random_mobile._next_run_at is not None:
                self._random_mobile._next_run_at += delta_s
            return
        self._next_attack_at += delta_s

    def private_metadata(self):
        """Coordinator-only episode audit, never worker status/actor input.

        Schedule/RNG state is intentionally omitted even here. Reproduction
        uses this seed, frozen config, and the recorded local observations.
        """
        result = {"style": self._style, "version": self.version, "seed": self._seed,
                "config": asdict(self._config), "frame_data_version": str(self._frames.version),
                "role": "opponent_only", "live_calibrated": False,
                "requested_lights": self._requested_lights,
                "limitations": "Distance/timing defaults uncalibrated; strength and weaknesses unknown; no guaranteed punish."}
        if self._random_mobile is not None:
            random_mobile = self._random_mobile.private_metadata()
            result.update(requested_lights=random_mobile["planned_input_counts"]["light"],
                          limitations=random_mobile["limitations"],
                          random_mobile_light_roll=random_mobile)
            if self._style == RANDOM_MOBILE_LIGHT_ROLL_JUMP_STYLE:
                result["random_mobile_light_roll_jump"] = random_mobile
            if self._style == RANDOM_MOBILE_LIGHT_ROLL_NO_CHASE_STYLE:
                result["random_mobile_light_roll_no_chase"] = random_mobile
            if self._style == RANDOM_MOBILE_RETREAT_ROLL_STYLE:
                result["random_mobile_retreat_roll"] = random_mobile
            return result
        if self._style == DEFENSE_STYLE:
            result.update(attempted_opportunities=self._attempted_opportunities,
                          blank_opportunities=self._blank_opportunities,
                          opportunity_semantics="due + valid geometry/lock/facing + no conflicting held/pending inputs; not confirmed animation")
        if self._style == STATIONARY_LIGHT_SPAM_STYLE:
            result["stationary_light_spam"] = {
                "private_only": True,
                "direction": "None",
                "sprint": "never starts; an inherited observed Space hold receives release-only before Light",
                "tactic": "Light on every fresh reliable valid locked sample with no held/pending Light, Heavy, or Space",
                "distance_or_facing_gate": False,
                "extra_schedule_delay": False,
                "requested_lights": self._requested_lights,
                "observed_local_body_transitions": self._spam_observed_body_count,
                "observed_local_animation_ids": dict(self._spam_observed_animation_ids),
                "body_audit": list(self._spam_body_audit),
                "semantics": "A request and a later local body transition are separate facts; the body is not asserted to be Light, accepted input, hit, or damage.",
            }
            if self._config.diagnostic_wait_first_self_damage:
                diagnostic = deepcopy(self._first_damage_diagnostic)
                diagnostic.update(private_only=True, waiting=not diagnostic["armed"],
                                  semantics="Wait for a continuous same-identity own HP decrease, immediately request local Light at every free input tick, then stop new requests when one reliable new configured Light body is observed. one_counter_completed means animation observed, not hit or completed damage window; never an actor feature.")
                result["stationary_light_spam"]["first_self_damage_diagnostic"] = diagnostic
        if self._style in STATIONARY_LIGHT_ROLL_STYLES:
            result["stationary_light_roll"] = {
                "private_only": True, "light_probability": .85, "roll_probability": .15,
                "opportunity": "fresh valid locked pair and reliable own clock; no held/pending Light, Heavy or Space",
                "direction": "None for Light; W only during the requested ordinary Roll Space pulse",
                "sprint": "never starts; inherited held Space receives release-only cleanup",
                "distance_or_facing_gate": False, "extra_schedule_delay": False,
                "requested_lights": self._requested_lights,
                "requested_rolls": self._stationary_requested_rolls,
                "attempted_opportunities": self._attempted_opportunities,
                "observed_local_body_transitions": self._spam_observed_body_count,
                "observed_local_animation_ids": dict(self._spam_observed_animation_ids),
                "body_audit": list(self._spam_body_audit),
                "semantics": "One private categorical draw per unblocked opportunity; physical requests are not proof of accepted animations, invulnerability or damage.",
            }
            if self._style in STAMINA_STYLES:
                result["stationary_light_roll"]["stamina_recovery"] = {
                    **deepcopy(self._stationary_stamina), "private_only": True,
                    "observation_fault": self.observation_fault,
                    "source": "current opponent-node slot0 stamina_raw / max_stamina; corrected stamina and remote slot1 are unused",
                    "semantics": "Below low threshold, draw one private recovery fraction and submit no new tactic until observed recovery. Unknown waits without assuming recovery, then faults within the configured timeout. No chase or added movement.",
                }
                if self._style == STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_STYLE:
                    result["stationary_light_roll"]["stamina_recovery"].update(
                        min_distance_m=4., choice_probability=.45, choice_interval_s=[.8,1.6], max_rest_s=3.,
                        semantics="Only beyond4m and below80% stamina, one45% rest choice per private0.8-1.6s opportunity; failed draws continue pressure. Rest until observed target, enemy approaches<=4m, or3s cap. Private plans never enter actor inputs.")
        if self._style in R1_FOLLOWUP_STYLES:
            result["r1_followup"] = {
                "evidence": R1_FOLLOWUP_EVIDENCE,
                "source_animation_id": R1_FOLLOWUP_SOURCE_ID,
                "observed_second_animation_id": R1_FOLLOWUP_OBSERVED_ID,
                "source_phase_s": list(R1_FOLLOWUP_PHASE_S),
                "max_requested_lights_per_burst": 2,
                "requested_first_lights": self._requested_lights - self._followup_requests,
                "followup_requests": self._followup_requests,
                "observed_first_attacks": self._observed_first_attacks,
                "observed_second_hits": self._observed_second_hits,
                "expired_first_attack_observations": self._expired_first_attacks,
                "expired_second_hit_observations": self._expired_second_hits,
                "second_request_geometry": ("stationary_after_observed_first: valid locked pair, measured source phase and no input conflict; no movement or distance/facing gate and the second can whiff"
                                            if self._style == STATIONARY_R1_FOLLOWUP_STYLE else
                                            "reengage_committed_after_observed_first: valid locked pair, measured source phase and no input conflict; the second survives a private pursuit transition and can whiff"
                                            if self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE else
                                            "committed_after_observed_first: valid locked pair, measured source phase and no input conflict; distance/facing may have changed and the second can whiff"
                                            if self._style == PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE else
                                            "requires current generic light distance and facing as well as observed first and measured source phase"),
                "semantics": "Observed first/second counts are local animations, not predicted or labelled hits; a whiff is never a watch-roll result.",
            }
            if self._style in {STATIONARY_R1_FOLLOWUP_STYLE, STATIONARY_R1_FOLLOWUP_MIXED_STYLE,
                               STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE}:
                result["r1_followup"].update(
                    stationary_opportunities=self._stationary_opportunities,
                    stationary_blank_opportunities=self._stationary_blank_opportunities,
                    first_request_geometry=("fresh valid locked pair only; stationary phase has direction None, pursuit uses the existing conservative approach direction, and range/facing do not cancel a scheduled start"
                                            if self._style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE else
                                            "fresh valid locked pair only while stationary; pursuit submits no new first R1 before an observed close re-entry"
                                            if self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE else
                                            "fresh valid locked pair only; direction None, no W/A/S/D chase, and range/facing do not cancel a scheduled start"))
            if self._style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE:
                result["mixed_schedule"] = {
                    "private_only": True, "seed": self._seed,
                    "stationary_phase_s": list(self._config.stationary_phase_s),
                    "pursuit_phase_s": list(self._config.pursuit_phase_s),
                    "phase_history": deepcopy(self._mixed_phase_history),
                    "semantics": "Phase boundaries are private frozen-script audit data, never public worker status or policy features. A phase change does not cancel a committed two-R1 sequence.",
                }
            if self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE:
                result["reengage_schedule"] = {
                    "private_only": True, "seed": self._seed,
                    "stationary_phase_s": list(self._config.stationary_phase_s),
                    "reengage_close_distance": self._config.reengage_close_distance,
                    "pursuit_diagnostic_after_s": self._config.pursuit_diagnostic_after_s,
                    "phase_history": deepcopy(self._reengage_phase_history),
                    "not_reached_within_window": self._reengage_not_reached_within_window,
                    "not_reached_windows": self._reengage_not_reached_windows,
                    "semantics": "Stationary periods may start the evidence-scoped two-R1 script. Pursuit walks without new first R1 requests until a fresh locked observation is at or below the close distance; it never ends from a random pursuit timer. Remaining far past the private diagnostic window continues pursuit until the normal trial horizon. Phase/diagnostic data are private and never policy features.",
                    "sprint": "not used: Space hold/release beside Light has no verified safe semantics for this script",
                }
        if self._style in CLOSE_MIXED_STYLES:
            result["close_mixed_attacks"] = {
                "private_only": True,
                "bag_cycles_started": self._close_bag_cycles,
                "planned_input_counts": deepcopy(self._close_plan_counts),
                "observed_local_animation_counts": deepcopy(self._close_observed_counts),
                "no_observed_body_before_deadline": deepcopy(self._close_unobserved_counts),
                "plan_and_observation_audit": deepcopy(self._close_audit),
                "input_families": {
                    "r1_single": "Light tap from observed standing state",
                    "r1_followup": "only existing measured 27032000 -> 27032010 follow-up window",
                    "r2_tap": "existing Heavy tap; actual resulting animation is unverified",
                    "r2_hold": "bounded script-only Heavy hold; actual resulting animation is unverified",
                    "run_r1/run_r2": "W+Space is followed by an attack only after local observed 10020210 and at least the configured actual-held duration",
                    "roll_r1": "existing forward-roll 27110 phase evidence gates its Light request",
                    "backstep_r1/jump_*/crouch_r1": "actual input sequences; later animation remains evidence, never assumed to be the named attack",
                },
                "candidate_observation_ids": {
                    "standing_light_chain": [27032000, 27032010, 27032020, 27032030, 27032040, 27032050],
                    "running": [27032200, 27032210], "rolling_light": [27032300],
                    "backstep_light": [27032400],
                    "unbound_heavy_catalog_examples_not_current_weapon_mapping": [27032500, 27032505, 27032510, 27032515],
                    "jump": [27033030, 27033230],
                },
                "semantics": "A planned family, a physical key submission and a later local animation body are separate facts. Candidate IDs are audit labels only and do not verify the held weapon, accepted input, hit, safety or damage. No future plan is exposed to the learner.",
                "sprint_safety": "No attack is submitted in the same decision as a Space release. Running plans wait for observed 10020210 plus continuously held Space for >=run_hold_before_attack_s; all other plans require observed standing 10000000-equivalent configured identity.",
                "excluded": "No weapon art, projectile, guard, equipment inference, or learner action-space change.",
            }
            if self._style == CLOSE_MIXED_RELEASE_FOCUS_STYLE:
                result["close_mixed_release_focus"] = {
                    "private_only": True,
                    "base_families_each": 1,
                    "bag_weights": {"r2_tap": self._config.r2_tap_total_per_bag},
                    "total_entries_per_bag": 17,
                    "semantics": "Training-only private shuffle weighting. It changes no input, distance, timing, lifecycle, learner observation, or reward semantics.",
                }
            if self._style == CLOSE_MIXED_TIMING_FOCUS_STYLE:
                result["close_mixed_timing_focus"] = {
                    "private_only": True,
                    "base_families_each": 1,
                    "bag_weights": {"backstep_r1": self._config.backstep_r1_total_per_bag,
                                    "run_r1": self._config.run_r1_total_per_bag,
                                    "r2_tap": self._config.r2_tap_total_per_bag},
                    "total_entries_per_bag": 21,
                    "semantics": "Training-only private shuffle weighting. It changes no input, distance, timing, lifecycle, learner observation, or reward semantics.",
                }
            if self._style == CLOSE_BACKSTEP_R1_ONLY_STYLE:
                result["close_backstep_r1_only"] = {
                    "private_only": True,
                    "bag_weights": {"backstep_r1": self._config.backstep_r1_total_per_bag,
                                    "blank": self._config.blank_total_per_bag},
                    "total_entries_per_bag": 5,
                    "semantics": "Private shuffled family selection only. Random onset, pursuit, input execution, lifecycle, learner observation and reward retain the existing close-mixed semantics. A planned backstep R1 is not proof of an observed attack body.",
                }
            if self._style in {CLOSE_MIXED_HANDS_STYLE, CLOSE_MIXED_HANDS_V2_STYLE}:
                result["close_mixed_attacks"].update(
                    input_families={
                        "r1_single": "Mouse-left slow right-hand greatsword light from observed 2000000 standing state",
                        "left_hand_tap": "Mouse-right script-only guard/VK2 tap from observed 2000000 standing state",
                        **({"r2_tap": "existing Heavy/tactic=3 tap from observed 2000000 standing state",
                            "r2_hold": "bounded script-only Heavy hold for 1.6 s from observed 2000000 standing state"}
                           if self._style == CLOSE_MIXED_HANDS_V2_STYLE else {}),
                    },
                    candidate_observation_ids={},
                    excluded="No weapon art, projectile, old f27 family, equipment inference, or learner action-space change.",
                )
                result["close_mixed_hands"] = {
                    "private_only": True,
                    "bag_weights": {"r1_single": self._config.r1_single_total_per_bag,
                                    "left_hand_tap": self._config.left_hand_tap_total_per_bag,
                                    "blank": self._config.blank_total_per_bag},
                    "bag_probabilities": {"r1_single": .4, "left_hand_tap": .4, "blank": .2},
                    "total_entries_per_bag": 5,
                    "mouse_semantics": {"mouse_left": "slow right-hand greatsword light (user declared)",
                                        "mouse_right": "fast left-hand thrusting-sword tap, emitted as script-only guard/VK2"},
                    "mapping_status": "Both input-to-animation mappings require actual equipment-specific observation; no f27 animation ID is bound.",
                    "semantics": "Plans, random seed and observed local animations stay out of learner observations and actions. left_hand_tap is a bounded guard script pulse, never tactic=3/heavy.",
                }
            if self._style == CLOSE_MIXED_HANDS_MOBILE_STYLE:
                result["close_mixed_attacks"].update(
                    input_families={
                        "r1_single/r1_pair": "Mouse-left right-hand greatsword Light from observed 2000000 standing; pair's second Light waits for a distinct observed local body plus a bounded delay",
                        "left_hand_tap": "Mouse-right script-only guard/VK2 tap from observed 2000000 standing",
                        "r2_tap/r2_hold": "existing Heavy tap or bounded script-only hold from observed 2000000 standing",
                        "run_r1/run_r2": "existing W+Space sequence; attack only after observed configured f02/f10 run identity and calibrated held-Space duration",
                        "pursuit_run_r1/pursuit_run_r2": "one private Light/Heavy request at a time during mobile pursuit, only from a current reviewed f02/f10 run body, actual held Space, facing threshold, and chase_running_attack_distance; another requires this request's later local body or timeout plus the existing next_attack_at cooldown",
                        "roll_r1/crouch_r1/backstep_r1": "existing mechanical roll, crouch, and backstep sequences; later local body remains evidence rather than an assumed weapon mapping",
                    },
                    candidate_observation_ids={},
                    sprint_safety="No attack is submitted in the same decision as a Space release. Running plans wait for observed 2020210 or 10020210 plus continuously held Space for >=run_hold_before_attack_s; this is an exact reviewed-state admission, not an input-to-animation mapping.",
                    excluded="No weapon art, projectile, jump family, old f27 animation mapping, equipment inference, or learner action-space change.",
                )
                result["close_mixed_hands_mobile"] = {
                    "private_only": True,
                    "total_entries_per_bag": 14,
                    "bag_weights": {
                        "r1_single": self._config.r1_single_total_per_bag,
                        "r1_pair": self._config.r1_pair_total_per_bag,
                        "left_hand_tap": self._config.left_hand_tap_total_per_bag,
                        "r2_tap": self._config.r2_tap_total_per_bag,
                        "r2_hold": self._config.r2_hold_total_per_bag,
                        "run_r1": self._config.run_r1_total_per_bag,
                        "run_r2": self._config.run_r2_total_per_bag,
                        "roll_r1": self._config.roll_r1_total_per_bag,
                        "crouch_r1": self._config.crouch_r1_total_per_bag,
                        "backstep_r1": self._config.backstep_r1_total_per_bag,
                        "blank": self._config.blank_total_per_bag,
                    },
                    "opening_delay_s": list(self._config.start_delay_s),
                    "allowed_run_animation_ids": list(self._config.allowed_run_animation_ids),
                    "chase_sprint_min_hold_s": self._config.chase_sprint_min_hold_s,
                    "chase_arrival_commit_distance": self._config.chase_arrival_commit_distance,
                    "chase_arrival_commit_s": self._config.chase_arrival_commit_s,
                    "chase_running_attack_distance": self._config.chase_running_attack_distance,
                    "chase": "When no bounded plan is awaiting confirmation, a fresh valid locked distance above light_distance presses W+Space and continues pursuit. Space is held for at least the observed chase_sprint_min_hold_s before a near-distance release-only decision. Only after a real arrival at light_distance, the later observed release can admit one existing standing plan for chase_arrival_commit_s while distance remains <=chase_arrival_commit_distance; otherwise it resumes pursuit. During one chase, a current reviewed f02/f10 run body with actual held Space, facing threshold, and distance <=chase_running_attack_distance may submit one existing Light or Heavy run input; Space remains held while its real body is awaited. This is a planned-input probe, not proof that a running attack exists, was accepted, hit, or was safe. No private timer ends a far pursuit.",
                    "pair": "Two planned Light submissions are separated by pair_followup_delay_s and a distinct observed local body. They are not asserted to be a weapon combo, accepted input, hit, or damage.",
                    "mapping_status": "All resulting animation IDs are equipment-specific observations. This script binds no f27 ID to the current weapon.",
                    "semantics": "The short opening delay is a private high-pressure schedule so an already aligned close start can draw the existing bag before motion pulls the pair apart. Bag, seed, plans and observations do not enter learner actions or observations.",
                }
            if self._style == TWOHAND_GREATSWORD_MOBILE_STYLE:
                result["close_mixed_attacks"].update(
                    input_families={
                        "r1_single/r1_pair": "Light from observed 12000000 standing; the pair's second Light waits for a distinct observed local body plus a bounded delay",
                        "r2_tap/r2_hold": "existing Heavy tap or bounded script-only Heavy hold from observed 12000000 standing; resulting body is recorded, never assumed",
                        "run_r1/run_r2": "existing W+Space sequence; attack only after observed 12020210 and calibrated held-Space duration",
                        "pursuit_run_r1/pursuit_run_r2": "one private Light/Heavy request at a time during mobile pursuit from observed 12020210, actual held Space, facing threshold, and chase_running_attack_distance; another waits for body/timeout and next_attack_at",
                        "roll_r1/crouch_r1/backstep_r1": "existing mechanical roll, crouch, and backstep sequences; their base-body and resulting-attack mappings remain observations",
                    },
                    candidate_observation_ids={
                        "standing_readiness": [12000000], "running_readiness": [12020210],
                        "observed_current_light": [26032000], "shared_roll": [27110, 27111, 27112, 27113],
                    },
                    sprint_safety="No attack is submitted in the same decision as a Space release. Running plans wait for observed 12020210 plus continuously held Space for >=run_hold_before_attack_s; this readiness admission does not claim a running-input mapping.",
                    excluded="No guard/left-hand attack plan, weapon art, projectile, jump family, old f27 mapping, equipment inference, or learner action-space change.",
                )
                result["twohand_greatsword_mobile"] = {
                    "private_only": True,
                    "total_entries_per_bag": 12,
                    "bag_weights": {
                        "r1_single": self._config.r1_single_total_per_bag,
                        "r1_pair": self._config.r1_pair_total_per_bag,
                        "r2_tap": self._config.r2_tap_total_per_bag,
                        "r2_hold": self._config.r2_hold_total_per_bag,
                        "run_r1": self._config.run_r1_total_per_bag,
                        "run_r2": self._config.run_r2_total_per_bag,
                        "roll_r1": self._config.roll_r1_total_per_bag,
                        "crouch_r1": self._config.crouch_r1_total_per_bag,
                        "backstep_r1": self._config.backstep_r1_total_per_bag,
                        "blank": self._config.blank_total_per_bag,
                    },
                    "opening_delay_s": list(self._config.start_delay_s),
                    "standing_animation_ids": list(self._config.standing_animation_ids),
                    "allowed_run_animation_ids": list(self._config.allowed_run_animation_ids),
                    "observed_light_animation_ids": list(self._config.light_animation_ids),
                    "chase_sprint_min_hold_s": self._config.chase_sprint_min_hold_s,
                    "chase_arrival_commit_distance": self._config.chase_arrival_commit_distance,
                    "chase_arrival_commit_s": self._config.chase_arrival_commit_s,
                    "chase_running_attack_distance": self._config.chase_running_attack_distance,
                    "chase": "The existing mobile chase presses W+Space only while far, holds observed Space before a release-only near decision, and allows bounded run attacks while Space stays held. This is a planned-input schedule, not proof that an attack was accepted, hit, or was safe.",
                    "mapping_status": "12000000 standing, 12020210 run readiness, and 26032000 current Light are recorded setup observations. Heavy, run, roll, crouch, and backstep inputs retain only later local-body evidence; no input-to-animation mapping is inferred.",
                    "excluded_families": ["guard_or_left_hand_attack", "jump", "weapon_art", "projectile"],
                    "semantics": "Bag, seed, plans and local observations are private opponent audit data and never learner observations or actions.",
                }
            if self._style == CLOSE_MIXED_HANDS_V2_STYLE:
                result["close_mixed_hands_v2"] = {
                    "private_only": True,
                    "bag_weights": {"r1_single": self._config.r1_single_total_per_bag,
                                    "left_hand_tap": self._config.left_hand_tap_total_per_bag,
                                    "r2_tap": self._config.r2_tap_total_per_bag,
                                    "r2_hold": self._config.r2_hold_total_per_bag,
                                    "blank": self._config.blank_total_per_bag},
                    "bag_probabilities": {"r1_single": 2 / 9, "left_hand_tap": 2 / 9,
                                          "r2_tap": 2 / 9, "r2_hold": 2 / 9, "blank": 1 / 9},
                    "total_entries_per_bag": 9,
                    "mouse_semantics": {"mouse_left": "slow right-hand greatsword light (user declared)",
                                        "mouse_right": "fast left-hand thrusting-sword tap, emitted as script-only guard/VK2"},
                    "heavy_semantics": {"r2_tap": "existing Heavy/tactic=3 tap", "r2_hold": "existing script-only Heavy hold for 1.6 s"},
                    "mapping_status": "All input-to-animation mappings require actual equipment-specific observation; no f27 animation ID is bound.",
                    "semantics": "Only the private bag distribution extends v1. Ownership, close observation confirmation, timing, execution, learner observation and learner action dimensions are unchanged.",
                }
        if self._style == SPACING_V2_STYLE:
            result["recovery_scope"] = {
                "change": "Only enemy light recovery recognition IDs expanded from standing R1.",
                "animation_ids": list(SPACING_V2_LIGHT_IDS), "frame_version": "1.17",
                "frame_animations_sha256": "02d6fe03f9530989db61b585197c009aa492d4c53685a2898b7fca89850111b6",
                "evidence_refs": [{"path": path, "sha256": sha} for path, sha in SPACING_V2_EVIDENCE],
                "verification": "References to prior fixed-setup observations; this pure script performs no file or inventory verification.",
                "semantics": "Observed phase after every known attack segment; not a guaranteed hit or safe punish.",
                "inventory_ids_verified": False, "live_v2_calibrated": False,
            }
        return result

    def _geometry(self, slots, now):
        if isinstance(slots, Mapping):
            slots = [slots.get(0, {}), slots.get(1, {})]
        if not isinstance(slots, Sequence) or len(slots) != 2:
            return None
        raws = [slot.to_dict() if hasattr(slot, "to_dict") else slot for slot in slots]
        if not all(isinstance(raw, Mapping) for raw in raws):
            return None
        for raw in raws:
            stamp, hp = raw.get("sample_ended"), raw.get("hp")
            if (raw.get("valid") is not True or not _finite(stamp) or not -.005 <= now - stamp <= self._config.max_age_s
                    or not _finite(hp) or hp <= 0):
                return None
            if not all(_finite(raw.get(key)) for key in ("position_x", "position_y", "position_z", "facing_x", "facing_z")):
                return None
            if math.hypot(raw["facing_x"], raw["facing_z"]) <= .1:
                return None
        own, enemy = raws
        if (own.get("lock_target_observed") is not True or own.get("locked") is not True
                or enemy.get("local_id") is None or own.get("lock_target_handle") != enemy["local_id"]):
            return None
        dx, dz = enemy["position_x"] - own["position_x"], enemy["position_z"] - own["position_z"]
        distance = math.hypot(dx, dz)
        if distance <= 1e-6:
            return None
        cosine = (dx * own["facing_x"] + dz * own["facing_z"]) / (distance * math.hypot(own["facing_x"], own["facing_z"]))
        return own, enemy, distance, cosine

    def _observed_light_recovery(self, enemy):
        animation_id = enemy.get("animation_internal_id")
        phase, duration = enemy.get("animation_elapsed_seconds"), enemy.get("animation_duration_seconds")
        if (animation_id not in self._config.light_animation_ids or enemy.get("animation_clock_observed") is not True
                or animation_id not in (enemy.get("animation_a"), enemy.get("animation_b"))
                or not _finite(phase) or not _finite(duration) or not 0 <= phase < duration):
            return False
        # Query phase zero to retain every attack segment, including already
        # elapsed segments. A gap between two attacks is not recovery.
        description = self._frames.describe(animation_id, 0.)
        windows = description.get("attack_windows", [])
        if (not description.get("animation_known") or not description.get("attacks_known") or not windows
                or description.get("bullet_spawn_windows") or description.get("bullet_spawn_history")):
            return False
        ends = [window.get("end_seconds") for window in windows]
        if not all(_finite(end) and end > 0 for end in ends):
            return False
        # This is an opportunity heuristic, not proof of a hit or safe window:
        # cancels, spacing, movement and unknown persistent effects still exist.
        return phase >= max(ends)

    def _schedule_after_light(self, now):
        self._requested_lights += 1
        if self._style in R1_FOLLOWUP_STYLES:
            if self._combo_state == "ready":
                self._combo_state = "await_first"
                self._combo_deadline = now + self._config.first_attack_observation_timeout_s
                return
            if self._combo_state == "await_followup":
                self._followup_requests += 1
                self._combo_state = "await_second"
                self._combo_deadline = now + self._config.second_hit_observation_timeout_s
                return
            raise RuntimeError("invalid pressure_r1_followup burst state")
        if self._style == "pressure":
            interval = self._config.pressure_interval_s
        elif self._style in ("spacing_punish", SPACING_V2_STYLE):
            interval = self._config.punish_interval_s
        else:
            if self._burst_remaining == 0:
                self._burst_remaining = self._rng.choice((1, 2, 3))
            self._burst_remaining -= 1
            interval = self._config.burst_interval_s if self._burst_remaining else self._config.pause_interval_s
        # A late/missed frame never produces a catch-up burst in one call.
        self._next_attack_at = now + self._rng.uniform(*interval)

    def _combo_animation_phase(self, own, animation_id):
        phase, duration = own.get("animation_elapsed_seconds"), own.get("animation_duration_seconds")
        if (own.get("animation_internal_id") != animation_id or own.get("animation_clock_observed") is not True
                or not _finite(phase) or not _finite(duration) or not 0 <= phase < duration):
            return None
        return phase

    def _finish_combo_burst(self, now):
        self._combo_state = "ready"
        self._combo_deadline = None
        # The normal pressure interval is deliberately sampled only between
        # bursts, preserving blank windows and preventing catch-up inputs.
        self._next_attack_at = now + self._rng.uniform(*self._config.pressure_interval_s)

    def _advance_r1_followup(self, own, now):
        """Advance only from this node's observed animation and local clock."""
        if self._combo_state == "await_first":
            phase = self._combo_animation_phase(own, R1_FOLLOWUP_SOURCE_ID)
            if phase is not None:
                self._observed_first_attacks += 1
                self._combo_state = "await_followup"
                self._combo_deadline = None
            elif now >= self._combo_deadline:
                self._expired_first_attacks += 1
                self._finish_combo_burst(now)
        elif self._combo_state == "await_followup":
            phase = self._combo_animation_phase(own, R1_FOLLOWUP_SOURCE_ID)
            if phase is None or phase > R1_FOLLOWUP_PHASE_S[1]:
                # A changed/expired source cannot be treated as a latent
                # combo input. Count no artificial second hit.
                self._expired_first_attacks += 1
                self._finish_combo_burst(now)
        elif self._combo_state == "await_second":
            if self._combo_animation_phase(own, R1_FOLLOWUP_OBSERVED_ID) is not None:
                self._observed_second_hits += 1
                self._finish_combo_burst(now)
            elif now >= self._combo_deadline:
                self._expired_second_hits += 1
                self._finish_combo_burst(now)

    def _advance_mixed_phase(self, now):
        if self._style != STATIONARY_R1_FOLLOWUP_MIXED_STYLE or now < self._mixed_phase_deadline:
            return
        # Change one phase per fresh sample; an observation gap never creates
        # a catch-up sequence of unobserved phase transitions.
        current = self._mixed_phase_history[-1]
        current["ended_at"] = now
        self._mixed_phase = "pursuit" if self._mixed_phase == "stationary" else "stationary"
        interval = (self._config.pursuit_phase_s if self._mixed_phase == "pursuit"
                    else self._config.stationary_phase_s)
        self._mixed_phase_deadline = now + self._rng.uniform(*interval)
        self._mixed_phase_history.append({"phase": self._mixed_phase, "started_at": now,
                                          "ended_at": None, "movement_requests": 0})

    def _advance_reengage_phase(self, now, distance):
        """Advance from a local fresh distance observation, never a random chase end."""
        if self._style != STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE:
            return
        current = self._reengage_phase_history[-1]
        if self._reengage_phase == "stationary":
            if now < self._reengage_phase_deadline:
                return
            current["ended_at"] = now
            self._reengage_phase = "pursuit"
            self._reengage_phase_deadline = now + self._config.pursuit_diagnostic_after_s
            self._reengage_not_reached_within_window = False
            self._reengage_phase_history.append({"phase": "pursuit", "started_at": now,
                                                  "ended_at": None, "movement_requests": 0})
            return
        if distance <= self._config.reengage_close_distance:
            current["ended_at"] = now
            self._reengage_phase = "stationary"
            self._reengage_phase_deadline = now + self._rng.uniform(*self._config.stationary_phase_s)
            self._reengage_phase_history.append({"phase": "stationary", "started_at": now,
                                                  "ended_at": None, "movement_requests": 0})
        elif not self._reengage_not_reached_within_window and now >= self._reengage_phase_deadline:
            self._reengage_not_reached_within_window = True
            self._reengage_not_reached_windows += 1
            current["not_reached_within_window_at"] = now

    @staticmethod
    def _clock(own):
        """Return one observed local animation clock or ``None``.

        This is deliberately stricter than public A/B presence.  The close
        script uses it only to decide whether a *newly observed body* followed
        an input; it does not reconstruct a missing phase or bind an ID to a
        weapon.
        """
        identity = own.get("animation_internal_id")
        phase, duration = own.get("animation_elapsed_seconds"), own.get("animation_duration_seconds")
        if (own.get("animation_clock_observed") is not True or isinstance(identity, bool)
                or not isinstance(identity, int) or identity < 0 or not _finite(phase) or not _finite(duration)
                or not 0 <= phase < duration):
            return None
        return identity, float(phase), float(duration)

    def _close_event(self, event, **payload):
        # A 45-second frozen paper cannot approach this bound under its own
        # timeouts, but retaining a hard cap prevents a malformed long run
        # from turning private audit into an unbounded memory sink.
        if len(self._close_audit) < 256:
            self._close_audit.append({"event": event, **payload})

    def _close_schedule(self, now):
        self._next_attack_at = now + self._rng.uniform(*self._config.inter_action_s)

    def _close_take_family(self):
        if not self._close_bag:
            # Keep the original style's literal list and one shuffle call
            # unchanged so its seed-to-family sequence remains stable.
            self._close_bag = (["blank"] * self._config.blank_total_per_bag
                               + ["backstep_r1"] * self._config.backstep_r1_total_per_bag
                               if self._style == CLOSE_BACKSTEP_R1_ONLY_STYLE else [
                *(["r1_single"] * self._config.r1_single_total_per_bag),
                *(["r1_pair"] * self._config.r1_pair_total_per_bag),
                *(["left_hand_tap"] * self._config.left_hand_tap_total_per_bag),
                *(["r2_tap"] * self._config.r2_tap_total_per_bag),
                *(["r2_hold"] * self._config.r2_hold_total_per_bag),
                *(["run_r1"] * self._config.run_r1_total_per_bag),
                *(["run_r2"] * self._config.run_r2_total_per_bag),
                *(["roll_r1"] * self._config.roll_r1_total_per_bag),
                *(["crouch_r1"] * self._config.crouch_r1_total_per_bag),
                *(["backstep_r1"] * self._config.backstep_r1_total_per_bag),
                *(["blank"] * self._config.blank_total_per_bag),
            ] if self._style == CLOSE_MIXED_HANDS_MOBILE_STYLE else [
                *("r1_single" for _ in range(self._config.r1_single_total_per_bag)),
                *("r1_pair" for _ in range(self._config.r1_pair_total_per_bag)),
                *("r2_tap" for _ in range(self._config.r2_tap_total_per_bag)),
                *("r2_hold" for _ in range(self._config.r2_hold_total_per_bag)),
                *("run_r1" for _ in range(self._config.run_r1_total_per_bag)),
                *("run_r2" for _ in range(self._config.run_r2_total_per_bag)),
                *("roll_r1" for _ in range(self._config.roll_r1_total_per_bag)),
                *("crouch_r1" for _ in range(self._config.crouch_r1_total_per_bag)),
                *("backstep_r1" for _ in range(self._config.backstep_r1_total_per_bag)),
                *("blank" for _ in range(self._config.blank_total_per_bag)),
            ] if self._style == TWOHAND_GREATSWORD_MOBILE_STYLE else [
                *(["r1_single"] * self._config.r1_single_total_per_bag),
                *(["left_hand_tap"] * self._config.left_hand_tap_total_per_bag),
                *(["blank"] * self._config.blank_total_per_bag),
            ] if self._style == CLOSE_MIXED_HANDS_STYLE else [
                *(["r1_single"] * self._config.r1_single_total_per_bag),
                *(["left_hand_tap"] * self._config.left_hand_tap_total_per_bag),
                *(["r2_tap"] * self._config.r2_tap_total_per_bag),
                *(["r2_hold"] * self._config.r2_hold_total_per_bag),
                *(["blank"] * self._config.blank_total_per_bag),
            ] if self._style == CLOSE_MIXED_HANDS_V2_STYLE else [
                "blank", "r1_single", "r1_followup", *(["r2_tap"] * self._config.r2_tap_total_per_bag),
                "r2_hold", *(["run_r1"] * self._config.run_r1_total_per_bag), "run_r2", "roll_r1",
                *(["backstep_r1"] * self._config.backstep_r1_total_per_bag), "jump_r1", "jump_r2", "crouch_r1",
            ] if self._style == CLOSE_MIXED_TIMING_FOCUS_STYLE else [
                "blank", "r1_single", "r1_followup", "r2_tap", "r2_hold",
                "run_r1", "run_r2", "roll_r1", "backstep_r1", "jump_r1",
                "jump_r2", "crouch_r1",
            ] if self._style == CLOSE_MIXED_ATTACKS_STYLE else [
                "blank", "r1_single", "r1_followup", *(["r2_tap"] * self._config.r2_tap_total_per_bag),
                "r2_hold", "run_r1", "run_r2", "roll_r1", "backstep_r1", "jump_r1",
                "jump_r2", "crouch_r1",
            ])
            self._rng.shuffle(self._close_bag)
            self._close_bag_cycles += 1
        return self._close_bag.pop()

    @staticmethod
    def _new_body(clock, baseline):
        if clock is None or baseline is None:
            return False
        # A new ID is a new body.  A same-ID phase rewind can be a restart;
        # only then is it attributed to the preceding plan.
        return clock[0] != baseline[0] or clock[1] + .025 < baseline[1]

    def _close_begin(self, family, now, own, *, stage, deadline=None, **extra):
        baseline = self._clock(own)
        self._close_plan_counts[family] = self._close_plan_counts.get(family, 0) + 1
        self._close_pending = {"family": family, "stage": stage, "at": now,
                               "baseline": baseline, "deadline": deadline, **extra}
        self._close_event("planned_input", family=family, stage=stage, at=now,
                          baseline_animation=None if baseline is None else baseline[0])

    def _close_observe(self, now, own, *, expected_ids=None):
        """Record the first new body for an awaiting plan, without naming it."""
        pending = self._close_pending
        clock = self._clock(own)
        if not self._new_body(clock, pending.get("baseline")):
            return False
        family = pending["family"]
        identity = clock[0]
        observation = {"family": family, "at": now, "animation_internal_id": identity,
                       "phase_s": clock[1], "expected_id": expected_ids is None or identity in expected_ids}
        self._close_observed_counts[identity] = self._close_observed_counts.get(identity, 0) + 1
        self._close_event("observed_local_animation_after_plan", **observation)
        return True

    def _close_abandon(self, now, reason):
        pending = self._close_pending
        if pending is None:
            return
        family = pending["family"]
        self._close_unobserved_counts[family] = self._close_unobserved_counts.get(family, 0) + 1
        self._close_event("plan_without_observed_body", family=family, stage=pending["stage"],
                          at=now, reason=reason)
        self._close_pending = None
        self._close_schedule(now)

    def _close_finish(self, now):
        self._close_pending = None
        self._close_schedule(now)

    def _close_standing(self, own):
        clock = self._clock(own)
        return clock is not None and clock[0] in self._config.standing_animation_ids

    def _close_allowed_run_animation_ids(self):
        # Older close scripts retain their original exact f10 entry.  Only
        # mobile hands adds the reviewed f02 observation ID.
        if self._style in CLOSE_MIXED_MOBILE_STYLES:
            return self._config.allowed_run_animation_ids
        return (10020210,)

    def _close_action(self, direction=0, sprint=0, tactic=0, *, script_key=None, script_duration_s=None):
        return ScriptedAction(direction, sprint, tactic, script_key, script_duration_s)

    def _advance_mobile_chase(self, own, distance, facing_cosine, now, held, pending):
        """Return the mobile-only re-engagement action, or ``None`` to plan.

        A ``sprint=1`` request is deliberately repeated while held: the input
        runtime makes it a single physical press and keeps W/Space down.  The
        timestamp begins only after ``space`` is observed held.  Near distance
        therefore cannot turn an unobserved/short Space press into the old
        release-then-roll sequence.  One current reviewed running body may
        submit an existing Light/Heavy input before release; its body is still
        separately observed.  The ordinary close branch subsequently waits
        for a fresh standing observation before it can submit a bag family.
        """
        chase = self._mobile_chase
        far = distance > self._config.light_distance
        space_present = "space" in held or "space" in pending
        commit = self._mobile_arrival_commit
        if commit is not None:
            if now > commit["deadline"] or distance > self._config.chase_arrival_commit_distance:
                self._close_event("mobile_chase_arrival_commit_expired", at=now, distance=distance)
                self._mobile_arrival_commit = None
            else:
                # The caller will still demand a new observed standing body;
                # this only prevents an immediate far-chase restart after the
                # just-observed release.
                return None
        combat_key_pending = any(key in held or key in pending
                                 for key in ("light", "heavy", "guard", "jump", "crouch"))
        if combat_key_pending:
            # A just-finished scheduler operation must not acquire Space in
            # the same tick.  Keeping the current physical state is safer
            # than synthesising a release/repress cadence beside a combat key.
            return self._close_action()
        if chase is None:
            if not far:
                return None
            chase = {"started_at": now, "space_held_since": None, "release_requested": False,
                     "running_attack_submitted": False}
            self._mobile_chase = chase
            self._close_event("mobile_chase_started", at=now, distance=distance)

        if chase["release_requested"]:
            if space_present:
                # Do not submit a second release while the runtime has not
                # reported the first one.  In particular, never add Light.
                return self._close_action()
            self._close_event("mobile_chase_release_observed", at=now, distance=distance)
            self._mobile_chase = None
            self._mobile_arrival_commit = {
                "deadline": now + self._config.chase_arrival_commit_s,
            }
            self._close_event("mobile_chase_arrival_commit_started", at=now, distance=distance,
                              deadline=self._mobile_arrival_commit["deadline"])
            # This observed release frame is never also a close-plan frame.
            return self._close_action()

        if "space" in held:
            if chase["space_held_since"] is None:
                chase["space_held_since"] = now
                self._close_event("mobile_chase_space_observed", at=now, distance=distance)
            clock = self._clock(own)
            running_attack_ready = (not chase["running_attack_submitted"]
                                    and not (self._style == TWOHAND_GREATSWORD_MOBILE_STYLE
                                             and not far
                                             and now - chase["space_held_since"] >= self._config.chase_sprint_min_hold_s)
                                    and now >= self._next_attack_at
                                    and clock is not None
                                    and clock[0] in self._close_allowed_run_animation_ids()
                                    and distance <= self._config.chase_running_attack_distance
                                    and facing_cosine >= self._config.facing_cosine_for_light)
            if running_attack_ready:
                # A private coin keeps each additional pressure probe mixed
                # between existing running Light and Heavy inputs.  It does
                # not consume or reorder the standing 14-entry bag.  The flag
                # is cleared only by this request's body/timeout handler, and
                # `_next_attack_at` then spaces a later attempt.
                family = "pursuit_run_r1" if self._rng.randrange(2) == 0 else "pursuit_run_r2"
                tactic = 2 if family == "pursuit_run_r1" else 3
                chase["running_attack_submitted"] = True
                self._close_begin(family, now, own, stage="mobile_running_attack",
                                  deadline=now + self._config.response_timeout_s,
                                  expected_ids=None)
                self._close_event("mobile_chase_running_attack", family=family, at=now,
                                  distance=distance, facing_cosine=facing_cosine,
                                  run_animation=clock[0])
                return self._close_action(1, 1, tactic)
            if far or now - chase["space_held_since"] < self._config.chase_sprint_min_hold_s:
                return self._close_action(1, 1, 0)
            chase["release_requested"] = True
            self._close_event("mobile_chase_release_requested", at=now, distance=distance,
                              observed_hold_s=now - chase["space_held_since"])
            # The only request on this decision is release.  In particular it
            # does not combine a Space release with an attack or direction.
            return self._close_action(0, 2, 0)

        if chase["space_held_since"] is not None:
            # A watchdog/fault release is not an accepted chase completion.
            # Restart from a new observed hold rather than treating the old
            # duration as continuous or fabricating a short release cadence.
            chase["space_held_since"] = None
            self._close_event("mobile_chase_space_hold_lost", at=now, distance=distance)
        return self._close_action(1, 1, 0)

    def _advance_close_mixed(self, own, distance, facing_cosine, now, runtime_snapshot):
        """Resolve one bounded private plan at a time for ``close_mixed_attacks``.

        The sequence is intentionally conservative: new plans begin from a
        configured observed standing body, keys never overlap an existing
        pulse, and a missing expected body closes a private attempt rather
        than issuing catch-up inputs.  All times are local observation times.
        """
        pending, held = runtime_snapshot["pending"], runtime_snapshot["held"]
        blocked = any(key in pending or key in held for key in ("light", "heavy", "guard", "space", "jump", "crouch"))
        clock = self._clock(own)
        state = self._close_pending
        if self._style in CLOSE_MIXED_MOBILE_STYLES and state is None:
            mobile_chase_action = self._advance_mobile_chase(own, distance, facing_cosine, now, held, pending)
            if mobile_chase_action is not None:
                return mobile_chase_action
        if ("space" in held or "space" in pending) and (state is None or state["stage"] not in {"run_entry", "roll_entry", "mobile_running_attack"}):
            # A stale/non-script Space state is released alone.  Never combine
            # it with Light/Heavy: a release beside an attack could create an
            # unreviewed running action.  Subsequent attacks require observed
            # standing unless they are inside the explicit run/roll branches.
            return self._close_action(0, 2 if "space" in held and "space" not in pending else 0, 0)

        if state is not None:
            family, stage, deadline = state["family"], state["stage"], state["deadline"]
            if stage == "mobile_running_attack":
                resolved = False
                resolution = None
                if self._close_observe(now, own, expected_ids=state.get("expected_ids")):
                    self._close_finish(now)
                    resolved, resolution = True, "observed_body"
                elif now >= deadline:
                    self._close_abandon(now, "mobile_running_attack_body_not_observed")
                    resolved, resolution = True, "timeout"
                if resolved and self._mobile_chase is not None:
                    # This permits a later pursuit attack only after the
                    # already scheduled post-attempt cooldown.  It never lets
                    # a pending request repeat every control tick.
                    self._mobile_chase["running_attack_submitted"] = False
                    self._close_event("mobile_chase_running_attack_resolved", at=now,
                                      family=family, resolution=resolution)
                # Keep the real run held while its requested body is pending.
                # If a watchdog has already released Space, do not synthesize
                # a re-press beside the still-unresolved combat request.
                return self._close_action(1, 1, 0) if "space" in held else self._close_action()
            if stage == "await_body":
                if self._close_observe(now, own, expected_ids=state.get("expected_ids")):
                    self._close_finish(now)
                elif now >= deadline:
                    self._close_abandon(now, "response_timeout")
                return self._close_action()
            if stage == "r1_first":
                if self._close_observe(now, own, expected_ids={R1_FOLLOWUP_SOURCE_ID}):
                    if clock is not None and clock[0] == R1_FOLLOWUP_SOURCE_ID:
                        state["stage"] = "r1_followup"
                        state["baseline"] = clock
                        state["deadline"] = now + self._config.response_timeout_s
                        return self._close_action()
                    self._close_finish(now)
                elif now >= deadline:
                    self._close_abandon(now, "first_r1_not_observed")
                return self._close_action()
            if stage == "r1_followup":
                phase = self._combo_animation_phase(own, R1_FOLLOWUP_SOURCE_ID)
                if phase is not None and R1_FOLLOWUP_PHASE_S[0] <= phase <= R1_FOLLOWUP_PHASE_S[1] and not blocked:
                    self._requested_lights += 1
                    state.update(stage="r1_second", baseline=clock, deadline=now + self._config.response_timeout_s)
                    self._close_event("planned_input", family=family, stage="r1_second", at=now,
                                      baseline_animation=clock[0])
                    return self._close_action(tactic=2)
                if phase is None or phase > R1_FOLLOWUP_PHASE_S[1] or now >= deadline:
                    self._close_abandon(now, "measured_r1_followup_window_missed")
                return self._close_action()
            if stage == "r1_second":
                if self._close_observe(now, own, expected_ids={R1_FOLLOWUP_OBSERVED_ID}):
                    self._close_finish(now)
                elif now >= deadline:
                    self._close_abandon(now, "second_r1_not_observed")
                return self._close_action()
            if stage == "mobile_pair_first":
                if self._close_observe(now, own):
                    # Current greatsword IDs and cancel timing remain an
                    # observation task.  Wait for one fresh body plus this
                    # bounded local separation before the second real Light;
                    # neither plan is represented as a confirmed chain.
                    state.update(stage="mobile_pair_second_ready", baseline=clock,
                                 earliest_at=now + self._config.pair_followup_delay_s,
                                 deadline=now + self._config.response_timeout_s)
                elif now >= deadline:
                    self._close_abandon(now, "mobile_pair_first_body_not_observed")
                return self._close_action()
            if stage == "mobile_pair_second_ready":
                if now >= state["earliest_at"] and not blocked:
                    self._requested_lights += 1
                    state.update(stage="await_body", baseline=clock,
                                 deadline=now + self._config.response_timeout_s,
                                 expected_ids=None)
                    self._close_event("planned_input", family=family, stage="mobile_pair_second", at=now,
                                      baseline_animation=None if clock is None else clock[0])
                    return self._close_action(tactic=2)
                if now >= deadline:
                    self._close_abandon(now, "mobile_pair_second_input_not_ready")
                return self._close_action()
            if stage == "run_entry":
                # Exact style-specific reviewed run IDs are readiness only.
                # The direct input state must agree and remain observed for
                # the calibrated long-hold period; a first running frame is
                # not a permit to immediately turn this into a short-release
                # roll.
                run_blocked = any(key in pending or key in held for key in ("light", "heavy", "jump", "crouch"))
                if "space" not in held:
                    state["space_held_since"] = None
                elif state.get("space_held_since") is None:
                    state["space_held_since"] = now
                held_since = state.get("space_held_since")
                long_hold = (held_since is not None and now - state["at"] >= self._config.run_hold_before_attack_s
                             and now - held_since >= self._config.run_hold_before_attack_s)
                if (clock is not None and clock[0] in self._close_allowed_run_animation_ids()
                        and "space" in held and long_hold and not run_blocked):
                    tactic = 2 if family == "run_r1" else 3
                    if tactic == 2:
                        self._requested_lights += 1
                    state.update(stage=("mobile_running_attack" if self._style in CLOSE_MIXED_MOBILE_STYLES
                                        else "await_body"), baseline=clock,
                                 deadline=now + self._config.response_timeout_s, expected_ids=None)
                    self._close_event("planned_input", family=family, stage="running_attack", at=now,
                                      baseline_animation=clock[0])
                    return self._close_action(1, 1, tactic)
                if now >= deadline:
                    self._close_abandon(now, "running_entry_not_observed")
                    return self._close_action(0, 2, 0)
                return self._close_action(1, 1, 0)
            if stage == "roll_entry":
                direction = 1 if now < state["hold_until"] else 0
                if (clock is not None and clock[0] == 27110
                        and self._config.roll_light_phase_s[0] <= clock[1] <= self._config.roll_light_phase_s[1]
                        and not blocked):
                    self._requested_lights += 1
                    state.update(stage="await_body", baseline=clock, deadline=now + self._config.response_timeout_s,
                                 expected_ids={27032300})
                    self._close_event("planned_input", family=family, stage="rolling_light", at=now,
                                      baseline_animation=clock[0])
                    return self._close_action(direction, 0, 2)
                if now >= deadline:
                    self._close_abandon(now, "forward_roll_or_phase_not_observed")
                return self._close_action(direction, 0, 0)
            if stage == "await_entry":
                if family == "backstep_r1":
                    # The live calibration ignored an R1 at backstep phase
                    # .033s. Wait for this observed body's table RightAttack
                    # cancel window; do not turn a too-early tap into coverage.
                    ready = False
                    backstep_ids = {27000, 27010, 27020, 27030, 10027000, 10027010, 10027020, 10027030}
                    if self._style == TWOHAND_GREATSWORD_MOBILE_STYLE:
                        backstep_ids.add(12027010)
                    if clock is not None and clock[0] in backstep_ids:
                        desc = self._frames.describe(clock[0], clock[1])
                        ready = any(c.get("kind") == "RightAttack"
                                    and _finite((c.get("regular") or {}).get("start_seconds"))
                                    and _finite((c.get("regular") or {}).get("end_seconds"))
                                    and c["regular"]["start_seconds"] <= clock[1] < c["regular"]["end_seconds"]
                                    for c in desc.get("cancels", []))
                    if not ready or blocked:
                        if now >= deadline:
                            self._close_abandon(now, "backstep_right_attack_window_not_observed")
                        return self._close_action()
                # An idle-loop restart is not proof that Jump/Crouch/Backstep
                # entered the intended context.  Require a genuinely
                # non-standing observed body before sending its follow-up.
                if (clock is not None and clock[0] not in self._config.standing_animation_ids
                        and self._close_observe(now, own)):
                    tactic = state["followup_tactic"]
                    if tactic == 2:
                        self._requested_lights += 1
                    state.update(stage="await_body", baseline=clock, deadline=now + self._config.response_timeout_s,
                                 expected_ids=state.get("expected_ids"))
                    self._close_event("planned_input", family=family, stage="contextual_followup", at=now,
                                      baseline_animation=clock[0] if clock is not None else None)
                    return self._close_action(tactic=tactic)
                if now >= deadline:
                    self._close_abandon(now, "entry_body_not_observed")
                return self._close_action()
            raise RuntimeError("invalid close_mixed_attacks state")

        arrival_commit_open = (self._style in CLOSE_MIXED_MOBILE_STYLES
                               and self._mobile_arrival_commit is not None
                               and now <= self._mobile_arrival_commit["deadline"]
                               and distance <= self._config.chase_arrival_commit_distance)
        if (now < self._next_attack_at
                or (distance > self._config.light_distance and not arrival_commit_open)
                or facing_cosine < self._config.facing_cosine_for_light):
            return self._close_action(1 if distance > self._config.approach_distance else 0, 0, 0)
        if not self._close_standing(own) or blocked:
            return self._close_action()
        family = self._close_take_family()
        if family == "blank":
            self._close_plan_counts[family] = self._close_plan_counts.get(family, 0) + 1
            self._close_event("planned_blank", family=family, at=now)
            self._close_schedule(now)
            return self._close_action()
        if family == "r1_single":
            self._requested_lights += 1
            self._close_begin(family, now, own, stage="await_body", deadline=now + self._config.response_timeout_s,
                              expected_ids=None)
            return self._close_action(tactic=2)
        if family == "r1_pair":
            self._requested_lights += 1
            self._close_begin(family, now, own, stage="mobile_pair_first",
                              deadline=now + self._config.response_timeout_s, expected_ids=None)
            return self._close_action(tactic=2)
        if family == "left_hand_tap":
            self._close_begin(family, now, own, stage="await_body", deadline=now + self._config.response_timeout_s,
                              expected_ids=None)
            return self._close_action(script_key="guard")
        if family == "r1_followup":
            self._requested_lights += 1
            self._close_begin(family, now, own, stage="r1_first", deadline=now + self._config.response_timeout_s)
            return self._close_action(tactic=2)
        if family == "r2_tap":
            self._close_begin(family, now, own, stage="await_body", deadline=now + self._config.response_timeout_s,
                              expected_ids=None)
            return self._close_action(tactic=3)
        if family == "r2_hold":
            # Charged/held attacks can become visible only when the bounded
            # hold releases.  Do not mark a still-held real key as a missing
            # body merely because the ordinary tap response window elapsed.
            self._close_begin(family, now, own, stage="await_body",
                              deadline=now + self._config.heavy_hold_s + self._config.response_timeout_s,
                              expected_ids=None)
            return self._close_action(script_key="heavy", script_duration_s=self._config.heavy_hold_s)
        if family in {"run_r1", "run_r2"}:
            self._close_begin(family, now, own, stage="run_entry", deadline=now + self._config.run_entry_timeout_s,
                              space_held_since=None)
            return self._close_action(1, 1, 0)
        if family == "roll_r1":
            self._close_begin(family, now, own, stage="roll_entry", deadline=now + self._config.entry_timeout_s,
                              hold_until=now + self._config.roll_direction_hold_s)
            return self._close_action(1, 0, 1)
        if family == "backstep_r1":
            self._close_begin(family, now, own, stage="await_entry", deadline=now + self._config.entry_timeout_s,
                              followup_tactic=2, expected_ids={27032400})
            # Direction None + Dodge is the real game backstep input.  Adding
            # S changes this into a backward roll, which is a different plan.
            return self._close_action(0, 0, 1)
        if family in {"jump_r1", "jump_r2", "crouch_r1"}:
            script_key = "jump" if family.startswith("jump") else "crouch"
            tactic = 2 if family.endswith("r1") else 3
            expected = ({27033030} if family == "jump_r1" else {27033230} if family == "jump_r2" else None)
            self._close_begin(family, now, own, stage="await_entry", deadline=now + self._config.entry_timeout_s,
                              followup_tactic=tactic, expected_ids=expected)
            return self._close_action(script_key=script_key)
        raise RuntimeError("unknown close_mixed_attacks family")

    def finalize_private_audit(self, now):
        """Close the current private phase at worker terminal/stop time."""
        if (self._style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE and _finite(now)
                and self._mixed_phase_history and self._mixed_phase_history[-1]["ended_at"] is None):
            self._mixed_phase_history[-1]["ended_at"] = now
        if (self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE and _finite(now)
                and self._reengage_phase_history and self._reengage_phase_history[-1]["ended_at"] is None):
            self._reengage_phase_history[-1]["ended_at"] = now

    def _record_spam_body(self, own, now):
        """Record only an observed local body transition for private audit."""
        body_id, elapsed = own.get("animation_internal_id"), own.get("animation_elapsed_seconds")
        if (isinstance(body_id, bool) or not isinstance(body_id, int) or body_id < 0
                or not _finite(elapsed)):
            return
        marker = body_id, elapsed
        previous = self._spam_last_body
        if previous is not None and (marker[0] != previous[0] or marker[1] < previous[1]):
            self._spam_observed_body_count += 1
            self._spam_observed_animation_ids[body_id] = self._spam_observed_animation_ids.get(body_id, 0) + 1
            if len(self._spam_body_audit) < 2048:
                self._spam_body_audit.append({"event": "observed_local_body_transition_after_spam_requests",
                                              "observed_at": now, "body_before": previous,
                                              "body_after": marker,
                                              "requested_lights_so_far": self._requested_lights})
        self._spam_last_body = marker

    @staticmethod
    def _new_first_damage_diagnostic():
        return {"armed": False, "actor_id": None, "baseline": None, "trigger": None,
                "waiting_observations": 0, "baseline_reset_counts": {},
                "counter_light_requests": 0, "counter_last_clock": None,
                "one_counter_completed": False, "counter_first_observation": None,
                "counter_confirmation_unresolved": False}

    def _reset_first_damage_baseline(self, reason):
        if not getattr(self._config, "diagnostic_wait_first_self_damage", False):
            return
        state = self._first_damage_diagnostic
        state["baseline"] = None
        state["counter_last_clock"] = None
        counts = state["baseline_reset_counts"]
        counts[reason] = counts.get(reason, 0) + 1

    def _first_damage_counter_clock(self, own):
        clock = self._clock(own)
        errors = own.get("read_errors", {})
        if (clock is None or own.get("animation_clock_status") != "observed"
                or not _finite(own.get("animation_speed")) or own["animation_speed"] <= 0
                or not isinstance(errors, Mapping)
                or any(key in errors for key in ("animation_clock", "animation_internal_id",
                                                 "animation_elapsed_seconds", "animation_duration_seconds"))):
            return None
        return {"animation_id": clock[0], "phase_s": clock[1], "duration_s": clock[2],
                "sampled_at": own["sample_ended"]}

    def _observe_first_self_damage(self, own, now):
        """Private local HP receipt, not a timer, reward, or future-action label."""
        state = self._first_damage_diagnostic
        identity, hp, maximum, stamp = (own.get(key) for key in ("local_id", "hp", "max_hp", "sample_ended"))
        errors = own.get("read_errors", {})
        if (isinstance(identity, bool) or not isinstance(identity, int) or identity <= 0
                or own.get("valid") is not True or not _finite(hp) or not _finite(maximum)
                or not 0 < hp <= maximum or not _finite(stamp)
                or not -.005 <= now - stamp <= self._config.max_age_s
                or not isinstance(errors, Mapping) or any(key in errors for key in ("hp", "max_hp", "local_id"))):
            self._reset_first_damage_baseline("unreliable_own_hp")
            return False
        sample = {"actor_id": identity, "sampled_at": stamp, "observed_at": now,
                  "hp": hp, "max_hp": maximum}
        if state["actor_id"] != identity:
            if state["actor_id"] is not None:
                self._reset_first_damage_baseline("identity_changed")
            state.update(actor_id=identity, armed=False, trigger=None, baseline=sample,
                         counter_light_requests=0, counter_last_clock=None,
                         one_counter_completed=False, counter_first_observation=None,
                         counter_confirmation_unresolved=False)
            state["waiting_observations"] += 1
            return False
        if state["armed"]:
            if state["one_counter_completed"] or state["counter_confirmation_unresolved"]:
                return False
            current = self._first_damage_counter_clock(own)
            previous_clock = state["counter_last_clock"]
            state["counter_last_clock"] = current
            if current is None:
                return False
            contiguous = (previous_clock is not None
                          and 0 < current["sampled_at"] - previous_clock["sampled_at"] <= self._config.max_age_s)
            if current["animation_id"] in self._config.light_animation_ids:
                if (contiguous and state["counter_light_requests"] > 0
                        and (current["animation_id"] != previous_clock["animation_id"]
                             or current["phase_s"] < previous_clock["phase_s"] - 1e-6)):
                    state["one_counter_completed"] = True
                    state["counter_first_observation"] = {**current, "observed_at": now,
                                                          "previous_clock": previous_clock}
                    return False
                if not contiguous:
                    # Do not call an already-present body a new counter, or
                    # blindly enqueue another Light across an observation gap.
                    state["counter_confirmation_unresolved"] = True
                    return False
            return True
        state["waiting_observations"] += 1
        previous = state["baseline"]
        if previous is None:
            state["baseline"] = sample
            return False
        delta = stamp - previous["sampled_at"]
        if delta <= 0:
            self._reset_first_damage_baseline("nonadvancing_sample_time")
            return False
        state["baseline"] = sample
        if delta > self._config.max_age_s or maximum != previous["max_hp"]:
            reason = "observation_gap" if delta > self._config.max_age_s else "max_hp_changed"
            counts = state["baseline_reset_counts"]
            counts[reason] = counts.get(reason, 0) + 1
            return False
        if hp < previous["hp"]:
            state["armed"] = True
            state["counter_last_clock"] = self._first_damage_counter_clock(own)
            state["trigger"] = {"previous_observation": previous, "trigger_observation": sample,
                                "hp_decrease": previous["hp"] - hp, "observed_at": now}
            return True
        return False

    @staticmethod
    def _new_stationary_stamina():
        return dict(target_fraction=None, recovery_started_at=None, last_fraction=None,
                    unknown_since=None, unknown_observations=0, recovery_count=0, recovered_count=0,
                    recovery_history=[], next_far_choice_at=None, far_choices=0, far_skips=0)

    def _stationary_stamina_ready(self, own, now, distance=None):
        state = self._stationary_stamina
        if self.observation_fault is not None:
            return False  # A worker interruption must start a new episode.
        raw, maximum = own.get("stamina_raw"), own.get("max_stamina")
        errors = own.get("read_errors") or {}
        reliable = (_finite(raw) and _finite(maximum) and maximum > 0
                    and -maximum <= raw <= maximum
                    and own.get("stamina_raw_observed") is not False
                    and own.get("max_stamina_observed") is not False
                    and isinstance(errors, Mapping)
                    and not any(key in errors for key in ("stamina", "stamina_raw", "max_stamina")))
        if not reliable:
            state["last_fraction"] = None
            state["unknown_observations"] += 1
            if state["unknown_since"] is None:
                state["unknown_since"] = now
            if now - state["unknown_since"] >= self._config.stamina_unknown_timeout_s:
                self.observation_fault = "stationary_stamina_unavailable"
            return False
        state["unknown_since"] = None
        state["last_fraction"] = fraction = raw / maximum
        far_style = self._style == STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_STYLE
        if far_style and state['target_fraction'] is not None:
            reason = ('approached' if distance <= 4. else 'bounded_rest' if now-state['recovery_started_at']>=3. else None)
            if reason:
                state['recovery_history'][-1].update(completed_at=now, recovered_fraction=fraction, end_reason=reason)
                state['target_fraction']=None;state['recovery_started_at']=None
                state['next_far_choice_at']=now+self._rng.uniform(.8,1.6)
                return True
        trigger = fraction < self._config.low_stamina_fraction
        if far_style:
            trigger=False
            if state['target_fraction'] is None and distance > 4. and fraction < .8:
                if state['next_far_choice_at'] is None or now >= state['next_far_choice_at']:
                    state['next_far_choice_at']=now+self._rng.uniform(.8,1.6)
                    state['far_choices']+=1
                    trigger=self._rng.random()<.45
                    if not trigger:state['far_skips']+=1
        if state["target_fraction"] is None and trigger:
            state["target_fraction"] = self._rng.uniform(*self._config.recovery_stamina_fraction)
            if far_style:state['target_fraction']=max(state['target_fraction'],min(.95,fraction+.1))
            state["recovery_started_at"] = now
            state["recovery_count"] += 1
            state["recovery_history"].append(dict(started_at=now, started_fraction=fraction,
                target_fraction=state["target_fraction"], completed_at=None, recovered_fraction=None))
            del state["recovery_history"][:-128]
        if state["target_fraction"] is not None:
            if fraction < state["target_fraction"]:
                return False
            state["target_fraction"] = None
            state["recovery_started_at"] = None
            state["recovered_count"] += 1
            state["recovery_history"][-1].update(completed_at=now, recovered_fraction=fraction)
            if far_style:
                state['recovery_history'][-1]['end_reason']='observed_recovery'
                state['next_far_choice_at']=now+self._rng.uniform(.8,1.6)
        return True

    def act(self, slots, now: float, runtime_snapshot: Mapping) -> tuple[int, int, int] | ScriptedAction:
        if self._random_mobile is not None:
            return self._random_mobile.act(slots, now, runtime_snapshot)
        if self._rng is None:
            raise RuntimeError("reset(seed, now) is required before act")
        if not _finite(now) or (self._last_now is not None and now <= self._last_now):
            raise ValueError("act needs a new finite local sample time")
        self._last_now = now
        if (not isinstance(runtime_snapshot, Mapping) or runtime_snapshot.get("enabled") is not True
                or runtime_snapshot.get("fault_reason")):
            self._reset_first_damage_baseline("runtime_unavailable")
            return NONE
        geometry = self._geometry(slots, now)
        if geometry is None:
            self._reset_first_damage_baseline("source_pair_unavailable")
            return NONE
        _own, enemy, distance, facing_cosine = geometry
        if (getattr(self._config, "diagnostic_wait_first_self_damage", False)
                and not self._observe_first_self_damage(_own, now)):
            return NONE
        self._advance_mixed_phase(now)
        self._advance_reengage_phase(now, distance)
        if self._style in R1_FOLLOWUP_STYLES:
            self._advance_r1_followup(_own, now)
        pending, held = runtime_snapshot.get("pending"), runtime_snapshot.get("held")
        if not isinstance(pending, Mapping) or not isinstance(held, (list, tuple, set, frozenset)):
            return NONE
        if self._style in (STATIONARY_LIGHT_SPAM_STYLE, *STATIONARY_LIGHT_ROLL_STYLES):
            self._record_spam_body(_own, now)
            stamina_ready = (self._style not in STAMINA_STYLES
                             or self._stationary_stamina_ready(_own, now, distance))
            if self.observation_fault is not None:
                return NONE
            if self._style in STATIONARY_LIGHT_ROLL_STYLES and self._stationary_roll_inflight:
                if "space" in pending:
                    # Preserve W until the sole runtime completes its existing
                    # Space pulse; releasing W early could turn it into backstep.
                    return 1, 0, 0
                self._stationary_roll_inflight = False
            # This style never starts a sprint. If a previous owner left a
            # real observed Space hold, release it by itself before any Light.
            if "space" in held and "space" not in pending:
                return 0, 2, 0
            if any(key in pending or key in held for key in ("light", "heavy", "space")):
                return NONE
            if not stamina_ready:
                return NONE
            if self._style in STATIONARY_LIGHT_ROLL_STYLES:
                if self._clock(_own) is None:
                    return NONE
                self._attempted_opportunities += 1
                if self._rng.random() >= .85:
                    self._stationary_requested_rolls += 1
                    self._stationary_roll_inflight = True
                    # Runtime applies W before tapping Space. No sprint hold,
                    # direction schedule, geometry gate or delayed next attack.
                    return 1, 0, 1
            self._requested_lights += 1
            if getattr(self._config, "diagnostic_wait_first_self_damage", False):
                self._first_damage_diagnostic["counter_light_requests"] += 1
            return 0, 0, 2
        if self._style in CLOSE_MIXED_STYLES:
            return self._advance_close_mixed(_own, distance, facing_cosine, now, runtime_snapshot)
        spacing_style = self._style in ("spacing_punish", SPACING_V2_STYLE)
        recovery = spacing_style and self._observed_light_recovery(enemy)
        if (self._style == STATIONARY_R1_FOLLOWUP_STYLE
                or self._style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE and self._mixed_phase == "stationary"):
            direction = 0
        elif self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE:
            direction = 1 if self._reengage_phase == "pursuit" else 0
        elif spacing_style and not recovery:
            direction = 3 if distance < self._config.spacing_near else 1 if distance > self._config.spacing_far else 0
        else:
            direction = 1 if distance > self._config.approach_distance else 0
        sprint = (0 if self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE else
                  2 if self._style != STATIONARY_R1_FOLLOWUP_STYLE and "space" in held and "space" not in pending else 0)
        if self._style == STATIONARY_R1_FOLLOWUP_MIXED_STYLE and self._mixed_phase == "pursuit" and direction:
            self._mixed_phase_history[-1]["movement_requests"] += 1
        if self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE and self._reengage_phase == "pursuit" and direction:
            self._reengage_phase_history[-1]["movement_requests"] += 1
        blocked = any(key in pending or key in held for key in ("light", "heavy", "space"))
        eligible = (distance <= self._config.light_distance and facing_cosine >= self._config.facing_cosine_for_light
                    and (not spacing_style or recovery))
        if (self._style in {STATIONARY_R1_FOLLOWUP_STYLE, STATIONARY_R1_FOLLOWUP_MIXED_STYLE}
                or self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE and self._reengage_phase == "stationary"):
            # A stationary paper still needs the fresh paired lock observation
            # validated by _geometry, but it never chases into a new range or
            # facing threshold before starting its next two-R1 opportunity.
            eligible = True
        if self._style in R1_FOLLOWUP_STYLES and self._combo_state == "await_followup":
            phase = self._combo_animation_phase(_own, R1_FOLLOWUP_SOURCE_ID)
            followup_geometry = (True if self._style in
                                 {PRESSURE_R1_COMMITTED_FOLLOWUP_STYLE, STATIONARY_R1_FOLLOWUP_STYLE,
                                  STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE} else eligible)
            eligible = (followup_geometry and phase is not None and R1_FOLLOWUP_PHASE_S[0] <= phase <= R1_FOLLOWUP_PHASE_S[1])
            if eligible and not blocked:
                self._schedule_after_light(now)
                return direction, sprint, 2
            return direction, sprint, 0
        if self._style in R1_FOLLOWUP_STYLES and self._combo_state in {"await_first", "await_second"}:
            # The first input is awaiting an observed body, or the second is
            # awaiting its observed result. _next_attack_at intentionally
            # remains in the past during either state, so never fall through
            # to the generic pressure scheduler and manufacture a third input.
            return direction, sprint, 0
        if eligible and not blocked and now >= self._next_attack_at:
            if (self._style in {STATIONARY_R1_FOLLOWUP_STYLE, STATIONARY_R1_FOLLOWUP_MIXED_STYLE}
                    or self._style == STATIONARY_R1_FOLLOWUP_REENGAGE_STYLE and self._reengage_phase == "stationary"):
                self._stationary_opportunities += 1
                if self._rng.random() < self._config.blank_probability:
                    self._stationary_blank_opportunities += 1
                    self._next_attack_at = now + self._rng.uniform(*self._config.pressure_interval_s)
                    return direction, sprint, 0
            if self._style == DEFENSE_STYLE:
                self._attempted_opportunities += 1
                blank = self._rng.random() < self._config.blank_probability
                # Advance on blank as well. Never accumulate a catch-up burst,
                # and never repeatedly redraw blank while the deadline is due.
                self._next_attack_at = now + self._rng.uniform(*self._config.defense_interval_s)
                if blank:
                    self._blank_opportunities += 1
                else:
                    self._requested_lights += 1
                return direction, sprint, 0 if blank else 2
            self._schedule_after_light(now)
            return direction, sprint, 2
        return direction, sprint, 0
