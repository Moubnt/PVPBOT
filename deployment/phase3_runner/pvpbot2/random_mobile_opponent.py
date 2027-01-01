"""Pure high-pressure mobile opponent decisions for a later worker adapter.

This module neither reads the game nor submits keys.  It consumes only one
current local observation, one current opponent observation, and its own input
runtime snapshot.  ``act`` returns the existing ``(direction, sprint, tactic)``
triple: the later adapter remains responsible for request IDs, arbitration,
leases, key release and terminal stop.

The script deliberately offers only walking/running, Dodge and Light.  Its
random plan and seed are private audit data, never model input.  It is an
uncalibrated frozen sparring paper, not evidence of a strong opponent.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
import random

VERSION = "random-mobile-opponent-v1-light-roll-eight-way"
JUMP_VERSION = "random-mobile-opponent-v1-light-roll-jump-eight-way-private-observed-body"
NO_CHASE_VERSION = "random-mobile-opponent-v1-no-chase-light77-roll18-none05-eight-way-no-distance-gates"
RETREAT_VERSION = "random-mobile-retreat-v1-light12-roll73-none15-observed-stall-reorientation"
# Reviewed f10/f02 ground bodies only; no attack, hurt, Roll, crouch or jump.
# Source: fixed_scope_mixed_hands_f12_v25_left_thrust_r1_chain_clock_hiatus.json
# sha256 c95a106aad2fcd10a5d838ca8542f09b1288119705143f8323c37575bb2ecedb
RETREAT_GROUND_IDS = frozenset((10000000,2000000,
    10020000,10020001,10020002,10020003,10020010,10020011,10020012,10020013,
    10020020,10020021,10020022,10020023,10020100,10020101,10020102,10020103,
    10020110,10020111,10020112,10020113,10020120,10020121,10020122,10020123,
    10020200,10020210,10020220,
    2020000,2020001,2020002,2020003,2020010,2020011,2020012,2020013,
    2020020,2020021,2020022,2020023,2020100,2020101,2020102,2020103,
    2020110,2020111,2020112,2020113,2020120,2020121,2020122,2020123,
    2020200,2020210,2020220))
NONE = (0, 0, 0)
DIRECTIONS = tuple(range(1, 9))
TACTICS = (0, 1, 2)  # none, roll, light; never heavy/script keys/skill


@dataclass(frozen=True)
class RandomMobileDecision:
    """Worker-compatible private script decision for the jump variant only.

    It deliberately mirrors the frozen opponent decision shape without importing
    it: this module remains pure and does not submit a key.  The worker owns the
    shared scheduler, lease, cancellation, and physical key release.
    """

    direction: int = 0
    sprint: int = 0
    tactic: int = 0
    script_key: str | None = None
    script_duration_s: float | None = None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _interval(value, name, *, minimum=0.):
    if (not isinstance(value, tuple) or len(value) != 2 or not all(_finite(item) for item in value)
            or value[0] < minimum or value[0] > value[1]):
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class RandomMobileOpponentConfig:
    """Frozen private preferences for an uncalibrated mobile sparring paper."""

    max_age_s: float = .075
    approach_distance: float = 1.45
    light_distance: float = 1.70
    sprint_distance: float = 2.30
    initial_tactic_delay_s: tuple[float, float] = (.08, .22)
    tactic_interval_s: tuple[float, float] = (.18, .42)
    move_interval_s: tuple[float, float] = (.12, .36)
    light_probability: float = .72
    roll_probability: float = .18
    minimum_sprint_hold_s: float = 1.25
    maximum_sprint_hold_s: float = 2.25

    def __post_init__(self):
        for name in ("max_age_s", "approach_distance", "light_distance", "sprint_distance",
                     "minimum_sprint_hold_s", "maximum_sprint_hold_s"):
            value = getattr(self, name)
            if not _finite(value) or value <= 0:
                raise ValueError(f"invalid {name}")
        if not self.approach_distance <= self.light_distance < self.sprint_distance:
            raise ValueError("distance bands must be ordered")
        _interval(self.initial_tactic_delay_s, "initial_tactic_delay_s", minimum=.001)
        _interval(self.tactic_interval_s, "tactic_interval_s", minimum=.001)
        _interval(self.move_interval_s, "move_interval_s", minimum=.001)
        for name in ("light_probability", "roll_probability"):
            value = getattr(self, name)
            if not _finite(value) or not 0 <= value <= 1:
                raise ValueError(f"invalid {name}")
        if self.light_probability + self.roll_probability > 1:
            raise ValueError("light_probability + roll_probability must be <= 1")
        if self.minimum_sprint_hold_s < 1.25 or self.maximum_sprint_hold_s < self.minimum_sprint_hold_s:
            raise ValueError("sprint hold must retain the calibrated >=1.25 s minimum")


@dataclass(frozen=True)
class RandomMobileLightRollJumpConfig(RandomMobileOpponentConfig):
    """Private mix for the explicit jump sparring style.

    Light stays the dominant requested tactic.  Jump is a low-probability
    script-key request and is only recorded as observed when a later local body
    change is actually visible; it is never treated as a hit or accepted input.
    """

    light_probability: float = .70
    roll_probability: float = .18
    jump_probability: float = .07
    body_observation_timeout_s: float = 1.2

    def __post_init__(self):
        super().__post_init__()
        for name in ("jump_probability",):
            value = getattr(self, name)
            if not _finite(value) or not 0 <= value <= 1:
                raise ValueError(f"invalid {name}")
        if self.light_probability + self.roll_probability + self.jump_probability > 1:
            raise ValueError("light_probability + roll_probability + jump_probability must be <= 1")
        if (not _finite(self.body_observation_timeout_s)
                or not .1 <= self.body_observation_timeout_s <= 5.):
            raise ValueError("invalid body_observation_timeout_s")


@dataclass(frozen=True)
class RandomMobileLightRollNoChaseConfig(RandomMobileOpponentConfig):
    """Private mixed-combat paper: eight-way walk/run, no distance tactic gate.

    The inherited distance fields remain schema-compatible with the older
    random-mobile configuration, but this variant does not use them to choose
    movement, begin a sprint, release a sprint, or suppress a tactic.  A run
    remains a bounded, observed Space hold so it cannot turn into a short
    release followed by a tactic on the same sample.
    """

    light_probability: float = .77
    roll_probability: float = .18
    run_probability: float = .25
    run_interval_s: tuple[float, float] = (.65, 1.35)

    def __post_init__(self):
        super().__post_init__()
        if not _finite(self.run_probability) or not 0 <= self.run_probability <= 1:
            raise ValueError("invalid run_probability")
        _interval(self.run_interval_s, "run_interval_s", minimum=.001)


@dataclass(frozen=True)
class RandomMobileRetreatRollConfig(RandomMobileLightRollNoChaseConfig):
    """Backward-biased frozen paper; own observed stagnation may change heading."""
    light_probability: float = .12
    roll_probability: float = .73
    run_probability: float = .15
    direction_weights: tuple[int, ...] = (1,2,14,2,1,7,7,1)  # 28/35 S/SA/SD
    stall_window_s: float = .75
    stall_progress_m: float = .10
    reorient_duration_s: float = .55

    def __post_init__(self):
        super().__post_init__()
        if (not isinstance(self.direction_weights,tuple) or len(self.direction_weights)!=8
                or any(type(value) is not int or value<=0 for value in self.direction_weights)):
            raise ValueError("direction_weights must contain eight positive integer weights")
        for name,lower,upper in (("stall_window_s",.25,2.),("stall_progress_m",.01,.3),
                                 ("reorient_duration_s",.1,1.)):
            if not _finite(getattr(self,name)) or not lower<=getattr(self,name)<=upper:
                raise ValueError(f"invalid {name}")


class RandomMobileOpponent:
    """Seeded pure decision source with no future-plan input or side effects."""

    def __init__(self, *, config: RandomMobileOpponentConfig | None = None):
        self.config = config or RandomMobileOpponentConfig()
        self._rng = None
        self._seed = None
        self._last_now = None
        self._next_tactic_at = None
        self._next_move_at = None
        self._next_run_at = None
        self._direction = 1
        self._space_held_since = None
        self._awaiting_space_release = False
        self._planned = {"none": 0, "roll": 0, "light": 0}
        self._pending_body_plan = None
        self._observed_body_counts = {"roll": 0, "light": 0, "jump": 0}
        self._unobserved_body_counts = {"roll": 0, "light": 0, "jump": 0}
        self._plan_and_observation_audit = []
        self._movement_requests = 0
        self._sprint_hold_requests = 0
        self._sprint_release_requests = 0
        self._stall_anchor = None
        self._reorient_until = None
        self._reorient_direction = None
        self._reorient_audit = []
        self._roll_stamina_skips = 0

    @property
    def _observes_body(self):
        return isinstance(self.config, RandomMobileLightRollJumpConfig)

    @property
    def _is_no_chase(self):
        return isinstance(self.config, RandomMobileLightRollNoChaseConfig)

    @property
    def _is_retreat(self):
        return isinstance(self.config, RandomMobileRetreatRollConfig)

    @property
    def version(self):
        return (RETREAT_VERSION if self._is_retreat else NO_CHASE_VERSION if self._is_no_chase else
                JUMP_VERSION if self._observes_body else VERSION)

    def reset(self, seed: int, now: float):
        if isinstance(seed, bool) or not isinstance(seed, int) or not _finite(now):
            raise ValueError("reset requires an integer private seed and finite local time")
        self._seed = seed
        self._rng = random.Random(seed)
        self._last_now = None
        self._next_tactic_at = now + self._rng.uniform(*self.config.initial_tactic_delay_s)
        self._next_move_at = now
        self._next_run_at = (now + self._rng.uniform(*self.config.run_interval_s)
                             if self._is_no_chase else None)
        self._direction = 1
        self._space_held_since = None
        self._awaiting_space_release = False
        self._planned = {"none": 0, "roll": 0, "light": 0}
        if self._observes_body:
            self._planned["jump"] = 0
        self._pending_body_plan = None
        self._observed_body_counts = {"roll": 0, "light": 0, "jump": 0}
        self._unobserved_body_counts = {"roll": 0, "light": 0, "jump": 0}
        self._plan_and_observation_audit = []
        self._movement_requests = 0
        self._sprint_hold_requests = 0
        self._sprint_release_requests = 0
        self._stall_anchor = None
        self._reorient_until = None
        self._reorient_direction = None
        self._reorient_audit = []
        self._roll_stamina_skips = 0

    @staticmethod
    def _slot_pair(slots):
        if isinstance(slots, Mapping):
            slots = (slots.get(0), slots.get(1))
        if not isinstance(slots, Sequence) or len(slots) != 2:
            return None
        own, enemy = slots
        if not isinstance(own, Mapping) or not isinstance(enemy, Mapping):
            return None
        return own, enemy

    def _geometry(self, slots, now):
        pair = self._slot_pair(slots)
        if pair is None:
            return None
        own, enemy = pair
        required = ("local_id", "sample_ended", "position_x", "position_z", "facing_x", "facing_z",
                    "animation_internal_id", "animation_elapsed_seconds", "animation_duration_seconds")
        if (any(slot.get("valid") is not True or any(not _finite(slot.get(key)) for key in required)
                for slot in (own, enemy))
                or any(slot.get("animation_clock_observed") is not True for slot in (own, enemy))
                or any(isinstance(slot.get("animation_internal_id"), bool)
                       or not isinstance(slot.get("animation_internal_id"), int)
                       or slot.get("animation_internal_id") < 0 for slot in (own, enemy))
                or any(not 0 <= slot["animation_elapsed_seconds"] < slot["animation_duration_seconds"]
                       for slot in (own, enemy))
                or any(not -.005 <= now - slot["sample_ended"] <= self.config.max_age_s for slot in (own, enemy))
                or own["local_id"] == enemy["local_id"]
                or own.get("locked") is not True or own.get("lock_target_observed") is not True
                or own.get("lock_target_handle") != enemy["local_id"]):
            return None
        dx, dz = enemy["position_x"] - own["position_x"], enemy["position_z"] - own["position_z"]
        distance = math.hypot(dx, dz)
        if distance <= 0:
            return None
        return distance

    @staticmethod
    def _runtime(runtime_snapshot):
        if (not isinstance(runtime_snapshot, Mapping) or runtime_snapshot.get("enabled") is not True
                or runtime_snapshot.get("fault_reason")):
            return None
        held, pending = runtime_snapshot.get("held"), runtime_snapshot.get("pending")
        if not isinstance(held, (list, tuple, set, frozenset)) or not isinstance(pending, Mapping):
            return None
        if not all(isinstance(key, str) for key in held) or not all(isinstance(key, str) for key in pending):
            return None
        return frozenset(held), pending

    def _draw_direction(self, distance):
        if self._is_retreat:
            return self._rng.choices(DIRECTIONS,weights=self.config.direction_weights,k=1)[0]
        if self._is_no_chase:
            # This style deliberately keeps all eight movement headings equally
            # likely, independently of range.  It is not a bearing/chase map.
            return self._rng.choice(DIRECTIONS)
        # Far movement is still randomized across eight inputs, but W / forward
        # diagonals dominate so a runaway target is pursued instead of farmed
        # with empty light pulses. At close range all eight headings are equal.
        if distance > self.config.approach_distance:
            weighted = ((1, 8), (5, 4), (8, 4), (2, 1), (3, 1), (4, 1), (6, 1), (7, 1))
            total = sum(weight for _, weight in weighted)
            ticket = self._rng.randrange(total)
            for direction, weight in weighted:
                if ticket < weight:
                    return direction
                ticket -= weight
            raise AssertionError("weighted direction selection exhausted")
        return self._rng.choice(DIRECTIONS)

    def _movement(self, now, distance):
        if now >= self._next_move_at:
            self._direction = self._draw_direction(distance)
            self._next_move_at = now + self._rng.uniform(*self.config.move_interval_s)
        return self._direction

    def _retreat_reorientation(self,slots,now,held,pending):
        """Only own past/current motion; never target distance or planned input."""
        own=self._slot_pair(slots)[0]
        errors=own.get('read_errors') or {}
        ground=(own['animation_internal_id'] in RETREAT_GROUND_IDS
                and own.get('animation_internal_id_observed') is not False
                and not any(name in errors for name in ('animation_clock','animation_internal_id','position','position_x','position_z')))
        if not ground:
            self._stall_anchor=None;self._reorient_until=None
            return None
        if self._reorient_until is not None:
            if now<self._reorient_until:return self._reorient_direction
            self._reorient_until=None;self._stall_anchor=None;self._next_move_at=now
        actual_movement=frozenset(held)&frozenset(('w','a','s','d'))
        backing=actual_movement in (frozenset(('s',)),frozenset(('s','a')),frozenset(('s','d')))
        if not backing or pending:
            self._stall_anchor=None
            return None
        position=(own['position_x'],own['position_z'])
        if self._stall_anchor is None:
            self._stall_anchor=(now,*position)
            return None
        before,x,z=self._stall_anchor
        progress=math.hypot(position[0]-x,position[1]-z)
        if progress>self.config.stall_progress_m:
            self._stall_anchor=(now,*position)
            return None
        if now-before<self.config.stall_window_s:return None
        # Bounded lateral/forward trials can leave a corner. They make no claim
        # of detecting a wall or guaranteeing escape; no dedicated chase state.
        self._reorient_direction=self._rng.choice((2,4,1,5,8))
        self._reorient_until=now+self.config.reorient_duration_s
        self._reorient_audit.append(dict(observed_at=now,observed_since=before,
            own_displacement_m=progress,actual_held=sorted(actual_movement),
            own_animation_id=own['animation_internal_id'],direction=self._reorient_direction,
            duration_s=self.config.reorient_duration_s,reason='observed_backward_ground_motion_stalled'))
        self._stall_anchor=None
        return self._reorient_direction

    def _schedule_tactic(self, now):
        self._next_tactic_at = now + self._rng.uniform(*self.config.tactic_interval_s)

    def _schedule_run(self, now):
        self._next_run_at = now + self._rng.uniform(*self.config.run_interval_s)

    def _draw_tactic(self):
        ticket = self._rng.random()
        if ticket < self.config.light_probability:
            return 2, "light"
        if ticket < self.config.light_probability + self.config.roll_probability:
            return 1, "roll"
        if self._observes_body and ticket < (self.config.light_probability + self.config.roll_probability
                                              + self.config.jump_probability):
            return 0, "jump"
        return 0, "none"

    @staticmethod
    def _body_marker(slots):
        pair = RandomMobileOpponent._slot_pair(slots)
        if pair is None:
            return None
        own = pair[0]
        if not isinstance(own, Mapping):
            return None
        body_id, elapsed = own.get("animation_internal_id"), own.get("animation_elapsed_seconds")
        if (isinstance(body_id, bool) or not isinstance(body_id, int) or body_id < 0
                or not _finite(elapsed)):
            return None
        return body_id, elapsed

    def _update_body_plan(self, slots, now):
        """Return true only while a prior jump-style plan remains unresolved."""
        if not self._observes_body or self._pending_body_plan is None:
            return False
        pending = self._pending_body_plan
        marker = self._body_marker(slots)
        baseline = pending["body_before"]
        # Same identity can restart; neither case reconstructs a phase or claims
        # that the requested action was accepted. It is only an observed change.
        if marker is not None and (marker[0] != baseline[0] or marker[1] < baseline[1]):
            label = pending["label"]
            self._observed_body_counts[label] += 1
            self._plan_and_observation_audit.append({
                "event": "planned_input_followed_by_observed_local_body",
                "label": label, "requested_at": pending["requested_at"],
                "observed_at": now, "body_before": baseline, "body_after": marker,
            })
            self._pending_body_plan = None
        elif now >= pending["deadline"]:
            label = pending["label"]
            self._unobserved_body_counts[label] += 1
            self._plan_and_observation_audit.append({
                "event": "planned_input_body_observation_timeout",
                "label": label, "requested_at": pending["requested_at"],
                "deadline": pending["deadline"], "body_before": baseline,
            })
            self._pending_body_plan = None
        else:
            return True
        return True

    def _begin_body_plan(self, label, slots, now):
        marker = self._body_marker(slots)
        if marker is None:
            return
        self._pending_body_plan = {
            "label": label, "requested_at": now,
            "deadline": now + self.config.body_observation_timeout_s,
            "body_before": marker,
        }

    def _decision(self, direction, sprint, tactic, *, script_key=None):
        if self._observes_body:
            return RandomMobileDecision(direction, sprint, tactic, script_key=script_key)
        return direction, sprint, tactic

    def private_metadata(self):
        """Coordinator audit only. Random state and schedule are intentionally private."""
        result = {
            "version": self.version,
            "role": "opponent_only",
            "seed": self._seed,
            "config": asdict(self.config),
            "planned_input_counts": dict(self._planned),
            "movement_requests": self._movement_requests,
            "sprint_hold_requests": self._sprint_hold_requests,
            "sprint_release_requests": self._sprint_release_requests,
            "private_only": True,
            "limitations": ("Uncalibrated frozen sparring paper; planned Light/Roll is not an observed game "
                            "animation, hit, or strong-opponent claim."),
        }
        if self._is_no_chase:
            result["movement_semantics"] = (
                "Eight-way movement and bounded-run opportunities are private RNG choices independent of "
                "distance; this is not target-bearing pursuit.")
            result["tactic_distance_gated"] = False
        if self._is_retreat:
            result.update(movement_semantics=("80% of default movement draws are S/SA/SD, independent of target "
                "range; bounded reorientation uses only own reliable observed ground motion and actual held keys."),
                reorientation_audit=list(self._reorient_audit),reorientation_guarantees_escape=False,
                roll_requires_positive_observed_stamina_raw=True,roll_stamina_skips=self._roll_stamina_skips,
                request_mix_semantics="probabilities per private available tactic opportunity; not animation or time shares")
        if self._observes_body:
            result["limitations"] = ("Uncalibrated frozen sparring paper; planned Light/Roll/Jump is not an "
                                     "observed game animation, accepted input, hit, or strong-opponent claim.")
            result.update(observed_local_body_counts=dict(self._observed_body_counts),
                          body_observation_timeout_counts=dict(self._unobserved_body_counts),
                          pending_body_plan=bool(self._pending_body_plan),
                          plan_and_observation_audit=list(self._plan_and_observation_audit),
                          body_observation_semantics=("A later reliable local body change only; it does not "
                                                      "identify a jump, prove acceptance, or prove a hit."))
        return result

    def act(self, slots, now: float, runtime_snapshot: Mapping) -> tuple[int, int, int] | RandomMobileDecision:
        if self._rng is None:
            raise RuntimeError("reset(seed, now) is required before act")
        if not _finite(now) or self._last_now is not None and now <= self._last_now:
            raise ValueError("act needs a new finite local sample time")
        if self._is_retreat and self._last_now is not None and now-self._last_now>self.config.max_age_s:
            self._stall_anchor=None;self._reorient_until=None
        self._last_now = now
        runtime = self._runtime(runtime_snapshot)
        distance = self._geometry(slots, now)
        if runtime is None or distance is None:
            if self._is_retreat:self._stall_anchor=None;self._reorient_until=None
            return NONE
        held, pending = runtime
        prior_body_plan = self._update_body_plan(slots, now)
        direction = self._movement(now, distance)
        if self._is_retreat:
            reoriented=self._retreat_reorientation(slots,now,held,pending)
            if reoriented is not None:direction=reoriented
        self._movement_requests += 1

        # A real Space hold is authoritative. Do not pair a release with Light
        # or Roll: that edge is calibrated only after >=1.25 s and is submitted
        # alone. The worker fault/stop path remains higher priority than this
        # pure decision source.
        if "space" in held:
            if self._space_held_since is None:
                self._space_held_since = now
            held_for = now - self._space_held_since
            release_due = (held_for >= self.config.maximum_sprint_hold_s if self._is_no_chase
                           else distance <= self.config.light_distance or held_for >= self.config.maximum_sprint_hold_s)
            if (release_due and held_for >= self.config.minimum_sprint_hold_s and "space" not in pending):
                self._awaiting_space_release = True
                self._sprint_release_requests += 1
                return (0, 2, 0)
            self._sprint_hold_requests += 1
            return (direction, 1, 0)
        self._space_held_since = None
        if self._awaiting_space_release:
            # Wait for observed release before any new sprint/attack plan.
            self._awaiting_space_release = False
            return NONE

        input_busy = any(key in held or key in pending for key in ("light", "space", "heavy", "jump", "crouch", "skill"))
        if self._is_no_chase and not input_busy and now >= self._next_run_at:
            self._schedule_run(now)
            if self._rng.random() < self.config.run_probability:
                self._sprint_hold_requests += 1
                return (direction, 1, 0)
        if not self._is_no_chase and distance > self.config.sprint_distance and not input_busy:
            self._sprint_hold_requests += 1
            return (direction, 1, 0)
        if input_busy or prior_body_plan or now < self._next_tactic_at:
            return self._decision(direction, 0, 0)
        if not self._is_no_chase and distance > self.config.light_distance:
            # Consume the due opportunity without a far empty swing, then keep
            # moving; later samples may initiate a validated long sprint hold.
            self._planned["none"] += 1
            self._schedule_tactic(now)
            return self._decision(direction, 0, 0)
        tactic, label = self._draw_tactic()
        if self._is_retreat and tactic==1:
            own=self._slot_pair(slots)[0]
            stamina=own.get('stamina_raw')
            errors=own.get('read_errors') or {}
            if (not _finite(stamina) or stamina<=0 or own.get('stamina_raw_observed') is False
                    or any(name in errors for name in ('stamina','stamina_raw'))):
                tactic,label=0,'none'
                self._roll_stamina_skips+=1
        self._planned[label] += 1
        self._schedule_tactic(now)
        if self._observes_body and label != "none":
            self._begin_body_plan(label, slots, now)
        return self._decision(direction, 0, tactic, script_key="jump" if label == "jump" else None)


def make_random_mobile_opponent(*, seed: int, now: float,
                                config: RandomMobileOpponentConfig | None = None) -> RandomMobileOpponent:
    """Create/reset the pure source for a thin future ``ReactiveFrozenScript`` adapter."""
    opponent = RandomMobileOpponent(config=config)
    opponent.reset(seed, now)
    return opponent
