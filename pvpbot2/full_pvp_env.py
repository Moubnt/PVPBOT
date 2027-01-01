"""Opt-in D combat and continuous original-life terminal tails.

Constructing/importing this module never acquires input or contacts a node.
The finite f27 melee coverage is explicit: unrecognised animations,
unreviewed attack behaviors and projectile tracks prevent a terminal proof.
This adapter has fixture coverage; dual-machine tail damage needs live audit.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
import time
import uuid
import threading

import gymnasium as gym
import numpy as np

from .boundary_ppo import BoundaryFrame, BoundaryStep, ExternalInterruption
from .input_runtime import ActionRequest
from .tactic_actions import ATTACK_TACTICS, TACTICS as FULL_TACTICS
from .live_candidates import (LIGHT_EVIDENCE, LIGHT_EVIDENCE_SHA256, VERSION as CANDIDATE_VERSION,
                              resolve_candidates)
from .live_env import LiveBackend
from .model_migration import make_appended_normalization
from .observation_runtime import ControlObservation, finite
from .defense_cadence import DefenseCadence
from .light_wait_choice import LightWaitChoice, LightWaitChoiceConfig
from .lock_recovery import LockRecoveryConfig, own_lock_reason, control_wait_reason, refill_control_wait_proof
from .sprint_turn_guard import SprintTurnGuard
from .nonattack_scope import COMMON_NONATTACK_LIFECYCLE_IDS
from .unnamed_nonattack_scope import UNNAMED_NONATTACK_LIFECYCLE_IDS
from .melee_hurt_scope import SHARED_HURT_LIFECYCLE_IDS
from .terminal_death_scope import (EVIDENCE as TERMINAL_DEATH_SCOPE_EVIDENCE,
                                   EVIDENCE_SHA256 as TERMINAL_DEATH_SCOPE_EVIDENCE_SHA256,
                                   VERSION as TERMINAL_DEATH_SCOPE_VERSION,
                                   RELEASED_EVIDENCE as TERMINAL_RELEASED_SCOPE_EVIDENCE,
                                   RELEASED_EVIDENCE_SHA256 as TERMINAL_RELEASED_SCOPE_SHA256,
                                   RELEASED_VERSION as TERMINAL_RELEASED_SCOPE_VERSION,
                                   RELEASED_METHOD as TERMINAL_RELEASED_SCOPE_METHOD,
                                   resolve as resolve_terminal_death_scope,
                                   verify_evidence as verify_terminal_death_scope_evidence)
from .trajectory import (CombatFrame, DeathBoundaryConfig, DrainProof, FrozenHumanMiss,
                         RewardConfig, TrajectoryRecorder)


FINITE_DEFENSE_BOUNDARY = dict(
    version="finite_settled_defense_terminal_v1", boundary_kind="time_limit",
    terminated=True, truncated=False, outcome=None, terminal_bonus=0.,
    requires="same_round_original_life_HP_settlement_and_complete_DrainProof",
    tail_rewards="all_real_continuous_rewards_preserved", bootstrap=False)


STYLES = frozenset(("human335_v1", "pressure", "pressure_r1_followup", "pressure_r1_followup_committed", "stationary_r1_followup", "stationary_r1_followup_mixed", "stationary_r1_followup_reengage", "stationary_light_spam_v1", "stationary_light_roll_v1", "stationary_light_roll_stamina_v2", "stationary_light_roll_distance_stamina_v3", "close_mixed_attacks", "close_mixed_release_focus_v1", "close_mixed_timing_focus_v1", "close_backstep_r1_only_v1", "close_mixed_hands_v1", "close_mixed_hands_v2", "close_mixed_hands_mobile_v1", "twohand_greatsword_mobile_v1", "random_mobile_light_roll_v1", "random_mobile_light_roll_jump_v1", "random_mobile_light_roll_no_chase_v1", "random_mobile_retreat_roll_v1", "spacing_punish", "spacing_punish_v2", "delay_mix", "frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1", "roll_counter_v1", "roll_counter_no_facing_v1"))
LIGHT_IDS = frozenset(range(27032000, 27032051, 10)) | {27032300}
CRITICAL_IDS = frozenset((26031710, 26031719, 27031710, 27031719))
# Exact table entries and current mod Attack/SpEffect graphs were checked in
# the bound static certificate. This permits calibration; it does not certify
# that a requested key combination produced any of these animations in game.
MIXED_MELEE_IDS = frozenset((136030500, 136030505, 26030000, 26030010, 26030200, 26030210, 26030300, 26030310,
    26030400, 27035000, 27032200, 27032210, 27032310, 27032400,
    27032500, 27032505, 27032510, 27032515, 27032700, 27032950, 27032955,
    27033030, 27033060, 27033070, 27033230, 27033260, 27033270,
    145032500, 145032505, 145032510, 145032515, 145032955))
# One current left-thrust jump landing Attack is admitted only from the closed
# observed chain and v15 certificate; this is not a 270330xx family expansion.
LEFT_THRUST_JUMP_ATTACK_IDS = frozenset((27033040,))
MIXED_MELEE_IDS = MIXED_MELEE_IDS | LEFT_THRUST_JUMP_ATTACK_IDS
# Exact f12/current-mod review; input mapping is separately observed in P0.
F12_MELEE_IDS = frozenset((26032000, 26032010, 26032020, 26032200, 26032210,
    26032300, 26032310, 26032400, 26032500, 26032505, 26032510, 26032515,
    26032700, 136032500, 136032505))
MIXED_MELEE_IDS = MIXED_MELEE_IDS | F12_MELEE_IDS
ATTACK_SCOPE_IDS = LIGHT_IDS | CRITICAL_IDS | MIXED_MELEE_IDS
# Finite f02 holding locomotion and observed hurt family; every entry has
# a current-mod non-emitting graph certificate. Missing/unreviewed IDs stay out.
MIXED_HANDS_MOVEMENT_IDS = frozenset((2020000, 2020001, 2020002, 2020003,
    2020010, 2020011, 2020012, 2020013, 2020020, 2020021, 2020022, 2020023,
    2020100, 2020101, 2020102, 2020103, 2020110, 2020111, 2020112, 2020113,
    2020120, 2020121, 2020122, 2020123, 2020200, 2020210, 2020220,
    2022100, 2022101, 2022102, 2022103, 2022200, 2026020, 2026030, 2026250))
MIXED_HANDS_HURT_IDS = frozenset((5300, 5301, 5302, 5303, 5304,
    5310, 5311, 5312, 5313, 5314, 5320, 5321, 5322, 5323, 5324,
    5330, 5331, 5332, 5333, 5334))
# This observed f02 backstep has an exact static review, including its two
# optional-only iframe tracks. It is not a general movement/public-hiatus ID.
F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS = frozenset((2027010,))
# Every current 1.17 a002_390* entry passed the bound per-ID current-mod review.
# This remains isolated from movement, transition, and public-hiatus coverage.
F02_39_LIFECYCLE_CLOCK_SCOPE_IDS = frozenset((
    2390000, 2390001, 2390100, 2390101, 2390102, 2390103,
    2390200, 2390201, 2390202, 2390203, 2390300, 2390301,
    2390302, 2390303, 2390400, 2390401, 2390402, 2390403,
    2390500, 2390600,
))
MIXED_TRANSITION_IDS = frozenset((26031900, 26031910, 26031920, 17002, 2000000, 2020110, 2022100, 5302, 5303, 27000, 27010, 27020, 27030,
    202000, 202010, 202011, 202012, 202013, 202020, 202021, 202022, 202023,
    202030, 202040, 202100, 202110, 202111, 202112, 202113, 202115, 202116,
    202117, 202118, 202120, 202125, 202126, 202127, 202130, 202140,
    300000, 390000, 390001, 10027000, 10027010, 10027020, 10027030,
    10202000, 10202010, 10202011, 10202012, 10202013, 10202020, 10202021,
    10202022, 10202023, 10202030, 10202040, 10202100, 10202110, 10202111,
    10202112, 10202113, 10202115, 10202116, 10202117, 10202118, 10202120,
    10202125, 10202126, 10202127, 10202130, 10202140, 10300000, 10320010, 10320110,
    10322100, 10390000, 10390001, 10390300, 27032501, 27033071, 27033072, 27033081, 27033082, 27033271,
    27033272, 27033281, 27033282, 27033900, 27033910, 27033920)) | MIXED_HANDS_MOVEMENT_IDS | MIXED_HANDS_HURT_IDS
F12_MOVEMENT_IDS = frozenset((12020000, 12020001, 12020002, 12020003,
    12020010, 12020011, 12020012, 12020013, 12020020, 12020021, 12020022, 12020023,
    12020100, 12020101, 12020102, 12020103, 12020110, 12020111, 12020112, 12020113,
    12020120, 12020121, 12020122, 12020123, 12020200, 12020210, 12020220,
    12022100, 12022101, 12022102, 12022103, 12022200, 12026020, 12026030, 12026250))
F12_TRANSITION_IDS = F12_MOVEMENT_IDS | frozenset((12000000, 12202100,
    12202110, 12202111, 12202112, 12202113, 12202115, 12202116, 12202117,
    12202118, 12202120, 12202125, 12202126, 12202127, 12202130, 12202140,
    12300000, 12320010, 12320110, 12322100, 12390300))
# Optional-only backstep iframes grant clock scope, never guaranteed safety
# or the public-clock hiatus/movement exceptions.
F12_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS = frozenset((12027010,))
F12_BOUNCE_CLOCK_SCOPE_IDS = frozenset((26033900,))
F12_CROUCH_LIFECYCLE_CLOCK_SCOPE_IDS = frozenset((12390000, 12390001, 12390303, 12390500))
MIXED_TRANSITION_IDS = MIXED_TRANSITION_IDS | F12_TRANSITION_IDS
SCOPE_VERSION = "scope_mixed_hands_f12_v25_left_thrust_r1_chain_clock_hiatus_20260919"
SCOPE_EVIDENCE = "runs/analysis/mixed_hands_001/fixed_scope_mixed_hands_f12_v25_left_thrust_r1_chain_clock_hiatus.json"
SCOPE_EVIDENCE_SHA256 = "c95a106aad2fcd10a5d838ca8542f09b1288119705143f8323c37575bb2ecedb"
CROUCH_MEDIUM_ROLL_SCOPE_EVIDENCE = "runs/analysis/full_tactics_001/terminal027_audit/scope_evidence.json"
CROUCH_MEDIUM_ROLL_SCOPE_SHA256 = "dd3b3296e34dfd2301b4fd6050bd58d428bcac879760f944ead7785ccc7253f2"
CROUCH_MEDIUM_ROLL_INHERITANCE = {327110: 27110, 327111: 27111, 327112: 27112, 327113: 27113}
CLOCK_HOLE_RESOLUTION_VERSION = "strict_direct_or_public_jump_crouch_melee_hurt_recovery_r1_chain_movement_lifecycle_hiatus_v13"
MOVEMENT_IDS = frozenset((2020110, 2022100, 10020010, 10020011, 10020012, 10020013,
                          10020110, 10020111, 10020112, 10020113,
                          10022100, 10022101, 10022102, 10022103, 10026020, 10026030,
                          10020000, 10020001, 10020002, 10020003, 10020020, 10020021, 10020022, 10020023,
                          10020100, 10020101, 10020102, 10020103, 10020120, 10020121, 10020122, 10020123,
                          10020200, 10020210, 10020220, 10022200, 10026250, 10027010)) | MIXED_HANDS_MOVEMENT_IDS | F12_MOVEMENT_IDS
RECOVERY_IDS = frozenset((5000, 5001, 5002, 5100, 5101, 5102, 5103, 5104, 5110, 5111, 5112, 5113, 5114, 5120, 5121, 5122, 5123, 5124, 5130, 5131, 5132, 5133, 5134, 5200, 5201, 5202, 5203, 5204, 5210, 5211, 5212, 5213, 5214, 5220, 5221, 5222, 5223, 5224, 5230, 5231, 5232, 5233, 5234, 27110, 27111, 27112, 27113, 27033900))
CLOCK_SCOPE_IDS = (ATTACK_SCOPE_IDS | MOVEMENT_IDS | RECOVERY_IDS | MIXED_TRANSITION_IDS
                   | F02_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS | F02_39_LIFECYCLE_CLOCK_SCOPE_IDS
                   | F12_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS | F12_BOUNCE_CLOCK_SCOPE_IDS
                   | F12_CROUCH_LIFECYCLE_CLOCK_SCOPE_IDS
                   | {10000000, 60502, 70000, 27502})
COMMON_NONATTACK_ADDED_CLOCK_IDS = COMMON_NONATTACK_LIFECYCLE_IDS - CLOCK_SCOPE_IDS
CLOCK_SCOPE_IDS = CLOCK_SCOPE_IDS | COMMON_NONATTACK_LIFECYCLE_IDS
UNNAMED_NONATTACK_ADDED_CLOCK_IDS = UNNAMED_NONATTACK_LIFECYCLE_IDS - CLOCK_SCOPE_IDS
CLOCK_SCOPE_IDS = CLOCK_SCOPE_IDS | UNNAMED_NONATTACK_LIFECYCLE_IDS
# More than one unavailable internal-clock row can be scoped only from public
# A/B identities which have independently been reviewed as non-attacking.  This
# is deliberately narrower than CLOCK_SCOPE_IDS: it excludes every light and
# critical attack identity.  It is lifecycle coverage only; it never supplies
# an internal phase or completes a death instance.
PUBLIC_HIATUS_SCOPE_IDS = MOVEMENT_IDS | RECOVERY_IDS | MIXED_TRANSITION_IDS | {10000000, 60502}
# This reviewed crouch-sprint handover first appeared in a terminal tail.
# Unlike the older generic public-hiatus entries, it carries its own complete
# HP/no-gap predicate before lifecycle coverage can be bridged.
CROUCH_SPRINT_TURN_PUBLIC_IDS = frozenset((10320010, 10320110, 10322100, 10390300))
# Separate finite budget for the reviewed turn -> crouch locomotion handover:
# largest family blend (10 TAE frames) plus one existing <=75ms control edge.
# Eight missing rows is ceil(span / nominal 50ms) - 1, not a global allowance.
CROUCH_SPRINT_TURN_ENDPOINT_PAIR = (10390300, 10322100)
MAX_CROUCH_SPRINT_TURN_HIATUS_ROWS = 8
MAX_CROUCH_SPRINT_TURN_HIATUS_SPAN_S = 10 / 30 + .075
MAX_PUBLIC_CLOCK_HIATUS_ROWS = 5
MAX_PUBLIC_CLOCK_HIATUS_SPAN_S = .21
MAX_DIRECT_MELEE_PUBLIC_HIATUS_ROWS = 2
MAX_DIRECT_MELEE_PUBLIC_HIATUS_SPAN_S = .06
# Shared nonattacking envelope, applied more strictly to the FULL interval.
# Reviewed direct sources have finite 3..12-frame blend tracks; this permits
# their bounded hurt handover only, without reconstructing the missing body.
MELEE_HURT_ATTACK_SOURCE_IDS = LIGHT_IDS | MIXED_MELEE_IDS
MAX_MELEE_HURT_HIATUS_ROWS = 5
MAX_MELEE_HURT_HIATUS_TOTAL_SPAN_S = .21
MAX_MOVEMENT_MELEE_HIATUS_ROWS = 5
MAX_MOVEMENT_MELEE_HIATUS_TOTAL_SPAN_S = .21
MAX_HURT_RECOVERY_MELEE_HIATUS_ROWS = 5
MAX_HURT_RECOVERY_MELEE_HIATUS_TOTAL_SPAN_S = .21
# This is not a larger direct-melee hiatus.  It is the sole observed public
# R1-1 -> R1-2 transition whose internal queue was unavailable for three
# complete rows.  Every public channel has to retain this exact direction.
LEFT_THRUST_R1_CHAIN_ENDPOINT_PAIR = (27032000, 27032010)
LEFT_THRUST_R1_CHAIN_PUBLIC_IDS = frozenset(LEFT_THRUST_R1_CHAIN_ENDPOINT_PAIR)
MAX_LEFT_THRUST_R1_CHAIN_HIATUS_ROWS = 3
MAX_LEFT_THRUST_R1_CHAIN_HIATUS_TOTAL_SPAN_S = .21
# A stable two-entry jump playback queue can leave the internal clock absent.
# This is not a generic unknown-clock allowance: every row must match this
# finite reviewed jump family. A briefly readable attack clock may divide a
# single queue hiatus into two holes, so either endpoint can be inside the
# family; this is coverage, never evidence that the attack has finished.
# Exact left-thrust chain from a closed run. It remains separate from the
# general nonattacking hiatus: 27033040 is a reviewed direct Attack and is
# admitted only inside the bounded jump lifecycle proof below.
LEFT_THRUST_JUMP_LIFECYCLE_PUBLIC_IDS = frozenset((10202022, 27033040))
LEFT_THRUST_JUMP_LIFECYCLE_INTERNAL_IDS = frozenset((10202022,))
# Another closed trace uses the exact forward long-jump entry directly into
# the already-reviewed landing. It adds no Attack or ordinary public hiatus.
LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_PUBLIC_IDS = frozenset((10202020,))
LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_INTERNAL_IDS = frozenset((10202020,))
# Exact finite long-jump directions used by the current random Jump opponent.
# The dedicated idle-terminal clause below shares the old bounded jump checks;
# it does not turn the general public-hiatus route into an idle exception.
RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS = frozenset((10202020, 10202021, 10202022, 10202023))
RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_INTERNAL_ENTRY_IDS = RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS
# Exact no-attack exits for the current random Jump style, separately reviewed
# against 1.17 and the pinned current-mod effect graph. These are endpoints,
# not a generic public-hiatus expansion; Roll is intentionally absent because
# its current-mod effect closure has not yet been verified.
RANDOM_MOBILE_LONG_JUMP_NONATTACK_TERMINAL_IDS = frozenset((
    5000, 5001, 5002, 5100, 5101, 5102, 5103, 5104, 5110, 5111, 5112, 5113, 5114,
    5120, 5121, 5122, 5123, 5124, 5130, 5131, 5132, 5133, 5134,
    5200, 5201, 5202, 5203, 5204, 5210, 5211, 5212, 5213, 5214,
    5220, 5221, 5222, 5223, 5224, 5230, 5231, 5232, 5233, 5234,
    10000000,
    10020000, 10020001, 10020002, 10020003, 10020010, 10020011, 10020012, 10020013,
    10020020, 10020021, 10020022, 10020023, 10020100, 10020101, 10020102, 10020103,
    10020110, 10020111, 10020112, 10020113, 10020120, 10020121, 10020122, 10020123,
    10020200, 10020210, 10020220, 10022100, 10022101, 10022102, 10022103, 10022200,
    10026020, 10026030, 10026250,
    10202100, 10202110, 10202111, 10202112, 10202113, 10202115, 10202116, 10202117,
    10202118, 10202120, 10202125, 10202126, 10202127, 10202130, 10202140,
    27033071,
))
# 27033040 was already admitted by the v15 exact jumping-Light review. It may
# remain a public blend channel only; it is never a terminal in this clause.
RANDOM_MOBILE_LONG_JUMP_PUBLIC_IDS = (RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS
                                       | RANDOM_MOBILE_LONG_JUMP_NONATTACK_TERMINAL_IDS
                                       | LEFT_THRUST_JUMP_ATTACK_IDS)
BASIC_DIRECTIONAL_JUMP_IDS = frozenset((10202000, 10202010, 10202011, 10202012, 10202013))
JUMP_LIFECYCLE_PUBLIC_IDS = frozenset((
    10202000, 10202010, 10022100, 10026030, 27032310,
    27033030, 27033070, 27033071,
    27033230, 27033270, 27033271,
)) | BASIC_DIRECTIONAL_JUMP_IDS | LEFT_THRUST_JUMP_LIFECYCLE_PUBLIC_IDS | LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_PUBLIC_IDS | RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS
JUMP_LIFECYCLE_INTERNAL_IDS = frozenset((10202000, 10202010,
    27033030, 27033070, 27033071, 27033230, 27033270, 27033271)) | BASIC_DIRECTIONAL_JUMP_IDS | LEFT_THRUST_JUMP_LIFECYCLE_INTERNAL_IDS | LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_INTERNAL_IDS | RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_INTERNAL_ENTRY_IDS
MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_ROWS = 16
# Reviewed jump entry leaves about .65 s of playback.  Allow one <=75 ms
# control edge, but cap this separately from all ordinary public hiatuses.
MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_SPAN_S = .75
STANDING_IDLE_IDS = frozenset((10000000, 2000000, 12000000))
FINAL_QUIET_POSE_IDS = STANDING_IDLE_IDS | {10300000, 12300000}
FINAL_QUIET_POSE_VERSION = "standing_f10_f02_f12_or_reviewed_crouching_idle_v3"
COVERAGE_ID = ("fixed_f27_mixed_melee_critical:" + LIGHT_EVIDENCE_SHA256 + ":" + SCOPE_VERSION + ":"
               + SCOPE_EVIDENCE_SHA256 + ":" + CLOCK_HOLE_RESOLUTION_VERSION + ":" + FINAL_QUIET_POSE_VERSION
               + ":" + TERMINAL_DEATH_SCOPE_VERSION + ":" + TERMINAL_DEATH_SCOPE_EVIDENCE_SHA256
               + ":" + TERMINAL_RELEASED_SCOPE_SHA256)
ACTORS = ("self", "enemy")
IDLE, DEATH = 10000000, 60502


def _duel_start_bounds():
    """Optional measured square in the live host's current coordinate frame."""
    spec = os.environ.get('PVPBOT2_DUEL_START_BOUNDS')
    if not spec:
        return None
    values = json.loads(spec)
    if (not isinstance(values, list) or len(values) != 5 or not all(finite(v) for v in values)
            or values[3] <= 0 or values[4] <= 0):
        raise ValueError('expected [center_x, center_z, floor_y, half_width, floor_tolerance]')
    return tuple(values)


def _duel_peer_bounds(bounds):
    """Both copies of the same level can have different horizontal origins."""
    spec = os.environ.get("PVPBOT2_DUEL_PEER_OFFSET_XZ")
    if not spec or bounds is None:
        return bounds
    shift = json.loads(spec)
    if not isinstance(shift, list) or len(shift) != 2 or not all(finite(v) for v in shift):
        raise ValueError("expected measured [peer_x - host_x, peer_z - host_z]")
    center = (bounds[0] + shift[0], bounds[1] + shift[1])
    if not all(finite(v) for v in center):
        raise ValueError("invalid peer arena center")
    return center + bounds[2:]


def _duel_inside(slot, bounds):
    cx, cz, floor, half, tolerance = bounds
    coords = [slot.get('position_'+k) for k in 'xyz']
    if not all(finite(v) for v in coords):
        return False
    x, y, z = coords
    return max(abs(x-cx), abs(z-cz)) <= half and abs(y-floor) <= tolerance


def _quiet(state):
    # Missing fields are not positive release evidence.
    return (isinstance(state, dict) and state.get("enabled") is False
            and state.get("held") == [] and state.get("pending") == {}
            and not state.get("fault_reason") and not state.get("release_in_flight"))


def _clock(slot, now, *, allow_end=False):
    phase, duration = slot.get("animation_elapsed_seconds"), slot.get("animation_duration_seconds")
    stamp, identity = slot.get("sample_ended"), slot.get("animation_internal_id")
    valid = (slot.get("valid") is True and slot.get("animation_clock_observed") is True
             and type(identity) is int and 0 <= identity < 10**9
             and finite(stamp) and -.005 <= now - stamp <= .1
             and finite(phase) and finite(duration) and duration > 0 and phase >= 0
             and (phase <= duration if allow_end else phase < duration))
    return (identity, float(phase), float(duration)) if valid else None


def validate_reward_objective(objective, *, stage, roll_request_cost):
    """Keep named reward objectives explicit without changing legacy defaults."""
    if objective not in {"profile_default", "hp_and_stumble", "hp_and_stumble_roll",
                         "hp_stumble_roll_and_outcome_v1"}:
        raise ValueError("unsupported reward objective")
    if objective != "profile_default" and stage != "D_pvp":
        raise ValueError(f"{objective} requires D_pvp")
    if objective == "hp_and_stumble" and roll_request_cost != 0:
        raise ValueError("hp_and_stumble excludes roll request cost")
    if objective in {"hp_and_stumble_roll", "hp_stumble_roll_and_outcome_v1"} and (
            not finite(roll_request_cost) or not 0 < roll_request_cost <= .05):
        raise ValueError(f"{objective} requires explicit roll_request_cost in (0,.05]")
    return objective


class FullPVPBackend(LiveBackend):
    """Same action slots as A; an explicit four-feature schema extension.

    max_round_seconds is a fault bound, never an observable match countdown or
    a draw rule. Once original-life death is observed, max_tail_s governs the
    continuous tail. Opponent style/seed are private scheduling metadata.
    """

    def __init__(self, root, output, run_id, *, stage="D_pvp", capture=True, seed=11,
                 opponent_styles=("pressure",), opponent_opening_flame_spear=False, max_round_seconds=180., max_tail_s=20.,
                 remote_confirmation_s=2., roll_direction_hold_s=.100, frozen_model_bundle=None,
                 alternate_frozen_bundle=None,
                 start_protocol="legacy", control_profile="standard", defense_seconds=12.,
                 movement_decision_seconds=0., sprint_decision_seconds=0., roll_request_cost=0.,
                 sprint_cadence_mode="periodic", sprint_turn_guard=False, sprint_guarded_neutral_roll=False,
                 roll_attack_animation_gate=True, turn_stumble_onset_cost=0.,
                 turn_stumble_animation_ids=(), defense_start_distance=1.0,
                 reward_objective="profile_default", frame_wait_cost_per_second=0.,
                 rolling_roll_request_cost=0., rolling_roll_request_cost_scope="any_rolling",
                 defense_live_settlement=False, roll_timing_gate=False,
                 roll_timing_config=None, light_wait_seconds=0., light_wait_mode="none",
                 append_light_wait_observation=False, animation_action_contract=False,
                 action_window_lead_s=.05, light_action_window_lead_s=.05, action_confirmation_timeout_s=.35,
                 observed_light_candidates=False, roll_retap_gap_s=.010,
                 animation_vocabulary=None, sprint_attack_direction_gate=False,
                 movement_feedback_observation=False, far_distance_cost_hp_per_second=0., attack_whiff_cost_hp=0.,
                 far_forward_direction_limit=None, far_forward_turn_mode='neutral_guard',
                 full_tactics_config=None, guard_break_cost_hp=0., control_period_s=.05, max_gap_s=None,
                 direction_on_roll_window=False, post_opening_spacing=False):
        if type(opponent_opening_flame_spear) is not bool:
            raise ValueError("opponent_opening_flame_spear must be boolean")
        self.opponent_opening_flame_spear = opponent_opening_flame_spear
        self.full_tactics = False
        self.full_tactic_manager = None
        if start_protocol not in {"legacy", "armed_commit_v2"}:
            raise ValueError("unsupported D start_protocol")
        self.start_protocol = start_protocol
        self.duel_start_bounds = _duel_start_bounds()
        self.duel_peer_bounds = _duel_peer_bounds(self.duel_start_bounds)
        if control_profile not in {"standard", "joint_defense", "roll_defense", "movement_defense", "mobile_defense_light"}:
            raise ValueError("unsupported control profile")
        self.control_profile = control_profile
        if type(defense_live_settlement) is not bool:
            raise ValueError("defense_live_settlement must be bool")
        if defense_live_settlement and (stage != "D_pvp" or control_profile not in {"roll_defense", "joint_defense"}):
            raise ValueError("defense_live_settlement requires D_pvp roll_defense or joint_defense")
        self.defense_live_settlement = defense_live_settlement
        if type(roll_timing_gate) is not bool:
            raise ValueError("roll_timing_gate must be bool")
        self.roll_timing_gate = roll_timing_gate
        from .roll_timing_gate import RollTimingConfig, RemoteBulletGate
        self.roll_timing_config = RollTimingConfig(**(roll_timing_config or {}))
        self.remote_bullet_gate = RemoteBulletGate(self.roll_timing_config)
        self.reward_objective = validate_reward_objective(reward_objective,stage=stage,
                                                        roll_request_cost=roll_request_cost)
        from .frame_wait_cost import validate_scope
        self.frame_wait_cost_per_second = validate_scope(frame_wait_cost_per_second,
            stage=stage, control_profile=control_profile, reward_objective=reward_objective)
        from .rolling_roll_request_cost import (validate_scope as validate_rolling_roll_scope,
                                                validate_scope_name as validate_rolling_roll_scope_name)
        self.rolling_roll_request_cost_scope = validate_rolling_roll_scope_name(
            rolling_roll_request_cost_scope)
        self.rolling_roll_request_cost = validate_rolling_roll_scope(rolling_roll_request_cost,
            stage=stage, control_profile=control_profile, reward_objective=reward_objective,
            scope=self.rolling_roll_request_cost_scope)
        if not finite(defense_start_distance) or not .5 <= defense_start_distance <= 6.:
            raise ValueError("defense start distance must be finite in [.5,6] metres")
        if defense_start_distance != 1.0 and not self.defense_mode:
            raise ValueError("custom start distance requires a defense profile")
        self.defense_start_distance = float(defense_start_distance)
        if type(post_opening_spacing) is not bool or (post_opening_spacing and not (
                opponent_opening_flame_spear and self.defense_mode)):
            raise ValueError('post_opening_spacing requires opening Flame Spear and a positioned scenario')
        self.post_opening_spacing = post_opening_spacing
        turn_reward = RewardConfig(turn_stumble_onset_cost=turn_stumble_onset_cost,
                                   turn_stumble_animation_ids=tuple(turn_stumble_animation_ids))
        self.turn_stumble_onset_cost = turn_reward.turn_stumble_onset_cost
        self.turn_stumble_animation_ids = turn_reward.turn_stumble_animation_ids
        from .guard_break_cost import validate_coefficient as validate_guard_break_cost
        self.guard_break_cost_hp = validate_guard_break_cost(guard_break_cost_hp)
        if sprint_cadence_mode != "periodic" and control_profile not in {"joint_defense", "mobile_defense_light"}:
            raise ValueError("hold_dwell is an explicit mobile D attack/defense mode")
        self.sprint_turn_guard = SprintTurnGuard(enabled=sprint_turn_guard)
        if type(sprint_guarded_neutral_roll) is not bool or sprint_guarded_neutral_roll and not sprint_turn_guard:
            raise ValueError("guarded neutral Roll requires explicit sprint turn guard")
        self.sprint_guarded_neutral_roll = sprint_guarded_neutral_roll
        if sprint_turn_guard and control_profile not in {"joint_defense", "mobile_defense_light"}:
            raise ValueError("sprint turn guard requires a mobile defense/attack profile")
        self.cadence = DefenseCadence(movement_decision_seconds, sprint_decision_seconds,
                                      sprint_mode=sprint_cadence_mode,
                                      direction_each_step=(sprint_turn_guard and movement_decision_seconds <= .05))
        if self.cadence.enabled and not self.defense_mode:
            raise ValueError("movement cadence is currently an explicit defense experiment")
        if type(direction_on_roll_window) is not bool or (direction_on_roll_window and not (
                self.cadence.enabled and self.mobility_mode and self.roll_timing_gate)):
            raise ValueError("direction_on_roll_window requires mobile cadence and the observed roll timing gate")
        self.direction_on_roll_window = direction_on_roll_window
        self.light_wait = LightWaitChoice(LightWaitChoiceConfig(light_wait_seconds, light_wait_mode))
        if type(append_light_wait_observation) is not bool:
            raise ValueError("append_light_wait_observation must be bool")
        if append_light_wait_observation and light_wait_seconds != 0:
            raise ValueError("light-wait observation padding requires zero wait seconds")
        if append_light_wait_observation and (control_profile != "mobile_defense_light" or not self.cadence.enabled):
            raise ValueError("light-wait observation padding requires mobile_defense_light with enabled movement cadence")
        self.append_light_wait_observation = append_light_wait_observation
        if self.light_wait.enabled and (control_profile != "mobile_defense_light" or not self.cadence.enabled):
            raise ValueError("light wait requires mobile_defense_light with enabled movement cadence")
        self._light_wait_observation_appended = self.light_wait.enabled or self.append_light_wait_observation
        if type(movement_feedback_observation) is not bool:
            raise ValueError('movement_feedback_observation must be bool')
        if movement_feedback_observation and (not self.append_light_wait_observation
                or self.light_wait.enabled or animation_vocabulary is None):
            raise ValueError('movement feedback requires explicitly migrated categorical policy and disabled Wait padding')
        self.movement_feedback = None
        if movement_feedback_observation:
            from .movement_feedback import MovementFeedback
            self.movement_feedback = MovementFeedback()
        if type(animation_action_contract) is not bool:
            raise ValueError("animation_action_contract must be bool")
        if attack_whiff_cost_hp and not animation_action_contract:
            raise ValueError('whiff preference requires actual tactic confirmation')
        self.far_distance_cost_hp_per_second = far_distance_cost_hp_per_second
        self.attack_whiff_cost_hp = attack_whiff_cost_hp
        from .damage_reward_shaping import validate as validate_damage_shaping
        self.damage_reward_shaping = validate_damage_shaping((full_tactics_config or {}).get('damage_reward_shaping'))
        band = dict((full_tactics_config or {}).get('spacing_band_preference') or {})
        allowed_band = {'maximum_cost_hp_per_second', 'lower_m', 'upper_m', 'ramp_m'}
        if set(band)-allowed_band:
            raise ValueError('unknown spacing_band_preference fields')
        self.spacing_band_reward_fields = dict(
            spacing_band_cost_hp_per_second=band.get('maximum_cost_hp_per_second', 0.),
            spacing_band_lower_m=band.get('lower_m', 4.),
            spacing_band_upper_m=band.get('upper_m', 4.5),
            spacing_band_ramp_m=band.get('ramp_m', 1.5))
        RewardConfig(**self.spacing_band_reward_fields)
        from .far_forward_gate import FarForwardGate
        self.far_forward_gate = FarForwardGate(far_forward_direction_limit, far_forward_turn_mode)
        if animation_action_contract and (control_profile != "mobile_defense_light" or self.light_wait.enabled):
            raise ValueError("animation action contract requires mobile combat with no extended None/Wait")
        if not finite(action_window_lead_s) or not 0 <= action_window_lead_s <= .1:
            raise ValueError("action window lead must be finite in [0,.1]")
        if not finite(light_action_window_lead_s) or not 0 <= light_action_window_lead_s <= .1:
            raise ValueError("Light action window lead must be finite in [0,.1]")
        if not finite(action_confirmation_timeout_s) or not .1 <= action_confirmation_timeout_s <= .5:
            raise ValueError("confirmation bound must be finite in [.1,.5]")
        self.animation_action_contract = animation_action_contract
        if type(observed_light_candidates) is not bool:
            raise ValueError("observed_light_candidates must be bool")
        if observed_light_candidates and (control_profile != "mobile_defense_light" or self.light_wait.enabled):
            raise ValueError("observed Light candidates require mobile combat with no extended None/Wait")
        self.observed_light_candidates = observed_light_candidates
        if not finite(roll_retap_gap_s) or roll_retap_gap_s not in (.010, .020):
            raise ValueError("roll retap gap must be one of the measured .010/.020 settings")
        self.roll_retap_gap_s = float(roll_retap_gap_s)
        self.action_window_lead_s = float(action_window_lead_s)
        self.light_action_window_lead_s = float(light_action_window_lead_s)
        self.action_confirmation_timeout_s = float(action_confirmation_timeout_s)
        self.tactic_confirmation = None
        self.backroll_light = None
        if animation_action_contract:
            from .tactic_confirmation import TacticConfirmation
            from .roll_timing_gate import ROLL_FAMILY_IDS
            confirmation_class = TacticConfirmation
            if (full_tactics_config or {}).get('backroll_light'):
                from .backroll_light import BufferedLightConfirmation
                confirmation_class = BufferedLightConfirmation
            self.tactic_confirmation = confirmation_class(
                light_animation_ids=LIGHT_IDS | {27032200, 27032210, 27032310, 27032400, 27031710, 27031719},
                roll_animation_ids=ROLL_FAMILY_IDS, hurt_animation_ids=SHARED_HURT_LIFECYCLE_IDS | {DEATH},
                timeout_s=self.action_confirmation_timeout_s)
        if not finite(defense_seconds) or not 3 <= defense_seconds < max_round_seconds:
            raise ValueError("defense horizon must be finite and below the fault horizon")
        self.defense_seconds = float(defense_seconds)
        if self.defense_mode and start_protocol != "armed_commit_v2":
            raise ValueError("finite defense requires armed_commit_v2")
        styles = tuple(opponent_styles)
        if stage != "D_pvp" or not styles or any(style not in STYLES for style in styles):
            raise ValueError("D_pvp requires one or more supported frozen opponent styles")
        if {"roll_counter_v1", "roll_counter_no_facing_v1"}.intersection(styles) and start_protocol != "armed_commit_v2":
            raise ValueError("roll counter styles require the explicit armed_commit_v2 protocol")
        if any(not finite(value) or value <= 0 for value in
               (max_round_seconds, max_tail_s, remote_confirmation_s)):
            raise ValueError("round, tail and remote confirmation fault bounds must be finite and positive")
        if (bool({"frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1"}.intersection(styles))) != (frozen_model_bundle is not None):
            raise ValueError("frozen_model style and its explicit verified bundle must be supplied together")
        self.frozen_model_bundle = None
        self.alternate_frozen_bundle = None
        self.paired_manifest = None
        self.paired_bouts = []
        self.training_opponent_index = None
        if frozen_model_bundle is not None:
            from .frozen_model_assets import preflight_bundle
            self.frozen_model_bundle = preflight_bundle(root, frozen_model_bundle)
        if alternate_frozen_bundle is not None:
            from .frozen_model_assets import preflight_bundle, selfplay_pair_versions
            if (tuple(styles) != ('frozen_model',) or self.frozen_model_bundle is None
                    or start_protocol != 'armed_commit_v2'):
                raise ValueError('alternating training opponents require paired, armed frozen selfplay')
            self.alternate_frozen_bundle = preflight_bundle(root, alternate_frozen_bundle)
            self.training_pair_versions = selfplay_pair_versions(root, self.frozen_model_bundle, self.alternate_frozen_bundle)
            from pathlib import Path
            extra = json.loads((Path(root)/self.alternate_frozen_bundle['manifest_path']).read_text(encoding='utf8'))
            if extra.get('paired_sampling'):
                self.paired_manifest = extra
        super().__init__(root, output, run_id, stage="P0_attack", capture=capture, seed=seed,
                         roll_direction_hold_s=roll_direction_hold_s, roll_request_cost=roll_request_cost,
                         roll_attack_animation_gate=roll_attack_animation_gate,
                         control_period_s=control_period_s,max_gap_s=max_gap_s)
        self._normalization = make_appended_normalization(super().fixed_normalization(), old_dimension=7918)
        if self.cadence.enabled:
            from .model_migration import make_defense_normalization
            self._normalization = make_defense_normalization(self._normalization, old_dimension=7922)
        if self._light_wait_observation_appended:
            from .model_migration import make_light_wait_normalization
            self._normalization = make_light_wait_normalization(self._normalization, old_dimension=7926)
        if self.movement_feedback is not None:
            from .movement_feedback import replace_padding_normalization
            self._normalization = replace_padding_normalization(self._normalization)
        self.stage = stage
        self._normalization["stage"] = stage
        self.schema = self._normalization["schema"]
        observation_width = 7930 if self._light_wait_observation_appended else 7926 if self.cadence.enabled else 7922
        self.observation_space = gym.spaces.Box(-1, 1, shape=(observation_width,), dtype=np.float32)
        self.animation_category_encoder = None
        self.sprint_attack_direction_gate = bool(sprint_attack_direction_gate)
        if self.sprint_attack_direction_gate and animation_vocabulary is None:
            raise ValueError("direction-conditioned attack policy requires saved categorical observation schema")
        if animation_vocabulary is not None:
            from .animation_categories import (AnimationCategoryEncoder, AnimationVocabulary,
                make_animation_category_normalization, animation_category_observation_space)
            vocabulary = AnimationVocabulary.from_manifest(animation_vocabulary)
            self._normalization = make_animation_category_normalization(self._normalization, vocabulary)
            self.schema = self._normalization["schema"]
            self.observation_space = animation_category_observation_space(self.observation_space, self.schema)
            self.animation_category_encoder = AnimationCategoryEncoder(vocabulary,history_config=self.observer.config)
        self.opponent_styles = styles
        self.max_round_seconds, self.max_tail_s = float(max_round_seconds), float(max_tail_s)
        self.remote_confirmation_s = float(remote_confirmation_s)
        self._new_ledger()
        if full_tactics_config is not None:
            if full_tactics_config.get('backroll_light'):
                from .backroll_light import BackrollLight
                self.backroll_light=BackrollLight(self.root,full_tactics_config['backroll_light'],self.frames)
            from .full_tactics import FullTactics
            self.full_tactics = True
            # The opt-in component appends its schema and action dimensions
            # only after every preserved legacy observation prefix is built.
            self.full_tactic_manager = FullTactics(self, full_tactics_config)
            self._new_ledger()
        self._clear_round_state()

    @property
    def defense_mode(self):
        return getattr(self, "control_profile", "standard") != "standard"

    @property
    def mobility_mode(self):
        return getattr(self, "control_profile", "standard") in {"joint_defense", "movement_defense", "mobile_defense_light"}

    @property
    def attacks_enabled(self):
        return getattr(self, "control_profile", "standard") in {"standard", "mobile_defense_light"}

    @property
    def threat_coverage_id(self):
        manager = getattr(self, "full_tactic_manager", None)
        if manager is None:
            return COVERAGE_ID
        bound = hashlib.sha256(json.dumps(manager.config, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        return COVERAGE_ID + ":full_tactics:" + bound

    def _new_ledger(self):
        semantics = self.game_semantics or {}
        objective = getattr(self, "reward_objective", "profile_default")
        hp_objective = objective in {"hp_and_stumble", "hp_and_stumble_roll", "hp_stumble_roll_and_outcome_v1"}
        outcome_objective = objective == "hp_stumble_roll_and_outcome_v1"
        self.ledger = TrajectoryRecorder(output=self.output / "transitions.jsonl", max_gap_s=self.max_gap_s,
            frozen_human_handoff=getattr(self, 'frozen_human_handoff', False),
            allow_short_miss_pair=getattr(self, 'allow_short_miss_pair', False),
            frozen_human_pair_v2=getattr(self, 'frozen_human_pair_v2', False),
            reward=RewardConfig(damage_dealt_weight=1. if hp_objective or not self.defense_mode else 0., damage_taken_weight=1.,
                win_bonus=1. if outcome_objective else 0. if hp_objective or self.defense_mode else .5,
                loss_bonus=-1. if outcome_objective else 0. if hp_objective else -.5,
                roll_request_cost=getattr(self, 'roll_request_cost', 0.),
                far_distance_cost_hp_per_second=getattr(self,'far_distance_cost_hp_per_second',0.),
                attack_whiff_cost_hp=getattr(self,'attack_whiff_cost_hp',0.),
                damage_reward_shaping=getattr(self,'damage_reward_shaping',None),
                **getattr(self, 'spacing_band_reward_fields', {}),
                frame_wait_cost_per_second=getattr(self, 'frame_wait_cost_per_second', 0.),
                rolling_roll_request_cost=getattr(self, 'rolling_roll_request_cost', 0.),
                rolling_roll_request_cost_scope=getattr(self, 'rolling_roll_request_cost_scope', "any_rolling"),
                turn_stumble_onset_cost=getattr(self, 'turn_stumble_onset_cost', 0.),
                turn_stumble_animation_ids=getattr(self, 'turn_stumble_animation_ids', ()),
                guard_break_cost_hp=getattr(self, 'guard_break_cost_hp', 0.),
                verified_mod_terminal_settlement=semantics.get("enabled", False),
                mechanism_id=semantics.get("mechanism_id")),
            death_boundary=DeathBoundaryConfig(mode="drain_original_lives", max_tail_s=self.max_tail_s,
                                               threat_coverage_id=self.threat_coverage_id))

    def _clear_round_state(self):
        if getattr(self, "roll_turn_option", None) is not None:
            self.roll_turn_option.reset()
        self._frozen_human_miss = None
        if getattr(self, "full_tactic_manager", None) is not None:
            self.full_tactic_manager.reset()
        self._learner_recovery = None
        self._saved_sampling_control = None
        self._combat_pref_confirmations = []
        if getattr(self, "animation_category_encoder", None) is not None:
            self.animation_category_encoder.reset("new_round")
        self._sprint_attack_proof = None
        self._action_window_proof = None
        self._roll_input_commitment = None
        self._light_exhaustion_proof = None
        if getattr(self, "tactic_confirmation", None) is not None:
            self.tactic_confirmation.reset(reason="new_round")
        self._roll_timing_proof = None
        self._remote_bullet_proof = None
        if hasattr(self, "remote_bullet_gate"):
            self.remote_bullet_gate.reset()
        self._frame_wait_source = None
        self._sample_frame_wait_proof = None
        self._rolling_roll_source = None
        self._sample_rolling_roll_request_cost_proof = None
        if hasattr(self, "cadence"):
            self.cadence.reset()
        if getattr(self, 'movement_feedback', None) is not None:
            self.movement_feedback.reset()
        if hasattr(self, "light_wait"):
            self.light_wait.reset()
        if hasattr(self, "sprint_turn_guard"):
            self.sprint_turn_guard.reset()
        self._sample_turn_stop_source = None
        if hasattr(self, 'far_forward_gate'):
            self.far_forward_gate.reset()
        self._tail_active = False
        self._tail_started_at = None
        self._time_limit_requested = False
        self._alive_settlement_privilege = False
        self._remote_notice_at = None
        self._remote_dead_notices = {}
        self._drain_future = None
        self._drain_seq = None
        self._local_quiet = None
        self._peer_history = deque(maxlen=32)
        self._death_instances = {}
        self._coverage_gaps = {}
        self._coverage_previous = {}
        self._coverage_pending = {}
        self._coverage_clock_holes = []
        self._coverage_stop_saved = False
        self._seen_animation_ids = set()
        self._description_cache = {}
        self._final_receipt_id = None
        self.candidate_diagnostics = None
        self._start_barrier = None
        self._arm_future = None
        self._commit_future = None
        self._commit_seq = None
        self._commit_acknowledged = False
        self._start_cancelled = threading.Event()

    def fixed_normalization(self):
        # Retain A's exact prefix metadata, including its roll_semantics string.
        return deepcopy(self._normalization)

    def public_configuration(self):
        result = super().public_configuration()
        from .opening_flame_spear import VERSION
        result["opponent_opening_flame_spear"] = dict(enabled=getattr(self,"opponent_opening_flame_spear",False),
            version=VERSION, preparation_reward_excluded=True, allow_opening_damage=True, resets_after_cast=False,
            post_opening_spacing=getattr(self,'post_opening_spacing',False),
            post_opening_distance_tolerance_m=.25)
        result['free_stop_light_direction_version']=getattr(self,'free_stop_light_direction_version',None)
        result['learner_lock_recovery'] = dict(version='continuous-same-round-v1',
            timeout_s=LockRecoveryConfig().timeout_s, fixed_clock_HP=True, policy_unique_None=True,
            fresh_correct_target_required=True, death_and_stop_override=True)
        encoder = getattr(self, "animation_category_encoder", None)
        result["animation_categories"] = dict(enabled=encoder is not None,
            vocabulary_sha256=encoder.vocabulary.manifest()["sha256"] if encoder is not None else None,
            raw_ids_are_embedding_lookup_only=True, original_frame_table_prefix_preserved=True)
        result["sprint_attack_direction_gate"] = dict(enabled=getattr(self, "sprint_attack_direction_gate", False),
            safe_directions=[1], affects=["light", "heavy"],
            current_observed_running_and_actual_held_mask=True,
            observed_locomotion_sprint_startup_included=True,
            sampled_direction_and_sprint_conditional_tactic_probability=True,
            ordinary_none_extended=False)
        result["scenario"] = dict(opponent_styles=self.opponent_styles,
            natural_death_only=True, max_round_seconds=self.max_round_seconds,
            max_tail_s=self.max_tail_s, remote_confirmation_s=self.remote_confirmation_s,
            start_protocol=self.start_protocol,
            fault_bounds_are_match_time_limits=False, initial_distance_forced=False)
        result["D_execution"] = dict(directions=9, sprint="keep_only", tactics=["none", "roll", "light"],
            stationary_new_sprint_hold="deferred_without_direction; existing_hold_kept; original_sample_preserved",
            direction_none_roll="bounded forward primitive; see actuator configuration",
            other_roll="respects sampled direction",
            candidate_version=CANDIDATE_VERSION, unknown_candidate_masks_action=False)
        result["control_profile"] = getattr(self, "control_profile", "standard")
        from .observed_light_candidates import VERSION as OBSERVED_LIGHT_VERSION, EVIDENCE as OBSERVED_LIGHT_EVIDENCE, EVIDENCE_SHA256 as OBSERVED_LIGHT_SHA256
        result["observed_light_candidates"] = dict(enabled=self.observed_light_candidates,
            version=OBSERVED_LIGHT_VERSION, evidence=OBSERVED_LIGHT_EVIDENCE,
            evidence_sha256=OBSERVED_LIGHT_SHA256, observation_only=True,
            old_verified_mapping_preferred=True, changes_action_mask=False,
            unobserved_contexts_remain_unknown=True)
        result["defense_live_settlement"] = self.defense_live_settlement
        result["roll_timing_gate"] = dict(enabled=self.roll_timing_gate,
            config=asdict(self.roll_timing_config), rule_assisted_not_learned_timing=True,
            projectiles_in_scope=False, hitstun_blanket_ban=False,
            source="exact_current_policy_observation", evidence_event="roll_timing_decision")
        result["reward_objective"] = getattr(self, "reward_objective", "profile_default")
        result["combat_reward"] = asdict(self.ledger.reward_config)
        from .guard_break_cost import configuration as guard_break_configuration
        result['guard_break_cost_hp'] = self.ledger.reward_config.guard_break_cost_hp
        result['guard_break_preference'] = guard_break_configuration(result['guard_break_cost_hp'])
        result["roll_request_preference"] = dict(coefficient=self.ledger.reward_config.roll_request_cost,
            enabled=bool(self.ledger.reward_config.roll_request_cost),
            scope="one_cost_per_original_sampled_Roll_on_a_trainable_combat_transition",
            cost_metric="roll_request_cost_total", actual_animation_count=False,
            distance_dependent=False, changes_action_mask=False)
        if result["reward_objective"] in {"hp_and_stumble", "hp_and_stumble_roll"}:
            result["normalized_hp_net_formula"] = "episode_return + turn_stumble_cost_total + guard_break_cost_total + roll_request_cost_total + combat_preference_cost_total"
        if result["reward_objective"] == "hp_stumble_roll_and_outcome_v1":
            result["outcome_reward"] = dict(win=1., loss=-1., simultaneous_death=0.,
                time_limit=0., external_interrupt=0.,
                units="normalized_full_HP_bar", applies_once=True,
                scope="complete_valid_original_life_death_boundary_after_HP_settlement_and_DrainProof",
                external_interrupt_transition_reward="None_untrainable_not_fabricated_zero",
                healing_reward=0., changes_action_mask=False, changes_observation=False)
            result["episode_reward_formula"] = (
                "sum(combat_enemy_damage/enemy_max_hp - combat_self_damage/self_max_hp)"
                " + terminal_outcome_bonus - turn_stumble_cost_total - roll_request_cost_total"
                " - combat_preference_cost_total - frame_wait_cost_total - rolling_roll_request_cost_total - guard_break_cost_total"
                " + damage_reward_shaping_adjustment_total")
            result["normalized_hp_net_formula"] = (
                "episode_return - terminal_outcome_bonus + turn_stumble_cost_total + roll_request_cost_total"
                " + combat_preference_cost_total + frame_wait_cost_total + rolling_roll_request_cost_total + guard_break_cost_total"
                " - damage_reward_shaping_adjustment_total")
        result['damage_reward_shaping'] = dict(configuration=getattr(self,'damage_reward_shaping',None),
            raw_HP_unchanged=True, delayed_adjustment_at_observed_settlement=True,
            recovery_requires_damage_after_enemy_active=False,
            clean_scope='enemy attack onset through observed end and 250ms settlement; gaps fail closed',
            no_stagger_requires='all damage edges in own observed attack retain same enemy animation through hit+100ms; any hurt prevents reduction',
            unknown='ordinary HP reward retained', multiplication='damage-only tactical_multiplier * nonstagger_multiplier')
        result['combat_spacing_preferences'] = dict(far_threshold_m=8.,
            far_cost_hp_per_second=self.far_distance_cost_hp_per_second,
            whiff_cost_hp=self.attack_whiff_cost_hp, settlement_grace_s=.25,
            whiff_requires_confirmed_actual_Light=True, enemy_Roll_iframe_overlap_exempt=True,
            uncertain_is_not_whiff=True, real_HP_ledger_unchanged=True)
        result['far_forward_direction_gate'] = self.far_forward_gate.configuration()
        result['spacing_band_preference'] = dict(**getattr(self, 'spacing_band_reward_fields', {}),
            scope='current configured matchup only; opt-in soft occupancy cost, not universal reach',
            zero_reward_inside_band=True, changes_action_mask=False, changes_observation=False,
            excluded='maintenance/reset/death tail/invalid or discontinuous intervals',
            evaluation='report real HP and outcomes separately from spacing_band_cost_total')
        from .frame_wait_cost import configuration as frame_wait_configuration
        result["frame_wait_preference"] = frame_wait_configuration(self.frame_wait_cost_per_second)
        from .rolling_roll_request_cost import configuration as rolling_roll_configuration
        result["rolling_roll_request_preference"] = rolling_roll_configuration(
            self.rolling_roll_request_cost, scope=self.rolling_roll_request_cost_scope)
        result["movement_cadence"] = self.cadence.configuration()
        result["movement_cadence"]["direction_on_roll_window"] = getattr(self, 'direction_on_roll_window', False)
        if getattr(self, 'direction_on_roll_window', False):
            result["movement_cadence"].update(
                version="movement_cadence_roll_window_override_v1", threat_conditioned=True,
                direction_override="current_sample_predicted_roll_coverage_or_explicit_remote_bullet",
                override_does_not_open_roll=True, direction_chosen_by_policy=True,
                pending_turn_commitment_and_resource_masks_preserved=True)
        result['movement_feedback_observation'] = dict(enabled=self.movement_feedback is not None,
            replaces_disabled_Wait_padding=True, possible_obstruction_not_wall_truth=True,
            force_direction=False, extra_reward=False)
        result["learner_roll_retap_gap_s"] = self.roll_retap_gap_s
        result["animation_action_contract"] = dict(enabled=self.animation_action_contract,
            request_lead_s=self.action_window_lead_s, confirmation_timeout_s=self.action_confirmation_timeout_s,
            light_request_lead_s=self.light_action_window_lead_s,
            lead_basis="each_action_own_cancel_window_one_nominal_50ms_decision_period; not_measured_arrival_bound",
            ordinary_None="no_new_request_this_50ms", unknown_cancel="preserve_old_mask_and_record_unknown",
            pending="semantic_confirmation_added_to_physical_pending; Light/Roll mutually closed while unresolved",
            confirmation="new_observed_animation_instance; exact_target_only_when_verified; timeout_is_unknown",
            roll_input_commitment="retain sampled direction slot and execute its original physical roll direction until pulse and confirmation finish; sprint keep; stop overrides",
            light_exhaustion_gate="reliable own signed stamina_raw <= 0 blocks Light; unknown unchanged; no positive cost threshold",
            light_exhaustion_evidence="runs/analysis/symmetric_combat_001/action_contract_gpu003_light_timeout_diagnosis.json",
            rule_assisted_not_learned=True)
        light_wait = getattr(self, "light_wait", None)
        if light_wait is not None:
            result["light_wait_choice"] = light_wait.configuration()
            if self.append_light_wait_observation:
                result["light_wait_choice"].update(
                    enabled=False, append_light_wait_observation=True,
                    observation_padding_only=True, padding_columns=4,
                    ordinary_None="no_new_request_this_50ms",
                    wait_disabled=True, slot3_open=False, start="disabled", effect="none",
                )
        result["sprint_turn_guard"] = self.sprint_turn_guard.configuration()
        result["sprint_guarded_neutral_roll"] = dict(enabled=self.sprint_guarded_neutral_roll,
            semantics="None+Roll holds source reference if implicit W would violate sprint guard; no action relabel")
        if self.defense_mode:
            result["finite_defense_boundary"] = deepcopy(FINITE_DEFENSE_BOUNDARY)
            result["scenario"].update(natural_death_only=False, initial_distance_forced=True,
                precombat_target_distance_m=self.defense_start_distance,
                active_horizon_seconds=self.defense_seconds,
                horizon_semantics=("remote_drain_then_live_roll_settlement_then_continuous_quiet_tail; death_has_priority"
                                   if self.defense_live_settlement else
                                   "stop_new_requests_then_continuous_quiet_tail; death_has_priority"))
            result["D_execution"].update(directions=9 if self.mobility_mode else 1,
                sprint="keep_hold_release" if self.mobility_mode else "keep_only",
                tactics=(["none", "roll", "light"] if self.attacks_enabled else
                         ["none"] if self.control_profile == "movement_defense" else ["none", "roll"]))
            result["defense_reward"] = dict(asdict(self.ledger.reward_config), distance_bonus=0., roll_bonus=0.)
        if light_wait is not None and light_wait.enabled:
            result["D_execution"]["tactics"].append("wait_light")
            result["D_execution"]["wait_light"] = dict(sampled_tactic=3, physical_tactic=0,
                opened_only_when="actual_Light_mask_and_current_verified_Light_mapping",
                wait_masks=["light", "wait_light"], roll_and_movement_masks="unchanged")
        if self.frozen_model_bundle is not None:
            result["frozen_model_opponent"] = deepcopy(self.frozen_model_bundle)
        if getattr(self, 'alternate_frozen_bundle', None) is not None:
            result["training_only_opponent_pair"] = dict(alternate=deepcopy(self.alternate_frozen_bundle),
                versions=list(self.training_pair_versions), selection=(
                    'paired_training_only' if getattr(self,'paired_manifest',None) else 'alternating_complete_bouts'),
                evaluation='primary_only', observation_identity=False)
        result["terminal_coverage"] = dict(id=self.threat_coverage_id, evidence=LIGHT_EVIDENCE,
            sha256=LIGHT_EVIDENCE_SHA256, attack_ids=sorted(ATTACK_SCOPE_IDS - CRITICAL_IDS),
            added_mixed_scope_live_execution_certified=False,
            mixed_transition_ids=sorted(MIXED_TRANSITION_IDS),
            critical_attack_ids=sorted(CRITICAL_IDS), critical_receiver_ids=[70000],
            nonemitting_modifiers_may_persist=True, healing_is_not_reward=True,
            scope_evidence=SCOPE_EVIDENCE, scope_sha256=SCOPE_EVIDENCE_SHA256,
            terminal_death_scope_evidence=TERMINAL_DEATH_SCOPE_EVIDENCE,
            terminal_death_scope_sha256=TERMINAL_DEATH_SCOPE_EVIDENCE_SHA256,
            terminal_death_scope_version=TERMINAL_DEATH_SCOPE_VERSION,
            terminal_released_zero_walk_amendment=dict(version=TERMINAL_RELEASED_SCOPE_VERSION,
                evidence=TERMINAL_RELEASED_SCOPE_EVIDENCE, sha256=TERMINAL_RELEASED_SCOPE_SHA256,
                phase_reconstructed=False, death_completed=False, healing_is_reward=False),
            scope_version=SCOPE_VERSION, exact_finite_scope=True,
            crouch_medium_roll_lifecycle_amendment=dict(explicit_pairs=dict(CROUCH_MEDIUM_ROLL_INHERITANCE),
                evidence=CROUCH_MEDIUM_ROLL_SCOPE_EVIDENCE, sha256=CROUCH_MEDIUM_ROLL_SCOPE_SHA256,
                phase_reconstructed=False, action_confirmation_expanded=False),
            explicit_movement_ids=sorted(MOVEMENT_IDS), clock_scope_ids=sorted(CLOCK_SCOPE_IDS),
            explicit_recovery_ids=sorted(RECOVERY_IDS), final_joint_internal_and_public_idle=True,
            final_quiet_pose_ids=sorted(FINAL_QUIET_POSE_IDS),
            final_quiet_pose_version=FINAL_QUIET_POSE_VERSION, opening_requires_standing_idle=True,
            clock_hole_resolution_version=CLOCK_HOLE_RESOLUTION_VERSION,
            single_missing_clock_rows=1,
            bounded_nonattacking_public_clock_hiatus=dict(max_missing_rows=MAX_PUBLIC_CLOCK_HIATUS_ROWS,
                max_missing_span_s=MAX_PUBLIC_CLOCK_HIATUS_SPAN_S,
                public_ids=sorted(PUBLIC_HIATUS_SCOPE_IDS), phase_reconstructed=False,
                reviewed_predecessor_public_attack_requires_complete_HP=True,
                death_instance_completed=False),
            bounded_direct_melee_public_clock_hiatus=dict(max_missing_rows=MAX_DIRECT_MELEE_PUBLIC_HIATUS_ROWS,
                max_missing_span_s=MAX_DIRECT_MELEE_PUBLIC_HIATUS_SPAN_S,
                public_ids=sorted(ATTACK_SCOPE_IDS | PUBLIC_HIATUS_SCOPE_IDS),
                includes_reviewed_melee_movement_handover=True, requires_complete_HP_windows=True,
                rejects_external_gap=True, phase_reconstructed=False),
            bounded_public_jump_lifecycle_clock_hiatus=dict(
                max_missing_rows=MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_ROWS,
                max_missing_span_s=MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_SPAN_S,
                endpoint_internal_ids=sorted(JUMP_LIFECYCLE_INTERNAL_IDS),
                public_ids=sorted(JUMP_LIFECYCLE_PUBLIC_IDS),
                requires_complete_HP_windows=True, rejects_external_gap=True,
                phase_reconstructed=False, attack_completed=False),
            bounded_crouch_sprint_turn_clock_hiatus=dict(
                max_missing_rows=MAX_CROUCH_SPRINT_TURN_HIATUS_ROWS,
                max_endpoint_span_s=MAX_CROUCH_SPRINT_TURN_HIATUS_SPAN_S,
                endpoint_pair=list(CROUCH_SPRINT_TURN_ENDPOINT_PAIR),
                public_ids=sorted(CROUCH_SPRINT_TURN_PUBLIC_IDS), unit_speed_all_rows=True,
                requires_complete_HP_windows=True, rejects_external_gap=True,
                phase_reconstructed=False, attack_completed=False),
            max_control_gap_s=self.max_gap_s,
            unknown_or_projectile_scope="no proof; bounded external interruption",
            live_D_tail_verified=False)
        manager = getattr(self, "full_tactic_manager", None)
        if manager is not None:
            result["full_tactics"] = manager.public_configuration()
            result["D_execution"]["tactics"] = list(FULL_TACTICS)
            if getattr(manager, 'curriculum_tactic_scope', None) in ('spacing_defense_only_v1', 'spacing_movement_only_v1', 'spacing_light_combat_v1'):
                result['D_execution'].update(
                    tactics=['none'] + (['roll'] if manager.curriculum_tactic_scope != 'spacing_movement_only_v1' else [])
                        + (['light'] if manager.curriculum_tactic_scope == 'spacing_light_combat_v1' else [])
                        + ['heavy_release', 'skill_release', 'guard_release'],
                    curriculum_tactic_scope=manager.curriculum_tactic_scope,
                    release_scope='existing_held_or_queued_keys_only',
                    forced_direction_or_roll=False)
            result["terminal_coverage"].update(
                attack_ids=sorted(set(result["terminal_coverage"]["attack_ids"]) | set(manager.attack_ids)),
                critical_attack_ids=sorted(set(result["terminal_coverage"]["critical_attack_ids"]) | set(manager.riposte_attack_ids)),
                critical_receiver_ids=sorted(set(result["terminal_coverage"]["critical_receiver_ids"]) | set(manager.riposte_receiver_ids)),
                full_tactic_configuration=manager.config,
                unknown_or_projectile_scope="only bound Flame Spear lifetime drain; all other unknown emission scope interrupts")
        return result

    def start(self):
        from .game_semantics import verify_game_semantics
        from .local_game import LocalGame
        from .partner import Partner
        try:
            if hashlib.sha256((self.root / LIGHT_EVIDENCE).read_bytes()).hexdigest() != LIGHT_EVIDENCE_SHA256:
                raise ExternalInterruption("D_light_coverage_evidence_hash_mismatch")
            if self.observed_light_candidates:
                from .observed_light_candidates import EVIDENCE, EVIDENCE_SHA256
                if hashlib.sha256((self.root / EVIDENCE).read_bytes()).hexdigest() != EVIDENCE_SHA256:
                    raise ExternalInterruption("D_observed_light_candidate_evidence_hash_mismatch")
            if hashlib.sha256((self.root / SCOPE_EVIDENCE).read_bytes()).hexdigest() != SCOPE_EVIDENCE_SHA256:
                raise ExternalInterruption("D_lifecycle_scope_evidence_hash_mismatch")
            if self.full_tactic_manager is not None:
                # Static file hashing must finish before the first 50ms
                # baseline, never consume a live policy decision interval.
                self.full_tactic_manager.verify_evidence()
            self.game_semantics = verify_game_semantics(self.root)
            self._verify_scope_configuration()
            self._new_ledger()
            if self.paired_manifest:
                from .paired_rollout import digest
                if digest(asdict(self.ledger.reward_config)) != digest(self.paired_manifest['paired_reward']):
                    raise ValueError('paired reward differs from live configuration')
            self.start_live_journals()
            (self.output / "game_semantics.json").write_text(
                json.dumps(self.game_semantics, ensure_ascii=False, indent=2), encoding="utf-8")
            self.local = LocalGame(self.root, self.output / "learner", capture=self.capture,
                                   retap_gap_s=self.roll_retap_gap_s,
                                   full_tactics=self.full_tactics,
                                   resource_tactics=bool(self.full_tactics and self.full_tactic_manager.resource_tactics),
                                   control_period_s=self.control_period_s,max_gap_s=self.max_gap_s)
            if getattr(self, 'frozen_human_handoff', False):
                if self.opponent_styles != ('human335_v1',) or not self.local.sampler.human_handoff:
                    raise ExternalInterruption('D_frozen_human_handoff_scope_mismatch')
                self.local.sampler.track_human_dispatch = True
            self.partner = Partner(self.root, self.run_id, on_failure=self.local.stop)
            self.local.on_failure = self.partner.revoke_lease
            partner_options = dict(capture=self.capture, max_seconds=14400, reactive_opponents=True,
                                   human_controlled=self.opponent_styles == ("human335_v1",))
            if self.frozen_model_bundle is not None:
                partner_options["frozen_model_bundle"] = self.frozen_model_bundle
            if getattr(self, 'alternate_frozen_bundle', None) is not None:
                partner_options["alternate_frozen_bundle"] = self.alternate_frozen_bundle
            self.partner.start(**partner_options)
            self.local.start()
            self.roll_primitive.clear("D_devices_started")
            self.started = True
            startup_timeout = 65 if self.frozen_model_bundle is not None else 20
            if getattr(self, 'alternate_frozen_bundle', None) is not None:
                startup_timeout = 125
            self._wait(lambda: self.partner.latest is not None, startup_timeout)
            self.emit("devices_started", stage=self.stage)
        except BaseException:
            self.stop("D_startup_failed")
            self.close()
            raise

    def _prepare_opponent_opening_flame_spear(self):
        from .opening_flame_spear import validate_pair, buff_remaining, idle
        before = deepcopy(self.local.row)
        try:
            identities = validate_pair(before, now=time.perf_counter())
            # Handles are local to each game's process, not cross-machine IDs.
            # Bind the reversed character names, then anchor each node's own
            # handles throughout the opening. Only compare remote clocks there.
            local_names = [s.get("name") for s in before["slots"]]
            def peer_snapshot():
                def capture():
                    with self.partner.condition:
                        status = deepcopy(self.partner.latest or {})
                        received_at = self.partner.last_received_at
                    row = status.get("latest_observation") or {}
                    names = [s.get("name") for s in row.get("slots", [])]
                    age = time.perf_counter() - received_at if finite(received_at) else None
                    reasons = []
                    if status.get("phase") != "ready": reasons.append("phase_not_ready")
                    if status.get("round_id") != self.partner.round: reasons.append("round_mismatch")
                    if age is None or age < 0: reasons.append("receipt_clock_invalid")
                    elif age > 1.: reasons.append("receipt_stale")
                    if not finite(status.get("updated_monotonic")): reasons.append("peer_clock_invalid")
                    if (any(not isinstance(n, str) or not n.strip() for n in local_names)
                            or len(set(local_names)) != 2): reasons.append("local_names_invalid")
                    if names != list(reversed(local_names)): reasons.append("names_mismatch")
                    return status, row, names, age, reasons
                status, row, names, age, reasons = capture()
                # Preparation only: a single delayed status read can fall
                # between the 1s binding limit and the monitor's 1.5s timeout.
                # Wait for new data, never accept the stale snapshot or relax
                # identity/round checks. Global stop and lease checks remain
                # active inside _wait; this does not create combat samples.
                if reasons == ["receipt_stale"] and age <= 1.5:
                    self.emit("opening_peer_fresh_status_wait", receipt_age_s=age,
                              round=self.partner.round, trainable=False)
                    refreshed = [None]
                    def fresh_status():
                        refreshed[0] = capture()
                        return refreshed[0][4] != ["receipt_stale"]
                    try:
                        self._wait(fresh_status, .5)
                    except ExternalInterruption as exc:
                        if str(exc) != "paired_condition_timeout":
                            raise
                    status, row, names, age, reasons = refreshed[0] or capture()
                    if not reasons:
                        validate_pair(self.local.row, now=time.perf_counter(), identities=identities)
                if reasons:
                    self.emit("opening_peer_pair_binding_diagnostic", reasons=reasons,
                              phase=status.get("phase"), round=status.get("round_id"),
                              expected_round=self.partner.round, receipt_age_s=age,
                              local_names=local_names, peer_names=names,
                              peer_updated_monotonic=status.get("updated_monotonic"),
                              trainable=False)
                    raise ExternalInterruption("opening_peer_pair_binding_failed:" + ",".join(reasons))
                return status, row, names

            peer_status, peer_row, peer_names = peer_snapshot()
            # A peer can lose lock after its prepare completed, while the other
            # side is still positioning. Reuse one bounded maintenance relock
            # before the opening tap; never waive live pair/identity checks.
            peer_identities = validate_pair(peer_row, now=peer_status["updated_monotonic"],
                                            require_lock=False)
            if peer_row['slots'][0].get('lock_target_handle') != peer_identities[1]:
                self.emit('opening_peer_relock_started', source_sequence=peer_row.get('sequence'),
                          identities=list(peer_identities), trainable=False)
                relock_seq = self.partner.command('prepare', {'max_movement_s': 0})
                self._wait(lambda: self.partner.reached(relock_seq, {'ready'}), 12.)
                peer_status, peer_row, peer_names = peer_snapshot()
                validate_pair(peer_row, now=peer_status['updated_monotonic'], identities=peer_identities)
                validate_pair(self.local.row, now=time.perf_counter(), identities=identities)
                self.emit('opening_peer_relock_complete', command_seq=relock_seq,
                          source_sequence=peer_row.get('sequence'), trainable=False)
            else:
                validate_pair(peer_row, now=peer_status['updated_monotonic'], identities=peer_identities)
            seq = self.partner.command("opening_flame_spear", {"expected_identities": list(peer_identities)})
            self._wait(lambda: self.partner.reached(seq, {"ready"}), 10)
            with self.partner.condition:
                proof = deepcopy((self.partner.latest or {}).get("opening_flame_spear_proof"))
            if (not isinstance(proof, dict) or proof.get("command_seq") != seq
                    or proof.get("round_id") != self.partner.round
                    or tuple(proof.get("identities", ())) != peer_identities
                    or not all(proof.get(k) is True for k in
                        ("success", "effect_confirmed", "idle_confirmed", "hp_stable", "inputs_released"))):
                raise ExternalInterruption("opening_missing_peer_effect_proof")
            # The opening hit can leave the learner unlocked after the peer
            # has completed its one Skill tap. Restore the existing lock via
            # maintenance, without another tap, reset, heal, or combat sample.
            # Identity/freshness/death checks remain strict before and after.
            current = self.local.row
            validate_pair(current, now=time.perf_counter(), identities=identities, require_lock=False)
            if current['slots'][0].get('lock_target_handle') != identities[1]:
                self.emit('opening_learner_relock_started', source_sequence=current.get('sequence'),
                          identities=list(identities), trainable=False)
                self.local.start_maintenance('prepare')
                self._wait(self.local.maintenance_done, 12.)
                maintenance = self.local.finish_maintenance()
                validate_pair(self.local.row, now=time.perf_counter(), identities=identities)
                peer_status, peer_row, peer_names = peer_snapshot()
                validate_pair(peer_row, now=peer_status['updated_monotonic'], identities=peer_identities)
                self.emit('opening_learner_relock_complete', maintenance=maintenance,
                          source_sequence=self.local.row.get('sequence'), trainable=False)
            stable = [None, None]
            def ready():
                row = self.local.row
                validate_pair(row, now=time.perf_counter(), identities=identities)
                remaining = buff_remaining(row["slots"][1])
                hp = [s["hp"] for s in row["slots"]]
                micro = row.get("hp_micro") or {}
                if (remaining <= 0 or not idle(row) or micro.get("complete") is not True
                        or micro.get("events") != []):
                    stable[:] = [None, None]
                    return False
                if stable[0] != hp:
                    stable[:] = [hp, row["read_ended"]]
                    return False
                return row["read_ended"] - stable[1] >= .1
            self._wait(ready, 2.)
            row = self.local.row
            proof.update(learner_identities=list(identities), peer_character_names=peer_names,
                learner_pre_opening_hp=[s["hp"] for s in before["slots"]],
                learner_initial_hp=[s["hp"] for s in row["slots"]],
                learner_opening_damage=[max(0,a["hp"]-b["hp"]) for a,b in zip(before["slots"],row["slots"])],
                learner_completion_sequence=row["sequence"])
            self.emit("opponent_opening_flame_spear_prepared", proof=proof, trainable=False)
            return proof
        except BaseException:
            self.stop("opponent_opening_flame_spear_failed")
            raise

    def _prepare_post_opening_spacing(self):
        """Place a quiet, already buffed pair; never heal or issue a reset item."""
        from .opening_flame_spear import validate_pair, buff_remaining
        before = deepcopy(self.local.row)
        identities = validate_pair(before, now=time.perf_counter())
        hp = [s['hp'] for s in before['slots']]
        attempts = []
        for attempt in range(2):
            self.local.start_maintenance('prepare_spacing', target_distance=self.defense_start_distance)
            self._wait(self.local.maintenance_done, 12.)
            maintenance = self.local.finish_maintenance()
            self._settle_defense_positioning()
            after = self.local.row
            validate_pair(after, now=time.perf_counter(), identities=identities)
            actual = self._distance(after)
            safe_state = ([s['hp'] for s in after['slots']] == hp and _quiet(after['input'])
                          and buff_remaining(after['slots'][1]) > 0)
            error = abs(actual-self.defense_start_distance) if finite(actual) else float('inf')
            attempts.append(dict(attempt=attempt+1, actual_distance=actual,
                                 hp_unchanged=[s['hp'] for s in after['slots']] == hp,
                                 input_quiet=_quiet(after['input']),
                                 buff_remaining_s=buff_remaining(after['slots'][1])))
            if safe_state and error <= .25:
                break
            # Released walking can coast slightly beyond the placement band's
            # edge. Correct only a small, quiet precombat miss, once. Never
            # widen the exam tolerance or repair HP/identity/input failures.
            if attempt == 0 and safe_state and .25 < error <= .5:
                self.emit('post_opening_spacing_small_drift_correction', proof=attempts[-1], trainable=False)
                continue
            self.emit('post_opening_spacing_rejected', attempts=attempts, trainable=False)
            raise ExternalInterruption('post_opening_spacing_HP_input_distance_or_buff_mismatch')
        proof = dict(version='post_opening_spacing_v1', target_distance=self.defense_start_distance,
            before_distance=self._distance(before), actual_distance=actual, tolerance_m=.25,
            hp_before=hp, hp_after=[s['hp'] for s in after['slots']],
            buff_remaining_s=buff_remaining(after['slots'][1]),
            reset_or_heal_called=False, trainable=False, maintenance=maintenance, attempts=attempts)
        self.emit('post_opening_spacing_prepared', proof=proof)
        return proof

    @contextmanager
    def alternate_training_opponents(self, first_index):
        if self.training_opponent_index is not None or first_index not in (0, 1):
            raise ValueError('invalid alternating-opponent batch boundary')
        self.paired_bouts = []
        self.training_opponent_index = first_index
        try:
            yield
        finally:
            self.training_opponent_index = None

    def select_frozen_opponent(self, policy_version):
        if getattr(self, 'alternate_frozen_bundle', None) is None:
            return getattr(self, 'frozen_model_bundle', None)
        index = self.training_opponent_index
        slot = 0 if index is None else index % 2
        if index is not None and getattr(self,'paired_manifest',None):
            slot = 1
            if self.training_pair_versions[slot] != policy_version:
                raise ValueError("paired peer is not the current policy")
        bundle = (self.frozen_model_bundle, self.alternate_frozen_bundle)[slot]
        data = dict(run_id=self.run_id, episode=self.episode + 1, learner=policy_version,
                    mode='evaluation' if index is None else 'training',
                    opponent=self.training_pair_versions[slot], opponent_sha=bundle['manifest_sha256'])
        # Persist the requested pair before preparation. The peer independently verifies it on arm.
        from .training_desk import save
        save(self.output/'frozen_pair_status.json', data)
        self.emit('frozen_opponent_selected', **{k:v for k,v in data.items() if k != 'run_id'})
        return bundle

    def begin_next_episode(self, policy_version, *, seed=None):
        self._stop_pump()
        if not self.started or self.active:
            raise RuntimeError("begin outside paused ready boundary")
        if self.episode and self._final_receipt_id is None:
            raise ExternalInterruption("D_previous_round_missing_final_receipt")
        self.policy_version = policy_version
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        round_bundle = self.select_frozen_opponent(policy_version)
        if self.need_reset:
            self._reset()
        self._prepare(position=self.defense_mode)
        if self.defense_mode:
            self._settle_defense_positioning()
        opening_proof = self._prepare_opponent_opening_flame_spear() if getattr(self,"opponent_opening_flame_spear",False) else None
        if opening_proof is not None and getattr(self, 'post_opening_spacing', False):
            opening_proof['post_opening_spacing'] = self._prepare_post_opening_spacing()
        self.episode += 1
        self.episode_id = f"{self.run_id}:{self.stage}:{self.episode}"
        self.step_count = 0
        self.sample = self.last_tactic = self.last_action_at = None
        self._clear_round_state()
        self.roll_primitive.clear("fresh_D_round")
        self.opponent_style = self.opponent_styles[int(self.rng.integers(len(self.opponent_styles)))]
        before = deepcopy(self.local.row)
        opponent_args = dict(style=self.opponent_style,
            seed=int(self.rng.integers(0, 2**31 - 1)),
            duration_s=self.max_round_seconds + self.max_tail_s + 5, tail_s=1.5,
            allow_partial_hp=True, require_terminal_receipt=True, trial_id=self.episode_id)
        if self.defense_mode:
            opponent_args["allow_time_limit"] = True
        if self.opponent_style in {"frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1"}:
            bundle = round_bundle
            opponent_args.update(model_manifest_sha256=bundle["manifest_sha256"],
                equipment_sha256=bundle["equipment_sha256"], configuration_id=bundle["configuration_id"],
                deterministic=bundle["deterministic"])
        if self.start_protocol == "armed_commit_v2":
            row = self._arm_for_baseline(opponent_args)
        else:
            seq = self.partner.command("opponent", opponent_args, next_round=True)
            self._wait(lambda: self.partner.reached(seq, {"opponent"}), 5)
            self.local.resume()
            row = self._tick()
        if [s["hp"] for s in before["slots"]] != [s["hp"] for s in row["slots"]]:
            self.stop("HP_changed_before_D_baseline")
            raise ExternalInterruption("HP_changed_before_D_baseline")
        if opening_proof is not None:
            from .opening_flame_spear import buff_remaining
            try:
                remaining = buff_remaining(row["slots"][1])
                if remaining <= 0:
                    raise ExternalInterruption("opening_buff_expired_before_baseline")
                opening_proof["baseline_buff_remaining_s"] = remaining
                opening_proof["baseline_initial_hp"] = [s["hp"] for s in row["slots"]]
                if getattr(self, 'post_opening_spacing', False):
                    actual = self._distance(row)
                    if not finite(actual) or abs(actual-self.defense_start_distance) > .25:
                        raise ExternalInterruption('post_opening_distance_changed_before_baseline')
                    opening_proof['post_opening_spacing']['baseline_distance'] = actual
            except BaseException:
                self.stop("opening_buff_unconfirmed_at_baseline")
                raise
        self.observer.reset("fresh_D_round")
        self.first_at = row["read_ended"]
        self.deadline = self.first_at + self.max_round_seconds
        self.ledger.begin_episode(self._combat_frame(row), policy_version=policy_version)
        self._observe_coverage(row)
        self.current = self._frame(row)
        self.active = True
        self.episode_stats = dict(episode_id=self.episode_id, stage=self.stage, policy_version=policy_version,
            start_protocol=self.start_protocol,
            opponent_style=self.opponent_style, started_at=self.first_at, damage_dealt=0., damage_taken=0.,
            roll_requests=0, light_requests=0, steps=0, controllable_steps=0, drain_steps=0,
            post_horizon_defense_steps=0,
            controllable_tactic_decisions=0, cancelled_sampled_actions=0,
            light_wait_starts=0, light_wait_completions=0, light_wait_clears=0, light_wait_requests=0,
            distance_initial=self._distance(row), initial_hp=[s["hp"] for s in row["slots"]])
        if opening_proof is not None:
            self.episode_stats["opponent_opening_flame_spear"] = opening_proof
            self.episode_stats["opening_damage"] = opening_proof["learner_opening_damage"]
            self.episode_stats["own_initial_hp"] = row["slots"][0]["hp"]
            self.episode_stats["enemy_initial_hp"] = row["slots"][1]["hp"]
        self.episode_stats.update(control_profile=getattr(self, "control_profile", "standard"),
            distance_sum=0., distance_samples=0, distance_over_3_steps=0,
            move_requests=0, sprint_hold_requests=0, sprint_release_requests=0,
            turn_stumble_onsets=0, turn_stumble_cost_total=0., roll_request_cost_total=0.,
            guard_break_onsets=0, guard_break_cost_total=0., guard_break_equivalent_hp_total=0.,
            rolling_roll_request_cost_total=0., rolling_roll_request_cost_requests=0,
            rolling_roll_request_cost_reasons={},
            frame_wait_cost_total=0., frame_wait_cost_requests=0, frame_wait_cost_reasons={})
        if self.opponent_style in {"frozen_model", "frame_coverage_v1", "passive_retreat4_v1", "mirror_breakaway_v1"}:
            self.episode_stats["opponent_model_manifest_sha256"] = round_bundle["manifest_sha256"]
            self.episode_stats["opponent_equipment_sha256"] = round_bundle["equipment_sha256"]
            if getattr(self, 'alternate_frozen_bundle', None) is not None and self.training_opponent_index is not None:
                self.training_opponent_index += 1
            if getattr(self, 'alternate_frozen_bundle', None) is not None:
                self.episode_stats['opponent_arm_verified_sha'] = self._start_barrier['peer_arm_proof']['frozen_model_identity']['manifest_sha256']
        if self.start_protocol == "armed_commit_v2":
            self._dispatch_start_commit(row)
        self.emit("episode_started", **self.episode_stats)
        return self.current

    def _settle_defense_positioning(self):
        # The maintenance move may have just released W. Observe its actual
        # exit before arming; never add a fixed sleep or put placement in reward.
        began = time.perf_counter()
        anchor = self._start_identity(self.local.row)
        consecutive_idle = 0
        while True:
            row = self._tick(strict=True)
            micro = row.get("hp_micro") or {}
            if (not _quiet(row.get("input")) or self._start_identity(row) != anchor
                    or micro.get("complete") is not True or micro.get("events") != []
                    or any(s.get("valid") is not True or s.get("hp", 0) <= 0 for s in row["slots"])):
                raise ExternalInterruption("defense_placement_settling_state_changed")
            ids = [s.get(k) for s in row["slots"] for k in ("animation_a", "animation_b", "animation_internal_id")]
            consecutive_idle = consecutive_idle + 1 if all(identity in STANDING_IDLE_IDS for identity in ids) else 0
            if consecutive_idle >= 2:
                self.emit("defense_placement_idle_observed", seconds=time.perf_counter()-began,
                          sequence=row["sequence"], HP_unchanged=True, consecutive_idle_rows=consecutive_idle)
                return
            if any(identity not in MOVEMENT_IDS | STANDING_IDLE_IDS | {None} for identity in ids):
                raise ExternalInterruption("defense_placement_unexpected_animation")
            if time.perf_counter()-began >= 3.:
                raise ExternalInterruption("defense_placement_idle_timeout")

    @staticmethod
    def _start_identity(row):
        return [(s.get("local_id"), s.get("hp"), s.get("max_hp")) for s in row.get("slots", [])]

    def _assert_armed_row(self, row, *, anchor=None, now=None, allow_unknown_clock=False,
                          allow_known_movement_wait=False, peer_frame=False):
        now = time.perf_counter() if now is None else now
        if (not isinstance(row, dict) or not finite(row.get("read_ended"))
                or not 0 <= now-row["read_ended"] <= .075 or row.get("external_gap")
                or not _quiet(row.get("input")) or len(row.get("slots", [])) != 2):
            raise ExternalInterruption("D_arm_requires_fresh_disabled_observation")
        missing_clock = False
        waiting_known_movement = False
        for slot in row["slots"]:
            clock = _clock(slot, row["read_ended"])
            if (slot.get("valid") is not True or slot.get("local_id") is None
                    or not finite(slot.get("sample_ended")) or not 0 <= row["read_ended"]-slot["sample_ended"] <= .075
                    or not finite(slot.get("hp")) or not finite(slot.get("max_hp"))
                    or not 0 < slot["hp"] <= slot["max_hp"]):
                raise ExternalInterruption("D_arm_requires_known_idle_living_pair")
            public_ids = (slot.get("animation_a"), slot.get("animation_b"))
            if allow_known_movement_wait:
                known_ids = MOVEMENT_IDS | STANDING_IDLE_IDS
                public_idle = all(identity in STANDING_IDLE_IDS for identity in public_ids)
                old_idle_clock_wait = (allow_unknown_clock and public_idle
                    and slot.get("animation_clock_observed") is False
                    and slot.get("animation_internal_id") is None)
                if (any(identity not in known_ids for identity in public_ids)
                        or slot.get("animation_internal_id") not in known_ids and not old_idle_clock_wait):
                    raise ExternalInterruption("D_arm_requires_known_idle_living_pair")
                waiting_known_movement = (waiting_known_movement
                    or any(identity in MOVEMENT_IDS for identity in public_ids)
                    or slot.get("animation_internal_id") in MOVEMENT_IDS)
            elif any(identity not in STANDING_IDLE_IDS for identity in public_ids):
                raise ExternalInterruption("D_arm_requires_known_idle_living_pair")
            if clock is None:
                if (allow_unknown_clock and slot.get("animation_clock_observed") is False
                        and slot.get("animation_internal_id") in STANDING_IDLE_IDS | {None}):
                    missing_clock = True
                else:
                    raise ExternalInterruption("D_arm_requires_known_idle_living_pair")
            elif clock[0] not in STANDING_IDLE_IDS:
                if allow_known_movement_wait and clock[0] in MOVEMENT_IDS:
                    waiting_known_movement = True
                else:
                    raise ExternalInterruption("D_arm_requires_known_idle_living_pair")
        micro = row.get("hp_micro") or {}
        if micro.get("complete") is not True or micro.get("events") != []:
            raise ExternalInterruption("D_arm_HP_micro_unknown_or_changed")
        if anchor is not None and self._start_identity(row) != anchor:
            raise ExternalInterruption("D_arm_identity_or_HP_changed")
        # Maintenance-only. A placement beyond the rail is not a valid spawn.
        # Never change action masks or a policy observation during a bout.
        bounds = getattr(self, 'duel_start_bounds', None)
        if peer_frame and bounds:
            bounds = getattr(self, 'duel_peer_bounds', None) or bounds
        if bounds and not missing_clock and not waiting_known_movement:
            if not all(_duel_inside(slot, bounds) for slot in row['slots']):
                raise ExternalInterruption("D_arm_outside_configured_arena")
            marker = '_duel_peer_bounds_recorded' if peer_frame else '_duel_bounds_recorded'
            if not getattr(self, marker, False):
                self.emit('duel_peer_arena_start_verified' if peer_frame else 'duel_arena_start_verified',
                          bounds=list(bounds), sequence=row.get('sequence'))
                setattr(self, marker, True)
        return not missing_clock and not waiting_known_movement

    def _arm_for_baseline(self, args):
        try:
            if not _quiet(self.local.runtime.snapshot()):
                raise ExternalInterruption("D_arm_local_runtime_not_disabled")
            released = self.local.quiesce_inputs("D_arm_before_baseline")
            if (released.get("inputs_quiet") is not True or released.get("os_keys") != []
                    or released.get("maintenance_inputs_permitted") is not False
                    or released.get("maintenance_held") not in ({}, [])):
                raise ExternalInterruption("D_arm_local_OS_or_maintenance_not_quiet")
            # Anchor before acquiring the first prospective baseline so an HP
            # or identity change on that edge cannot establish a new baseline.
            anchor = self._start_identity(self.local.row)
            first = self._tick(strict=True)
            idle_deadline = time.perf_counter()+5.
            while not self._assert_armed_row(first, anchor=anchor, allow_unknown_clock=True,
                                             allow_known_movement_wait=True):
                identities = [slot.get(key) for slot in first["slots"]
                              for key in ("animation_a", "animation_b", "animation_internal_id")]
                waiting_movement = any(identity in MOVEMENT_IDS for identity in identities)
                self.emit("waiting_prearm_idle" if waiting_movement else "waiting_clock_valid",
                          where="before_arm", observation_sequence=first["sequence"],
                          observation_at=first["read_ended"], trainable=False,
                          state="waiting_known_movement_exit" if waiting_movement else "waiting_clock_valid")
                if time.perf_counter() >= idle_deadline:
                    raise ExternalInterruption("D_arm_prearm_idle_timeout" if waiting_movement
                                               else "D_arm_fresh_clock_timeout")
                first = self._tick(strict=True)
            token = uuid.uuid4().hex
            arm_args = dict(args, start_protocol="armed_commit_v2", start_token=token)
            self._start_barrier = dict(protocol="armed_commit_v2", start_token=token,
                trial_id=self.episode_id, arm_dispatch_requested_at=time.perf_counter(),
                first_disabled_sequence=first["sequence"], first_disabled_at=first["read_ended"],
                local_release_proof=released,
                first_submit_at=None, commit_file_completion_observed_at=None)
            self.emit("start_arm_dispatch", start_barrier=deepcopy(self._start_barrier))
            barrier, cancellation = self._start_barrier, self._start_cancelled
            def cancelled():
                return (cancellation.is_set() or self.closed or self._start_barrier is not barrier
                        or bool(self.local.runtime.snapshot().get("fault_reason")))
            self._arm_future = self.partner.command_async("arm", arm_args, next_round=True, cancelled=cancelled)
            seq = None
            deadline = barrier["arm_dispatch_requested_at"]+5.
            while True:
                self.partner.check()
                row = self._tick(strict=True)
                local_ready = self._assert_armed_row(row, anchor=anchor, allow_unknown_clock=True,
                                                   allow_known_movement_wait=True)
                if not local_ready:
                    moving = any(s.get(k) in MOVEMENT_IDS for s in row["slots"]
                                 for k in ("animation_a", "animation_b", "animation_internal_id"))
                    self.emit("waiting_armed_idle" if moving else "waiting_clock_valid",
                              where="armed_local", observation_sequence=row["sequence"],
                              observation_at=row["read_ended"], trainable=False)
                if seq is None and self._arm_future.done():
                    seq = self._arm_future.result()
                    barrier.update(arm_seq=seq, arm_file_completion_observed_at=time.perf_counter())
                snapshot = self._peer_snapshot()
                if seq is not None and snapshot is not None:
                    received, status = snapshot
                    peer_barrier = status.get("start_barrier") or {}
                    if (self._same_round(status) and status.get("last_processed_seq", -1) >= seq
                            and status.get("phase") == "armed"):
                        if (peer_barrier.get("protocol") != "armed_commit_v2" or peer_barrier.get("state") != "armed"
                                or peer_barrier.get("start_token") != token or peer_barrier.get("arm_seq") != seq
                                or peer_barrier.get("trial_id") != self.episode_id
                                or not _quiet(status.get("runtime")) or status.get("os_keys") != []
                                or status.get("maintenance_disabled") is not True
                                or not 0 <= time.perf_counter()-received <= .3):
                            raise ExternalInterruption("D_peer_arm_identity_or_quiet_proof_invalid")
                        expected = {key:args.get(key) for key in
                            ("style", "model_manifest_sha256", "equipment_sha256", "configuration_id")}
                        if peer_barrier.get("opponent_identity") != expected:
                            raise ExternalInterruption("D_peer_armed_opponent_identity_mismatch")
                        # Compare peer timestamps only to other peer timestamps.
                        peer_row = status.get("latest_observation")
                        peer_ready = self._assert_armed_row(peer_row, now=status.get("updated_monotonic", float("nan")),
                                                            allow_unknown_clock=True, allow_known_movement_wait=True,
                                                            peer_frame=True)
                        peer_identity = [dict(identity=s[0], hp=s[1], max_hp=s[2])
                                         for s in self._start_identity(peer_row)]
                        if peer_identity != peer_barrier.get("baseline_identity"):
                            raise ExternalInterruption("D_peer_armed_baseline_changed")
                        if not peer_ready:
                            moving = any(s.get(k) in MOVEMENT_IDS for s in peer_row["slots"]
                                         for k in ("animation_a", "animation_b", "animation_internal_id"))
                            self.emit("waiting_armed_idle" if moving else "waiting_clock_valid",
                                      where="armed_peer", peer_received_at=received,
                                      peer_observation_sequence=peer_row["sequence"], trainable=False)
                        if local_ready and peer_ready:
                            if getattr(self, 'alternate_frozen_bundle', None) is not None:
                                identity = status.get('frozen_model_identity') or {}
                                if (identity.get('manifest_sha256') != args['model_manifest_sha256']
                                        or identity.get('equipment_sha256') != args['equipment_sha256']
                                        or identity.get('configuration_id') != args['configuration_id']):
                                    raise ExternalInterruption('D_armed_frozen_opponent_identity_mismatch')
                            self._start_barrier.update(arm_ack_received_at=received,
                                arm_ack_observed_at=time.perf_counter(), peer_arm_proof=deepcopy(status))
                            return row
                if time.perf_counter() >= deadline:
                    raise ExternalInterruption("D_peer_arm_ack_timeout")
        except BaseException:
            self.stop("D_armed_start_interrupted")
            raise

    def _dispatch_start_commit(self, row):
        try:
            barrier = self._start_barrier
            cancellation = self._start_cancelled
            round_id = self.partner.round
            def cancelled():
                return (cancellation.is_set() or not self.active or self.closed
                        or self._start_barrier is not barrier or self.partner.round != round_id
                        or bool(self.local.runtime.snapshot().get("fault_reason")))
            if cancelled():
                raise ExternalInterruption("D_commit_cancelled_before_dispatch")
            if not _quiet(self.local.runtime.snapshot()):
                raise ExternalInterruption("D_commit_local_runtime_not_disabled")
            self._assert_armed_row(row)
            barrier.update(baseline_sequence=row["sequence"], baseline_at=row["read_ended"],
                           baseline_established_at=time.perf_counter())
            args = dict(start_protocol="armed_commit_v2", start_token=barrier["start_token"],
                        arm_seq=barrier["arm_seq"], trial_id=self.episode_id)
            barrier["commit_dispatch_requested_at"] = time.perf_counter()
            self._commit_future = self.partner.command_async("commit", args, cancelled=cancelled)
            # Remain disabled until the file write completes; keep recording
            # real None transitions instead of blocking on the RPC/status.
            self._commit_cancelled = cancelled
            barrier["local_resumed_at"] = None
            self.emit("start_commit_dispatched", start_barrier=deepcopy(barrier),
                      clocks="per_machine_only; no simultaneity guarantee")
            self._poll_start_commit()
        except BaseException:
            self.stop("D_commit_dispatch_interrupted")
            raise

    def _poll_start_commit(self):
        if self._commit_future is None or self._commit_acknowledged:
            return
        barrier = self._start_barrier
        if self._commit_future.done() and self._commit_seq is None:
            self._commit_seq = self._commit_future.result()
            barrier.update(commit_seq=self._commit_seq,
                           commit_file_completion_observed_at=time.perf_counter())
            if self._commit_cancelled():
                raise ExternalInterruption("D_commit_cancelled_before_local_resume")
            if not self._tail_active and self._learner_recovery is None:
                self.local.resume()
                barrier["local_resumed_at"] = time.perf_counter()
                self.emit("start_local_resumed_after_commit_file", start_barrier=deepcopy(barrier),
                          peer_execution_ack_waited=False)
        snapshot = self._peer_snapshot()
        if self._commit_seq is not None and snapshot is not None:
            received, status = snapshot
            peer = status.get("start_barrier") or {}
            if self._same_round(status) and status.get("last_processed_seq", -1) >= self._commit_seq:
                if (peer.get("state") != "committed" or peer.get("commit_seq") != self._commit_seq
                        or peer.get("start_token") != barrier["start_token"]
                        or peer.get("arm_seq") != barrier["arm_seq"]
                        or peer.get("trial_id") != self.episode_id):
                    raise ExternalInterruption("D_commit_execution_identity_mismatch")
                self._commit_acknowledged = True
                barrier.update(commit_ack_received_at=received, peer_commit_proof=deepcopy(status))
                self.emit("start_commit_acknowledged", start_barrier=deepcopy(barrier))
                if self._tail_active and self._drain_future is None:
                    self._drain_future = self.partner.command_async("drain", self._drain_args())
                return
        if time.perf_counter()-barrier["commit_dispatch_requested_at"] >= 2.:
            raise ExternalInterruption("D_commit_ack_timeout")

    def _combat_frame(self, row):
        return CombatFrame.from_sample(row, episode_id=self.episode_id, mode="combat",
            sample_id=f'{self.episode_id}:{row["sequence"]}',
            observation_ref=f'learner/samples.jsonl:sequence={row["sequence"]}')

    def _observe_guard_reset_execution(self,row,manager):
        """Deliver all actual receipts already observable by this policy row."""
        runtime=self.local.runtime
        runtime.observe_guard_reset_source(row,consume_result=False,
            control_available=bool(row['input'].get('enabled')) and self._learner_recovery is None)
        for receipt in runtime.drain_guard_reset_results(observed_at=row['read_ended']):
            self.emit('guard_reset_execution_observation',record=receipt,
                      source_sequence=row['sequence'])
            option=getattr(manager,'guard_reset_option',None)
            # Capture the owner before receipt() retires it. Sub-frame Guard
            # evidence is scoped to the original test or a directional owner.
            directional=bool(getattr(option,'direction_policy',None) is not None
                             and option.active and 'guard_direction' in option.active
                             and runtime._guard_reset_execution.allow_directional)
            finite_reset=(option.active if (getattr(self,'policy_version',None)==2227 or directional)
                          and option is not None and not row.get('external_gap')
                          and row['input'].get('enabled') and self._learner_recovery is None else None)
            if option is not None:
                option.receipt(receipt)
            guard_event=manager.tracker.confirm_guard_execution(receipt,row['read_ended'],
                actor_id=row['slots'][0].get('local_id'),finite_reset=finite_reset)
            if guard_event is not None:self.emit('full_tactic_confirmation',record=guard_event)
            tracker=getattr(self,'tactic_confirmation',None)
            transaction=tracker.snapshot().get('transaction') if tracker is not None else None
            if (receipt.get('status')=='cancelled' and receipt.get('light_pressed') is False
                    and transaction and transaction.get('action_id')==receipt.get('request_id')):
                self._record_tactic_confirmation_events((tracker.clear(reason='selected_reset_Light_cancelled_before_press'),))
            old_guard=manager.tracker.snapshot().get('transaction')
            if (receipt.get('new_light') is not None and receipt.get('guard_observed') is False
                    and old_guard and old_guard.get('action_id')==(receipt.get('source') or {}).get('guard_request_id')):
                event=manager.tracker.clear('Guard_receipt_unobserved_before_actual_new_Light')
                event.update(does_not_claim_guard_animation=True,execution_receipt=receipt)
                self.emit('full_tactic_confirmation',record=event)

    def _approved_observation_restart(self, row, observed):
        """An isolated late read already accepted by the frozen human ledger.

        Keep the observer's history reset. Only the fresh endpoint is usable.
        A raw sampler marker alone cannot override a control interruption.
        """
        mark = row.get("frozen_human_jitter")
        if (not getattr(self, "frozen_human_handoff", False)
                or not observed.valid or observed.history_reset_reason != "observation_gap"
                or not isinstance(mark, dict) or row.get("external_gap")
                or row.get("mode") != "combat" or not self.ledger.transitions
                or not self.ledger.frozen_human_handoff or self.ledger.closed):
            return False
        edge = self.ledger.transitions[-1]
        return (edge.frozen_human_jitter == mark and mark.get("trainable") is False
                and not edge.trainable and not edge.interruption_reason and edge.reward is not None
                and edge.after is self.ledger.current and edge.after.valid
                and edge.after.sample_id == f'{self.episode_id}:{row["sequence"]}'
                and edge.after.sampled_at == observed.timestamp == row["read_ended"])

    def _frame(self, row):
        frame_build_started = time.perf_counter()
        manager = getattr(self, "full_tactic_manager", None)
        if manager is not None and getattr(manager, 'hurt_interrupt_release_version', None):
            row = manager.prepare_hurt_interrupt(row,
                control_available=bool(row['input'].get('enabled')) and self._learner_recovery is None
                    and (not self._tail_active or self._can_control_in_tail()))
        row = self._observe_guarded_roll_completion(row)
        if manager is not None and manager.config.get('sampled_guard_reset_version'):
            self._observe_guard_reset_execution(row,manager)
        self._observe_roll_attack_animation_gate(row)
        if self.roll_timing_gate:
            from .roll_timing_gate import evaluate_roll_timing
            self._roll_timing_proof = evaluate_roll_timing(
                self.frames, row, row["read_ended"], self.roll_timing_config)
            self._roll_timing_proof["sample_id"] = f'{self.episode_id}:{row["sequence"]}'
            self._remote_bullet_proof = self.remote_bullet_gate.observe(
                self.frames, row, row["read_ended"], timing_proof=self._roll_timing_proof)
            self._remote_bullet_proof["sample_id"] = self._roll_timing_proof["sample_id"]
            self._roll_timing_proof["remote_bullet_exception"] = deepcopy(self._remote_bullet_proof)
        state = row["input"]
        pending = {"roll" if k == "space" else k for k in state.get("pending", {})}
        tracker = getattr(self, "tactic_confirmation", None)
        if tracker is not None:
            from .action_window_gate import evaluate_action_windows
            own = row["slots"][0]
            stamina, maximum = own.get("stamina_raw"), own.get("max_stamina")
            stamp, errors = own.get("sample_ended"), own.get("read_errors") or {}
            reliable_stamina = (own.get("valid") is True and finite(stamp)
                and 0 <= row["read_ended"] - stamp <= .075
                and finite(stamina) and finite(maximum) and maximum > 0
                and -maximum <= stamina <= maximum
                and not any(key in errors for key in ("stamina", "stamina_raw", "max_stamina")))
            self._light_exhaustion_proof = dict(sample_id=f'{self.episode_id}:{row["sequence"]}',
                stamina_raw=stamina if finite(stamina) else None, reliable=bool(reliable_stamina),
                blocked=bool(reliable_stamina and stamina <= 0), unknown_is_not_zero=True)
            self._action_window_proof = evaluate_action_windows(self.frames, row["slots"][0],
                row["read_ended"], request_lead_s=self.action_window_lead_s,
                light_request_lead_s=self.light_action_window_lead_s)
            self._action_window_proof["sample_id"] = f'{self.episode_id}:{row["sequence"]}'
            self._record_tactic_confirmation_events(tracker.observe(row["slots"][0], row["read_ended"],
                control_available=bool(state.get("enabled")) and self._learner_recovery is None
                    and (not self._tail_active or self._can_control_in_tail())))
            if tracker.pending_tactic is not None:
                pending.add("roll" if tracker.pending_tactic == 1 else "light")
        primitive = self.roll_primitive.snapshot()
        if (primitive["started_at"] is not None
                and primitive["started_at"] <= row["read_ended"] < primitive["deadline"]):
            pending.add("roll")
        if self._roll_input_commitment is not None and ("roll" not in pending or not state.get("enabled")):
            self.emit("roll_input_direction_released", commitment=self._roll_input_commitment,
                      observed_at=row["read_ended"], reason="pulse_and_confirmation_resolved_or_control_unavailable")
            self._roll_input_commitment = None
        control = ControlObservation(
            held_keys=frozenset({"light": "mouse_left", "heavy": "shift"}.get(k, k) for k in state.get("held", [])),
            held_keys_observed=state.get('held_observed', True),
            pending=frozenset(pending),
            pending_observed=True, control_available=bool(state.get("enabled")) and self._learner_recovery is None and (
                not self._tail_active or self._can_control_in_tail()),
            maintenance_active=self._learner_recovery is not None, last_tactic=self.last_tactic,
            last_action_age_s=None if self.last_action_at is None else row["read_ended"] - self.last_action_at)
        manager = getattr(self, "full_tactic_manager", None)
        if manager is not None:
            manager.observe(row, control_available=control.control_available)
        resolution = resolve_candidates(row["slots"][0], now=row["read_ended"], control=control,
            configuration_matches_evidence=True, roll_execution="forward_pulse")
        buffer=getattr(self,'backroll_light',None)
        if buffer is not None:
            buffer.observe(row,control,self.episode_id,self._action_window_proof['light'])
            tracker.buffered_source=buffer.proof
            if buffer.proof:
                resolution.bindings['light']=buffer.binding()
                resolution.diagnostics['candidates']['light']=dict(buffer.proof,mapping_valid=True)
                self._action_window_proof['buffered_light']=buffer.proof
        if self.observed_light_candidates and not resolution.bindings["light"].verified:
            from .observed_light_candidates import resolve_observed_light_candidate
            extension = resolve_observed_light_candidate(row["slots"][0], now=row["read_ended"],
                control=control, configuration_matches_evidence=True)
            # Observation identity only: no mask, future sampled action, timer or reward change.
            resolution.diagnostics["observed_light_extension"] = extension.diagnostics
            if extension.binding.verified:
                resolution.bindings["light"] = extension.binding
                resolution.diagnostics["candidates"]["light"] = extension.diagnostics
        if manager is not None and not resolution.bindings["light"].verified:
            extension = manager.observed_light_candidate(row["slots"][0], now=row["read_ended"], control=control)
            if extension is not None:
                resolution.bindings["light"] = extension.binding
                resolution.diagnostics["candidates"]["light"] = extension.diagnostics
        self.candidate_diagnostics = resolution.diagnostics
        self._action_candidate_bindings = resolution.bindings
        observation_bindings = resolution.bindings
        chain_supports = getattr(manager, 'chain_observation_supports', ())
        if chain_supports:
            from .observed_light_candidates import chain_observation_bindings
            observation_bindings = chain_observation_bindings(resolution.bindings, row, control, chain_supports)
            if observation_bindings is not resolution.bindings:
                self.candidate_diagnostics = {**resolution.diagnostics,
                    'chain_observation_only_animation': observation_bindings['light'].animation_id}
        observed = self.observer.build(row["slots"], now=row["read_ended"], control=control,
                                       candidates=observation_bindings)
        if observed.external_interrupt and self._approved_observation_restart(row, observed):
            self.emit("frozen_human_observation_restart", sequence=row["sequence"],
                      history_reset=True, trainable=False)
        elif not observed.valid or observed.external_interrupt:
            quality = dict(valid=observed.valid, external_interrupt=observed.external_interrupt,
                history_reset_reason=observed.history_reset_reason, sequence=row.get('sequence'),
                read_ended=row['read_ended'],
                slot_sample_ended=[slot.get('sample_ended') for slot in row['slots']],
                actors=[{k:v for k,v in actor.items() if k!='frame_data'}
                        for actor in observed.diagnostics.get('actors',[])])
            raise ExternalInterruption("invalid_D_policy_observation:" + str(quality))
        age = 0. if self.ledger.first_death_at is None else row["read_ended"] - self.ledger.first_death_at
        # This existing schema feature means policy control has been stopped,
        # rather than merely that the finite horizon was reached.  The opt-in
        # alive settlement keeps control available until its final release.
        extra = [*self.ledger.dead_latched,
                 self._tail_active and not self._can_control_in_tail(),
                 min(1., max(0., age / 20.))]
        self.cadence.observe_input(row["read_ended"], state,
            control_available=control.control_available and self.mobility_mode,
            confirmed_at=time.perf_counter())
        self.far_forward_gate.observe(row, sample_id=f'{self.episode_id}:{row["sequence"]}',
            control_available=control.control_available and self.mobility_mode)
        self._observe_direction_cadence_override(row, control_available=control.control_available)
        extra += self.cadence.features(row["read_ended"],
            control_available=control.control_available and self.mobility_mode)
        light_wait = getattr(self, "light_wait", None)
        if light_wait is not None and light_wait.enabled:
            wait_control = control.control_available and self.control_profile == "mobile_defense_light"
            light_mapping_verified = self._light_wait_mapping_verified()
            events = light_wait.observe(row["read_ended"], control_available=wait_control,
                light_pending="light" in pending,
                choice_available=(wait_control and "light" not in pending and light_mapping_verified
                                  if light_wait.explicit else wait_control and "light" not in pending))
            self._record_light_wait_events(events,
                source_sample_id=f'{self.episode_id}:{row["sequence"]}')
            extra += light_wait.features(row["read_ended"], control_available=wait_control)
        elif getattr(self, "append_light_wait_observation", False):
            # Checkpoint-only observation compatibility.  This deliberately
            # does not observe/consume a timer, change masks, or open slot 3.
            if self.movement_feedback is None:
                extra += [0., 0., 0., 0.]
            else:
                extra += self.movement_feedback.observe(row, control_available=control.control_available,
                    reset_reason=observed.history_reset_reason)
        vector = np.asarray([*observed.policy_vector(), *extra], dtype=np.float32)
        if getattr(self, "sprint_attack_direction_gate", False):
            from .sprint_attack_gate import capture_sprint_attack_gate
            self._sprint_attack_proof = capture_sprint_attack_gate(row, now=row["read_ended"],
                held_keys=state.get("held"))
            self._sprint_attack_proof["sample_id"] = f'{self.episode_id}:{row["sequence"]}'
        encoder = getattr(self, "animation_category_encoder", None)
        if encoder is not None:
            candidate_evidence = observed.diagnostics["candidates"]
            tail = encoder.encode(row["slots"], now=row["read_ended"],
                reset_reason=observed.history_reset_reason,
                candidate_ids={name: binding.animation_id for name, binding in observation_bindings.items()},
                candidate_valid={name: data["mapping_valid"] for name, data in candidate_evidence.items()},
                self_running_attack_direction_guard=bool((self._sprint_attack_proof or {}).get("observedrunning")))
            vector = np.concatenate((vector, tail))
        if manager is not None:
            vector = manager.append(vector, row)
        self._punish_light_source = None
        self._punish_light_opportunity = False
        self._punish_light_exploration_strength = 0.
        self._post_hit_movement_exploration = False
        self._running_heavy_hit_reset_exploration = False
        if manager is not None and getattr(manager, 'punish_light_prior', None) is not None:
            self.local.runtime.observe_stop_light_observation(row, control_available=control.control_available)
            for result in self.local.runtime.drain_stop_light_results(observed_at=row['read_ended']):
                self.emit('stop_light_execution', record=result)
                if result.get('status') == 'cancelled' and (self.tactic_confirmation.snapshot().get('transaction') or {}).get('action_id') == result.get('request_id'):
                    self._record_tactic_confirmation_events((self.tactic_confirmation.clear('stop_light_cancelled_before_key'),))
            prior_context = manager.punish_light_prior.single_context(vector)
            contact = getattr(manager.punish_light_prior, 'contacts', None)
            if contact is not None:
                # Pre-mask context only. The log does not imply an action, or even
                # that the current movement or tactic head has a free choice.
                import torch
                proposal = contact(torch.as_tensor(vector)[None])
                if proposal is not None:
                    self.emit('contact_proposal', sequence=row['sequence'],
                              light=float(proposal[0, 0]), forward=float(proposal[0, 1]),
                              **(dict(odds=float(proposal[0, 2]), confidence=float(proposal[0, 3]),
                                      heavy=bool(proposal[0, 4])) if proposal.shape[1] == 5 else {}))
            if prior_context['stop_light_source']:
                from .stop_light_execution import VERSION as STOP_LIGHT_VERSION, TRANSITION_VERSION, READY_TRANSITION_IDS
                source_version = (TRANSITION_VERSION if row['slots'][0]['animation_internal_id'] in READY_TRANSITION_IDS else STOP_LIGHT_VERSION)
                self._punish_light_source = dict(version=source_version,
                    actor_id=row['slots'][0]['local_id'], sequence=row['sequence'], sampled_at=row['read_ended'],
                    body_animation_id=row['slots'][0]['animation_internal_id'])
            self._punish_light_opportunity = prior_context['punish_opportunity']
            self._punish_light_exploration_strength = float(prior_context.get('punish_strength',float(prior_context['punish_opportunity'])))
            self._post_hit_movement_exploration = bool(prior_context.get('post_hit_movement',False))
        if manager is not None and getattr(manager, 'guard_running_hit_prior', None) is not None:
            self._running_heavy_hit_reset_exploration = bool(manager.guard_running_hit_prior._compute(vector[None,:])[0])
        frame = BoundaryFrame(vector, f'{self.episode_id}:{row["sequence"]}', self.episode_id, row["read_ended"])
        # _observe_learner_lock may have changed ownership while this frame was
        # built. Preserve this actual control observation rather than the stale
        # source row input owner.
        self._saved_sampling_control = dict(
            source_sample_id=frame.sample_id, source_at=frame.sampled_at,
            mode=("maintenance_live" if control.maintenance_active else
                  "disabled_tail" if self._tail_active and not self._can_control_in_tail() else "combat"),
            control_available=control.control_available,
            maintenance_active=control.maintenance_active,
        )
        self.sprint_turn_guard.observe(frame.sample_id, frame.sampled_at, state,
            control_available=control.control_available and self.mobility_mode)
        if self.frame_wait_cost_per_second:
            from .frame_wait_cost import capture_source
            self._frame_wait_source = capture_source(row, sample_id=frame.sample_id,
                control_available=control.control_available, primitive_pending="roll" in pending)
        if self.rolling_roll_request_cost:
            from .rolling_roll_request_cost import capture_source
            self._rolling_roll_source = capture_source(row, sample_id=frame.sample_id,
                control_available=control.control_available)
        self.frame_build_timing = dict(sample_id=frame.sample_id, source_at=frame.sampled_at,
            started_at=frame_build_started, completed_at=time.perf_counter())
        step_timing = getattr(self, "step_build_timing", None)
        if step_timing is not None and step_timing.get("source_sequence") == row["sequence"]:
            self.frame_build_timing["step_stages"] = dict(step_timing)
            self.frame_build_timing["ledger_write"] = getattr(self.ledger, "last_write_timing", None)
        return frame

    def _observe_direction_cadence_override(self, row, *, control_available):
        """Allow a fresh heading at an observed dodge timing window, not a scripted dodge.

        Pending requests/resources can still close Roll. Opening direction here
        never opens a tactic or bypasses the turn/committed-pulse masks. Use the
        same timestamp for observation, mask and consume, before inference.
        """
        timing_window = False
        if getattr(self, 'direction_on_roll_window', False) and control_available:
            sample_id = f'{self.episode_id}:{row["sequence"]}'
            timing_window = any(proof.get('sample_id') == sample_id and proof.get('allowed') is True
                for proof in (self._roll_timing_proof or {}, self._remote_bullet_proof or {}))
        self.cadence.observe_direction_override(row['read_ended'],
            enabled=bool(control_available and (self.far_forward_gate.active or timing_window)))

    def record_policy_sample(self, action, log_probability, value_estimate, mask, policy_version, sampled_at):
        super().record_policy_sample(action, log_probability, value_estimate, mask, policy_version, sampled_at)
        self._sample_turn_stop_source = None
        if (getattr(self, "full_tactics", False)
                and (self.full_tactic_manager.config.get('guard_clock_hiatus_scope')
                     or self.full_tactic_manager.attack_facing_rule is not None)):
            self.full_tactic_manager.record_sample(self.sample)
        elif getattr(self, "sprint_attack_direction_gate", False):
            proof = self._sprint_attack_proof or {}
            if proof.get("sample_id") != self.sample.from_sample_id:
                raise RuntimeError("Sprint attack proof does not match sampled source")
            from .sprint_attack_gate import conditional_sprint_attack_blocked
            direction, sprint, tactic = self.sample.sampled_action
            conditional_blocked = conditional_sprint_attack_blocked(proof, direction, sprint)
            if tactic in (2, 3) and (proof.get("attackblocked") or conditional_blocked):
                raise RuntimeError("Policy sampled forbidden running direction attack")
            conditional_mask = list(self.sample.actual_mask[12:16])
            if conditional_blocked:
                conditional_mask[2:4] = [False, False]
            self.emit("sprint_attack_direction_decision", action_id=self.sample.action_id,
                from_sample_id=self.sample.from_sample_id, sampled_action=self.sample.sampled_action,
                base_mask=self.sample.actual_mask, conditional_tactic_mask=conditional_mask,
                proof=proof, joint_log_probability=log_probability)
        light_wait = getattr(self, "light_wait", None)
        if light_wait is not None and light_wait.enabled:
            event = light_wait.consume(self.sample.sampled_action, self.current.sampled_at,
                actual_light_available=bool(self.sample.actual_mask[14]),
                actual_wait_available=bool(self.sample.actual_mask[15]))
            self._record_light_wait_events((event,))
        if self.sprint_turn_guard.enabled:
            proof = self.sprint_turn_guard.proof()
            # Disabled maintenance rows legitimately reset the guard source.
            if proof["source_sample_id"] not in (None, self.sample.from_sample_id):
                raise RuntimeError("Sprint turn proof does not match sampled source")
            last_mask = proof.get("last_mask") or {}
            if (proof["source_sample_id"] == self.sample.from_sample_id
                    and proof["source_at"] == self.current.sampled_at
                    and last_mask.get("cadence_intersection_empty") is True
                    and last_mask.get("none_injected") is True
                    and last_mask.get("base_direction_legal") == [self.cadence.direction]
                    and self.cadence.enabled and not self.cadence.available(0, self.current.sampled_at)
                    and self.sample.sampled_action[0] == 0
                    and self.sample.actual_mask[:9] == (True,) + (False,) * 8):
                # This exact sampled mask already forced a mechanical stop.
                # Permit only its None, preserving the original cadence due
                # time and all sampled labels/probabilities/other-head checks.
                self._sample_turn_stop_source = self.sample.from_sample_id
            self.emit("sprint_turn_decision", action_id=self.sample.action_id,
                from_sample_id=self.sample.from_sample_id,
                sampled_action=self.sample.sampled_action, actual_mask=self.sample.actual_mask,
                log_probability=self.sample.log_probability,
                cadence_guarded_stop=self._sample_turn_stop_source is not None, proof=proof)
        if ((getattr(self, '_punish_light_opportunity', False) or self._free_stop_light_direction_ready())
                and self.sample.sampled_action[0] == 0 and self.sample.actual_mask[0]
                and self.sample.actual_mask[14] and self.cadence.enabled
                and not self.cadence.available(0, self.current.sampled_at)):
            self._sample_turn_stop_source = self.sample.from_sample_id
        if self.roll_timing_gate:
            if (self._roll_timing_proof or {}).get("sample_id") != self.sample.from_sample_id:
                raise RuntimeError("Roll timing proof does not match sampled source")
            self.emit("roll_timing_decision", action_id=self.sample.action_id,
                sampled_action=self.sample.sampled_action, actual_mask=self.sample.actual_mask,
                proof=self._roll_timing_proof)
        if self.frame_wait_cost_per_second:
            from .frame_wait_cost import preference_proof
            self._sample_frame_wait_proof = preference_proof(self.frames, self._frame_wait_source,
                action_id=self.sample.action_id, from_sample_id=self.sample.from_sample_id,
                sampled_at=self.sample.sampled_at, sampled_action=self.sample.sampled_action,
                coefficient=self.frame_wait_cost_per_second)
        if self.rolling_roll_request_cost:
            from .rolling_roll_request_cost import preference_proof
            self._sample_rolling_roll_request_cost_proof = preference_proof(self._rolling_roll_source,
                action_id=self.sample.action_id, from_sample_id=self.sample.from_sample_id,
                sampled_at=self.sample.sampled_at, sampled_action=self.sample.sampled_action,
                coefficient=self.rolling_roll_request_cost,
                scope=self.rolling_roll_request_cost_scope, frames=self.frames)
        timing = getattr(self, 'frame_build_timing', None)
        if timing is not None and sampled_at - self.current.sampled_at > .025:
            self.emit('policy_sampling_latency', action_id=self.sample.action_id,
                frame_build=timing, sampled_at=sampled_at,
                source_to_sample_seconds=sampled_at-self.current.sampled_at,
                frame_build_seconds=timing['completed_at']-timing['started_at'],
                after_build_to_sample_seconds=sampled_at-timing['completed_at'])

    def _unique_none_mask(self, mask):
        dimensions = tuple(int(value) for value in self.action_space.nvec)
        if len(dimensions) != 3 or len(mask) != sum(dimensions):
            return False
        offset = 0
        for size in dimensions:
            allowed = tuple(bool(value) for value in mask[offset:offset + size])
            if sum(allowed) != 1 or not allowed[0]:
                return False
            offset += size
        return True

    def _forced_none_sampling_scope(self, mask):
        """Accept only source-observed no-submit paths, never ordinary combat."""
        saved = self._saved_sampling_control
        if saved is None or self.current is None:
            return None
        if (saved["source_sample_id"] != self.current.sample_id
                or saved["source_at"] != self.current.sampled_at
                or saved["control_available"]
                or not self._unique_none_mask(mask)):
            return None
        if (saved["mode"] == "maintenance_live" and saved["maintenance_active"]
                and self._learner_recovery is not None and not self._tail_active):
            return "maintenance_live"
        if (saved["mode"] == "disabled_tail" and not saved["maintenance_active"]
                and self._learner_recovery is None and self._tail_active
                and not self._can_control_in_tail()
                and (self._local_quiet or {}).get("inputs_quiet") is True):
            runtime = self.local.runtime.snapshot()
            if (runtime.get("enabled") is False and not runtime.get("held")
                    and not runtime.get("pending")):
                return "disabled_tail"
        return None

    def prepare_forced_none_sampling(self, mask, *, decision_committed_at):
        """Commit the already-unique None before inference on a no-submit path.

        Native inference still computes the unchanged value, logp and RNG stream.
        This is not an earlier timestamp for a choice made after inference.
        """
        scope = self._forced_none_sampling_scope(mask)
        if scope is None:
            return None
        saved = self._saved_sampling_control
        if not finite(decision_committed_at) or decision_committed_at < saved["source_at"]:
            raise ExternalInterruption("D_forced_None_invalid_commit_clock")
        return dict(source_sample_id=saved["source_sample_id"], source_at=saved["source_at"],
                    decision_committed_at=decision_committed_at, scope=scope,
                    mask=tuple(bool(value) for value in mask))

    def verify_forced_none_sampling(self, token, *, action, log_probability,
                                    mask, inference_completed_at):
        if (self.current is None
                or self._forced_none_sampling_scope(mask) != token["scope"]
                or token["source_sample_id"] != self.current.sample_id
                or token["source_at"] != self.current.sampled_at
                or tuple(bool(value) for value in mask) != token["mask"]
                or not self._unique_none_mask(mask)
                or tuple(int(value) for value in action) != (0, 0, 0)
                or not finite(log_probability) or abs(log_probability) > 1e-6
                or not finite(inference_completed_at)
                or inference_completed_at < token["decision_committed_at"]):
            raise ExternalInterruption("D_forced_None_sampling_proof_lost")

    def emit_forced_none_sampling(self, token, *, inference_completed_at):
        self.emit("forced_none_sampling_timing", action_id=self.sample.action_id,
            source_sample_id=token["source_sample_id"],
            decision_committed_at=token["decision_committed_at"],
            inference_completed_at=inference_completed_at,
            scope=token["scope"],
            actual_request_submitted=False)

    def _record_light_wait_events(self, events, *, source_sample_id=None):
        """Journal lifecycle facts without exposing the policy's next choice."""
        for event in events:
            if event is None:
                continue
            name = event["event"]
            payload = dict(event)
            payload["source_sample_id"] = (source_sample_id if source_sample_id is not None else
                                           (getattr(self, "current", None).sample_id
                                            if getattr(self, "current", None) is not None else None))
            self.emit(name, light_wait=payload)
            stats = getattr(self, "episode_stats", None)
            if stats is not None:
                key = {"light_wait_started": "light_wait_starts",
                       "light_wait_completed": "light_wait_completions",
                       "light_wait_cleared": "light_wait_clears"}[name]
                stats[key] = stats.get(key, 0) + 1

    def _light_wait_mapping_verified(self):
        """Whether this source observation has the existing verified Light binding."""
        candidates = (self.candidate_diagnostics or {}).get("candidates")
        light = candidates.get("light") if isinstance(candidates, dict) else None
        return isinstance(light, dict) and light.get("mapping_valid") is True

    def _record_tactic_confirmation_events(self, events):
        for event in events:
            if event is not None:
                self.emit("tactic_confirmation", record=event)
                if (self.attack_whiff_cost_hp and event.get('event')=='tactic_confirmed'
                        and event.get('tactic_name')=='light'):
                    self._combat_pref_confirmations.append(deepcopy(event))

    def _observe_guarded_roll_completion(self, row):
        """Complete one already sampled Roll from fresh walking evidence."""
        config = getattr(self, 'roll_timing_config', None)
        if not getattr(config, 'guarded_roll_transition_version', None):
            return row
        available = (bool(row['input'].get('enabled')) and self._learner_recovery is None
                     and (not self._tail_active or self._can_control_in_tail()))
        event = self.local.runtime.observe_guard_roll_walk(row, control_available=available)
        if event is None:
            return row
        self.emit('guarded_roll_observation', record=event,
                  source_sample_id=f'{self.episode_id}:{row["sequence"]}')
        if event.get('status') == 'cancelled' or event.get('event') == 'guard_roll_walk_cancelled':
            tracker = getattr(self, 'tactic_confirmation', None)
            transaction = tracker.snapshot().get('transaction') if tracker is not None else None
            if transaction and transaction.get('action_id') == event.get('request_id'):
                self._record_tactic_confirmation_events((tracker.clear(reason='guarded_roll_cancelled'),))
        # Keep the sampler's original row intact. Only the control observation
        # receives the same-owner execution update, as with hurt cleanup.
        return dict(row, input=self.local.runtime.snapshot())

    def _peer_snapshot(self):
        with self.partner.condition:
            received = self.partner.last_received_at
            status = deepcopy(self.partner.latest)
        if status is None or not finite(received):
            return None
        if not self._peer_history or self._peer_history[-1][0] != received:
            self._peer_history.append((received, status))
        return received, status

    def _same_round(self, status):
        return status.get("run_id") == self.run_id and status.get("round_id") == self.partner.round

    def _remote_notice(self):
        snapshot = self._peer_snapshot()
        if snapshot is None:
            return
        received, status = snapshot
        if not self._same_round(status) or status.get("phase") != "death_draining":
            return
        terminal = status.get("terminal") or {}
        if terminal.get("kind") == "time_limit" and self._time_limit_requested:
            return
        if terminal.get("kind") == "death":
            # Slot order is reversed across machines; local IDs are never compared.
            for index in terminal.get("dead_slots", []):
                if type(index) is int and index in (0, 1):
                    self._remote_dead_notices.setdefault(1 - index, received)
        if self._remote_notice_at is None:
            self._remote_notice_at = received
            self.emit("partner_death_notice", received_at=received, status=status)
        self._begin_drain("partner_notice")

    def _begin_drain(self, reason):
        recovery_was_active = self._learner_recovery is not None
        self._cancel_learner_recovery('drain:' + reason)
        light_wait = getattr(self, "light_wait", None)
        if light_wait is not None and light_wait.enabled:
            current = getattr(self, "current", None)
            self._record_light_wait_events((light_wait.clear(
                now=None if current is None else current.sampled_at, reason="death_draining:" + reason),))
        if self._tail_active:
            # A finite alive tail may keep only the learner's None/Roll policy
            # alive.  Death, peer notice, fault, or a later stop always wins the
            # privilege and returns to the ordinary all-inputs-quiet drain.
            if self._alive_settlement_privilege and reason != "time_limit":
                self._end_alive_settlement("D_death_draining:" + reason)
            return
        self._tail_active = True
        self._tail_started_at = time.perf_counter()
        self._time_limit_requested = reason == "time_limit"
        self._alive_settlement_privilege = bool(
            self._time_limit_requested and self.defense_live_settlement and not recovery_was_active
            and self.control_profile in {"roll_defense", "joint_defense"})
        if self._alive_settlement_privilege:
            self.emit("alive_defense_settlement_started", round_id=self.partner.round,
                      policy_actions=(["none", "roll", "walk", "run"] if self.mobility_mode else ["none", "roll"]))
            if self._commit_future is None or self._commit_acknowledged:
                self._drain_future = self.partner.command_async("drain", self._drain_args())
            else:
                self.emit("drain_dispatch_waiting_for_commit_ack", reason=reason,
                          continuous_tail_preserved=True)
            return
        self._end_alive_settlement("D_death_draining:" + reason)
        if self._commit_future is None or self._commit_acknowledged:
            self._drain_future = self.partner.command_async("drain", self._drain_args())
        else:
            self.emit("drain_dispatch_waiting_for_commit_ack", reason=reason,
                      continuous_tail_preserved=True)

    def _can_control_in_tail(self):
        """True only for the latched, alive finite-defense settlement window."""
        return bool(self._tail_active and self._time_limit_requested
                    and self._alive_settlement_privilege
                    and not any(self.ledger.dead_latched)
                    and self._remote_notice_at is None and not self._remote_dead_notices
                    and not getattr(self.local, "stop_reason", None)
                    and not self.local.runtime.snapshot().get("fault_reason"))

    def _end_alive_settlement(self, reason):
        """Revoke live tail control and establish a fresh local release proof."""
        self._alive_settlement_privilege = False
        self.roll_primitive.clear(reason)
        if (getattr(self, 'frozen_human_handoff', False) and self.opponent_style == 'human335_v1'
                and self.training_opponent_index is None and hasattr(self.local, 'begin_death_release')):
            pending = self.local.begin_death_release(reason)
            if pending is not None:
                self._local_quiet = pending
                self.emit("local_inputs_release_pending", **pending, round_id=self.partner.round)
                return
        self._local_quiet = self.local.quiesce_inputs(reason)
        if not self._local_quiet.get("inputs_quiet"):
            raise ExternalInterruption("D_local_quiesce_failed")
        self.emit("local_inputs_quiesced", proof=self._local_quiet, round_id=self.partner.round)

    def _tick(self, strict=False):
        row = super()._tick(strict=strict)
        if (getattr(self, '_local_quiet', None) or {}).get('release_pending'):
            try:
                proof = self.local.poll_death_release()
            except RuntimeError as exc:
                raise ExternalInterruption(str(exc)) from exc
            if proof is not None:
                self._local_quiet = proof
                self.emit("local_inputs_quiesced", proof=proof, round_id=self.partner.round)
        return row

    def _drain_args(self):
        return {"boundary_kind": "time_limit"} if self._time_limit_requested else {}

    def _cancel_learner_recovery(self, reason):
        recovery = self._learner_recovery
        if recovery is None:
            return
        self.local.cancel_maintenance(reason)
        self.emit('learner_lock_recovery_cancelled', reason=reason, recovery=deepcopy(recovery))
        self._learner_recovery = None

    def _observe_learner_lock(self, row):
        """Keep real 50ms transitions during bounded maintenance in the same life."""
        if self._tail_active or any(self.ledger.dead_latched):
            return
        now = row['read_ended']
        recovery = self._learner_recovery
        reason = own_lock_reason(row['slots'])
        if recovery is None:
            if reason is None or not row['input'].get('enabled'):
                return
            # A received death notice takes priority over launching a relock
            # that would immediately need cancellation and another release.
            self._remote_notice()
            if self._tail_active or any(self.ledger.dead_latched):
                return
            # The just-finished policy transition and its HP have already been
            # recorded. No sampled action is relabelled as maintenance.
            self.local.runtime.pause_policy('learner_lock_lost')
            self.local.maintenance.input.disable_inputs()
            self.roll_primitive.clear('learner_lock_lost')
            self._roll_input_commitment = None
            recovery = self._learner_recovery = dict(started_at=now,
                sequence=row['sequence'], identities=[s.get('local_id') for s in row['slots']],
                round_id=self.partner.round, reason=reason, worker_started=False,
                completed_at=None, waiting=None)
            self.episode_stats['lock_recovery_count'] = self.episode_stats.get('lock_recovery_count', 0) + 1
            self.emit('learner_lock_lost', recovery=deepcopy(recovery), HP_continues=True)
        if (recovery['round_id'] != self.partner.round or recovery['identities'] !=
                [s.get('local_id') for s in row['slots']]):
            self._cancel_learner_recovery('identity_changed')
            raise ExternalInterruption('D_relock_identity_changed')
        if now - recovery['started_at'] > LockRecoveryConfig().timeout_s:
            self._cancel_learner_recovery('timeout')
            raise ExternalInterruption('D_relock_timeout')
        wait = control_wait_reason(row['slots'], now, LockRecoveryConfig())
        refill_wait = (refill_control_wait_proof(row, LockRecoveryConfig())
                       if not recovery['worker_started'] else None)
        if wait is None and refill_wait is not None:
            wait = refill_wait['reason']
        if wait != recovery['waiting']:
            recovery['waiting'] = wait
            self.emit('learner_lock_recovery_wait', reason=wait, sequence=row['sequence'],
                      refill_wait_proof=refill_wait)
        if wait:
            # A backstab/death chain can drop lock. Never issue camera/movement
            # inputs inside it. Death settlement remains owned by the ledger.
            if recovery['worker_started'] and ('internal_death' in wait or 'not_alive' in wait):
                self.local.cancel_maintenance(wait)
            return
        if recovery['worker_started'] and recovery['completed_at'] is None:
            if not self.local.maintenance_done():
                return
            result = self.local.finish_maintenance()
            recovery['completed_at'] = result['completed_at']
            self.emit('learner_lock_recovery_worker_complete', result=result,
                      recovery=deepcopy(recovery))
        if recovery['completed_at'] is not None and now <= recovery['completed_at']:
            return
        if reason is None:
            # The source row still truthfully says policy-disabled. The next
            # fresh enabled row reopens choices; no synthetic replacement row.
            self.local.resume()
            seconds = now - recovery['started_at']
            self.episode_stats['lock_recovery_seconds'] = self.episode_stats.get('lock_recovery_seconds', 0.) + seconds
            self.emit('learner_lock_recovery_complete', recovery=deepcopy(recovery),
                seconds=seconds, sequence=row['sequence'], same_round=True, HP_continues=True)
            self._learner_recovery = None
        elif not recovery['worker_started'] and reason in {'own_lock_lost', 'own_lock_wrong_target'}:
            # Notices may arrive while the initial policy handoff releases
            # keys. Poll once more before granting maintenance input control.
            self._remote_notice()
            if self._tail_active or self._learner_recovery is not recovery:
                return
            self.local.start_maintenance('relock', deadline=recovery['started_at'] + LockRecoveryConfig().timeout_s)
            recovery['worker_started'] = True
            self.emit('learner_lock_recovery_worker_started', recovery=deepcopy(recovery))

    def _free_stop_light_direction_ready(self):
        """A legal neutral-stop option must not wait on the slower move clock.

        This grants neither Light nor a threat/approach rule: only an extra
        direction None in verified locomotion, using the saved source frame.
        The selected request still owns its normal 33ms execution prefix.
        """
        source=getattr(self,'_punish_light_source',None)
        current=getattr(self,'current',None)
        return bool(getattr(self,'free_stop_light_direction_version',None)
            =='source_matched_free_stop_light_v1' and source is not None and current is not None
            and source.get('sampled_at')==current.sampled_at
            and current.sample_id.rsplit(':',1)[-1]==str(source.get('sequence')))

    def action_masks(self):
        self._poll_start_commit()
        self._remote_notice()
        if (self._tail_active and self._alive_settlement_privilege
                and not self._can_control_in_tail()):
            self._end_alive_settlement("D_alive_settlement_fault_or_notice")
        mask = np.zeros(16, dtype=bool)
        mask[[0, 9, 12]] = True
        if (self._tail_active and not self._can_control_in_tail()) or self._learner_recovery is not None or (
                not self.local.row.get("input", {}).get("enabled")):
            light_wait = getattr(self, "light_wait", None)
            if light_wait is not None and light_wait.enabled:
                current = getattr(self, "current", None)
                self._record_light_wait_events((light_wait.clear(
                    now=None if current is None else current.sampled_at, reason="policy_control_unavailable"),))
            # The true initial row was observed disabled, before commit. Its
            # first transition is None with continuous HP, never a fake enabled
            # replacement of that row. Following real enabled rows open D.
            if getattr(self, "full_tactics", False):
                # Maintenance/death drain has exclusive input ownership. Do
                # not let an extension reopen actions after this early return.
                mask = np.zeros(12 + getattr(self.full_tactic_manager,'tactic_count',len(FULL_TACTICS)), dtype=bool)
                mask[[0, 9, 12]] = True
            return mask
        if not self.defense_mode or self.mobility_mode:
            mask[:9] = True
        if self.mobility_mode:
            mask[9:12] = True
        pending = self.local.runtime.snapshot()["pending"]
        deadline = self.roll_primitive.snapshot()["deadline"]
        primitive_pending = deadline is not None and time.perf_counter() < deadline
        mask[13], mask[14] = "space" not in pending and not primitive_pending, "light" not in pending
        if self.mobility_mode and ("space" in pending or primitive_pending):
            # A sprint hold during a scheduled roll pulse can be immediately
            # undone by that pulse's release. Do not offer that conflicting hold.
            mask[10] = False
        remote_bullet_allowed = bool(self.roll_timing_gate and
                                    (self._remote_bullet_proof or {}).get("allowed"))
        if not self._roll_attack_animation_allowed() and not remote_bullet_allowed:
            mask[13] = False
        if self.roll_timing_gate and not ((self._roll_timing_proof or {}).get("allowed") or remote_bullet_allowed):
            mask[13] = False
        tracker = getattr(self, "tactic_confirmation", None)
        if tracker is not None:
            windows = self._action_window_proof or {}
            mask[13] = mask[13] and bool(windows.get("roll", {}).get("allowed"))
            mask[14] = mask[14] and bool(windows.get("light", {}).get("allowed") or windows.get('buffered_light'))
            if (self._light_exhaustion_proof or {}).get("blocked"):
                mask[14] = False
            if tracker.pending_tactic is not None:
                mask[13:15] = False
        if self.defense_mode:
            mask[14] = self.attacks_enabled and mask[14]
            if self.control_profile == "movement_defense":
                mask[13] = False
        full_mask = None
        if getattr(self, "full_tactics", False):
            # Resolve pending Jump/Guard/etc. before a legal Light can grant
            # the extra neutral-stop choice. Resolving tactics after movement
            # left None in the saved mask when Light was subsequently closed,
            # so cadence.consume rejected an action the policy legally sampled.
            # Legacy movement guards operate on16 slots; carry extra tactics
            # unchanged while composing the common direction/sprint masks.
            full_mask = self.full_tactic_manager.mask(mask)
            mask = full_mask[:16].copy()
        if self.mobility_mode and self.cadence.enabled:
            mask = self.cadence.mask(mask, self.current.sampled_at)
            if (getattr(self, '_punish_light_opportunity', False) or self._free_stop_light_direction_ready()) and mask[14]:
                mask[0] = True  # additional option only; no forced stop or Light
        if self.mobility_mode:
            mask = self.sprint_turn_guard.mask(mask)
            mask = self.far_forward_gate.mask(mask, turn_proof=self.sprint_turn_guard.proof())
        if self._roll_input_commitment is not None:
            # Space release is still part of the already selected Roll. A new
            # None direction must not erase that choice before the game reads it.
            # Store this actual mask with the sample; never rewrite its action/logp.
            mask[:9] = False
            # Neutral Roll has a physical heading, but its sampled direction is
            # still None. Cadence and policy probabilities use that logical slot.
            mask[self._roll_input_commitment["sampled_direction"]] = True
            self.far_forward_gate.preserve_committed_roll(self._roll_input_commitment['sampled_direction'])
            mask[9:12] = (True, False, False)
        if (not getattr(self, "full_tactics", False)
                and getattr(self, "sprint_attack_direction_gate", False)
                and (self._sprint_attack_proof or {}).get("attackblocked")):
            mask[14:16] = False
        light_wait = getattr(self, "light_wait", None)
        if light_wait is not None and light_wait.enabled:
            mask = light_wait.mask(mask, self.current.sampled_at)
        if full_mask is not None:
            full_mask[:16] = mask
            mask = full_mask
        stop_light_commitment = self.local.runtime.snapshot().get('stop_light_commitment')
        if stop_light_commitment is not None:
            # This sampled Light already owns the neutral input until physical
            # acceptance, explicit incompatibility, or bounded timeout. Store
            # the restricted mask with each following PPO sample.
            mask[:9] = (True,) + (False,) * 8
            mask[9:12] = (True, False, False)
            if stop_light_commitment['stage'] != 'fired':
                # A second tactic could cancel the 33ms neutral prefix. After
                # the Light key fires, tactic choice resumes normally.
                mask[12:] = False
                mask[12] = True
        option=getattr(getattr(self,'full_tactic_manager',None),'guard_reset_option',None)
        if option is not None and option.active is not None:
            if stop_light_commitment is not None or self._roll_input_commitment is not None:
                raise RuntimeError('conflicting Guard reset and other input commitment')
            mask=option.mask(mask)
        buffer=getattr(self,'backroll_light',None)
        if buffer is not None and buffer.proof and mask[14] and not buffer.covers_mask(mask):
            # Marginal R1 is legal only when every remaining movement choice
            # has physical evidence. Other actions retain their original masks.
            mask[14]=False
        turn = getattr(self, "roll_turn_option", None)
        if turn is not None:
            mask = turn.select(self, mask)
        return mask

    def _verify_scope_configuration(self):
        # Evidence applies to this fingerprint and verified downloaded catalog.
        # All checks run before constructing or starting either game controller.
        path = self.root / SCOPE_EVIDENCE
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SCOPE_EVIDENCE_SHA256:
            raise ExternalInterruption("D_lifecycle_scope_evidence_hash_mismatch")
        evidence = json.loads(raw)
        profile = (self.game_semantics or {}).get("profile_sha256")
        # The Dec 8 paired P0 reproduced f27, internal 60502, immediate HP
        # refill and both resets. Both mod packages use the same 1.17 frame
        # catalog and contain no chr/TAE override. Keep unknown moves blocked.
        frame_scope_profile = ("1799f47666a5cbd1364c8d75e40e104902e061d1806425b7a960d08bdca995f7"
            if profile == "52c5f8f98eb477a7da6f9e91d42f6784c705392f99c9378fd5fad9fc8d9bf7b7" else profile)
        animations = next((s.get("sha256") for s in self.frames.manifest["sources"]
                           if s.get("file") == "animations.json"), None)
        if (evidence.get("version") != SCOPE_VERSION
                or self.frames.version != evidence.get("frame_version")
                or animations != evidence.get("frame_animations_sha256")
                or self.frames.manifest["catalog"]["sha256"] != evidence.get("frame_catalog_sha256")
                or set(evidence.get("critical_attack_ids", [])) != CRITICAL_IDS
                or set(evidence.get("mixed_direct_melee_ids", [])) != LIGHT_IDS | MIXED_MELEE_IDS
                or set(evidence.get("mixed_transition_ids", [])) != MIXED_TRANSITION_IDS
                or set(evidence.get("f12_optional_iframe_backstep_clock_scope_ids", [])) != F12_OPTIONAL_IFRAME_BACKSTEP_CLOCK_SCOPE_IDS
                or set(evidence.get("f12_bounce_clock_scope_ids", [])) != F12_BOUNCE_CLOCK_SCOPE_IDS
                or set(evidence.get("f12_crouch_lifecycle_clock_scope_ids", [])) != F12_CROUCH_LIFECYCLE_CLOCK_SCOPE_IDS
                or set((evidence.get("left_thrust_jump_lifecycle_amendment") or {}).get("added_direct_melee_ids", [])) != LEFT_THRUST_JUMP_ATTACK_IDS
                or set((evidence.get("left_thrust_jump_lifecycle_amendment") or {}).get("added_jump_lifecycle_public_ids", [])) != LEFT_THRUST_JUMP_LIFECYCLE_PUBLIC_IDS
                or set((evidence.get("left_thrust_jump_lifecycle_amendment") or {}).get("added_jump_lifecycle_internal_endpoint_ids", [])) != LEFT_THRUST_JUMP_LIFECYCLE_INTERNAL_IDS
                or set((evidence.get("left_thrust_jump_forward_lifecycle_amendment") or {}).get("added_direct_melee_ids", []))
                    or set((evidence.get("left_thrust_jump_forward_lifecycle_amendment") or {}).get("added_jump_lifecycle_public_ids", [])) != LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_PUBLIC_IDS
                or set((evidence.get("left_thrust_jump_forward_lifecycle_amendment") or {}).get("added_jump_lifecycle_internal_endpoint_ids", [])) != LEFT_THRUST_JUMP_FORWARD_LIFECYCLE_INTERNAL_IDS
                or set((evidence.get("random_mobile_long_jump_lifecycle_amendment") or {}).get("added_direct_melee_ids", []))
                or set((evidence.get("random_mobile_long_jump_lifecycle_amendment") or {}).get("added_jump_lifecycle_public_ids", [])) != RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS
                or set((evidence.get("random_mobile_long_jump_lifecycle_amendment") or {}).get("added_jump_lifecycle_internal_entry_ids", [])) != RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_INTERNAL_ENTRY_IDS
                or set((evidence.get("random_mobile_long_jump_lifecycle_amendment") or {}).get("added_jump_lifecycle_internal_terminal_ids", []))
                or set((evidence.get("random_mobile_long_jump_lifecycle_amendment") or {}).get("added_nonattack_terminal_ids", [])) != RANDOM_MOBILE_LONG_JUMP_NONATTACK_TERMINAL_IDS
                or set((evidence.get("random_mobile_long_jump_lifecycle_amendment") or {}).get("preexisting_direct_attack_public_channel_ids", [])) != LEFT_THRUST_JUMP_ATTACK_IDS
                or set((evidence.get("common_nonattack_lifecycle_amendment") or {}).get("accepted_ids", [])) != COMMON_NONATTACK_LIFECYCLE_IDS
                or set((evidence.get("unnamed_nonattack_lifecycle_amendment") or {}).get("accepted_ids", [])) != UNNAMED_NONATTACK_LIFECYCLE_IDS
                or set((evidence.get("direct_melee_hurt_handover_amendment") or {}).get("attack_source_ids", [])) != MELEE_HURT_ATTACK_SOURCE_IDS
                or set((evidence.get("direct_melee_hurt_handover_amendment") or {}).get("hurt_ids", [])) != SHARED_HURT_LIFECYCLE_IDS
                or (evidence.get("direct_melee_hurt_handover_amendment") or {}).get("max_missing_rows") != MAX_MELEE_HURT_HIATUS_ROWS
                or (evidence.get("direct_melee_hurt_handover_amendment") or {}).get("max_total_span_s") != MAX_MELEE_HURT_HIATUS_TOTAL_SPAN_S
                or set((evidence.get("basic_directional_jump_family_amendment") or {}).get("basic_jump_ids", [])) != BASIC_DIRECTIONAL_JUMP_IDS
                or set((evidence.get("movement_single_melee_handover_amendment") or {}).get("movement_ids", [])) != MOVEMENT_IDS
                or set((evidence.get("movement_single_melee_handover_amendment") or {}).get("attack_ids", [])) != MELEE_HURT_ATTACK_SOURCE_IDS
                or (evidence.get("movement_single_melee_handover_amendment") or {}).get("max_missing_rows") != MAX_MOVEMENT_MELEE_HIATUS_ROWS
                or (evidence.get("movement_single_melee_handover_amendment") or {}).get("max_total_span_s") != MAX_MOVEMENT_MELEE_HIATUS_TOTAL_SPAN_S
                or set((evidence.get("hurt_recovery_single_melee_handover_amendment") or {}).get("hurt_ids", [])) != SHARED_HURT_LIFECYCLE_IDS
                or set((evidence.get("hurt_recovery_single_melee_handover_amendment") or {}).get("attack_ids", [])) != MELEE_HURT_ATTACK_SOURCE_IDS
                or (evidence.get("hurt_recovery_single_melee_handover_amendment") or {}).get("max_missing_rows") != MAX_HURT_RECOVERY_MELEE_HIATUS_ROWS
                or (evidence.get("hurt_recovery_single_melee_handover_amendment") or {}).get("max_total_span_s") != MAX_HURT_RECOVERY_MELEE_HIATUS_TOTAL_SPAN_S
                or tuple((evidence.get("left_thrust_r1_chain_clock_hiatus_amendment") or {}).get("exact_endpoint_internal_ids", [])) != LEFT_THRUST_R1_CHAIN_ENDPOINT_PAIR
                or set((evidence.get("left_thrust_r1_chain_clock_hiatus_amendment") or {}).get("required_public_ids", [])) != LEFT_THRUST_R1_CHAIN_PUBLIC_IDS
                or ((evidence.get("left_thrust_r1_chain_clock_hiatus_amendment") or {}).get("bounds") or {}).get("max_missing_rows") != MAX_LEFT_THRUST_R1_CHAIN_HIATUS_ROWS
                or ((evidence.get("left_thrust_r1_chain_clock_hiatus_amendment") or {}).get("bounds") or {}).get("max_total_span_s") != MAX_LEFT_THRUST_R1_CHAIN_HIATUS_TOTAL_SPAN_S
                or (evidence.get("left_thrust_r1_chain_clock_hiatus_amendment") or {}).get("phase_reconstructed") is not False
                or (evidence.get("left_thrust_r1_chain_clock_hiatus_amendment") or {}).get("terminal_or_damage_completion_inferred") is not False
                or not (self.game_semantics or {}).get("verified")
                 or frame_scope_profile != evidence.get("game_profile_sha256")):
            raise ExternalInterruption("D_finite_scope_configuration_mismatch")
        if not verify_terminal_death_scope_evidence(self.root):
            raise ExternalInterruption("D_terminal_death_scope_evidence_hash_or_contract_mismatch")
        crouch_raw = (self.root / CROUCH_MEDIUM_ROLL_SCOPE_EVIDENCE).read_bytes()
        crouch = json.loads(crouch_raw)
        if (hashlib.sha256(crouch_raw).hexdigest() != CROUCH_MEDIUM_ROLL_SCOPE_SHA256
                or crouch.get("game_profile_sha256") != frame_scope_profile
                or crouch.get("frame_catalog_sha256") != self.frames.manifest["catalog"]["sha256"]
                or {p.get("identity"): p.get("inherited_identity") for p in crouch.get("pairs", ())}
                    != CROUCH_MEDIUM_ROLL_INHERITANCE
                or any(p.get("raw_crouch") != self.frames.raw_entries.get(self.frames.table_id(p["identity"]))
                    or p.get("raw_reference") != self.frames.raw_entries.get(self.frames.table_id(p["inherited_identity"]))
                    for p in crouch.get("pairs", ()))):
            raise ExternalInterruption("D_crouch_medium_roll_scope_evidence_mismatch")
        from .light_chain_clock_scope import (EVIDENCE as CHAIN_EVIDENCE, EVIDENCE_SHA256 as CHAIN_SHA,
            ACTUAL_RECORDS, ACTUAL_RECORDS_SHA256)
        if hashlib.sha256((self.root / CHAIN_EVIDENCE).read_bytes()).hexdigest() != CHAIN_SHA:
            raise ExternalInterruption("D_light_chain_clock_scope_evidence_hash_mismatch")
        if hashlib.sha256((self.root / ACTUAL_RECORDS).read_bytes()).hexdigest() != ACTUAL_RECORDS_SHA256:
            raise ExternalInterruption("D_light_chain_clock_scope_records_hash_mismatch")

    def _scope_reason(self, identity):
        reason = self._legacy_scope_reason(identity)
        if reason and getattr(self, "full_tactic_manager", None) is not None:
            return self.full_tactic_manager.scope_reason(identity, reason)
        return reason

    def _legacy_scope_reason(self, identity):
        if type(identity) is not int:
            return "animation_identity_unknown"
        if identity not in self._description_cache:
            self._description_cache[identity] = self.frames.describe(identity)
        desc = self._description_cache[identity]
        if not desc.get("animation_known"):
            return "animation_not_in_verified_table"
        if desc.get("bullet_spawn_windows") or desc.get("other_event_windows"):
            return "residual_effect_scope_not_verified"
        if (desc.get("attack_windows") or "Attack" in desc.get("labels", [])) and identity not in ATTACK_SCOPE_IDS:
            return "attack_outside_fixed_melee_coverage"
        # Four explicit current medium crouch/ordinary roll pairs share every
        # track except bounded blend metadata and three certified crouch effects.
        # Each pair was checked independently; no ID-range or phase inference and
        # no change to rollout masks, roll confirmation, or final quiet poses.
        if (identity in CROUCH_MEDIUM_ROLL_INHERITANCE and desc.get("labels") == ["Dodge"]
                and not desc.get("bullet_spawn_history")
                and self._legacy_scope_reason(CROUCH_MEDIUM_ROLL_INHERITANCE[identity]) is None):
            return None
        if "Unidentified" in desc.get("labels", []) and identity not in CLOCK_SCOPE_IDS:
            return "unidentified_animation_semantics"
        if identity not in CLOCK_SCOPE_IDS:
            return "animation_outside_verified_finite_scope"
        return None

    @staticmethod
    def _scope_observation(row, slot):
        fields = ("valid", "local_id", "hp", "max_hp", "sample_ended", "animation_clock_observed", "animation_internal_id",
                  "animation_a", "animation_b", "animation_elapsed_seconds", "animation_duration_seconds", "animation_speed")
        micro = row.get("hp_micro") or {}
        event_fields = ("actor", "at", "old", "new", "max_hp", "identity", "kind", "reliable_interval")
        input_fields = ("enabled", "held", "pending", "fault_reason")
        scoped = dict(sequence=row["sequence"], at=row["read_ended"], mode=row.get("mode"),
                    ref=f'learner/samples.jsonl:sequence={row["sequence"]}',
                    slot={key: slot.get(key) for key in fields},
                    input={key: (row.get("input") or {}).get(key) for key in input_fields},
                    hp_micro_complete=micro.get("complete") is True,
                    hp_micro_events=[{key: event.get(key) for key in event_fields}
                                     for event in micro.get("events", []) if isinstance(event, dict)],
                    hp_micro_from_at=micro.get("from_at"), hp_micro_through_at=micro.get("through_at"),
                    zero_hp_observed_actors=list(micro.get("zero_hp_observed_actors", [])),
                    external_gap=row.get("external_gap") is True)
        # Preserve only the two evidence-bound raw pair failures needed by the
        # public-29108 reviewer. This is lifecycle audit evidence, never a
        # reconstructed clock or a model observation.
        animation_error = (slot.get("read_errors") or {}).get("animation_clock")
        if (isinstance(animation_error, str) and "two-entry pair is unverified" in animation_error
                and any(f"head={head}, companion=10029108" in animation_error
                        for head in (10020112, 10020113))):
            scoped["slot"]["animation_clock_pair_error"] = animation_error
        return scoped

    def _clock_scope_resolution(self, record, after):
        """Resolve lifecycle scope only; never replace an actor clock/phase.

        One unavailable row is allowed inside two individually <=75ms edges.
        A bounded five-row hiatus is also permitted only when every public A/B
        identity is in the independently reviewed, non-attacking subset.  A
        two-row direct-melee hiatus is separately admissible when every A/B
        identity belongs to the fixed direct-melee/nonattacking scope and all affected HP
        windows are complete.  A separately time-bounded case admits only the
        finite reviewed public jump family with reliable internal endpoints
        in that same family. It scopes lifecycle evidence only: it never
        reconstructs a phase, completes an attack, or turns an unobserved
        death frame into a completed death instance.
        """
        before, missing = record["before"], record["missing"]
        if before is None or not missing:
            return None, "not_one_missing_row_with_prior_observation"
        terminal_method = resolve_terminal_death_scope(before, missing, after, actor=record.get("actor"))
        if terminal_method is not None:
            from .terminal_death_scope import ZERO_SNAPSHOT_METHOD,COVERAGE151_EVIDENCE,COVERAGE151_SHA256
            if terminal_method == ZERO_SNAPSHOT_METHOD:
                record['additional_scope_evidence_sha256'] = COVERAGE151_SHA256
                record['additional_scope_proof'] = dict(method=terminal_method,
                    evidence=COVERAGE151_EVIDENCE, phase_reconstructed=False,
                    death_completed=False,healing_is_reward=False)
            if terminal_method == TERMINAL_RELEASED_SCOPE_METHOD:
                record['additional_scope_evidence_sha256'] = TERMINAL_RELEASED_SCOPE_SHA256
                record['additional_scope_proof'] = dict(method=terminal_method,
                    evidence=TERMINAL_RELEASED_SCOPE_EVIDENCE, version=TERMINAL_RELEASED_SCOPE_VERSION,
                    phase_reconstructed=False, death_completed=False, healing_is_reward=False)
            # This only scopes a recorded zero-HP terminal transition. It does
            # not synthesize a phase or complete the later 60502 death proof.
            return terminal_method, None
        multirow = len(missing) > 1
        if multirow and len(missing) > MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_ROWS:
            return None, "public_clock_hiatus_exceeds_bounded_window"
        rows = [before, *missing, after]
        if multirow and after["at"] - before["at"] > MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_SPAN_S:
            return None, "public_clock_hiatus_exceeds_bounded_window"
        if any(b["sequence"] != a["sequence"] + 1 or not 0 < b["at"] - a["at"] <= .075
               for a, b in zip(rows, rows[1:])):
            return None, "noncontinuous_control_rows"
        slots = [item["slot"] for item in rows]
        if (any(s["valid"] is not True or not finite(s["sample_ended"])
                or not -.005 <= item["at"] - s["sample_ended"] <= .1 for item, s in zip(rows, slots))
                or any(s["local_id"] != slots[0]["local_id"] for s in slots)
                or slots[0]["local_id"] is None):
            return None, "invalid_stale_or_changed_actor"
        # Scope endpoints may be observed exactly at animation end; this does not
        # supply a missing phase or change the actor clock default.
        clocks = [_clock(item["slot"], item["at"], allow_end=True) for item in (before, after)]
        identities = [s.get(key) for s in slots for key in ("animation_a", "animation_b")]
        if any(clock is None for clock in clocks):
            return None, "unreliable_endpoint_internal_clock"
        identities.extend(clock[0] for clock in clocks)
        if (getattr(self, "full_tactics", False)
                and self.full_tactic_manager.config.get('full_skill_clock_hiatus_scope')):
            from .full_skill_clock_scope import review_full_skill_clock_scope
            skill_scope = review_full_skill_clock_scope(record, after,
                describe=lambda identity: self.frames.describe(identity))
            if skill_scope['accepted']:
                record['additional_scope_evidence_sha256'] = skill_scope['evidence_sha256']
                record['additional_scope_proof'] = skill_scope
                return skill_scope['method'], None
        if (getattr(self, "full_tactics", False)
                and self.full_tactic_manager.config.get('public29108_clock_hiatus_scope')):
            from .public29108_clock_scope import review_public29108_clock_scope
            public29108_scope = review_public29108_clock_scope(record, after,
                describe=lambda identity: self.frames.describe(identity))
            if public29108_scope['accepted']:
                record['additional_scope_evidence_sha256'] = public29108_scope['evidence_sha256']
                record['additional_scope_proof'] = public29108_scope
                return public29108_scope['method'], None
        if any(self._scope_reason(identity) for identity in identities):
            return None, "public_or_endpoint_identity_outside_explicit_scope"
        first, last = clocks
        dt = after["at"] - before["at"]
        if (getattr(self,'full_tactics',False)
                and self.full_tactic_manager.config.get('resource_clock_hiatus_scope')):
            from .resource_clock_scope import review as review_resource_clock_scope
            resource_scope=review_resource_clock_scope(record,after,self.frames.describe)
            if resource_scope['accepted']:
                record['additional_scope_evidence_sha256']=resource_scope['evidence_sha256']
                record['additional_scope_proof']=resource_scope
                return resource_scope['method'],None
        from .light_chain_clock_scope import review_light_chain_clock_scope, EVIDENCE_SHA256 as CHAIN_SHA
        chain_scope = review_light_chain_clock_scope(record, after,
            describe=lambda identity: self._description_cache[identity])
        if chain_scope["accepted"]:
            record["additional_scope_evidence_sha256"] = CHAIN_SHA
            record["additional_scope_proof"] = chain_scope
            return chain_scope["method"], None
        if getattr(self, "full_tactics", False):
            from .guard_lifecycle_scope import review_guard_clock_scope
            guard_scope = review_guard_clock_scope(record, after,
                describe=lambda identity: self._description_cache[identity])
            if guard_scope["accepted"]:
                # A bounded, HP-complete nonattacking Guard transition only.
                # The original missing phase and closed action masks remain.
                record["additional_scope_evidence_sha256"] = guard_scope["evidence_sha256"]
                record["additional_scope_proof"] = guard_scope
                return guard_scope["method"], None
        if (getattr(self, "full_tactics", False)
                and self.full_tactic_manager.config.get('heavy_charge_clock_hiatus_scope')):
            from .heavy_charge_clock_scope import review_heavy_charge_clock_scope
            heavy_scope = review_heavy_charge_clock_scope(record, after,
                describe=lambda identity: self._description_cache[identity])
            if heavy_scope['accepted']:
                record['additional_scope_evidence_sha256'] = heavy_scope['evidence_sha256']
                record['additional_scope_proof'] = heavy_scope
                return heavy_scope['method'], None
        melee_hurt_handover = (
            len(missing) <= MAX_MELEE_HURT_HIATUS_ROWS
            and dt <= MAX_MELEE_HURT_HIATUS_TOTAL_SPAN_S
            and first[0] in MELEE_HURT_ATTACK_SOURCE_IDS and last[0] in SHARED_HURT_LIFECYCLE_IDS
            and last[1] <= dt + 1 / 30 + 1e-9
            and all(identity == first[0] or identity in SHARED_HURT_LIFECYCLE_IDS
                    for identity in identities)
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows)
            and all(finite(s.get("animation_speed")) and abs(s["animation_speed"] - 1.) <= 1e-4
                    for s in slots))
        if melee_hurt_handover:
            # Only the exact observed melee source and certified shared hurt
            # public channels enter this separate bounded interruption path.
            # Existing freshness, continuity, actor and endpoint checks apply.
            # Neither the missing attack phase nor a reward owner, completed
            # attack/death, or settled idle is inferred from a hurt handover.
            return "public_direct_melee_hurt_handover_phase_unknown", None
        hurt_recovery_melee_handover = (
            len(missing) <= MAX_HURT_RECOVERY_MELEE_HIATUS_ROWS
            and dt <= MAX_HURT_RECOVERY_MELEE_HIATUS_TOTAL_SPAN_S
            and first[0] in SHARED_HURT_LIFECYCLE_IDS and last[0] in MELEE_HURT_ATTACK_SOURCE_IDS
            and last[1] <= dt + 1 / 30 + 1e-9
            and all(identity == last[0] or identity in SHARED_HURT_LIFECYCLE_IDS for identity in identities)
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows)
            and all(finite(s.get("animation_speed")) and abs(s["animation_speed"] - 1.) <= 1e-4
                    for s in slots))
        if hurt_recovery_melee_handover:
            # This is only the finite shared hurt recovery envelope followed
            # by the exact reliably observed ordinary melee ID. The missing
            # phase, attack instance, damage owner and terminal state remain
            # unknown; existing HP and endpoint checks stay mandatory.
            return "public_hurt_recovery_single_melee_handover_phase_unknown", None
        left_thrust_r1_chain = (
            len(missing) <= MAX_LEFT_THRUST_R1_CHAIN_HIATUS_ROWS
            and dt <= MAX_LEFT_THRUST_R1_CHAIN_HIATUS_TOTAL_SPAN_S
            and (first[0], last[0]) == LEFT_THRUST_R1_CHAIN_ENDPOINT_PAIR
            # The only admitted source trace begins during the actual R1-1
            # Attack interval. This bounds lifecycle coverage; it does not
            # reconstruct a hit time or claim an input created the successor.
            and 13 / 30 - 1e-4 <= first[1] <= 17 / 30 + 1e-4
            and last[1] <= dt + 1 / 30 + 1e-9
            and all(s.get(key) == first[0] for s in slots[:-1] for key in ("animation_a", "animation_b"))
            and all(slots[-1].get(key) == last[0] for key in ("animation_a", "animation_b"))
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows)
            and all(finite(s.get("animation_speed")) and abs(s["animation_speed"] - 1.) <= 1e-4
                    for s in slots))
        if left_thrust_r1_chain:
            # This exact public R1-1 -> R1-2 chain keeps all generic source,
            # actor, continuity and table-scope checks above. Missing rows
            # retain missing internal phases; they cannot establish damage,
            # input ownership, an Attack observation, or terminal completion.
            return "public_left_thrust_r1_chain_hiatus_phase_unknown", None
        if any(s.get(key) in COMMON_NONATTACK_ADDED_CLOCK_IDS | UNNAMED_NONATTACK_ADDED_CLOCK_IDS
               for s in slots[1:-1] for key in ("animation_a", "animation_b")):
            # Outside the separately certified melee/hurt handovers above, new
            # lifecycle IDs cover actual reliable observations/endpoints only.
            # The generic one-row public-only exception does not expand.
            return None, "common_lifecycle_public_clock_hiatus_not_verified"
        crouch_sprint_turn_complete = (
            not any(identity in CROUCH_SPRINT_TURN_PUBLIC_IDS for identity in identities)
            or all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                   for item in rows))
        if not crouch_sprint_turn_complete:
            return None, "crouch_sprint_turn_requires_complete_HP_and_no_gap"
        first, last = clocks
        speeds = [s.get("animation_speed") for s in (slots[0], slots[-1])]
        dt = after["at"] - before["at"]
        strict = (first[0] == last[0] and all(identity == first[0] for identity in identities)
                  and abs(first[2] - last[2]) <= 1e-5
                  and all(finite(speed) and .05 <= speed <= 4 for speed in speeds)
                  and abs(speeds[0] - speeds[1]) <= 1e-4 and last[1] >= first[1]
                  and abs((last[1] - first[1]) - dt * speeds[0]) <= 1 / 30 + .005)
        # Exact endpoint progression extends the original strict same-instance
        # proof across the bounded hiatus.  It does not synthesize a phase.
        if strict:
            return "strict_same_instance_clock_scope", None
        if not multirow:
            return "public_identity_scope_phase_unknown", None
        # The reliable preceding internal clock may already be walking while
        # its public A still names the previous reviewed melee animation.
        # Require nonattacking internal endpoints and all subsequent public
        # channels plus complete HP coverage for that asymmetric handover.
        nonattacking_after_predecessor = (
            first[0] in PUBLIC_HIATUS_SCOPE_IDS and last[0] in PUBLIC_HIATUS_SCOPE_IDS
            and all(s.get(key) in PUBLIC_HIATUS_SCOPE_IDS
                    for s in slots[1:] for key in ("animation_a", "animation_b"))
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows))
        public_hiatus = (len(missing) <= MAX_PUBLIC_CLOCK_HIATUS_ROWS
                         and missing[-1]["at"] - missing[0]["at"] <= MAX_PUBLIC_CLOCK_HIATUS_SPAN_S
                         and (all(identity in PUBLIC_HIATUS_SCOPE_IDS for identity in identities)
                              or nonattacking_after_predecessor))
        if public_hiatus and crouch_sprint_turn_complete:
            return "public_hiatus_scope_phase_unknown", None
        crouch_sprint_turn = (
            len(missing) <= MAX_CROUCH_SPRINT_TURN_HIATUS_ROWS
            and dt <= MAX_CROUCH_SPRINT_TURN_HIATUS_SPAN_S
            and (first[0], last[0]) == CROUCH_SPRINT_TURN_ENDPOINT_PAIR
            and all(identity in CROUCH_SPRINT_TURN_PUBLIC_IDS for identity in identities)
            and all(finite(s.get("animation_speed")) and abs(s["animation_speed"] - 1.) <= 1e-4
                    for s in slots))
        if crouch_sprint_turn:
            # Covers only this reviewed non-emitting lifecycle envelope. Neither
            # missing phase nor completion of a prior attack/death is inferred.
            return "public_crouch_sprint_turn_hiatus_phase_unknown", None
        direct_melee = (len(missing) <= MAX_DIRECT_MELEE_PUBLIC_HIATUS_ROWS
                        and missing[-1]["at"] - missing[0]["at"] <= MAX_DIRECT_MELEE_PUBLIC_HIATUS_SPAN_S
                        and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                                for item in rows)
                        and all(identity in ATTACK_SCOPE_IDS | PUBLIC_HIATUS_SCOPE_IDS for identity in identities))
        if direct_melee:
            # The fixed f27/critical scope has no admitted projectile or other
            # residual track (_scope_reason above). HP and later real idle
            # terminal evidence remain independently mandatory. A/B may carry
            # melee and movement simultaneously during the same handover;
            # scope permits both reviewed identities, never a guessed phase.
            return "public_direct_melee_scope_phase_unknown", None
        movement_melee_handover = (
            len(missing) <= MAX_MOVEMENT_MELEE_HIATUS_ROWS
            and dt <= MAX_MOVEMENT_MELEE_HIATUS_TOTAL_SPAN_S
            and first[0] in MOVEMENT_IDS and last[0] in MELEE_HURT_ATTACK_SOURCE_IDS
            and last[1] <= dt + 1 / 30 + 1e-9
            and all(identity == last[0] or identity in MOVEMENT_IDS for identity in identities)
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows)
            and all(finite(s.get("animation_speed")) and abs(s["animation_speed"] - 1.) <= 1e-4
                    for s in slots))
        if movement_melee_handover:
            # Public A/B may retain the same reviewed R1 during locomotion and
            # its next observed handover. Admit only that exact Attack ID; no
            # phase, same-ID instance identity or damage ownership is repaired.
            # HP and a later real terminal proof remain independent requirements.
            return "public_movement_single_melee_handover_phase_unknown", None
        jump_lifecycle = (
            len(missing) <= MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_ROWS
            and after["at"] - before["at"] <= MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_SPAN_S
            and first[0] in JUMP_LIFECYCLE_INTERNAL_IDS
            and last[0] in JUMP_LIFECYCLE_INTERNAL_IDS
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows)
            and all(s.get(key) in JUMP_LIFECYCLE_PUBLIC_IDS
                    for s in slots[1:] for key in ("animation_a", "animation_b")))
        if jump_lifecycle:
            # Public A/B identities establish only the reviewed jump lifecycle
            # envelope. The internal queue body and phase remain unknown; a
            # later real joint-idle/HP/input-release terminal proof is required.
            # Public A/B may show only Jump until a reviewed internal endpoint.
            # That endpoint scopes this finite lifecycle; it does NOT
            # retroactively label any missing row as an observed attack.
            # The first reliable internal Jump may still carry the preceding
            # finite movement/attack in public A. Its scope was checked above;
            # subsequent public observations must stay in the jump envelope.
            return "public_jump_lifecycle_hiatus_phase_unknown", None
        random_mobile_long_jump_terminal = (
            len(missing) <= MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_ROWS
            and after["at"] - before["at"] <= MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_SPAN_S
            and first[0] in RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_INTERNAL_ENTRY_IDS
            and last[0] in RANDOM_MOBILE_LONG_JUMP_NONATTACK_TERMINAL_IDS
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows)
            and all(s.get(key) in RANDOM_MOBILE_LONG_JUMP_PUBLIC_IDS
                    for s in slots[1:] for key in ("animation_a", "animation_b")))
        if random_mobile_long_jump_terminal:
            # This four-entry long-jump clause retains every generic jump-hole
            # quality/bound check. Its endpoints are static-reviewed no-attack
            # landing, movement, standing and hurt states; 27033040 may only
            # remain as its pre-existing reviewed public blend channel.
            return "public_random_mobile_long_jump_terminal_hiatus_phase_unknown", None
        common_nonattack_jump_endpoint = (
            first[0] in RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_INTERNAL_ENTRY_IDS
            and last[0] in COMMON_NONATTACK_LIFECYCLE_IDS
            and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False
                    for item in rows)
            and all(s.get(key) in RANDOM_MOBILE_LONG_JUMP_LIFECYCLE_PUBLIC_IDS
                    for s in slots[1:-1] for key in ("animation_a", "animation_b"))
            and all(slots[-1].get(key) in RANDOM_MOBILE_LONG_JUMP_PUBLIC_IDS | COMMON_NONATTACK_LIFECYCLE_IDS
                    for key in ("animation_a", "animation_b")))
        if common_nonattack_jump_endpoint:
            # Earlier shared checks already enforce <=16 missing rows, <=.75s,
            # <=75ms edges, actor identity and reliable clocks. New lifecycle
            # IDs are permitted only in the real endpoint observation; every
            # missing public channel remains in the old four-direction Jump.
            # This grants scope only, never an idle/death completion or phase.
            return "public_long_jump_common_nonattack_endpoint_phase_unknown", None
        return None, "multirow_public_identity_not_reviewed_nonattacking"

    def _coverage_gap(self, key, **record):
        if key not in self._coverage_gaps:
            self._coverage_gaps[key] = dict(key=key, **record)
            self.emit("lifecycle_coverage_gap_opened", **deepcopy(self._coverage_gaps[key]))

    def _has_irrecoverable_coverage_gap(self):
        """Whether a terminal coverage failure can no longer be resolved.

        A pending clock hole is deliberately not terminal merely because its
        current row lacks an internal clock.  It retains the existing bounded
        endpoint resolution path through the next reliable observation.  A
        completed failed hole, an ordinary unsupported identity, or a pending
        hole already beyond the largest admitted jump envelope cannot improve
        on a later row and may fail an alive settlement immediately.
        """
        active_pending = {record["key"]: record for record in self._coverage_pending.values()}
        for key in self._coverage_gaps:
            record = active_pending.get(key)
            if record is None:
                return True
            before, missing = record.get("before"), record.get("missing", [])
            if before is None or not missing:
                return True
            first, latest = missing[0], missing[-1]
            if (first["sequence"] != before["sequence"] + 1
                    or not 0 < first["at"] - before["at"] <= .075
                    or len(missing) > MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_ROWS
                    # A following endpoint must be strictly later than this
                    # missing row, so equality cannot still satisfy <= .75.
                    or latest["at"] - before["at"] >= MAX_JUMP_LIFECYCLE_PUBLIC_HIATUS_SPAN_S):
                return True
        return False

    def _terminal_public_death_attribution(self, record, rows, identity):
        """Scope an observed zero-HP public Death blend, never death completion.

        022 exposed 17043 in A while the reliable internal clock still described
        RUN; 041 exposed 17042 in A during a terminal clock hole. Their static
        Death tracks are non-emitting; a same-row, reliable HP zero event scopes
        these public blends only. 182 exposed that same event in the reliable
        BEFORE anchor, just before a refill/clock hole. Its complete bounded
        micro-HP interval can establish the earlier zero without a preceding
        animation row inside this hole record. The ordinary alive/internal
        identity whitelist and the original 60502/quiet/peer drain proof remain
        unchanged.  A Death label or low/refilled HP alone is not evidence.
        """
        if identity not in (17042, 17043) or record.get("actor") not in ACTORS:
            return False
        desc = self.frames.describe(identity)
        if (not desc.get("animation_known") or "Death" not in (desc.get("labels") or ())
                or any(desc.get(field) for field in ("attack_windows", "bullet_spawn_windows",
                    "bullet_spawn_history", "other_event_windows"))
                or any(label in (desc.get("labels") or ()) for label in ("Attack", "Bullet"))):
            return False
        actor = record["actor"]
        # This exception concerns a public blend only, never an unreviewed
        # internal animation, stale slot, or a different actor's death.
        if any(item["slot"].get("animation_internal_id") == identity
                or item["slot"].get("valid") is not True
                or not finite(item["slot"].get("sample_ended"))
                or not 0 <= item["at"] - item["slot"]["sample_ended"] <= .1 for item in rows):
            return False
        for index, item in enumerate(rows):
            slot = item["slot"]
            if identity not in (slot.get("animation_a"), slot.get("animation_b")):
                continue
            if actor not in item.get("zero_hp_observed_actors", ()):
                return False
            start, end = item.get("hp_micro_from_at"), item.get("hp_micro_through_at")
            maximum = slot.get("max_hp")
            if index == 0:
                # The anchor has no predecessor in this record. Do not invent
                # one or use its low/refilled main-slot HP as a substitute.
                # Trust only the existing complete micro interval's own
                # positive-old -> zero event, tied to this same actor/window.
                if (item is not record.get("before") or slot.get("animation_clock_observed") is not True
                        or not finite(maximum) or maximum <= 0
                        or any(row.get("hp_micro_complete") is not True or row.get("external_gap") is not False
                               or row["slot"].get("local_id") != slot.get("local_id")
                               or row["slot"].get("max_hp") != maximum
                               or not finite(row.get("hp_micro_from_at"))
                               or not finite(row.get("hp_micro_through_at"))
                               or abs(row["hp_micro_through_at"] - row["at"]) > 1e-6
                               or not 0 < row["hp_micro_through_at"] - row["hp_micro_from_at"] <= .075
                               for row in rows)
                        or any(abs(right["hp_micro_from_at"] - left["at"]) > 1e-6
                               for left, right in zip(rows, rows[1:]))):
                    return False
                if not any(event.get("actor") == actor and event.get("kind") == "damage"
                        and finite(event.get("old")) and 0 < event["old"] <= maximum
                        and event.get("new") == 0 and event.get("max_hp") == maximum
                        and event.get("identity") == slot.get("local_id")
                        and event.get("reliable_interval") is True and finite(event.get("at"))
                        and start < event["at"] <= end for event in item.get("hp_micro_events", ())):
                    return False
                continue
            previous = rows[index - 1]
            previous_hp = previous["slot"].get("hp")
            if (not finite(start) or not finite(end)
                    or abs(start - previous["at"]) > 1e-6 or abs(end - item["at"]) > 1e-6
                    or not finite(maximum) or maximum <= 0
                    or previous["slot"].get("max_hp") != maximum
                    or not finite(previous_hp) or not 0 < previous_hp <= maximum):
                return False
            if not any(event.get("actor") == actor and event.get("kind") == "damage"
                    and event.get("old") == previous_hp and event.get("new") == 0
                    and event.get("max_hp") == maximum and event.get("identity") == slot.get("local_id")
                    and event.get("reliable_interval") is True and finite(event.get("at"))
                    and start <= event["at"] <= end for event in item.get("hp_micro_events", ())):
                return False
        return True

    def _terminal_emission_attribution(self, record, rows, identity, desc):
        """A scoped source may await its independently tracked finite effect.

        Public source presence with missing phase arms the full certified life
        on every row and again on exit. Thus an unseen emission is retained,
        rather than a currently empty pending list being assumed sufficient.
        This only classifies historical phase debt; _terminal_proof still waits
        for clear effects, original deaths, HP coverage and paired releases.
        """
        from .emitted_effect_drain import EmittedEffectDrain, SOURCE_PARAMETERS
        manager = getattr(self, "full_tactic_manager", None)
        drain = getattr(manager, "emitted_effect_drain", None)
        if not isinstance(drain, EmittedEffectDrain) or identity not in drain.sources:
            return False
        bound = SOURCE_PARAMETERS[identity]
        windows = desc.get("bullet_spawn_windows") or ()
        if (desc.get("bullet_spawn_history") or desc.get("other_event_windows")
                or tuple((w.get("start_seconds"), w.get("end_seconds")) for w in windows)
                    != bound["spawn_windows_s"]):
            return False
        for window in windows:
            parameters = window.get("parameters") or {}
            if (parameters.get("resolved") is not True
                    or tuple(parameters.get("identifiers", ())) != (bound["bullet_id"],)
                    or parameters.get("child_identifiers")
                    or parameters.get("life_max_s") != bound["life_game_s"]):
                return False
        proof = drain.proof()
        coverage = proof.get("observation_coverage") or {}
        actor = record.get("actor")
        return (actor in ACTORS and proof.get("observation_valid") is True
            and coverage.get("continuous") is True
            and proof.get("sequence") == getattr(self, "_coverage_observed_sequence", None)
            and coverage["first_sequence"] <= rows[0]["sequence"]
            and coverage["through_sequence"] >= rows[-1]["sequence"]
            and coverage["actor_ids"][ACTORS.index(actor)] == rows[0]["slot"]["local_id"])

    def _terminal_coverage_partition(self):
        """Separate finite animation attribution debt from continuity faults.

        This does not resolve a clock hole or reconstruct its phase.  It only
        permits the existing quiet/death/effect drain proof to continue when
        every identity exposed around a completed hole is already in the
        verified finite scope and has no residual effect, or a certified finite
        emission ledger demonstrably observed that entire interval. The latter
        still cannot close until the separate effect proof is clear.
        """
        holes = {record.get("key"): record for record in self._coverage_clock_holes}
        attribution_only, blocking = {}, {}
        for key, gap in self._coverage_gaps.items():
            record = holes.get(key)
            if not isinstance(record, dict) or record.get("resolved") is not False:
                blocking[key] = gap; continue
            before, after, missing = record.get("before"), record.get("after"), record.get("missing")
            rows = ([before] if isinstance(before, dict) else []) + (missing if isinstance(missing, list) else []) + ([after] if isinstance(after, dict) else [])
            if not isinstance(before, dict) or not isinstance(after, dict) or not missing or len(rows) != len(missing) + 2:
                blocking[key] = gap; continue
            actor_ids = {item.get("slot", {}).get("local_id") for item in rows}
            continuous = (len(actor_ids) == 1 and None not in actor_ids
                and all(item.get("hp_micro_complete") is True and item.get("external_gap") is False for item in rows)
                and all(type(item.get("sequence")) is int and isinstance(item.get("at"), (int, float)) for item in rows)
                and all(right["sequence"] == left["sequence"] + 1 and 0 < right["at"] - left["at"] <= .075
                        for left, right in zip(rows, rows[1:])))
            identities = {item.get("slot", {}).get(field) for item in rows
                          for field in ("animation_a", "animation_b", "animation_internal_id")}
            identities.discard(None)
            finite_melee = continuous and identities and all(type(identity) is int and (
                self._scope_reason(identity) is None
                or self._terminal_public_death_attribution(record, rows, identity)) for identity in identities)
            if finite_melee:
                for identity in identities:
                    desc = self.frames.describe(identity)
                    labels = desc.get("labels") or ()
                    has_effect = (desc.get("bullet_spawn_windows") or desc.get("bullet_spawn_history")
                                  or desc.get("other_event_windows") or "Bullet" in labels)
                    if (not desc.get("animation_known") or (has_effect and not
                            self._terminal_emission_attribution(record, rows, identity, desc))):
                        finite_melee = False; break
            (attribution_only if finite_melee else blocking)[key] = gap
        return blocking, attribution_only

    def _observe_coverage(self, row):
        self._coverage_observed_sequence = row["sequence"]
        manager = getattr(self, "full_tactic_manager", None)
        drain = getattr(manager, "emitted_effect_drain", None)
        # Boundary proofs precede _frame: consume the current source row here,
        # not the preceding policy observation. _frame shares this same row.
        if drain is not None and not drain.has_observed(row):
            drain.observe(row)
        for actor, slot in zip(ACTORS, row["slots"]):
            observed = self._scope_observation(row, slot)
            identity = slot.get("animation_internal_id")
            if slot.get("animation_clock_observed") is not True or type(identity) is not int:
                record = self._coverage_pending.get(actor)
                if record is None:
                    key = f'unknown_internal_animation:{actor}:{row["sequence"]}'
                    record = dict(key=key, actor=actor, before=self._coverage_previous.get(actor), missing=[],
                                  resolved=False, method=None, after=None)
                    self._coverage_pending[actor] = record
                    self._coverage_clock_holes.append(record)
                    self._coverage_gap(key, actor=actor, sequence=row["sequence"], reason="clock_scope_pending",
                                       observation=observed)
                record["missing"].append(observed)
                continue
            self._seen_animation_ids.add(identity)
            reason = self._scope_reason(identity)
            if reason:
                self._coverage_gap(f"{reason}:{identity}", actor=actor, sequence=row["sequence"],
                                   reason=reason, observation=observed)
            pending = self._coverage_pending.pop(actor, None)
            if pending is not None:
                method, failure = self._clock_scope_resolution(pending, observed)
                pending.update(after=observed, resolved=method is not None, method=method, unresolved_reason=failure,
                    scope_evidence_sha256=SCOPE_EVIDENCE_SHA256, original_phase_replaced=False)
                if method is not None:
                    self._coverage_gaps.pop(pending["key"], None)
                else:
                    self._coverage_gaps[pending["key"]]["reason"] = failure
                self.emit("lifecycle_clock_scope_resolved" if method else "lifecycle_clock_scope_unresolved",
                          **deepcopy(pending))
            self._coverage_previous[actor] = observed

    def stop(self, reason):
        try:
            self._stop_diagnostics(reason)
        finally:
            # Journal failure must never skip local release and peer lease stop.
            try:
                super().stop(reason)
            finally:
                if getattr(self, "full_tactic_manager", None) is not None:
                    self.full_tactic_manager.reset()

    def _stop_diagnostics(self, reason):
        self._cancel_learner_recovery('stop:' + str(reason))
        self._roll_input_commitment = None
        tracker = getattr(self, "tactic_confirmation", None)
        if tracker is not None:
            self._record_tactic_confirmation_events((tracker.clear(reason="stop:" + str(reason)),))
        if getattr(self, "light_wait", None) is not None and self.light_wait.enabled:
            current = getattr(self, "current", None)
            self._record_light_wait_events((self.light_wait.clear(
                now=None if current is None else current.sampled_at, reason="stop:" + reason),))
        if hasattr(self, "_alive_settlement_privilege"):
            self._alive_settlement_privilege = False
        if hasattr(self, "_start_cancelled"):
            self._start_cancelled.set()
        if getattr(self, "_arm_future", None) is not None:
            self._cleanup_emit("start_arm_stop_state", reason=reason,
                future_done=self._arm_future.done(), cancel_succeeded=self._arm_future.cancel(),
                network_write_retracted=False)
        if getattr(self, "_commit_future", None) is not None:
            # Best effort only; Future.cancel is false once dispatch started.
            self._cleanup_emit("start_commit_stop_state", reason=reason,
                future_done=self._commit_future.done(), cancel_succeeded=self._commit_future.cancel(),
                network_write_retracted=False)
        if hasattr(self, "_coverage_gaps") and not self._coverage_stop_saved:
            self._coverage_stop_saved = True
            self._cleanup_emit("D_coverage_stop_diagnostics", reason=reason,
                permanent_or_unresolved_gaps=deepcopy(self._coverage_gaps),
                clock_holes=deepcopy(self._coverage_clock_holes),
                observed_animation_ids=sorted(self._seen_animation_ids), scope_evidence_sha256=SCOPE_EVIDENCE_SHA256)
    def _observe_deaths(self, row, pending_dead):
        completed = {}
        for index, (actor, dead) in enumerate(zip(ACTORS, pending_dead)):
            if not dead:
                continue
            slot = row["slots"][index]
            track = self._death_instances.setdefault(actor, dict(first_sequence=row["sequence"],
                phases=0, max_phase=-1., duration=None, previous_phase=None, complete_ref=None))
            clock = _clock(slot, row["read_ended"], allow_end=True)
            if clock and clock[0] == DEATH:
                _, phase, duration = clock
                if (track["previous_phase"] is not None and phase + .075 < track["previous_phase"]
                        or track["duration"] is not None and abs(duration - track["duration"]) > .1):
                    raise ExternalInterruption("D_death_animation_instance_restarted:" + actor)
                if phase != track["previous_phase"]:
                    track["phases"] += 1
                track.update(previous_phase=phase, max_phase=max(phase, track["max_phase"]), duration=duration,
                             last_sequence=row["sequence"], complete_ref=None)
            clear = (clock is not None and clock[0] != DEATH
                     and DEATH not in (slot.get("animation_a"), slot.get("animation_b")))
            # Observe phase near its own measured duration, then all channels exit;
            # no fixed six-second timer, and a transient A/B idle cannot close.
            if (clear and track["phases"] >= 2 and track["duration"] is not None
                    and track["duration"] - track["max_phase"] <= .075 + 1 / 30):
                if track["complete_ref"] is None:
                    track["complete_ref"] = f'learner/samples.jsonl:{actor}:death_exit:{row["sequence"]}'
                completed[actor] = track["complete_ref"]
            elif actor == "enemy" and track["phases"] >= 2 and track["duration"] is not None:
                # Network replicas can leave60502 before their displayed phase
                # reaches its duration. Require actual near-end samples and an
                # exit on the actor's own node; do not extrapolate the local clock.
                from .owner_death_completion import prove_owner_exit
                evidence = track.get("owner_exit_evidence")
                if evidence is None:
                    evidence = prove_owner_exit(self._peer_history, run_id=self.run_id,
                        round_id=self.partner.round, local_now=row["read_ended"],
                        duration=track["duration"], quiet_ids=FINAL_QUIET_POSE_IDS,
                        expected_dead_slots={1-i for i, dead in enumerate(pending_dead) if dead})
                    if evidence is not None:
                        track["owner_exit_evidence"] = evidence
                        self.emit("peer_owner_death_exit_observed", evidence=evidence,
                                  local_death_track=deepcopy(track), local_sequence=row["sequence"])
                if evidence is not None and clear:
                    completed[actor] = evidence["proof_id"]
        return completed

    def _terminal_proof(self, row, frame, pending_dead):
        completed = self._observe_deaths(row, pending_dead)
        local = self._local_quiet or {}
        if (local.get('release_pending') or row['input'].get('release_in_flight')
                or local.get('scheduled_release') and row['read_ended'] < local['at']):
            # Keep the real HP and death samples, never close on a pending
            # release or a row captured before the observed OS receipt.
            return None
        worker = getattr(self.local, 'worker', None)
        if getattr(self.local, 'operation', None) == 'relock' and worker is not None and worker.is_alive():
            # Input gates are already revoked, but a cancelled legacy scanner
            # must exit before any next-round maintenance may take ownership.
            return None
        finite_alive = getattr(self, "_time_limit_requested", False) and not any(pending_dead)
        if not self._tail_active or not (any(pending_dead) or finite_alive):
            return None
        if self._drain_future is not None and self._drain_future.done():
            self._drain_seq = self._drain_future.result()  # command written, NOT executed
        blocking_coverage, attribution_only = self._terminal_coverage_partition()
        if self._drain_seq is None or len(completed) != sum(pending_dead) or blocking_coverage:
            return None
        manager = getattr(self, "full_tactic_manager", None)
        emitted_effect_proof = manager.emitted_effect_proof() if manager is not None else None
        if emitted_effect_proof is not None and not emitted_effect_proof['clear']:
            return None
        mobile_release = bool(finite_alive and self._can_control_in_tail() and self.mobility_mode)
        # Mobile defense must first release its own movement once the peer's
        # committed melee has ended. This is NOT a terminal proof: the next
        # rows still require both actors idle and the peer's full HP receipt.
        quiet_slots = row["slots"][1:] if mobile_release else row["slots"]
        # Current fixed melee scope: both current internal animations and A/B
        # must be standing/crouching idle after every original death instance exited. This is an
        # explicit restricted coverage claim, not projectile lifetime inference.
        if any(_clock(s, row["read_ended"]) is None or any(identity not in FINAL_QUIET_POSE_IDS for identity in
               (s.get("animation_a"), s.get("animation_b"), s.get("animation_internal_id")))
               for s in quiet_slots):
            return None
        self._peer_snapshot()
        candidates = [(at, s) for at, s in self._peer_history if 0 <= row["read_ended"] - at <= .75]
        if not candidates:
            return None
        received, status = candidates[-1]
        drain = status.get("drain") or {}
        terminal = status.get("terminal") or {}
        remote_row = status.get("latest_observation") or {}
        remote_sequence = status.get("latest_observation_sequence")
        remote_read, remote_publish = remote_row.get("read_ended"), status.get("updated_monotonic")
        remote_slots = remote_row.get("slots")
        remote_dead = {1 - i for i in terminal.get("dead_slots", []) if i in (0, 1)}
        expected_dead = {i for i, dead in enumerate(pending_dead) if dead}
        if (not self._same_round(status) or status.get("last_processed_seq", -1) < self._drain_seq
                or status.get("phase") != "death_draining" or status.get("require_terminal_receipt") is not True
                or status.get("inputs_disabled") is not True or status.get("maintenance_disabled") is not True
                or (not mobile_release and status.get("boundary_complete" if finite_alive else "death_complete") is not True)
                or not _quiet(status.get("runtime"))
                or status.get("os_keys") != [] or not status.get("drain_proof_id")
                or drain.get("run_id") != self.run_id or drain.get("round_id") != self.partner.round
                or status.get("node_id") != "partner" or drain.get("node_id") != "partner"
                or drain.get("proof_id") != status.get("drain_proof_id")
                or drain.get("queue_cancellation") != "runtime.pause_policy_completed"
                or type(remote_sequence) is not int or remote_sequence < 0
                or remote_row.get("sequence") != remote_sequence
                or type(drain.get("observation_sequence")) is not int
                or remote_sequence < drain["observation_sequence"]
                or not finite(remote_read) or not finite(remote_publish)
                # Both of these clocks belong to the REMOTE machine.
                or not 0 <= remote_publish - remote_read <= .1
                or not isinstance(remote_slots, list) or len(remote_slots) != 2
                or any(_clock(s, remote_read) is None or any(identity not in FINAL_QUIET_POSE_IDS for identity in
                       (s.get("animation_a"), s.get("animation_b"), s.get("animation_internal_id")))
                       for s in (remote_slots[:1] if mobile_release else remote_slots))
                # A second remote death not yet visible locally is unresolved;
                # it must not be swallowed by a one-sided final win proof.
                or terminal.get("kind") != ("time_limit" if finite_alive else "death") or expected_dead != remote_dead):
            return None
        if self._can_control_in_tail():
            # The peer is already silent and this exact local row proved idle.
            # Release only now, then require a following observed row before a
            # time-limit proof can close the original-life HP chain.
            self._end_alive_settlement("D_final_alive_settlement_release")
            return None
        if not _quiet(row["input"]) or not _quiet(self.local.runtime.snapshot()):
            raise ExternalInterruption("D_inputs_reenabled_during_tail")
        local = self._local_quiet
        if row["read_ended"] - local["at"] > .1:
            self._local_quiet = self.local.quiesce_inputs("D_final_release_refresh")
            self.emit("local_inputs_quiesced", proof=self._local_quiet, round_id=self.partner.round)
            return None  # OS observation happened after this row; use a real next row.
        if not (0 <= row["read_ended"] - local["at"] <= .1 and local.get("inputs_quiet") is True
                and _quiet(local.get("runtime")) and local.get("os_keys") == []
                and local.get("maintenance_inputs_permitted") is False and not local.get("maintenance_held")):
            return None
        proof_id = f'{self.episode_id}:drain_complete:{row["sequence"]}'
        if attribution_only:
            for key in attribution_only:
                self._coverage_gaps.pop(key, None)
            self.emit("terminal_animation_attribution_unknown",
                gaps=deepcopy(attribution_only), terminal_observation_ref=frame.observation_ref,
                phase_reconstructed=False, masks_recomputed=False, HP_continues=True)
        self.emit("drain_proof_evidence", proof_id=proof_id, observation_ref=frame.observation_ref,
            peer_received_at=received, peer_status=status, local_release=local,
            death_instances=deepcopy(self._death_instances), attack_coverage=self.threat_coverage_id,
            observed_animation_ids=sorted(self._seen_animation_ids), emitted_effect_proof=emitted_effect_proof)
        return DrainProof(proof_id, self.episode_id, frame.sampled_at,
            {"learner": local["proof_id"], "partner": status["drain_proof_id"]}, completed,
            self.threat_coverage_id, proof_id + (":full_tactic_effects_clear" if getattr(self,"full_tactics",False)
                else ":fixed_melee_clear"), sample_id=frame.sample_id)

    def step(self, action):
        try:
            return self._step(action)
        except BaseException:
            self.stop("D_step_interrupted")
            raise

    def _human_missed_decision(self):
        """Cancel a late human-evaluation proposal before any controller mutation."""
        if not getattr(self, 'frozen_human_handoff', False):
            return None
        if (self.opponent_style != 'human335_v1' or self.training_opponent_index is not None
                or not self.local.sampler.human_handoff):
            raise ExternalInterruption('D_frozen_human_handoff_scope_mismatch')
        if (self.ledger.draining or self._learner_recovery is not None
                or not self.local.row['input']['enabled']):
            return None
        sequence = self.local.row['sequence']
        cutoff = self.local.sampler.human_dispatch_cutoff(sequence)
        if cutoff is None:
            return None
        next_sequence, ended, checked = cutoff
        return FrozenHumanMiss(self.sample.action_id, sequence, next_sequence, ended, checked)

    def submit_sampled_action(self, action):
        """Dispatch one recorded choice without sampling or advancing game time.

        Shared by learner transitions and the local frozen full-policy peer.
        The caller owns fresh observation, lifecycle, and the sole runtime.
        """
        if not self.active or self.sample is None:
            raise RuntimeError("step needs exact policy sampling record")
        if tuple(int(v) for v in action) != self.sample.sampled_action:
            raise RuntimeError("sample label changed")
        self._poll_start_commit()
        self._remote_notice()
        direction, sprint, tactic = self.sample.sampled_action
        full_tactics = getattr(self, "full_tactics", False)
        light_wait = getattr(self, "light_wait", None)
        wait_light = not full_tactics and tactic == 3
        allowed_tactics = range(self.full_tactic_manager.tactic_count) if full_tactics else (0, 1, 2, 3)
        if ((sprint != 0 and not self.mobility_mode) or tactic not in allowed_tactics
                or (wait_light and (light_wait is None or not light_wait.enabled
                                    or not bool(self.sample.actual_mask[15])))
                or (not self.attacks_enabled and (tactic in ATTACK_TACTICS if full_tactics else tactic == 2))
                or (getattr(self, "control_profile", "standard") == "movement_defense" and tactic == 1)):
            raise ExternalInterruption("D_action_not_in_opened_action_set")
        physical_tactic = 0 if wait_light else tactic
        tail_before = self._tail_active
        live_tail_before = self._can_control_in_tail()
        rolling_roll_request_cost_cancelled_by_notice = False
        self._frozen_human_miss = self._human_missed_decision()
        if self._frozen_human_miss is not None:
            if getattr(self, "roll_turn_option", None) is not None:
                self.roll_turn_option.reset()
            # No cadence, roll primitive, deferred prefix, confirmation or key
            # request for this proposal. The normal strict tick must still
            # deliver precisely the row that closed the dispatch window.
            self.episode_stats['cancelled_sampled_actions'] += 1
            self.episode_stats['frozen_human_misses'] = self.episode_stats.get('frozen_human_misses', 0) + 1
            self.emit('frozen_human_missed_decision', **asdict(self._frozen_human_miss),
                      sampled_action=self.sample.sampled_action, sampled_at=self.sample.sampled_at,
                      trainable=False)
            return tail_before, False
        if live_tail_before:
            self.episode_stats["post_horizon_defense_steps"] = (
                self.episode_stats.get("post_horizon_defense_steps", 0) + 1)
        elif self._learner_recovery is not None:
            self.episode_stats['maintenance_steps'] = self.episode_stats.get('maintenance_steps', 0) + 1
        else:
            self.episode_stats["drain_steps" if tail_before else "controllable_steps"] += 1
        self.episode_stats["controllable_tactic_decisions"] += int(sum(self.sample.actual_mask[12:]) > 1)
        if ((getattr(self, 'candidate_diagnostics', None) or {}).get('chain_observation_only_animation')
                and self.sample.actual_mask[14]):
            key = 'chain_observation_light_available_steps'
            self.episode_stats[key] = self.episode_stats.get(key, 0) + 1
            key = 'chain_observation_light_selected_steps'
            self.episode_stats[key] = self.episode_stats.get(key, 0) + int(tactic == 2)
        if not tail_before:
            for key, yes in (("move_requests", direction != 0), ("sprint_hold_requests", sprint == 1),
                             ("sprint_release_requests", sprint == 2)):
                self.episode_stats[key] = self.episode_stats.get(key, 0) + int(yes)
        if live_tail_before and (tactic not in (0, 1) or
                                (not self.mobility_mode and (direction != 0 or sprint != 0))):
            raise ExternalInterruption("D_alive_settlement_requires_None_or_Roll")
        if not tail_before or live_tail_before:
            submitted_at = time.perf_counter()
            # New tactical slots retain their original labels all the way to
            # the executor. The legacy roll helper owns only direction here.
            primitive_tactic = physical_tactic if physical_tactic < 4 else 0
            decision = self.roll_primitive.resolve(direction, primitive_tactic, now=submitted_at,
                neutral_roll_direction=(self.sprint_turn_guard.neutral_roll_direction()
                                        if self.sprint_guarded_neutral_roll else None))
            commitment = self._roll_input_commitment
            execution_direction = decision.direction if commitment is None else commitment["direction"]
            disabled_start = (self._learner_recovery is not None
                or not self.local.row.get('input', {}).get('enabled')
                or not self.local.runtime.snapshot().get("enabled"))
            manager=getattr(self,'full_tactic_manager',None)
            if disabled_start:
                if self.sample.sampled_action != (0, 0, 0) or sum(self.sample.actual_mask) != 3:
                    self.emit('control_disabled_after_sampling', action_id=self.sample.action_id,
                        sampled_action=self.sample.sampled_action,
                        runtime_fault=self.local.runtime.snapshot().get('fault_reason'),
                        observation_input_enabled=self.local.row.get('input',{}).get('enabled'),
                        no_action_submitted=True)
                    raise ExternalInterruption("D_disabled_step_requires_unique_None")
                self.emit("maintenance_None_transition" if self._learner_recovery is not None
                          else "start_disabled_None_transition", action_id=self.sample.action_id,
                          actual_request_submitted=False, HP_continues=True)
            else:
                if self.mobility_mode:
                    self.cadence.consume(self.sample.sampled_action, self.current.sampled_at,
                        allow_guarded_direction_stop=self._sample_turn_stop_source == self.sample.from_sample_id)
                guard_roll_source = None
                if physical_tactic == 1 and self.roll_timing_gate:
                    proof = self._roll_timing_proof or {}
                    if proof.get('sample_id') != self.sample.from_sample_id:
                        raise RuntimeError('guarded Roll source differs from sampled observation')
                    guard_roll_source = proof.get('guarded_roll_source')
                manager=getattr(self,'full_tactic_manager',None)
                option=getattr(manager,'guard_reset_option',None)
                execution_sprint=sprint
                turn = getattr(self, "roll_turn_option", None)
                if turn is not None and turn.release_due(self, self.sample, execution_direction):
                    # Only the previously sampled option owns the release.
                    # The regular sprint cadence still enforces its full dwell.
                    execution_sprint = 2
                if option is not None and physical_tactic==10:
                    if not option.entry()['allowed']:
                        raise RuntimeError('Guard reset entry source changed')
                    if option.deferred_intent:
                        # Store the sampled option and probability unchanged;
                        # physical Guard is dispatched only at its real gate.
                        physical_tactic=0
                    else:
                        execution_direction=1;execution_sprint=1
                        # Explicit technique prefix, not a relabelled PPO action.
                        # Subsequent restricted samples must use its actual W.
                        self.cadence.direction=1
                guard_reset_source=(manager.sampled_guard_reset_source(self.sample)
                    if manager is not None and physical_tactic==2 else None)
                if (physical_tactic==2 and option is not None and option.active
                        and 'guard_direction' in option.active
                        and (guard_reset_source is None or execution_direction!=option.guard_direction)):
                    raise RuntimeError('directional Guard reset Light differs from its accepted prefix')
                stop_light_source = (getattr(self, '_punish_light_source', None)
                    if (execution_direction, sprint, physical_tactic) == (0,0,2) else None)
                deferred_prefix=bool(option is not None and option.dispatch_prefix(self.sample,submitted_at))
                if deferred_prefix:
                    # This is execution of the earlier accepted Guard option;
                    # the current saved sample remains the unique tactic None.
                    execution_direction=option.guard_direction; execution_sprint=1; physical_tactic=10
                else:
                    self.local.runtime.submit(ActionRequest(self.sample.action_id, direction=execution_direction, sprint=execution_sprint,
                        tactic=physical_tactic, policy_version=str(self.policy_version), sampled_log_prob=self.sample.log_probability,
                        guard_roll_walk_source=guard_roll_source,guard_reset_light_source=guard_reset_source,
                        stop_light_source=stop_light_source))
                tracker = getattr(self, "tactic_confirmation", None)
                if tracker is not None and physical_tactic in (1, 2):
                    if physical_tactic == 1:
                        self._roll_input_commitment = dict(action_id=self.sample.action_id,
                            sampled_direction=direction, direction=execution_direction, submitted_at=submitted_at)
                    binding = getattr(self, "_action_candidate_bindings", {}).get(
                        "roll" if physical_tactic == 1 else "light")
                    target = binding.animation_id if binding is not None and binding.verified else None
                    if guard_reset_source is not None:target=27032000
                    if stop_light_source is not None:target=27032000
                    self._record_tactic_confirmation_events((tracker.submit(self.sample.action_id, physical_tactic,
                        self.local.row["slots"][0], self.current.sampled_at, submitted_at,
                        expected_animation_id=target),))
                if full_tactics:
                    self.full_tactic_manager.submit(self.sample, submitted_at)
            if not disabled_start and self._start_barrier is not None and self._start_barrier["first_submit_at"] is None:
                self._start_barrier.update(first_submit_at=submitted_at,
                    first_submit_action_id=self.sample.action_id, first_submit_action=self.sample.sampled_action)
                self.emit("start_first_local_submit", start_barrier=deepcopy(self._start_barrier),
                          physical_key_evidence="learner/input_events.jsonl; submit is not key-down")
            self.emit("actuator_decision", action_id=self.sample.action_id, submitted_at=submitted_at,
                sampled_action=self.sample.sampled_action, log_probability=self.sample.log_probability,
                actual_mask=self.sample.actual_mask, actuator_version=self.roll_primitive.actuator_version,
                action_windows=getattr(self, "_action_window_proof", None),
                movement_feedback=(deepcopy(self.movement_feedback.last_proof)
                                   if self.movement_feedback is not None else None),
                far_forward_direction_gate=self.far_forward_gate.proof(),
                roll_input_commitment=deepcopy(self._roll_input_commitment),
                light_exhaustion_gate=deepcopy(self._light_exhaustion_proof),
                punish_light_opportunity=getattr(self, '_punish_light_opportunity', False),
                punish_light_exploration_strength=getattr(self, '_punish_light_exploration_strength', 0.),
                post_hit_movement_exploration=getattr(self, '_post_hit_movement_exploration', False),
                running_heavy_hit_reset_exploration=getattr(self, '_running_heavy_hit_reset_exploration', False),
                punish_light_source=deepcopy(getattr(self, '_punish_light_source', None)),
                free_stop_light_direction_option=self._free_stop_light_direction_ready(),
                physical_action=(execution_direction, execution_sprint if not disabled_start else sprint, physical_tactic),
                guard_reset_option_version=(manager.config.get('guard_reset_option_version') if manager is not None else None),
                primitive_direction_only=bool(full_tactics and physical_tactic >= 4),
                primitive_tactic_input=primitive_tactic,
                execution_direction_source=("guard_reset_direction_policy" if not disabled_start and deferred_prefix
                                            and option.direction_policy is not None else
                                            "unresolved_roll_direction_commitment" if commitment is not None
                                            else "roll_primitive"),
                wait_light_mapping=(dict(sampled_tactic=3, physical_tactic=0,
                                         no_new_physical_key=True) if wait_light else None),
                primitive=decision.as_dict())
            if wait_light:
                self.episode_stats["light_wait_requests"] = self.episode_stats.get("light_wait_requests", 0) + 1
            if physical_tactic:
                self.last_tactic = ('blue_flask' if physical_tactic==15 else FULL_TACTICS[physical_tactic]) if full_tactics else ("none", "roll", "light")[physical_tactic]
                self.last_action_at = self.sample.sampled_at
                key = self.last_tactic + "_requests"
                self.episode_stats[key] = self.episode_stats.get(key, 0) + 1
        elif self.sample.sampled_action != (0, 0, 0) or sum(self.sample.actual_mask) != 3:
            # Notification raced sampling. Preserve its real label/probability,
            # audit cancellation, then the NEXT sample receives unique None.
            self.episode_stats["cancelled_sampled_actions"] += 1
            self.emit("sampled_request_cancelled_by_notice", action_id=self.sample.action_id,
                      sampled_action=self.sample.sampled_action, log_probability=self.sample.log_probability)
            if self._sample_frame_wait_proof is not None:
                self._sample_frame_wait_proof.update(eligible=False, cost=0.,
                    reason="sampled_request_cancelled_by_notice")
            if self._sample_rolling_roll_request_cost_proof is not None:
                from .rolling_roll_request_cost import cancelled
                self._sample_rolling_roll_request_cost_proof = cancelled(self._sample_rolling_roll_request_cost_proof)
                rolling_roll_request_cost_cancelled_by_notice = True
        return tail_before, rolling_roll_request_cost_cancelled_by_notice

    def _step(self, action):
        # In-memory stamps only: diagnose scheduler/serialization/IO stalls
        # without adding another synchronous write to the control path.
        timing = self.step_build_timing = {"started_at": time.perf_counter()}
        preference_before = None
        if (self.far_distance_cost_hp_per_second or self.attack_whiff_cost_hp
                or self.ledger.reward_config.spacing_band_cost_hp_per_second
                or self.ledger.reward_config.damage_reward_shaping is not None):
            from .combat_preference_context import from_row
            preference_before = from_row(self.local.row, self.ledger.current)
        tail_before, rolling_roll_request_cost_cancelled_by_notice = self.submit_sampled_action(action)
        timing["tick_entered_at"] = time.perf_counter()
        row = self._tick(strict=True)
        timing.update(tick_returned_at=time.perf_counter(), source_sequence=row["sequence"],
                      source_at=row["read_ended"])
        timing["local_tick"] = dict(getattr(self.local, "last_tick_timing", {}) or {})
        self.step_count += 1
        frame = self._combat_frame(row)
        pending_dead = tuple(old or now for old, now in zip(self.ledger.dead_latched, frame.dead))
        # Scope observations belong to this sampled interval. A one-row
        # pending clock hole may still resolve on the next reliable row, so
        # only a gap that is already irreversible may abort alive settlement.
        # Keep this interval in the ledger before that external interruption.
        self._observe_coverage(row)
        timing["coverage_completed_at"] = time.perf_counter()
        horizon_reached = self.defense_mode and row["read_ended"] >= self.first_at + self.defense_seconds
        alive_settlement_scope_incomplete = self._has_irrecoverable_coverage_gap() and (
            self._can_control_in_tail() or (
                not any(pending_dead) and horizon_reached and self.defense_live_settlement
                and self.control_profile in {"roll_defense", "joint_defense"}))
        if any(pending_dead):
            self._begin_drain("local_original_death")
        elif horizon_reached and not alive_settlement_scope_incomplete:
            self._begin_drain("time_limit")
        if (self._tail_active and self._tail_started_at is not None
                and row["read_ended"] - self._tail_started_at > self.max_tail_s):
            raise ExternalInterruption("D_quiet_tail_timeout")
        proof = self._terminal_proof(row, frame, pending_dead)
        timing["terminal_proof_completed_at"] = time.perf_counter()
        finite_end = proof is not None and self._time_limit_requested and not any(pending_dead)
        preference = ({"frame_wait_cost_proof": self._sample_frame_wait_proof}
                      if self.frame_wait_cost_per_second else {})
        if self.rolling_roll_request_cost:
            preference["rolling_roll_request_cost_proof"] = self._sample_rolling_roll_request_cost_proof
            preference["rolling_roll_request_cost_cancelled_by_notice"] = rolling_roll_request_cost_cancelled_by_notice
            preference["rolling_roll_request_cost_frames"] = self.frames
        timing["ledger_entered_at"] = time.perf_counter()
        missed = getattr(self, '_frozen_human_miss', None)
        jitter = row.get('frozen_human_jitter')
        if jitter is not None:
            preference['frozen_human_jitter'] = jitter
            self.episode_stats['frozen_human_jitters'] = self.episode_stats.get('frozen_human_jitters',0)+1
            self.emit('frozen_human_jitter', **jitter, action_id=self.sample.action_id)
        if missed is not None:
            preference['frozen_human_miss'] = missed
        if (self.far_distance_cost_hp_per_second or self.attack_whiff_cost_hp
                or self.ledger.reward_config.spacing_band_cost_hp_per_second
                or self.ledger.reward_config.damage_reward_shaping is not None):
            preference['combat_preference_context'] = dict(before=preference_before,
                after=from_row(row, frame), frames=self.frames,
                confirmed_lights=tuple(self._combat_pref_confirmations))
            if getattr(self, "full_tactic_manager", None) is not None:
                preference['combat_preference_context'].update(self.full_tactic_manager.preference_context())
        transition = self.ledger.record(self.sample, frame, drain_proof=proof,
                                        boundary="time_limit" if finite_end else None,
                                        time_limit_is_terminal=finite_end and self.defense_mode, **preference)
        self._combat_pref_confirmations.clear()
        if getattr(self, "full_tactic_manager", None) is not None:
            self.full_tactic_manager.clear_preference_confirmations()
        timing["ledger_completed_at"] = time.perf_counter()
        self.sample = None
        self._sample_frame_wait_proof = None
        self._sample_rolling_roll_request_cost_proof = None
        if not transition.trainable and ((missed is None and jitter is None) or transition.interruption_reason is not None
                                         or transition.frozen_human_jitter != jitter
                                         or transition.frozen_human_miss != missed or transition.reward is None):
            raise ExternalInterruption(transition.interruption_reason)
        if alive_settlement_scope_incomplete:
            self.emit("alive_defense_settlement_scope_incomplete",
                      permanent_or_unresolved_gaps=deepcopy(self._coverage_gaps),
                      action_id=transition.action.action_id,
                      HP_continues=True)
            raise ExternalInterruption("D_alive_settlement_coverage_incomplete")
        terminal_blocking_gaps = self._terminal_coverage_partition()[0] if self._tail_active else {}
        if self._tail_active and any(
                hole["key"] in self._coverage_gaps and not hole["resolved"]
                and hole.get("after") is not None
                and _clock(hole["after"]["slot"], hole["after"]["at"], allow_end=True) is not None
                and hole["key"] in terminal_blocking_gaps for hole in self._coverage_clock_holes):
            # A real reliable endpoint already failed the fixed scope checks.
            # Waiting for idle cannot recover its unknown historical effects.
            # Preserve this HP edge and diagnostics, then stop in the safe tail;
            # an active hole with no endpoint still has its bounded retry path.
            self.emit("terminal_lifecycle_coverage_incomplete",
                      permanent_or_unresolved_gaps=deepcopy(self._coverage_gaps),
                      action_id=transition.action.action_id, HP_continues=True)
            raise ExternalInterruption("D_terminal_lifecycle_coverage_incomplete")
        self.episode_stats['turn_stumble_onsets'] = self.episode_stats.get('turn_stumble_onsets', 0) + int(transition.turn_stumble_onset_proof is not None)
        self.episode_stats['turn_stumble_cost_total'] = self.episode_stats.get('turn_stumble_cost_total', 0.) + transition.turn_stumble_onset_cost_applied
        self.episode_stats['guard_break_onsets'] = self.episode_stats.get('guard_break_onsets', 0) + int(transition.guard_break_onset_proof is not None)
        self.episode_stats['guard_break_cost_total'] = self.episode_stats.get('guard_break_cost_total', 0.) + transition.guard_break_cost_applied
        self.episode_stats['guard_break_equivalent_hp_total'] = self.episode_stats.get('guard_break_equivalent_hp_total', 0.) + transition.guard_break_equivalent_hp
        self.episode_stats['roll_request_cost_total'] = self.episode_stats.get('roll_request_cost_total', 0.) + transition.roll_request_cost_applied
        self.episode_stats['combat_preference_cost_total'] = self.episode_stats.get('combat_preference_cost_total',0.) + transition.combat_preference_cost_applied
        self.episode_stats['damage_reward_shaping_adjustment_total'] = self.episode_stats.get('damage_reward_shaping_adjustment_total',0.) + transition.damage_reward_shaping_adjustment
        for item in transition.damage_reward_shaping_audit:
            counts = self.episode_stats.setdefault('damage_reward_shaping_results', {})
            key = item['status'] + ':' + item.get('category', 'unknown')
            counts[key] = counts.get(key, 0) + 1
        for item in transition.combat_preference_audit:
            key = item['kind']+'_cost_total'
            self.episode_stats[key] = self.episode_stats.get(key,0.)-item['cost']
            if item['kind'] in ('light_whiff', 'attack_whiff') and item['status'] not in ('pending','bound'):
                counts=self.episode_stats.setdefault(item['kind'] + '_results',{})
                counts[item['status']]=counts.get(item['status'],0)+1
        if transition.rolling_roll_request_cost_proof is not None:
            self.episode_stats['rolling_roll_request_cost_total'] = self.episode_stats.get('rolling_roll_request_cost_total', 0.) + transition.rolling_roll_request_cost_applied
            self.episode_stats['rolling_roll_request_cost_requests'] = self.episode_stats.get('rolling_roll_request_cost_requests', 0) + int(transition.rolling_roll_request_cost_applied > 0)
            reasons = self.episode_stats.setdefault('rolling_roll_request_cost_reasons', {})
            reason = transition.rolling_roll_request_cost_proof['reason']
            reasons[reason] = reasons.get(reason, 0) + 1
        if transition.frame_wait_cost_proof is not None:
            self.episode_stats['frame_wait_cost_total'] = self.episode_stats.get('frame_wait_cost_total', 0.) + transition.frame_wait_cost_applied
            self.episode_stats['frame_wait_cost_requests'] = self.episode_stats.get('frame_wait_cost_requests', 0) + int(transition.frame_wait_cost_applied > 0)
            reasons = self.episode_stats.setdefault('frame_wait_cost_reasons', {})
            reason = transition.frame_wait_cost_proof['reason']
            reasons[reason] = reasons.get(reason, 0) + 1
        if self._remote_notice_at is not None:
            expired = any(not self.ledger.dead_latched[i] and row["read_ended"] - stamp > self.remote_confirmation_s
                          for i, stamp in self._remote_dead_notices.items())
            no_death = (not any(self.ledger.dead_latched)
                        and row["read_ended"] - self._remote_notice_at > self.remote_confirmation_s)
            if expired or no_death:
                raise ExternalInterruption("D_remote_death_not_confirmed_locally")
        if not self._tail_active and row["read_ended"] >= self.deadline:
            raise ExternalInterruption("D_round_external_fault_bound_reached")
        for event in transition.hp_events:
            if event.kind == "damage" and event.scope == "combat":
                self.episode_stats["damage_dealt" if event.actor == "enemy" else "damage_taken"] += event.amount
        self._observe_learner_lock(row)
        distance = self._distance(row)
        if not tail_before and finite(distance):
            self.episode_stats["distance_sum"] = self.episode_stats.get("distance_sum", 0.) + distance
            self.episode_stats["distance_samples"] = self.episode_stats.get("distance_samples", 0) + 1
            self.episode_stats["distance_over_3_steps"] = self.episode_stats.get("distance_over_3_steps", 0) + int(distance > 3.)
        timing["frame_entered_at"] = time.perf_counter()
        self.current = self._frame(row)
        if transition.terminated or transition.truncated:
            self._close_receipt(row, transition)
        return BoundaryStep(self.current, float(transition.reward), terminated=transition.terminated,
            truncated=transition.truncated, boundary_closed=transition.terminated or transition.truncated,
            info=dict(boundary_kind=transition.boundary_kind,
                      **({'frozen_human_miss': True} if missed is not None else {}),
                      round_phase=transition.round_phase, outcome=transition.outcome))

    def _close_receipt(self, row, transition):
        receipt = transition.drain_proof_id + ":terminal_receipt"
        # Ledger already settled the last continuous transition. Waiting here
        # cannot hide original-life combat: both inputs and effects were proved
        # quiet. Terminal frames need not be fresh when the VecEnv returns them.
        seq = self.partner.command("close_round", {"receipt_id": receipt, "boundary_kind": transition.boundary_kind})
        self._wait(lambda: self.partner.reached(seq, {"terminal"})
                   and self._same_round(self.partner.latest)
                   and self.partner.latest.get("final_receipt_id") == receipt, 5)
        self._final_receipt_id = receipt
        self.roll_primitive.clear("D_terminal_pause")
        self.local.pause()
        self.active, self.need_reset = False, True
        self.dead_slots = {i for i, dead in enumerate(transition.dead_latched) if dead}
        self.local.death_seen.update(self.dead_slots)
        self.episode_stats.update(steps=self.step_count, ended_at=row["read_ended"], outcome=transition.outcome,
            terminal=transition.terminated, truncated=transition.truncated,
            boundary_kind=transition.boundary_kind,
            distance_final=self._distance(row), final_hp=[s["hp"] for s in row["slots"]],
            drain_seconds=row["read_ended"] - (self.ledger.first_death_at
                if self.ledger.first_death_at is not None else self._tail_started_at),
            final_receipt_id=receipt, drain_proof_id=transition.drain_proof_id)
        self._start_pump()
        if getattr(self,'paired_manifest',None) and self.training_opponent_index is not None:
            from .paired_rollout import receive
            self.episode_stats['peer_rollout'] = receive(self,transition,receipt)
        self.episodes.append(self.episode_stats.copy())
        with (self.output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(self.episode_stats, ensure_ascii=False) + "\n")
        self.emit("episode_closed", **self.episode_stats)
