"""Conservative observed-context Light identities, enabled only by explicit opt-in.

Every support cell is a closed set of *current* observables: reliable source
animation, phase, and exact physically held keys.  It identifies only the
observed next animation.  It does not decide action legality, acceptance,
future direction, hit, damage, reward, masks, or action selection.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
import hashlib
import json
import math

from .observation_runtime import CandidateBinding, ControlObservation


VERSION = "observed-context-light-identities-v1"
EVIDENCE = "runs/analysis/symmetric_combat_001/light_candidate_mapping_gap_001/evidence.json"
EVIDENCE_SHA256 = "739d78ea3d1e645077fd4274e45b1fce2773084d2d57a1fb8db7310472c0e324"
PHASE_TOLERANCE_S = 1e-4


@dataclass(frozen=True)
class ObservedLightSupport:
    source: int
    target: int
    held: frozenset[str]
    phase_min_s: float
    phase_max_s: float
    observations: int
    context: str


def _support(source, target, held, lo, hi, count, context):
    return ObservedLightSupport(source, target, frozenset(held), lo, hi, count, context)


# Cells require >=2 unique action_id -> one physical Light press -> one target
# onset, with no different target observed in that exact source/held cell.
# Ambiguous cells are intentionally absent (see AMBIGUOUS_EXCLUSIONS).
SUPPORTS = (
    # Earlier confirmed combo opportunities, including the new cancel gate.
    _support(27032000, 27032010, (), .5666643381, .6000198722, 4, "early_combo"),
    _support(27032000, 27032010, ("a", "s", "space"), .6499972939, .7166636586, 2, "early_combo"),
    _support(27032000, 27032010, ("d", "space"), .5833614469, .5999975204, 2, "early_combo"),
    _support(27032000, 27032010, ("d", "space", "w"), .5999975204, .8000145555, 8, "early_combo"),
    _support(27032000, 27032010, ("s", "space"), .5999975204, .7999966145, 4, "early_combo"),
    _support(27032000, 27032010, ("space",), .5666643381, .7500090599, 12, "early_combo"),
    _support(27032000, 27032010, ("w",), .7666634321, .8166632056, 2, "early_combo"),
    _support(27032010, 27032020, ("d", "space", "w"), .5166645646, .5833309293, 2, "early_combo"),

    # Hurt recovery cells. These are identities, not advice to attack while hit.
    _support(5000, 27032000, (), .1999992579, .2333324701, 3, "hurt_recovery"),
    _support(5000, 27032000, ("d", "space", "w"), .2166658640, .2833322585, 5, "hurt_recovery"),
    _support(5000, 27032000, ("space",), .1999992579, .2166658640, 3, "hurt_recovery"),
    _support(5001, 27032000, (), .1999992579, .2333324701, 4, "hurt_recovery"),
    _support(5001, 27032000, ("space",), .2499990761, .3666652441, 5, "hurt_recovery"),
    _support(5002, 27032000, (), .1999992579, .1999992579, 2, "hurt_recovery"),
    _support(5002, 27032000, ("d", "space", "w"), .2166697085, .2333324701, 2, "hurt_recovery"),
    _support(5002, 27032000, ("s", "space"), .2166658640, .3166654408, 2, "hurt_recovery"),
    _support(5002, 27032000, ("space",), .2333324701, .4166650474, 4, "hurt_recovery"),

    # Walk/run contexts whose exact held cell had one observed target identity.
    _support(10020110, 27032000, ("d", "space", "w"), 0., .1036667, 3, "locomotion"),
    _support(10020110, 27032000, ("space", "w"), 0., .687505, 14, "locomotion"),
    _support(10020111, 27032000, ("a", "s", "space"), .066666, .435236, 2, "locomotion"),
    _support(10020210, 27032200, ("a", "s", "space"), .063194, .579848, 4, "locomotion"),
    _support(10020210, 27032200, ("a", "space", "w"), .1, .150011, 2, "locomotion"),
    _support(10020210, 27032200, ("s", "space"), .046528, .204860, 2, "locomotion"),
)


AMBIGUOUS_EXCLUSIONS = (
    {"source": 10020210, "held": ["d", "space", "w"],
     "observed_targets": {27032200: 11, 27032000: 1}},
    {"source": 10020113, "held": ["d", "space", "w"],
     "observed_targets": {27032000: 4, 27032200: 1}},
    {"source": 27032000, "held": ["space", "w"],
     "observed_targets": {27032010: 1, 27032000: 1}},
    {"source": 27110, "held": "multiple",
     "observed_targets": {27032300: 13, 27032200: 1}},
)


@dataclass(frozen=True)
class ObservedLightResolution:
    binding: CandidateBinding
    diagnostics: dict


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


CHAIN_VERSION = "small_thrust_chain_candidate_observation_v1"
CHAIN_EVIDENCE = ("runs/training_desk/mirror_selfplay/learner_branches/range_recovery_1800/"
                  "chain_candidate_coverage_development.json")
CHAIN_SHA256 = "58fca3430a8385d97a38631bbfc1620f9f5559f0399a0b843897d1a933979550"
CHAIN_CATALOG = "9b9fb9cfe69a639518a23796405cefe6202eaeac32d239eefd68f982f856c638"


def load_chain_supports(root, config, catalog):
    version = config.get("chain_candidate_observation")
    if version is None:
        return ()
    if (version != CHAIN_VERSION or catalog != CHAIN_CATALOG
            or config.get("curriculum_tactic_scope") != "small_thrust_core_combat_v1"
            or config.get("evidence_sha256", {}).get(CHAIN_EVIDENCE) != CHAIN_SHA256):
        raise ValueError("chain observation needs its measured two-handed thrust setup and frame table")
    data = (root / CHAIN_EVIDENCE).read_bytes()
    if hashlib.sha256(data).hexdigest() != CHAIN_SHA256:
        raise ValueError("chain observation measurements changed")
    return tuple(_support(c["source"], c["target"], c["held"], c["lo"], c["hi"], c["n"],
                          "two_handed_light_chain") for c in json.loads(data)["cells"])


def chain_observation_bindings(bindings, row, control, supports):
    if not supports or bindings["light"].verified:
        return bindings
    own, state = row["slots"][0], row["input"]
    if (own.get("animation_internal_id") not in (27032000, 27032010)
            or own.get("animation_speed") != 1. or state.get("control_owner") != "policy"
            or state.get("held_tactics") != {} or state.get("pending") != {}):
        return bindings
    result = resolve_observed_light_candidate(own, now=row["read_ended"], control=control,
        configuration_matches_evidence=True, supports=supports, version=CHAIN_VERSION,
        evidence=CHAIN_EVIDENCE, evidence_sha256=CHAIN_SHA256)
    if not result.binding.verified:
        return bindings
    return {**bindings, "light": result.binding}


def resolve_observed_light_candidate(own, *, now, control,
                                     configuration_matches_evidence=False, supports=SUPPORTS,
                                     version=VERSION, evidence=EVIDENCE, evidence_sha256=EVIDENCE_SHA256):
    """Resolve an identity only inside an exact, already observed context cell."""
    raw = own.to_dict() if hasattr(own, "to_dict") else own
    raw = raw if isinstance(raw, Mapping) else {}
    source = raw.get("animation_internal_id")
    phase = raw.get("animation_elapsed_seconds")
    duration = raw.get("animation_duration_seconds")
    stamp = raw.get("sample_ended", raw.get("read_ended"))
    held = (control.held_keys if isinstance(control, ControlObservation) else frozenset())
    base = {"version": version, "evidence": evidence,
            "evidence_sha256": evidence_sha256, "mapping_valid": False,
            "source_animation_id": source, "source_phase_s": phase,
            "held_keys": sorted(held), "predicts_acceptance_threshold": False,
            "predicts_hit_or_damage": False, "changes_action_mask": False}

    def unknown(reason):
        return ObservedLightResolution(CandidateBinding(-1), {**base, "reason": reason})

    if configuration_matches_evidence is not True:
        return unknown("fixed_equipment_and_stance_match_not_confirmed")
    if not isinstance(control, ControlObservation):
        return unknown("control_observation_missing")
    if (control.held_keys_observed is not True or control.pending_observed is not True
            or not control.control_available or control.maintenance_active):
        return unknown("control_context_unreliable_or_unavailable")
    if control.pending:
        return unknown("pending_request_context_not_supported")
    reliable = (raw.get("valid") is True and raw.get("animation_clock_observed") is True
                and raw.get("animation_clock_status") in (None, "observed")
                and isinstance(source, Integral) and not isinstance(source, bool) and source >= 0
                and _finite(phase) and _finite(duration) and 0 <= phase < duration
                and _finite(stamp) and _finite(now) and 0 <= now - stamp <= .1)
    if not reliable:
        return unknown("unreliable_or_stale_internal_phase")
    hp, maximum = raw.get("hp"), raw.get("max_hp")
    if not (_finite(hp) and _finite(maximum) and 0 < hp <= maximum):
        return unknown("self_not_reliably_alive")
    matching = [support for support in supports
                if support.source == source and support.held == held
                and support.phase_min_s - PHASE_TOLERANCE_S <= phase
                <= support.phase_max_s + PHASE_TOLERANCE_S]
    if not matching:
        same_source = any(support.source == source for support in supports)
        same_held = any(support.source == source and support.held == held for support in supports)
        return unknown("observed_source_phase_outside_support" if same_held else
                       "observed_source_held_context_not_supported" if same_source else
                       "source_animation_not_supported")
    targets = {support.target for support in matching}
    if len(targets) != 1:
        return unknown("overlapping_support_targets_ambiguous")
    support = matching[0]
    diagnostics = {**base, "mapping_valid": True, "reason": "observed_exact_context_identity",
        "target_animation_id": support.target, "observations": support.observations,
        "context": support.context, "held_keys_required_exact": sorted(support.held),
        "future_direction_or_sprint_changes_covered": False,
        "identity_is_observed_context_evidence_not_universal_guarantee": True,
        "observed_phase_s": [support.phase_min_s, support.phase_max_s],
        "phase_range_is_observed_support_not_acceptance_threshold": True}
    return ObservedLightResolution(
        CandidateBinding(support.target, True, (support.source,), evidence=evidence), diagnostics)
