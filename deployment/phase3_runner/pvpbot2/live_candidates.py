"""Small, evidence-scoped candidate identities; no IO, action masks or forecasts.

Call afresh for each current local observation. The result fits the existing
ObservationRuntime candidate slots; never cache it across a context change.
Candidate identity is not proof that a request is currently executable, will
be accepted immediately, or will hit. Unknown mappings must not disable actions.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .observation_runtime import CandidateBinding, ControlObservation, finite


VERSION = "live-candidates-f27-observed-v2-rolling-light"
LIGHT_EVIDENCE = "runs/light_mapping_20260916/light_mapping.json"
LIGHT_EVIDENCE_SHA256 = "9d313c5429081ec5d4e35e7bf1b7b50039e2ec41723c26450acc31ff9dbdb1a8"
ROLLING_LIGHT_EVIDENCE = "runs/roll_light_mapping_20260917/rolling_light_mapping.json"
ROLLING_LIGHT_EVIDENCE_SHA256 = "b51bec5c407b73891216d2bd6a2f0e407b94fd2137cb3f4dd372e73d6795b60d"
ROLL_EVIDENCE = "runs/p0/roll_001; runs/p0/roll_short_003/roll_evidence.json"
FRAME_VERSION = "1.17"
IDLE = 10000000
PHASE_FLOAT_TOLERANCE_S = 1e-4  # float clock noise only, not a control-tick extension


@dataclass(frozen=True)
class LightEvidence:
    source: int
    target: int
    observations: int
    phase_min_s: float
    phase_max_s: float
    delay_min_s: float
    delay_max_s: float
    table_right_attack_start_s: float


# Source phases at the last real sample before physical Light press. All 23
# requests used the same pre-request sample, empty held/pending, direction None,
# sprint keep, and the current fixed setup. These are not universal combo rules.
LIGHT_MAPPINGS = (
    LightEvidence(IDLE, 27032000, 2, .6666638851165771, .7999966144561768,
                  .03137820000119973, .0360954000007041, 2 / 30),
    LightEvidence(27032000, 27032010, 4, .716663658618927, .8999961614608765,
                  .044853800000055344, .046643800000310875, 18 / 30),
    LightEvidence(27032010, 27032020, 4, .8999961614608765, .9166674017906189,
                  .037622099998770864, .06015619999925548, 16 / 30),
    LightEvidence(27032020, 27032030, 4, .8666629791259766, .9166627526283264,
                  .03436599999986356, .046951199999966775, 19 / 30),
    LightEvidence(27032030, 27032040, 4, .8999961614608765, .9167376160621643,
                  .04399650000050315, .046228199998950004, 16 / 30),
    LightEvidence(27032040, 27032050, 3, .8999961614608765, .9166682362556458,
                  .04545659999894269, .04683929999919201, 22 / 30),
    LightEvidence(27032050, 27032000, 2, .9166627526283264, .9166627526283264,
                  .18662380000023404, .20025639999948908, 32 / 30),
)

# Two actual forward-roll None-direction/keep-sprint/empty-held-and-pending
# contexts, with one physical Light pulse each. The response identity is known;
# the interior phase range is interpolation, not a measured acceptance curve.
# One later .50-trial clock hole concerns exit coverage, not its known onset.
ROLLING_LIGHT_MAPPING = LightEvidence(27110, 27032300, 2,
    .3166654407978058, .5166645646095276,
    .18255259999568807, .3831348000021535, 20 / 30)


@dataclass(frozen=True)
class CandidateResolution:
    bindings: dict[str, CandidateBinding]
    diagnostics: dict


def resolve_candidates(own, *, now: float, control: ControlObservation | None,
                       configuration_matches_evidence: bool = False,
                       roll_execution: str | None = None,
                       max_age_s: float = .1) -> CandidateResolution:
    """Resolve the existing roll/light/heavy slots from observed self context.

    ``own`` is local slot 0, not the other machine's IDs/coordinates. A caller
    must confirm the fixed weapon/stance setup still matches the evidence:
    generic idle ID alone cannot identify equipment. For the verified A/P0
    forward roll primitive use ``roll_execution="forward_pulse"``. Other roll
    directions, roll from attacks, running/crouching/jumping Light and Heavy
    have no binding here. The routine never receives a future sampled action.

    Forward-rolling Light is restricted to the two recorded phase endpoints and
    their explicitly declared interpolation. Its identity does not prove that
    Light is accepted immediately, or that an effect has finished after death.
    Standing idle identity is retained across its idle-loop phase, as in the
    existing P0 adapter; this is explicitly an identity-level extrapolation,
    not tested timing coverage. Combo phases are restricted to observed ranges
    (interpolated within each range; no general cancel/buffer timing assertion).
    Pending requests, held keys, maintenance and unreliable fields stay unknown.
    A/B agreement is diagnostic only: verified internal clocks may lead A/B.
    """
    if not finite(now) or not finite(max_age_s) or max_age_s <= 0:
        raise ValueError("finite local now and positive max_age_s are required")
    raw = own.to_dict() if hasattr(own, "to_dict") else own
    raw = raw if isinstance(raw, Mapping) else {}
    source = raw.get("animation_internal_id")
    phase, duration = raw.get("animation_elapsed_seconds"), raw.get("animation_duration_seconds")
    stamp = raw.get("sample_ended")
    age = now - stamp if finite(stamp) else None
    id_valid = isinstance(source, int) and not isinstance(source, bool) and 0 <= source < 10**9
    fresh = age is not None and -.005 <= age <= max_age_s
    phase_valid = (raw.get("valid") is True and fresh and id_valid
                   and raw.get("animation_clock_observed") is True
                   and finite(phase) and finite(duration) and 0 <= phase < duration)
    hp, maximum = raw.get("hp"), raw.get("max_hp")
    alive = finite(hp) and finite(maximum) and 0 < hp <= maximum
    bindings = {name: CandidateBinding(-1) for name in ("roll", "light", "heavy")}
    entries = {name: {"mapping_valid": False, "reason": "unobserved_action_context"}
               for name in bindings}
    diagnostics = {
        "version": VERSION, "frame_version": FRAME_VERSION,
        "light_evidence": LIGHT_EVIDENCE, "light_evidence_sha256": LIGHT_EVIDENCE_SHA256,
        "rolling_light_evidence": ROLLING_LIGHT_EVIDENCE,
        "rolling_light_evidence_sha256": ROLLING_LIGHT_EVIDENCE_SHA256,
        "configuration_matches_evidence": configuration_matches_evidence is True,
        "source_internal_id": source, "phase_valid": bool(phase_valid),
        "source_phase_s": phase if phase_valid else None,
        "public_clock_match": bool(id_valid and source in (raw.get("animation_a"), raw.get("animation_b"))),
        "candidates": entries,
        "action_mask": False, "predicts_hit_or_damage": False,
        "execution_acceptance_verified_for_all_phases": False,
        "game_mod_full_frame_match_verified": False,
    }

    def unknown(reason):
        for entry in entries.values():
            entry["reason"] = reason
        return CandidateResolution(bindings, diagnostics)

    if configuration_matches_evidence is not True:
        return unknown("fixed_equipment_and_stance_match_not_confirmed")
    if not phase_valid:
        return unknown("unreliable_or_stale_internal_phase")
    if not alive:
        return unknown("self_not_reliably_alive")
    if (control is None or control.held_keys_observed is not True or control.pending_observed is not True):
        return unknown("held_or_pending_state_unknown")
    if control.maintenance_active or not control.control_available:
        return unknown("policy_control_unavailable")
    if control.held_keys or control.pending:
        return unknown("held_or_pending_context_not_verified")

    if source == IDLE and roll_execution == "forward_pulse":
        bindings["roll"] = CandidateBinding(27110, True, (IDLE,), evidence=ROLL_EVIDENCE)
        entries["roll"] = dict(mapping_valid=True, reason="standing_forward_roll_identity",
            evidence=ROLL_EVIDENCE, phase_scope="idle_loop_identity_only_not_timing_sweep",
            requires_execution_semantics="forward_pulse", cancel_acceptance_measured=False)
    else:
        entries["roll"]["reason"] = ("forward_roll_primitive_not_selected" if source == IDLE
                                       else "roll_from_this_animation_not_measured")

    rolling = source == ROLLING_LIGHT_MAPPING.source
    if rolling and (raw.get("animation_clock_status") != "observed"
                    or not finite(raw.get("animation_speed")) or abs(raw["animation_speed"] - 1.) > 1e-6):
        entries["light"]["reason"] = "rolling_clock_status_or_speed_not_verified"
        return CandidateResolution(bindings, diagnostics)
    support = ROLLING_LIGHT_MAPPING if rolling else next((entry for entry in LIGHT_MAPPINGS if entry.source == source), None)
    if support is None:
        entries["light"]["reason"] = "light_source_animation_not_measured"
        return CandidateResolution(bindings, diagnostics)
    in_observed_range = support.phase_min_s - PHASE_FLOAT_TOLERANCE_S <= phase <= support.phase_max_s + PHASE_FLOAT_TOLERANCE_S
    covered = source == IDLE or in_observed_range
    evidence = ROLLING_LIGHT_EVIDENCE if rolling else LIGHT_EVIDENCE
    entries["light"] = dict(mapping_valid=covered,
        reason="standing_light_identity" if source == IDLE else
            ("observed_forward_roll_light_phase_range" if covered else "rolling_phase_outside_observed_range") if rolling else
            "observed_combo_phase_range" if covered else "combo_phase_outside_observed_range",
        evidence=evidence, observations=support.observations,
        phase_scope="idle_loop_identity_only_not_timing_sweep" if source == IDLE else
            "two_forward_roll_phase_endpoints_with_interior_interpolation" if rolling else "observed_phase_range_interpolation",
        observed_phase_s=[support.phase_min_s, support.phase_max_s],
        phase_within_recorded_range=bool(in_observed_range),
        input_to_first_observed_internal_s=[support.delay_min_s, support.delay_max_s],
        delay_is_observation_bounded_not_exact_execution_latency=True,
        source_table_right_attack_start_s=support.table_right_attack_start_s,
        observed_before_table_cancel_start=bool(phase < support.table_right_attack_start_s),
        cancel_acceptance_threshold_measured=False,
        future_command_direction_or_stance_changes_covered=False)
    if covered:
        bindings["light"] = CandidateBinding(support.target, True, (support.source,), evidence=evidence)
    return CandidateResolution(bindings, diagnostics)
