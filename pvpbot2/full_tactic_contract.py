"""Pure frame-window and animation-confirmation contract for the full tactic set.

The module has no input, game, environment, or training side effects.  Candidate
animation identities are supplied by the caller from bounded live evidence;
numeric animation suffixes are never generalized.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from numbers import Integral, Real
import math

from .action_window_gate import _base, _result
from .frame_data import TAE_HZ
from .roll_timing_gate import MAX_SOURCE_AGE_S, _clock as _gate_clock, _describe
from .tactic_confirmation import _clock as _confirmation_clock, _new_instance
from .combat_preferences import (
    JUMP_HEAVY_AIR_IDS, JUMP_HEAVY_LANDING_ID, JUMP_HEAVY_RECOVERY_ID,
    JUMP_HEAVY_SUCCESSOR_VERSION,
)


VERSION = "full_tactic_contract_v3_known_jump_heavy_successor"
REQUEST_LEAD_S = .05
FREE_TAP_SETTLEMENT_VERSION = "released_jump_skill_tap_observed_free_100ms_v1"
FREE_TAP_INTERNAL_SETTLEMENT_VERSION = "released_jump_skill_tap_internal_free_old_public_100ms_v2"
FREE_TAP_SETTLEMENT_SECONDS = .1
KNOWN_AIR_HEAVY_JUMP_GATE_VERSION = "known_air_heavy_no_unknown_repeat_jump_v1"
CROUCH_NATURAL_WALK_RESULT_VERSION = "crouch124_air_heavy_recovery_walk_unknown_v1"

TACTICS = (
    "none", "roll", "light", "heavy_tap", "heavy_hold", "heavy_release",
    "skill_tap", "skill_hold", "skill_release", "guard_tap", "guard_hold",
    "guard_release", "jump", "crouch", "charge_evade",
)

KEY_BY_TACTIC = {
    1: "space", 2: "light", 3: "heavy", 4: "heavy", 5: "heavy",
    6: "skill", 7: "skill", 8: "skill", 9: "guard", 10: "guard",
    11: "guard", 12: "jump", 13: "crouch", 14: "space",
}
RELEASE_TACTICS = frozenset((5, 8, 11))
HOLD_TACTICS = frozenset((4, 7, 10))

# Cancel labels are table vocabulary, not keyboard names.  Skill checks both
# actual table alternatives independently and records which one admitted it.
DEFAULT_CANCEL_KINDS = {
    1: ("Dodge",), 2: ("RightAttack",),
    3: ("RightAttack",), 4: ("RightAttack",),
    6: ("FastWeaponArt", "WeaponArt"), 7: ("FastWeaponArt", "WeaponArt"),
    9: ("Block",), 10: ("Block",),
    12: ("Jump",), 13: ("Crouch",), 14: ("Dodge",),
}


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _ids(name, values):
    if values is None:
        return frozenset()
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of animation IDs")
    result = frozenset(values)
    if any(not isinstance(v, Integral) or isinstance(v, bool) or v < 0 for v in result):
        raise ValueError(f"{name} must contain nonnegative integer animation IDs")
    return frozenset(int(v) for v in result)


def _held_state(input_state, key):
    """Return True/False/None; unavailable input telemetry stays unknown."""
    if not isinstance(input_state, Mapping) or input_state.get("held_keys_observed") is not True:
        return None
    held = input_state.get("held_keys")
    if isinstance(held, (str, bytes)) or not isinstance(held, Iterable):
        return None
    return key in frozenset(str(v) for v in held)


def _pending_state(input_state, key):
    if not isinstance(input_state, Mapping) or input_state.get("pending_observed") is not True:
        return None
    pending = input_state.get("pending")
    if isinstance(pending, Mapping):
        return key in pending
    if isinstance(pending, (str, bytes)) or not isinstance(pending, Iterable):
        return None
    return key in frozenset(str(v) for v in pending)


def _select_kind(results):
    """Select the most permissive real table kind while retaining all proofs."""
    known_allowed = [v for v in results if v["status"] != "unknown" and v["allowed"]]
    chosen = (known_allowed[0] if known_allowed else
              next((v for v in results if v["status"] != "unknown"), results[0]))
    return {**chosen, "kind_candidates": deepcopy(results),
            "selected_kind": chosen.get("kind")}


def evaluate_gates(frames, source_slot, now, input_state, *, request_lead_s=REQUEST_LEAD_S,
                   max_age_s=MAX_SOURCE_AGE_S, cancel_kinds=None):
    """Return per-tactic permission and evidence without selecting an action.

    A release is permitted only with reliable evidence that its corresponding
    key is held.  It is never closed by animation windows or pending requests.
    Unknown held telemetry therefore remains unknown rather than fabricated as
    not-held or held.
    """
    if not _finite(now):
        raise ValueError("now must be finite")
    if not _finite(request_lead_s) or request_lead_s < 0:
        raise ValueError("request_lead_s must be finite and nonnegative")
    if not _finite(max_age_s) or max_age_s <= 0:
        raise ValueError("max_age_s must be finite and positive")
    kinds = dict(DEFAULT_CANCEL_KINDS)
    if cancel_kinds is not None:
        if not isinstance(cancel_kinds, Mapping):
            raise TypeError("cancel_kinds must be a mapping")
        for tactic, values in cancel_kinds.items():
            if int(tactic) not in range(len(TACTICS)):
                raise ValueError("cancel_kinds contains an invalid tactic")
            if isinstance(values, str):
                values = (values,)
            kinds[int(tactic)] = tuple(str(v) for v in values)

    now = float(now)
    clock, clock_reason = _gate_clock(source_slot, now, float(max_age_s))
    desc = None
    describe_reason = None
    if clock_reason is None:
        desc, describe_reason = _describe(frames, clock["animation_id"])
    actions = {}
    for tactic, name in enumerate(TACTICS):
        if tactic == 0:
            actions[name] = {"allowed": True, "status": "applicable", "reason": "none_request"}
            continue
        key = KEY_BY_TACTIC[tactic]
        held, pending = _held_state(input_state, key), _pending_state(input_state, key)
        if tactic in RELEASE_TACTICS:
            allowed = held is True
            actions[name] = {
                "allowed": allowed, "status": "applicable" if allowed else "unknown" if held is None else "unavailable",
                "reason": "held_key_release_always_permitted" if allowed else
                          "held_state_unknown" if held is None else "corresponding_key_not_held",
                "key": key, "held": held, "pending": pending,
                "cancel_window_bypassed": True, "pending_bypassed": True,
            }
            continue
        if pending is True:
            actions[name] = {"allowed": False, "status": "pending", "reason": "same_key_request_pending",
                             "key": key, "held": held, "pending": pending}
            continue
        tactic_kinds = kinds.get(tactic, ())
        if not tactic_kinds:
            actions[name] = {"allowed": True, "status": "unknown",
                             "reason": "cancel_kind_not_configured_preserve_existing_mask",
                             "key": key, "held": held, "pending": pending}
        elif clock_reason:
            item = _base(tactic_kinds[0]); item.update(status="source_unreliable", allowed=False,
                                                       reason="source_" + clock_reason)
            actions[name] = {**item, "key": key, "held": held, "pending": pending}
        elif describe_reason:
            item = _base(tactic_kinds[0]); item.update(
                reason="frame_data_" + describe_reason + "_preserve_existing_mask")
            actions[name] = {**item, "key": key, "held": held, "pending": pending}
        else:
            proofs = [_result(kind, desc, clock, now, float(request_lead_s)) for kind in tactic_kinds]
            actions[name] = {**_select_kind(proofs), "key": key, "held": held, "pending": pending}
        if (tactic in (3, 4) and clock_reason is None
                and clock["animation_id"] in JUMP_HEAVY_AIR_IDS
                and tactic_kinds == ("RightAttack",) and actions[name]["status"] == "unknown"):
            # 051 ep10 a1137/a1139: an already playing air Heavy has no known
            # RightAttack track; its natural landing cannot prove another input.
            # Preserve known cancel windows and every other source/tactic.
            actions[name] = {**actions[name], "allowed": False,
                "original_reason": actions[name]["reason"],
                "reason": "known_air_heavy_unknown_RightAttack_not_new_request",
                "successor_contract": JUMP_HEAVY_SUCCESSOR_VERSION}
        if (tactic == 12 and clock_reason is None and describe_reason is None
                and clock["animation_id"] in JUMP_HEAVY_AIR_IDS
                and tactic_kinds == ("Jump",) and actions[name]["status"] == "unknown"):
            # 060 ep2 a685: Jump pressed during the already playing air Heavy
            # never produced a second Jump. Its normal landing/recovery then
            # occupied the transaction until hurt. A missing Jump track is not
            # permission to jump again inside this finite verified air attack.
            # Known cancel windows, initial Jump, landing/recovery and unrelated
            # unknown sources keep their existing per-action semantics.
            actions[name] = {**actions[name], "allowed": False,
                "original_reason": actions[name]["reason"],
                "reason": "known_air_heavy_unknown_Jump_not_new_request",
                "jump_gate_version": KNOWN_AIR_HEAVY_JUMP_GATE_VERSION,
                "successor_contract": JUMP_HEAVY_SUCCESSOR_VERSION}
    return {"version": VERSION, "source_timestamp": now, "request_lead_s": float(request_lead_s),
            "request_lead_tae_frames": float(request_lead_s) * TAE_HZ,
            "source_clock": clock, "actions": actions,
            "does_not_force_guard_light_macro": True}


class FullTacticTracker:
    """Audit one submitted full-tactic request using caller-injected identities."""

    def __init__(self, candidates, *, hurt_animation_ids=(), state_flags=None, timeout_s=.6,
                 free_tap_settlement_version=None):
        if not isinstance(candidates, Mapping):
            raise TypeError("candidates must be a mapping")
        if not _finite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.timeout_s = float(timeout_s)
        explicit_hurt_ids = _ids("hurt_animation_ids", hurt_animation_ids)
        flags = state_flags or {}
        if not isinstance(flags, Mapping):
            raise TypeError("state_flags must be a mapping")
        self.state_flags = {str(k): _ids(str(k), v) for k, v in flags.items()}
        if free_tap_settlement_version not in (None, FREE_TAP_SETTLEMENT_VERSION,
                                              FREE_TAP_INTERNAL_SETTLEMENT_VERSION):
            raise ValueError('unknown free-tap settlement version')
        if (free_tap_settlement_version is not None
                and not self.state_flags.get('free_action_source')):
            raise ValueError('free-tap settlement needs explicit verified free source IDs')
        self.free_tap_settlement_version = free_tap_settlement_version
        self.hurt_ids = explicit_hurt_ids | self.state_flags.get("hurt", frozenset())
        self.candidates = {}
        for raw_tactic, raw in candidates.items():
            tactic = int(raw_tactic)
            if tactic not in range(1, len(TACTICS)) or not isinstance(raw, Mapping):
                raise ValueError("invalid candidate tactic configuration")
            default_family = (self.state_flags.get("guard", frozenset()) if tactic in (9, 10)
                              else self.state_flags.get("charge_evade", frozenset()) if tactic == 14
                              else frozenset())
            default_derived = self.state_flags.get("charge", frozenset()) if tactic == 4 else frozenset()
            derived = _ids("derived_full_charge", raw.get("derived_full_charge", default_derived))
            self.candidates[tactic] = {
                "family": _ids("family", raw.get("family", default_family)),
                "expected": _ids("expected", raw.get("expected", ())),
                "derived_full_charge": derived,
                # A family can contain direct heavy attacks (running/jumping R2).
                # Only explicitly identified charge bodies use the two-stage path.
                "charge_body": _ids("charge_body", raw.get("charge_body", derived)),
                "release_attack": _ids("release_attack", raw.get("release_attack", ())),
            }
        self._pending = None
        self._last_at = None

    @property
    def pending_tactic(self):
        return None if self._pending is None else self._pending["tactic"]

    def snapshot(self):
        pending = deepcopy(self._pending)
        return {"pending": pending is not None, "transaction": pending,
                "blocks_new_tactic": pending is not None,
                "guard_confirmation_never_owns_followup_light": True}

    def submit(self, action_id, tactic, source, now, *, submitted_at=None):
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a nonempty string")
        if not isinstance(tactic, Integral) or isinstance(tactic, bool) or int(tactic) not in range(1, len(TACTICS)):
            raise ValueError("invalid tactic")
        if not _finite(now) or not _finite(now if submitted_at is None else submitted_at):
            raise ValueError("times must be finite")
        submitted_at = float(now if submitted_at is None else submitted_at)
        if submitted_at < float(now):
            raise ValueError("submitted_at precedes source time")
        tactic = int(tactic)
        replaced = None
        if self._pending is not None:
            if tactic in RELEASE_TACTICS and self._pending["key"] == KEY_BY_TACTIC[tactic]:
                replaced = deepcopy(self._pending)
                self._pending = None
                replaced_reason = "superseded_by_matching_release"
            elif (tactic == 14 and self._pending["tactic"] in (3, 4)
                  and self._pending["physical_request_confirmed"]):
                replaced = deepcopy(self._pending)
                self._pending = None
                replaced_reason = "superseded_by_charge_evade"
            else:
                raise RuntimeError("a full tactic transaction is already pending")
        config = self.candidates.get(tactic, {"family": frozenset(), "expected": frozenset(),
                                              "derived_full_charge": frozenset(), "charge_body": frozenset(),
                                              "release_attack": frozenset()})
        source_clock = _confirmation_clock(source, float(now))
        source_window_clock, source_window_reason = _gate_clock(source, float(now), MAX_SOURCE_AGE_S)
        self._pending = {"action_id": action_id.strip(), "tactic": tactic, "tactic_name": TACTICS[tactic],
                         "key": KEY_BY_TACTIC[tactic], "source_at": float(now),
                         "submitted_at": submitted_at, "deadline_at": submitted_at + self.timeout_s,
                         "source_clock": source_clock, "last_reliable_clock": source_clock,
                         "source_window_clock": source_window_clock,
                         "source_window_reason": source_window_reason,
                         "family": sorted(config["family"]), "expected": sorted(config["expected"]),
                         "derived_full_charge": sorted(config["derived_full_charge"]),
                         "charge_body": sorted(config["charge_body"]),
                         "release_attack": sorted(config["release_attack"]),
                         "physical_release_observed": False,
                         "physical_request_confirmed": False,
                         "free_tap_observations": []}
        self._last_at = float(now)
        return self._event("full_tactic_started", float(now), status="pending",
                           replaced_transaction=None if replaced is None else {
                               "action_id": replaced["action_id"], "tactic": replaced["tactic"],
                               "tactic_name": replaced["tactic_name"],
                               "reason": replaced_reason})

    def observe(self, slot, now, input_state, *, control_available=True, frames=None):
        if not _finite(now):
            raise ValueError("now must be finite")
        now = float(now)
        if self._last_at is not None and now < self._last_at:
            raise ValueError("source observation time moved backward")
        self._last_at = now
        if self._pending is None:
            return []
        if type(control_available) is not bool:
            raise ValueError("control_available must be bool")
        if not control_available:
            return [self._finish("full_tactic_cleared", now, status="cleared", reason="control_unavailable")]
        p = self._pending
        held = _held_state(input_state, p["key"])
        events = []
        if p["tactic"] in RELEASE_TACTICS and held is False and not p["physical_release_observed"]:
            p["physical_release_observed"] = True
            events.append(self._event("physical_release_confirmed", now, status="release_confirmed"))
            if p["tactic"] != 5:  # Heavy release additionally owns its resulting attack observation.
                events.append(self._finish("physical_request_confirmed", now,
                                           status="confirmed_by_release"))
                return events

        if p["tactic"] == 5 and p["physical_release_observed"]:
            release_source = self._heavy_release_source_proof(frames)
            if release_source["physical_only"]:
                events.append(self._finish("physical_request_confirmed", now,
                    status="confirmed_by_release", reason=release_source["reason"],
                    release_source_proof=release_source, does_not_claim_attack_animation=True))
                return events

        current = _confirmation_clock(slot, now)
        previous = p["last_reliable_clock"]
        onset = _new_instance(previous, current)
        if current is not None:
            p["last_reliable_clock"] = current
        source = p["source_clock"]
        source_id = None if source is None else source["animation_id"]
        successors = ((JUMP_HEAVY_LANDING_ID, JUMP_HEAVY_RECOVERY_ID)
                      if source_id in JUMP_HEAVY_AIR_IDS else
                      (JUMP_HEAVY_RECOVERY_ID,) if source_id == JUMP_HEAVY_LANDING_ID else ())
        if (p["tactic"] in (3, 4) and onset == "animation_id_entry"
                and current["animation_id"] in successors):
            # This is an observed continuation of the attack already present at
            # request time. Keep awaiting an independent result (or hurt/timeout)
            # instead of assigning the same landing to a second action ID.
            events.append(self._event("full_tactic_natural_successor_ignored", now,
                status="pending", reason="source_attack_natural_successor_is_not_new_request",
                source_clock=deepcopy(source), result_clock=deepcopy(current),
                successor_contract=JUMP_HEAVY_SUCCESSOR_VERSION))
            onset = None
        family = frozenset(p["family"])
        charge_body = frozenset(p["charge_body"])
        if current is not None and current["animation_id"] in charge_body and p["tactic"] in (3, 4):
            if onset is not None and not p["physical_request_confirmed"]:
                p["physical_request_confirmed"] = True
                events.append(self._event("physical_request_confirmed", now,
                                          status="charge_body_confirmed",
                                          onset_kind=onset, result_clock=current))
            if p["tactic"] == 4 and frames is not None:
                try:
                    desc, reason = frames.describe(current["animation_id"], current["elapsed_s"]), None
                except (KeyError, TypeError, ValueError):
                    desc, reason = {}, "describe_failed"
                attack_active = (reason is None and desc.get("attacks_known") is True
                                 and any(isinstance(window, Mapping) and window.get("active_now") is True
                                         for window in desc.get("attack_windows", ())))
                if attack_active:
                    events.append(self._finish(
                        "attack_animation_confirmed", now,
                        status="confirmed_full_charge_attack_window",
                        derived_from="heavy_hold", result_clock=current,
                        frame_table={"table_id": desc.get("table_id"),
                                     "attack_windows": desc.get("attack_windows")}))
                    return events
        if onset is not None:
            identifier = current["animation_id"]
            if identifier in self.hurt_ids:
                events.append(self._finish("full_tactic_interrupted", now, status="interrupted",
                                           reason="hurt_animation_entry", result_clock=current))
                return events
            derived = frozenset(p["derived_full_charge"])
            release_attack = frozenset(p["release_attack"])
            if p["tactic"] == 4 and identifier in derived:
                p["physical_request_confirmed"] = True
                events.append(self._event("physical_request_confirmed", now,
                                          status="derived_charge_body_confirmed",
                                          derived_from="heavy_hold", onset_kind=onset,
                                          result_clock=current))
                return events
            if p["tactic"] in (3, 5) and identifier in release_attack:
                events.append(self._finish("attack_animation_confirmed", now,
                                           status="confirmed_release_attack",
                                           physical_release_observed=p["physical_release_observed"],
                                           onset_kind=onset, result_clock=current))
                return events
            if identifier in family:
                if p["tactic"] in (3, 4) and identifier in charge_body:
                    return events
                if (p["tactic"] == 13 and source_id == 27033240
                        and previous["animation_id"] == 27033271 and identifier == 10020111):
                    # 124 ep5 a23: the existing air Heavy recovered into walking,
                    # without an observed Crouch result. Keep the original family
                    # entry settlement time, but do not call this a Crouch success.
                    # Crouched-source toggles into standing/walking are unchanged.
                    events.append(self._finish("full_tactic_unconfirmed_nonactivation", now,
                        status="unconfirmed_nonactivation",
                        reason="source_jump_heavy_natural_walk_is_not_crouch_confirmation",
                        does_not_claim_success_or_rejection=True,
                        classification_version=CROUCH_NATURAL_WALK_RESULT_VERSION,
                        source_clock=deepcopy(source), previous_clock=deepcopy(previous),
                        onset_kind=onset, result_clock=current))
                    return events
                expected = frozenset(p["expected"])
                physical_only = p["tactic"] in (7, 8, 9, 10, 11, 12, 13)
                events.append(self._finish("physical_request_confirmed" if physical_only
                                           else "attack_animation_confirmed", now,
                                           status="physical_request_confirmed" if physical_only else
                                           "attack_animation_confirmed" if not expected or identifier in expected
                                           else "confirmed_family_expected_mismatch",
                                           expected_match=not expected or identifier in expected,
                                           onset_kind=onset, result_clock=current))
                return events
        hp = slot.get("hp") if isinstance(slot, Mapping) else None
        if isinstance(slot, Mapping) and (slot.get("death_animation") is True or (_finite(hp) and hp <= 0)):
            events.append(self._finish("full_tactic_interrupted", now, status="interrupted",
                                       reason="death_observed", result_clock=current))
        else:
            proof = self._unconfirmed_free_tap_proof(slot, now, input_state, current)
            if proof is not None:
                events.append(self._finish("full_tactic_unconfirmed_nonactivation", now,
                    status="unconfirmed_nonactivation",
                    reason="released_tap_observed_continuously_free_without_result",
                    does_not_claim_success_or_rejection=True, result_clock=current,
                    free_tap_settlement_proof=proof))
            elif now >= p["deadline_at"]:
                events.append(self._finish("full_tactic_timeout", now, status="unconfirmed_timeout",
                                           reason="unknown_not_rejection", held=held, result_clock=current))
        return events

    def confirm_guard_execution(self, receipt, received_at, *, actor_id, finite_reset=None):
        """Settle only the matching Guard from a recorded execution observation.

        A brief Guard layer may live entirely between two policy observations.
        Its original read clock is evidence, not a new policy frame or inferred
        animation. A delayed receipt must never rewind the normal tracker clock.
        """
        from .guard_reset_execution import (VERSION as EXECUTION_VERSION, GUARD_BODY_IDS,
            GUARD_LAYER_IDS, OPTION_VERSION, DIRECTIONAL_VERSION, OPTION_GUARD_BODY_IDS,
            validate_source, observation)
        p=self._pending
        if (p is None or p['tactic'] not in (9,10) or not isinstance(receipt,Mapping)
                or not _finite(received_at) or receipt.get('version')!=EXECUTION_VERSION
                or receipt.get('guard_observed') is not True):return None
        source=receipt.get('source');proof=receipt.get('guard_receipt')
        if (not isinstance(source,Mapping) or not isinstance(proof,Mapping)
                or source.get('guard_request_id')!=p['action_id']
                or not isinstance(actor_id,Integral) or isinstance(actor_id,bool) or actor_id<=0
                or source.get('actor_id')!=actor_id or proof.get('actor_id')!=actor_id
                or proof.get('kind')!='guard'):return None
        directional=isinstance(finite_reset,Mapping) and 'guard_direction' in finite_reset
        if directional and source.get('version')!=DIRECTIONAL_VERSION:
            return None
        bodies=GUARD_BODY_IDS
        if source.get('version')!=EXECUTION_VERSION:
            # A finite reset is a separate dispatch contract. Require the
            # actual guard owner AND the independently selected Light. Recheck
            # the recorded upper layer rather than using release as a proxy.
            if (source.get('version') not in (OPTION_VERSION,DIRECTIONAL_VERSION) or p['tactic']!=10
                    or not isinstance(finite_reset,Mapping)
                    or source.get('direction')!=finite_reset.get('guard_direction')
                    or finite_reset.get('guard_dispatched') is not True
                    or finite_reset.get('guard_dispatched_at')!=p['submitted_at']
                    or not receipt.get('request_id')
                    or finite_reset.get('light_request_id')!=receipt['request_id']
                    or any(source.get(k)!=finite_reset.get(k) for k in
                           ('guard_request_id','actor_id','source_animation_id','source_started_at'))):
                return None
            try:
                validate_source(source)
            except ValueError:
                return None
            raw=proof.get('observed_row')
            if (not isinstance(raw,dict) or not isinstance(raw.get('input'),dict)
                    or not isinstance(raw['input'].get('held_tactics'),Mapping)
                    or raw['input']['held_tactics'].get('guard')!=p['action_id']
                    or not _finite(proof.get('sampled_at'))
                    or not p['submitted_at']<=source['sampled_at']<=proof['sampled_at']
                    or type(proof.get('sequence')) is not int or proof['sequence']<source['sequence']
                    or observation(raw,proof.get('sampled_at'),True,finite_option=True,
                                   direction=source.get('direction',1))!=proof):
                return None
            bodies=OPTION_GUARD_BODY_IDS
        at=proof.get('sampled_at');emitted_at=receipt.get('monotonic')
        body=proof.get('clock');guard=proof.get('guard_clock')
        if (not _finite(at) or not _finite(emitted_at)
                or not p['submitted_at']<=at<=p['deadline_at']
                or not at<=emitted_at<=received_at
                or not isinstance(body,Mapping) or not isinstance(guard,Mapping)
                or body.get('animation_id') not in bodies
                or guard.get('animation_id') not in GUARD_LAYER_IDS
                or guard.get('animation_id') not in p['family']):return None
        phase=guard.get('elapsed_seconds');duration=guard.get('duration_seconds');stamp=body.get('sample_ended')
        if (not _finite(phase) or not _finite(duration) or not 0<=phase<duration
                or not _finite(stamp) or not 0<=at-stamp<=.025):return None
        result_clock=dict(animation_id=guard['animation_id'],elapsed_s=phase,
                          duration_s=duration,sample_ended=stamp)
        self._last_at=max(received_at,self._last_at if self._last_at is not None else received_at)
        return self._finish('physical_request_confirmed',at,status='physical_request_confirmed',
            received_at=float(received_at),onset_kind='recorded_execution_guard_layer',
            result_clock=result_clock,execution_receipt=deepcopy(receipt),
            expected_match=not p['expected'] or guard['animation_id'] in p['expected'],
            confirmation_source='guard_reset_execution_observation',
            policy_observation_added=False,does_not_claim_followup_light=True)

    def _unconfirmed_free_tap_proof(self, slot, now, input_state, current):
        """End a narrowly scoped unknown request, never confirm a missing animation.

        The059 Jump/Skill taps were physically dispatched and released, but
        never entered their expected family. A2s global pending lock then hid
        real choices after the body and both public layers returned to free
        locomotion. Use actual successive observations, not an added sleep or
        a blanket timeout reduction. Expected animations/hurt/death are handled
        first by observe; unknown or discontinuous telemetry resets this proof.
        """
        p = self._pending
        if self.free_tap_settlement_version is None or p['tactic'] not in (6, 12):
            return None
        observations = p['free_tap_observations']
        pending = input_state.get('pending') if isinstance(input_state, Mapping) else None
        pending_empty = (isinstance(input_state, Mapping)
            and input_state.get('pending_observed') is True
            and isinstance(pending, (Mapping, tuple, list, set, frozenset)) and len(pending) == 0)
        errors = slot.get('read_errors') if isinstance(slot, Mapping) else None
        free = self.state_flags['free_action_source']
        public = [slot.get(key) for key in ('animation_a', 'animation_b')] if isinstance(slot, Mapping) else []
        clock, reason = _gate_clock(slot, now, MAX_SOURCE_AGE_S)
        public_allowed = free
        #072 a374 remained locked after the internal body returned to walking:
        #A/B still displayed the Roll already present at submission for300ms.
        #The opt-in admits only that exact old source ID, never an arbitrary
        #public attack, and only with a single observed internal clock. A live
        #companion (e.g. Skill recovery29108) remains independently meaningful.
        use_internal_source = self.free_tap_settlement_version == FREE_TAP_INTERNAL_SETTLEMENT_VERSION
        source = p['source_clock']
        if (use_internal_source and isinstance(source, Mapping)
                and source['animation_id'] not in set(p['family']) | self.hurt_ids):
            public_allowed = free | {source['animation_id']}
        sole_internal = (not use_internal_source or (
            isinstance(slot, Mapping) and 'animation_clock_companion' in slot
            and slot['animation_clock_companion'] is None
            and slot.get('animation_clock_entry_count') == 1
            and not slot.get('animation_clock_pair_error')))
        valid = (not p['physical_request_confirmed'] and current is not None and reason is None
            and _held_state(input_state, p['key']) is False and pending_empty
            and isinstance(errors, Mapping) and not any(key in errors for key in ('animation_a','animation_b'))
            and slot.get('external_gap') is not True and slot.get('animation_a_observed') is not False
            and slot.get('animation_b_observed') is not False
            and current['animation_id'] in free
            and sole_internal
            and all(isinstance(identifier, Integral) and not isinstance(identifier, bool)
                    and identifier in public_allowed for identifier in public)
            and current['sample_ended'] > p['submitted_at'])
        if not valid:
            observations.clear()
            return None
        if observations:
            previous = observations[-1]
            if (not 0 < now-previous['observed_at'] <= MAX_SOURCE_AGE_S
                    or not 0 < current['sample_ended']-previous['sample_ended'] <= MAX_SOURCE_AGE_S):
                observations.clear()
        observations.append(dict(observed_at=now, sample_ended=current['sample_ended'],
            internal_id=current['animation_id'], internal_phase_s=current['elapsed_s'],
            animation_a=int(public[0]), animation_b=int(public[1]),
            public_source_tail_allowed=use_internal_source,
            sole_internal_clock_required=use_internal_source,
            request_key_observed_released=True, all_pending_observed_empty=True))
        elapsed = current['sample_ended']-observations[0]['sample_ended']
        if len(observations) < 3 or elapsed < FREE_TAP_SETTLEMENT_SECONDS:
            return None
        return dict(version=self.free_tap_settlement_version,
            required_observed_free_s=FREE_TAP_SETTLEMENT_SECONDS, observed_free_s=elapsed,
            request_key=p['key'], observations=deepcopy(observations),
            never_changes_raw_action_or_reward=True, unknown_not_input_rejection=True)

    def _heavy_release_source_proof(self, frames):
        """Classify release from its actual source, never a later clock.

        A completed full-charge attack or an explicitly scoped non-charge
        source (including a hurt animation after interruption) can leave
        Heavy physically held. Releasing that key does not
        promise another attack. Unknown/new sources retain normal confirmation.
        """
        p = self._pending
        clock = p["source_window_clock"]
        proof = {"physical_only": False, "reason": "heavy_release_source_unknown",
                 "source_clock": deepcopy(clock), "source_clock_reason": p["source_window_reason"]}
        if clock is None:
            return proof
        description, reason = _describe(frames, clock["animation_id"])
        if reason is not None or description.get("animation_known") is not True:
            return proof
        charge_ids = set(self.state_flags.get("charge", ()))
        direct_ids = set()
        for tactic in (3, 4, 5):
            candidate = self.candidates.get(tactic, {})
            charge_ids.update(candidate.get("charge_body", ()))
            charge_ids.update(candidate.get("derived_full_charge", ()))
            direct_ids.update(candidate.get("family", ()))
            direct_ids.update(candidate.get("release_attack", ()))
        identifier = clock["animation_id"]
        if identifier not in charge_ids:
            # Charge-evade is already an explicitly recognized attack state,
            # not an ongoing charge. Its lingering Heavy hold can be released
            # without promising a second charged-release attack.
            feint_ids = set(self.candidates.get(14, {}).get("family", ()))
            physical_sources = (direct_ids | self.hurt_ids | set(self.state_flags.get("guard", ()))
                                | set(self.state_flags.get("free_action_source", ())) | feint_ids) - charge_ids
            if identifier in physical_sources:
                proof.update(physical_only=True, reason="verified_hurt_source_physical_release"
                             if identifier in self.hurt_ids else "verified_noncharge_source_physical_release")
            return proof
        if (description.get("attacks_known") is not True or not description.get("attack_windows")
                or description.get("bullet_spawn_windows") or description.get("other_event_windows")):
            return proof
        windows = description["attack_windows"]
        if any(not isinstance(window, Mapping) or not _finite(window.get("start_seconds"))
               or not _finite(window.get("end_seconds"))
               or not 0 <= window["start_seconds"] < window["end_seconds"] for window in windows):
            return proof
        end_s = max(window["end_seconds"] for window in windows)
        proof.update(attack_windows=deepcopy(windows), last_full_charge_attack_end_s=end_s,
                     source_phase_s=clock["phase_s"])
        if clock["phase_s"] >= end_s:
            proof.update(physical_only=True, reason="full_charge_attack_already_complete_at_release_source")
        else:
            proof["reason"] = "charge_source_still_requires_release_attack_confirmation"
        return proof

    def clear(self, reason="clear"):
        if self._pending is None:
            return None
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be nonempty")
        at = self._last_at if self._last_at is not None else self._pending["source_at"]
        return self._finish("full_tactic_cleared", at, status="cleared", reason=reason.strip())

    def reset(self, reason="reset"):
        event = self.clear(reason)
        self._last_at = None
        return event

    def _event(self, event, at, **values):
        p = self._pending
        return {"event": event, "observed_at": float(at), "action_id": p["action_id"],
                "tactic": p["tactic"], "tactic_name": p["tactic_name"],
                "source_at": p["source_at"], "submitted_at": p["submitted_at"],
                "deadline_at": p["deadline_at"], **values}

    def _finish(self, event, at, **values):
        result = self._event(event, at, **values)
        self._pending = None
        return result
