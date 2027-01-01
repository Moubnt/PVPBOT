"""Offline, opt-in animation-instance scope accounting; never a terminal proof.

There is deliberately no built-in animation registry. Certificates are supplied
by a reviewer and bound to an exact configuration and evidence hashes. This
module does not read HP, issue controls, load frame data, infer projectile TTLs,
repair clock holes, or connect to FullPVPBackend.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re

VERSION = "original-life-instance-scope-v1"
ACTORS = ("self", "enemy")
KINDS = frozenset(("finite_melee", "finite_nonemitting", "paired_melee", "unresolved_effect"))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ScopeCertificate:
    animation_id: int
    kind: str
    evidence_refs: tuple[str, ...]
    no_residual_after_observed_exit: bool = False
    settled_endpoint: bool = False
    paired_group: str | None = None


class ScopeRegistry:
    """Explicit review assertions, not facts inferred from a table or a filename.

    finite_* assertions include all effects in the declared configuration,
    including spEffects. paired_group asserts a finite joint actor/receiver
    chain; every known stage must have its own certificate. Unknown IDs or
    Bullet/residual entries have no automatic resolution path.
    """

    def __init__(self, document):
        doc = deepcopy(document)
        if doc.get("schema") != VERSION or not isinstance(doc.get("configuration_id"), str) or not doc["configuration_id"]:
            raise ValueError("explicit registry schema/configuration required")
        if not re.fullmatch(r"[0-9a-f]{64}", doc.get("frame_data_sha256", "")):
            raise ValueError("exact frame-data SHA256 required")
        refs = doc.get("evidence_files", {})
        if not isinstance(refs, dict):
            raise ValueError("evidence_files must be a mapping")
        for name, item in refs.items():
            if (not isinstance(name, str) or not name or not isinstance(item, dict)
                    or not isinstance(item.get("path"), str) or not item["path"]
                    or not re.fullmatch(r"[0-9a-f]{64}", item.get("sha256", ""))):
                raise ValueError("invalid evidence reference")
        entries = {}
        for raw in doc.get("entries", []):
            raw = dict(raw)
            raw["evidence_refs"] = tuple(raw.get("evidence_refs", ()))
            cert = ScopeCertificate(**raw)
            if (type(cert.animation_id) is not int or not 0 <= cert.animation_id < 10**9
                    or cert.animation_id in entries or cert.kind not in KINDS
                    or not cert.evidence_refs or any(ref not in refs for ref in cert.evidence_refs)
                    or type(cert.no_residual_after_observed_exit) is not bool
                    or type(cert.settled_endpoint) is not bool):
                raise ValueError("invalid/duplicate certificate or missing evidence")
            if cert.kind == "unresolved_effect":
                if cert.no_residual_after_observed_exit or cert.settled_endpoint or cert.paired_group:
                    raise ValueError("unresolved effects cannot acquire an idle/timeout clearance")
            elif cert.no_residual_after_observed_exit is not True:
                raise ValueError("finite scope requires an explicit no-residual assertion")
            if cert.settled_endpoint and cert.kind != "finite_nonemitting":
                raise ValueError("only certified nonemitting states can be settled endpoints")
            if ((cert.kind == "paired_melee") != bool(cert.paired_group)
                    or cert.paired_group is not None and not isinstance(cert.paired_group, str)):
                raise ValueError("paired chain must have an explicit group")
            entries[cert.animation_id] = cert
        self._document, self._entries = doc, entries
        self.sha256 = _digest(doc)

    def certificate(self, animation_id):
        return self._entries.get(animation_id)

    def manifest(self):
        return deepcopy(self._document)


@dataclass(frozen=True)
class ScopeObservation:
    actor: str
    original_life_id: str
    identity: int | str
    observed_at: float
    internal_id: int | None
    elapsed_s: float | None
    duration_s: float | None
    speed: float | None
    clock_reliable: bool
    public_ids: tuple[int | None, int | None]
    public_observed: bool

    @property
    def key(self):
        return self.actor, self.original_life_id, self.identity


@dataclass(frozen=True)
class ScopeFrame:
    sample_id: str
    sequence: int
    at: float
    observations: tuple[ScopeObservation, ScopeObservation]
    external_gap: bool = False


class InstanceScopeTracker:
    """Retains every record; ``pending`` is an index, never a reason:ID set.

    Same-ID restart detection is an observed lower bound, not unique input
    ownership. Public-only stages retain unknown onset/phase. A missing clock
    opens an unresolved observation record: this initial module intentionally
    cannot consume FullPVPBackend's separate, narrowly verified clock bridges.
    A zero pending count means only this registry's animation scope is closed;
    HP continuity, death completion, quiet inputs and peer receipts remain the
    caller's independent obligations.
    """

    def __init__(self, registry: ScopeRegistry, *, configuration_id: str, max_gap_s=.075):
        if configuration_id != registry.manifest()["configuration_id"]:
            raise ValueError("scope registry configuration mismatch")
        if not _finite(max_gap_s) or not 0 < max_gap_s <= .075:
            raise ValueError("scope tracking cannot relax the 75ms continuity gate")
        self.registry, self.max_gap_s = registry, float(max_gap_s)
        self._records, self._pending = {}, set()
        self._previous, self._previous_reliable, self._active, self._open_gaps = {}, {}, {}, {}
        self._seen, self._last_sequence = {}, None
        self._last_at, self._retired_keys = None, set()
        self._first_sample_id = None
        self._events, self._counter = [], 0

    def _reliable(self, obs, now):
        return (obs.clock_reliable is True and type(obs.internal_id) is int
                and 0 <= obs.internal_id < 10**9 and _finite(obs.observed_at)
                and 0 <= now - obs.observed_at <= self.max_gap_s
                and _finite(obs.elapsed_s) and _finite(obs.duration_s)
                and obs.duration_s > 0 and 0 <= obs.elapsed_s <= obs.duration_s
                and _finite(obs.speed) and abs(obs.speed - 1.) <= 1e-6)

    def _public_valid(self, obs):
        return (obs.public_observed is True and len(obs.public_ids) == 2
                and all(type(i) is int and 0 <= i < 10**9 for i in obs.public_ids))

    def _settled(self, obs, now):
        return (self._reliable(obs, now) and self._public_valid(obs)
                and all((cert := self.registry.certificate(i)) is not None and cert.settled_endpoint
                        for i in (obs.internal_id, *obs.public_ids)))

    def _new(self, obs, frame, *, animation_id, source, reason, pair):
        self._counter += 1
        rid = f"scope-{self._counter:08d}"
        cert = self.registry.certificate(animation_id)
        record = dict(record_id=rid, actor=obs.actor, original_life_id=obs.original_life_id,
            identity=obs.identity, animation_id=animation_id, source=source,
            start_sample_id=frame.sample_id, start_at=frame.at, last_seen_at=frame.at,
            observed_entry_reason=reason, actual_onset_known=False,
            kind=cert.kind if cert else "unknown", certificate=asdict(cert) if cert else None,
            paired_bindings={a: list(o.key) for a, o in pair.items()} if cert and cert.paired_group else {},
            status="pending", blocked_by=[], resolution=None)
        related = [obs.key, *(tuple(key) for key in record["paired_bindings"].values())]
        record["blocked_by"] = list(dict.fromkeys(v for k, v in self._open_gaps.items() if k[0] in related))
        self._records[rid] = record
        if cert and cert.settled_endpoint:
            # Covered means certified nonemitting, not that the animation ended.
            record["status"] = "covered_nonemitting"
        else:
            self._pending.add(rid)
        self._events.append(dict(event="scope_record_opened", record=deepcopy(record)))
        return rid

    def _gap(self, obs, frame, reason, pair):
        gap_key = obs.key, reason
        rid = self._open_gaps.get(gap_key)
        if rid is None:
            rid = self._new(obs, frame, animation_id=None, source="observation_gap", reason=reason, pair=pair)
            self._open_gaps[gap_key] = rid
        self._records[rid]["last_seen_at"] = frame.at
        for other in self._pending:
            record = self._records[other]
            own = (record["actor"], record["original_life_id"], record["identity"])
            related = [tuple(v) for v in record["paired_bindings"].values()]
            if other != rid and (own == obs.key or obs.key in related) and rid not in record["blocked_by"]:
                record["blocked_by"].append(rid)

    def observe(self, frame: ScopeFrame):
        """Consume one complete local pair sample. Duplicate identical rows are idempotent."""
        if (not isinstance(frame.sample_id, str) or not frame.sample_id or type(frame.sequence) is not int
                or frame.sequence < 0 or not _finite(frame.at) or type(frame.external_gap) is not bool
                or len(frame.observations) != 2 or {o.actor for o in frame.observations} != set(ACTORS)):
            raise ValueError("complete local pair frame required")
        for obs in frame.observations:
            if (not isinstance(obs.original_life_id, str) or not obs.original_life_id
                    or type(obs.identity) not in (str, int) or obs.identity == ""
                    or not isinstance(obs.public_ids, (tuple, list)) or len(obs.public_ids) != 2
                    or type(obs.clock_reliable) is not bool or type(obs.public_observed) is not bool):
                raise ValueError("explicit actor identity and original-life ID required")
        fingerprint = _digest(asdict(frame))
        if frame.sample_id in self._seen:
            if self._seen[frame.sample_id] != fingerprint:
                raise ValueError("same sample ID has changed contents")
            return []
        if self._last_sequence is not None and frame.sequence <= self._last_sequence:
            raise ValueError("out-of-order scope sample")
        if self._last_at is not None and frame.at <= self._last_at:
            raise ValueError("scope samples must use one increasing local clock")
        if any(obs.key in self._retired_keys for obs in frame.observations):
            raise ValueError("a retired original-life identity cannot be reactivated")
        pair = {o.actor: o for o in frame.observations}
        sequence_gap = self._last_sequence is not None and frame.sequence != self._last_sequence + 1
        event_start = len(self._events)
        # Gather both actors before resolution, so one side cannot clear a joint
        # chain using the other side's previous idle row.
        for actor, obs in pair.items():
            previous = self._previous.get(actor)
            same_life = previous is not None and previous.key == obs.key
            if previous is not None and not same_life:
                self._retired_keys.add(previous.key)
            reliable = self._reliable(obs, frame.at)
            reasons = []
            if not reliable:
                reasons.append("unreliable_internal_clock")
            if not self._public_valid(obs):
                reasons.append("public_identity_unknown")
            if frame.external_gap or sequence_gap:
                reasons.append("external_or_sequence_gap")
            if same_life and (not _finite(obs.observed_at) or not _finite(previous.observed_at)
                              or not 0 < obs.observed_at - previous.observed_at <= self.max_gap_s):
                reasons.append("noncontinuous_actor_samples")
            previous_reliable = same_life and self._previous_reliable.get(actor, False)
            restart = False
            if reliable and previous_reliable and obs.internal_id == previous.internal_id:
                restart = obs.elapsed_s < previous.elapsed_s - 1 / 120
                if (abs(obs.duration_s - previous.duration_s) > 1 / 120
                        or not restart and obs.elapsed_s - previous.elapsed_s > obs.observed_at - previous.observed_at + 1 / 30 + .005):
                    reasons.append("same_id_phase_discontinuity")
            for reason in reasons:
                self._gap(obs, frame, reason, pair)
            if not reasons:
                self._open_gaps = {k: v for k, v in self._open_gaps.items() if k[0] != obs.key}
            if reliable:
                active_id = self._active.get(obs.key)
                new_instance = (active_id is None or not previous_reliable or bool(reasons)
                                or previous.internal_id != obs.internal_id or restart)
                if new_instance:
                    reason = ("same_id_restart" if restart and not reasons else
                              "after_observation_gap" if reasons or same_life and not previous_reliable else
                              "observed_identity_change" if previous_reliable else "left_censored_baseline")
                    active_id = self._new(obs, frame, animation_id=obs.internal_id,
                        source="internal", reason=reason, pair=pair)
                    self._active[obs.key] = active_id
                self._records[active_id]["last_seen_at"] = frame.at
            if self._public_valid(obs):
                for public_id in set(obs.public_ids):
                    cert = self.registry.certificate(public_id)
                    if public_id == obs.internal_id and reliable or cert and cert.settled_endpoint:
                        continue
                    accounted = any(r["actor"] == actor and r["original_life_id"] == obs.original_life_id
                        and r["identity"] == obs.identity and r["animation_id"] == public_id
                        for rid in self._pending for r in (self._records[rid],))
                    if not accounted:
                        self._new(obs, frame, animation_id=public_id, source="public_only",
                                  reason="public_stage_onset_and_phase_unknown", pair=pair)
            self._previous[actor] = obs
            self._previous_reliable[actor] = reliable and not reasons
        for rid in sorted(self._pending):
            record = self._records[rid]
            if (record["source"] == "observation_gap" or record["kind"] in ("unknown", "unresolved_effect")
                    or record["blocked_by"]):
                continue
            own = pair[record["actor"]]
            if own.key != (record["actor"], record["original_life_id"], record["identity"]):
                continue
            required = record["paired_bindings"] or {own.actor: list(own.key)}
            if not all(pair[a].key == tuple(key) and self._settled(pair[a], frame.at)
                       for a, key in required.items()):
                continue
            record["status"] = "resolved"
            record["resolution"] = dict(sample_id=frame.sample_id, at=frame.at,
                method="joint_original_pair_observed_exit" if record["paired_bindings"] else "same_original_actor_observed_exit",
                endpoint_observations={a: asdict(pair[a]) for a in required}, registry_sha256=self.registry.sha256,
                claims_no_future_damage=False, terminal_proof=False)
            self._pending.remove(rid)
            self._events.append(dict(event="scope_instance_resolved", record_id=rid,
                                     resolution=deepcopy(record["resolution"])))
        self._seen[frame.sample_id], self._last_sequence = fingerprint, frame.sequence
        self._last_at = frame.at
        if self._first_sample_id is None:
            self._first_sample_id = frame.sample_id
        return deepcopy(self._events[event_start:])

    def snapshot(self):
        return deepcopy(dict(schema=VERSION, registry_sha256=self.registry.sha256,
            records=list(self._records.values()), pending_record_ids=sorted(self._pending),
            animation_scope_closed=not self._pending, terminal_proof=False,
            hp_accounting="not_read_or_modified", last_sequence=self._last_sequence,
            coverage_start_sample_id=self._first_sample_id, prebaseline_effects_verified=False,
            closure_scope="observed_records_only_not_unobserved_prebaseline_effects"))
