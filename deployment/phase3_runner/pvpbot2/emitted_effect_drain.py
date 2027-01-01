"""Finite Flame Spear tail accounting from observed gameplay progress.

This is a conservative parameter-life ledger, not a projectile detector.  The
caller still owns continuous HP coverage, deaths, input release and terminal
receipts.  Animation progress is an explicit common-simulation-clock assumption
which needs the live hitlag/terminal regression described in AUDIT_EVIDENCE.
No wall-clock-only interval can expire a pending effect.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math


VERSION = "finite_flame_spear_emitted_effect_drain_v3"
AUDIT_EVIDENCE = "runs/analysis/full_tactics_001/flame_spear_tail_audit.json"
SOURCE_PARAMETERS = {
    884040000: {"bullet_id": 200002211,
                "spawn_windows_s": ((54 / 30, 55 / 30),), "life_game_s": .44},
    884040001: {"bullet_id": 200002210,
                "spawn_windows_s": ((11 / 30, 12 / 30),), "life_game_s": .34},
}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class EmittedEffectDrain:
    """Track only the two reviewed Flame Spear sources in local-clock rows.

    ``clear()`` resets between rounds; ``proof()['clear']`` is the query.  The
    two slots must belong to one observation row on one machine.  Never combine
    timestamps from the remote computer with this instance.
    """

    def __init__(self, config=None):
        config = {} if config is None else dict(config)
        supplied = config.get("sources", SOURCE_PARAMETERS)
        self.sources = {}
        for key, value in supplied.items():
            identity = int(key)
            if identity not in SOURCE_PARAMETERS:
                raise ValueError("unreviewed emitted-effect source")
            bound = SOURCE_PARAMETERS[identity]
            windows = tuple(tuple(float(x) for x in w) for w in value["spawn_windows_s"])
            life = value["life_game_s"]
            if (windows != bound["spawn_windows_s"]
                    or value.get("bullet_id") != bound["bullet_id"]
                    or not _finite(life) or life < bound["life_game_s"]):
                raise ValueError("source parameters disagree with finite static certificate")
            self.sources[identity] = dict(bullet_id=bound["bullet_id"],
                                          spawn_windows_s=windows, life_game_s=float(life))
        self.max_gap_s = float(config.get("max_gap_s", .15))
        self.max_source_age_s = float(config.get("max_source_age_s", .1))
        if not (0 < self.max_gap_s <= .2 and 0 < self.max_source_age_s <= .1):
            raise ValueError("clock evidence bounds are out of reviewed range")
        self.clear()

    def clear(self):
        self._previous = None
        self._source_state = {}
        self._pending = {}
        self._last_row_valid = False
        self._clock_evidence = {}
        self._arms = 0
        self._completed = 0
        self._progress_game_s = 0.
        self._last_sequence = None
        # Provenance for composing this ledger with a recovered animation-clock
        # hole. It does not change expiry or permit an invalid HP interval.
        self._coverage = None

    def _observe_coverage(self, row):
        slots, sequence, now = row.get("slots"), row.get("sequence"), row.get("read_ended")
        valid = (type(sequence) is int and _finite(now)
                 and isinstance(slots, (list, tuple)) and len(slots) == 2
                 and all(isinstance(s, Mapping) and s.get("valid") is True
                         and type(s.get("local_id")) is int
                         and _finite(s.get("sample_ended"))
                         and 0 <= now - s["sample_ended"] <= self.max_source_age_s for s in slots)
                 and row.get("external_gap") is False and not row.get("missed_slots"))
        actors = [s.get("local_id") for s in slots] if valid else None
        previous = self._coverage
        continuous = valid and (previous is None or (
            previous["continuous"] and sequence == previous["through_sequence"] + 1
            and actors == previous["actor_ids"] and 0 < now - previous["through_at"] <= .075))
        self._coverage = dict(continuous=bool(continuous),
            first_sequence=sequence if previous is None else previous["first_sequence"],
            through_sequence=sequence, through_at=now, actor_ids=actors)

    def has_observed(self, row):
        """The same immutable sampler row can feed boundary and policy views."""
        return (self._previous is not None and self._last_sequence == row.get("sequence")
                and self._previous["at"] == row.get("read_ended"))

    def _clock(self, slot, now):
        identity = slot.get("animation_internal_id")
        phase = slot.get("animation_elapsed_seconds")
        duration = slot.get("animation_duration_seconds")
        stamp = slot.get("sample_ended")
        source = slot.get("animation_clock_source", "")
        speed = slot.get("animation_speed")
        if (slot.get("valid") is not True
                or slot.get("animation_clock_observed") is not True
                or slot.get("animation_clock_status") != "observed"
                or not isinstance(source, str) or not source.startswith("CSChrTimeActModule.")
                or any(word in source.lower() for word in ("public", "estimated", "synthetic"))
                or type(identity) is not int or not 0 <= identity < 10**9
                or not _finite(stamp) or not -.005 <= now - stamp <= self.max_source_age_s
                or not _finite(speed) or abs(speed - 1.) > 1e-6
                or not _finite(phase) or not _finite(duration)
                or not 0 <= phase <= duration or duration <= 0):
            return None
        return dict(identity=identity, phase=float(phase), duration=float(duration),
                    stamp=float(stamp), source=source,
                    actor_id=slot.get("local_id"),
                    read_index=slot.get("animation_clock_read_index"))

    @staticmethod
    def _same_instance(previous, current):
        return (previous is not None and current is not None
                and previous["identity"] == current["identity"]
                and previous["actor_id"] == current["actor_id"]
                and previous["source"] == current["source"]
                # The TimeAct ring slot rotates while the same animation plays.
                # Its physical index is diagnostic, never an instance identity.
                and abs(previous["duration"] - current["duration"]) <= 1e-4
                and current["phase"] >= previous["phase"]
                and current["stamp"] > previous["stamp"])

    def _arm(self, actor, identity, row, reason):
        parameters = self.sources[identity]
        self._pending[actor, identity] = dict(
            actor_slot=actor, source_animation_id=identity,
            bullet_id=parameters["bullet_id"],
            remaining_game_s=parameters["life_game_s"],
            life_game_s=parameters["life_game_s"],
            armed_sequence=row.get("sequence"), armed_at_local=row.get("read_ended"),
            arm_reason=reason,
        )
        self._arms += 1

    def observe(self, row):
        """Consume a fresh observation; return detached diagnostic proof."""
        self._observe_coverage(row)
        now = row.get("read_ended")
        slots = row.get("slots")
        sequence = row.get("sequence")
        if not _finite(now) or not isinstance(slots, (tuple, list)) or len(slots) != 2:
            self._previous = None
            self._last_row_valid = False
            self._clock_evidence = {"progress_game_s": 0., "reason": "invalid_row"}
            return self.proof()
        if any(not isinstance(s, Mapping) for s in slots):
            self._previous = None
            self._last_row_valid = False
            self._clock_evidence = {"progress_game_s": 0., "reason": "invalid_slots"}
            return self.proof()
        if (self._previous is not None and now <= self._previous["at"]):
            self._last_row_valid = False
            self._clock_evidence = {"progress_game_s": 0., "reason": "nonmonotonic_or_duplicate_row"}
            return self.proof()

        clocks = [self._clock(slot, now) for slot in slots]
        valid_slots = all(s.get("valid") is True for s in slots)
        gap = bool(row.get("external_gap") or row.get("missed_slots"))
        dt = 0. if self._previous is None else now - self._previous["at"]
        contiguous = (self._previous is not None and self._previous["valid"]
                      and valid_slots and not gap and 0 < dt <= self.max_gap_s)
        candidates = []
        if contiguous:
            for actor, current in enumerate(clocks):
                previous = self._previous["clocks"][actor]
                if self._same_instance(previous, current):
                    delta = current["phase"] - previous["phase"]
                    if delta > 0:
                        candidates.append(dict(actor_slot=actor, animation_id=current["identity"],
                            phase_before=previous["phase"], phase_after=current["phase"],
                            source=current["source"], read_index=current["read_index"],
                            read_index_before=previous["read_index"],
                            read_index_after=current["read_index"],
                            phase_delta_s=delta, bounded_delta_s=min(delta, dt)))
        progress = max((c["bounded_delta_s"] for c in candidates), default=0.)
        self._progress_game_s += progress
        self._clock_evidence = dict(progress_game_s=progress, local_dt_s=dt,
                                    candidates=candidates, continuous_pair=contiguous,
                                    reason="observed_animation_progress" if progress else "no_proven_progress")
        for key, pending in list(self._pending.items()):
            pending["remaining_game_s"] = max(0., pending["remaining_game_s"] - progress)
            if pending["remaining_game_s"] <= 1e-9:
                del self._pending[key]
                self._completed += 1

        for actor, slot in enumerate(slots):
            previous_states = self._source_state.get(actor, {})
            if slot.get("valid") is not True:
                for identity in previous_states:
                    self._arm(actor, identity, row, "source_observation_invalid")
                continue  # Missing data cannot establish source exit.
            present = {slot.get(key) for key in
                       ("animation_a", "animation_b", "animation_internal_id")}
            present &= self.sources.keys()
            current_states = {}
            for identity in present:
                parameters = self.sources[identity]
                clock = clocks[actor]
                clock = clock if clock and clock["identity"] == identity else None
                phase = None if clock is None else clock["phase"]
                previous = previous_states.get(identity)
                reason = None
                if phase is None:
                    reason = "source_present_without_reliable_internal_phase"
                elif previous is None:
                    if any(phase >= start for start, _ in parameters["spawn_windows_s"]):
                        reason = "first_observation_at_or_after_spawn_window"
                elif previous["phase"] is None:
                    reason = "source_phase_became_reliable"
                elif not self._same_instance(previous["clock"], clock):
                    if (any(previous["phase"] < end for _, end in parameters["spawn_windows_s"])
                            or any(phase >= start for start, _ in parameters["spawn_windows_s"])):
                        reason = "source_instance_changed_or_clock_reset"
                elif any(previous["phase"] <= end and phase >= start
                         for start, end in parameters["spawn_windows_s"]):
                    reason = "observed_or_crossed_spawn_window"
                if reason:
                    self._arm(actor, identity, row, reason)
                current_states[identity] = dict(phase=phase, clock=clock)
            for identity, previous in previous_states.items():
                if identity not in present and (previous["phase"] is None or any(
                        previous["phase"] < end for _, end in self.sources[identity]["spawn_windows_s"])):
                    self._arm(actor, identity, row, "source_exited_before_spawn_completion_proven")
            self._source_state[actor] = current_states

        if gap or (self._previous is not None and dt > self.max_gap_s):
            for actor, identity in list(self._pending):
                self._arm(actor, identity, row, "observation_gap_rearms_existing_effect")
        row_continuity_valid = not gap and (self._previous is None or dt <= self.max_gap_s)
        self._last_row_valid = valid_slots and row_continuity_valid
        self._last_sequence = sequence
        self._previous = dict(at=now, clocks=clocks, valid=self._last_row_valid)
        return self.proof()

    def proof(self):
        pending = list(self._pending.values())
        return deepcopy(dict(version=VERSION, audit_evidence=AUDIT_EVIDENCE,
            clear=self._last_row_valid and not pending,
            observation_valid=self._last_row_valid, sequence=self._last_sequence,
            observation_coverage=self._coverage,
            pending=pending, remaining_game_s=max((p["remaining_game_s"] for p in pending), default=0.),
            clock_evidence=self._clock_evidence, observed_progress_game_s=self._progress_game_s,
            arm_count=self._arms, completed_count=self._completed,
            clock_assumption="unit-speed internal animation progress shares projectile simulation progress",
            projectile_absence_directly_observed=False,
            external_requirements="continuous HP coverage; scoped sources; deaths; paired quiet; terminal receipt"))
