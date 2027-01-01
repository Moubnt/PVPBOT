"""One delayed read at the handoff from confirmed death to released controls.

The live sampler, combat limits, F10 and the final receipt checks are unchanged.
Only the dedicated frozen human evaluator uses this backend. Both real samples
and the observed micro HP chain are retained, with this edge excluded from training.
"""
from __future__ import annotations

from .full_pvp_env import FullPVPBackend, _quiet
from .trajectory import HUMAN_DROP_PERIOD, HP_ACTORS, TrajectoryRecorder, finite

RELEASE_EDGE = "frozen_human_first_death_release_v1"


class _DeathReleaseRecorder(TrajectoryRecorder):
    def _valid_human_jitter(self, before, after, mark):
        if not isinstance(mark, dict) or mark.get("scope") != RELEASE_EDGE:
            return super()._valid_human_jitter(before, after, mark)
        if (not self.frozen_human_handoff or not self.draining or any(self.terminal_hp_pending)
                or self.first_death_sample_id != before.sample_id or not self.transitions
                or self.transitions[-1].after is not before or not self.transitions[-1].trainable
                or before.mode != "combat" or after.mode != "combat"
                or not (before.valid and after.valid) or before.external_gap or after.external_gap
                or not (before.hp_micro or {}).get("complete") or not (after.hp_micro or {}).get("complete")
                or not any(dead and getattr(before, actor + "_hp") == 0
                           for actor, dead in zip(HP_ACTORS, self.dead_latched))):
            return False
        # record() still checks the sampled None, full micro interval, actor IDs,
        # original-life accounting and death proof. The marker never closes a bout.
        n, start, read = mark.get("source"), mark.get("start_s"), mark.get("read_s")
        return (type(n) is int and mark.get("target") == n+1
                and before.sample_id == f"{before.episode_id}:{n}"
                and after.sample_id == f"{after.episode_id}:{n+1}"
                and mark.get("trainable") is False and mark.get("limit_s") == self.max_gap_s
                and finite(start) and 0 < start <= self.max_gap_s
                and finite(read) and read == after.sampled_at-before.sampled_at
                and self.max_gap_s < read <= 2*HUMAN_DROP_PERIOD)


class FrozenHumanBackend(FullPVPBackend):
    """Preserve the frozen policy contract, including its base environment."""

    def _terminal_coverage_partition(self):
        blocking, audit = super()._terminal_coverage_partition()
        if not (blocking and getattr(self, 'human_animation_audit_only', False)
                and self.frozen_human_handoff and self._tail_active):
            return blocking, audit
        holes = {r['key']: r for r in self._coverage_clock_holes}
        for key, gap in tuple(blocking.items()):
            if gap.get('actor') != 'enemy':
                continue
            obs = gap.get('observation') or {}
            if key.startswith('unknown_internal_animation:enemy:'):
                hole = holes.get(key, {})
                if (hole.get('resolved') is not False or not hole.get('before')
                        or not hole.get('after') or not hole.get('missing')):
                    continue
                rows = [hole['before'], *hole['missing'], hole['after']]
            elif key.startswith('animation_outside_verified_finite_scope:'):
                rows = [obs]
            else:
                continue
            # Historical opponent animation labels may be incomplete in human
            # evaluation. Never reconstruct a phase or waive continuity, effect,
            # current death, quiescence or peer receipt checks.
            if (not all(r.get('mode') == 'combat' and r.get('hp_micro_complete') is True
                        and r.get('external_gap') is False and r['slot'].get('valid') is True
                        and r['slot'].get('local_id') is not None and r['slot']['hp'] > 0
                        and not r.get('zero_hp_observed_actors')
                        and not r['input'].get('fault_reason')
                        and finite(r['slot'].get('sample_ended'))
                        and -.005 <= r['at']-r['slot']['sample_ended'] <= .1 for r in rows)
                    or len({r['slot']['local_id'] for r in rows}) != 1
                    or any(v['sequence'] != u['sequence']+1 or not 0 < v['at']-u['at'] <= .075
                           for u,v in zip(rows,rows[1:]))):
                continue
            if not all(r['slot'].get('animation_clock_observed') is True
                       for r in (rows[0], rows[-1])):
                continue
            previous = self._coverage_previous.get('enemy')
            if not (previous and previous['sequence'] > rows[-1]['sequence']
                    and previous['slot']['local_id'] == rows[-1]['slot']['local_id']
                    and previous['slot']['animation_clock_observed'] is True):
                continue
            audit[key] = dict(blocking.pop(key), evaluation_only=True,
                              action_attribution_unknown=True, trainable=False)
        return blocking, audit

    def _new_ledger(self):
        super()._new_ledger()
        # Reuse the exact configured rewards and boundary contract. This factory
        # runs only before recording begins, never while carrying a trajectory.
        base = self.ledger
        self.ledger = _DeathReleaseRecorder(
            output=base.output, max_gap_s=base.max_gap_s, reward=base.reward_config,
            death_boundary=base.death_boundary, frozen_human_handoff=base.frozen_human_handoff,
            allow_short_miss_pair=base.allow_short_miss_pair, frozen_human_pair_v2=base.frozen_human_pair_v2)

    def _tick(self, strict=False):
        prev = self.local.row if strict else None
        row = super()._tick(strict=strict)
        if (not prev or row.get("mode") != "death_draining" or prev.get("mode") != "combat"
                or not self.ledger.draining or not getattr(self, "frozen_human_handoff", False)
                or self.opponent_style != "human335_v1" or self.training_opponent_index is not None
                or abs(self.control_period_s-HUMAN_DROP_PERIOD) > 1e-8
                or not self._tail_active or self._can_control_in_tail() or self._learner_recovery is not None
                or self.sample is None or not self.sample.maintenance_none_only
                or any(item.get("external_gap") or item.get("frozen_human_jitter") for item in (prev, row))
                or row["sequence"] != prev["sequence"]+1):
            return row
        dt = row["read_ended"]-prev["read_ended"]
        if not self.max_gap_s < dt <= 2*self.control_period_s:
            return row
        start = row["monotonic"]-prev["monotonic"]
        release = self._local_quiet or {}
        state, old = row["input"], prev["input"]
        if (not 0 < start <= self.max_gap_s or old.get("enabled") is not True
                or old.get("control_owner") != "policy" or old.get("fault_reason")
                or not _quiet(state) or state.get("control_owner") != "none"
                or state.get("maintenance_inputs_permitted") is not False or state.get("maintenance_held") != []
                or release.get("inputs_quiet") is not True or not release.get("proof_id")
                or not finite(release.get("at")) or not prev["read_ended"] <= release["at"] <= row["read_ended"]
                or not _quiet(self.local.runtime.snapshot()) or self.local.stop_reason):
            return row
        # Copy rather than rewriting the raw sampler row or its measured interval.
        mark = dict(scope=RELEASE_EDGE, source=prev["sequence"], target=row["sequence"],
                    start_s=start, read_s=dt, limit_s=self.max_gap_s, trainable=False,
                    release_proof_id=release["proof_id"])
        return dict(row, frozen_human_jitter=mark)

    def _approved_observation_restart(self, row, observed):
        if row.get("mode") != "death_draining":
            return super()._approved_observation_restart(row, observed)
        mark = row.get("frozen_human_jitter")
        if (not isinstance(mark, dict) or mark.get("scope") != RELEASE_EDGE
                or not self.ledger.draining or not self._tail_active or not _quiet(row.get("input"))
                or mark.get("release_proof_id") != (self._local_quiet or {}).get("proof_id")):
            return False
        # The ledger represents every live original-life drain as combat (see
        # _combat_frame). Reuse its accepted-edge and fresh endpoint checks.
        return super()._approved_observation_restart(dict(row, mode=self.ledger.current.mode), observed)
