"""Reject proposals that lost the race with the next read in a frozen duel.

The human trial path already timestamps the read *before* the sampler acquires
the input snapshot and publishes the row. Reuse that same cut-off and the
non-trainable missed-proposal format, without admitting wider observation gaps
or changing a checkpoint's policy, masks, RNG or execution requests.
"""
from __future__ import annotations

import time
import os
import re

from .boundary_ppo import ExternalInterruption
from .full_pvp_env import FullPVPBackend
from .trajectory import FrozenHumanMiss, HUMAN_DROP_PERIOD


class FrozenDuelBackend(FullPVPBackend):
    """Learner side only. Construct solely for a dedicated frozen evaluation."""

    def _paired_expiry(self):
        # A signed, dedicated evaluation only. A new read always cancels
        # the expired proposal before ANY key or held-input state changes.
        if not hasattr(self, '_duel_drop_pair'):
            legacy = os.environ.get('PVPBOT2_FROZEN_2229', '')
            candidate = os.environ.get('PVPBOT2_FROZEN_2230', '')
            source = os.environ.get('PVPBOT2_FROZEN_2230_SOURCE', '')
            # The jump-only observational run is a distinct validated lineage.
            # Never load a former distance/roll adapter by reusing its variables.
            restart = os.environ.get('PVPBOT2_RESTART_VERSION', '')
            signature = os.environ.get('PVPBOT2_RESTART_MASK', '')
            origin = os.environ.get('PVPBOT2_RESTART_SOURCE', '')
            if restart or signature or origin:
                self._duel_drop_pair = bool(
                    os.environ.get('PVPBOT2_FROZEN_DROP_PAIR_V2') == '1'
                    and not (legacy or candidate or source) and restart in ('2223','2224','2225','2226','2227','2228','2229')
                    and re.fullmatch('[0-9a-f]{64}',signature)
                    and re.fullmatch('[0-9a-f]{64}',origin))
                return self._duel_drop_pair
            self._duel_drop_pair = (os.environ.get('PVPBOT2_FROZEN_DROP_PAIR_V2')=='1'
                and bool((not candidate and not source and re.fullmatch('[0-9a-f]{64}', legacy))
                         or (not legacy and re.fullmatch('[0-9a-f]{64}', candidate)
                             and re.fullmatch('[0-9a-f]{64}', source))))
        return self._duel_drop_pair

    def handoff_manifest(self):
        pair = self._paired_expiry()
        return dict(version="frozen_duel_primary_read_v2" if pair else "frozen_duel_primary_read_v1", mode="frozen_model_evaluation",
                    transition_marker="frozen_human_miss", missed_decision_trainable=False,
                    replay_expired_action=False, consecutive_misses_allowed=2 if pair else 1,
                    max_late_s=HUMAN_DROP_PERIOD, max_step_gap_s=self.max_gap_s,
                    isolated_jitter_exception=False)

    def begin_next_episode(self, policy_version, *, seed=None):
        # The local sampler exists after start(). Arm at the closed boundary,
        # before reset, positioning and the very first combat observation.
        self._arm_frozen_duel()
        return super().begin_next_episode(policy_version, seed=seed)

    def _arm_frozen_duel(self):
        if (not self.started or self.active or not self.ledger.closed
                or self.opponent_styles not in (("frozen_model",), ("mirror_breakaway_v1",))
                or self.frozen_model_bundle is None or self.alternate_frozen_bundle is not None
                or self.paired_manifest or self.training_opponent_index is not None
                or self.start_protocol != "armed_commit_v2"
                or abs(self.control_period_s - HUMAN_DROP_PERIOD) > 1e-8
                or not self.local.sampler.human_handoff
                or getattr(self, "frozen_human_handoff", False)
                or (self.ledger.allow_short_miss_pair and not (self._paired_expiry()
                    and self.ledger.frozen_human_pair_v2 and self.ledger.frozen_human_handoff))):
            raise ExternalInterruption("D_frozen_duel_handoff_scope_mismatch")
        self.local.sampler.track_human_dispatch = True
        self.ledger.frozen_human_handoff = True
        if self._paired_expiry():
            self.ledger.allow_short_miss_pair = self.ledger.frozen_human_pair_v2 = True

    def _human_missed_decision(self):
        # Called by submit_sampled_action before cadence, roll, guard or input
        # state can be changed. A stale direction/None can also release keys.
        sampler = self.local.sampler
        if (self.opponent_style not in ("frozen_model", "mirror_breakaway_v1")
                or self.training_opponent_index is not None
                or not sampler.human_handoff or not sampler.track_human_dispatch
                or not self.ledger.frozen_human_handoff):
            raise ExternalInterruption("D_frozen_duel_handoff_scope_mismatch")
        row = self.local.row
        if self.ledger.draining or self._learner_recovery is not None or not row["input"]["enabled"]:
            return None
        sequence = row["sequence"]
        cutoff = sampler.human_dispatch_cutoff(sequence)
        if cutoff is None:
            if time.perf_counter() - row["read_ended"] > self.max_gap_s:
                raise ExternalInterruption("D_frozen_duel_stale_source_without_successor")
            return None
        next_sequence, ended, checked = cutoff
        if next_sequence != sequence + 1 or not 0 <= checked - ended <= HUMAN_DROP_PERIOD:
            raise ExternalInterruption("D_frozen_duel_missed_read_out_of_bounds")
        return FrozenHumanMiss(self.sample.action_id, sequence, next_sequence, ended, checked)

    def _combat_frame(self, row):
        # The sampler can mark human jitter when tracking read completion.
        # Machine evaluation retains the original, stricter timing contract.
        if row.get("frozen_human_jitter") is not None:
            raise ExternalInterruption("fixed_clock_observation_gap")
        if (self._frozen_human_miss is not None
                and (row.get("hp_micro") or {}).get("complete") is not True):
            raise ExternalInterruption("D_frozen_duel_incomplete_hp_on_miss")
        return super()._combat_frame(row)
