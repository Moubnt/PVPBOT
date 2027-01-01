"""Opt-in stationary target for the zero-RL D mechanical diagnostic only.

No new worker policy or lifecycle: the existing worker's passive script receives
the same D round, deadline, and required terminal receipt as a reactive script.
Imports/constructors never acquire input. Normal FullPVPBackend is unchanged.
"""
import math

from .full_pvp_env import FullPVPBackend
from .lock_recovery import own_lock_reason


VERSION = "D-stationary-mechanical-v1"


def stationary_target_action(action, mask, slots, now):
    """Deterministic diagnostic follow, using only current public geometry.

    Return the actual scripted action and an audit record. This is neither a
    policy mask nor maintenance movement; every W/None/Light goes in the ledger.
    None at distance <=1m releases W. No clocks, HP, or rewards are altered.
    """
    chosen = [int(value) for value in action]
    if len(chosen) != 3 or chosen[0] != 0 or chosen[1] != 0 or chosen[2] not in (0, 2):
        raise ValueError("Stationary follow only accepts the None/Light mechanical script")
    if len(mask) != 16 or not all(mask[index] for index in (0, 9, 12)):
        raise ValueError("Stationary follow requires valid D mechanical masks")
    audit = dict(version=VERSION, is_reinforcement_learning=False, observed_at=now,
                 distance_m=None, target_distance_m=1.0, reason=None,
                 movement_is="recorded_script_direction_not_maintenance")
    def hold(reason):
        audit['reason'] = reason
        return [0, 0, 0], audit
    if sum(mask) == 3:
        return hold('unique_none_boundary')
    reason = own_lock_reason(slots)
    if reason is not None:
        return hold(reason)
    own, enemy = slots
    for slot in slots:
        stamp = slot.get('sample_ended')
        values = [stamp, slot.get('hp'), slot.get('position_x'), slot.get('position_z')]
        if (any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
                or not 0 <= now - stamp <= .075 or slot['hp'] <= 0):
            return hold('geometry_or_life_unavailable')
    distance = math.hypot(enemy['position_x'] - own['position_x'], enemy['position_z'] - own['position_z'])
    audit['distance_m'] = distance
    if distance > 1.0:
        if not mask[1]:
            return hold('forward_mechanically_unavailable')
        audit['reason'] = 'follow_observed_target_without_light'
        return [1, 0, 0], audit
    if chosen[2] == 2 and not mask[14]:
        raise ValueError("Stationary script tried a mechanically unavailable Light")
    audit['reason'] = 'in_range_release_forward_keep_light_schedule'
    return chosen, audit


class StationaryDiagnosticBackend(FullPVPBackend):
    """Explicit diagnostic adapter; never used by the training CLI.

FullPVPBackend deliberately accepts only training opponent styles. Keep that
restriction intact: initialise its normal state, then opt this isolated class
into the already implemented passive worker style. Its inherited begin method
retains require_terminal_receipt=True and every existing death/tail check.
"""

    def __init__(self, root, output, run_id, *, capture=True, max_round_seconds=180.):
        super().__init__(root, output, run_id, capture=capture,
                         opponent_styles=("pressure",), max_round_seconds=max_round_seconds)
        self.opponent_styles = ("passive",)
        self._diagnostic_begin_pending = False

    def begin_next_episode(self, policy_version, *, seed=None):
        if self._diagnostic_begin_pending:
            raise RuntimeError("Stationary diagnostic begin already pending")
        self._diagnostic_begin_pending = True
        try:
            return super().begin_next_episode(policy_version, seed=seed)
        finally:
            self._diagnostic_begin_pending = False

    def _prepare(self, *, position=True):
        # During _reset, need_reset stays true: preserve its lock-only prepare.
        # Only the final paused precombat prepare uses existing P0's 1 m target.
        # This is maintenance, before the real D baseline/reward ledger begins.
        stationary_position = self._diagnostic_begin_pending and not self.need_reset
        return super()._prepare(position=position or stationary_position)

    def public_configuration(self):
        result = super().public_configuration()
        result["scenario"].update(initial_distance_forced=True,
                                  precombat_target_distance_m=1.0)
        result["mechanical_diagnostic"] = dict(
            version=VERSION, only_for_diagnostic=True, reinforcement_learning=False,
            opponent="existing_worker_passive", opponent_requests="none",
            opponent_continuous_observation=True, require_terminal_receipt=True,
            precombat_positioning="existing_P0_prepare_target_1m_after_full_reset",
            light_trade_follow="observed_locked_distance_gt_1m_W_None; within_1m_None_scheduled_Light; actual_script_actions_logged",
            stationary_means="no combat policy input; movement from hits or game physics is observed",
            tail_coverage="unchanged_FullPVPBackend")
        return result
