"""Finite same-life range recovery before relock; all I/O is injected.

This is maintenance, not policy pursuit, reset, or an HP observation source.
The legacy Q/camera scan retains its own separate three-second movement budget.
"""
from __future__ import annotations

import math
import time

from .lock_recovery import LockRecoveryConfig, control_wait_reason

# 036: actual lost lock at9.722m skipped the old24m gate and the scanner
# walked farther away; the same round relocked at6.788m without walking.
# These are bounded maintenance settings, not universal game lock ranges.
# 194: lost at7.716m, skipped the8m gate; full camera sweeps failed and
# blind fallback W increased distance to12m. Use a maintenance-only margin;
# active policy distance8 rules and the original deadline/budgets do not change.
VERSION = 'lost-lock-only-range7-to6p5-walk-probes-v3'
TRIGGER_DISTANCE_M = 7.
TARGET_DISTANCE_M = 6.5
PROBE_S = .25
MAX_MOVEMENT_S = 8.
MAX_PROBES = 32
NO_PROGRESS_S = 4.
POLL_S = .025


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _slots(pair):
    if isinstance(pair, dict):
        values = pair.get('slots', [])
    elif isinstance(pair, (list, tuple)):
        values = pair
    else:
        values = (pair.self_state, pair.enemy_state)
    return [dict(value) if isinstance(value, dict) else value.to_dict() for value in values]


def recover_relock_range(*, read_pair, press_direction, release_inputs, wait,
                         check_cancelled, clock=time.perf_counter, deadline=None,
                         prepare_input=lambda: None, proof=None, event=lambda row: None,
                         _scanner_direction=None, _scanner_budget_s=None):
    """Walk only after a fresh observed lock loss farther than7m, to6.5m.

    Callbacks retain exclusive input ownership. ``wait`` is interruptible and
    returns True on cancellation. The caller's original recovery deadline is
    used unchanged. The mutable proof survives exceptions for failure audit.
    Private scanner arguments reuse the same guards for a short fallback at
    any observed distance; budget exhaustion returns to the original scanner.
    Defaults retain the established 7m -> 6.5m path and independent budget.
    """
    scanner = _scanner_direction is not None or _scanner_budget_s is not None
    if scanner and (_scanner_direction not in ('w', 'a') or not _finite(_scanner_budget_s)
                    or not 0 < _scanner_budget_s <= 3.):
        raise ValueError('range_recovery_scanner_probe_arguments_invalid')
    max_movement_s = _scanner_budget_s if scanner else MAX_MOVEMENT_S
    max_probes = math.ceil(max_movement_s/PROBE_S) if scanner else MAX_PROBES
    target_distance = TARGET_DISTANCE_M
    started = clock()
    if deadline is None:
        deadline = started + LockRecoveryConfig().timeout_s
    if not _finite(deadline):
        raise ValueError('range_recovery_deadline_invalid')
    proof = {} if proof is None else proof
    proof.update(version='scanner-feedback-probes-v1' if scanner else VERSION, entered=False, status='checking', started_at=started,
        deadline=deadline, trigger_distance_m=TRIGGER_DISTANCE_M, target_distance_m=TARGET_DISTANCE_M,
        movement=dict(used_s=0., requested_s=0., steps=0, max_movement_s=max_movement_s,
                      max_movement_steps=max_probes, probe_s=PROBE_S),
        no_progress_limit_s=NO_PROGRESS_S, probes=[], guard_waits=[],
        maintenance_only=True, position_or_hp_reset=False, sampler_rows_created=0)
    movement = proof['movement']
    identities = None
    last_guard = None

    def check():
        check_cancelled()
        if clock() >= deadline:
            raise TimeoutError('range_recovery_total_deadline')

    def observe(pair=None, read_started=None):
        nonlocal identities
        check()
        before = clock() if read_started is None else read_started
        if pair is None:
            pair = read_pair()
        now = clock()
        check()
        slots = _slots(pair)
        if len(slots) != 2:
            raise RuntimeError('range_recovery_pair_unknown')
        current_ids = tuple(s.get('local_id') for s in slots)
        if (any(type(value) is not int or value <= 0 for value in current_ids)
                or current_ids[0] == current_ids[1]):
            raise RuntimeError('range_recovery_identity_unknown')
        if identities is None:
            identities = current_ids
            proof['identities'] = list(identities)
        elif current_ids != identities:
            raise RuntimeError('range_recovery_identity_changed')
        for slot in slots:
            errors = slot.get('read_errors') or {}
            if (slot.get('valid') is not True or not _finite(slot.get('hp')) or slot['hp'] <= 0
                    or 'hp' in errors or 60502 in (slot.get('animation_a'), slot.get('animation_b'),
                                                   slot.get('animation_internal_id'))):
                raise RuntimeError('range_recovery_pair_invalid_or_dead')
            if (any(not _finite(slot.get('position_' + axis)) for axis in ('x', 'z'))
                    or any('position_' + axis in errors for axis in ('x', 'z'))):
                raise RuntimeError('range_recovery_position_unknown')
            # Legacy synchronous read_pair has no slot timestamps. Its measured
            # read START is a conservative oldest bound, not an invented sample.
            # This copy is only for the maintenance guard, never the HP sampler.
            stamp = slot.get('sample_ended', before)
            if not _finite(stamp) or not 0 <= now-stamp <= .075:
                raise RuntimeError('range_recovery_position_stale')
            slot['sample_ended'] = stamp
        own, enemy = slots
        if own.get('lock_target_observed') is not True or 'lock_target_handle' in (own.get('read_errors') or {}):
            raise RuntimeError('range_recovery_lock_unknown')
        target = own.get('lock_target_handle')
        correct = own.get('locked') is True and target == enemy['local_id']
        # An observed wrong target is left to the original Q scanner. Never
        # approach using a target whose lock has not actually been released.
        lost = own.get('locked') is False and target is None
        distance = math.hypot(own['position_x']-enemy['position_x'], own['position_z']-enemy['position_z'])
        guard = control_wait_reason(slots, now, LockRecoveryConfig())
        if any('animation_clock' in (s.get('read_errors') or {}) for s in slots):
            guard = guard or 'animation_clock_read_error'
        proof.update(last_distance_m=distance, last_pair_read_interval=[before, now],
            freshness_basis='existing_slot_stamp_or_measured_synchronous_pair_read_start',
            current_correct_lock=correct)
        return distance, lost, correct, guard

    def finish(reason, *, status='complete'):
        proof.update(status=status, reason=reason, completed_at=clock())
        event(dict(event='relock_range_recovery_finished', **proof))
        return proof

    try:
        check()
        initial_started = clock()
        initial_pair = read_pair()
        if scanner:
            # Unlike optional pre-scan eligibility, a requested fallback must
            # prove fresh same-life geometry before it may emit any key.
            distance, lost, correct, guard = observe(initial_pair, initial_started)
            target_distance = max(2., distance-1.)
            proof.update(distance_initial_m=distance, trigger_distance_m=None,
                target_distance_m=target_distance, first_direction=_scanner_direction,
                local_deadline=started+max_movement_s)
            if correct or not lost:
                return finish('correct_lock_restored' if correct else 'observed_other_target_return_to_scanner')
        else:
            initial_slots = _slots(initial_pair)
            if len(initial_slots) != 2:
                return finish('pair_unknown_no_range_inputs', status='skipped')
            own, enemy = initial_slots
            if not (own.get('lock_target_observed') is True and own.get('locked') is False
                    and own.get('lock_target_handle') is None):
                return finish('not_observed_unlocked', status='skipped')
            positions = [s.get('position_'+axis) for s in initial_slots for axis in ('x', 'z')]
            if not all(_finite(value) for value in positions):
                return finish('position_unknown_no_range_inputs', status='skipped')
            initial = math.hypot(positions[0]-positions[2], positions[1]-positions[3])
            proof['distance_initial_m'] = initial
            if initial <= TRIGGER_DISTANCE_M:
                return finish('within_original_scan_range', status='skipped')

            distance, lost, correct, guard = observe(initial_pair, initial_started)
            if correct or not lost or distance <= TRIGGER_DISTANCE_M:
                return finish('eligibility_changed_before_range_inputs', status='skipped')
        proof['entered'] = True
        event(dict(event='relock_range_recovery_begin', **proof))
        progress_at = clock()
        best_distance = distance
        direction_index = ('w', 'a', 's', 'd').index(_scanner_direction) if scanner else 0
        prepared = False
        while True:
            check()
            if correct or distance <= target_distance:
                return finish('correct_lock_restored' if correct else 'target_range_reached')
            if not lost:
                return finish('observed_other_target_return_to_scanner')
            if scanner and clock()-started >= max_movement_s-.001:
                return finish('scanner_probe_budget_return_to_scanner')
            if clock()-progress_at >= NO_PROGRESS_S:
                raise TimeoutError('range_recovery_no_progress')
            if guard:
                release_inputs()
                if guard != last_guard:
                    entry = dict(at=clock(), reason=guard)
                    proof['guard_waits'].append(entry)
                    event(dict(event='relock_range_recovery_guard_wait', **entry))
                last_guard = guard
                wait_s = min(POLL_S, max(0., deadline-clock()))
                if scanner:
                    wait_s = min(wait_s, max(0., started+max_movement_s-clock()))
                if wait(wait_s):
                    raise RuntimeError('range_recovery_cancelled')
                distance, lost, correct, guard = observe()
                continue
            last_guard = None
            if not prepared:
                prepare_input()
                prepared = True
                distance, lost, correct, guard = observe()
                continue
            remaining = max_movement_s-max(movement['used_s'], movement['requested_s'])
            if scanner:
                remaining = min(remaining, started+max_movement_s-clock())
            if movement['steps'] >= max_probes or remaining <= .001:
                if scanner:
                    return finish('scanner_probe_budget_return_to_scanner')
                raise TimeoutError('range_recovery_movement_budget_exhausted')
            hold_s = min(PROBE_S, remaining, deadline-clock())
            key = ('w', 'a', 's', 'd')[direction_index % 4]
            before_distance = distance
            release_inputs()
            check()
            began = clock()
            movement['steps'] += 1
            movement['requested_s'] += hold_s
            try:
                press_direction(key)
                while clock()-began < hold_s:
                    check()
                    delay = min(POLL_S, max(0., hold_s-(clock()-began)), max(0., deadline-clock()))
                    if wait(delay):
                        raise RuntimeError('range_recovery_cancelled')
                    distance, lost, correct, guard = observe()
                    if (guard or correct or not lost or distance <= target_distance
                            or (scanner and distance > before_distance+.02)):
                        break
            finally:
                release_inputs()
                movement['used_s'] += max(0., clock()-began)
            probe = dict(key=key, started_at=began, completed_at=clock(),
                         before_m=before_distance, after_m=distance, guard=guard)
            proof['probes'].append(probe)
            event(dict(event='relock_range_recovery_probe', **probe))
            if movement['used_s'] > max_movement_s + 1e-6:
                raise TimeoutError('range_recovery_actual_movement_budget_exceeded')
            if distance >= before_distance-.02:
                direction_index += 1
            if distance < best_distance-.2:
                best_distance = distance
                progress_at = clock()
    except BaseException as error:
        proof.update(status='failed', reason=str(error), completed_at=clock())
        event(dict(event='relock_range_recovery_failed', **proof))
        raise
    finally:
        if proof['entered'] or scanner:
            release_inputs()
