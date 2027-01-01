"""Pure observed gates for same-round frozen-opponent lock recovery."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import math

ENVIRONMENT_VERSION = 'frozen-opponent-bounded-movement-lock-recovery-v4'
RECOVERY_GUARD_VERSION = 'observed-internal-death-and-finite-riposte-wait-v2'
# Exact observed chain: backstab attempt -> attacker / receiver -> recovery.
# 27500 has unknown table semantics; its inclusion is empirical and deliberately
# not generalized to an ID range or the table's attack-window endpoint.
# 053 adds exactly the synchronized Riposte/receiver pair certified in
# full_tactics_001/riposte053_scope/certificate.json. Wait for actual observed
# exit as for backstab; no phase reconstruction, timer or terminal inference.
OBSERVED_CONTROL_CHAIN_IDS = frozenset((27031710, 27031719, 70000, 27500, 27031700, 70010))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class LockRecoveryConfig:
    # The scanner now verifies all 29 horizontal/vertical positions before
    # fallback movement. 202 measured about 7.7 s for one full pass, so the
    # former 20 s fault bound ended its third pass after only eight horizontal
    # positions. 30 s remains a finite failure limit, never a required wait.
    timeout_s: float = 30.0
    max_age_s: float = .075

    def __post_init__(self):
        if not finite(self.timeout_s) or not 0 < self.timeout_s <= 30:
            raise ValueError('bounded recovery timeout required')
        if not finite(self.max_age_s) or not 0 < self.max_age_s <= .075:
            raise ValueError('recovery cannot relax the 75ms observation limit')


def own_lock_reason(slots):
    if len(slots) != 2 or any(s.get('valid') is not True for s in slots):
        return 'invalid_pair'
    own, enemy = slots
    if own.get('lock_target_observed') is not True:
        return 'own_lock_unknown'
    if own.get('locked') is not True or own.get('lock_target_handle') is None:
        return 'own_lock_lost'
    if own.get('lock_target_handle') != enemy.get('local_id'):
        return 'own_lock_wrong_target'
    return None


def control_wait_reason(slots, now, config):
    """A fresh internal exit is authoritative; delayed public A/B are audit data."""
    wait = None
    for index, slot in enumerate(slots):
        if slot.get('valid') is not True or not finite(slot.get('hp')) or slot['hp'] <= 0:
            wait = wait or f'actor_{index}_not_alive'
            continue
        identifier = slot.get('animation_internal_id')
        phase, duration, stamp = (slot.get(k) for k in
            ('animation_elapsed_seconds', 'animation_duration_seconds', 'sample_ended'))
        if (slot.get('animation_clock_observed') is not True
                or slot.get('animation_clock_status') not in (None, 'observed')
                or type(identifier) is not int or identifier < 0
                or not finite(phase) or not finite(duration) or not 0 <= phase < duration
                or not finite(stamp) or not 0 <= now - stamp <= config.max_age_s):
            wait = wait or f'actor_{index}_control_clock_unknown'
            continue
        if identifier == 60502:
            # This is an input-recovery gate only. It neither settles HP nor
            # creates a worker terminal; the caller retains continuous samples.
            return f'actor_{index}_observed_internal_death'
        if identifier in OBSERVED_CONTROL_CHAIN_IDS:
            wait = wait or f'actor_{index}_observed_control_chain_{identifier}'
    return wait


def refill_control_wait_proof(row, config):
    """Defer starting camera movement on a just-observed floor-one refill.

    This is a maintenance input gate, not a death detector. A current complete
    HP interval can expose 1->max before the next actual death animation. The
    next real row is evaluated again; no timer, phase or terminal is inferred.
    Ordinary healing remains zero reward under the unchanged HP ledger.
    """
    if not isinstance(row, Mapping) or row.get('external_gap') is not False:
        return None
    now, slots, micro = row.get('read_ended'), row.get('slots'), row.get('hp_micro')
    if (not finite(now) or not isinstance(slots, (list, tuple)) or len(slots) != 2
            or not isinstance(micro, Mapping) or micro.get('complete') is not True
            or micro.get('through_at') != now or not finite(micro.get('from_at'))
            or not 0 < now - micro['from_at'] <= config.max_age_s
            or not isinstance(micro.get('events'), list)):
        return None
    for event in micro['events']:
        if not isinstance(event, Mapping) or event.get('actor') not in ('self', 'enemy'):
            continue
        actor = event['actor']
        index = 0 if actor == 'self' else 1
        slot = slots[index]
        if not isinstance(slot, Mapping):
            continue
        maximum, identity, stamp = slot.get('max_hp'), slot.get('local_id'), slot.get('sample_ended')
        at, previous_at = event.get('at'), event.get('previous_sample_at')
        if (slot.get('valid') is not True or type(identity) is not int
                or not finite(maximum) or maximum <= 1 or slot.get('hp') != maximum
                or event.get('kind') != 'healing' or event.get('reliable_interval') is not True
                or event.get('old') != 1 or event.get('new') != maximum
                or event.get('identity') != identity or event.get('max_hp') != maximum
                or not finite(stamp) or not 0 <= now - stamp <= config.max_age_s
                or not finite(at) or not finite(previous_at)
                or not micro['from_at'] <= previous_at < at <= stamp <= now
                or not 0 <= now - at <= config.max_age_s):
            continue
        starts, ends = micro.get('start'), micro.get('end')
        if not isinstance(starts, Mapping) or not isinstance(ends, Mapping):
            continue
        start, end = starts.get(actor), ends.get(actor)
        if (not isinstance(start, Mapping) or not isinstance(end, Mapping)
                or any(anchor.get('valid') is not True or anchor.get('identity') != identity
                       or anchor.get('max_hp') != maximum for anchor in (start, end))
                or end.get('hp') != maximum
                or not finite(end.get('at')) or not at <= end['at'] <= now):
            continue
        return dict(version='observed_floor_one_refill_relock_wait_v1',
            reason=f'actor_{index}_observed_floor_one_refill_pending_fresh_control',
            source_sequence=row.get('sequence'), source_at=now, actor=actor,
            slot_index=index, identity=identity, event_seq=event.get('event_seq'),
            event_at=at, previous_sample_at=previous_at, old_hp=1, new_hp=maximum,
            micro_from_at=micro['from_at'], micro_through_at=now,
            complete_hp_micro=True, defer_new_relock_only=True,
            reevaluate_on_next_actual_row=True, death_inferred=False,
            terminal_inferred=False, phase_reconstructed=False, reward_changed=False)
    return None
