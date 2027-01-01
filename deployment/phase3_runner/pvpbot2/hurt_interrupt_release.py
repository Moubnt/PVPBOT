"""Observed hurt edges for the opt-in interrupted-tactic release contract.

This detector never acts on public A/B or invents a missing animation phase.
It performs no I/O; the existing input owner applies an accepted edge.
"""
from .tactic_confirmation import _clock, _new_instance, _finite
from .guard_break_cost import ANIMATION_ID as GUARD_BREAK_ID, capture_context

VERSION = 'observed_new_hurt_releases_old_tactics_v1'
GUARD_BREAK_REVISION = 'verified_guard_break_source_onset_release_v1'
MAX_EDGE_S = .075


class HurtInterruptEdges:
    def __init__(self, hurt_ids):
        # GuardBreak has its own verified defensive provenance. It must not
        # depend on the unrelated list admitting ordinary attack animations.
        self.hurt_ids = frozenset(hurt_ids) | {GUARD_BREAK_ID}
        self.reset()

    def reset(self):
        self.previous = None

    def observe(self, row, *, control_available):
        previous, self.previous = self.previous, None
        now = row.get('read_ended')
        sequence = row.get('sequence')
        slots = row.get('slots', ())
        if (not control_available or row.get('external_gap') or len(slots) != 2
                or not _finite(now) or type(sequence) is not int
                or row.get('input', {}).get('enabled') is not True):
            return None
        identities = tuple(slot.get('local_id') for slot in slots)
        if any(identity in (None, '', 0) for identity in identities):
            return None
        for slot in slots:
            stamp = slot.get('sample_ended')
            if (slot.get('valid') is not True or not _finite(slot.get('hp')) or slot['hp'] <= 0
                    or slot.get('death_animation') is True or slot.get('self_death_animation') is True
                    or not _finite(stamp) or not 0 <= now-stamp <= MAX_EDGE_S):
                return None
        own = slots[0]
        current = _clock(own, now)
        if current is None or own.get('animation_speed') != 1.:
            return None
        self.previous = dict(at=now, identities=identities, clock=current,
                             sequence=row.get('sequence'), guard_source=capture_context(row))
        if (previous is None or previous['identities'] != identities
                or not 0 < now-previous['at'] <= MAX_EDGE_S
                or row.get('sequence') != previous['sequence']+1):
            return None
        if (previous['clock']['animation_id'] == current['animation_id']
                and abs(previous['clock']['duration_s']-current['duration_s']) > 1e-5):
            return None
        onset = _new_instance(previous['clock'], current)
        if current['animation_id'] not in self.hurt_ids or onset is None:
            return None
        guard_proof = {}
        if current['animation_id'] == GUARD_BREAK_ID:
            source = previous['guard_source']
            # Reuse the cost mechanism's observed source, not its coefficient
            # or stamina threshold. GuardDamage may precede a real GuardBreak;
            # a late fragment/public A/B/zero stamina alone proves no onset.
            if (current['elapsed_s'] > now-previous['at']+1/30
                    or not source
                    or not (source['actual_guard_held'] is True
                            or source['observed_guard_clock'] is not None
                            or source['observed_defensive_response_clock'] is not None)):
                return None
            guard_proof = dict(guard_break_revision=GUARD_BREAK_REVISION,
                               Guard_source=source, cost_coefficient_not_consulted=True)
        return dict(version=VERSION, observed_at=now, sequence=row['sequence'],
                    source_sequence=previous['sequence'], actor_identities=list(identities),
                    previous_clock=previous['clock'], result_clock=current,
                    onset_kind=onset, reason='reliable_new_hurt_instance',
                    public_animation_ids_used=False, repeats_on_same_hurt_frames=False,
                    **guard_proof)
