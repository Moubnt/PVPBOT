"""Bounded, cancellable neutral-stop then one sampled Light pulse.

Owned by InputRuntime's state lock and existing scheduler. No game I/O,
blocking waits, future-script information or inferred attack success.
"""
from collections import deque
from copy import deepcopy
import math

from .tactic_confirmation import _clock
from .melee_hurt_scope import SHARED_HURT_LIFECYCLE_IDS
from .guard_break_cost import ANIMATION_ID as GUARD_BREAK_ID

VERSION = 'neutral_stop_first_light_frame_ready_v5'
TRANSITION_VERSION = 'neutral_stop_first_light_ready_transition_v6'
READY_TRANSITION_IDS = frozenset((10026020,10026030))
SOURCE_BODY_IDS = frozenset((10000000, 10020110, 10020111, 10020112, 10020113, 10020210))
STOP_BODY_IDS = frozenset((10022200, 10022100, 10022101, 10022102, 10022103, 10026020, 10026030))
NEUTRAL_STOP_S = 1 / 30
DIRECT_IDLE_MIN_PHASE_S = .1
# Both observed 26020/26030 stop bodies have 1.17 RightAttack cancel=4 TAE.
# 273: 26020 was incorrectly cancelling a sampled Light before key dispatch.
# 267/006 ignored an earlier pulse;
# 267/007 confirmed first Light with a fresh pulse at phase .1167.
TRANSITION_LIGHT_CANCEL_S = 4 / 30
MAX_STOP_PREFIX_S = .250
STOP_RECHECK_S = .005
MAX_SOURCE_AGE_S = .075
MAX_PROOF_AGE_S = .025
MAX_DISPATCH_LATENESS_S = .015
CONFIRMATION_TIMEOUT_S = .35
LIGHT1_ANIMATION_ID = 27032000
FIELDS = frozenset(('version', 'actor_id', 'sequence', 'sampled_at', 'body_animation_id'))
MOVEMENT = frozenset(('w', 'a', 's', 'd'))
CLOCK_ERRORS = frozenset(('animation_clock', 'animation_internal_id', 'animation_elapsed_seconds',
                          'animation_duration_seconds', 'animation_clock_companion', 'animation_speed'))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_source(source):
    if (not isinstance(source, dict) or set(source) != FIELDS or source['version'] not in (VERSION, TRANSITION_VERSION)
            or type(source['actor_id']) is not int or source['actor_id'] <= 0
            or type(source['sequence']) is not int or source['sequence'] < 0
            or not finite(source['sampled_at'])
            or type(source['body_animation_id']) is not int
            or source['body_animation_id'] not in (SOURCE_BODY_IDS if source['version'] == VERSION else READY_TRANSITION_IDS)):
        raise ValueError('invalid neutral-stop first-Light source')


def _hurt_tail(previous, row, clock, public, slots):
    """Carry only continuous, channel-specific evidence of the same prior hit.

    This identifies a request that may WAIT. It never authorizes a key press.
    Both public channels must independently clear before normal dispatch.
    """
    body = clock['animation_id']
    own, foe = slots
    pair = (own['local_id'], foe['local_id'], own['hp'])
    stamp, seq = row['read_ended'], row['sequence']
    if any(type(i) is not int for i in public):
        return None
    if body in SHARED_HURT_LIFECYCLE_IDS and public == (body, body):
        return dict(animation=body, pair=pair, channels=(0, 1), ended=stamp,
                    at=stamp, seq=seq, moving=False)
    if not previous:
        return None
    prior = previous.get('hurt_tail')
    if (not prior or prior['pair'] != pair or seq - prior['seq'] not in (0, 1)
            or not 0 < stamp - prior['at'] <= MAX_SOURCE_AGE_S
            or stamp - prior['ended'] > MAX_STOP_PREFIX_S):
        return None
    # Require a sampled entry into Run. A random public hit marker on
    # locomotion, a clock hole or another actor cannot open this path.
    if not prior['moving']:
        if body != 10020210 or clock['elapsed_s'] > NEUTRAL_STOP_S * 1.5:
            return None
    elif body != 10020210 and body not in STOP_BODY_IDS and body != 10000000:
        return None
    old = prior['animation']
    if any(i != old and i not in SOURCE_BODY_IDS | STOP_BODY_IDS for i in public):
        return None
    remaining = tuple(i for i, v in enumerate(public) if v == old)
    if not remaining or not set(remaining).issubset(prior['channels']):
        return None
    return dict(prior, channels=remaining, moving=True, seq=seq, at=stamp)


def observation(row, now, control_available, *, previous=None):
    invalid = dict(kind='invalid', reason='unreliable_stop_light_observation')
    if (not isinstance(row, dict) or type(row.get('sequence')) is not int
            or row['sequence'] < 0 or not finite(row.get('read_ended'))):
        return invalid
    base = dict(sequence=row['sequence'], sampled_at=row['read_ended'])
    slots, inputs = row.get('slots'), row.get('input')
    if (not control_available or row.get('external_gap') or not isinstance(inputs, dict)
            or inputs.get('enabled') is not True or inputs.get('fault_reason')
            or inputs.get('maintenance_inputs_permitted') is True
            or inputs.get('control_owner', 'policy') != 'policy'
            or not isinstance(slots, (list, tuple)) or len(slots) != 2
            or not 0 <= now - row['read_ended'] <= MAX_SOURCE_AGE_S):
        return dict(base, kind='invalid', reason='control_gap_or_stale_source')
    for slot in slots:
        if (not isinstance(slot, dict) or slot.get('valid') is not True
                or type(slot.get('local_id')) is not int or slot['local_id'] <= 0
                or not finite(slot.get('hp')) or slot['hp'] <= 0
                or slot.get('death_animation') is True or not finite(slot.get('sample_ended'))
                or not 0 <= row['read_ended'] - slot['sample_ended'] <= MAX_PROOF_AGE_S):
            return dict(base, kind='invalid', reason='invalid_or_dead_actor')
    own = slots[0]
    base.update(actor_id=own['local_id'], oldest_slot_at=min(slot['sample_ended'] for slot in slots))
    held, pending = inputs.get('held'), inputs.get('pending')
    if (not isinstance(held, (list, tuple)) or not isinstance(pending, dict)
            or set(held) - MOVEMENT - {'space'} or set(pending) - {'light'}):
        return dict(base, kind='invalid', reason='observed_keys_changed')
    clock, errors = _clock(own, row['read_ended']), own.get('read_errors')
    identities = [own.get(key) for key in ('animation_a', 'animation_b', 'animation_internal_id')]
    if any(type(i) is int and i in (60502, GUARD_BREAK_ID) for i in identities):
        return dict(base, kind='invalid', reason='known_hurt_or_death_animation')
    if any(type(i) is int and i in SHARED_HURT_LIFECYCLE_IDS for i in identities):
        tail = None
        if (clock and own.get('animation_speed') == 1. and isinstance(errors, dict)
                and not CLOCK_ERRORS.intersection(errors)
                and not {'animation_a', 'animation_b', 'hp'}.intersection(errors)
                and own.get('animation_clock_companion') is None):
            tail = _hurt_tail(previous, row, clock, tuple(identities[:2]), slots)
        if tail:
            base['hurt_tail'] = tail
        if not tail or not tail['moving']:
            return dict(base, kind='invalid', reason='known_hurt_or_death_animation')
    if (own.get('animation_speed') != 1. or not isinstance(errors, dict)
            or own.get('animation_clock_companion') is not None):
        return dict(base, **invalid)
    if (clock is None and own.get('animation_clock_observed') is False
            and own.get('animation_clock_status') == 'unavailable'
            and not (CLOCK_ERRORS - {'animation_clock'}).intersection(errors)):
        # A read=write ring transition is uncertainty, never a ready proof.
        # Known public non-locomotion bodies still rule out the selected prefix.
        if any(type(identifier) is int and identifier > 0
               and identifier not in SOURCE_BODY_IDS | STOP_BODY_IDS for identifier in identities[:2]):
            return dict(base, kind='invalid', reason='source_animation_changed')
        return dict(base, kind='unknown', reason='stop_light_clock_temporarily_unavailable')
    if clock is None or CLOCK_ERRORS.intersection(errors):
        return dict(base, **invalid)
    base.update(body_animation_id=clock['animation_id'], clock=clock,
                public_animation_ids=tuple(identities[:2]))
    if clock['animation_id'] not in SOURCE_BODY_IDS | STOP_BODY_IDS:
        return dict(base, kind='invalid', reason='source_animation_changed')
    return dict(base, kind='allowed')


class StopLightExecution:
    def __init__(self, runtime):
        self.runtime = runtime
        self.wait = self.latest = None
        self.commitment = None
        self.results = deque()

    def emit(self, event, **payload):
        record = dict(event=event, version=VERSION, monotonic=self.runtime.clock(), **deepcopy(payload))
        self.results.append(record)
        self.runtime._emit(event, version=VERSION, **deepcopy(payload))
        return record

    def reject(self, request, reason):
        return self.emit('stop_light_cancelled', request_id=request.request_id, status='cancelled',
                         source=request.stop_light_source, stop_at=None, scheduled_light_at=None,
                         actual_light_at=None, cancel_reason=reason, reason=reason,
                         sampled_action_unchanged=True, light_pressed=False)

    def cancel(self, reason):
        wait, self.wait = self.wait, None
        commitment, self.commitment = self.commitment, None
        if commitment is None:
            return None
        rt = self.runtime
        if commitment['stage'] == 'fired':
            return self.emit('stop_light_commitment_released', **commitment, status='released',
                             reason=reason, sampled_action_unchanged=True)
        if wait is not None:
            rt._cancel_key_schedule('light', wait['request_id'], reason)
        payload = dict(wait or commitment)
        payload['light_pressed'] = False
        return self.emit('stop_light_cancelled', **payload, status='cancelled',
                         cancel_reason=reason, reason=reason, sampled_action_unchanged=True)

    def reserve(self, request):
        self.commitment = dict(request_id=request.request_id, source=deepcopy(request.stop_light_source),
                               source_public_ids=tuple(self.latest.get('public_animation_ids', ())),
                               stage='queued', actual_light_at=None, light_pressed=False)

    def _finish_fired(self, reason, *, confirmed=False, observed_at=None):
        commitment, self.commitment = self.commitment, None
        return self.emit('stop_light_commitment_released', **commitment,
                         status='confirmed' if confirmed else 'released', reason=reason,
                         observed_at=observed_at, sampled_action_unchanged=True)

    def _observe_fired(self, row, control_available):
        commitment, rt = self.commitment, self.runtime
        now = rt.clock()
        inputs = row.get('input') if isinstance(row, dict) else None
        if (not control_available or not rt._enabled or rt._halt.is_set()
                or not isinstance(row, dict) or row.get('external_gap')
                or not isinstance(inputs, dict) or inputs.get('enabled') is not True
                or inputs.get('fault_reason')
                or inputs.get('control_owner', 'policy') != 'policy'):
            return self._finish_fired('control_or_observation_gap')
        sampled_at = row.get('read_ended')
        if finite(sampled_at) and sampled_at >= commitment['actual_light_at']:
            slots = row.get('slots')
            own = slots[0] if isinstance(slots, (list, tuple)) and len(slots) == 2 else None
            slots_reliable = (isinstance(slots, (list, tuple)) and len(slots) == 2
                and all(isinstance(slot, dict) and slot.get('valid') is True
                        and finite(slot.get('hp')) and slot['hp'] >= 0
                        and finite(slot.get('sample_ended'))
                        and 0 <= sampled_at - slot['sample_ended'] <= MAX_PROOF_AGE_S
                        for slot in slots))
            if (slots_reliable and 0 <= now - sampled_at <= MAX_SOURCE_AGE_S):
                if own.get('local_id') != commitment['source']['actor_id']:
                    return self._finish_fired('source_actor_changed', observed_at=sampled_at)
                errors = own.get('read_errors')
                clock = _clock(own, sampled_at)
                reliable_clock = (clock is not None and isinstance(errors, dict)
                                  and not CLOCK_ERRORS.intersection(errors)
                                  and own.get('animation_clock_companion') is None)
                identities = [own.get(key) for key in ('animation_a', 'animation_b')
                              if isinstance(errors, dict) and key not in errors]
                if reliable_clock:
                    identities.append(clock['animation_id'])
                if (own.get('death_animation') is True or
                        (finite(own.get('hp')) and own['hp'] <= 0) or
                        any(type(i) is int and i in SHARED_HURT_LIFECYCLE_IDS | {60502, GUARD_BREAK_ID}
                            for i in identities)):
                    return self._finish_fired('hurt_or_death_observed', observed_at=sampled_at)
                fresh_public_light = (LIGHT1_ANIMATION_ID in identities[:2]
                    and LIGHT1_ANIMATION_ID not in commitment.get('source_public_ids', ()))
                if fresh_public_light or (reliable_clock and clock['animation_id'] == LIGHT1_ANIMATION_ID):
                    return self._finish_fired('light1_animation_observed', confirmed=True,
                                              observed_at=sampled_at)
                if (reliable_clock
                        and clock['animation_id'] not in SOURCE_BODY_IDS | STOP_BODY_IDS):
                    return self._finish_fired('incompatible_animation_observed',
                                              observed_at=sampled_at)
        # An unknown clock is neither acceptance nor rejection. The bound is
        # measured from the actual key press, including delayed public A/B.
        if now >= commitment['deadline_at']:
            return self._finish_fired('confirmation_timeout_unknown', observed_at=sampled_at)
        return None

    def observe(self, row, control_available):
        if self.commitment is not None and self.commitment['stage'] == 'fired':
            return self._observe_fired(row, control_available)
        proof = observation(row, self.runtime.clock(), control_available, previous=self.latest)
        # A fresh hit cannot be treated as a continuation of an already
        # cleared tail. No second command, no re-arming after cancellation.
        if self.wait is not None and self.wait.get('recovery_pair'):
            slots = row.get('slots') if isinstance(row, dict) else None
            if proof['kind'] == 'allowed':
                own, foe = slots
                pair = (own['local_id'], foe['local_id'], own['hp'])
                public = proof['public_animation_ids']
                if (pair != self.wait['recovery_pair']
                        or (not proof.get('hurt_tail') and any(
                            type(i) is not int or i not in SOURCE_BODY_IDS | STOP_BODY_IDS for i in public))
                        or {'animation_a','animation_b','hp'}.intersection(own['read_errors'])):
                    proof = dict(kind='invalid', reason='recovery_interrupted')
            elif proof['kind'] == 'unknown':
                proof = dict(kind='invalid', reason='recovery_clock_unavailable')
        # Invalid proofs cancel immediately; an out-of-order read cannot revive
        # the wait. Valid reads are ordered by real read time, then sequence.
        if proof['kind'] == 'invalid':
            self.latest = proof
            return self.cancel(proof['reason'])
        order = lambda item: (item.get('sampled_at', -math.inf), item.get('sequence', -1))
        if self.latest is not None and order(proof) <= order(self.latest):
            return None
        self.latest = proof
        if self.wait is not None:
            wait, rt = self.wait, self.runtime
            if (proof.get('actor_id') != wait['source']['actor_id']
                    or wait['tactic_epoch'] != rt._tactic_epoch
                    or not rt._enabled or rt._halt.is_set()):
                return self.cancel('source_actor_or_control_changed')
            if (set(rt.backend.held) != ({'space'} if wait['space_held'] else set())
                    or rt._pending != {'light': wait['request_id']}):
                return self.cancel('physical_keys_changed_before_light')
            if proof['kind'] == 'unknown':
                wait['idle_ready_since'] = None
                if rt.clock() >= wait['scheduled_light_at']:
                    return self.cancel('clock_unavailable_at_stop_light_deadline')
                wait['awaiting_clock'] = True
                return None
            if wait.get('awaiting_clock') and proof['sampled_at'] > wait['scheduled_light_at']:
                return self.cancel('clock_recovered_after_stop_light_deadline')
            wait['awaiting_clock'] = False
            if proof['body_animation_id'] == 10000000:
                if wait.get('idle_ready_since') is None:
                    wait['idle_ready_since'] = proof['sampled_at']
            else:
                wait['idle_ready_since'] = None
            reason = self.proof_reason(self.wait['source'], initial=False)
            if reason:
                return self.cancel(reason)
        return None

    def proof_reason(self, source, *, initial):
        rt, proof = self.runtime, self.latest
        if not rt._enabled or rt._halt.is_set():
            return 'control_unavailable'
        if initial and not 0 <= rt.clock() - source['sampled_at'] <= MAX_SOURCE_AGE_S:
            return 'sampled_source_stale'
        if (proof is None or proof['kind'] != 'allowed'
                or proof.get('actor_id') != source['actor_id']
                or proof['sequence'] < source['sequence'] or proof['sampled_at'] < source['sampled_at']):
            return 'source_or_actor_changed'
        if not 0 <= rt.clock() - proof['oldest_slot_at'] <= (MAX_SOURCE_AGE_S if initial else MAX_PROOF_AGE_S):
            return 'latest_source_stale'
        if initial and proof.get('hurt_tail') and source['body_animation_id'] != 10020210:
            return 'still_recovering_without_running_source'
        if initial and proof['body_animation_id'] != source['body_animation_id']:
            return 'source_animation_changed'
        if (initial and source['version'] == TRANSITION_VERSION
                and proof['clock']['elapsed_s'] + NEUTRAL_STOP_S < TRANSITION_LIGHT_CANCEL_S):
            return 'transition_source_before_light_cancel_lead'
        if self.wait is not None and self.wait['tactic_epoch'] != rt._tactic_epoch:
            return 'tactic_epoch_changed'
        return None

    def begin(self, request, tactic_epoch):
        rt, source = self.runtime, request.stop_light_source
        if (self.commitment is None or self.commitment['request_id'] != request.request_id
                or self.commitment['stage'] != 'queued'):
            self.reject(request, 'commitment_cancelled_before_dispatch')
            return
        reason = self.proof_reason(source, initial=True)
        if (self.wait is not None or rt._pending or set(rt.backend.held) - MOVEMENT - {'space'}
                or rt._guard_reset_execution.wait is not None or rt._guard_roll_walk is not None):
            reason = 'conflicting_input_or_pending_request'
        if reason:
            self.commitment = None
            self.reject(request, reason)
            return
        direct_idle = (not (set(rt.backend.held)&MOVEMENT)
            and self.latest['body_animation_id']==10000000
            and self.latest['clock']['elapsed_s']>=DIRECT_IDLE_MIN_PHASE_S)
        for key in sorted(MOVEMENT):
            if key in rt.backend.held:
                rt._key('release', key, request.request_id)
        now = rt.clock()
        self.wait = dict(request_id=request.request_id, source=deepcopy(source), tactic_epoch=tactic_epoch,
                         stop_at=now, scheduled_light_at=now + (0. if direct_idle else NEUTRAL_STOP_S), actual_light_at=None,
                         prefix_deadline_at=now + MAX_STOP_PREFIX_S,
                         space_held='space' in rt.backend.held,direct_idle=direct_idle,
                         idle_ready_since=None)
        if self.latest.get('hurt_tail'):
            self.wait['recovery_pair'] = self.latest['hurt_tail']['pair']
            self.emit('stop_light_waiting_for_hurt_clear', request_id=request.request_id,
                      sequence=source['sequence'], light_pressed=False)
        self.commitment.update(stage='waiting', stop_at=now,
                               scheduled_light_at=self.wait['scheduled_light_at'])
        rt._pending['light'] = request.request_id
        rt._schedule(self.wait['scheduled_light_at'], 'stop_light_press', 'light', request.request_id)
        self.emit('stop_light_scheduled', **self.wait, status='scheduled', cancel_reason=None,
                  light_pressed=False, sampled_action_unchanged=True)

    def before_action(self, request):
        if (self.commitment is not None and self.commitment['stage'] == 'fired'
                and request.request_id != self.commitment['request_id'] and request.tactic == 1):
            # The backend may legally reopen Roll before Light confirmation's
            # bounded timeout. Its neutral-roll heading is a physical direction;
            # it must supersede the already-fired Light, not trip the neutral
            # direction lock. Preserve the sampled Roll and its probability.
            self._finish_fired('superseded_by_sampled_roll')
        if (self.commitment is not None and request.request_id != self.commitment['request_id']
                and (request.direction, request.sprint) != (0, 0)):
            raise RuntimeError('stop-Light direction/sprint commitment requires sampled None/Keep')
        if (self.wait is not None and request.request_id != self.wait['request_id']
                and request.tactic != 0):
            raise RuntimeError('stop-Light neutral prefix awaits its selected Light')

    def scheduled(self, operation, request_id):
        rt, wait = self.runtime, self.wait
        if wait is None or wait['request_id'] != request_id:
            return
        reason = self.proof_reason(wait['source'], initial=False)
        if rt.clock() - wait['scheduled_light_at'] > MAX_DISPATCH_LATENESS_S:
            reason = 'stop_light_dispatch_deadline_missed'
        if (set(rt.backend.held) != ({'space'} if wait['space_held'] else set())
                or rt._pending != {'light': request_id}):
            reason = 'physical_keys_changed_before_light'
        if reason:
            self.cancel(reason)
            return
        valid, lease_reason = rt._lease_ok()
        if not valid:
            rt._fail_closed('control_lease_invalid:' + lease_reason)
            return
        if operation != 'stop_light_press' or rt.clock() < wait['scheduled_light_at']:
            self.cancel('invalid_stop_light_schedule')
            return
        proof = self.latest
        body, phase = proof['body_animation_id'], proof['clock']['elapsed_s']
        # A transient RUN or newly entered Idle is not proof that stopping has
        # finished. Do not send an early ignored pulse and retry it later.
        # Wait on fresh observed phase, never extrapolate through a clock gap.
        # 271/a860: RUN -> 22100 phase0 -> 26030 ignored a Light pulse
        # dispatched in 22100. It has no RightAttack window in the catalog;
        # keep this chosen request pending until an observed ready body.
        # 10020110 can persist after direction-up, immediately before
        # 10026020. A pulse here timed out both in training and live replay.
        # Wait for a fresh ready observation within the same original bound.
        ready = (body not in (10020210,10022100,10020110)
                 and (body != 10000000 or phase >= NEUTRAL_STOP_S)
                 and (body not in (10026020,10026030)
                      or phase + NEUTRAL_STOP_S >= TRANSITION_LIGHT_CANCEL_S))
        if body == 10000000 and not wait['direct_idle']:
            # 272: after releasing movement the clock briefly revisited an old
            # Idle (.17-.23s) before entering 26030. Its nonzero phase did not
            # prove readiness. Require a full observed TAE of continuous Idle
            # after the stop; RUN/unknown resets this proof. Explicit measured
            # stop bodies retain their own earlier cancel opportunity.
            since = wait.get('idle_ready_since')
            ready = ready and since is not None and proof['sampled_at'] - since >= NEUTRAL_STOP_S
        # Recovery never relaxes timing or allows attacking through hitstun.
        # Keep the original neutral-stop budget even across multiple reads.
        if proof.get('hurt_tail'):
            ready = False
        if wait.get('recovery_pair') and rt.clock() >= wait['prefix_deadline_at']:
            self.cancel('recovery_prefix_expired')
            return
        if not ready:
            if rt.clock() + STOP_RECHECK_S >= wait['prefix_deadline_at']:
                self.cancel('stop_transition_not_ready_before_bound')
                return
            if not wait.get('phase_deferred'):
                self.emit('stop_light_phase_deferred', request_id=request_id,
                          body_animation_id=body, phase_s=phase,
                          nominal_stop_s=NEUTRAL_STOP_S, max_stop_s=MAX_STOP_PREFIX_S,
                          timing_prior_nominal_bound_no_longer_certified=True)
            wait['phase_deferred'] = True
            wait['scheduled_light_at'] = rt.clock() + STOP_RECHECK_S
            self.commitment['scheduled_light_at'] = wait['scheduled_light_at']
            rt._schedule(wait['scheduled_light_at'], 'stop_light_press', 'light', request_id)
            return
        # The ordinary pulse releases Light; direction stays committed until
        # real animation evidence or the bounded confirmation deadline.
        self.wait = None
        rt._key('press', 'light', request_id)
        wait['actual_light_at'] = rt.clock()
        self.commitment.update(stage='fired', actual_light_at=wait['actual_light_at'],
                               deadline_at=wait['actual_light_at'] + CONFIRMATION_TIMEOUT_S,
                               light_pressed=True)
        rt._schedule(rt.clock() + rt.tap_s, 'release', 'light', request_id)
        self.emit('stop_light_fired', **wait, status='fired', cancel_reason=None,
                  light_pressed=True, sampled_action_unchanged=True, latest_proof=self.latest,
                  held_after=sorted(rt.backend.held),
                  lateness_s=wait['actual_light_at'] - wait['scheduled_light_at'])
