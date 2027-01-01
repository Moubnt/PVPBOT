"""User289's finite Guard reset option; entry is chosen by the policy.

The movement/Space prefix and restricted continuation are taught execution semantics,
not evidence that PPO discovered the combo. Observations/rewards never pause.
"""
from copy import deepcopy
import numpy as np
from .tactic_confirmation import _clock
from .guard_reset_execution import (OPTION_VERSION, DIRECTIONAL_VERSION, BLOCK_PHASES,
                                    OPTION_GUARD_BODY_IDS)
from .input_runtime import DIRECTIONS

VERSION = 'guard_reset_commitment289_v1'
CADENCE_VERSION = 'guard_reset_first_Block_sample331_v2'
INTENT_VERSION = 'guard_reset_once_per_attack_intent332_v3'
# Opt-in experiment. Do not change the contract of an existing policy.
OUTCOME_VERSION = 'guard_reset_running_heavy_recovery_choice_v4'
RUNNING_HEAVY_CHOICE_F = 22


class GuardResetOption:
    def __init__(self, manager, *, version=VERSION):
        self.manager = manager
        if version not in (VERSION, CADENCE_VERSION, INTENT_VERSION, OUTCOME_VERSION):
            raise ValueError('unknown Guard reset entry version')
        self.version = version
        self.active = None
        self.last_result = None
        self.roll_cleanup = None
        self.considered_source = None
        self.direction_policy = None

    @property
    def deferred_intent(self):
        return self.version in (INTENT_VERSION, OUTCOME_VERSION)

    def enable_direction_policy(self, policy):
        """Opt in before combat, after the local input runtime has been bound."""
        if not self.deferred_intent or not callable(getattr(policy, 'choose', None)):
            raise ValueError('directional reset needs a deferred Guard option and direction policy')
        execution = self.manager.backend.local.runtime._guard_reset_execution
        if (self.active is not None or self.roll_cleanup is not None or execution.wait is not None):
            raise RuntimeError('cannot change direction policy during a Guard reset')
        execution.allow_directional = True
        if self.direction_policy is None and hasattr(self.manager, 'sampled_guard_reset_source'):
            # Only this explicitly enabled frozen actor understands lateral
            # prefixes. Other managers retain the original W-only contract.
            self._base_source = self.manager.sampled_guard_reset_source
            self.manager.sampled_guard_reset_source = self._sampled_source
        self.direction_policy = policy

    def _sampled_source(self, sample=None, *, row=None):
        if sample is not None and self.active and 'guard_direction' in self.active:
            direction, sprint, tactic = sample.sampled_action
            if tactic != 2 or direction != self.guard_direction or sprint not in (0, 1):
                return None
            # The option checks the observed keys and source against this direction.
            return self._base_source(row=row)
        return self._base_source(sample, row=row)

    @property
    def guard_direction(self):
        return (self.active or {}).get('guard_direction', 1)

    def _choose_direction(self, row, animation):
        execution = self.manager.backend.local.runtime._guard_reset_execution
        if not self.deferred_intent or not execution.allow_directional:
            raise RuntimeError('directional reset not enabled in local runtime')
        direction, probabilities = self.direction_policy.choose(row, animation)
        p = np.asarray(probabilities, dtype=np.float64)
        if (not isinstance(direction, (int, np.integer)) or isinstance(direction, bool)
                or not 1 <= direction <= 8 or p.shape != (9,) or p[0] != 0
                or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or abs(p.sum() - 1.) > 1.e-6 or p[direction] <= 0):
            raise ValueError('invalid Guard reset direction or probability distribution')
        return int(direction), p.tolist()

    def emit(self, event, **kw):
        self.manager.backend.emit(event, version=self.version, **deepcopy(kw))

    def entry(self, row=None):
        m = self.manager
        row = m.row if row is None else row
        proof = dict(active=True, allowed=False, reason='unreliable_source')
        if not row or not m.control_available or row.get('external_gap') or self.active:
            return proof
        now = row['read_ended']; own = row['slots'][0]; inp = row['input']
        c = _clock(own, now)
        if (c is None or not inp.get('enabled') or own.get('animation_speed') != 1.
                or not 0 <= now-c['sample_ended'] <= .025):
            return proof
        ident = c['animation_id']; block = BLOCK_PHASES.get(ident)
        proof.update(source_animation_id=ident, source_phase_s=c['elapsed_s'], block_s=block)
        if block is None:
            return dict(proof, reason='no_verified_fast_reset_for_source')
        if (m.guard_active or inp.get('pending') or 'guard' in inp.get('held', ())
                or (getattr(m.backend, '_light_exhaustion_proof', None) or {}).get('blocked')):
            return dict(proof, reason='busy_or_no_Light_resource',
                        blocked_details=dict(guard_active=bool(m.guard_active),
                            pending=deepcopy(inp.get('pending') or {}),
                            guard_held='guard' in inp.get('held', ()),
                            light_resource=deepcopy(getattr(m.backend, '_light_exhaustion_proof', None))))
        start = c['sample_ended']-c['elapsed_s']
        if self.deferred_intent:
            # Running R2 has a [16,19) active window. Allow the same one
            # choice after three further samples, on both hits and misses.
            # This changes neither the Block gate nor an accepted commitment.
            if self.version == OUTCOME_VERSION and ident == 27032210:
                proof['earliest_choice_f'] = RUNNING_HEAVY_CHOICE_F
                if c['elapsed_s'] * 30 + 1.e-5 < RUNNING_HEAVY_CHOICE_F:
                    return dict(proof, entry_version=self.version,
                                reason='await_running_heavy_recovery_choice')
            seen = self.considered_source
            considered = bool(seen and seen['actor_id']==own.get('local_id')
                and seen['source_animation_id']==ident and abs(seen['source_started_at']-start)<=.04)
            pending = m.tracker.pending_tactic is not None or m.backend.tactic_confirmation.pending_tactic is not None
            # This is an intent, not Block permission. Choose once after the
            # actual attack is confirmed, before early combo continuation can
            # consume it. Physical Guard still waits for its real cancel gate.
            allowed = not considered and not pending and .1 <= c['elapsed_s'] <= block+1e-4
            return dict(proof, entry_version=self.version, allowed=allowed,
                reason='once_per_attack_reset_intent' if allowed else 'intent_already_considered_or_not_ready',
                physical_Guard_allowed=bool(m.gates['actions']['guard_hold']['allowed']),
                source_started_at=start, actor_id=own.get('local_id'))
        # An entry after the first Block frame is already a late reset.
        # Guard and its independently submitted Light occupy successive 30Hz
        # decisions. The last render tick before Block is too late to enter.
        # v1's 50..33ms lead intersects the real 33ms request gate at
        # essentially one phase. A 30Hz sample at Block-16ms missed it.
        # v2 admits that last sample and the first Block tick, retaining the
        # original gate/lead. The next Light still uses the verified scheduler;
        # actual timing is reported, never advertised as guaranteed fastest.
        upper = block if self.version == CADENCE_VERSION else block-1/30
        allowed = block-.050-1e-4 <= c['elapsed_s'] <= upper+1e-4
        allowed = allowed and bool(m.gates['actions']['guard_hold']['allowed'])
        return dict(proof, entry_version=self.version, allowed=allowed,
                    reason=('first_Block_sample_entry' if self.version == CADENCE_VERSION else 'earliest_Block_entry') if allowed else 'outside_fast_entry',
                    source_started_at=c['sample_ended']-c['elapsed_s'], actor_id=own.get('local_id'))

    def begin(self, sample):
        p = self.entry()
        if not p['allowed']:
            raise RuntimeError('Guard reset entry does not match saved source')
        self.active = dict(p, guard_request_id=sample.action_id,
            entered_at=self.manager.row['read_ended'], light_request_id=None)
        if self.deferred_intent:
            self.considered_source = deepcopy(p)
            self.active.update(guard_dispatched=False, policy_version=str(self.manager.backend.policy_version),
                               sampled_log_probability=sample.log_probability)
        self.emit('guard_reset_option_entered', state=self.active, sampled_action=sample.sampled_action,
                  physical_action=None if self.deferred_intent else (1,1,10), sampled_log_probability=sample.log_probability)

    def abort(self, reason, *, release=True):
        old, self.active = self.active, None
        if old is None:
            return
        if release:
            self.manager.backend.local.runtime.interrupt_tactics(
                old['guard_request_id']+':option_abort', observed_at=self.manager.row['read_ended'])
        self.last_result = dict(status='aborted', reason=reason, state=old)
        self.emit('guard_reset_option_finished', **self.last_result)

    def observe(self, row, control_available):
        if self.roll_cleanup is not None:
            cleanup=self.roll_cleanup
            c=_clock(row['slots'][0],row['read_ended'])
            actual_roll=c is not None and c['animation_id'] in (27110,27111,27112,27113,10027010)
            if actual_roll or not control_available or row['read_ended']-cleanup['at']>.35:
                released=self.manager.backend.local.runtime.release_owned_guard(
                    cleanup['guard_owner'],request_id=cleanup['action_id']+':end_reset_guard')
                self.emit('guard_reset_Roll_guard_cleanup',actual_roll_observed=actual_roll,
                    cleanup=cleanup,result=released)
                self.roll_cleanup=None
        a = self.active
        if a is None:
            return
        c = _clock(row['slots'][0], row['read_ended'])
        if not control_available or row.get('external_gap') or not row['input'].get('enabled'):
            self.abort('control_unavailable')
        elif row['read_ended']-a['source_started_at'] > a['block_s']+.35:
            self.abort('bounded_reset_timeout')
        elif (getattr(self.manager.backend, '_light_exhaustion_proof', None) or {}).get('blocked'):
            self.abort('Light_resource_became_unavailable')
        elif c is not None:
            same = (c['animation_id']==a['source_animation_id']
                and abs(c['sample_ended']-c['elapsed_s']-a['source_started_at']) <= .025)
            guard = self.manager.guard_active
            new_light = (a['light_request_id'] and c['animation_id']==27032000
                and c['sample_ended']-c['elapsed_s'] > a['source_started_at']+.1)
            if not (same or guard or new_light):
                self.abort('source_interrupted_or_changed')
            elif self.deferred_intent and not a.get('guard_dispatched'):
                if not same or row['slots'][0].get('local_id') != a['actor_id']:
                    self.abort('intent_source_changed_before_Guard')
                elif c['elapsed_s'] > a['block_s']+1e-4:
                    self.abort('missed_real_Block_entry')
                elif (getattr(self.manager.backend,'policy_version',None)==2227
                      and self.prefix_due()):
                    # This is the last cancellable moment before the W/Guard
                    # prefix. After dispatch there need not be a Wait option.
                    from .readout2227 import reset_veto
                    reason=reset_veto(row)
                    if reason:
                        self.abort(reason,release=False)

    def prefix_due(self):
        """Pure observation predicate; never acquire the input worker's lock."""
        a=self.active; m=self.manager; row=m.row
        if (not self.deferred_intent or not a or a.get('guard_dispatched')
                or not row or not m.control_available or row.get('external_gap')
                or not row['input'].get('enabled') or row['input'].get('pending')
                or (getattr(m.backend, '_light_exhaustion_proof', None) or {}).get('blocked')):
            return False
        own=row['slots'][0]; c=_clock(own,row['read_ended'])
        return bool(c and own.get('local_id')==a['actor_id'] and own.get('animation_speed')==1.
            and c['animation_id']==a['source_animation_id']
            and abs(c['sample_ended']-c['elapsed_s']-a['source_started_at'])<=.025
            and 0<=row['read_ended']-c['sample_ended']<=.025
            and a['block_s']-.050-1e-4<=c['elapsed_s']<=a['block_s']+1e-4
            and m.gates['actions']['guard_hold']['allowed'])

    def dispatch_prefix(self, sample, submitted_at):
        """Execute the earlier accepted intent in the post-sampling input stage.

        The current transition keeps its sampled None and probability. The
        physical Guard belongs to the earlier option request, like an already
        accepted input sequence. A legal sampled Roll takes priority instead.
        """
        if sample.sampled_action[2]!=0 or not self.prefix_due():
            return False
        if sample.sampled_action[:2]!=(self.manager.backend.cadence.direction,0):
            raise RuntimeError('deferred Guard prefix differs from saved option mask')
        return self._dispatch_prefix(submitted_at,current_sample=sample)

    def advance_accepted_prefix(self, submitted_at):
        """100ms peers still execute an accepted intent on each real read."""
        if not self.prefix_due():
            return False
        return self._dispatch_prefix(submitted_at)

    def _dispatch_prefix(self, submitted_at, current_sample=None):
        from .input_runtime import ActionRequest
        from types import SimpleNamespace
        m=self.manager; a=self.active; row=m.row
        # This is a separate draw at the actual Block gate. The earlier
        # intent and the policy action on this frame keep their own logp.
        direction=1
        if self.direction_policy is not None:
            direction, probabilities = self._choose_direction(row, a['source_animation_id'])
            a.update(guard_direction=direction, guard_direction_probabilities=probabilities,
                     guard_direction_sequence=row['sequence'])
        m.backend.local.runtime.submit(ActionRequest(a['guard_request_id'],direction=direction,sprint=1,tactic=10,
            policy_version=a['policy_version'],sampled_log_prob=a['sampled_log_probability']))
        m.backend.cadence.direction=direction
        a['guard_dispatched']=True
        a['guard_dispatched_at']=submitted_at
        m._submit_guard_reset_origin(SimpleNamespace(sampled_action=(direction,1,10),action_id=a['guard_request_id']))
        event=m.tracker.submit(a['guard_request_id'],10,m.effective_slot,row['read_ended'],submitted_at=submitted_at)
        m.backend.emit('full_tactic_confirmation',record=event)
        self.emit('guard_reset_intent_dispatched',state=a,source_clock=_clock(row['slots'][0],row['read_ended']),
            actual_guard_gate=deepcopy(m.gates['actions']['guard_hold']),
            execution_stage='after_current_policy_sample' if current_sample is not None else 'between_opponent_decisions',
            current_action_id=current_sample.action_id if current_sample is not None else None,
            current_sampled_action=current_sample.sampled_action if current_sample is not None else None)
        return True

    def receipt(self, r):
        a = self.active
        if a is None or r.get('request_id') != a.get('light_request_id'):
            return
        if 'guard_direction' in a:
            source=r.get('source') or {}
            if (source.get('version')!=DIRECTIONAL_VERSION
                    or source.get('direction')!=a['guard_direction']
                    or source.get('guard_request_id')!=a['guard_request_id']):
                return
        if r.get('status') == 'cancelled':
            self.abort('executor:'+r['reason'])
        elif r.get('status') == 'completed':
            self.active = None
            self.last_result = dict(status='completed', state=a, receipt=deepcopy(r))
            self.emit('guard_reset_option_finished', **self.last_result)

    def light_source(self, row=None):
        a = self.active
        row = self.manager.row if row is None else row
        if a is None or a['light_request_id'] is not None or not row:
            return None
        if self.direction_policy is not None and (
                not a.get('guard_dispatched') or 'guard_direction' not in a
                or not self.manager.backend.local.runtime._guard_reset_execution.allow_directional):
            return None
        if (getattr(self.manager.backend, '_light_exhaustion_proof', None) or {}).get('blocked'):
            return None
        now = row['read_ended']; own = row['slots'][0]; inp = row['input']; c = _clock(own, now)
        held = set(inp.get('held', ()))
        if (c is None or not inp.get('enabled') or row.get('external_gap')
                or not 0 <= now-c['sample_ended'] <= .025 or own.get('animation_speed') != 1.
                or own.get('local_id') != a['actor_id'] or held & set('wasd') != set(DIRECTIONS[self.guard_direction])
                or not {'space','guard'} <= held or inp.get('pending')
                or inp.get('held_tactics', {}).get('guard') != a['guard_request_id']):
            return None
        same = (c['animation_id']==a['source_animation_id']
            and abs(c['sample_ended']-c['elapsed_s']-a['source_started_at'])<=.025)
        companion = own.get('animation_clock_companion') or {}
        guard = (c['animation_id'] in OPTION_GUARD_BODY_IDS
            and companion.get('animation_id') in (10019000,10019001))
        if not (same or guard) or now-a['source_started_at'] > a['block_s']+.15:
            return None
        source=dict(version=OPTION_VERSION, actor_id=a['actor_id'], guard_request_id=a['guard_request_id'],
            sequence=row['sequence'], sampled_at=now, source_animation_id=a['source_animation_id'],
            source_started_at=a['source_started_at'])
        if 'guard_direction' in a:
            source.update(version=DIRECTIONAL_VERSION, direction=a['guard_direction'])
        return source

    def mask(self, original):
        if self.active is None:
            return original
        result = np.asarray(original, dtype=bool).copy()
        roll = bool(result[13])
        light = self.light_source() is not None
        if light and 'guard_direction' in self.active:
            # The joint policy still enforces the running-attack heading on
            # a RUN body or early Move cancel. A committed lateral/backward
            # heading must retain None until Light is legal for that pair.
            from .sprint_attack_gate import conditional_sprint_attack_blocked
            proof=self.manager.sprint_proof
            light=not (proof['attackblocked'] or
                       conditional_sprint_attack_blocked(proof,self.guard_direction,0))
        if self.deferred_intent and not self.active.get('guard_dispatched'):
            # Choosing to wait for Block does not authorize early forced
            # forward pressure. Keep normal movement until the real prefix.
            result[12:] = False; result[12] = True; result[13] = roll
            if self.prefix_due():
                # Preserve the cadence's current sampled direction here.
                # The prefix direction belongs to the earlier accepted Guard
                # and becomes the cadence direction only after dispatch.
                result[:9]=False; result[self.manager.backend.cadence.direction]=True
                result[9:12]=(True,False,False)
            return result
        result[:9] = False; result[self.guard_direction] = True
        result[9:12] = (True,False,False)
        result[12:] = False
        result[13] = roll; result[14] = light
        # A submitted request has one owner until confirmation. This is only
        # maintenance of that commitment, never a selectable delay over Light.
        if not light:
            result[12] = True
        return result

    def selected(self, sample):
        if self.deferred_intent and self.active is None and sample.actual_mask[22]:
            p=self.entry()
            if p['allowed']:
                self.considered_source=deepcopy(p)
                self.emit('guard_reset_intent_declined',source=p,sampled_action=sample.sampled_action,
                          action_id=sample.action_id)
        if self.active is None:
            return
        if sample.sampled_action[2] == 1:
            self.roll_cleanup=dict(guard_owner=self.active['guard_request_id'],
                action_id=sample.action_id,at=self.manager.row['read_ended'])
            self.abort('policy_selected_legal_Roll', release=False)
        elif sample.sampled_action[2] == 2:
            self.active['light_request_id'] = sample.action_id
