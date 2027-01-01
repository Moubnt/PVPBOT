"""Shadow-only adapter: no owner, timers, IO, future schedule or reward ledger.

The existing worker calls this with its unique InputRuntime and an actual
post-join/maintenance-backend/OS release witness. Not deployed or calibrated.
"""
from __future__ import annotations

import math

from .input_runtime import ActionRequest
from .roll_counter_candidate import (RollCounterCandidate, Config, FiniteHorizonWrapper,
                                     HIT_IDS, NONE, RollCounterNoFacingCandidate)
from .trajectory import (CombatFrame, HP_ACTORS, HP_MICRO_MAX_GAP_S, finite,
                         micro_baseline_error, micro_hp_events)

STYLE = 'roll_counter_v1'
NO_FACING_STYLE = 'roll_counter_no_facing_v1'
STYLES = frozenset((STYLE, NO_FACING_STYLE))
VERSION = 'roll-counter-worker-shadow-v2-original-life-latch'


class RollCounterLife:
    """Current-round observation only; no actor, reward, settlement or HP repair."""
    def __init__(self, round_key):
        self.round_key = round_key
        self.previous = self.previous_sequence = None
        self.identities = self.maxima = None
        self.dead_latched = (False, False)
        self.first_death_at = None
        self.seen_events = set()
        self.last_event_sequence = -1
        self.quarantined_sequence = None

    def quarantine_human_recording_gap(self, row):
        """Resume a passive human recorder from one checked endpoint per life.

        This is NOT a valid transition. Do not manufacture a complete window,
        infer zero damage, or reset the event deduplication or death latch.
        The next ordinary ingest must chain exactly from the new endpoint.
        """
        prev = self.previous
        if (prev is None or self.quarantined_sequence is not None or any(self.dead_latched)
                or row.get('human_hp_micro_gap_only') is not True or row.get('trainable') is not False
                or row.get('external_gap') is not True or type(row.get('sequence')) is not int
                or row['sequence'] != self.previous_sequence + 1):
            raise ValueError('counter_life_unisolated_recording_gap')
        frame = CombatFrame.from_sample(row, episode_id=self.round_key, mode='combat', max_slot_age_s=.05)
        data = frame.hp_micro
        if (not frame.hp_valid or not prev.hp_valid or prev.external_gap
                or not 0 < frame.sampled_at - prev.sampled_at <= .05
                or not isinstance(data, dict) or data.get('complete') is not False
                or data.get('reasons') != ['micro_sampling_gap'] or data.get('source_error') is not None
                or data.get('invalid_ranges') != [] or data.get('events') != []
                or data.get('zero_hp_observed_actors') != [] or any(frame.dead) or any(prev.dead)
                or not isinstance(prev.hp_micro, dict) or prev.hp_micro.get('complete') is not True
                or micro_baseline_error(prev) or micro_baseline_error(frame)
                or data.get('from_at') != prev.sampled_at or data['stream_id'] != prev.hp_micro['stream_id']
                or data.get('start') != prev.hp_micro['end']):
            raise ValueError('counter_life_unverified_recording_endpoints')
        limit, gap, count = data.get('max_gap_limit_s'), data.get('max_gap_s'), data.get('sample_count')
        # Only allow a 1 ms overrun of the existing 20 ms limit. A total span
        # under twice that limit cannot contain two separate overdue intervals.
        if (limit != HP_MICRO_MAX_GAP_S or data.get('max_allowed_gap_s') != limit
                or not finite(gap) or not limit < gap <= limit + .001
                or type(count) is not int or count < 2):
            raise ValueError('counter_life_recording_gap_budget')
        for i, actor in enumerate(HP_ACTORS):
            a, b = data['start'][actor], data['end'][actor]
            if (not finite(frame.raw_full_hp[i]) or not finite(frame.raw_full_max_hp[i])
                    # A single HP can be the mod's death/refill floor.
                    or not 1 < a['hp'] == b['hp'] == prev.raw_full_hp[i] == frame.raw_full_hp[i]
                    or not a['max_hp'] == b['max_hp'] == frame.raw_full_max_hp[i] == self.maxima[i]
                    or not a['identity'] == b['identity'] == self.identities[i]
                    or type(a.get('sample_sequence')) is not int or type(b.get('sample_sequence')) is not int
                    or b['sample_sequence'] - a['sample_sequence'] != count
                    or not gap <= b['at'] - a['at'] < 2 * limit
                    or any(not finite(x.get('slot_read_at'))
                           or not 0 <= x['at'] - x['slot_read_at'] <= limit for x in (a, b))
                    or not finite(data.get('first_sample_at'))
                    or not prev.sampled_at < data['first_sample_at'] < b['at']
                    or data.get('last_sample_at') != b['at']):
                raise ValueError('counter_life_recording_gap_changed_or_invalid_actor')
        self.previous, self.previous_sequence = frame, row['sequence']
        self.quarantined_sequence = row['sequence']

    def ingest(self, row, *, baseline=False):
        frame = CombatFrame.from_sample(row, episode_id=self.round_key, mode='combat', max_slot_age_s=.075)
        if (not frame.hp_valid or frame.external_gap or type(row.get('sequence')) is not int
                or not isinstance(frame.hp_micro, dict)
                or any(not finite(h) or not finite(m) or m <= 0 or not 0 <= h <= m
                       for h, m in zip(frame.raw_full_hp, frame.raw_full_max_hp))):
            raise ValueError('counter_life_invalid_raw_or_missing_micro')
        identities = (frame.self_identity, frame.enemy_identity)
        maxima = tuple(frame.raw_full_max_hp)
        zeros, keys = (False, False), ()
        if baseline:
            if self.previous is not None:
                raise ValueError('counter_life_duplicate_baseline')
            error = micro_baseline_error(frame)
            if error:
                raise ValueError('counter_life:' + error)
            if any(frame.dead) or any(h == 0 for h in frame.raw_full_hp):
                raise ValueError('counter_life_baseline_already_dead')
            self.identities, self.maxima = identities, maxima
        else:
            if (self.previous is None or row['sequence'] != self.previous_sequence+1
                    or not 0 < frame.sampled_at-self.previous.sampled_at <= .075
                    or identities != self.identities or maxima != self.maxima):
                raise ValueError('counter_life_gap_or_identity_maximum_changed')
            _, zeros, error, keys = micro_hp_events(self.previous, frame, scope='counter_control_diagnostic')
            if error:
                raise ValueError('counter_life:' + error)
            if any(key in self.seen_events or key[1] <= self.last_event_sequence for key in keys):
                raise ValueError('counter_life_micro_event_reused')
        # Raw 0 is a current stop observation, never a moved micro edge or reward.
        # frame.dead also includes only validated current-window zero / actual
        # public-A or reliable internal death. No B-only or refill inference.
        found = tuple(z or d or raw == 0 for z,d,raw in zip(zeros,frame.dead,frame.raw_full_hp))
        additional = [i for i,(old,new) in enumerate(zip(self.dead_latched,found)) if new and not old]
        if additional and self.first_death_at is None:
            self.first_death_at = frame.sampled_at
        self.dead_latched = tuple(a or b for a,b in zip(self.dead_latched,found))
        self.seen_events.update(keys)
        if keys:self.last_event_sequence = keys[-1][1]
        self.previous, self.previous_sequence = frame, row['sequence']
        return dict(observation_sequence=row['sequence'], observed_at=frame.sampled_at,
            additional_dead_slots=additional, dead_latched=self.dead_latched,
            first_death_at=self.first_death_at, validated_micro_event_keys=keys,
            original_HP_rows_unchanged=True, reward_computed=False, learning=False)


class RollCounterScript:
    style = STYLE
    policy_version = VERSION

    def __init__(self, args, now, frames, *, round_key):
        if (frames is None or args.get('style') not in STYLES
                or args.get('start_protocol') != 'armed_commit_v2'
                or args.get('require_terminal_receipt') is not True):
            raise ValueError('roll counter styles require frames and armed D receipt protocol')
        if any(k in args for k in ('start_delay_range_s', 'interval_range_s', 'blank_probability')):
            raise ValueError('counter has no externally scheduled attack times')
        duration, tail = float(args.get('duration_s', 10)), float(args.get('tail_s', 1.5))
        if (not all(map(math.isfinite, (duration, tail)))
                or not 0 < tail <= min(10, duration) or not tail < duration <= 3600):
            raise ValueError('bounded total horizon including a positive quiet tail required')
        options = args.get('frozen_config', {})
        if not isinstance(options, dict):
            raise ValueError('frozen_config must be an object')
        self.style = args['style']
        self.policy_version = (VERSION if self.style == STYLE
            else 'roll-counter-worker-no-facing-v1-original-life-latch')
        candidate_type = RollCounterCandidate if self.style == STYLE else RollCounterNoFacingCandidate
        self.candidate = candidate_type(frames, config=Config(**options))
        self.candidate.reset(args.get('seed', 0), now, round_id=round_key)
        self.life = RollCounterLife(round_key)
        self.horizon = FiniteHorizonWrapper(self.candidate, duration_s=duration-tail, tail_s=tail)
        self.round_key, self.created_at = round_key, now
        self.end, self.tail_end = now+duration-tail, now+duration
        self.maintenance_token = None
        self.private_audit_written = False

    @staticmethod
    def quiet_proved(state, proof, now):
        return (isinstance(proof, dict) and state.get('enabled') is False
            and state.get('held') == [] and state.get('pending') == {}
            and not state.get('fault_reason')
            and proof.get('maintenance_thread_joined') is True
            and proof.get('maintenance_inputs_disabled') is True
            and proof.get('os_keys_verified') is True and proof.get('os_keys') == []
            and type(proof.get('checked_at')) in (int, float)
            and 0 <= now-proof['checked_at'] <= .075)

    def activate(self, now):
        result = self.horizon.activate(activation_id=self.round_key+':commit', now=now)
        self.end, self.tail_end = result['end'], result['tail_end']
        self.created_at = now

    def retire(self, reason):
        self.candidate.stop(reason)

    def begin_maintenance(self, reason, *, observed_at):
        # Fail closed before the first observed candidate baseline. Do not
        # manufacture a pre-commit observation or sign out a prior active gap.
        if self.maintenance_token is None:
            if (self.candidate.last_now is None
                    or not 0 < observed_at-self.candidate.last_now <= .075):
                self.retire('maintenance_without_continuous_active_prefix')
                raise RuntimeError('maintenance cannot excuse an earlier active observation gap')
            result = self.candidate.begin_maintenance(round_id=self.round_key, reason=reason)
            self.maintenance_token = result['token']

    def _ack(self, runtime, evidence, clock):
        state = runtime.snapshot()
        proof = evidence()
        now = clock()
        if not self.quiet_proved(state, proof, now):
            return False
        self.candidate.acknowledge_release(self.candidate.release_id,
            released_at=now, runtime_snapshot=state, os_keys=proof['os_keys'], os_keys_verified=True)
        return True

    def resume_after_maintenance(self, row, *, runtime, evidence, clock):
        c = self.candidate
        if c.stopped or any(self.life.dead_latched) or self.maintenance_token is None or row['read_ended'] >= self.end:
            raise RuntimeError('counter maintenance is no longer resumable')
        if c.release_required:
            self._ack(runtime, evidence, clock)
            return False  # next genuine row must start after the actual release receipt
        # Both raw slots must have been freshly read after release; read_ended
        # alone cannot certify a row acquired during a blocked maintenance call.
        if (row.get('read_started', row.get('monotonic', -math.inf)) < c.release_confirmed_at
                or any(s.get('sample_started', -math.inf) < c.release_confirmed_at for s in row['slots'])):
            return False
        proof = evidence()
        if not self.quiet_proved(runtime.snapshot(), proof, clock()):
            return False
        at = row['read_ended']
        raw = c.resume_baseline(self.maintenance_token, round_id=self.round_key,
            slots=row['slots'], now=at, runtime_snapshot=runtime.snapshot(), original_dead=self.life.dead_latched)
        intent = c.prepare_execution(raw, submitted_at=clock(), runtime_snapshot=runtime.snapshot())
        if intent.get('submit_allowed') is not False or intent['actual_action'] != NONE:
            raise RuntimeError('maintenance baseline must remain observe-only')
        self.maintenance_token = None
        return True  # worker alone may now resume; never submit on this same row

    def execute(self, row, *, runtime, evidence, clock, request_id, owner_permitted):
        """One prepare adjacent to one actual submission, or a real release.

        Internal SP/hit/clock pauses never create maintenance or reset the
        candidate's clock: the next ordinary frame must still be <=75ms away.
        """
        at = row['read_ended']
        if (self.life.previous_sequence != row['sequence'] or self.life.previous.sampled_at != at
                or any(self.life.dead_latched)):
            raise RuntimeError('counter execution requires same-row living original-life proof')
        execution_at = clock()
        if max(at, execution_at) >= self.end:
            self.candidate.stop('finite_horizon_complete')
            runtime.pause_policy('roll_counter_finite_horizon')
            return dict(state='complete' if max(at, execution_at) >= self.tail_end else 'draining', submitted=False)
        if not owner_permitted:
            raise RuntimeError('counter tick without existing policy owner permission')
        raw = self.horizon.act(row['slots'], at, runtime.snapshot(), original_dead=self.life.dead_latched)
        # No private logging/file IO between actual prepare and runtime.submit.
        intent = self.horizon.prepare_execution(raw, submitted_at=clock(), runtime_snapshot=runtime.snapshot())
        submitted = False
        if intent.get('release_required'):
            runtime.pause_policy('roll_counter:' + intent['reason'])
            acknowledged = self._ack(runtime, evidence, clock)
            if self.candidate.stopped:
                raise RuntimeError('counter stopped:' + self.candidate.reason)
            if acknowledged:
                runtime.resume_policy()  # same owner; next continuous frame only
        elif intent.get('submit_allowed', True):
            direction, sprint, tactic = intent['actual_action']
            runtime.submit(ActionRequest(request_id, direction=direction, sprint=sprint,
                tactic=tactic, policy_version=self.policy_version))
            submitted = True
        return dict(state='active', submitted=submitted, intent=intent,
                    actual_runtime=runtime.snapshot(), phase=self.candidate.phase,
                    release_required=self.candidate.release_required)

    def private_metadata(self):
        return dict(style=self.style, version=self.policy_version,
            candidate=self.candidate.private_metadata(), end=self.end, tail_end=self.tail_end,
            original_life_dead_latched=self.life.dead_latched, first_death_at=self.life.first_death_at,
            maintenance_token=self.maintenance_token, exclude_from_policy_inputs=True,
            learning=False, deployed=False, live_calibrated=False, strong_opponent_verified=False)
