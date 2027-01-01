"""Finite P0 observed 10022200 -> W Roll, or S Roll after proved neutral dwell.

Pure mechanics recorder; no runtime mask, frame-table rule or device imports.
"""
from copy import deepcopy

from .roll_light_probe import RollLightProbe, finite
from .sprint_roll_probe import ReverseSprintRollProbe
from .sprint_turn_guard import DIRECTIONS


class SprintStopBackrollProbe(ReverseSprintRollProbe):
    VERSION = 'p0-observed-10022200-direction-qualified-roll-v2'
    STOP_BODY = 10022200
    # Public direction order: W=1, WD=8. Each observed stop instance has one request.
    PLAN = ((1, 0.), (1, .10), (1, .20), (8, 0.), (8, .10), (8, .20))
    ROLL_DIRECTIONS = (1, 1, 3, 1, 1, 3)
    REVERSE_NONE_S = .150
    TRIALS = len(PLAN)
    STOP_WAIT_S = .60
    CONFIRMATION_TIMEOUT_S = .60
    ACCEPTANCE_PROFILE = 'explicit_10022200_W_or_key_proved_neutral150ms_S_v2'
    # These are recorder-only pending observations AFTER a proved 10022200
    # source and a direction-qualified request, never production permissions.
    PENDING_BODY_IDS = ReverseSprintRollProbe.PENDING_BODY_IDS | frozenset((STOP_BODY, 10000000))

    @property
    def HOLD_DIRECTION(self):
        index = len(self.trials) if self.stage == 'ready' else max(0, len(self.trials)-1)
        return self.PLAN[min(index, self.TRIALS-1)][0]

    @property
    def ROLL_REQUEST_DIRECTION(self):
        return self.ROLL_DIRECTIONS[min(max(0, len(self.trials)-1), self.TRIALS-1)]

    @classmethod
    def direction_phase_plan(cls):
        return [dict(direction=d, minimum_stop_phase_s=p, roll_direction=cls.ROLL_DIRECTIONS[i],
                     minimum_key_proved_direction_none_s=cls.REVERSE_NONE_S if cls.ROLL_DIRECTIONS[i] == 3 else 0.)
                for i, (d, p) in enumerate(cls.PLAN)]

    def _direction_none_proof(self, trial, row):
        """Use committed key releases, never the command time or animation phase."""
        request_id = trial['request_prefix']+'-withdraw_direction'
        required = set(DIRECTIONS[trial['hold_direction']])
        events = [e for e in self.input_events if e.get('event') == 'key_event'
                  and finite(e.get('monotonic'))
                  and trial['direction_withdraw_at'] <= e['monotonic'] <= row['read_ended']]
        releases = {e['key']: e for e in events if e.get('request_id') == request_id
                    and e.get('operation') == 'release' and e.get('key') in required}
        final = max(releases.values(), key=lambda e: e['monotonic']) if required <= releases.keys() else None
        since = (final['monotonic'] if final is not None and isinstance(final.get('held_after'), list)
                 and set(final['held_after']) == {'space'} else None)
        interrupted = since is not None and any(e['monotonic'] >= since and (
            e.get('operation') == 'press' and e.get('key') in ('w', 'a', 's', 'd')
            or e.get('operation') == 'release' and e.get('key') == 'space') for e in events)
        elapsed = None if since is None else row['read_ended']-since
        return dict(withdraw_request_id=request_id, required_released_keys=sorted(required),
            release_events=deepcopy(list(releases.values())), direction_none_since_at=since,
            through_source_read_ended=row['read_ended'], observed_none_s=elapsed,
            interrupted=interrupted,
            qualified_for_reverse=since is not None and not interrupted and elapsed >= self.REVERSE_NONE_S)

    def _fail_source(self, reason):
        self.trials[-1]['source_failure'] = reason
        raise RuntimeError('sprint_stop_backroll_'+reason)

    def observe(self, row, *, now):
        if self.stage not in ('hold', 'wait_stop'):
            was_pending = self.stage == 'roll_pending'
            action = super().observe(row, now=now)
            if was_pending:
                observation = dict(sequence=row['sequence'], at=row['read_ended'],
                    clock=list(RollLightProbe._clock(row['slots'][0], now)),
                    input=deepcopy(row['input']))
                trial = self.trials[-1]
                trial.setdefault('post_request_body_observations', []).append(observation)
                if observation['clock'][0] != self.STOP_BODY:
                    trial.setdefault('first_observed_source_exit_after_request', deepcopy(observation))
            return action
        if self.stopped:
            raise RuntimeError('sprint_roll_observe_after_stop')
        clock, _ = self._validate(row, now)
        if now-self.started_at > 30. or now-self.stage_at > 6.:
            raise RuntimeError('sprint_stop_backroll_bounded_stage_timeout:'+self.stage)
        trial = self.trials[-1]
        own = row['slots'][0]
        held, pending = set(row['input']['held']), row['input']['pending']
        none_id = 'p0-stop-backroll-none-'+str(row['sequence'])
        direction, target_phase = self.PLAN[len(self.trials)-1]
        if self.stage == 'hold':
            press = trial.get('space_hold_press_at')
            if press is not None and row['read_ended'] > press:
                if held != {*DIRECTIONS[direction], 'space'} or pending:
                    self._fail_source('actual_running_hold_interrupted')
            if (press is not None and clock[0] == self.RUN
                    and row['read_ended']-press >= self.HOLD_S):
                trial.update(hold_direction=direction, target_stop_phase_s=target_phase,
                    roll_request_direction=self.ROLL_REQUEST_DIRECTION,
                    run_source_observation=RollLightProbe._observation(row), run_source_clock=list(clock),
                    actual_space_hold_before_withdraw_s=row['read_ended']-press,
                    stop_observations=[], direction_withdraw_at=now)
                self.stage, self.stage_at = 'wait_stop', now
                # Sprint None preserves held Space. Only WASD is released.
                return self._request('withdraw_direction', row, now, (0, 0, 0))
            return (none_id, direction, 0, 0)
        if now-self.stage_at > self.STOP_WAIT_S+1e-9:
            self._fail_source('10022200_phase_not_observed_within_bound')
        if 'space' not in held or pending or held-{'space', *DIRECTIONS[direction]}:
            self._fail_source('Space_hold_or_direction_release_invalid')
        observation = dict(sequence=row['sequence'], at=row['read_ended'], clock=list(clock),
            animation_a=own.get('animation_a'), animation_b=own.get('animation_b'),
            held=sorted(held), pending=deepcopy(pending))
        trial['stop_observations'].append(observation)
        proof = self._direction_none_proof(trial, row)
        trial['direction_none_proof'] = proof
        if proof['interrupted']:
            self._fail_source('direction_none_key_interval_interrupted')
        if clock[0] == self.STOP_BODY:
            previous = trial.get('last_stop_phase_s')
            if previous is not None and clock[1] < previous-.001:
                self._fail_source('10022200_restarted_before_request')
            trial.setdefault('first_10022200_observation', deepcopy(observation))
            trial['last_stop_phase_s'] = clock[1]
            if (held == {'space'} and clock[1]+1e-9 >= target_phase
                    and (self.ROLL_REQUEST_DIRECTION != 3 or proof['qualified_for_reverse'])):
                trial.update(roll_source_sequence=row['sequence'], roll_source_read_ended=row['read_ended'],
                    roll_source_clock=list(clock), source_10022200_verified=True,
                    direction_none_proof_at_roll=deepcopy(proof),
                    actual_space_hold_before_roll_s=row['read_ended']-trial['space_hold_press_at'])
                self.stage, self.stage_at = 'roll_pending', now
                return self._request('roll', row, now, (self.ROLL_REQUEST_DIRECTION, 0, 1))
        elif 'first_10022200_observation' in trial:
            self._fail_source('10022200_exited_before_requested_phase')
        elif clock[0] not in (self.RUN, self.IDLE):
            # In particular 10026250 is NOT relabeled as the desired stop body.
            self._fail_source('unexpected_body_before_10022200:'+str(clock[0]))
        return (none_id, 0, 0, 0)

    def summary(self):
        result = super().summary()
        result.pop('hold_direction', None)
        result.pop('required_roll_action', None)
        result['pending_observed_body_ids'] = result.pop('pending_locomotion_animation_ids')
        result.update(direction_phase_plan=self.direction_phase_plan(), reverse_none_minimum_s=self.REVERSE_NONE_S,
            required_source_animation_id=self.STOP_BODY, required_source_held=['space'],
            stop_observation_timeout_s=self.STOP_WAIT_S, changes_training_mask=False,
            all_six_sources_observed=(len(self.trials) == self.TRIALS
                and all(t.get('source_10022200_verified') is True for t in self.trials)))
        for trial in result['trials']:
            trial['source_requirement_satisfied'] = trial.get('source_10022200_verified') is True
            trial['immediate_cancel_or_buffered_followup_inferred'] = False
        result['claim_limit'] = (
            'At most six P0 W/WD RUN -> direction None with Space held -> actual 10022200 requests. '
            'Phase0/.1 requests W Roll; phase.2 requests S Roll only after actual release events prove '
            'at least 150ms without WASD. Keep direction/phase-specific results separate. '
            'Missing, exited or restarted 10022200 stops the probe without substituting RUN or 10026250. '
            'Roll onset/key-edge delays may reflect buffering after this body exits; completion is not '
            'proof of immediate DodgeCancel, a universal backward-roll mapping, or permission to change production masks.')
        return result
