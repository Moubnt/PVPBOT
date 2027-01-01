"""Bounded P0 hold/Keep/redundant-Hold/Release/STOP diagnostics; never Light.

Uses the INSTALLED DefenseCadence. Import sends no input and opens no devices.
"""
from copy import deepcopy

import numpy as np

from .defense_cadence import DefenseCadence
from .roll_light_probe import RollLightProbe, finite
from .sprint_light_probe import SprintLightProbe


class HoldDwellProbe(SprintLightProbe):
    VERSION = 'p0-hold-dwell-no-light-v4-mechanical-terminal-frame'
    # Exact non-emitting turn certified in fixed_scope_close_mixed_v3_crouch_turn_v2.json;
    # observed with a release-only peer in sprint_hold_dwell_001, sequence 33.
    PASSIVE_TARGET_IDS = SprintLightProbe.PASSIVE_TARGET_IDS | frozenset((10026020,))
    # Fixed-profile locomotion plus existing probe Roll identities. An observed
    # Roll endpoint is still an unintended Roll and stops the probe.
    OWN_TERMINAL_IDS = (PASSIVE_TARGET_IDS | RollLightProbe.ROLL_ENTRY_WALK_IDS
                        | SprintLightProbe.ROLL_IDS | frozenset((SprintLightProbe.RUN,10022200)))
    HOLD_S = 1.4
    MAX_TOTAL_S = 15.
    MAX_PEER_UNKNOWN_ROWS = 3
    MAX_PEER_UNKNOWN_SPAN_S = .150

    @classmethod
    def preflight(cls):
        config=DefenseCadence(.25,cls.HOLD_S,sprint_mode='hold_dwell').configuration()
        if config.get('sprint_mode')!='hold_dwell':
            raise RuntimeError('installed_hold_dwell_cadence_required')
        return config

    def __init__(self,baseline,*,now):
        # Keep the existing own-clock/identity/lock guard. Peer phase is not an
        # input to these no-tactic key mechanics; never synthesize a clock for it.
        probe_class=type(self)
        class BaselineGuard(RollLightProbe):
            @staticmethod
            def _clock(slot,checked_at):
                return probe_class._mechanical_clock(slot,checked_at,probe_class.OWN_TERMINAL_IDS)[0]
        guard=BaselineGuard(baseline,now=now,light_phase_s=0.)
        self.peer_clock_unknown=[]
        self._peer_unknown_count=0
        self._peer_unknown_since=None
        self._last_peer_clock_evidence=None
        peer_clock=self._peer_clock(baseline,now=now)
        if (any(s.get('animation_a')!=self.IDLE or s.get('animation_b')!=self.IDLE for s in baseline['slots'])
                or peer_clock is not None and peer_clock[0]!=self.IDLE):
            raise RuntimeError('hold_dwell_requires_idle_pair')
        self.initial=guard.initial
        self.identities=tuple(s['local_id'] for s in baseline['slots'])
        self.started_at=self.stage_at=now
        self.stage='ready'
        self.last_sequence,self.last_end=baseline['sequence'],baseline['read_ended']
        self.final=self.initial
        self.trials,self.requests,self.events,self.input_events=[],[],[],[]
        self.stopped=self.done=False
        self.stop_reason=None
        self.configuration=self.preflight()
        self.cadence=DefenseCadence(.25,self.HOLD_S,sprint_mode='hold_dwell')
        self.periodic=DefenseCadence(.25,1.2)
        self.baseline_hp=tuple(s['hp'] for s in baseline['slots'])
        self.stop_due=False
        self.stop_proof=None
        self.decisions=[]

    @staticmethod
    def _mechanical_clock(slot,now,terminal_ids):
        clock=RollLightProbe._clock(slot,now)
        if clock is not None:return clock,False
        identifier,phase,duration,speed,stamp=(slot.get(k) for k in ('animation_internal_id',
            'animation_elapsed_seconds','animation_duration_seconds','animation_speed','sample_ended'))
        # Only finite certified nonattack identities at the EXACT endpoint.
        # No epsilon, clamping, synthetic phase, active window or reader change.
        if (slot.get('animation_clock_observed') is True and slot.get('animation_clock_status')=='observed'
                and type(identifier) is int and identifier in terminal_ids
                and all(slot.get(k) in terminal_ids for k in ('animation_a','animation_b'))
                and finite(phase) and finite(duration) and 0<phase==duration
                and finite(speed) and abs(speed-1.)<=1e-6
                and finite(stamp) and 0<=now-stamp<=.075):
            return (identifier,phase,duration),True
        return None,False

    def _peer_clock(self,row,*,now):
        enemy=row['slots'][1]
        stamp=enemy.get('sample_ended')
        if (not finite(stamp) or not 0<=now-stamp<=.075
                or any(enemy.get(k) not in self.PASSIVE_TARGET_IDS for k in ('animation_a','animation_b'))):
            raise RuntimeError('hold_dwell_stale_or_nonpassive_peer_AB')
        clock,passive_terminal=self._mechanical_clock(enemy,now,self.PASSIVE_TARGET_IDS)
        if clock is not None and clock[0] not in self.PASSIVE_TARGET_IDS:
            raise RuntimeError('hold_dwell_unreliable_clock_or_peer_not_passive')
        evidence=dict(sequence=row['sequence'],at=row['read_ended'],clock_known=clock is not None,
            passive_exact_terminal_frame=passive_terminal,
            animation_a=enemy.get('animation_a'),animation_b=enemy.get('animation_b'),
            raw={k:deepcopy(enemy.get(k)) for k in ('animation_clock_observed','animation_clock_status',
                'animation_internal_id','animation_elapsed_seconds','animation_duration_seconds','read_errors')})
        self._last_peer_clock_evidence=evidence
        if clock is None:
            # Only an explicitly unknown reader value is eligible, not a
            # purportedly observed clock with invalid numbers or speed.
            if enemy.get('animation_clock_observed') is not False:
                raise RuntimeError('hold_dwell_invalid_observed_peer_clock')
            if self._peer_unknown_since is None:self._peer_unknown_since=row['read_ended']
            self._peer_unknown_count+=1
            evidence.update(consecutive_unknown=self._peer_unknown_count,
                unknown_span_s=row['read_ended']-self._peer_unknown_since)
            self.peer_clock_unknown.append(deepcopy(evidence))
            if (self._peer_unknown_count>self.MAX_PEER_UNKNOWN_ROWS
                    or evidence['unknown_span_s']>self.MAX_PEER_UNKNOWN_SPAN_S):
                raise RuntimeError('hold_dwell_peer_clock_unknown_bound')
        else:
            self._peer_unknown_count=0
            self._peer_unknown_since=None
        return clock

    def _base_mask(self):
        mask=np.zeros(16,dtype=bool);mask[:12]=True;mask[12]=True
        return mask  # Passive peer: Roll gate closed. No attack tactic offered.

    def _choose(self,role,row,now,action):
        mask=self.cadence.mask(self._base_mask(),row['read_ended'])
        if not all(mask[offset+value] for offset,value in zip((0,9,12),action)):
            raise RuntimeError('hold_dwell_probe_action_outside_actual_mask')
        trial=self.trials[-1] if self.trials else None
        prefix=trial['request_prefix'] if trial else 'p0-hold-dwell-ready'
        request_id=prefix+'-'+role
        if any(r['request_id']==request_id for r in self.requests):
            raise RuntimeError('hold_dwell_duplicate_request')
        record=dict(request_id=request_id,role=role,decision_at=now,action=list(action),
            source_sequence=row['sequence'],source_at=row['read_ended'],input=deepcopy(row['input']),
            peer_clock=deepcopy(self._last_peer_clock_evidence),
            own_clock=deepcopy(self._last_own_clock_evidence),
            cadence_features=self.cadence.features(row['read_ended'],control_available=True),
            actual_mask=mask.tolist(),deadline_before=self.cadence.deadlines[1],
            periodic_release_available=bool(self.periodic.mask(self._base_mask(),row['read_ended'])[11]),
            submit_started_at=None,submit_returned_at=None)
        self.requests.append(record)
        self.cadence.consume(action,row['read_ended'])
        # Diagnostic comparison only: at an unavailable periodic sprint slot,
        # its own legal action is Keep; never use this shadow to control input.
        shadow_sprint=action[1] if self.periodic.available(1,row['read_ended']) else 0
        self.periodic.consume((action[0],shadow_sprint,0),row['read_ended'])
        record['deadline_after']=self.cadence.deadlines[1]
        return (request_id,*action)

    def record_input_events(self,events):
        if any(e.get('event')=='key_event' and e.get('key') in ('light','heavy','skill')
               and e.get('operation')=='press' for e in events):
            raise RuntimeError('unexpected_attack_key_in_no_light_probe')
        if any(e.get('event')=='key_event' and e.get('key')=='space' and e.get('operation')=='press'
               and not any(e.get('request_id')==t['request_prefix']+'-hold' for t in self.trials) for e in events):
            raise RuntimeError('unexpected_repress_during_continuous_hold')
        super().record_input_events(events)

    def observe(self,row,*,now):
        if self.stopped or self.done or self.stop_due:
            raise RuntimeError('hold_dwell_observe_after_completion')
        RollLightProbe._valid_pair(row)
        if (row['sequence']!=self.last_sequence+1 or row.get('external_gap') is not False
                or not 0<row['read_ended']-self.last_end<=.075
                or not 0<=now-row['read_ended']<=.075
                or row.get('hp_micro',{}).get('complete') is not True):
            raise RuntimeError('hold_dwell_observation_or_HP_gap')
        own,enemy=row['slots'];state=row.get('input',{})
        if (tuple(s.get('local_id') for s in row['slots'])!=self.identities
                or tuple(s['hp'] for s in row['slots'])!=self.baseline_hp
                or own.get('locked') is not True or own.get('lock_target_handle')!=enemy['local_id']
                or not finite(own.get('stamina_raw')) or own['stamina_raw']<=0
                or state.get('enabled') is not True or state.get('fault_reason')):
            raise RuntimeError('hold_dwell_identity_HP_lock_input_or_stamina_changed')
        clock,own_terminal=self._mechanical_clock(own,now,self.OWN_TERMINAL_IDS)
        if clock is None:
            raise RuntimeError('hold_dwell_unreliable_clock_or_peer_not_passive')
        self._last_own_clock_evidence=dict(animation_id=clock[0],phase=clock[1],duration=clock[2],
                                          exact_terminal_frame=own_terminal)
        enemy_clock=self._peer_clock(row,now=now)
        if now-self.started_at>self.MAX_TOTAL_S or now-self.stage_at>5.:
            raise RuntimeError('hold_dwell_bounded_probe_timeout')
        self.last_sequence,self.last_end=row['sequence'],row['read_ended']
        self.final=RollLightProbe._observation(row)
        held,pending=state['held'],state['pending']
        idle=clock[0]==self.IDLE and (enemy_clock is None or enemy_clock[0]==self.IDLE) and all(
            s.get('animation_a')==s.get('animation_b')==self.IDLE for s in row['slots'])
        self.cadence.observe_input(row['read_ended'],state,control_available=True,confirmed_at=now)
        if self.stage=='ready':
            if idle and not held and not pending:
                number=len(self.trials)+1
                self.trials.append(dict(trial=number,request_prefix=f'p0-hold-dwell-{number}',
                    kind=('mature_keep','redundant_hold','short_hold_stop')[number-1],roll_observations=[]))
                self.cadence.reset();self.periodic.reset()
                self.cadence.observe_input(row['read_ended'],state,control_available=True,confirmed_at=now)
                self.stage,self.stage_at='hold',now
                return self._choose('hold',row,now,(1,1,0))
            return self._choose('ready-'+str(row['sequence']),row,now,(0,0,0))
        trial=self.trials[-1]
        if clock[0] in self.ROLL_IDS:
            trial['roll_observations'].append(dict(sequence=row['sequence'],at=row['read_ended'],id=clock[0],
                phase=clock[1],duration=clock[2],exact_terminal_frame=own_terminal))
            raise RuntimeError('hold_dwell_unintended_roll')
        press=trial.get('space_press_at')
        mask=self.cadence.mask(self._base_mask(),row['read_ended'])
        if self.stage in ('hold','after_choice'):
            if press is not None and row['read_ended']>press and (not {'w','space'}<=set(held) or pending):
                raise RuntimeError('hold_dwell_actual_hold_interrupted')
            running=(press is not None and clock[0]==self.RUN and {'w','space'}<=set(held) and not pending)
            if trial['trial']==3 and running and row['read_ended']-press>=.2:
                if mask[11]:raise RuntimeError('short_stop_case_no_longer_inside_dwell')
                trial.update(stop_source_at=row['read_ended'],policy_release_mask=False,
                             actual_hold_lower_bound_s=row['read_ended']-press)
                self.stop_due=True
                return None  # Worker immediately invokes existing runtime.request_stop.
            if self.stage=='hold' and running and mask[11] and row['read_ended']-press>=self.HOLD_S:
                role='mature_keep' if trial['trial']==1 else 'repeat_hold'
                trial.update(mature_choice_at=row['read_ended'],mature_deadline=self.cadence.deadlines[1])
                self.stage='after_choice'
                return self._choose(role,row,now,(1,0 if trial['trial']==1 else 1,0))
            if self.stage=='after_choice':
                if not mask[11] or self.cadence.deadlines[1]!=trial['mature_deadline']:
                    raise RuntimeError('Keep_or_repeated_Hold_reclosed_Release')
                periodic_open=self.periodic.mask(self._base_mask(),row['read_ended'])[11]
                if running and row['read_ended']-trial['mature_choice_at']>=.1-1e-8 and not periodic_open:
                    trial.update(release_source_sequence=row['sequence'],release_source_at=row['read_ended'],
                        release_source_run_clock=list(clock),periodic_release_available=False)
                    self.stage='released'
                    return self._choose('release',row,now,(1,2,0))
            return self._choose('keep-'+str(row['sequence']),row,now,(1,0,0))
        if self.stage=='released':
            release=trial.get('space_release_at')
            if release is not None and row.get('monotonic',0)>release and 'space' not in held and not pending:
                trial['release_observed_at']=row['read_ended']
                direction=0 if mask[0] else 1
                if idle and not held:
                    trial['complete']=True;self.stage,self.stage_at='ready',now
                return self._choose('settle-'+str(row['sequence']),row,now,(direction,0,0))
            return self._choose('release_wait-'+str(row['sequence']),row,now,(1,0,0))
        raise RuntimeError('hold_dwell_unknown_stage')

    def record_stop_result(self,*,started_at,returned_at,runtime,os_keys):
        if (not self.stop_due or not started_at<=returned_at or runtime.get('enabled') is not False
                or runtime.get('held')!=[] or runtime.get('pending')!={} or os_keys!=[]):
            raise RuntimeError('hold_dwell_intentional_stop_not_verified_released')
        self.stop_proof=dict(started_at=started_at,returned_at=returned_at,runtime=deepcopy(runtime),
                            os_keys=list(os_keys),physical_release_time_is_bounded_not_exact=True)
        self.trials[-1]['complete']=True
        self.done=True;self.stage='done'

    def summary(self):
        trials=deepcopy(self.trials)
        for trial in trials:
            a,b=trial.get('space_press_at'),trial.get('space_release_at')
            trial['API_edge_space_hold_s']=None if a is None or b is None else b-a
        return dict(version=self.VERSION,diagnostic_only=True,optimizer_steps=0,done=self.done,
            stage=self.stage,stopped=self.stopped,stop_reason=self.stop_reason,initial=self.initial,final=self.final,
            cadence=self.configuration,trials=trials,observations=self.requests,input_events=self.input_events,
            peer_clock_unknown=deepcopy(self.peer_clock_unknown),
            peer_clock_unknown_limits=dict(max_rows=self.MAX_PEER_UNKNOWN_ROWS,max_span_s=self.MAX_PEER_UNKNOWN_SPAN_S),
            stop_proof=self.stop_proof,automatic_light=False,Roll_live_tested=False,
            claim_limit='Three finite mechanics only; OS trace independently bounds actual keys. Passive peer keeps Roll gate closed; third case tests STOP, not Roll or Light mapping.')
