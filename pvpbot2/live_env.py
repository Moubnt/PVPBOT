"""Real local observations/actions with explicit paired trial boundaries.

P0_attack is a finite three-second diagnostic: one initial None/light choice,
then observation-only feedback. A_roll is a finite close-range defensive trial
with a fixed forward roll (no independent walking). No opponent plans enter
the actor. Both keep physical HP/stamina between trials; death uses full E123.
"""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import json
import math
import os
import threading
import time

import gymnasium as gym
import numpy as np

from .boundary_ppo import BoundaryFrame, BoundaryStep, ExternalInterruption
from .frame_data import FrameData
from .observation_runtime import ObservationRuntime, HistoryConfig, ControlObservation, CandidateBinding
from .timed_history import ACTUAL_TIME_HISTORY_V1
from .trajectory import TrajectoryRecorder, CombatFrame, SampledAction, RewardConfig
from .input_runtime import ActionRequest
from .roll_primitive import FixedForwardRollPrimitive
from .lock_recovery import ENVIRONMENT_VERSION as LOCK_RECOVERY_VERSION
from .async_line_writer import BoundedLineWriter


class LiveBackend:
    action_space = gym.spaces.MultiDiscrete([9, 3, 4])

    def __init__(self, root, output, run_id, *, stage='P0_attack', capture=True, seed=11,
                 trial_seconds=None, attack_delay_range=(.6,1.4), blank_probability=.2,
                 roll_direction_hold_s=.100, a_opponent_style='single_light',
                 attack_interval_range=(.95,1.5), roll_request_cost=0.0,
                 roll_attack_animation_gate=True, control_period_s=.05, max_gap_s=None):
        from .live_io import validate_sampling_period
        self.control_period_s,self.max_gap_s=validate_sampling_period(control_period_s,max_gap_s)
        if self.control_period_s > .05:
            raise ValueError('control period must not exceed the existing 50ms baseline')
        if stage not in ('P0_attack', 'A_roll'):
            raise ValueError('unimplemented live stage')
        if type(roll_attack_animation_gate) is not bool:
            raise ValueError('roll_attack_animation_gate must be bool')
        self.roll_attack_animation_gate=roll_attack_animation_gate
        self._roll_gate_evidence=None
        self._roll_gate_key=None
        self.roll_request_cost=RewardConfig(roll_request_cost=roll_request_cost).roll_request_cost
        self.root=Path(root); self.output=Path(output); self.output.mkdir(parents=True,exist_ok=True)
        self.run_id=run_id; self.stage=stage; self.capture=capture; self.rng=np.random.default_rng(seed)
        self.trial_seconds=float(trial_seconds if trial_seconds is not None else (3 if stage=='P0_attack' else 4))
        self.attack_delay_range=tuple(float(v) for v in attack_delay_range)
        self.blank_probability=float(blank_probability)
        if a_opponent_style not in ('single_light','defense_random_light'):
            raise ValueError('Unsupported frozen A opponent')
        if stage!='A_roll' and a_opponent_style!='single_light':
            raise ValueError('Continuous defensive opponent requires A_roll')
        self.a_opponent_style=a_opponent_style
        self.attack_interval_range=tuple(float(v) for v in attack_interval_range)
        if (len(self.attack_interval_range)!=2 or not all(math.isfinite(v) for v in self.attack_interval_range)
                or not 0<self.attack_interval_range[0]<=self.attack_interval_range[1]):
            raise ValueError('Invalid continuous attack opportunity interval')
        if (not math.isfinite(self.trial_seconds) or self.trial_seconds<3
                or len(self.attack_delay_range)!=2 or not all(math.isfinite(v) for v in self.attack_delay_range)
                or not 0<=self.attack_delay_range[0]<=self.attack_delay_range[1]
                or not math.isfinite(self.blank_probability) or not 0<=self.blank_probability<=1
                or stage=='A_roll' and self.attack_delay_range[1]>self.trial_seconds-2):
            raise ValueError('Invalid finite trial/random-onset configuration or insufficient two-second attack tail')
        history_config=(HistoryConfig() if self.control_period_s == .05 else
                        HistoryConfig(control_period_s=self.control_period_s, max_gap_s=self.max_gap_s,
                                      short_sampling_version=ACTUAL_TIME_HISTORY_V1))
        self.frames=FrameData.load(); self.observer=ObservationRuntime(self.frames,history_config)
        self.candidates={'roll':CandidateBinding(27110,True,(10000000,),evidence='runs/p0/roll_001'),
                         'light':CandidateBinding(27032000,True,(10000000,),evidence='runs/p0/light_001')}
        # A shape-only invalid observation does not touch any device.
        initial=self.observer.build([{},{}],now=0).policy_vector()
        self.observation_space=gym.spaces.Box(-1,1,shape=(len(initial),),dtype=np.float32)
        self.schema=self.observer.schema_manifest(); self.observer.reset('before_live_start')
        self.ledger=TrajectoryRecorder(output=self.output/'transitions.jsonl',max_gap_s=self.max_gap_s,
            reward=RewardConfig(damage_dealt_weight=1 if stage=='P0_attack' else 0,
                                roll_request_cost=self.roll_request_cost))
        self.game_semantics=None
        self.events=[]; self.episodes=[]; self.local=None; self.partner=None
        self.started=False; self.active=False; self.closed=False; self.episode=0; self.step_count=0
        self.last_tactic=None; self.last_action_at=None; self.sample=None; self.need_reset=True
        self.pump_thread=None; self.pump_stop=None; self.pump_error=None; self.update_context=None
        self.dead_slots=set()
        self.last_step_timing=None
        self.roll_primitive=FixedForwardRollPrimitive(hold_s=roll_direction_hold_s)
        self._event_writer=None; self._event_enqueue_sequence=0; self._event_enqueue_at=-math.inf
        self.journal_close_evidence=None; self.journal_flush_evidence=[]; self._journal_cleanup_errors=[]

    def _clear_roll_primitive(self,reason):
        # Also safe during partial construction / failed startup cleanup.
        primitive=getattr(self,'roll_primitive',None)
        if primitive is not None:primitive.clear(reason)

    def emit(self,event,**data):
        # Some evidence payloads carry their own source ``at``.  Preserve it
        # in the JSON record, while the asynchronous queue below uses its own
        # producer clock for strict writer ordering.
        record=dict(event=event,**data); record.setdefault('at',time.perf_counter()); self.events.append(record)
        if self._event_writer is not None:
            self._event_writer.check()
            now=time.perf_counter()
            if now <= self._event_enqueue_at:now=math.nextafter(self._event_enqueue_at,math.inf)
            self._event_enqueue_at=now
            self._event_writer.enqueue(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n',
                                       sequence=self._event_enqueue_sequence,observed_at=now)
            self._event_enqueue_sequence+=1
            return
        with (self.output/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(record,ensure_ascii=False)+'\n')

    def start_async_event_writer(self, *, max_records=1024, max_bytes=8*1024*1024, flush_interval_s=.1):
        if self._event_writer is not None:
            raise RuntimeError('async event writer already started')
        path=self.output/'events.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        writer=BoundedLineWriter(path,max_records=max_records,max_bytes=max_bytes,flush_interval_s=flush_interval_s,
                                 flush_each=True,opener=lambda:path.open('a',encoding='utf-8',newline='\n',buffering=65536))
        writer.start();self._event_writer=writer
        return writer.snapshot()

    def start_live_journals(self):
        """Start bounded append journals after the live ledger has been installed."""
        event=self.start_async_event_writer()
        try:
            transition=self.ledger.start_async_writer()
        except BaseException:
            try:self._event_writer.close()
            finally:self._event_writer=None
            raise
        return {'events':event,'transitions':transition}

    def flush_journals(self, *, timeout=2.):
        evidence={'at':time.perf_counter(),'events':None,'transitions':None}
        if self._event_writer is not None:evidence['events']=self._event_writer.flush_barrier(timeout=timeout)
        evidence['transitions']=self.ledger.flush_async_writer(timeout=timeout)
        self.journal_flush_evidence.append(evidence)
        return evidence

    def _cleanup_emit(self,event,**data):
        try:self.emit(event,**data)
        except BaseException as exc:self._journal_cleanup_errors.append(repr(exc))

    def _close_live_journals(self):
        evidence={'at':time.perf_counter(),'events':None,'transitions':None,'errors':list(self._journal_cleanup_errors)}
        if self._event_writer is not None:
            writer,self._event_writer=self._event_writer,None
            try:evidence['events']=writer.close()
            except BaseException as exc:
                evidence['events']=writer.snapshot(); evidence['events']['close_error']=repr(exc); evidence['errors'].append(repr(exc))
        try:evidence['transitions']=self.ledger.close_async_writer()
        except BaseException as exc:
            evidence['transitions']=self.ledger.async_writer_close_evidence; evidence['errors'].append(repr(exc))
        self.journal_close_evidence=evidence
        try:(self.output/'journal_close.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
        except BaseException as exc:evidence['errors'].append('journal_close_evidence_write:'+repr(exc))
        return evidence

    def fixed_normalization(self):
        return dict(kind='fixed_observable_scaling',schema=self.schema,
                    stage=self.stage,action_dimensions=[9,3,4],
                    roll_semantics='A: fixed forward pulse; independent direction masked None')

    def public_configuration(self):
        row=self.local.row if self.local else None
        return dict(run_id=self.run_id,stage=self.stage,control_period_s=self.control_period_s,
                    max_gap_s=self.max_gap_s,
                    environment_version=LOCK_RECOVERY_VERSION,
                    scenario=dict(trial_seconds=self.trial_seconds,attack_delay_range=self.attack_delay_range,
                                  blank_probability=self.blank_probability,a_opponent_style=self.a_opponent_style,
                                  attack_interval_range=self.attack_interval_range,
                                  observation_tail_seconds=2,within_trial_reset_or_reposition=False),
                    actuator=dict(enabled=self.stage in ('A_roll','D_pvp'),
                        duplicate_roll_mask='fixed_direction_ownership_or_runtime_space_pending',
                        **self.roll_primitive.configuration()),
                    game_semantics=self.game_semantics,
                    roll_attack_animation_gate=dict(enabled=self.roll_attack_animation_gate,
                        scope='live Roll hard rule: fresh A/B or verified internal animation direct Attack membership; immediate startup/recovery allowed',
                        unknowns='closed by the hard rule; Bullet-only tracks and attack persistence are not covered',
                        learned_capability=False),
                    reward=asdict(self.ledger.reward_config),
                    frame_data=self.frames.manifest,
                    equipment=dict(user_reported_both='火焰枪小刺',verified_light_animation=27032000,
                                   inventory_ids_verified=False),
                    actual_pair=None if row is None else row['slots'],
                    last_step_timing=self.last_step_timing,
                    partner_node_id=None if self.partner is None or self.partner.latest is None else self.partner.latest.get('node_id'))

    def start(self):
        from .local_game import LocalGame
        from .partner import Partner
        from .game_semantics import verify_game_semantics
        self._clear_roll_primitive('backend_start')
        try:
            # File/module verification precedes acquiring either input device.
            self.game_semantics=verify_game_semantics(self.root)
            self.ledger=TrajectoryRecorder(output=self.output/'transitions.jsonl',max_gap_s=self.max_gap_s,
                reward=RewardConfig(damage_dealt_weight=1 if self.stage=='P0_attack' else 0,
                    verified_mod_terminal_settlement=self.game_semantics['enabled'],
                    mechanism_id=self.game_semantics.get('mechanism_id'),
                    roll_request_cost=self.roll_request_cost))
            self.start_live_journals()
            (self.output/'game_semantics.json').write_text(json.dumps(self.game_semantics,ensure_ascii=False,indent=2),encoding='utf-8')
            self.local=LocalGame(self.root,self.output/'learner',capture=self.capture,
                                 full_tactics=bool(getattr(self,'full_tactics',False)),
                                 control_period_s=self.control_period_s,max_gap_s=self.max_gap_s)
            self.partner=Partner(self.root,self.run_id,on_failure=self.local.stop)
            self.local.on_failure=self.partner.revoke_lease
            self.partner.start(capture=self.capture,max_seconds=14400,
                reactive_opponents=self.stage=='A_roll' and self.a_opponent_style=='defense_random_light')
            self.local.start(); self.started=True
            self._wait(lambda:self.partner.latest is not None,20)
            self.emit('devices_started',stage=self.stage)
        except BaseException:
            self.stop('startup_failed'); self.close(); raise

    def _tick(self,strict=False):
        try:
            self.partner.check()
            return self.local.tick(strict=strict)
        except BaseException as exc:
            raise ExternalInterruption(str(exc)) from exc

    def _wait(self,condition,timeout=30):
        end=time.perf_counter()+timeout
        while not condition():
            if time.perf_counter()>end: raise ExternalInterruption('paired_condition_timeout')
            self._tick()
        return self.local.row

    def _prepare(self,*,position=True,for_reset=False):
        self._clear_roll_primitive('prepare_maintenance')
        if (not for_reset and bool(getattr(self,'defense_mode',False))
                and self._distance(self.local.row)>4.):
            # The peer is still quiet after reset/receipt. Close only this
            # maintenance gap before asking either camera to acquire lock.
            approach_wait=min(60.,max(12.,self._distance(self.local.row)/1.5+5.))+2.
            self.local.start_maintenance('close_distance',target_distance=4.)
            self._wait(self.local.maintenance_done,approach_wait)
            self.emit('reset_distance_closed',local=self.local.finish_maintenance())
        options={'max_movement_s':0}
        if for_reset:options['reset_only']=True
        seq=self.partner.command('prepare',options)
        target = getattr(self, 'defense_start_distance', 1.0) if position else None
        kind = ('prepare_reset' if for_reset else
                'prepare_spacing' if target is not None and target != 1.0 else 'prepare')
        self.local.start_maintenance(kind,target_distance=target)
        self._wait(lambda:self.local.maintenance_done() and self.partner.reached(seq,{'ready'}))
        try:
            proof=self.local.finish_maintenance()
        except RuntimeError:
            failed=self.local.worker_result
            # The paired F27 frozen exam can opt into the same verified
            # pre-round handoff. Never relax the target or change live play.
            # Six-metre mechanical exams may opt into the same pre-fight
            # handoff. Do not take over a human's controls or alter resets.
            paired_six = (target == 6.0 and not os.environ.get('PVPBOT2_HUMAN_SAMPLE_HANDOFF')
                          and os.environ.get('PVPBOT2_RESTART_VERSION') in {'2224','2226','2227','2228','2229'} and
                          os.environ.get('PVPBOT2_FROZEN_SPACING_HANDOFF') == 'restart_duel_6m')
            paired_exam = ((target == 3.5 or paired_six) and not for_reset and
                           os.environ.get('PVPBOT2_EXAM_SPACING_RECOVERY') == 'f27_library')
            if (kind!='prepare_spacing' or not (getattr(self,'training_spacing_recovery',False) or paired_exam)
                    or failed.get('error')!="TimeoutError('positioning distance unavailable')"
                    or not failed.get('spacing_probes')):
                raise
            # The host's preparation job has joined and released its keys.
            # Hand the same measured target to the already prepared, leased peer.
            from .opening_flame_spear import validate_pair
            before=self._tick()
            ids=validate_pair(before,now=time.perf_counter())
            hp=[actor['hp'] for actor in before['slots']]
            seq=self.partner.command('prepare',dict(max_movement_s=0,training_spacing_m=target))
            self._wait(lambda:self.partner.reached(seq,{'ready'}),12.)
            receipt=(self.partner.latest or {}).get('maintenance_proof') or {}
            moved=receipt.get('training_spacing') or {}
            after=self._tick()
            validate_pair(after,now=time.perf_counter(),identities=ids)
            actual=self._distance(after)
            if (receipt.get('command_seq')!=seq or receipt.get('round_id')!=self.partner.round
                    or moved.get('target_m')!=target or moved.get('identities') is None
                    or [actor['hp'] for actor in after['slots']]!=hp
                    or actual is None or not math.isfinite(actual) or abs(actual-target)>.25):
                raise RuntimeError('peer_training_spacing_not_verified')
            proof=dict(success=True,correct_lock=True,positioning_kind='paired_training_spacing',
                       target_distance=target,distance_initial=self._distance(before),distance_final=actual,
                       peer=receipt,host_probes=failed['spacing_probes'])
        self.emit('paired_prepared',local=proof,round=self.partner.round)

    def _reset(self):
        self._clear_roll_primitive('reset_maintenance')
        began=time.perf_counter()
        if self.dead_slots:
            self._wait(lambda:self.dead_slots.issubset(self.local.death_seen) and not any(60502 in
                (s['animation_a'],s['animation_b'],s.get('animation_internal_id') if s.get('animation_clock_observed') else None)
                for s in self.local.row['slots']),20)
        self._prepare(position=False,for_reset=bool(getattr(self,'defense_mode',False)))
        seq=self.partner.command('reset',{'barrier_id':f'{self.run_id}:{self.partner.round}:paired_ready'})
        self.local.start_maintenance('reset')
        self._wait(lambda:self.local.maintenance_done() and self.partner.reached(seq,{'reset_ready'}),35)
        result=self.local.finish_maintenance()
        self._wait(lambda:all(s['hp']==s['max_hp'] and not any(s.get(k) in {55200,50210,50180,60502}
            for k in ('animation_a','animation_b')) for s in self.local.row['slots']),10)
        self.local.death_seen.clear();self.dead_slots.clear();self.need_reset=False
        self.emit('paired_reset_complete',seconds=time.perf_counter()-began,local=result,round=self.partner.round)

    def _observe_roll_attack_animation_gate(self,row):
        """Persist the A/B/internal proof belonging to this exact source row.

        FullPVPBackend calls this helper from its own frame builder.  The
        corresponding action mask must consume the stored evidence, never a
        newer raw sampler row or a peer's private scheduling state.
        """
        if getattr(self, '_capture_frame_reference_source', False):
            # Evaluation reference only; copy the same current s_t as the mask.
            # Scalar whitelist excludes opponent schedules and private plans.
            fields=('valid','animation_clock_observed','animation_internal_id',
                    'animation_elapsed_seconds','sample_ended')
            self._frame_reference_source=dict(sample_id=f'{self.episode_id}:{row["sequence"]}',
                read_ended=row['read_ended'], enemy={k:row['slots'][1].get(k) for k in fields})
        if self.roll_attack_animation_gate:
            from .attack_animation_gate import observed_attack_animation
            self._roll_gate_evidence=observed_attack_animation(self.frames,row['slots'][1],now=row['read_ended'])
            key=tuple(self._roll_gate_evidence[k] for k in
                      ('source_animation_a','source_animation_b','source_internal_id','allowed','reason'))
            if key!=self._roll_gate_key:
                self.emit('roll_attack_animation_gate',episode_id=self.episode_id,**self._roll_gate_evidence)
                self._roll_gate_key=key
        else:
            self._roll_gate_evidence=None
            self._roll_gate_key=None
        return self._roll_gate_evidence

    def _roll_attack_animation_allowed(self):
        """Read only the proof saved while building the current ``s_t``."""
        return (not self.roll_attack_animation_gate
                or bool((self._roll_gate_evidence or {}).get('allowed')))

    def _frame(self,row):
        self._observe_roll_attack_animation_gate(row)
        state=row['input']; pending=state.get('pending',{})
        observed_pending={{'space':'roll'}.get(key,key) for key in pending}
        primitive=self.roll_primitive.snapshot()
        if (self.stage=='A_roll' and primitive['started_at'] is not None
                and primitive['started_at']<=row['read_ended']<primitive['deadline']):
            # Only the ownership that already existed at this observation time
            # is visible. Do not backfill a newly submitted request into an old row.
            observed_pending.add('roll')
        held=frozenset({'light':'mouse_left','heavy':'shift'}.get(key,key) for key in state.get('held',[]))
        observation=self.observer.build(row['slots'],now=row['read_ended'],candidates=self.candidates,
            control=ControlObservation(held_keys=held,held_keys_observed=True,
                pending=frozenset(observed_pending),pending_observed=True,
                control_available=bool(state.get('enabled')),maintenance_active=False,
                last_tactic=self.last_tactic,last_action_age_s=None if self.last_action_at is None else row['read_ended']-self.last_action_at))
        if not observation.valid or observation.external_interrupt:
            raise ExternalInterruption('invalid_policy_observation:'+str(observation.diagnostics))
        vector=np.asarray(observation.policy_vector(),dtype=np.float32)
        return BoundaryFrame(vector,f'{self.episode_id}:{row["sequence"]}',self.episode_id,row['read_ended'])

    def begin_next_episode(self,policy_version,*,seed=None):
        self._stop_pump()
        if not self.started or self.active:
            raise RuntimeError('begin outside paused ready boundary')
        self._clear_roll_primitive('fresh_trial')
        self.policy_version=policy_version
        if self.need_reset:self._reset()
        self._prepare()
        self.episode+=1;self.episode_id=f'{self.run_id}:{self.stage}:{self.episode}'
        self.step_count=0;self.sample=None;self.last_tactic=None;self.last_action_at=None
        duration=self.trial_seconds
        before=self.local.row
        opponent=dict(style='passive' if self.stage=='P0_attack' else self.a_opponent_style,
            seed=int(self.rng.integers(0,2**31-1)),duration_s=duration,tail_s=2,
            allow_partial_hp=True,trial_id=self.episode_id)
        if opponent['style']=='defense_random_light':
            opponent['frozen_config']=dict(start_delay_s=list(self.attack_delay_range),
                defense_interval_s=list(self.attack_interval_range),blank_probability=self.blank_probability)
        else:
            opponent.update(start_delay_range_s=list(self.attack_delay_range),blank_probability=self.blank_probability)
        seq=self.partner.command('opponent',opponent,next_round=True)
        self._wait(lambda:self.partner.reached(seq,{'opponent'}),5)
        if [s['hp'] for s in before['slots']] != [s['hp'] for s in self.local.row['slots']]:
            raise ExternalInterruption('HP_changed_before_trial_baseline')
        self.local.resume();row=self._tick();self.observer.reset('fresh_trial')
        self.first_at=row['read_ended'];self.deadline=self.first_at+duration
        self.current=self._frame(row)
        self.ledger.begin_episode(CombatFrame.from_sample(row,episode_id=self.episode_id,mode='combat'),policy_version=policy_version)
        self.active=True
        self.episode_stats=dict(episode_id=self.episode_id,stage=self.stage,policy_version=policy_version,
            started_at=self.first_at,damage_dealt=0.,damage_taken=0.,roll_requests=0,light_requests=0,steps=0,
            controllable_tactic_decisions=0,
            distance_initial=self._distance(row),initial_hp=[s['hp'] for s in row['slots']])
        self.emit('episode_started',**self.episode_stats)
        return self.current

    @staticmethod
    def _distance(row):
        a,b=row['slots'];return math.hypot(a['position_x']-b['position_x'],a['position_z']-b['position_z'])

    def action_masks(self):
        mask=np.zeros(16,dtype=bool);mask[[0,9,12]]=True
        if any(s['hp']<=0 or 60502 in (s['animation_a'],s['animation_b']) for s in self.local.row['slots']):
            return mask
        if self.stage=='P0_attack' and self.step_count==0:mask[14]=True
        elif self.stage=='A_roll':
            # Use exactly the source observation that built s_t, not a newer
            # sampler row or the partner's private upcoming attack schedule.
            if not self._roll_attack_animation_allowed():
                return mask
            primitive=self.roll_primitive.snapshot()
            mechanical_pending=(primitive['deadline'] is not None
                and time.perf_counter()<primitive['deadline'])
            if not mechanical_pending and 'space' not in self.local.runtime.snapshot()['pending']:
                mask[13]=True
        return mask

    def record_policy_sample(self,action,log_probability,value_estimate,mask,policy_version,sampled_at):
        if self.sample is not None:raise RuntimeError('unconsumed policy sample')
        self.sample=SampledAction(f'{self.episode_id}:a{self.step_count}',self.current.sample_id,sampled_at,
            tuple(int(v) for v in action),float(log_probability),tuple(bool(v) for v in mask),policy_version,
            value_estimate=float(value_estimate),action_dimensions=tuple(int(v) for v in self.action_space.nvec))

    def step(self,action):
        step_began=time.perf_counter()
        if not self.active or self.sample is None:raise RuntimeError('step needs exact policy sampling record')
        if tuple(int(v) for v in action)!=self.sample.sampled_action:raise RuntimeError('sample label changed')
        direction,sprint,tactic=self.sample.sampled_action
        self.episode_stats['controllable_tactic_decisions']+=int(sum(self.sample.actual_mask[12:])>1)
        # v2 explicitly gives a submitted fixed-forward roll bounded W ownership.
        # During that primitive only, direction None is an arbitration exception;
        # raw category labels/log-probability/mask remain the policy sample.
        actual_direction=direction
        if self.stage=='A_roll':
            submitted_at=time.perf_counter()
            decision=self.roll_primitive.resolve(direction,tactic,now=submitted_at)
            actual_direction=decision.direction
        else:
            decision=None
        self.local.runtime.submit(ActionRequest(self.sample.action_id,direction=actual_direction,sprint=sprint,
            tactic=tactic,policy_version=str(self.policy_version),sampled_log_prob=self.sample.log_probability))
        if decision is not None:
            self.emit('actuator_decision',action_id=self.sample.action_id,submitted_at=submitted_at,
                sampled_action=self.sample.sampled_action,log_probability=self.sample.log_probability,
                actual_mask=self.sample.actual_mask,actuator_version=self.roll_primitive.actuator_version,
                primitive=decision.as_dict())
        if tactic:
            self.last_tactic=('none','roll','light','heavy')[tactic];self.last_action_at=self.sample.sampled_at
            if tactic==1:self.episode_stats['roll_requests']+=1
            if tactic==2:self.episode_stats['light_requests']+=1
        tick_began=time.perf_counter()
        row=self._tick(strict=True);self.step_count+=1
        tick_returned=time.perf_counter()
        finite_end=row['read_ended']>=self.deadline
        frame=CombatFrame.from_sample(row,episode_id=self.episode_id,mode='combat')
        ledger_began=time.perf_counter()
        transition=self.ledger.record(self.sample,frame,boundary='trial_complete' if finite_end else None)
        ledger_returned=time.perf_counter()
        self.sample=None
        if not transition.trainable:raise ExternalInterruption(transition.interruption_reason)
        for event in transition.hp_events:
            if event.kind=='damage' and event.scope=='combat':
                self.episode_stats['damage_dealt' if event.actor=='enemy' else 'damage_taken']+=event.amount
        done=transition.terminated or finite_end
        observation_began=time.perf_counter()
        self.current=self._frame(row)
        observation_returned=time.perf_counter()
        self.last_step_timing=dict(sequence=row['sequence'],sampled_at=row['read_ended'],
            step_began=step_began,tick_began=tick_began,tick_returned=tick_returned,
            ledger_began=ledger_began,ledger_returned=ledger_returned,
            observation_began=observation_began,observation_returned=observation_returned,
            tick_seconds=tick_returned-tick_began,ledger_seconds=ledger_returned-ledger_began,
            observation_seconds=observation_returned-observation_began,
            age_after_build_seconds=observation_returned-row['read_ended'])
        if observation_returned-row['read_ended']>.020:
            self.emit('slow_backend_step',**self.last_step_timing)
        if done:
            # Persisted terminal damage precedes both stops. Finite trial tails
            # cover a single verified light attack, never end on first roll.
            self._clear_roll_primitive('trial_boundary_pause')
            self.local.pause();seq=self.partner.command('idle')
            self._wait(lambda:self.partner.reached(seq,{'idle','terminal'}),5)
            self.active=False;self.need_reset=transition.terminated
            if transition.terminated:self.dead_slots={i for i,dead in enumerate(frame.dead) if dead}
            self.episode_stats.update(steps=self.step_count,ended_at=row['read_ended'],outcome=transition.outcome,
                terminal=transition.terminated,distance_final=self._distance(row),final_hp=[s['hp'] for s in row['slots']])
            self.episodes.append(self.episode_stats.copy())
            with (self.output/'episodes.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(self.episode_stats)+'\n')
            self.emit('episode_closed',**self.episode_stats)
            self._start_pump()
        return BoundaryStep(self.current,float(transition.reward),terminated=done,boundary_closed=done,
            info={'boundary_kind':'death' if transition.terminated else 'trial_complete' if done else None})

    @contextmanager
    def paused_gc_boundary(self):
        """No timed observation waiter spans an explicit, stopped-input GC.

        Keep the real watchdog and lease limits. Recheck the elapsed heartbeat
        budget before any post-GC tick can accidentally refresh an expired one.
        Both surrounding ticks are noncombat observations, never PPO samples.
        """
        if self.active:
            raise RuntimeError('GC requires a closed battle boundary')
        if not self.started or self.closed:
            yield;return
        if self.local.stop_reason or self.local.runtime.fault_reason:
            with self.paused_pump():yield
            return
        state=self.local.runtime.snapshot()
        worker=self.local.worker
        maintenance=self.local.maintenance.input
        if (state['enabled'] or state['held'] or state['pending']
                or worker is not None and worker.is_alive()
                or maintenance.inputs_permitted or maintenance.held_snapshot):
            raise RuntimeError('GC requires both policy and maintenance inputs disabled and released')
        peer=self.partner.latest or {}
        peer_runtime=peer.get('runtime') or {}
        if (peer.get('phase') not in {'idle','terminal','ready','reset_ready'}
                or peer.get('maintenance_disabled') is not True or peer.get('os_keys')!=[]
                or peer_runtime.get('enabled') is not False
                or peer_runtime.get('held')!=[] or peer_runtime.get('pending')!={}):
            raise RuntimeError('GC requires the paired worker to acknowledge released idle inputs')
        existing=self.pump_thread is not None
        self._stop_pump()
        restored=False
        try:
            # Conservative anchor precedes the tick's actual heartbeat update.
            refreshed_before=time.perf_counter()
            self._tick()
            yield
            elapsed=time.perf_counter()-refreshed_before
            if elapsed>=self.local.runtime.heartbeat_timeout_s:
                raise ExternalInterruption('paused_GC_exceeded_input_heartbeat_budget')
            self._tick()
            restored=True
        except BaseException:
            self.stop('paused_GC_resynchronization_failed')
            raise
        finally:
            if restored and existing and not self.local.stop_reason and not self.local.runtime.fault_reason:
                self._start_pump()

    @contextmanager
    def paused_pump(self):
        """Only paused maintenance observation, never hiding a frozen actor."""
        if not self.started or self.closed:
            self._clear_roll_primitive('inactive_paused_context')
            yield;return
        if self.local.stop_reason or self.local.runtime.fault_reason:
            self._clear_roll_primitive('faulted_paused_context')
            # Fail-closed inputs need no live heartbeat while saving recovery.
            if self.pump_stop:self.pump_stop.set()
            if self.pump_thread:
                self.pump_thread.join(timeout=1)
                if self.pump_thread.is_alive():raise RuntimeError('faulted_monitor_still_alive')
                self.pump_thread=None
            yield;return
        if self.active or self.local.runtime.snapshot()['enabled']:
            raise RuntimeError('paused pump requires exclusive closed input boundary')
        self._clear_roll_primitive('paused_context')
        existing=self.pump_thread is not None
        if not existing:self._start_pump()
        try:yield
        finally:
            if not existing:self._stop_pump()
            elif self.pump_error:raise ExternalInterruption(str(self.pump_error))

    def _start_pump(self):
        if self.pump_thread is not None:return
        self.pump_stop=threading.Event();self.pump_error=None
        def run():
            try:
                while not self.pump_stop.is_set():self._tick()
            except BaseException as exc:self.pump_error=exc;self.local.stop('paused_monitor_failed')
        self.pump_thread=threading.Thread(target=run,name='paused_observation_monitor',daemon=True);self.pump_thread.start()

    def _stop_pump(self):
        if self.pump_thread is None:return
        self.pump_stop.set();self.pump_thread.join(timeout=1)
        if self.pump_thread.is_alive():
            self.local.stop('paused_monitor_join_timeout')
            raise ExternalInterruption('paused_monitor_join_timeout')
        self.pump_thread=None
        if self.pump_error:raise ExternalInterruption(str(self.pump_error))

    def on_update_start(self):
        self.update_started=time.perf_counter();self.update_context=self.paused_pump();self.update_context.__enter__()
        self.emit('GPU_update_begin')

    def on_update_end(self,policy_version):
        context,self.update_context=self.update_context,None;context.__exit__(None,None,None)
        self.emit('GPU_update_complete',seconds=time.perf_counter()-self.update_started,policy_version=policy_version)

    def stop(self,reason):
        self.active=False
        self._clear_roll_primitive('stop:'+reason)
        if self.local:self.local.stop(reason)
        if self.partner and self.partner.renewer:self.partner.renewer.stop_event.set()
        self._cleanup_emit('paired_stop_requested',reason=reason)

    def close(self):
        if self.closed:return
        errors=[]
        try:self.stop('backend_scope_end')
        except BaseException as exc:errors.append(exc)
        try:
            if self.pump_stop:self.pump_stop.set()
            if self.pump_thread:
                self.pump_thread.join(timeout=1)
                if self.pump_thread.is_alive():raise RuntimeError('paused_monitor_alive_retaining_resources')
                self.pump_thread=None
        except BaseException as exc:errors.append(exc)
        try:
            if self.partner:self._cleanup_emit('partner_stop_result',result=self.partner.close())
        except BaseException as exc:errors.append(exc)
        try:
            if self.local:self.local.close()
        except BaseException as exc:errors.append(exc)
        evidence=self._close_live_journals()
        self.closed=True
        if errors or evidence['errors']:
            raise RuntimeError('live cleanup/journal failure: '+repr([*errors,*evidence['errors']]))
