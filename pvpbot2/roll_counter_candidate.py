"""UNDEPLOYED pure opponent prototype. No input, network, clock reads or sleeps.

act has the existing reactive slots/now/runtime interface. Every offered raw
action (including None) must pass prepare_execution with the actual submission
time. The caller alone submits its intent to the existing InputRuntime and
releases keys on release_required/error/pause/stop. This is not a learner mask.
"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math

from pvpbot2.frozen_opponents import FrozenOpponent, SPACING_V2_LIGHT_IDS
from pvpbot2.roll_primitive import FixedForwardRollPrimitive
from pvpbot2.trajectory import observed_animation_clock, reliable_animation_clock

VERSION='undeployed-f27-roll-counter-prototype-v2'
NONE=(0,0,0)
ROLL_IDS=frozenset((27110,27111,27112,27113))
HIT_IDS=frozenset((5000,5001,5002))
IDLE=10000000


@dataclass(frozen=True)
class Config:
    # Opponent preferences, not guaranteed hit/iframe predictions. Uncalibrated.
    response_lead_s: float=.20
    threat_distance: float=1.8
    roll_confirmation_timeout_s: float=1.0
    counter_window_s: float=.9
    max_age_s: float=.075


class RollCounterCandidate:
    def __init__(self, frames, config=None):
        if str(frames.version)!='1.17':raise ValueError('requires explicit 1.17 FrameData')
        self.frames=frames;self.config=config or Config()
        if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or v<=0
               for v in vars(self.config).values()):raise ValueError('positive finite preferences required')
        if self.config.max_age_s>.075:raise ValueError('prototype cannot extend observation freshness')
        self.geometry=FrozenOpponent('spacing_punish_v2',frames)
        self.primitive=FixedForwardRollPrimitive(hold_s=.100)
        self.initialized=False;self.stopped=False;self.reason='not_reset'
        self.events=deque(maxlen=128);self.offer=None
        self.release_required=False;self.release_serial=0;self.release_id=None
        self.release_confirmed_at=None;self.maintenance=None;self.maintenance_serial=0
        self.last_slot_ends=None

    def reset(self, seed, now, *, round_id=None):
        if self.initialized or self.stopped:raise RuntimeError('new controlled round requires a new candidate instance')
        if isinstance(seed,bool) or not isinstance(seed,int) or not math.isfinite(now):raise ValueError('seed/time')
        if round_id is not None and (not isinstance(round_id,str) or not round_id):raise ValueError('round_id')
        self.round_id=round_id
        self.initialized=True;self.seed=seed;self.last_now=None;self.previous=None
        self.phase='watch';self.threat=None;self.threat_counter=0;self.consumed=None
        self.roll_request_at=None;self.roll_confirmed_at=None;self.counter_deadline=None
        self.identities=None;self.maxima=None
        self.original_dead=(False,False);self.primitive.clear('new_round');self.reason='baseline_required'

    def _record(self, event, **data):self.events.append(dict(event=event,**data))

    def pause(self, reason):
        if not isinstance(reason,str) or not reason:raise ValueError('pause reason required')
        if self.stopped:return self._release_intent(NONE)
        self.phase='watch';self.threat=None;self.offer=None;self.previous=None
        self.roll_request_at=self.roll_confirmed_at=self.counter_deadline=None
        self.primitive.clear(reason);self.reason=reason
        if not self.release_required:
            self.release_serial+=1;self.release_id=self.release_serial
        self.release_required=True
        if self.stopped:self.phase='stopped'
        return dict(release_required=True,release_id=self.release_id,raw_action=NONE,reason=reason)

    def stop(self, reason):
        if self.stopped:return self._release_intent(NONE)
        result=self.pause(reason);self.stopped=True;self.phase='stopped'
        self.maintenance=None
        return result

    def _release_intent(self, raw):
        return dict(raw_action=tuple(raw),actual_action=NONE,submit_allowed=False,
                    release_required=self.release_required,
                    release_id=self.release_id if self.release_required else None,reason=self.reason)

    def acknowledge_release(self, release_id, *, released_at, runtime_snapshot, os_keys, os_keys_verified):
        """Caller-supplied evidence only; never reads or releases OS input itself."""
        if (not self.release_required or type(release_id) is not int or release_id!=self.release_id):
            raise ValueError('current release receipt required')
        if (type(released_at) not in (int,float) or not math.isfinite(released_at)
                or self.last_now is not None and released_at<self.last_now
                or self.release_confirmed_at is not None and released_at<self.release_confirmed_at
                or runtime_snapshot.get('held')!=[] or runtime_snapshot.get('pending')!={}
                or os_keys_verified is not True or not isinstance(os_keys,(tuple,list)) or len(os_keys)):
            raise ValueError('actual empty runtime/OS release evidence required')
        self.release_required=False;self.release_confirmed_at=released_at
        self._record('caller_release_acknowledged',release_id=release_id,released_at=released_at,
                     caller_supplied_evidence=True,OS_verified_by_candidate=False)

    def begin_maintenance(self, *, round_id, reason):
        if not self.initialized or self.stopped:raise RuntimeError('round is not resumable')
        if not self.round_id or round_id!=self.round_id:raise ValueError('explicit same round required')
        if self.identities is None:raise RuntimeError('initial observation required before maintenance')
        if self.maintenance is not None:return deepcopy(self.maintenance)
        release=self.pause(reason);self.maintenance_serial+=1
        self.maintenance=dict(token=self.maintenance_serial,round_id=round_id,
                              signed_out_after=self.last_now,**release)
        self._record('maintenance_signed_out',**self.maintenance)
        return deepcopy(self.maintenance)

    def resume_baseline(self, token, *, round_id, slots, now, runtime_snapshot, original_dead):
        """Observe-only fresh baseline after explicit owner maintenance; not an active-gap bypass."""
        if self.stopped:raise RuntimeError('STOP or original death cannot resume')
        if (self.maintenance is None or type(token) is not int or token!=self.maintenance['token'] or
                round_id!=self.round_id or round_id!=self.maintenance['round_id']):
            raise ValueError('same-round signed maintenance token required')
        if (self.release_required or self.release_confirmed_at is None or
                type(now) not in (int,float) or not math.isfinite(now) or now<self.release_confirmed_at
                or self.last_now is not None and now<=self.last_now
                or runtime_snapshot.get('held')!=[] or runtime_snapshot.get('pending')!={}
                or runtime_snapshot.get('fault_reason')):
            raise ValueError('fresh released maintenance baseline required')
        clocks,reliable=self._observe_pair(slots,now,original_dead)
        if any(self.original_dead):
            self.stop('original_life_death');raise RuntimeError('original death cannot resume')
        if not all(reliable) or self.geometry._geometry(slots,now) is None:
            raise ValueError('reliable current clock and geometry required for new baseline')
        self.phase='watch';self.threat=None;self.offer=None
        self.roll_request_at=self.roll_confirmed_at=self.counter_deadline=None
        self.primitive.clear('maintenance_new_baseline')
        self.last_now=now
        self.previous=dict(slots=deepcopy(slots),clocks=clocks,reliable=reliable,at=now)
        self.maintenance=None
        self._record('maintenance_baseline_observed',at=now,round_id=round_id,token=token,
                     previous_interval_not_interpolated=True)
        return self._offer(NONE,now,'maintenance_resume_baseline')

    def _offer(self, action, now, reason):
        self.reason=reason
        self.offer=dict(raw=tuple(action),observed_at=now,reason=reason,
                        threat_token=None if self.threat is None else self.threat['token'])
        return tuple(action)

    def _counter_facing_allows(self, cosine):
        return cosine >= .5

    def _can_cancel(self, slot, kind):
        aid=slot['animation_internal_id']
        if aid==IDLE:return True  # Explicit verified idle, not every unknown/no-Attack animation.
        if aid not in ROLL_IDS and aid not in SPACING_V2_LIGHT_IDS:return False
        d=self.frames.describe(aid,slot['animation_elapsed_seconds'])
        return bool(d.get('animation_known') and d.get('cancels_known') and any(
            c.get('kind')==kind and c.get('regular') is not None and c['regular'].get('active_now') is True
            for c in d.get('cancels',[])))

    def _observe_pair(self, slots, now, original_dead):
        if len(slots)!=2 or len(original_dead)!=2:
            self.stop('invalid_pair');raise ValueError('two current local actors required')
        if any(type(flag) is not bool for flag in original_dead):
            self.stop('unknown_lifecycle');raise ValueError('original-life flags must be explicit booleans')
        identities=tuple(s.get('local_id') for s in slots);maxima=tuple(s.get('max_hp') for s in slots)
        if (any(type(i) is not int or i<=0 for i in identities) or identities[0]==identities[1]
                or any(type(m) not in (int,float) or not math.isfinite(m) or m<=0 for m in maxima)
                or any(s.get('valid') is not True or type(s.get('sample_ended')) not in (int,float)
                       or not 0<=now-s['sample_ended']<=self.config.max_age_s
                       or type(s.get('hp')) not in (int,float) or not math.isfinite(s['hp'])
                       or not 0<=s['hp']<=s['max_hp'] for s in slots)):
            self.stop('invalid_or_stale_pair');raise ValueError('invalid/stale real slots')
        if self.identities is not None and (identities!=self.identities or maxima!=self.maxima):
            self.stop('pair_identity_or_maximum_changed');raise ValueError('same-round identity/max changed')
        if self.last_slot_ends is not None and any(s['sample_ended']<=stamp for s,stamp in zip(slots,self.last_slot_ends)):
            self.stop('reused_slot_sample');raise ValueError('old slots cannot be repeated as a new frame')
        self.identities,self.maxima=identities,maxima
        self.last_slot_ends=tuple(s['sample_ended'] for s in slots)
        clocks=[observed_animation_clock(s) for s in slots]
        reliable=[reliable_animation_clock(c,now,max_age_s=self.config.max_age_s) and c.get('speed')==1. for c in clocks]
        self.original_dead=tuple(old or bool(flag) or s.get('hp')==0 or s.get('animation_a')==60502
            or valid and c['internal_id']==60502 for old,flag,s,c,valid in
            zip(self.original_dead,original_dead,slots,clocks,reliable))
        return clocks,reliable

    def act(self, slots, now, runtime_snapshot, *, original_dead=(False,False)):
        if not self.initialized:raise RuntimeError('reset first')
        if self.stopped:return NONE
        if self.maintenance is not None:
            raise RuntimeError('signed maintenance requires explicit resume_baseline; owner keeps HP sampling')
        if self.offer is not None:
            self.stop('unconsumed_intent');raise RuntimeError('prepare_execution required once per actual frame')
        if (not math.isfinite(now) or self.last_now is not None and not 0<now-self.last_now<=.075):
            self.stop('observation_time_gap');raise ValueError('duplicate/old/gapped observation')
        self.last_now=now
        clocks,reliable=self._observe_pair(slots,now,original_dead)
        previous=self.previous
        self.previous=dict(slots=deepcopy(slots),clocks=clocks,reliable=reliable,at=now)
        if any(self.original_dead):self.stop('original_life_death');return NONE
        if runtime_snapshot.get('fault_reason'):
            self.stop('runtime_fault');return NONE
        if runtime_snapshot.get('enabled') is not True:
            self.pause('inputs_unavailable');return self._offer(NONE,now,self.reason)
        geometry=self.geometry._geometry(slots,now)
        if geometry is None or not all(reliable):
            self.pause('geometry_or_clock_unknown');return self._offer(NONE,now,self.reason)
        own,enemy,distance,cosine=geometry
        sp=own.get('stamina_raw');maximum=own.get('max_stamina')
        if (type(sp) not in (int,float) or type(maximum) not in (int,float) or
                not math.isfinite(sp) or not math.isfinite(maximum) or maximum<=0 or not 0<sp<=maximum):
            self.pause('SP_not_positive_valid');return self._offer(NONE,now,self.reason)
        if own['animation_internal_id'] in HIT_IDS:
            self.pause('own_hitstun');return self._offer(NONE,now,self.reason)
        if self.release_required:return self._offer(NONE,now,'await_actual_release_ack')
        new_enemy=False;new_own=False
        if previous is not None:
            for index in (0,1):
                if previous['reliable'][index]:
                    prior=previous['clocks'][index];current=clocks[index]
                    new=(current['internal_id']!=prior['internal_id'] or current['elapsed_s']<prior['elapsed_s']-.025)
                    if index==0:new_own=new
                    else:new_enemy=new
        if new_enemy:
            self.threat=None
            if clocks[1]['internal_id'] in SPACING_V2_LIGHT_IDS:
                self.threat_counter+=1
                self.threat=dict(token=self.threat_counter,animation_id=clocks[1]['internal_id'],
                    onset_interval=[previous['at'],now])
                self._record('observed_enemy_R1_instance',**self.threat)
        if self.threat and clocks[1]['internal_id']!=self.threat['animation_id']:self.threat=None
        if self.phase=='await_roll':
            if new_own and clocks[0]['internal_id'] in ROLL_IDS and now>self.roll_request_at:
                self.phase='counter_window';self.roll_confirmed_at=now
                self.counter_deadline=now+self.config.counter_window_s
                self._record('actual_new_roll_after_single_request',observed_at=now,
                    roll_id=clocks[0]['internal_id'],phase=clocks[0]['elapsed_s'],requested_at=self.roll_request_at,
                    native_queue_origin_verified=False,damage_avoidance_proven=False)
            elif now-self.roll_request_at>=self.config.roll_confirmation_timeout_s:
                self.phase='watch';self._record('roll_unconfirmed_timeout',at=now)
            return self._offer(NONE,now,'roll_confirmed' if self.phase=='counter_window' else 'await_actual_roll')
        blocked=any(k in runtime_snapshot.get('held',[]) or k in runtime_snapshot.get('pending',{})
                    for k in ('light','heavy','space'))
        if self.phase=='counter_window':
            if now>self.counter_deadline:
                self.phase='watch';return self._offer(NONE,now,'counter_opportunity_expired')
            if (not blocked and self._can_cancel(own,'RightAttack') and
                    self.geometry._observed_light_recovery(enemy) and distance<=1.65 and self._counter_facing_allows(cosine)):
                return self._offer((0,0,2),now,'current_roll_or_idle_cancel_and_enemy_recovery')
            return self._offer(NONE,now,'counter_wait_current_cancel_and_enemy_recovery')
        if self.phase=='counter_spent':
            self.phase='watch'  # One Light at most; no continuation macro.
        if self.threat is None or self.threat['token']==self.consumed:
            return self._offer(NONE,now,'watch_new_enemy_instance')
        desc=self.frames.describe(clocks[1]['internal_id'],0.)
        if (not desc.get('attacks_known') or not desc.get('attack_windows') or
                desc.get('bullet_spawn_windows') or desc.get('bullet_spawn_history')):
            return self._offer(NONE,now,'unknown_or_nonmelee_threat')
        future=[w['start_seconds']-clocks[1]['elapsed_s'] for w in desc['attack_windows']
                if w.get('start_seconds',-1)>clocks[1]['elapsed_s']]
        if (future and min(future)<=self.config.response_lead_s and distance<=self.config.threat_distance
                and not blocked and self._can_cancel(own,'Dodge')):
            return self._offer((0,0,1),now,'observed_R1_before_attack_window')
        return self._offer(NONE,now,'wait_current_phase_or_mechanical_availability')

    def prepare_execution(self, raw, *, submitted_at, runtime_snapshot):
        if self.stopped:
            return self._release_intent(raw)
        offer=self.offer
        if offer is None or tuple(raw)!=offer['raw']:
            self.stop('intent_identity_mismatch');raise ValueError('unoffered or changed raw action')
        self.offer=None
        if not math.isfinite(submitted_at) or not 0<=submitted_at-offer['observed_at']<=.075:
            self.stop('stale_intent');raise ValueError('stale/future submission')
        if runtime_snapshot.get('fault_reason'):
            self.stop('input_authority_lost')
        if self.release_required:
            intent=dict(self._release_intent(raw),submitted_at=submitted_at)
            self._record('release_execution_intent',**intent)
            return intent
        if runtime_snapshot.get('enabled') is not True or runtime_snapshot.get('fault_reason'):
            if tuple(raw)==NONE and offer['reason']=='maintenance_resume_baseline' and not runtime_snapshot.get('fault_reason'):
                return dict(raw_action=tuple(raw),actual_action=NONE,release_required=False,
                            submit_allowed=False,reason=offer['reason'])
            self.stop('input_authority_lost')
            return self._release_intent(raw)
        if raw[2] in (1,2) and any(k in runtime_snapshot.get('held',[]) or k in runtime_snapshot.get('pending',{})
                                  for k in ('light','heavy','space')):
            self.pause('mechanical_state_changed')
            return self._release_intent(raw)
        primitive=self.primitive.resolve(raw[0],raw[2],now=submitted_at)
        if raw[2]==1:
            self.consumed=offer['threat_token'];self.phase='await_roll';self.roll_request_at=submitted_at
        elif raw[2]==2:self.phase='counter_spent'
        intent=dict(raw_action=tuple(raw),actual_action=(primitive.direction,raw[1],primitive.tactic),
            submitted_at=submitted_at,primitive=primitive.as_dict(),reason=offer['reason'],
            release_required=False,opponent_only=True,learning_probability=None)
        self._record('execution_intent',**intent)
        return intent

    def private_metadata(self):
        return dict(version=VERSION,seed=getattr(self,'seed',None),preferences=vars(self.config),
            phase=getattr(self,'phase',None),reason=self.reason,stopped=self.stopped,
            round_id=getattr(self,'round_id',None),maintenance=deepcopy(self.maintenance),
            release_required=self.release_required,release_id=self.release_id,
            primitive=self.primitive.configuration(),events=list(self.events),
            live_verified=False,deployed=False,strong_opponent_verified=False,
            exclude_from_learner_inputs=True)


class RollCounterNoFacingCandidate(RollCounterCandidate):
    """One opponent preference only; geometry/lock validity remain mandatory."""
    def _counter_facing_allows(self, cosine):
        return True

    def private_metadata(self):
        result = super().private_metadata()
        result['version'] = 'roll-counter-no-facing-candidate-v1'
        result['counter_variant'] = dict(style='roll_counter_no_facing_v1',
            baseline_style='roll_counter_v1', only_change='counter_facing_threshold_removed',
            counter_facing_min=None, baseline_counter_facing_min=.5,
            valid_geometry_and_correct_lock_still_required=True)
        return result


class FiniteHorizonWrapper:
    """UNDEPLOYED type-specific horizon only. No schedules, threads or control owner.

    Caller feeds the first actual observation after activate to act, consumes
    EVERY raw through prepare_execution immediately before existing submission,
    and handles actual release/ack. Owner retains terminal and HP sampling.
    """
    def __init__(self, candidate, *, duration_s, tail_s=0.):
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in (duration_s,tail_s)):
            raise ValueError('finite horizon required')
        if duration_s<=0 or tail_s<0:raise ValueError('positive duration/nonnegative tail required')
        self.candidate=candidate;self.duration_s=duration_s;self.tail_s=tail_s
        self.activation_id=None;self.created_at=self.end=self.tail_end=None
        self.expired=False;self.first_observation_pending=True

    def activate(self, *, activation_id, now):
        if not isinstance(activation_id,str) or not activation_id or type(now) not in (int,float) or not math.isfinite(now):
            raise ValueError('explicit activation identity/time required')
        if self.candidate.stopped or self.expired:raise RuntimeError('stopped horizon cannot activate')
        if self.activation_id is not None:
            if activation_id==self.activation_id:return self.snapshot()
            raise RuntimeError('activation cannot replace current round')
        if not self.candidate.initialized or self.candidate.last_now is not None:
            raise RuntimeError('activate before the first candidate observation')
        end=now+self.duration_s;tail_end=end+self.tail_s
        if not math.isfinite(tail_end):raise ValueError('finite endpoint required')
        self.activation_id=activation_id;self.created_at=now;self.end=end;self.tail_end=tail_end
        return self.snapshot()

    def snapshot(self):
        return dict(activation_id=self.activation_id,created_at=self.created_at,end=self.end,tail_end=self.tail_end,
                    expired=self.expired,first_observation_pending=self.first_observation_pending,
                    deployed=False,owner_keeps_continuous_HP=True)

    def _time(self, now):
        if self.activation_id is None:raise RuntimeError('activate first')
        if type(now) not in (int,float) or not math.isfinite(now) or now<self.created_at:
            self.candidate.stop('invalid_horizon_time');raise ValueError('activation local time required')
        if now>=self.end and not self.expired:
            self.expired=True;self.candidate.stop('finite_horizon_complete')

    def act(self, slots, now, runtime_snapshot, *, original_dead=(False,False)):
        self._time(now)
        raw=self.candidate.act(slots,now,runtime_snapshot,original_dead=original_dead)
        if self.first_observation_pending:
            if raw!=NONE:raise AssertionError('activation first observation cannot request tactic')
            self.first_observation_pending=False
        return raw

    def prepare_execution(self, raw, *, submitted_at, runtime_snapshot):
        self._time(submitted_at)
        return self.candidate.prepare_execution(raw,submitted_at=submitted_at,runtime_snapshot=runtime_snapshot)
