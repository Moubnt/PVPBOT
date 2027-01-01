"""Single sampled Light preinput on the081 measured Guard reset path.

Owned by InputRuntime's existing state lock and scheduler; no threads or IO.
"""
from collections import deque
from copy import deepcopy
import math
from .input_runtime import DIRECTIONS

VERSION='sampled_light_preserves_guard_reset_v1'
OPTION_VERSION='sampled_light_finite_guard_reset_v2'
DIRECTIONAL_VERSION='sampled_light_directional_guard_reset_v3'
FINITE_VERSIONS=(OPTION_VERSION,DIRECTIONAL_VERSION)
BLOCK_PHASES={27032000:22/30,27032010:18/30,27032300:19/30,27032210:33/30}
SOURCE_ID=27032000
# Both bodies are observed during the same held W+Space Guard reset.
# 112 sequence3424 has the WALK body plus actual Guard before new Light1;
# the RUN-only receipt incorrectly cancelled that real chain.
GUARD_BODY_IDS=frozenset((10020110,10020210))
# Reuse the four walking bodies already verified by GUARD_WALK_RESET_SCOPE.
# Their direction is a lower-body state, not absence of the actual Guard layer.
OPTION_GUARD_BODY_IDS=GUARD_BODY_IDS | frozenset((10020111,10020112,10020113))
GUARD_LAYER_IDS=frozenset((10019000,10019001))
BLOCK_S=22/30
FIRE_PHASE_S=BLOCK_S-1/60
MAX_DELAY_S=.050
MAX_PROOF_AGE_S=.025
MAX_SOURCE_AGE_S=.075
INSTANCE_TOLERANCE_S=.025
RESULT_TIMEOUT_S=.250
KEYS=frozenset(('w','space','guard'))
RESET_KEYS={i:frozenset(keys)|{'space','guard'} for i,keys in enumerate(DIRECTIONS) if i}
DIRECTION_BY_KEYS={frozenset(keys):i for i,keys in enumerate(DIRECTIONS) if i}
RELEVANT=frozenset(('w','a','s','d','space','guard','heavy','skill','jump','crouch'))
FIELDS=frozenset(('version','actor_id','guard_request_id','sequence','sampled_at',
                  'source_animation_id','source_started_at'))


def finite(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)


def validate_source(source):
    directional=isinstance(source,dict) and source.get('version')==DIRECTIONAL_VERSION
    if (not isinstance(source,dict) or set(source)!=(FIELDS|{'direction'} if directional else FIELDS)
            or source['version'] not in (VERSION,*FINITE_VERSIONS)
            or directional and (type(source['direction']) is not int or source['direction'] not in RESET_KEYS)
            or type(source['actor_id']) is not int or source['actor_id']<=0
            or type(source['sequence']) is not int or source['sequence']<0
            or not isinstance(source['guard_request_id'],str) or not source['guard_request_id']
            or type(source['source_animation_id']) is not int
            or source['source_animation_id'] not in (BLOCK_PHASES if source['version'] in FINITE_VERSIONS else {SOURCE_ID})
            or not finite(source['sampled_at']) or not finite(source['source_started_at'])
            or not 0<=source['sampled_at']-source['source_started_at']<=1.4):
        raise ValueError('invalid sampled Light Guard-reset source')


def observation(row,now,control_available,*,finite_option=False,direction=1):
    from .tactic_confirmation import _clock
    unknown=dict(kind='unknown',reason='unreliable_guard_reset_observation')
    if (not isinstance(row,dict) or type(row.get('sequence')) is not int
            or not finite(row.get('read_ended')) or not finite(now)):
        return unknown
    base=dict(sequence=row['sequence'],sampled_at=row['read_ended'])
    slots=row.get('slots',());inp=row.get('input',{})
    if (not control_available or row.get('external_gap') or inp.get('enabled') is not True
            or not isinstance(slots,(list,tuple)) or len(slots)!=2
            or not 0<=now-row['read_ended']<=MAX_PROOF_AGE_S):
        return dict(base,kind='invalid',reason='control_gap_or_stale_source')
    for slot in slots:
        if (not isinstance(slot,dict) or slot.get('valid') is not True
                or not finite(slot.get('hp')) or slot['hp']<=0
                or slot.get('death_animation') is True or not finite(slot.get('sample_ended'))
                or not 0<=row['read_ended']-slot['sample_ended']<=MAX_PROOF_AGE_S):
            return dict(base,kind='invalid',reason='invalid_or_dead_actor')
    own=slots[0];base['actor_id']=own.get('local_id')
    held=inp.get('held');pending=inp.get('pending')
    if (not isinstance(held,(list,tuple)) or not isinstance(pending,dict)
            or any(k!='light'for k in pending)):
        return dict(base,kind='invalid',reason='observed_keys_changed')
    keys=set(held)&RELEVANT
    if type(direction) is not int or direction not in RESET_KEYS or (direction!=1 and not finite_option):
        return dict(base,kind='invalid',reason='observed_keys_changed')
    if direction!=1:
        base['direction']=direction
    expected=RESET_KEYS[direction]
    before_guard=keys==expected-{'guard'} and not pending
    if keys!=expected and not before_guard:
        return dict(base,kind='invalid',reason='observed_keys_changed')
    clock=_clock(own,row['read_ended']);errors=own.get('read_errors')
    if (clock is None or own.get('animation_speed')!=1. or not isinstance(errors,dict)
            or any(k in errors for k in ('animation_clock','animation_internal_id',
                    'animation_elapsed_seconds','animation_duration_seconds','animation_clock_companion','animation_speed'))):
        return dict(base,**unknown)
    base.update(clock=clock,started_at=clock['sample_ended']-clock['elapsed_s'])
    companion=own.get('animation_clock_companion')
    if clock['animation_id'] in BLOCK_PHASES and companion is None:
        # Keep the real originating attack even if the very next policy read
        # is already Guard. This is history, never dispatch permission.
        return dict(base,kind='light1_before_guard' if before_guard else 'light1')
    if before_guard:return dict(base,kind='invalid',reason='observed_keys_changed')
    # A body transition alone is not Guard: require its actual upper layer.
    if (clock['animation_id'] in (OPTION_GUARD_BODY_IDS if finite_option else GUARD_BODY_IDS) and isinstance(companion,dict)
            and companion.get('animation_id') in GUARD_LAYER_IDS
            and finite(companion.get('elapsed_seconds')) and finite(companion.get('duration_seconds'))
            and 0<=companion['elapsed_seconds']<companion['duration_seconds']):
        return dict(base,kind='guard',guard_clock=deepcopy(companion),observed_row=deepcopy(row))
    return dict(base,kind='invalid',reason='source_animation_changed')


def attack_history(row,now,control_available):
    """Observed attack origin before the Guard entry changes movement keys.

    Historical identity is not input permission. Dispatch still needs current
    the requested direction, Space, Guard, matching owner and a fresh observation.
    """
    from .tactic_confirmation import _clock
    if not control_available or row.get('external_gap') or not row.get('input',{}).get('enabled'):
        return None
    at=row.get('read_ended');own=(row.get('slots') or [{}])[0]
    if not finite(at) or not 0<=now-at<=MAX_PROOF_AGE_S:return None
    c=_clock(own,at);errors=own.get('read_errors')
    if (c is None or c['animation_id'] not in BLOCK_PHASES or own.get('animation_speed')!=1.
            or not finite(own.get('hp')) or own['hp']<=0 or own.get('death_animation')
            or not isinstance(errors,dict) or any(k.startswith('animation') for k in errors)
            or not 0<=at-c['sample_ended']<=MAX_PROOF_AGE_S):return None
    return dict(kind='historical_attack_only',actor_id=own.get('local_id'),clock=c,
        sequence=row['sequence'],sampled_at=at,started_at=c['sample_ended']-c['elapsed_s'])


class GuardResetExecution:
    def __init__(self,runtime):
        self.runtime=runtime;self.wait=None;self.latest=None;self.last_light=None
        self.allow_directional=False
        self.results=deque()

    def emit(self,event,**payload):
        record=dict(event=event,version=VERSION,monotonic=self.runtime.clock(),**deepcopy(payload))
        self.results.append(record)
        self.runtime._emit(event,version=VERSION,**payload)
        return record

    def cancel(self,reason,*,new_light=None):
        wait,self.wait=self.wait,None
        if wait is None:return None
        rt=self.runtime;rid=wait['request_id']
        #Clear our ownership before calling the shared cancellation hook.
        rt._cancel_key_schedule('light',rid,reason)
        if 'light'in rt.backend.held:rt._key('release','light',rid)
        return self.emit('guard_reset_light_cancelled',request_id=rid,status='cancelled',reason=reason,
            source=wait['source'],fired_at=wait['fired_at'],guard_receipt=wait['guard_receipt'],
            light_pressed=wait['fired_at'] is not None,guard_observed=wait['guard_receipt'] is not None,
            new_light=new_light,sampled_action_unchanged=True,
            does_not_claim_guard_or_light_animation=new_light is None,
            does_not_claim_guard_animation=wait['guard_receipt'] is None)

    def observe(self,row,control_available,*,consume_result=True):
        rt=self.runtime
        finite_option=self.wait is None or self.wait['source']['version'] in FINITE_VERSIONS
        direction=1
        if self.allow_directional is True and finite_option:
            # The first proof can predate Light submission. The observation
            # path may share a pending mouse dispatch and cannot take the
            # backend lock. Check physical keys again on the scheduler.
            if self.wait is None:
                inp=row.get('input') if isinstance(row,dict) else None
                held=inp.get('held') if isinstance(inp,dict) else None
                if isinstance(held,(list,tuple)):
                    direction=DIRECTION_BY_KEYS.get(frozenset(held)&set('wasd'),1)
            else:
                direction=self.wait['source'].get('direction',1)
        p=observation(row,rt.clock(),control_available,finite_option=finite_option,direction=direction)
        if not control_available:self.cancel('control_unavailable')
        # Execution-only proofs may be read between policy samples and retain
        # the last published policy sequence. Order by actual read time first.
        order=lambda proof:(proof.get('sampled_at',-math.inf),proof.get('sequence',-1))
        if self.latest and order(p)<=order(self.latest):
            return self.results.popleft() if consume_result and self.results else None
        self.latest=p
        history=attack_history(row,rt.clock(),control_available)
        if history is not None:
            self.last_light=deepcopy(p if p['kind'] in ('light1','light1_before_guard') else history)
        wait=self.wait
        if wait is not None:
            if (not rt._enabled or rt._halt.is_set() or not control_available
                    or wait['tactic_epoch']!=rt._tactic_epoch):self.cancel('control_or_epoch_changed')
            elif rt.clock()>=wait['deadline']:self.cancel('guard_reset_result_deadline')
            elif p['kind']=='invalid':self.cancel(p['reason'])
            elif p['kind']=='light1_before_guard':self.cancel('observed_keys_changed')
            elif p.get('actor_id')!=wait['source']['actor_id']:self.cancel('actor_changed')
            elif p['kind']=='unknown':
                #No new phase/receipt is inferred. The fire-time freshness
                #check rejects this proof if uncertainty spans dispatch.
                pass
            elif p['kind']=='guard':
                if wait['guard_receipt'] is None:
                    wait['guard_receipt']=deepcopy(p)
                    self.emit('guard_reset_guard_observed',request_id=wait['request_id'],status='guard_observed',
                        source=wait['source'],guard_receipt=p,light_not_inferred=True,
                        light_pressed=wait['fired_at'] is not None,guard_observed=True)
            elif abs(p['started_at']-wait['source']['source_started_at'])>INSTANCE_TOLERANCE_S:
                if (wait['fired_at'] is not None and p['clock']['animation_id']==SOURCE_ID
                        and p['started_at']>=wait['fired_at']-INSTANCE_TOLERANCE_S
                        and p['clock']['elapsed_s']<.2):
                    if wait.get('new_light') is None:
                        wait['new_light']=deepcopy(p)
                        rt._schedule(rt.clock(),'guard_reset_complete','light',wait['request_id'])
                else:self.cancel('new_Light1_without_observed_Guard' if wait['fired_at'] is not None
                                 else 'source_instance_changed_before_Light',
                                 new_light=deepcopy(p)if wait['fired_at'] is not None else None)
        return self.results.popleft() if consume_result and self.results else None

    def physical_valid(self,source):
        rt=self.runtime
        if source['version']==DIRECTIONAL_VERSION and self.allow_directional is not True:return False
        return (set(rt.backend.held)&RELEVANT==RESET_KEYS[source.get('direction',1)]
            and rt._held_tactics.get('guard')==source['guard_request_id']
            and not any(k!='light'for k in rt._pending))

    def proof_valid(self,source,*,require_fresh=True):
        p=self.latest
        if (p and p.get('kind')=='guard' and p['clock']['animation_id'] not in GUARD_BODY_IDS
                and source['version'] not in FINITE_VERSIONS):return False
        if (p is None or p.get('actor_id')!=source['actor_id'] or p['kind']not in ('light1','guard')
                or p.get('direction',1)!=source.get('direction',1)
                or p['sequence']<source['sequence']
                or self.runtime.clock()<p['sampled_at']
                or require_fresh and self.runtime.clock()-p['sampled_at']>MAX_PROOF_AGE_S):return False
        if p['kind']=='light1':return (p['clock']['animation_id']==source['source_animation_id']
            and abs(p['started_at']-source['source_started_at'])<=INSTANCE_TOLERANCE_S)
        previous=self.last_light
        return bool(previous and previous['actor_id']==source['actor_id']
            and previous['clock']['animation_id']==source['source_animation_id']
            and abs(previous['started_at']-source['source_started_at'])<=INSTANCE_TOLERANCE_S)

    def begin(self,request,tactic_epoch):
        rt=self.runtime;s=request.guard_reset_light_source
        phase=BLOCK_PHASES[s['source_animation_id']]-1/60
        observed_guard_only=s['version'] in FINITE_VERSIONS and s['source_animation_id']==27032300
        if observed_guard_only:phase=BLOCK_PHASES[s['source_animation_id']]
        target=s['source_started_at']+phase;now=rt.clock()
        reason=None
        if self.wait is not None or 'light'in rt._pending or 'light'in rt.backend.held:reason='another_Light_pending'
        elif not 0<=now-s['sampled_at']<=MAX_SOURCE_AGE_S:reason='sampled_source_stale'
        elif target-now>MAX_DELAY_S+1e-6:reason='selected_Light_more_than_50ms_early'
        elif not self.physical_valid(s) or not self.proof_valid(s):reason='source_or_physical_state_changed'
        if reason:
            self.emit('guard_reset_light_cancelled',request_id=request.request_id,status='cancelled',reason=reason,
                source=s,fired_at=None,guard_receipt=None,sampled_action_unchanged=True,
                light_pressed=False,guard_observed=False,
                does_not_claim_guard_or_light_animation=True)
            return
        self.wait=dict(request_id=request.request_id,source=deepcopy(s),tactic_epoch=tactic_epoch,
            fire_at=target,deadline=max(now,target)+RESULT_TIMEOUT_S,fired_at=None,
            dispatch_deadline=now+(.10 if observed_guard_only else MAX_DELAY_S),
            fire_phase_s=phase,observed_guard_only=observed_guard_only,
            guard_receipt=deepcopy(self.latest)if self.latest['kind']=='guard'else None)
        rt._pending['light']=request.request_id
        rt._schedule(max(now,target),'guard_reset_press','light',request.request_id)
        rt._schedule(self.wait['deadline'],'guard_reset_timeout','light',request.request_id)
        self.emit('guard_reset_light_scheduled',request_id=request.request_id,status='scheduled',source=s,
            target_fire_at=target,scheduled_at=now,delay_s=max(0.,target-now),
            guard_receipt=self.wait['guard_receipt'],light_pressed=False,
            guard_observed=self.wait['guard_receipt'] is not None,sampled_action_unchanged=True)

    def before_action(self,request):
        if self.wait is not None and (request.direction!=self.wait['source'].get('direction',1)
                or request.sprint==2 or request.tactic!=0):
            self.cancel('later_sample_changed_keys_or_tactic')

    def scheduled(self,operation,request_id):
        rt=self.runtime;wait=self.wait
        if wait is None or wait['request_id']!=request_id:return
        if operation=='guard_reset_timeout':self.cancel('guard_reset_result_deadline');return
        if wait['tactic_epoch']!=rt._tactic_epoch:self.cancel('tactic_epoch_changed');return
        if operation=='guard_reset_pulse_release':
            rt._key('release','light',request_id)
            return #Keep one pending owner until observed result or bounded cancellation.
        valid,reason=rt._lease_ok()
        if not valid:rt._fail_closed('control_lease_invalid:'+reason);return
        if operation=='guard_reset_complete':
            result=wait.get('new_light')
            if result is None:self.cancel('missing_actual_new_Light1');return
            #Actual receipt persists even if another observation arrives before
            #this scheduler turn; no guard inference from a Light identity.
            self.wait=None
            rt._cancel_key_schedule('light',request_id,'observed_guard_reset_complete')
            if 'light'in rt.backend.held:rt._key('release','light',request_id)
            if rt._held_tactics.get('guard')==wait['source']['guard_request_id']:
                rt._release_tactic('guard',request_id,reason='observed_new_reset_Light1')
            self.emit('guard_reset_light_completed',request_id=request_id,status='completed',source=wait['source'],
                fired_at=wait['fired_at'],guard_receipt=wait['guard_receipt'],new_light=result,
                light_pressed=True,guard_observed=wait['guard_receipt'] is not None,
                does_not_claim_guard_animation=wait['guard_receipt'] is None,
                guard_release_at=rt.clock(),held_after=sorted(rt.backend.held),sampled_action_unchanged=True)
            return
        if (not self.physical_valid(wait['source']) or not self.proof_valid(wait['source'],require_fresh=False)
                or rt.clock()>=wait['deadline']):self.cancel('latest_source_invalid_at_fire');return
        if rt.clock()>=wait['dispatch_deadline']:
            self.cancel('selected_Light_phase_not_reached_within_50ms');return
        if not self.proof_valid(wait['source']):
            # A 25ms proof may expire before the next 33ms policy sample.
            # Await a genuinely new read within the original bounded request;
            # never dispatch using that old proof or extrapolate its phase.
            rt._schedule(min(wait['dispatch_deadline'],rt.clock()+.001),
                         'guard_reset_press','light',request_id)
            return
        if (self.latest['kind']=='light1'
                and (wait['observed_guard_only'] or self.latest['clock']['elapsed_s']<wait['fire_phase_s'])):
            # 092: time-minus-phase is quantized within a render tick. It is
            # useful for waking the scheduler, but cannot prove the input
            # window opened. Await a real phase sample for this selected Light.
            if rt.clock()>=wait['dispatch_deadline']:
                self.cancel('selected_Light_phase_not_reached_within_50ms');return
            rt._schedule(min(wait['dispatch_deadline'],rt.clock()+.001),
                         'guard_reset_press','light',request_id)
            return
        rt._key('press','light',request_id);wait['fired_at']=rt.clock()
        rt._schedule(rt.clock()+rt.tap_s,'guard_reset_pulse_release','light',request_id)
        self.emit('guard_reset_light_fired',request_id=request_id,status='fired',source=wait['source'],
            fired_at=wait['fired_at'],target_fire_at=wait['fire_at'],
            late_s=max(0.,wait['fired_at']-wait['fire_at']),latest_proof=self.latest,
            light_pressed=True,guard_observed=wait['guard_receipt'] is not None,
            held_after=sorted(rt.backend.held),sampled_action_unchanged=True)
