"""Finite live integration checks. Every input owner has a watchdog and mutex."""
from pathlib import Path
import argparse
import json
import math
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.roll_light_probe import compact_p0_console


SPRINT_ROLL_RETAP_GAPS = (.010, .020)


def _normalize_sprint_roll_retap_gap(value, *, mode):
    """Accept only the two explicitly calibrated P0 comparison settings."""
    if value is None:
        return None
    if mode != "sprint_roll":
        raise ValueError("--retap-gap-s is only valid for sprint_roll")
    if not math.isfinite(value) or not any(abs(value - allowed) <= 1e-12
                                            for allowed in SPRINT_ROLL_RETAP_GAPS):
        raise ValueError("--retap-gap-s must be exactly .010 or .020")
    return next(allowed for allowed in SPRINT_ROLL_RETAP_GAPS
                if abs(value - allowed) <= 1e-12)


class OSKeyTrace:
    """Optional read-only OS snapshots; cadence is measured, never assumed."""

    def __init__(self, path, read_keys, *, period_s=.005):
        self.path=Path(path);self.read_keys=read_keys;self.period_s=period_s
        self._stop=threading.Event();self._ready=threading.Event();self._thread=None
        self.error=None;self.samples=0;self.changes=0;self.max_interval_s=0.
        self.max_read_duration_s=0.;self._last_started=None;self._last_keys=None

    def start(self):
        self._thread=threading.Thread(target=self._run,name='p0-os-key-trace',daemon=True)
        self._thread.start()
        if not self._ready.wait(2):
            self.stop()
            raise RuntimeError('os_key_trace_start_timeout')
        if self.error:raise RuntimeError('os_key_trace_start_failed: '+self.error)

    def _record(self, stream, kind):
        started=time.perf_counter();down=sorted(self.read_keys());ended=time.perf_counter()
        interval=None if self._last_started is None else started-self._last_started
        changed=self._last_keys is None or down!=self._last_keys
        row=dict(sequence=self.samples,kind=kind,monotonic=ended,read_started=started,
                 read_ended=ended,read_duration_s=ended-started,interval_s=interval,
                 target_period_s=self.period_s,os_down=down,changed=changed,
                 clock='local_perf_counter',semantics='sequential_GetAsyncKeyState_high_bits')
        stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        self.samples+=1;self.changes+=int(changed)
        self.max_interval_s=max(self.max_interval_s,interval or 0.)
        self.max_read_duration_s=max(self.max_read_duration_s,ended-started)
        self._last_started=started;self._last_keys=down
        return ended

    def _run(self):
        try:
            with self.path.open('w',encoding='utf-8',buffering=1) as stream:
                try:
                    self._record(stream,'initial');self._ready.set()
                    deadline=time.perf_counter()+self.period_s
                    while not self._stop.is_set():
                        # CPython's Windows sleep uses a high-resolution timer;
                        # Event.wait can round a 5ms wait to a scheduler tick.
                        remaining=deadline-time.perf_counter()
                        if remaining>0:time.sleep(remaining)
                        if self._stop.is_set():break
                        ended=self._record(stream,'sample')
                        deadline+=self.period_s
                        # Do not fabricate catch-up observations after a stall.
                        if deadline<=ended:deadline=ended+self.period_s
                finally:
                    self._record(stream,'final')
        except BaseException as exc:self.error=repr(exc)
        finally:self._ready.set()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():raise RuntimeError('os_key_trace_thread_failed_to_stop')

    def snapshot(self):
        return dict(path=str(self.path),target_period_s=self.period_s,samples=self.samples,
                    changes=self.changes,max_interval_s=self.max_interval_s,
                    max_read_duration_s=self.max_read_duration_s,error=self.error,
                    thread_alive=self._thread is not None and self._thread.is_alive())


def probe_baseline_reasons(row, *, focus_completed_at, now):
    """Read-only acceptance check using the actual LiveSampler clock fields.

    Top-level ``monotonic`` is captured before either slot read; there is no
    top-level ``read_started``. A row read during focus may only be published
    after the input snapshot lock is released, so publication is insufficient.
    """
    reasons=[]
    slots=row.get('slots',[])
    starts=[row.get('monotonic'),*[slot.get('read_started') for slot in slots]]
    if len(slots)!=2 or not all(slot.get('valid') for slot in slots):
        reasons.append('invalid_pair')
    if not all(isinstance(at,(int,float)) and math.isfinite(at)
               and at>=focus_completed_at for at in starts):
        reasons.append('read_started_before_focus_completed_or_unknown')
    ended=row.get('read_ended')
    if not isinstance(ended,(int,float)) or not math.isfinite(ended) or not 0<=now-ended<=.1:
        reasons.append('stale_or_invalid_observation_time')
    if row.get('external_gap') is not False:
        reasons.append('external_observation_gap_or_unknown')
    return reasons


class RollBufferProbe:
    """Pure two-request diagnostic; observed animation is the outcome.

    The fixed forward primitive owns W for .100s after each request, with
    release on the next control observation. No mask/TAE rule is installed.
    An additional observed roll is evidence of execution, not by itself proof
    of the game's hidden input-buffer mechanism or unique causal ownership.
    """
    VERSION='p0-roll-buffer-v1'
    HOLD_S=.100

    def __init__(self, baseline, *, now, second_phase_s):
        if not isinstance(second_phase_s,(int,float)) or not math.isfinite(second_phase_s) or not 0<=second_phase_s<=1.5:
            raise ValueError('second roll phase must be finite in [0, 1.5] seconds')
        self._valid_pair(baseline)
        own=baseline['slots'][0]
        sp,maximum=own.get('stamina_raw'),own.get('max_stamina')
        if (self._clock(own) is None or own.get('animation_internal_id')!=10000000
                or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (sp,maximum))
                or not 0<sp<=maximum):
            raise RuntimeError('roll_buffer_baseline_requires_observed_idle_and_valid_positive_raw_SP')
        self.started_at=self.last_now=now
        self.phase_target=second_phase_s
        self.initial=self._observation(baseline)
        self.final=self.initial
        self._last_sequence=baseline['sequence'];self._last_end=baseline['read_ended']
        self._previous_clock=self._clock(own);self._previous_clock_at=baseline['read_ended']
        self._clock_hole=False;self.first_clock_continuous=True;self.first_exited=False
        self.requests=[];self.roll_instances=[];self.events=[];self.clock_unknown_observations=[]
        self.hold_deadline=None;self.hold_request=None

    @staticmethod
    def _valid_pair(row):
        slots=row.get('slots',[])
        if (len(slots)!=2 or any(not s.get('valid') or s.get('hp',0)<=0
                or 60502 in (s.get('animation_a'),s.get('animation_b'),
                    s.get('animation_internal_id') if s.get('animation_clock_observed') else None) for s in slots)):
            raise RuntimeError('roll_buffer_pair_invalid_or_death')

    @staticmethod
    def _clock(slot):
        identity,phase=slot.get('animation_internal_id'),slot.get('animation_elapsed_seconds')
        if (slot.get('animation_clock_observed') is not True or type(identity) is not int
                or not isinstance(phase,(int,float)) or not math.isfinite(phase) or phase<0):
            return None
        return identity,float(phase)

    @staticmethod
    def _observation(row):
        slot=row['slots'][0]
        return dict(sequence=row['sequence'],read_ended=row['read_ended'],
            internal_id=slot.get('animation_internal_id'),phase_s=slot.get('animation_elapsed_seconds'),
            clock_observed=slot.get('animation_clock_observed'),animation_a=slot.get('animation_a'),
            animation_b=slot.get('animation_b'),stamina_raw=slot.get('stamina_raw'),
            max_stamina=slot.get('max_stamina'),hp=slot.get('hp'),
            position={axis:slot.get('position_'+axis) for axis in ('x','y','z')})

    def observe(self,row,*,now):
        self._valid_pair(row)
        if (not math.isfinite(now) or now<=self.last_now
                or row['sequence']!=self._last_sequence+1
                or not 0<row['read_ended']-self._last_end<=.075
                or not 0<=now-row['read_ended']<=.1 or row.get('external_gap') is not False):
            raise RuntimeError('roll_buffer_observation_discontinuity')
        self.last_now=now;self._last_sequence=row['sequence'];self._last_end=row['read_ended']
        observed=self._observation(row);self.final=observed
        clock=self._clock(row['slots'][0]);previous=self._previous_clock
        if clock is None:
            self._clock_hole=True
            self.clock_unknown_observations.append(observed)
            if self.roll_instances:self.first_clock_continuous=False
        else:
            onset=(clock[0]==27110 and previous is not None
                and (previous[0]!=27110 or (not self._clock_hole and previous[1]-clock[1]>.025)))
            if onset:
                if not self.requests:
                    raise RuntimeError('roll_buffer_unexpected_roll_before_first_request')
                kind='animation_entry' if previous[0]!=27110 else 'same_id_phase_restart'
                instance=dict(index=len(self.roll_instances)+1,kind=kind,**observed,
                    onset_interval_start=self._previous_clock_at,onset_interval_end=row['read_ended'],
                    intervening_clock_unknown=self._clock_hole)
                self.roll_instances.append(instance)
                self.events.append(dict(event='roll_buffer_observed_new_roll',**instance))
            if self.roll_instances and clock[0]!=27110:self.first_exited=True
            self._previous_clock=clock;self._previous_clock_at=row['read_ended'];self._clock_hole=False
        request_index=None
        if not self.requests and now-self.started_at>=.2:
            if clock is None or clock[0]!=10000000:
                raise RuntimeError('roll_buffer_first_request_requires_observed_idle')
            request_index=1
        elif (len(self.requests)==1 and len(self.roll_instances)==1 and not self.first_exited
                and self.first_clock_continuous and clock is not None and clock[0]==27110
                and clock[1]>=self.phase_target):
            request_index=2
        if request_index is not None:
            previous_deadline=self.hold_deadline
            self.hold_deadline=now+self.HOLD_S;self.hold_request=request_index
            request=dict(index=request_index,request_id=f'p0-roll-buffer-{request_index}',
                decision_at=now,target_phase_s=None if request_index==1 else self.phase_target,
                observed=observed,observation_age_s=now-row['read_ended'],
                hold_deadline=self.hold_deadline,previous_hold_deadline=previous_deadline,
                direction_hold_overlaps_prior=previous_deadline is not None and now<previous_deadline,
                action=[1,0,1],submit_started_at=None,submit_returned_at=None)
            self.requests.append(request)
            self.events.append(dict(event='roll_buffer_request_decision',**request))
            return request['request_id'],1,1
        if self.hold_deadline is not None and now>=self.hold_deadline:
            self.events.append(dict(event='roll_buffer_direction_release_decision',at=now,
                request_index=self.hold_request,deadline=self.hold_deadline,sequence=row['sequence']))
            self.hold_deadline=None;self.hold_request=None
        return f'p0-roll-buffer-none-{row["sequence"]}',int(self.hold_deadline is not None),0

    def submitted(self,request_id,*,started_at,returned_at):
        for request in self.requests:
            if request['request_id']==request_id:
                if request['submit_started_at'] is not None:raise RuntimeError('duplicate roll submission')
                request.update(submit_started_at=started_at,submit_returned_at=returned_at)
                # Ownership deadline follows the actual submit call, not an
                # earlier observation timestamp; runtime/OS edges remain truth.
                self.hold_deadline=started_at+self.HOLD_S
                request['hold_deadline']=self.hold_deadline
                self.events.append(dict(event='roll_buffer_request_submitted',**request))
                return

    def summary(self):
        second=self.requests[1] if len(self.requests)==2 else None
        later=[r for r in self.roll_instances[1:] if second is not None
               and second['submit_started_at'] is not None and r['read_ended']>second['submit_started_at']]
        tested=bool(self.roll_instances and second is not None and second['submit_started_at'] is not None)
        return dict(version=self.VERSION,diagnostic_only=True,optimizer_steps=0,
            actuator=dict(fixed_forward_direction_hold_s=self.HOLD_S,
                release_semantics='first subsequent control row at or after deadline',
                space_tap_source='unchanged InputRuntime tap_s',changes_training_mask=False),
            second_roll_phase_s=self.phase_target,initial=self.initial,final=self.final,
            requests=self.requests,roll_instances=self.roll_instances,
            clock_unknown_observations=self.clock_unknown_observations,
            first_roll_confirmed=bool(self.roll_instances),second_request_submitted=tested,
            phase_trial_valid=tested,first_clock_continuous=self.first_clock_continuous,
            first_roll_exited_before_late_request=self.first_exited and second is None,
            additional_roll_after_second_request_observed=bool(later),
            outcome=('additional_roll_observed' if later else 'no_additional_roll_observed_in_window' if tested
                     else 'second_request_not_tested'),
            claim_limit='Observed execution only; no hidden-buffer or unique-causality claim. No observed roll is not proof input cannot buffer.',
            events=self.events)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['release','watchdog','lease','lock','reset','pulse','menu','roll_buffer','roll_light','light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell'])
    p.add_argument('--output',required=True)
    p.add_argument('--seconds',type=float,default=None)
    p.add_argument('--tactic',type=int,default=2)
    p.add_argument('--script-key',choices=['guard','heavy','jump','two_hand_left','two_hand_right'],default=None,
                   help='pulse only: one bounded key pulse through the existing script scheduler; two_hand_right is physical E+RMB')
    p.add_argument('--script-duration-s',type=float,default=.03)
    p.add_argument('--direction',type=int,default=0)
    p.add_argument('--direction-hold-s',type=float,default=None)
    p.add_argument('--second-roll-phase-s',type=float,default=.30,
                   help='roll_buffer only: one second roll at the first observed phase >= target, in the original roll')
    p.add_argument('--light-roll-phase-s',type=float,default=None,
                   help='roll_light only, required: submit one Light in the first reliable forward roll at phase >= target')
    p.add_argument('--roll-light-phase-s',type=float,default=None,
                   help='light_roll only, required: one Roll at this observed phase of the initial 27032000 Light')
    p.add_argument('--followup-light-delay-s',type=float,default=None,
                   help='light_roll only: optional one Light after Roll submit; actual executor/OS delay is recorded')
    p.add_argument('--retap-gap-s',type=float,default=None,
                   help='sprint_roll only: explicit Space release-to-repress gap, exactly .010 or .020 s')
    p.add_argument('--reverse-roll',action='store_true',help='P0 sprint_roll only: W run then S Roll')
    p.add_argument('--sprint-stop-backroll',action='store_true',help='P0 only: six actual 10022200 source -> S Roll trials')
    p.add_argument('--capture',action='store_true')
    p.add_argument('--os-key-trace',action='store_true',
                   help='Read OS key states in a separate thread, targeting 5ms; save actual timings')
    args=p.parse_args()
    if args.sprint_stop_backroll:
        if (args.mode!='sprint_roll' or args.reverse_roll or args.retap_gap_s!=.010 or args.seconds!=40):
            p.error('--sprint-stop-backroll requires sprint_roll, seconds40, retap .010, no reverse-roll')
        if (ROOT/'runs/STOP').exists() or (ROOT/args.output/'STOP').exists():
            p.error('STOP exists; sprint-stop-backroll forbidden')
    if args.reverse_roll and args.mode!='sprint_roll':
        p.error('--reverse-roll requires sprint_roll')
    try:
        args.retap_gap_s=_normalize_sprint_roll_retap_gap(args.retap_gap_s,mode=args.mode)
    except ValueError as exc:
        p.error(str(exc))
    if args.script_key is not None and (args.mode!='pulse' or args.tactic!=0 or args.direction!=0
            or args.seconds is None or not math.isfinite(args.seconds) or not 2<=args.seconds<=10):
        p.error('--script-key requires pulse, --tactic 0 --direction 0, explicit seconds [2,10]')
    if (not math.isfinite(args.script_duration_s) or not .005<=args.script_duration_s<=2
            or args.script_key!='heavy' and args.script_duration_s!=.03):
        p.error('only a heavy script pulse may override .03s; duration must be in [.005,2]')
    if args.seconds is None:args.seconds=20 if args.mode=='hold_dwell' else 35 if args.mode in ('sprint_light','sprint_roll') else 6 if args.mode in ('roll_light','light_roll') else 3 if args.mode=='roll_buffer' else 5
    if args.mode in ('sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell'):
        if not math.isfinite(args.seconds) or not 15<=args.seconds<=(120 if args.mode=='sprint_turn' else 40) or args.direction_hold_s is not None:
            p.error('sprint_light/sprint_roll requires --seconds in [15,40] and no direction-hold override')
        args.os_key_trace=True
    if args.mode=='roll_buffer' and (not math.isfinite(args.seconds) or not 3<=args.seconds<=10
            or not math.isfinite(args.second_roll_phase_s) or not 0<=args.second_roll_phase_s<=1.5):
        p.error('roll_buffer requires --seconds in [3,10] and --second-roll-phase-s in [0,1.5]')
    if args.mode=='roll_light':
        if (not math.isfinite(args.seconds) or not 3<=args.seconds<=10
                or args.light_roll_phase_s is None or not math.isfinite(args.light_roll_phase_s)
                or not 0<=args.light_roll_phase_s<=1.5
                or args.direction_hold_s is not None and args.direction_hold_s!=.100):
            p.error('roll_light requires --seconds in [3,10], explicit --light-roll-phase-s in [0,1.5], and fixed 0.100s direction hold')
        args.os_key_trace=True
    elif args.light_roll_phase_s is not None:
        p.error('--light-roll-phase-s is only valid for roll_light')
    if args.mode=='light_roll':
        if (not math.isfinite(args.seconds) or not 3<=args.seconds<=10
                or args.roll_light_phase_s is None or not math.isfinite(args.roll_light_phase_s)
                or not 0<=args.roll_light_phase_s<=1.5
                or args.direction_hold_s is not None and args.direction_hold_s!=.100
                or args.followup_light_delay_s is not None and
                   (not math.isfinite(args.followup_light_delay_s) or not .05<=args.followup_light_delay_s<=.5)):
            p.error('light_roll requires --seconds in [3,10], explicit --roll-light-phase-s in [0,1.5], fixed .100s direction hold, optional --followup-light-delay-s in [.05,.5]')
        args.os_key_trace=True
    elif args.roll_light_phase_s is not None or args.followup_light_delay_s is not None:
        p.error('--roll-light-phase-s/--followup-light-delay-s require light_roll')
    if args.mode=='hold_dwell':
        if (ROOT/'runs/STOP').exists() or (ROOT/args.output/'STOP').exists():
            p.error('STOP exists; hold_dwell probe forbidden')
        if not 15<=args.seconds<=20 or args.tactic!=0 or args.direction!=1:
            p.error('hold_dwell requires seconds [15,20], --tactic 0 --direction 1')
        from pvpbot2.hold_dwell_probe import HoldDwellProbe
        HoldDwellProbe.preflight()  # Installed cadence required before any device construction.
    from pvpbot2.input_runtime import InputRuntime,LegacyInputBackend,ActionRequest,ScriptKeyRequest
    from pvpbot2.live_io import LiveSampler,GameRecorder
    from pvpbot.control.control_lease import ControlLease,ControlLeaseReadGuard
    from pvpbot.control.hard_rules import HardRuleController
    from pvpbot.memory.elden_ring import EldenRingMemoryReader
    from pvpbot.input.action_executor import focus_game_window
    import win32api
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    result=dict(mode=args.mode,input_events=[],started_wall=time.time(),complete=False)
    reader=EldenRingMemoryReader(trusted_initial_full_slots=())
    maintenance=HardRuleController(reader,focus_callback=lambda **options:
        runtime.maintenance_call(lambda:focus_game_window(**options)))
    from pvpbot2.maintenance_input import MaintenanceInputAudit
    maintenance_audit=MaintenanceInputAudit(maintenance.input)
    lease=ControlLease.from_environment()
    lease_guard=None if lease is None else ControlLeaseReadGuard(lease)
    if args.mode=='lease' and lease is None:raise RuntimeError('lease test requires node-provided lease')
    runtime_kwargs=dict(heartbeat_timeout_s=.3,
                        lease_status=None if lease_guard is None else lease_guard.status,
                        emergency_release=maintenance.input.disable_inputs)
    # Omitted P0 arguments preserve InputRuntime's default exactly.  This
    # explicit override exists only for the bounded sprint-to-Roll A/B test.
    if args.retap_gap_s is not None:
        runtime_kwargs['retap_gap_s']=args.retap_gap_s
    runtime=InputRuntime(LegacyInputBackend.from_toml(ROOT/'configs/actions/base_actions.toml'),
                         **runtime_kwargs)
    if args.mode=='sprint_roll':
        result['sprint_roll_retap_gap']=dict(requested_s=args.retap_gap_s,
            effective_s=runtime.retap_gap_s,requested_explicitly=args.retap_gap_s is not None,
            allowed_s=list(SPRINT_ROLL_RETAP_GAPS),
            evidence='InputRuntime configuration; physical Space edges remain in input_events.jsonl and os_keys.jsonl')
    sampler=LiveSampler(out,input_snapshot=runtime.snapshot)
    video=GameRecorder(out,sampler) if args.capture else None
    owned=False;maintenance_thread=None;maintenance_result={};error=None;roll_probe=None
    keys={'w':0x57,'a':0x41,'s':0x53,'d':0x44,'space':0x20,'light':1,'guard':2,'heavy':0x25,
          'skill':0x27,'e':0x45,'q':0x51,'f':0x46,'shift':0x10,'r':0x52,'1':0x31,'2':0x32,'3':0x33,'4':0x34}
    def os_keys():return [name for name,vk in keys.items() if win32api.GetAsyncKeyState(vk)&0x8000]
    os_trace=OSKeyTrace(out/'os_keys.jsonl',os_keys) if args.os_key_trace else None
    try:
        row=sampler.start()
        if not all(c['valid'] for c in row['slots']):raise RuntimeError('both game characters must be observable')
        if video:video.start()
        row=sampler.wait_next(-1)
        if os_trace:os_trace.start()
        runtime.start();owned=True
        runtime.pause_policy('p0_initial_focus')
        runtime.maintenance_call(lambda:focus_game_window(move_cursor=True,settle_s=.05))
        focus_completed_at=time.perf_counter()
        result['focus_completed_at']=focus_completed_at
        runtime.heartbeat()
        result['initial_os_down']=os_keys()
        # The bounded focus call can interrupt sampling before any probe has
        # begun. Establish a fresh baseline while inputs are still paused.
        ready_deadline=time.perf_counter()+.35
        result['startup_observations']=[]
        while True:
            remaining=ready_deadline-time.perf_counter()
            if remaining<=0:raise RuntimeError('probe_baseline_not_fresh')
            row=sampler.wait_next(row['sequence'],timeout=remaining);runtime.heartbeat()
            checked_at=time.perf_counter()
            reasons=probe_baseline_reasons(row,focus_completed_at=focus_completed_at,now=checked_at)
            result['startup_observations'].append(dict(sequence=row['sequence'],
                read_started=row['monotonic'],read_ended=row['read_ended'],checked_at=checked_at,
                external_gap=row['external_gap'],accepted=not reasons,reasons=reasons,
                trainable=False,mode='startup_before_probe'))
            if not reasons:
                break
            if time.perf_counter()>ready_deadline:raise RuntimeError('probe_baseline_not_fresh')
        result['probe_baseline_sequence']=row['sequence']
        start=time.perf_counter();fired=False
        if args.mode in ('pulse','roll_buffer','roll_light','light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell'):sampler.mode='combat_probe'
        if args.mode=='roll_buffer':
            roll_probe=RollBufferProbe(row,now=start,second_phase_s=args.second_roll_phase_s)
            result['probe_baseline']=roll_probe.initial
        elif args.mode=='roll_light':
            from pvpbot2.roll_light_probe import RollLightProbe
            roll_probe=RollLightProbe(row,now=start,light_phase_s=args.light_roll_phase_s)
            result.update(probe_baseline=roll_probe.initial,diagnostic_only=True,optimizer_steps=0,
                          probe_seconds=args.seconds,os_key_trace_required=True)
        elif args.mode=='light_roll':
            from pvpbot2.light_roll_probe import LightRollProbe
            roll_probe=LightRollProbe(row,now=start,roll_phase_s=args.roll_light_phase_s,
                                     followup_light_delay_s=args.followup_light_delay_s)
            result.update(probe_baseline=roll_probe.initial,diagnostic_only=True,optimizer_steps=0,
                          probe_seconds=args.seconds,os_key_trace_required=True)
        elif args.mode in ('sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell'):
            if args.mode=='sprint_neutral_roll':
                from pvpbot2.sprint_neutral_roll_probe import SprintNeutralRollProbe
                roll_probe=SprintNeutralRollProbe(row,now=start)
                from pvpbot2.roll_primitive import FixedForwardRollPrimitive
                from pvpbot2.sprint_turn_guard import SprintTurnGuard
                neutral_primitive=FixedForwardRollPrimitive()
                neutral_guard=SprintTurnGuard(enabled=True)
                result['primitive_decisions']=[]
            elif args.mode=='sprint_turn':
                from pvpbot2.sprint_turn_probe import SprintTurnProbe
                roll_probe=SprintTurnProbe(row,now=start)
            elif args.mode=='hold_dwell':
                from pvpbot2.hold_dwell_probe import HoldDwellProbe
                roll_probe=HoldDwellProbe(row,now=start)
            elif args.mode=='sprint_light':
                from pvpbot2.sprint_light_probe import SprintLightProbe
                roll_probe=SprintLightProbe(row,now=start)
            elif args.sprint_stop_backroll:
                from pvpbot2.sprint_stop_backroll_probe import SprintStopBackrollProbe
                roll_probe=SprintStopBackrollProbe(row,now=start)
            else:
                from pvpbot2.sprint_roll_probe import SprintRollProbe, RetapGapSprintRollProbe, ReverseSprintRollProbe
                # The original fixed-forward P0 remains 27110-only.  The
                # Roll-family contract is enabled only by an explicit A/B
                # retap-gap setting and records the actual observed ID.
                roll_probe=(ReverseSprintRollProbe(row,now=start) if args.reverse_roll else RetapGapSprintRollProbe(row,now=start)
                            if args.retap_gap_s is not None else SprintRollProbe(row,now=start))
            result.update(probe_baseline=roll_probe.initial,diagnostic_only=True,optimizer_steps=0,
                          probe_seconds=args.seconds,os_key_trace_required=True)
        if args.mode in ('lock','reset','menu'):
            runtime.maintenance_call(maintenance.input.enable_inputs)
            def maintain():
                try:
                    if args.mode=='menu':
                        from pynput import keyboard
                        maintenance.input.tap_key(keyboard.Key.esc)
                        time.sleep(1.5)
                        maintenance.input.tap_key(keyboard.Key.esc)
                        maintenance_result.update(success=True)
                    elif args.mode=='lock':
                        r=maintenance.acquire_correct_lock(attempts=12,settle_s=.1,skip_forward_attempt=True,
                                                          lock_stable_s=.15)
                        maintenance_result.update(success=r.success,attempts=r.attempts,attempt_log=r.attempt_log)
                    else:
                        steps=maintenance.use_reset_items(post_item_s=0.0)
                        maintenance_result.update(success=True,steps=steps)
                except BaseException as exc:maintenance_result.update(success=False,error=repr(exc))
                finally:maintenance.input.disable_inputs()
            maintenance_thread=threading.Thread(target=maintain,daemon=True);maintenance_thread.start()
        else:runtime.resume_policy()
        with (out/'input_events.jsonl').open('w',encoding='utf-8',buffering=1) as events:
            while time.perf_counter()-start<args.seconds:
                row=sampler.wait_next(row['sequence']);now=time.perf_counter();elapsed=now-start
                if os_trace and os_trace.error:raise RuntimeError('os_key_trace_failed: '+os_trace.error)
                if now-row['read_ended']>.1:raise RuntimeError('stale_observation')
                if (out/'STOP').exists() or (ROOT/'runs/STOP').exists() or win32api.GetAsyncKeyState(0x79)&0x8000:
                    raise RuntimeError('stop_file_or_F10')
                if row['external_gap'] or not all(c['valid'] for c in row['slots']):
                    raise RuntimeError('observation_external_interruption')
                if args.mode!='watchdog' or elapsed<.6:runtime.heartbeat()
                if roll_probe is not None:
                    if args.mode in ('sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell'):
                        observed=roll_probe.observe(row,now=time.perf_counter())
                        if args.mode=='hold_dwell' and observed is None:
                            stop_started=time.perf_counter()
                            runtime.request_stop('hold_dwell_probe_intentional_stop')
                            roll_probe.record_stop_result(started_at=stop_started,returned_at=time.perf_counter(),
                                runtime=runtime.snapshot(),os_keys=os_keys())
                            result['intentional_stop_case']=roll_probe.stop_proof
                            break
                        request_id,direction,sprint,tactic=observed
                    else:
                        request_id,direction,tactic=roll_probe.observe(row,now=time.perf_counter());sprint=0
                    submit_began=time.perf_counter()
                    if args.mode in ('roll_light','light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell') and not 0<=submit_began-row['read_ended']<=.075:
                        raise RuntimeError(args.mode+'_stale_observation_before_submit')
                    if args.mode=='sprint_neutral_roll':
                        neutral_guard.observe(str(row['sequence']),row['read_ended'],row['input'],control_available=True)
                        mapping=neutral_primitive.resolve(direction,tactic,now=submit_began,
                            neutral_roll_direction=neutral_guard.neutral_roll_direction())
                        result['primitive_decisions'].append(dict(source_sequence=row['sequence'],
                            guard=neutral_guard.proof(),decision=mapping.as_dict()))
                        direction=mapping.direction
                    runtime.submit(ActionRequest(request_id,direction=direction,sprint=sprint,tactic=tactic,
                                                 policy_version=roll_probe.VERSION))
                    roll_probe.submitted(request_id,started_at=submit_began,returned_at=time.perf_counter())
                if not fired and elapsed>=.2 and args.mode in ('watchdog','lease','pulse'):
                    if args.mode=='pulse' and args.script_key is not None:
                        if not 0<=now-row['read_ended']<=.075:raise RuntimeError('script_pulse_stale_observation')
                        runtime.submit_script_key(ScriptKeyRequest('p0-script-pulse',key=args.script_key,lead_s=.03)
                            if args.script_key in ('two_hand_left','two_hand_right') else
                            ScriptKeyRequest('p0-script-pulse',key=args.script_key,duration_s=args.script_duration_s))
                        result['script_key']=args.script_key
                    else:
                        if args.mode=='pulse':request=ActionRequest('p0-pulse',direction=args.direction,tactic=args.tactic,policy_version='p0')
                        else:request=ActionRequest('p0-held-key',direction=1,policy_version='p0')
                        runtime.submit(request)
                    fired=True;result['request_at']=now
                if (args.mode=='pulse' and fired and args.direction_hold_s is not None
                        and now-result['request_at']>=args.direction_hold_s and 'direction_release_at' not in result):
                    runtime.submit(ActionRequest('p0-direction-release',direction=0,tactic=0,policy_version='p0'))
                    result['direction_release_at']=now
                if fired and elapsed>=.4 and 'observed_os_down' not in result:result['observed_os_down']=os_keys()
                runtime_events=runtime.drain_audit()
                if args.mode in ('light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell'):roll_probe.record_input_events(runtime_events)
                for e in runtime_events:events.write(json.dumps(e,ensure_ascii=False)+'\n');result['input_events'].append(e)
                for e in maintenance_audit.drain_audit():events.write(json.dumps(e,ensure_ascii=False)+'\n');result['input_events'].append(e)
                if runtime.fault_reason:
                    result['fault_observed_at']=now;result['fault_reason']=runtime.fault_reason;break
                if maintenance_thread is not None and not maintenance_thread.is_alive():break
                if args.mode=='release' and elapsed>=.3:break
                if args.mode in ('sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell') and roll_probe.done:break
            if args.mode in ('sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell') and not roll_probe.done:
                raise RuntimeError(args.mode+'_attempts_not_completed_within_bound')
            result.update(final_sample=row,maintenance=maintenance_result)
        result['complete']=True
        result['passed']=(args.mode=='watchdog' and result.get('fault_reason')=='input_heartbeat_expired'
                          or args.mode=='lease' and result.get('fault_reason')=='control_lease_invalid:lease_expired'
                          or args.mode not in ('watchdog','lease') and not result.get('fault_reason')
                             and (args.mode not in ('lock','reset') or maintenance_result.get('success') is True))
        if not result['passed']:raise RuntimeError('P0 integration acceptance failed')
    except BaseException as exc:
        error=repr(exc);result.update(error=error,traceback=traceback.format_exc())
    finally:
        try:
            if owned:
                if args.mode in ('roll_light','light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell') and roll_probe is not None:
                    roll_probe.stop('p0_completed' if error is None else 'p0_failed',at=time.perf_counter())
                runtime.request_stop('p0_completed' if error is None else 'p0_failed')
                if maintenance_thread:
                    maintenance_thread.join(timeout=6)
                    if maintenance_thread.is_alive():
                        result['error']='maintenance_thread_failed_to_stop'
                        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
                        raise RuntimeError('maintenance thread remains alive; refusing to release control mutex')
                runtime.close('p0_completed' if error is None else 'p0_failed')
                result['final_os_down']=os_keys();result['final_input']=runtime.snapshot()
                final_input_events=[*runtime.drain_audit(),*maintenance_audit.drain_audit()]
                result['input_events'].extend(final_input_events)
                if args.mode in ('light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell') and roll_probe is not None:roll_probe.record_input_events(final_input_events)
                if args.mode in ('roll_light','light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell'):
                    with (out/'input_events.jsonl').open('a',encoding='utf-8') as stream:
                        for event in final_input_events:stream.write(json.dumps(event,ensure_ascii=False)+'\n')
            if video:video.close();result['video_error']=video.error
            sampler.close();reader.close()
        finally:
            if os_trace:
                try:os_trace.stop()
                except BaseException as exc:os_trace.error=repr(exc)
                result['os_key_trace']=os_trace.snapshot()
                if os_trace.error:
                    error=error or 'os_key_trace_failed: '+os_trace.error
                    result.update(error=error,passed=False)
        result['control_lease']=None if lease_guard is None else lease_guard.snapshot()
        if roll_probe is not None:
            probe_key=args.mode if args.mode in ('roll_light','light_roll','sprint_light','sprint_roll','sprint_neutral_roll','sprint_turn','hold_dwell') else 'roll_buffer'
            result[probe_key]=roll_probe.summary()
            result[probe_key]['final_input']=result.get('final_input')
            result[probe_key]['final_os_down']=result.get('final_os_down')
            final_state=result.get('final_input') or {}
            released=(final_state.get('enabled') is False and final_state.get('held')==[]
                and final_state.get('pending')=={} and result.get('final_os_down')==[])
            result[probe_key]['final_keys_verified_released']=released
            if not released:
                error=error or probe_key+'_final_keys_not_verified_released'
                result.update(error=error,passed=False)
            result[probe_key]['passed_is_safety_and_completion_only']=True
            (out/(probe_key+'.json')).write_text(json.dumps(result[probe_key],ensure_ascii=False,indent=2),encoding='utf-8')
        result.update(ended_wall=time.time(),samples=sampler.rows)
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(compact_p0_console(result),ensure_ascii=True))
    if error:raise SystemExit(1)


if __name__=='__main__':main()
