"""Learner-side input owner and continuous sampler, explicitly started/stopped."""
from pathlib import Path
import json
import math
import threading
import time

from .input_runtime import InputRuntime,LegacyInputBackend,ActionRequest
from .live_io import LiveSampler,GameRecorder
from .window_focus import focus_paused_window,post_focus_reasons
from .input_event_journal import InputEventJournal
from .lock_recovery import LockRecoveryConfig


class LocalGame:
    def __init__(self,root:Path,output:Path,*,capture=True,retap_gap_s=.010,full_tactics=False,
                 control_period_s=.05,max_gap_s=None,resource_tactics=False):
        from .live_io import validate_sampling_period
        self.control_period_s,self.max_gap_s=validate_sampling_period(control_period_s,max_gap_s)
        from pvpbot.memory.elden_ring import EldenRingMemoryReader
        from pvpbot.control.hard_rules import HardRuleController
        from .maintenance_input import MaintenanceInputAudit
        self.root=Path(root);self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.reader=EldenRingMemoryReader(trusted_initial_full_slots=())
        self.maintenance=HardRuleController(self.reader,focus_callback=self._focus_window)
        self.audit=MaintenanceInputAudit(self.maintenance.input)
        self.on_failure=lambda reason:None
        self.runtime=InputRuntime(LegacyInputBackend.from_toml(self.root/'configs/actions/base_actions.toml'),
                                  heartbeat_timeout_s=.75,emergency_release=self._emergency_release,
                                  retap_gap_s=retap_gap_s,full_tactics=full_tactics,
                                  resource_tactics=resource_tactics)
        self.sampler=LiveSampler(self.output,input_snapshot=self._input_snapshot,
                                 period_s=self.control_period_s,max_gap_s=self.max_gap_s,
                                 execution_pending=self._guard_execution_pending if full_tactics else None,
                                 execution_observer=self._observe_guard_execution if full_tactics else None,
                                 execution_failure=self._guard_execution_failed if full_tactics else None)
        self._execution_probe_lock_skips = 0
        self._quiet_arm = None
        self._drain_release = None
        self._drain_job = None
        self._maintenance_snapshot_lock = threading.Lock()
        self.video=GameRecorder(self.output,self.sampler) if capture else None
        self.row=None;self.owned=False;self.worker=None;self.worker_result={};self.operation=None
        # Explicit start avoids opening/truncating a journal during construction.
        # This object implements write() so existing audit serialization stays
        # byte-for-byte owned by this class while file IO runs elsewhere.
        self.events=InputEventJournal(self.output/'input_events.jsonl',on_error=self._input_event_writer_failed)
        self.input_event_writer_close_evidence=None
        self.input_event_writer_error=None
        self.last_tick_timing=None
        self.death_seen=set();self.stop_reason=None
        self.handoff_lock=threading.RLock();self.stopped=threading.Event()
        self.focus_completed_at=None
        self._maintenance_cancel=None
        self._maintenance_cancel_reason=None
        self._relock_job=None

    def _input_snapshot(self):
        """Sample actual maintenance ownership without rewriting stored rows."""
        if (getattr(self.runtime,'observe_mouse_dispatch',False)
                and self.sampler.mode=='combat' and self.sampler.track_human_dispatch
                and self.sampler.human_handoff and not self.stopped.is_set()):
            state=self.runtime.combat_input_snapshot()
        else:
            state=(self.runtime.snapshot(include_timing=True) if getattr(self,'control_period_s',.05)<.05
                   else self.runtime.snapshot())
        if getattr(self, '_execution_probe_lock_skips', 0) and 'snapshot_timing' in state:
            state['snapshot_timing']['execution_probe_lock_skips'] = self._execution_probe_lock_skips
            self._execution_probe_lock_skips = 0
        gate = getattr(self, '_maintenance_snapshot_lock', None)
        if gate is not None:
            with gate:
                self._sample_maintenance_owner(state)
        else:
            self._sample_maintenance_owner(state)
        state['control_owner']=('maintenance' if state['maintenance_inputs_permitted']
                                else 'policy' if state['enabled'] else 'none')
        return state

    def _sample_maintenance_owner(self, state):
        job = getattr(self, '_drain_job', None)
        if job is not None:
            # Checked before dispatch and impossible to grant again until the
            # job is consumed. Do not wait for the maintenance OS release lock.
            state['maintenance_held'] = []
            state['maintenance_inputs_permitted'] = False
            state['maintenance_disabled_since_check'] = job['started_at']
        else:
            state['maintenance_held']=sorted(self.maintenance.input.held_snapshot)
            state['maintenance_inputs_permitted']=self.maintenance.input.inputs_permitted

    def _guard_execution_pending(self):
        if self.stopped.is_set() or self.sampler.mode!='combat':return False
        if getattr(self.sampler, 'track_human_dispatch', False) and self.sampler.human_handoff:
            # A key press may occupy the input owner through the next deadline.
            # Leave the primary observation on time and retry on the next poll.
            pending = self.runtime.try_execution_pending()
            if pending is None:
                self._execution_probe_lock_skips += 1
                return False
            return pending and not self.maintenance.input.inputs_permitted
        state=self.runtime.snapshot()
        return bool(state['enabled'] and not state['fault_reason']
                    and (state['guard_reset_light'] is not None or state.get('stop_light_pending') is not None)
                    and not self.maintenance.input.inputs_permitted)

    def _observe_guard_execution(self,row):
        if row['input'].get('dispatch_in_flight'):
            # A mouse call can begin between the pending check and this
            # auxiliary read. Its acknowledgement is not available yet.
            row['input_dispatch_pending'] = True
            return
        available=(not self.stopped.is_set() and row['mode']=='combat'
                   and row['input']['control_owner']=='policy')
        # The main control frame owns result consumption and trajectory updates.
        self.runtime.observe_guard_reset_source(row,control_available=available,consume_result=False)
        self.runtime.observe_stop_light_observation(row,control_available=available)

    def _guard_execution_failed(self,reason):
        reason='execution_observer:'+str(reason)
        if self.stopped.is_set():return
        self.stop_reason=self.stop_reason or reason;self.stopped.set()
        try:self.runtime.request_stop(reason)
        except BaseException:
            self._emergency_release()
        self.on_failure(reason)

    def _maintenance_cancelled(self):
        cancellation=getattr(self,'_maintenance_cancel',None)
        return self.stopped.is_set() or cancellation is not None and cancellation.is_set()

    def _input_event_writer_failed(self, reason):
        """Fail closed from the writer thread without joining any owner thread."""
        reason='input_event_writer:'+str(reason)
        if self.input_event_writer_error is not None:
            return
        self.input_event_writer_error=reason
        self.stop_reason=self.stop_reason or reason
        self.stopped.set()
        # request_stop releases policy and maintenance-owned keys through the
        # existing emergency callback. It is safe from a non-owner worker.
        try:
            self.runtime.request_stop(reason)
        except BaseException:
            try:self._emergency_release()
            except BaseException:pass
        # Peer lease revocation is nonblocking/idempotent; do not wait here.
        try:self.on_failure(reason)
        except BaseException:pass

    def start_input_event_journal(self, *, max_records=1024, max_bytes=8*1024*1024, flush_interval_s=.1):
        return self.events.start(max_records=max_records,max_bytes=max_bytes,flush_interval_s=flush_interval_s)

    def flush_input_event_journal(self, *, timeout=2.):
        return self.events.flush(timeout=timeout)

    def _focus_window(self,**options):
        result=focus_paused_window(self.runtime,cancelled=self._maintenance_cancelled,
            maintenance_input=self.maintenance.input,event=self._focus_event,**options)
        self.focus_completed_at=result['completed_at']
        return result['hwnd']

    def _focus_event(self,event):
        # Audit queue is thread-safe; the sampling/main thread owns the file.
        self.runtime._emit('maintenance_focus',focus=event)

    def _fresh_after_focus(self):
        if self.focus_completed_at is None:raise RuntimeError('focus_completion_missing')
        deadline=time.perf_counter()+.35
        while True:
            if self.stopped.is_set():raise RuntimeError('stopped_before_focus_baseline')
            remaining=deadline-time.perf_counter()
            if remaining<=0:raise RuntimeError('post_focus_baseline_timeout')
            row=self.sampler.wait_next(-1 if self.row is None else self.row['sequence'],timeout=min(.25,remaining))
            self.row=row
            reasons=post_focus_reasons(row,completed_at=self.focus_completed_at,now=time.perf_counter())
            self.runtime.heartbeat()
            if self.runtime.fault_reason:raise RuntimeError(self.runtime.fault_reason)
            if not reasons:
                self.events.write(json.dumps(dict(event='post_focus_baseline',sequence=row['sequence'],
                    focus_completed_at=self.focus_completed_at,read_started=row['monotonic']))+'\n')
                return row
            self.events.write(json.dumps(dict(event='startup_focus_row_skipped',sequence=row['sequence'],
                reasons=reasons,trainable=False))+'\n')

    def _emergency_release(self):
        cancellation=getattr(self,'_maintenance_cancel',None)
        if cancellation is not None:cancellation.set()
        self.maintenance.input.disable_inputs()
        # Callback must only revoke a remote lease/event, never wait/join while
        # the input runtime holds its release lock.
        reason=getattr(getattr(self,'runtime',None),'fault_reason',None)
        if reason:self.on_failure(reason)

    def start(self):
        self.start_input_event_journal()
        self.row=self.sampler.start()
        if self.video:self.video.start()
        self.row=self.sampler.wait_next(-1)
        with self.handoff_lock:
            if self.stopped.is_set():raise RuntimeError('stopped_before_input_start')
            self.runtime.start();self.owned=True;self.runtime.pause_policy()
        # Focus is a maintenance operation under the same mutex; keep sampling during it.
        self.start_maintenance('focus')
        while not self.maintenance_done():self.tick()
        self.finish_maintenance()
        self._fresh_after_focus()
        return self.row

    def tick(self,*,strict=False):
        import win32api
        tick_started=time.perf_counter()
        if (self.root/'runs/STOP').exists() or win32api.GetAsyncKeyState(0x79)&0x8000:raise RuntimeError('user_stop')
        prior=self.row;wait_next_started=time.perf_counter()
        handoff=getattr(self.sampler,'human_handoff',False) is True
        if handoff:self.sampler.policy_pending=None
        row=self.sampler.wait_next(-1 if prior is None else prior['sequence'])
        if handoff and strict:self.sampler.policy_pending=row['sequence']
        if handoff:self.sampler.policy_claimed=row['sequence']
        wait_next_returned=time.perf_counter()
        stale_rewaits=0;stale_wait_seconds=0.
        now=time.perf_counter();fresh_deadline=now+.35
        while now-row['read_ended']>.1:
            if strict or now>=fresh_deadline:raise RuntimeError('local_observation_stale')
            # Outside a live trajectory only: do not train on an old row from a
            # bounded focus/release handoff. Wait for an actually fresh sample.
            self.events.write(json.dumps(dict(event='noncombat_stale_sample_skipped',sequence=row['sequence'],
                age_s=now-row['read_ended'],trainable=False))+'\n')
            stale_wait_started=time.perf_counter()
            row=self.sampler.wait_next(row['sequence'])
            stale_wait_seconds+=time.perf_counter()-stale_wait_started;stale_rewaits+=1;now=time.perf_counter()
        if strict and (row['external_gap'] or prior is not None and row['sequence']!=prior['sequence']+1):
            raise RuntimeError('fixed_clock_observation_gap')
        if not all(s['valid'] for s in row['slots']):raise RuntimeError('local_pair_invalid')
        self.row=row
        for i,s in enumerate(row['slots']):
            if 60502 in (s['animation_a'],s['animation_b']):self.death_seen.add(i)
        heartbeat_started=time.perf_counter()
        self.runtime.heartbeat()
        heartbeat_returned=time.perf_counter()
        audit_enqueue_started=time.perf_counter()
        audit_records=self.runtime.drain_audit()+self.audit.drain_audit()
        for e in audit_records:self.events.write(json.dumps(e,ensure_ascii=False)+'\n')
        if hasattr(self.events,'check'):self.events.check()
        audit_enqueue_returned=time.perf_counter()
        tick_returned=time.perf_counter()
        writer_timing=getattr(self.events,'last_enqueue_timing',None)
        writer_snapshot=self.events.snapshot() if hasattr(self.events,'snapshot') else None
        self.last_tick_timing=dict(sequence=row['sequence'],row_read_ended=row['read_ended'],
            tick_started_at=tick_started,wait_next_started_at=wait_next_started,
            wait_next_returned_at=wait_next_returned,wait_next_seconds=wait_next_returned-wait_next_started,
            stale_rewaits=stale_rewaits,stale_rewait_seconds=stale_wait_seconds,
            heartbeat_started_at=heartbeat_started,heartbeat_returned_at=heartbeat_returned,
            heartbeat_seconds=heartbeat_returned-heartbeat_started,
            audit_enqueue_started_at=audit_enqueue_started,audit_enqueue_returned_at=audit_enqueue_returned,
            audit_enqueue_seconds=audit_enqueue_returned-audit_enqueue_started,
            audit_records_enqueued=len(audit_records),tick_returned_at=tick_returned,
            tick_seconds=tick_returned-tick_started,input_event_writer_last_enqueue=writer_timing,
            input_event_writer=writer_snapshot)
        if self.runtime.fault_reason:raise RuntimeError(self.runtime.fault_reason)
        return row

    def pause(self):
        with self.handoff_lock:
            self._require_release_complete()
            self._quiet_arm = None
            proof = self._recheck_drain_release('maintenance', 'maintenance_pause_rechecked')
            if proof is None:
                self._drain_release = None
                self.runtime.pause_policy();self.maintenance.input.disable_inputs()
            else:
                self.events.write(json.dumps(proof)+'\n')
            self.sampler.mode='maintenance'

    def _frozen_handoff(self):
        return bool(getattr(self.sampler,'track_human_dispatch',False)
                    and getattr(self.sampler,'human_handoff',False))

    def resume(self):
        with self.handoff_lock:
            self._require_release_complete()
            self._drain_release = None
            proof = getattr(self,'_quiet_arm',None)
            self._quiet_arm = None
            if self.stopped.is_set():raise RuntimeError('stopped_before_policy_resume')
            if self.worker is not None and self.worker.is_alive():
                raise RuntimeError('cannot_resume_during_maintenance')
            if self.operation=='relock' and (self._maintenance_cancelled() or not self.worker_result.get('success')):
                raise RuntimeError('cannot_resume_cancelled_or_failed_relock')
            frozen = self._frozen_handoff()
            if frozen or getattr(self.runtime, 'observe_mouse_dispatch', False):
                self.runtime.observe_mouse_dispatch = frozen
            if (frozen and isinstance(proof,dict) and proof.get("reason")=="D_arm_before_baseline"
                    and proof.get("event")=="inputs_quiesced" and proof.get("inputs_quiet") is True
                    and proof.get("inputs_disabled") is True and not proof.get('maintenance_worker_alive')):
                # quiesce_inputs already performed both unconditional release
                # sweeps before arming. Reject a fresh OS hold or stale owner.
                live=self._inputs_disabled_proof('D_arm_commit',event='prearmed_resume_check')
                if (live['inputs_quiet'] and live['inputs_disabled']
                        and not live['maintenance_worker_alive'] and not live['runtime']['fault_reason']):
                    self.runtime.resume_policy(verified_arm=True)
                    self.sampler.mode='combat'
                    return
            self.maintenance.input.disable_inputs();self.runtime.resume_policy();self.sampler.mode='combat'

    def _inputs_disabled_proof(self,reason,*,event):
        import win32api
        keys={'w':0x57,'a':0x41,'s':0x53,'d':0x44,'space':0x20,'light':1,'guard':2,
              'heavy':0x25,'skill':0x27,'e':0x45,'q':0x51,'f':0x46,'shift':0x10,'r':0x52,
              '1':0x31,'2':0x32,'3':0x33,'4':0x34}
        proof=dict(event=event,at=time.perf_counter(),reason=reason,
            runtime=self.runtime.snapshot(),os_keys=[k for k,v in keys.items() if win32api.GetAsyncKeyState(v)&0x8000],
            maintenance_inputs_permitted=self.maintenance.input.inputs_permitted,
            maintenance_held=dict(self.maintenance.input.held_snapshot),
            maintenance_worker_alive=self.worker is not None and self.worker.is_alive())
        proof['inputs_disabled']=not proof['runtime']['enabled'] and not proof['maintenance_inputs_permitted']
        proof['inputs_quiet']=not (proof['runtime']['enabled'] or proof['runtime']['held'] or proof['runtime']['pending']
            or proof['os_keys'] or proof['maintenance_inputs_permitted'] or proof['maintenance_held'])
        sequence=None if self.row is None else self.row['sequence']
        suffix='quiesce_attempt' if event=='inputs_quiesced' else event
        proof['proof_id']=f'learner:{sequence}:{proof["at"]}:{suffix}'
        return proof

    def cancel_maintenance(self,reason):
        """Revoke a job immediately; never join a blocked focus/read/step call."""
        with self.handoff_lock:
            self._quiet_arm = None
            self._drain_release = None
            cancellation=getattr(self,'_maintenance_cancel',None)
            if cancellation is not None:cancellation.set()
            self._maintenance_cancel_reason=str(reason)
            try:
                if not self.runtime.fault_reason:self.runtime.pause_policy(reason)
            finally:self.maintenance.input.disable_inputs()
            proof=self._inputs_disabled_proof(reason,event='maintenance_cancelled')
            self.events.write(json.dumps(proof)+'\n')
            return proof

    def _recheck_drain_release(self, reason, event):
        """Under handoff_lock, renew OS evidence only inside an unbroken policy pause."""
        marker = getattr(self, '_drain_release', None)
        if (not marker or not self._frozen_handoff() or self.stopped.is_set()
                or self.sampler.mode not in ('death_draining', 'maintenance')
                or self.worker is not None and self.worker.is_alive()):
            return None
        owner, inputs, seq, source = marker
        if self.runtime is not owner or self.maintenance.input is not inputs:
            return None
        try:
            if owner.paused_release_seq() != seq:
                return None
            live = self._inputs_disabled_proof(reason, event=event)
            if (not live['inputs_quiet'] or not live['inputs_disabled']
                    or live['maintenance_inputs_permitted'] is not False
                    or live['maintenance_worker_alive'] or live['runtime']['fault_reason']
                    or owner.paused_release_seq() != seq or self.stopped.is_set()):
                return None
        except Exception:
            # An unreadable key or lease must never suppress the original release.
            return None
        return dict(live, release_rechecked=True, policy_release_proof_id=source)

    def _require_release_complete(self):
        if getattr(self, '_drain_job', None) is not None:
            raise RuntimeError('death_release_pending')

    def begin_death_release(self, reason):
        """Frozen human only. No takeover is allowed until the real proof arrives."""
        with self.handoff_lock:
            self._require_release_complete()
            if (not self._frozen_handoff() or self.stopped.is_set() or self.runtime.fault_reason
                    or reason != 'D_death_draining:local_original_death' or self.sampler.mode != 'combat'
                    or self.worker is not None and self.worker.is_alive()):
                return None
            inputs = self.maintenance.input
            if inputs.inputs_permitted is not False or inputs.held_snapshot:
                return None
            self._quiet_arm = self._drain_release = None
            job = dict(reason=reason, started_at=time.perf_counter(), sequence=self.row['sequence'],
                       ready=threading.Event(), owner=self.runtime, inputs=inputs)
            def finish():
                proof = self._inputs_disabled_proof(reason, event='inputs_quiesced')
                proof.update(scheduled_release=True, source_sequence=job['sequence'],
                             release_started_at=job['started_at'])
                job['proof'] = proof
                job['seq'] = self.runtime.paused_release_seq()
                job['ready'].set()
            # Publish before the scheduler can start a maintenance sweep. The
            # gate is never held during a physical input operation.
            with self._maintenance_snapshot_lock:
                self._drain_job = job
            if not self.runtime.begin_drain_release(reason, inputs.disable_inputs, finish):
                self._drain_job = None
                return None
            self.sampler.mode = 'death_draining'
            return dict(reason=reason, sequence=job['sequence'], started_at=job['started_at'],
                        release_pending=True, inputs_quiet=False)

    def poll_death_release(self):
        with self.handoff_lock:
            job = self._drain_job
            if (self.stopped.is_set() or self.runtime.fault_reason or self.runtime is not job['owner']
                    or self.maintenance.input is not job['inputs']):
                raise RuntimeError('death_release_owner_lost')
            if time.perf_counter() - job['started_at'] >= self.runtime.heartbeat_timeout_s:
                raise RuntimeError('death_release_timeout')
            if not job['ready'].is_set():
                return None
            proof = job['proof']
            if (not proof['inputs_quiet'] or not proof['inputs_disabled'] or proof['runtime']['fault_reason']
                    or proof['maintenance_worker_alive'] or proof['maintenance_inputs_permitted'] is not False
                    or self.maintenance.input.inputs_permitted is not False or self.maintenance.input.held_snapshot):
                raise RuntimeError('death_release_not_quiet')
            self.runtime.confirm_drain_release(job['seq'])
            self._drain_release = (self.runtime, self.maintenance.input, job['seq'], proof['proof_id'])
            self._drain_job = None
            self.events.write(json.dumps(proof)+'\n')
            return proof

    def quiesce_inputs(self,reason='death_draining'):
        """Release/cancel input while strict combat observations continue."""
        with self.handoff_lock:
            self._require_release_complete()
            self._quiet_arm = None
            if self.worker is not None and self.worker.is_alive():
                if self.operation!='relock':raise RuntimeError('cannot_drain_during_maintenance')
                self.cancel_maintenance(reason)
            proof = None
            if reason == 'D_final_release_refresh' and self.sampler.mode == 'death_draining':
                proof = self._recheck_drain_release(reason, 'inputs_quiesced')
            if proof is None:
                self._drain_release = None
                if not self.runtime.fault_reason:self.runtime.pause_policy(reason)
                self.maintenance.input.disable_inputs()
                self.sampler.mode='death_draining'
                proof=self._inputs_disabled_proof(reason,event='inputs_quiesced')
                if (self._frozen_handoff() and proof['inputs_quiet'] and proof['inputs_disabled']
                        and proof['maintenance_inputs_permitted'] is False
                        and not proof['maintenance_worker_alive'] and not self.stopped.is_set()
                        and (reason.startswith('D_death_draining:') or reason in
                             ('D_final_alive_settlement_release', 'D_alive_settlement_fault_or_notice'))):
                    seq = self.runtime.paused_release_seq()
                    if seq is not None:
                        self._drain_release = (self.runtime, self.maintenance.input, seq, proof['proof_id'])
            self.events.write(json.dumps(proof)+'\n')
            if reason=='D_arm_before_baseline' and self._frozen_handoff():
                self._quiet_arm = dict(proof)
            return proof

    def start_maintenance(self,kind,*,target_distance=None,deadline=None):
        with self.handoff_lock:
            self._require_release_complete()
            if self.stopped.is_set():raise RuntimeError('stopped_before_maintenance')
            return self._start_maintenance_locked(kind,target_distance=target_distance,deadline=deadline)

    def _start_maintenance_locked(self,kind,*,target_distance=None,deadline=None):
        self._quiet_arm = None
        if self.worker is not None and self.worker.is_alive():raise RuntimeError('maintenance already active')
        self._maintenance_cancel=threading.Event();self._maintenance_cancel_reason=None
        if kind=='relock':
            self._drain_release = None
            return self._start_relock_locked(deadline=deadline)
        self._relock_job=None
        self.pause()
        release, self._drain_release = getattr(self, '_drain_release', None), None
        self.runtime.maintenance_call(self.maintenance.input.enable_inputs)
        self.worker_result={};self.operation=kind
        def run():
            started=time.perf_counter()
            try:
                # Long Windows calls hold neither handoff nor runtime locks.
                # Stop can revoke inputs now; the callback checks every stage.
                self._focus_window(move_cursor=True,settle_s=.05)
                result={}
                if kind=='close_distance':
                    from pynput import keyboard
                    def read_distance():
                        pair=self.maintenance.read_pair(); a,b=pair.self_state,pair.enemy_state
                        if not a.valid or not b.valid or a.hp<=0 or b.hp<=0:
                            raise RuntimeError('approach_pair_invalid')
                        values=(a.position_x,a.position_z,b.position_x,b.position_z)
                        if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in values):
                            raise RuntimeError('approach_position_unknown')
                        return math.hypot(a.position_x-b.position_x,a.position_z-b.position_z)
                    distance=read_distance();initial=distance; index=0; probes=[]
                    # A previous real fight can leave the pair across the
                    # arena. This is a fault deadline, not a fixed wait.
                    budget=min(60.,max(12.,initial/1.5+5.))
                    until=time.perf_counter()+budget
                    progress_at=time.perf_counter();best_distance=distance
                    self.worker_result.update(approach_initial_distance=initial,
                        approach_budget_s=budget,approach_probes=probes)
                    while distance>target_distance:
                        if time.perf_counter()>=until:raise TimeoutError('maintenance_approach_no_progress')
                        key=('w','a','s','d')[index%4]
                        self.maintenance.input._press_keyboard(key,keyboard.KeyCode.from_char(key))
                        if self.stopped.wait(.25):raise RuntimeError('maintenance_approach_cancelled')
                        self.maintenance.input.release_all()
                        after=read_distance();probes.append(dict(key=key,before=distance,after=after))
                        if after>=distance-.02:index+=1
                        distance=after
                        if distance<best_distance-.2:
                            best_distance=distance;progress_at=time.perf_counter()
                        elif time.perf_counter()-progress_at>4.:
                            raise TimeoutError('maintenance_approach_stalled')
                    result.update(distance_initial=initial,distance_final=distance,
                                  maintenance_only=True,probes=probes)
                elif kind in {'prepare','prepare_spacing'}:
                    lock=self.maintenance.acquire_correct_lock(lock_stable_s=.15,settle_s=.1)
                    if not lock.success:raise RuntimeError('correct relock failed')
                    if target_distance is not None:
                        from pynput import keyboard
                        if not isinstance(target_distance,(int,float)) or not math.isfinite(target_distance) or not .5<=target_distance<=6.:
                            raise ValueError('invalid positioning target distance')
                        until=time.perf_counter()+8
                        held_direction=None
                        initial_distance=None
                        best_error=float('inf');progress_at=time.perf_counter()
                        side_until=0.;side_direction=None;side_attempts=0
                        side_probe_max_s=1.8
                        spacing_probes=[]
                        self.worker_result['spacing_probes']=spacing_probes
                        if kind=='prepare_spacing':
                            self.worker_result['spacing_side_probe_max_s']=side_probe_max_s
                        while time.perf_counter()<until:
                            pair=self.maintenance.read_pair();a,b=pair.self_state,pair.enemy_state
                            if not a.valid or not b.valid or a.hp<=0 or b.hp<=0:raise RuntimeError('positioning invalid/death')
                            if a.lock_target_handle!=b.local_id:raise RuntimeError('positioning lock lost')
                            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a.position_x,a.position_z,b.position_x,b.position_z)):
                                raise RuntimeError('positioning coordinates invalid')
                            distance=math.hypot(a.position_x-b.position_x,a.position_z-b.position_z)
                            if initial_distance is None:initial_distance=distance
                            if (abs(distance-target_distance)<=.15 if kind=='prepare_spacing' else distance<=target_distance):break
                            direction='s' if kind=='prepare_spacing' and distance<target_distance else 'w'
                            if kind=='prepare_spacing':
                                now=time.perf_counter();error=abs(distance-target_distance)
                                if now<side_until:
                                    direction=side_direction
                                elif side_direction is not None:
                                    # Test the radial key from the new position. A
                                    # distance change while strafing says nothing
                                    # about whether the radial path is clear here.
                                    side_direction=None
                                    best_error=error;progress_at=now
                                    spacing_probes[-1].update(radial_retry_at=now,
                                        radial_key=direction,radial_start_distance=distance)
                                elif error<best_error-.03:
                                    best_error=error;progress_at=now
                                elif now-progress_at>.6:
                                    # Precombat only: give lateral movement
                                    # time to leave a wall, within the 8s bound.
                                    side_direction=('a','d')[side_attempts%2]
                                    side_attempts+=1;side_until=min(until,now+side_probe_max_s)
                                    direction=side_direction
                                    spacing_probes.append(dict(at=now,distance=distance,
                                        key=direction,reason='no_radial_progress',
                                        max_hold_s=side_probe_max_s,probe_deadline_at=side_until,
                                        positioning_deadline_at=until))
                            if held_direction!=direction:
                                self.maintenance.input.release_all()
                                # The keyboard keeps the key down until release.
                                # Repeating key-down can block the input snapshot
                                # behind the maintenance lock on every distance poll.
                                self.maintenance.input._press_keyboard(direction,keyboard.KeyCode.from_char(direction))
                                held_direction=direction
                            if self.stopped.wait(.025):raise RuntimeError('positioning cancelled')
                        else:raise TimeoutError('positioning distance unavailable')
                        self.maintenance.input.release_all()
                        result.update(distance_initial=initial_distance,distance_final=distance,
                                      target_distance=target_distance,positioning_kind=kind)
                    result['correct_lock']=True
                elif kind=='prepare_reset':
                    pair=self.maintenance.read_pair()
                    slots=(pair.self_state,pair.enemy_state)
                    if (any(not s.valid or s.hp<=0 or s.local_id is None or 60502 in
                            (s.animation_a,s.animation_b) for s in slots)
                            or slots[0].local_id==slots[1].local_id):
                        raise RuntimeError('reset_prepare_pair_invalid')
                    result.update(valid_pair=True,reset_only=True,
                        correct_lock=slots[0].lock_target_handle==slots[1].local_id)
                elif kind=='reset':result['steps']=self.maintenance.use_reset_items(post_item_s=0)
                elif kind!='focus':raise ValueError(kind)
                if self.stopped.is_set() or self.runtime.fault_reason:raise RuntimeError('maintenance_cancelled')
                self.worker_result.update(success=True,focus_completed_at=self.focus_completed_at,**result)
            except BaseException as exc:self.worker_result.update(success=False,error=repr(exc))
            finally:
                self.maintenance.input.disable_inputs()
                if release is not None:
                    with self.handoff_lock:
                        if self.worker_result.get('success') and not self._maintenance_cancelled():
                            self._drain_release = release
                self.worker_result.update(seconds=time.perf_counter()-started)
        self.worker=threading.Thread(target=run,name='learner_maintenance',daemon=True);self.worker.start()

    def _start_relock_locked(self,*,deadline=None):
        """Same-life maintenance: bounded legacy scanner, continuous combat IO."""
        if deadline is None:deadline=time.perf_counter()+LockRecoveryConfig().timeout_s
        if isinstance(deadline,bool) or not isinstance(deadline,(int,float)) or not math.isfinite(deadline):
            raise ValueError('relock_deadline_invalid')
        self.runtime.pause_policy('live_relock');self.maintenance.input.disable_inputs()
        self.sampler.mode='combat'
        cancellation=self._maintenance_cancel
        movement=dict(used_s=0.,requested_s=0.,steps=0,max_movement_s=3.,max_movement_steps=3)
        job=dict(cancellation=cancellation,movement=movement,deadline=deadline,identities=None)
        self._relock_job=job;self.operation='relock'
        # The first 12 entries contain all 11 horizontal sweeps but only one
        # vertical sweep. Repeating that prefix can never search the other
        # pitches (188: three blind W/A moves then failure). Keep the full
        # verified scanner pattern, under this job's unchanged total deadline
        # and movement budget, before falling back to any movement.
        from pvpbot.control.hard_rules import RELOCK_HORIZONTAL_SWEEPS, RELOCK_VERTICAL_SWEEPS
        scan_attempts=len(RELOCK_HORIZONTAL_SWEEPS)+len(RELOCK_VERTICAL_SWEEPS)
        result=dict(success=False,operation='relock',movement=movement,relock_attempts=scan_attempts,
                    deadline=deadline,range_recovery={},scanner_probes=[])
        self.worker_result=result
        inputs=self.maintenance.input
        originals={name:getattr(inputs,name) for name in ('enable_inputs','step_forward','step_left')}
        original_read=self.maintenance.read_pair

        def check():
            if (self._relock_job is not job or cancellation.is_set() or self.stopped.is_set()
                    or self.runtime.fault_reason):
                raise RuntimeError('maintenance_relock_cancelled_or_stale')
            if time.perf_counter()>=deadline:
                raise TimeoutError('maintenance_relock_total_deadline')

        def enable():
            # Atomic against disable_inputs, without holding any long OS call.
            with inputs._input_lock:
                check()
                return originals['enable_inputs']()

        def read_pair():
            check()
            pair=original_read()
            check()
            slots=(pair.self_state,pair.enemy_state)
            if (any(not s.valid or not isinstance(s.hp,(int,float)) or not math.isfinite(s.hp) or s.hp<=0
                    or s.local_id is None or 60502 in (s.animation_a,s.animation_b,
                        getattr(s,'animation_internal_id',None)) for s in slots)
                    or slots[0].local_id==slots[1].local_id):
                raise RuntimeError('relock_pair_invalid_or_dead')
            identities=tuple(s.local_id for s in slots)
            if job['identities'] is None:job['identities']=identities
            elif identities!=job['identities']:raise RuntimeError('relock_pair_identity_changed')
            return pair

        def press_direction(key):
            from pynput import keyboard
            with inputs._input_lock:
                check()
                inputs._press_keyboard(key,keyboard.KeyCode.from_char(key))

        def step(direction,*,hold_s):
            check()
            requested=float(hold_s)
            if not math.isfinite(requested) or requested<=0:raise ValueError('invalid relock hold duration')
            remaining=3.-max(movement['used_s'],movement['requested_s'])
            if remaining<=0 or movement['steps']>=3:
                raise RuntimeError('relock_movement_budget_exhausted_or_cancelled')
            actual=min(requested,remaining)
            movement['steps']+=1;movement['requested_s']+=actual
            before=time.perf_counter()
            proof={};result['scanner_probes'].append(proof)
            try:
                from .relock_range_recovery import recover_relock_range
                recover_relock_range(read_pair=read_pair,press_direction=press_direction,
                    release_inputs=inputs.release_all,wait=cancellation.wait,check_cancelled=check,
                    clock=time.perf_counter,deadline=deadline,proof=proof,
                    _scanner_direction=direction,_scanner_budget_s=actual,
                    event=lambda row:self.events.write(json.dumps(dict(source='maintenance',
                        operation='relock_scanner_probe',**row))+'\n'))
            finally:
                inputs.release_all()
                movement['used_s']+=max(0.,time.perf_counter()-before)

        inputs.enable_inputs=enable
        for name,direction in (('step_forward','w'),('step_left','a')):
            setattr(inputs,name,lambda *,hold_s,direction=direction:step(direction,hold_s=hold_s))
        self.maintenance.read_pair=read_pair

        def restore():
            self.maintenance.read_pair=original_read
            for name,original in originals.items():setattr(inputs,name,original)

        def run():
            started=time.perf_counter();result['started_at']=started
            try:
                check()
                from .relock_range_recovery import recover_relock_range
                recover_relock_range(read_pair=read_pair,press_direction=press_direction,
                    release_inputs=inputs.release_all,wait=cancellation.wait,check_cancelled=check,
                    clock=time.perf_counter,deadline=deadline,proof=result['range_recovery'],
                    prepare_input=lambda:self._focus_window(move_cursor=True,settle_s=.05),
                    event=lambda row:self.events.write(json.dumps(dict(source='maintenance',
                        operation='relock_range_recovery',**row))+'\n'))
                check()
                lock=self.maintenance.acquire_correct_lock(attempts=scan_attempts,settle_s=.1,lock_stable_s=.15)
                pair=read_pair()
                if not lock.success or pair.self_state.lock_target_handle!=pair.enemy_state.local_id:
                    raise RuntimeError('relock_current_target_not_proved')
                check()
                result.update(success=True,correct_lock=True,valid_pair=True,
                    focus_completed_at=self.focus_completed_at,attempts=lock.attempts,
                    attempt_log=list(lock.attempt_log),
                    pair=[s.to_dict() for s in (pair.self_state,pair.enemy_state)])
            except BaseException as exc:result.update(success=False,error=repr(exc))
            finally:
                try:
                    inputs.disable_inputs()
                    proof=self._inputs_disabled_proof('relock_worker_finished',event='maintenance_inputs_released')
                    result.update(input_proof=proof,inputs_disabled=proof['inputs_disabled'])
                    if not proof['inputs_quiet']:
                        result.update(success=False,error='relock_input_release_not_proved')
                except BaseException as exc:result.update(success=False,error='relock_release:'+repr(exc))
                finally:
                    restore()
                    cancelled=cancellation.is_set() or self.stopped.is_set() or bool(self.runtime.fault_reason)
                    if cancelled:result.update(success=False,error=result.get('error','maintenance_relock_cancelled'))
                    result.update(cancelled=cancelled,cancel_reason=self._maintenance_cancel_reason,
                                  completed_at=time.perf_counter(),seconds=time.perf_counter()-started)
        try:
            self.runtime.maintenance_call(inputs.enable_inputs)
            self.worker=threading.Thread(target=run,name='learner_live_relock',daemon=True)
            self.worker.start()
        except BaseException:
            cancellation.set();inputs.disable_inputs();restore()
            raise

    def maintenance_done(self):return self.worker is not None and not self.worker.is_alive()

    def finish_maintenance(self):
        if not self.maintenance_done():raise RuntimeError('maintenance incomplete')
        self.worker.join()
        if self.operation=='relock' and self._maintenance_cancelled():
            self.worker_result.update(success=False,cancelled=True,error='maintenance_relock_cancelled',
                                      cancel_reason=self._maintenance_cancel_reason)
        if not self.worker_result.get('success'):raise RuntimeError(str(self.worker_result))
        return self.worker_result

    def stop(self,reason):
        with self.handoff_lock:
            self._drain_release = None
            self.stop_reason=reason;self.stopped.set()
            if self.owned:self.runtime.request_stop(reason)

    def close(self):
        self.stop(self.stop_reason or 'scope_end')
        if self.worker:
            self.worker.join(timeout=8)
            if self.worker.is_alive():raise RuntimeError('maintenance alive; retaining mutex')
        failures=[]
        try:
            if self.owned:
                try:self.runtime.close(self.stop_reason or 'scope_end')
                except BaseException as exc:failures.append('runtime_close:'+repr(exc))
                finally:self.owned=False
            try:
                for e in self.runtime.drain_audit()+self.audit.drain_audit():
                    self.events.write(json.dumps(e,ensure_ascii=False)+'\n')
            except BaseException as exc:failures.append('input_event_drain:'+repr(exc))
            if self.video:
                try:self.video.close()
                except BaseException as exc:failures.append('video_close:'+repr(exc))
            try:self.sampler.close()
            except BaseException as exc:failures.append('sampler_close:'+repr(exc))
        finally:
            try:
                self.reader.close()
            except BaseException as exc:
                failures.append('reader_close:'+repr(exc))
            finally:
                try:
                    self.input_event_writer_close_evidence=self.events.close()
                except BaseException as exc:
                    failures.append('input_event_writer_close:'+repr(exc))
                    self.input_event_writer_close_evidence=(self.events.snapshot()
                        if hasattr(self.events,'snapshot') else dict(error=repr(exc)))
                output=getattr(self,'output',None)
                if output is not None and self.input_event_writer_close_evidence is not None:
                    try:(Path(output)/'input_event_writer_close.json').write_text(json.dumps(
                        dict(close=self.input_event_writer_close_evidence,errors=failures),ensure_ascii=False,indent=2)+'\n',
                        encoding='utf-8')
                    except BaseException as exc:failures.append('input_event_writer_proof:'+repr(exc))
        if failures:
            raise RuntimeError('local_cleanup_failed:'+repr(failures))
