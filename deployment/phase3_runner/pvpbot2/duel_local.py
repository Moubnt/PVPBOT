"""Combat subset of LocalGame. Mapped stop guard and a read-only audit tap."""
from types import SimpleNamespace
import json
import threading
import time
from .input_event_journal import InputEventJournal


class LocalGame:
    def __init__(self, output, runtime, guard, period):
        self.output, self.runtime, self.guard = output, runtime, guard
        self.control_period_s = period
        self.stopped = threading.Event()
        self.row = self.stop_reason = self.input_event_writer_error = None
        self.maintenance = SimpleNamespace(input=SimpleNamespace(held_snapshot=(), inputs_permitted=False))
        self.death_seen = set()
        self._execution_probe_lock_skips = 0
        self._maintenance_snapshot_lock = threading.Lock()
        self.audit = SimpleNamespace(drain_audit=list)
        self.pending_audit = []
        self.events = InputEventJournal(output/'input_events.jsonl', on_error=self._input_event_writer_failed)

    def on_failure(self, reason):
        self.stop_reason = self.stop_reason or reason
        self.stopped.set()

    def _emergency_release(self):
        self.runtime.request_stop("emergency_stop")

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

    def tick(self,*,strict=False):
        tick_started=time.perf_counter()
        self.guard.check()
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
        self.pending_audit.extend(audit_records)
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
