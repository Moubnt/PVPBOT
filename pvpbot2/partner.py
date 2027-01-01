"""Authenticated coordinator-side adapter to the already running paired node."""
from pathlib import Path
import base64
import hashlib
import json
import os
import threading
import time
import uuid
import re
from concurrent.futures import Future

from pvpbot.remote.client import rpc,push_file,RemoteProcessLeaseRenewer,RemoteError
from pvpbot.remote.protocol import load_link_config


class Partner:
    def __init__(self,root:Path,run_id:str,on_failure=lambda reason:None):
        self.root=Path(root);self.run_id=run_id;self.on_failure=on_failure
        peer=json.loads((self.root/'configs/local/dual_machine_peer.json').read_text(encoding='utf-8-sig'))
        self.host=peer['host'];self.config=load_link_config(self.root)
        # This authenticated inventory can exceed 12 s on a long-running node.
        # Only startup waits here. No runtime lease or command timeout changes.
        status=rpc(self.host,self.config,'status',timeout_s=30)
        expected=hashlib.sha256((self.root/'deployment/partner_node/pvpbot/remote/server.py').read_bytes()).hexdigest()
        if status['node_id']!=peer['node_id'] or status['project_root'].replace('\\','/').casefold()!=peer['expected_project_root'].casefold():
            raise RuntimeError('Paired node identity/root mismatch')
        if status['server_implementation_sha256'].lower()!=expected:raise RuntimeError('Paired node implementation mismatch')
        self.folder=f'runs/{run_id}/partner';self.seq=0;self.round=0
        self.latest=None;self.error=None;self.process=None;self.renewer=None;self.thread=None
        self.closing=False
        self.last_received_at=None;self.command_lock=threading.Lock();self.async_command_thread=None
        self.async_command_lock=threading.Lock()
        self.stop_event=threading.Event();self.condition=threading.Condition()

    def start(self,capture=True,max_seconds=3600,*,reactive_opponents=False,frozen_model_bundle=None,
              hp_micro_source=None, human_controlled=False, alternate_frozen_bundle=None):
        # Full CPU checkpoint imports/warmup finish before any key owner starts.
        self.startup_allowance_s = 60. if frozen_model_bundle is not None else 15.
        if alternate_frozen_bundle is not None:
            self.startup_allowance_s *= 2
        source = (os.environ.get('PVPBOT2_PARTNER_HP_MICRO_SOURCE', 'thread')
                  if hp_micro_source is None else hp_micro_source)
        if source not in ('thread', 'process'):
            raise ValueError('Partner HP micro source must be thread or process')
        frozen_bundle=None
        if frozen_model_bundle is not None:
            from .frozen_model_assets import (preflight_bundle,sync_frozen_model_assets,
                                             worker_flags,FrozenModelAssetError)
            frozen_bundle=preflight_bundle(self.root,frozen_model_bundle)
        if alternate_frozen_bundle is not None:
            if frozen_bundle is None or human_controlled:
                raise ValueError('mixed frozen opponents require a primary AI opponent')
            from .frozen_model_assets import selfplay_pair_versions
            alternate_frozen_bundle=preflight_bundle(self.root,alternate_frozen_bundle)
            selfplay_pair_versions(self.root,frozen_bundle,alternate_frozen_bundle)
        from .frozen_model_assets import WORKER_PATHS
        paths=list(WORKER_PATHS)
        if human_controlled:
            if frozen_bundle is not None:
                raise ValueError('human partner cannot also load an automated opponent')
            paths.extend(('scripts/record_human_combat.py', 'pvpbot2/human_capture.py'))
        if frozen_bundle is not None:
            evidence_path=self.root/'runs'/self.run_id/'frozen_model_asset_sync.json'
            evidence_path.parent.mkdir(parents=True,exist_ok=True)
            try:
                evidence=sync_frozen_model_assets(self.root,self.host,self.config,frozen_bundle)
            except FrozenModelAssetError as exc:
                if exc.evidence is not None:
                    evidence_path.write_text(json.dumps(exc.evidence,ensure_ascii=False,indent=2),encoding='utf-8')
                raise
            evidence_path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
            if alternate_frozen_bundle is not None:
                extra=sync_frozen_model_assets(self.root,self.host,self.config,alternate_frozen_bundle)
                evidence_path.with_name('alternate_frozen_asset_sync.json').write_text(
                    json.dumps(extra,ensure_ascii=False,indent=2),encoding='utf-8')
        else:
            for rel in paths:push_file(self.root,self.host,self.config,self.root/rel)
        if reactive_opponents and frozen_bundle is None:
            from .reactive_assets import sync_reactive_assets
            evidence=sync_reactive_assets(self.root,self.host,self.config)
            evidence_path=self.root/'runs'/self.run_id/'reactive_asset_sync.json'
            evidence_path.parent.mkdir(parents=True,exist_ok=True)
            evidence_path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
        args=['--run-id',self.run_id,'--node-id','partner','--output',self.folder,'--max-seconds',str(max_seconds)]
        args.extend(['--hp-micro-source', source])
        # The same worker and mailbox are synced for both human and frozen
        # opponents. Older one-off scripts keep the standalone JSON contract.
        self.live_status=bool(human_controlled or frozen_bundle is not None)
        if self.live_status:args.append('--live-status-pair')
        if capture:args.append('--capture')
        if human_controlled:args.append('--human-controlled')
        if human_controlled and os.environ.get('PVPBOT_HUMAN_DEMONSTRATION') == '1':
            args.append('--human-demonstration')
        if reactive_opponents:args.append('--enable-reactive-opponents')
        if frozen_bundle is not None:args.extend(worker_flags(frozen_bundle))
        if alternate_frozen_bundle is not None:
            args.extend(['--alternate-frozen-manifest',alternate_frozen_bundle['manifest_path'],
                         alternate_frozen_bundle['manifest_sha256']])
        self.process=rpc(self.host,self.config,'start_process',dict(script='scripts/game_worker.py',args=args,
                  operation_id=self.run_id+'-partner',control_lease_ttl_s=5),timeout_s=3)
        self.renewer=RemoteProcessLeaseRenewer(self.host,self.config,self.process);self.renewer.start()
        self.thread=threading.Thread(target=self._monitor,name='partner_monitor',daemon=True);self.thread.start()

    def _monitor(self):
        from . import status_mailbox
        paired=getattr(self,'live_status',False)
        path=self.folder+'/'+(status_mailbox.FILENAME if paired else 'status.json')
        serial=0
        last_success=time.perf_counter();last_changed=last_success;stamp=None
        while not self.stop_event.is_set():
            try:
                payload=rpc(self.host,self.config,'read_file',{'path':path},timeout_s=1)
                data=base64.b64decode(payload['content_b64'])
                if hashlib.sha256(data).hexdigest()!=payload['sha256'].lower():raise RuntimeError('Partner status hash mismatch')
                if paired:
                    next_serial,data=status_mailbox.latest(data,minimum=serial)
                status=json.loads(data)
                if status['run_id']!=self.run_id:raise RuntimeError('Partner run mismatch')
                if paired:
                    # A valid saved copy may straddle the current write. It
                    # cannot renew freshness or acknowledge another command.
                    if next_serial==serial:
                        if time.perf_counter()-last_changed>1.0:
                            self.error='Partner status no longer advancing'
                            raise RuntimeError(self.error)
                        self.renewer.raise_if_failed()
                        self.stop_event.wait(.15)
                        continue
                    serial=next_serial
                now=time.perf_counter();last_success=now
                if status.get('updated_monotonic')!=stamp:
                    stamp=status.get('updated_monotonic');last_changed=now
                if now-last_changed>1.0:
                    self.error='Partner status no longer advancing'
                    raise RuntimeError(self.error)
                with self.condition:
                    self.latest=status;self.last_received_at=now;self.condition.notify_all()
                if status['phase'] in ('external_interrupt','startup_failed'):
                    raise RuntimeError('Partner '+str(status.get('error')))
                if status['phase']=='stopped':
                    if self.closing:return
                    self.error='Partner unexpectedly stopped'
                    raise RuntimeError(self.error)
                self.renewer.raise_if_failed()
            except Exception as exc:
                # Startup file does not exist until imports and read-only/video init finish.
                allowance=getattr(self,'startup_allowance_s',15.) if self.latest is None else 1.5
                if self.error or time.perf_counter()-last_success>allowance or (self.latest is not None and self.latest['phase'] in ('external_interrupt','startup_failed')):
                    self.error=repr(exc)
                    if self.renewer:self.renewer.stop_event.set()
                    self.on_failure(self.error)
                    with self.condition:self.condition.notify_all()
                    return
            self.stop_event.wait(.15)

    def check(self):
        if self.error:raise RuntimeError(self.error)

    def revoke_lease(self,reason=None):
        """Nonblocking local-fault propagation, including a hung actor thread."""
        if self.renewer:self.renewer.stop_event.set()

    def command(self,mode,args=None,*,next_round=False):
        with self.command_lock:
            return self._command_locked(mode,args,next_round=next_round)

    def _command_locked(self,mode,args=None,*,next_round=False):
        self.check();self.seq+=1
        if next_round:self.round+=1
        cmd=dict(schema='pvpbot2_game_command_v1',run_id=self.run_id,round_id=self.round,
                 command_seq=self.seq,mode=mode,args=args or {})
        data=json.dumps(cmd,ensure_ascii=False).encode()
        payload=dict(path=self.folder+'/command.json',sha256=hashlib.sha256(data).hexdigest(),
                     content_b64=base64.b64encode(data).decode())
        for attempt in range(3):
            try:
                rpc(self.host,self.config,'write_file',payload,timeout_s=1)
                break
            except RemoteError as exc:
                message=str(exc)
                sharing_conflict=('PermissionError' in message and 'command.json' in message
                                  and re.search(r'\[WinError (?:5|32|33)\]',message) is not None)
                if not sharing_conflict or attempt==2:raise
                # Same command/sequence is idempotent. Network/auth failures
                # are not retried; these Windows replacement races are brief.
                time.sleep(.01)
        return self.seq

    def command_async(self,mode,args=None,*,cancelled=None,next_round=False):
        """Bounded RPC off the fixed-clock sampler, with one command in flight."""
        with self.async_command_lock:
            if self.async_command_thread is not None and self.async_command_thread.is_alive():
                raise RuntimeError('paired_command_already_in_flight')
            future=Future()
            expected_round=self.round
            def dispatch():
                if not future.set_running_or_notify_cancel():return
                try:
                    if cancelled is None:
                        value=(self.command(mode,args,next_round=True) if next_round else self.command(mode,args))
                    else:
                        # Check under the same lock which allocates seq and
                        # writes the file. This cannot retract an RPC already
                        # in flight; a later stop has a higher sequence.
                        with self.command_lock:
                            if (cancelled() or self.closing or self.stop_event.is_set()
                                    or self.round!=expected_round):
                                raise RuntimeError('paired_async_command_cancelled_before_write')
                            value=self._command_locked(mode,args,next_round=next_round)
                    future.set_result(value)
                except BaseException as exc:future.set_exception(exc)
            self.async_command_future=future
            self.async_command_thread=threading.Thread(target=dispatch,name='paired_async_command',daemon=True)
            self.async_command_thread.start()
            return future

    def reached(self,seq,phases):
        self.check();s=self.latest
        return s is not None and s['last_processed_seq']>=seq and s['phase'] in phases

    def close(self):
        self.closing=True
        result={}
        if self.process:
            try:
                seq=self.command('stop')
                # Let the running worker acknowledge its explicit stop before
                # the server revokes the lease. Timeout still revokes below.
                deadline=time.perf_counter()+.75
                with self.condition:
                    while not (self.latest and self.latest.get('last_processed_seq',0)>=seq
                               and self.latest.get('phase')=='stopped'):
                        remaining=deadline-time.perf_counter()
                        if remaining<=0 or self.error:break
                        self.condition.wait(remaining)
                    result['stop_acknowledged']=bool(self.latest and self.latest.get('last_processed_seq',0)>=seq
                                                      and self.latest.get('phase')=='stopped')
            except Exception as exc:result['command_error']=repr(exc)
            if self.renewer:self.renewer.stop()
            try:result['process']=rpc(self.host,self.config,'stop_process',dict(process_id=self.process['process_id'],reason='coordinator_scope_end',grace_s=6),timeout_s=14)
            except Exception as exc:result['stop_error']=repr(exc)
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=2)
        command_thread=self.async_command_thread
        if command_thread is not None:
            command_thread.join(timeout=1.25)
            result['async_command_thread_joined']=not command_thread.is_alive()
            result['inflight_network_write_retraction_claimed']=False
        return result
