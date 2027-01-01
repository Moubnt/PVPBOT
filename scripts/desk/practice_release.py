"""Confirm idle game controls after a physical player was holding a key at shutdown."""
import base64
import hashlib
import json
import math
import time
import uuid


def recheck(root,peer,call,rid,row,result,process,*,status_sha256,human_gap_exit=False):
    from pvpbot.remote.protocol import load_link_config
    from pvpbot.remote.client import push_file
    def verified(path):
        data=call('read_file',dict(path=path))
        raw=base64.b64decode(data['content_b64'])
        if hashlib.sha256(raw).hexdigest()!=data['sha256']:
            raise RuntimeError('invalid peer receipt')
        return json.loads(raw)
    final=verified(f'runs/{rid}/partner/result.json')
    state=final['runtime']
    phase='external_interrupt' if human_gap_exit else 'stopped'
    if human_gap_exit and (final.get('error') not in ('observation_external_interruption',
            'finite_life_observation:counter_life:hp_micro_incomplete_window')
            or final.get('error')!=row.get('error')
            or state.get('fault_reason')!=final['error'] or row.get('node_id')!='partner'
            or type(row.get('round_id')) is not int or row['round_id']<0
            or type(final.get('round_id')) is not int or final['round_id']!=row['round_id']
            or final.get('node_id')!='partner' or process.get('running') is not False
            or process.get('forced') is not False or '--human-controlled' not in process.get('args',[])):
        raise RuntimeError('unverified interrupted human worker')
    if not (final['run_id']==rid and final['phase']==phase and final['os_keys_verified'] is True
            and final['maintenance_disabled'] is True and final['inputs_disabled'] is True
            and state['enabled'] is False and state['held']==[] and state['pending']=={}
            and final['os_keys']==row['os_keys'] and (human_gap_exit or not final.get('error'))
            and not final.get('worker_exit_error') and not final.get('status_publication_error')):
        raise RuntimeError('peer_final_result_not_released')
    token=uuid.uuid4().hex
    script='scripts/probe_practice_idle.py'
    push_file(root,peer['host'],load_link_config(root),root/script)
    task=call('start_process',dict(script=script,args=[token,rid],operation_id=token,control_lease_ttl_s=0))
    limit=time.monotonic()+11
    while True:
        job,=call('processes',dict(process_id=task['process_id']))['processes']
        if not job['running']:
            break
        if time.monotonic()>=limit:
            raise TimeoutError('peer idle check timed out')
        time.sleep(.2)
    if job['exit_code']!=0:
        raise RuntimeError('peer game controls are still in use')
    proof=verified(f'runs/practice_idle/{token}.json')
    quiet=proof.get('quiet_seconds')
    if (proof.get('token')!=token or proof.get('run_id')!=rid or proof.get('os_keys')!=[]
            or proof.get('status_sha256')!=status_sha256
            or type(quiet) not in (float,int) or not .4<=quiet<math.inf):
        raise RuntimeError('missing fresh idle proof')
    return dict(result,run_id=rid,phase=phase,runtime={k:state[k] for k in ('enabled','held','pending')},
                maintenance_disabled=True,os_keys=proof['os_keys'],worker_exit_os_keys=row['os_keys'],
                idle_recheck=proof,managed_process_id=process['process_id'],clean_lease_exit_verified=not human_gap_exit)
