"""Bounded two-node P0 coordinator; holds/renews both leases and collects evidence."""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from pvpbot2.roll_light_probe import compact_p0_console
from node_link import verified_link
from pvpbot.remote.client import rpc,push_file,pull_file,RemoteProcessLeaseRenewer
from pvpbot.control.control_lease import ControlLeaseRenewer


SPRINT_ROLL_RETAP_GAPS = (.010, .020)


def _normalize_sprint_roll_retap_gap(value, *, has_sprint_roll):
    if value is None:
        return None
    if not has_sprint_roll:
        raise ValueError("--retap-gap-s requires --local sprint_roll --remote release")
    if not math.isfinite(value) or not any(abs(value - allowed) <= 1e-12
                                            for allowed in SPRINT_ROLL_RETAP_GAPS):
        raise ValueError("--retap-gap-s must be exactly .010 or .020")
    return next(allowed for allowed in SPRINT_ROLL_RETAP_GAPS
                if abs(value - allowed) <= 1e-12)


def _retap_gap_worker_argument(*, mode, retap_gap_s):
    """Forward the A/B setting only to the local sprint_roll worker."""
    if mode == 'sprint_roll' and retap_gap_s is not None:
        return ['--retap-gap-s',str(retap_gap_s)]
    return []


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--local',default='release')
    p.add_argument('--remote',default='release')
    p.add_argument('--seconds',type=float,default=None)
    p.add_argument('--tactic',type=int,default=2)
    p.add_argument('--script-key',choices=['guard','heavy','jump','two_hand_left','two_hand_right'],default=None,
                   help='two_hand_right is physical E+RMB through the remote script scheduler')
    p.add_argument('--script-duration-s',type=float,default=.03)
    p.add_argument('--direction',type=int,default=0)
    p.add_argument('--direction-hold-s',type=float,default=None)
    p.add_argument('--second-roll-phase-s',type=float,default=.30,
                   help='roll_buffer only: target observed phase of its single second-roll request')
    p.add_argument('--light-roll-phase-s',type=float,default=None,
                   help='roll_light only, required: one Light at this phase in the first reliable forward roll')
    p.add_argument('--roll-light-phase-s',type=float,default=None,
                   help='light_roll only, required: one Roll at this phase of the initial 27032000 Light')
    p.add_argument('--followup-light-delay-s',type=float,default=None,
                   help='light_roll only: optional one Light after Roll submit; actual physical delay is evidence, not assumed')
    p.add_argument('--retap-gap-s',type=float,default=None,
                   help='sprint_roll only: explicit Space release-to-repress gap, exactly .010 or .020 s')
    p.add_argument('--reverse-roll',action='store_true',help='P0 sprint_roll only: W run then S Roll')
    p.add_argument('--sprint-stop-backroll',action='store_true',help='P0 only: six actual 10022200 source -> S Roll trials')
    p.add_argument('--capture',action='store_true')
    p.add_argument('--os-key-trace',action='store_true')
    p.add_argument('--name',required=True)
    args=p.parse_args()
    if args.sprint_stop_backroll:
        if (args.local!='sprint_roll' or args.remote!='release' or args.reverse_roll
                or args.retap_gap_s!=.010 or args.seconds!=40):
            p.error('--sprint-stop-backroll requires local sprint_roll / remote release, seconds40, retap .010, no reverse-roll')
        if (ROOT/'runs/STOP').exists():p.error('STOP exists; sprint-stop-backroll forbidden')
    if args.reverse_roll and (args.local!='sprint_roll' or args.remote!='release' or args.retap_gap_s is None):
        p.error('--reverse-roll requires local sprint_roll / remote release and explicit retap-gap-s')
    if args.script_key is not None and (args.remote!='pulse' or args.local!='release'
            or args.tactic!=0 or args.direction!=0 or args.seconds is None
            or not math.isfinite(args.seconds) or not 2<=args.seconds<=10):
        p.error('--script-key requires remote pulse/local release, tactic/direction 0, seconds [2,10]')
    if (not math.isfinite(args.script_duration_s) or not .005<=args.script_duration_s<=2
            or args.script_key!='heavy' and args.script_duration_s!=.03):
        p.error('only a heavy script pulse may override .03s; duration must be in [.005,2]')
    has_roll_buffer='roll_buffer' in (args.local,args.remote)
    has_roll_light='roll_light' in (args.local,args.remote)
    has_light_roll='light_roll' in (args.local,args.remote)
    has_sprint_light='sprint_light' in (args.local,args.remote)
    has_sprint_neutral='sprint_neutral_roll' in (args.local,args.remote)
    if has_sprint_neutral:
        if (ROOT/'runs/STOP').exists():p.error('STOP exists')
        if args.local!='sprint_neutral_roll' or args.remote!='release' or args.seconds!=40 or args.direction_hold_s is not None:
            p.error('sprint_neutral_roll requires local sprint_neutral_roll / remote release and seconds40')
        args.os_key_trace=True
    has_sprint_turn='sprint_turn' in (args.local,args.remote)
    if has_sprint_turn:
        if (ROOT/'runs/STOP').exists():p.error('STOP exists')
        if args.local!='sprint_turn' or args.remote!='release' or args.seconds!=120 or args.direction_hold_s is not None:
            p.error('sprint_turn requires local sprint_turn / remote release and seconds 120')
        args.os_key_trace=True
    has_sprint_roll='sprint_roll' in (args.local,args.remote)
    try:
        args.retap_gap_s=_normalize_sprint_roll_retap_gap(args.retap_gap_s,
                                                           has_sprint_roll=has_sprint_roll)
    except ValueError as exc:
        p.error(str(exc))
    has_hold_dwell='hold_dwell' in (args.local,args.remote)
    if args.seconds is None:args.seconds=20 if has_hold_dwell else 35 if has_sprint_light or has_sprint_roll else 6 if has_roll_light or has_light_roll else 3 if has_roll_buffer else 12
    if has_hold_dwell:
        if (ROOT/'runs/STOP').exists():p.error('STOP exists; hold_dwell probe forbidden')
        if (args.local!='hold_dwell' or args.remote!='release' or not math.isfinite(args.seconds)
                or not 15<=args.seconds<=20 or args.direction_hold_s is not None
                or args.tactic!=0 or args.direction!=1):
            p.error('hold_dwell requires --local hold_dwell --remote release, seconds [15,20], --tactic 0 --direction 1, no direction override')
        from pvpbot2.hold_dwell_probe import HoldDwellProbe
        HoldDwellProbe.preflight()  # Before pairing, sync or either process start.
        args.os_key_trace=True
    if has_sprint_light:
        if (args.local!='sprint_light' or args.remote!='release' or not math.isfinite(args.seconds)
                or not 15<=args.seconds<=40 or args.direction_hold_s is not None):
            p.error('sprint_light requires --local sprint_light --remote release, --seconds in [15,40], no direction-hold override')
        args.os_key_trace=True
    if has_sprint_roll:
        if (args.local!='sprint_roll' or args.remote!='release' or not math.isfinite(args.seconds)
                or not 20<=args.seconds<=40 or args.direction_hold_s is not None
                or args.tactic!=2 or args.direction!=0):
            p.error('sprint_roll requires --local sprint_roll --remote release, --seconds in [20,40], default tactic 2/direction 0, no direction-hold override')
        args.os_key_trace=True
    if has_roll_buffer and (not math.isfinite(args.seconds) or not 3<=args.seconds<=10
            or not math.isfinite(args.second_roll_phase_s) or not 0<=args.second_roll_phase_s<=1.5):
        p.error('roll_buffer requires --seconds in [3,10] and --second-roll-phase-s in [0,1.5]')
    if has_roll_light:
        if (not math.isfinite(args.seconds) or not 3<=args.seconds<=10
                or args.light_roll_phase_s is None or not math.isfinite(args.light_roll_phase_s)
                or not 0<=args.light_roll_phase_s<=1.5
                or args.direction_hold_s is not None and args.direction_hold_s!=.100):
            p.error('roll_light requires --seconds in [3,10], explicit --light-roll-phase-s in [0,1.5], and fixed 0.100s direction hold')
        args.os_key_trace=True
    elif args.light_roll_phase_s is not None:
        p.error('--light-roll-phase-s requires a roll_light worker')
    if has_light_roll:
        if (not math.isfinite(args.seconds) or not 3<=args.seconds<=10
                or args.roll_light_phase_s is None or not math.isfinite(args.roll_light_phase_s)
                or not 0<=args.roll_light_phase_s<=1.5
                or args.direction_hold_s is not None and args.direction_hold_s!=.100
                or args.followup_light_delay_s is not None and
                   (not math.isfinite(args.followup_light_delay_s) or not .05<=args.followup_light_delay_s<=.5)):
            p.error('light_roll requires --seconds in [3,10], explicit --roll-light-phase-s in [0,1.5], fixed .100s direction hold, optional followup delay in [.05,.5]')
        args.os_key_trace=True
    elif args.roll_light_phase_s is not None or args.followup_light_delay_s is not None:
        p.error('--roll-light-phase-s/--followup-light-delay-s require a light_roll worker')
    host,cfg,identity=verified_link()
    folder=ROOT/'runs/p0'/args.name
    if folder.exists():raise RuntimeError('Use a new evidence directory')
    folder.mkdir(parents=True)
    for rel in ['pvpbot2/input_runtime.py','pvpbot2/live_io.py','pvpbot2/hp_micro.py','pvpbot2/async_line_writer.py','pvpbot2/stage_timing.py','pvpbot2/window_focus.py','pvpbot2/roll_light_probe.py','pvpbot2/light_roll_probe.py','pvpbot2/sprint_light_probe.py','pvpbot2/sprint_roll_probe.py','pvpbot2/sprint_stop_backroll_probe.py','pvpbot2/sprint_neutral_roll_probe.py','pvpbot2/roll_primitive.py','pvpbot2/sprint_turn_probe.py','pvpbot2/sprint_turn_guard.py','pvpbot2/defense_cadence.py','pvpbot2/hold_dwell_probe.py','pvpbot/capture/screen.py','scripts/record_video.py',
                'pvpbot/control/hard_rules.py','pvpbot/control/control_lease.py','scripts/p0_worker.py']:
        push_file(ROOT,host,cfg,ROOT/rel)
    for rel in ['pvpbot2/maintenance_input.py']:
        if (ROOT/rel).exists():push_file(ROOT,host,cfg,ROOT/rel)
    def worker_args(mode,which):
        values=[mode,'--output',f'runs/p0/{args.name}/{which}','--seconds',str(args.seconds),
                '--tactic',str(args.tactic),'--direction',str(args.direction)]
        if args.capture:values.append('--capture')
        if mode=='pulse' and args.script_key is not None:values.extend(['--script-key',args.script_key,'--script-duration-s',str(args.script_duration_s)])
        if args.os_key_trace:values.append('--os-key-trace')
        if args.direction_hold_s is not None:values.extend(['--direction-hold-s',str(args.direction_hold_s)])
        if mode=='roll_buffer':values.extend(['--second-roll-phase-s',str(args.second_roll_phase_s)])
        if mode=='roll_light':values.extend(['--light-roll-phase-s',str(args.light_roll_phase_s)])
        if mode=='light_roll':
            values.extend(['--roll-light-phase-s',str(args.roll_light_phase_s)])
            if args.followup_light_delay_s is not None:values.extend(['--followup-light-delay-s',str(args.followup_light_delay_s)])
        values.extend(_retap_gap_worker_argument(mode=mode,retap_gap_s=args.retap_gap_s))
        if mode=='sprint_roll' and args.reverse_roll:values.append('--reverse-roll')
        if mode=='sprint_roll' and args.sprint_stop_backroll:values.append('--sprint-stop-backroll')
        return values
    lease_id=uuid.uuid4().hex;lease_path=folder/'local_lease.json'
    local_lease=ControlLeaseRenewer(lease_path,lease_id=lease_id,ttl_s=3)
    remote_lease=None;remote=None;local=None;log=None
    summary=dict(name=args.name,started_wall=time.time(),local_mode=args.local,remote_mode=args.remote,
                 os_key_trace=args.os_key_trace)
    if has_roll_buffer:summary['roll_buffer']=dict(second_roll_phase_s=args.second_roll_phase_s,
        direction_hold_s=.100,seconds=args.seconds,diagnostic_only=True,changes_training_mask=False)
    if has_roll_light:summary['roll_light']=dict(light_roll_phase_s=args.light_roll_phase_s,
        direction_hold_s=.100,seconds=args.seconds,diagnostic_only=True,optimizer_steps=0,
        os_key_trace_required=True,changes_training_mask=False)
    if has_light_roll:summary['light_roll']=dict(roll_light_phase_s=args.roll_light_phase_s,
        followup_light_delay_s=args.followup_light_delay_s,followup_clock='Roll submit; actual key delay separately recorded',
        direction_hold_s=.100,seconds=args.seconds,diagnostic_only=True,optimizer_steps=0,
        os_key_trace_required=True,changes_training_mask=False)
    if has_sprint_light:summary['sprint_light']=dict(attempts=3,actual_space_hold_minimum_s=1.25,
        release_then_new_observation_before_light=True,seconds=args.seconds,
        diagnostic_only=True,optimizer_steps=0,os_key_trace_required=True,changes_training_mask=False)
    if has_sprint_roll:summary['sprint_roll']=dict(attempts=4,actual_space_hold_minimum_s=1.4,
        requested_action=[3 if args.reverse_roll else 1,0,1],expected_roll_animation_id=(None if args.retap_gap_s is not None else 27110),requires_own_idle_recovery=True,
        passive_peer_animation_ids=[10000000,10026020,10026030,2000000,2026020,2026030],seconds=args.seconds,
        diagnostic_only=True,optimizer_steps=0,os_key_trace_required=True,Light_sent=False,
        changes_training_mask=False,retap_gap_s=args.retap_gap_s if args.retap_gap_s is not None else .010,
        retap_gap_requested_explicitly=args.retap_gap_s is not None,
        allowed_retap_gap_s=list(SPRINT_ROLL_RETAP_GAPS),
        acceptance_profile=('explicit_reverse_roll_family_v1' if args.reverse_roll else 'explicit_retap_gap_roll_family_27110_27113_v1'
                            if args.retap_gap_s is not None else 'fixed_forward_27110_only_v1'),
        accepted_roll_animation_ids=([27110,27111,27112,27113] if args.retap_gap_s is not None else [27110]),
        confirmation_timeout_s=(.35 if args.retap_gap_s is not None else None),
        retap_gap_evidence='local result sprint_roll_retap_gap plus local input_events.jsonl and os_keys.jsonl')
    if args.sprint_stop_backroll:
        from pvpbot2.sprint_stop_backroll_probe import SprintStopBackrollProbe
        summary['sprint_roll'].update(attempts=6,requested_action=None,
            requested_actions_by_trial=[[d,0,1] for d in SprintStopBackrollProbe.ROLL_DIRECTIONS],
            required_source_animation_id=10022200,required_source_held=['space'],
            direction_phase_plan=SprintStopBackrollProbe.direction_phase_plan(),
            acceptance_profile=SprintStopBackrollProbe.ACCEPTANCE_PROFILE,
            confirmation_timeout_s=SprintStopBackrollProbe.CONFIRMATION_TIMEOUT_S,
            stop_observation_timeout_s=SprintStopBackrollProbe.STOP_WAIT_S,
            missing_target_aborts_without_RUN_substitution=True)
    if has_hold_dwell:summary['hold_dwell']=dict(attempts=3,seconds=args.seconds,
        cadence=HoldDwellProbe.preflight(),third_case='short_hold_then_existing_runtime_stop',
        diagnostic_only=True,optimizer_steps=0,os_key_trace_required=True,Light_sent=False,Roll_live_tested=False)
    try:
        remote=rpc(host,cfg,'start_process',dict(script='scripts/p0_worker.py',args=worker_args(args.remote,'remote'),
                   control_lease_ttl_s=5,operation_id='p0-'+args.name))
        remote_lease=RemoteProcessLeaseRenewer(host,cfg,remote);remote_lease.start()
        local_lease.start()
        env=os.environ.copy();env.update(PVPBOT_CONTROL_LEASE_FILE=str(lease_path),PVPBOT_CONTROL_LEASE_ID=lease_id,
                                        PVPBOT_CONTROL_LEASE_TTL_S='3',PYTHONIOENCODING='utf-8')
        log=(folder/'local_stdout.log').open('w',encoding='utf-8')
        local=subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'),str(ROOT/'scripts/p0_worker.py'),*worker_args(args.local,'local')],
                               cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        (folder/'processes.json').write_text(json.dumps(dict(local_pid=local.pid,remote=remote),indent=2),encoding='utf-8')
        deadline=time.monotonic()+args.seconds+20
        while time.monotonic()<deadline:
            status=rpc(host,cfg,'processes',{'process_id':remote['process_id']},timeout_s=3)
            rows=status.get('processes',[])
            remote_row=next((r for r in rows if r['process_id']==remote['process_id']),None)
            if remote_row is None:raise RuntimeError('remote process disappeared')
            if local.poll() is not None and local.returncode!=0:raise RuntimeError('local worker failed')
            if not remote_row['running'] and remote_row['exit_code']!=0:raise RuntimeError('remote worker failed')
            if local.poll() is not None and not remote_row['running']:break
            if (ROOT/'runs/STOP').exists():raise RuntimeError('user stop file')
            if remote_row['running']:remote_lease.raise_if_failed()
            time.sleep(.2)
        else:raise TimeoutError('bounded P0 workers did not finish')
        summary['complete']=True
    except BaseException as exc:
        summary.update(complete=False,error=repr(exc))
    finally:
        if local is not None and local.poll() is None:
            (folder/'local/STOP').touch()
        local_lease.stop(revoke=True)
        if remote_lease:remote_lease.stop()
        if remote:
            try:
                summary['remote_stop']=rpc(host,cfg,'stop_process',{'process_id':remote['process_id'],'reason':'p0_pair_scope_end'},timeout_s=10)
            except Exception as exc:summary['remote_stop_error']=repr(exc)
        if local is not None:
            try:local.wait(timeout=8)
            except subprocess.TimeoutExpired:summary['local_stop_error']='process did not exit within 8s; lease revoked'
        if log:log.close()
        if remote:
            evidence_files=['result.json','samples.jsonl','input_events.jsonl','video_index.jsonl','review.mp4']
            if args.os_key_trace:evidence_files.append('os_keys.jsonl')
            if args.remote=='roll_buffer':evidence_files.append('roll_buffer.json')
            if args.remote=='roll_light':evidence_files.append('roll_light.json')
            if args.remote=='light_roll':evidence_files.append('light_roll.json')
            for name in evidence_files:
                try:pull_file(ROOT,host,cfg,f'runs/p0/{args.name}/remote/{name}',folder/'remote'/name)
                except Exception as exc:
                    if name in ('result.json','samples.jsonl','os_keys.jsonl','roll_buffer.json','roll_light.json','light_roll.json'):summary.setdefault('pull_errors',{})[name]=repr(exc)
        for side in ['local','remote']:
            path=folder/side/'result.json'
            if path.exists():
                value=json.loads(path.read_text(encoding='utf-8'))
                summary[side]={k:v for k,v in value.items() if k not in ['input_events','final_sample','traceback']}
        summary['ended_wall']=time.time()
        (folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(compact_p0_console(summary),ensure_ascii=True,indent=2))
    if not summary.get('complete'):raise SystemExit(1)


if __name__=='__main__':main()
