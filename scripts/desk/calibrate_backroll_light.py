"""Measure a single physical Light during a locked 27111 backroll, with a passive partner."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from pvpbot2 import training_desk as desk
from pvpbot2.input_runtime import ActionRequest, WindowsControlMutex
from pvpbot2.roll_light_probe import RollLightProbe
from p0_worker import OSKeyTrace


def signature(row):
    s = row['slots'][0]
    return dict(seq=row['sequence'], t=s['sample_ended'], body=s['animation_internal_id'],
        phase=s['animation_elapsed_seconds'], clock=s['animation_clock_observed'],
        a=s['animation_a'], b=s['animation_b'], held=row['input']['held'],
        own_hp=s['hp'], peer_hp=row['slots'][1]['hp'], position=[s['position_x'], s['position_z']])


def cases():
    # Core center repeats, one no-Light negative control, then early/late boundaries.
    for target, space, direction in [
            (.35,False,3),(.35,True,3),(.35,False,3),(.35,True,3),(None,False,3),
            (.15,False,3),(.25,False,3),(.30,False,3),(.333,False,3),(.40,False,3),
            (.48,False,3),(.60,False,3),(.72,False,3),(.85,False,3),
            (.35,False,0),(.35,False,6),(.35,False,7),(.016,False,3),
            (.05,False,3),(.10,False,3),(.95,False,3),(1.1,False,3)]:
        yield dict(target=target, space=space, light_direction=direction)


def do_trial(b, index, case):
    b.defense_mode=True
    b.defense_start_distance=4.
    b._prepare()
    def fresh_idle():
        row=b.local.row
        s=row['slots'][0]
        clock=RollLightProbe._clock(s,time.perf_counter())
        return (clock is not None and clock[0]==10000000 and not row['external_gap']
                and s['lock_target_handle']==row['slots'][1]['local_id']
                and s.get('locked') and s.get('lock_target_observed')
                and 0<s['stamina_raw']<=s['max_stamina'] and s['stamina_raw']>=.9*s['max_stamina'])
    b._wait(fresh_idle,12)
    row=b.local.row
    # Reuse the existing probe's guard for fresh, correctly locked living pairs.
    guard=RollLightProbe(row,now=time.perf_counter(),light_phase_s=case['target'] or 0.)
    trace=[]
    commands=[]
    prefix=f'backroll-{index:02d}'
    def act(tag,direction,sprint,tactic):
        request_id=prefix+'-'+tag
        before=time.perf_counter()
        b.local.runtime.submit(ActionRequest(request_id,direction,sprint,tactic,'backroll_calibration_only'))
        commands.append(dict(id=request_id,source=signature(row),request=[direction,sprint,tactic],
                             submit_start=before,submit_end=time.perf_counter()))
    b.local.resume()
    b.local.sampler.mode='backroll_mapping_no_learning'
    began=row['read_ended']
    act('walk',3,0,0)
    rolled=pressed=light=exited=False
    last=None
    seen=False
    try:
        while True:
            row=b._tick(strict=True)
            f=signature(row)
            trace.append(f)
            guard._valid_pair(row)
            if tuple(s['local_id'] for s in row['slots'])!=guard._identities:
                raise RuntimeError('character identities changed')
            if not row['slots'][0]['locked'] or row['slots'][0]['lock_target_handle']!=row['slots'][1]['local_id']:
                raise RuntimeError('host lost opponent lock')
            now=f['t'];elapsed=now-began
            current=guard._clock(row['slots'][0],time.perf_counter())
            if not rolled and elapsed>=.10:
                act('roll',3,0,1);rolled=True
            elif rolled and current and current[0]==27111 and not exited:
                phase=current[1]
                if last is not None and phase<last-.025:
                    raise RuntimeError('27111 restarted')
                seen=True;last=phase
                if case['space'] and not pressed and phase>=case['target']-.035:
                    act('repress-space',3,1,0);pressed=True
                elif (case['target'] is not None and not light and phase>=case['target']-.0001
                      and (not case['space'] or pressed)):
                    act('light',case['light_direction'],case.get('light_sprint',0),2);light=True
            elif seen and current and current[0]!=27111:
                exited=True
            if elapsed>=2.15:break
    finally:
        b.local.pause()
    return dict(index=index,case=case,commands=commands,trace=trace,
                observed_backroll=seen,submitted_light=light,policy_updates=0)


def json_lines(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def analyze(trial, keys, os_trace):
    trace=trial['trace']; idx=trial['index']; prefix=f'backroll-{idx:02d}-'
    events=[e for e in keys if str(e.get('request_id','')).startswith(prefix) and e.get('event')=='key_event']
    trial['physical_keys']=events
    down=[e for e in events if e['key']=='light' and e['operation']=='press']
    if not down:return dict(result='no_light',physical_light_count=0,
        rolling_light_observed=any(f['clock'] and f['body']==27032300 for f in trace))
    if len(down)!=1:raise RuntimeError('unexpected second mouse-down')
    edge=down[0]['key_started_at'];end=edge+down[0]['backend_call_seconds']
    os_sample=next((s for s in os_trace if edge<=s['read_ended']<=end+.05 and 'light' in s['os_down']),None)
    before=[f for f in trace if f['t']<=edge]
    after=[f for f in trace if f['t']>=end]
    if not before or not after:raise RuntimeError('physical mouse down outside captured samples')
    left,right=before[-1],after[0]
    valid=(os_sample is not None and left['clock'] and right['clock'] and left['body']==right['body']==27111
           and right['t']-left['t']<=.075 and right['phase']>=left['phase']-.001)
    next_body=next((f for f in after if f['clock'] and f['body']!=27111),None)
    first_roll=next((f for f in after if f['clock'] and f['body']==27032300),None)
    first_a=next((f for f in after if f['a']==27032300),None)
    first_b=next((f for f in after if f['b']==27032300),None)
    result=('unverified_mouse_phase' if not valid else 'rolling_light' if next_body and next_body['body']==27032300
            else 'other_response' if next_body else 'unresolved')
    return dict(result=result,physical_light_count=1,mouse_call_s=[edge,end],os_mouse_down=os_sample,
        phase_observations=[left,right],first_observed_response=next_body,rolling_light=first_roll,
        first_a=first_a,first_b=first_b,min_peer_hp_after=min(f['peer_hp'] for f in after),
        start_peer_hp=trace[0]['peer_hp'],peer_hit= min(f['peer_hp'] for f in after)<trace[0]['peer_hp'])


def run(handoff, previous, output, plan):
    from pvpbot2.live_env import LiveBackend
    import win32api
    co=desk.Coordinator(print)
    co.guard()
    prior=desk.read(handoff)
    if prior.get('completed',0)<1 or output.exists() or not output.is_relative_to(ROOT/'runs'):
        raise ValueError('requires settled handoff and a fresh evidence folder')
    if desk.selected_weapons()!=[desk.MIRROR,desk.MIRROR]:
        raise ValueError('requires flame thrust mirror')
    ctl=desk.legacy()
    ctl.assert_no_local_controller()
    ctl.assert_local_release(previous)
    if (previous/'roll_light.json').is_file():
        previous_release=desk.read(previous/'roll_light.json')
        pre_peer=ctl.authenticated_peer(run_id=previous_release['run_id'])
    else:
        pre_peer=ctl.authenticated_peer(previous)
    config=ROOT/'runs/training_desk/mod203_assets/equipment.json'
    binding=desk.read(config)
    if binding['self_light_animation']!=27032000 or binding['configuration_id']!='mirror_f27_resource300':
        raise ValueError('unrecognized weapon animation binding')
    rid='backroll_light_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    b=LiveBackend(ROOT,output,rid,stage='A_roll',a_opponent_style='defense_random_light',
                  capture=True,control_period_s=1/30,max_gap_s=.075)
    result=dict(run_id=rid,handoff=prior,previous=str(previous),pre_peer=pre_peer,weapon=binding,
        weapon_file_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        reference=dict(human_round=4,sequence=5126,input_at=67337.8413472,
            prior_space_press=67337.8130669,phase_bracket=[.3499986,.3833318]),
        actor='diagnostic_physical_inputs',policy_updates=0,trials=[])
    oskeys={'s':83,'a':65,'d':68,'w':87,'space':32,'light':1,'guard':2}
    os_trace=OSKeyTrace(output/'os_keys.jsonl',lambda:[k for k,v in oskeys.items() if win32api.GetAsyncKeyState(v)&0x8000])
    try:
        b.start()
        if [s['name'] for s in b.local.row['slots']]!=[binding['enemy_name'],binding['self_name']]:
            raise RuntimeError('wrong host/peer role binding')
        os_trace.start()
        for i,case in enumerate(plan):
            co.guard()
            trial=do_trial(b,i,case)
            result['trials'].append(trial)
            desk.save(output/'progress.json',dict(completed=len(result['trials']),case=case,
                observed_backroll=trial['observed_backroll'],light=trial['submitted_light']))
    except BaseException as exc:
        result['error']=str(exc)
        raise
    finally:
        try:b.close()
        finally:
            if os_trace._thread:os_trace.stop()
            desk.save(output/'roll_light.json',result)
            if b.local and b.local.owned is False:
                ctl.assert_local_release(output)
                result['released_host']=b.local.runtime.snapshot()
                result['released_peer']=ctl.authenticated_peer(run_id=rid)
                keys=json_lines(output/'learner/input_events.jsonl')
                obs=json_lines(output/'os_keys.jsonl') if (output/'os_keys.jsonl').is_file() else []
                for t in result['trials']:t['outcome']=analyze(t,keys,obs)
                desk.save(output/'roll_light.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('handoff','previous','output'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--limit',type=int,default=22)
    parser.add_argument('--refine',type=float,nargs='+',help='Repeat selected S+Light phases without a sprint request')
    parser.add_argument('--held-space-directions',type=int,nargs='+',choices=(0,3,6,7),
        help='Repress Space with S before .35, keep Space and change to these directions at R1')
    parser.add_argument('--held-space-phase',type=float,default=.35)
    parser.add_argument('--source-up-sprint-matrix',action='store_true',
        help='When Space is already up, combine each of keep/hold/release with S+R1 at each target')
    args=parser.parse_args()
    plan=list(cases())[args.start:args.start+args.limit]
    if args.refine:
        if any(not math.isfinite(p) or not 0<=p<=1.5 for p in args.refine):parser.error('invalid phase')
        plan=[dict(target=p,space=False,light_direction=3) for p in args.refine]
    if args.held_space_directions:
        if args.refine:parser.error('choose one test plan')
        if not .10<=args.held_space_phase<=.70:parser.error('held-Space target outside measurement plan')
        plan=[dict(target=args.held_space_phase,space=True,light_direction=d) for d in args.held_space_directions]
    if args.source_up_sprint_matrix:
        if args.held_space_directions:parser.error('held and released Space sources differ')
        phases=args.refine if args.refine else (.30,.35,.50)
        plan=[dict(target=p,space=False,light_direction=3,light_sprint=s) for p in phases for s in (0,1,2)]
    if not plan:parser.error('trial plan is empty')
    mutex=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    mutex.acquire()
    try:run(args.handoff.resolve(),args.previous.resolve(),args.output.resolve(),plan)
    finally:mutex.close()
