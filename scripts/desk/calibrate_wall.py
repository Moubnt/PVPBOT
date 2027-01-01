"""Finite paired, movement-only wall survey. Leaves the sparring character at the surveyed edge."""
import argparse
from collections import deque
from datetime import datetime,timezone
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk
from pvpbot2.input_runtime import ActionRequest,WindowsControlMutex
from pvpbot2.live_env import LiveBackend

RUN={10020210,2020210}
WALK={10020000,10020001,10020002,10020003,10020010,10020011,10020012,10020013,
      10020100,10020101,10020102,10020103,10020110,10020111,10020112,10020113}


def position(slot):
    return (slot['position_x'],slot['position_z'])


def state(backend,row,baseline):
    actors=row['slots'][:2]
    hp=[s['hp'] for s in actors]
    if (len(actors)!=2 or not all(s['valid'] and s['hp']>0 for s in actors)
            or [s['local_id'] for s in actors]!=baseline['ids'] or hp!=baseline['hp']):
        raise RuntimeError('roles, observations or health changed during paired survey')
    xy=[position(s) for s in actors]
    if not all(math.isfinite(v) for p in xy for v in p):raise ValueError('invalid survey coordinate')
    peer=backend.partner.latest or {}
    other=(peer.get('latest_observation') or {}).get('slots') or []
    for pair in (actors,other):
        if (len(pair)<2 or not pair[0].get('lock_target_observed') or not pair[0].get('locked')
                or pair[0].get('lock_target_handle')!=pair[1]['local_id']):
            raise RuntimeError('correct local and peer locks required for directed wall approach')
    return dict(t=row['read_ended'],seq=row['sequence'],own=xy[0],peer=xy[1],
                body=actors[1].get('animation_internal_id') if actors[1].get('animation_clock_observed') else None,
                held=(peer.get('runtime') or {}).get('held',[]),gap=math.dist(*xy))


def leg(b,baseline,name,direction,*,distance=None,cutoff=32):
    """The learner follows from behind; all inputs are maintenance-only and neither side attacks."""
    weights=[1]*8;weights[direction-1]=10**9
    cfg=dict(initial_tactic_delay_s=[60.,60.],light_probability=0.,roll_probability=0.,
             run_probability=1. if distance is None else 0.,direction_weights=weights,
             stall_window_s=2.,move_interval_s=[.3,.3])
    # WorkerCore requires a ready barrier before it accepts a new opponent round.
    b._prepare(position=False)
    cmd=b.partner.command('opponent',dict(style='random_mobile_retreat_roll_v1',seed=265,
        duration_s=cutoff+3,tail_s=1.,allow_partial_hp=True,trial_id=b.run_id+':'+name,
        frozen_config=cfg),next_round=True)
    b._wait(lambda:b.partner.reached(cmd,{'opponent'}),5)
    b.local.resume()
    first=state(b,b.local.row,baseline)
    recent=deque()
    history=[]
    moving=0
    blocked=False
    while True:
        row=b._tick(strict=True)
        f=state(b,row,baseline);now=f['t']
        if now-first['t']>cutoff:raise TimeoutError('no measured endpoint on '+name)
        if f['gap']>18 or f['gap']<.9:raise RuntimeError('paired spacing lost during '+name)
        held=(row.get('input') or {}).get('held',[])
        follow=f['gap']>4.5 if distance is None else False
        sprint=(1 if f['gap']>6. else 0) if follow else (2 if 'space' in held else 0)
        # Facing one another reverses the lateral keys. Moving the observer
        # parallel keeps the next back heading comparable across contacts.
        host_direction={2:4,4:2}.get(direction,int(follow))
        b.local.runtime.submit(ActionRequest(f"{name}-{f['seq']}",host_direction,sprint,0,policy_version='wall_survey_only'))
        history.append(f)
        recent.append(f)
        while recent and now-recent[0]['t']>.9:recent.popleft()
        moved=math.dist(first['peer'],f['peer'])
        if f['body'] in RUN|WALK and moved>.8:moving+=1
        if distance is not None and moved>=distance and moving>=2:break
        key={2:'a',4:'d'}.get(direction)
        if (key and now-first['t']>1.5 and len(recent)>=10 and now-recent[0]['t']>=.75
                and all(key in x['held'] for x in recent)
                and max(math.dist(x['peer'],f['peer']) for x in recent)<.18):
            blocked=True
            break
        if (distance is None and moving>=5 and moved>1.1 and len(recent)>=10 and now-recent[0]['t']>=.75
                and min(x['gap'] for x in recent)>2.
                and all('s' in x['held'] and x['body'] in WALK|RUN for x in recent)
                and max(math.dist(x['peer'],f['peer']) for x in recent)<.18):
            break
    b.local.pause()
    seq=b.partner.command('idle')
    b._wait(lambda:b.partner.reached(seq,{'idle','terminal'}),5)
    end=state(b,b.local.row,baseline)
    return dict(name=name,direction=direction,source=first,contact=f,after_stop=end,
                sampled_motion_rows=moving,lateral_blocked=blocked,trace=history)


def line_fit(contacts):
    a,b,c=contacts
    span=math.dist(a,c)
    if min(math.dist(a,b),math.dist(b,c))<.5 or span<1.:raise ValueError('contact points too close')
    unit=((c[0]-a[0])/span,(c[1]-a[1])/span)
    normal=(-unit[1],unit[0])
    deviation=abs((b[0]-a[0])*normal[0]+(b[1]-a[1])*normal[1])
    if deviation>.25:raise ValueError('three contacts do not resolve one local boundary')
    return dict(origin=a,end=c,unit_tangent=unit,unit_normal=normal,span_m=span,deviation_m=deviation)


def point_fit(legs):
    points=[g['contact']['peer'] for g in legs]
    center=[sum(p[i] for p in points)/len(points) for i in (0,1)]
    spread=max(math.dist(a,b) for a in points for b in points)
    if spread>.5:raise ValueError('repeat approaches did not hit the same contact patch')
    vectors=[]
    for g in legs:
        a=g['source']['peer'];b=g['contact']['peer'];size=math.dist(a,b)
        if size<1.:raise ValueError('repeat approach lacks displacement')
        vectors.append([(b[i]-a[i])/size for i in (0,1)])
    v=[sum(p[i] for p in vectors) for i in (0,1)]
    n=math.hypot(*v)
    if n<.92*len(vectors):raise ValueError('repeat approaches did not share the same direction')
    return dict(kind='repeat_contact',origin=center,outward_normal=[k/n for k in v],
                spread_m=spread,contact_radius_m=.70,contacts=points)


def run(out,point=False):
    if out.exists() or not out.is_relative_to(ROOT/'runs'):raise ValueError('fresh output under runs required')
    if any((ROOT/'runs'/flag).exists() for flag in ('STOP','PAUSE')):raise InterruptedError('active stop flag')
    ctl=desk.legacy();ctl.assert_no_local_controller();ctl.authenticated_peer()
    rid='wall_survey_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    b=LiveBackend(ROOT,out,rid,stage='A_roll',a_opponent_style='defense_random_light',capture=True,control_period_s=1/30)
    result=dict(run_id=rid,maintenance_only=True,ppo_updates=0,legs=[])
    try:
        b.start();b.defense_mode=True;b.defense_start_distance=4.;b._prepare()
        b.defense_mode=False
        slots=b.local.row['slots'][:2]
        baseline=dict(ids=[s['local_id'] for s in slots],hp=[s['hp'] for s in slots],
                      names=[s['name'] for s in slots])
        result['identities']=baseline
        contacts=[]
        lateral=2
        for i in range(3):
            if i and not point:
                result['legs'].append(leg(b,baseline,'inward'+str(i),1,distance=1.4,cutoff=8))
                side=leg(b,baseline,'lateral'+str(i),lateral,distance=1.1,cutoff=9)
                result['legs'].append(side)
                if side['lateral_blocked']:
                    if i>1:raise ValueError('insufficient straight boundary past second contact')
                    lateral=4
                    other=leg(b,baseline,'other_side'+str(i),lateral,distance=1.4,cutoff=9)
                    result['legs'].append(other)
                    if other['lateral_blocked']:raise ValueError('no free lateral survey direction')
            else:
                # Provide a measurable approach even when the peer already begins against the wall.
                result['legs'].append(leg(b,baseline,'clear'+str(i),1,distance=1.6,cutoff=8))
            survey=leg(b,baseline,'contact'+str(i),3)
            result['legs'].append(survey);contacts.append(survey['contact']['peer'])
            desk.save(out/'survey_progress.json',result)
        samples=[p for p in result['legs'] if p['name'].startswith('contact')]
        result['boundary']=point_fit(samples) if point else line_fit(contacts)
        edge=result['boundary'];u=edge.get('unit_normal',edge.get('outward_normal'))
        approaches=[(p['contact']['peer'][0]-p['source']['peer'][0])*u[0]+
                    (p['contact']['peer'][1]-p['source']['peer'][1])*u[1] for p in result['legs']
                    if p['name'].startswith('contact')]
        sign=1 if sum(approaches)>0 else -1
        if min(sign*v for v in approaches)<.65:raise ValueError('ambiguous outward movement at observed boundary')
        edge.update(outward_normal=[v*sign for v in u],approach_outward_m=[sign*v for v in approaches])
        # Existing spacing maintenance moves the host and keeps the peer at the last contact.
        b.defense_mode=True;b.defense_start_distance=3.1;b._prepare()
        end=state(b,b._tick(strict=True),baseline)
        if math.dist(end['peer'],contacts[-1])>.5 or abs(end['gap']-3.1)>.3:
            raise RuntimeError('post-survey paired stance not retained')
        result.update(status='calibrated',end=end)
    except Exception as exc:
        result.update(status='incomplete',error=str(exc))
        raise
    finally:
        try:b.close()
        finally:
            if b.local:result['final_input']=b.local.runtime.snapshot()
            desk.save(out/'summary.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--point',action='store_true',help='repeat a measured local contact from the same direction')
    args=parser.parse_args()
    lock=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    lock.acquire()
    try:run(args.output.resolve(),point=args.point)
    finally:lock.close()
