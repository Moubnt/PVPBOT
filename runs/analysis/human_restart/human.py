"""Frozen human challenge with the human-only branch, no policy update or auto-start."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json,os,re,shutil,subprocess,sys,time

H=Path(__file__).resolve().parent
D=H/'human'
ROOT=H.parents[2]
sys.path.insert(0,str(ROOT))
from runs.analysis.human_restart import binding as bind, qualification
from runs.analysis.rebuild2230.human import human30 as base
from runs.analysis.rebuild2230.duel import duel30 as d
from runs.analysis.rebuild2230.human.bind import scorecard
from runs.analysis.rebuild2230.human.human30 import ensure_fresh, capture_coverage, watch
need,read,save=bind.need,bind.read,d.save
RUNS=ROOT/'runs'

def environment(spec,bounds,offset):
    env=os.environ.copy()
    for key in tuple(env):
        if key.startswith(('PVPBOT2_FROZEN_','PVPBOT_HUMAN_','PVPBOT_TRAINING_','PVPBOT_PAIRED_',
                        'PVPBOT2_HUMAN_','PVPBOT2_EXAM_','PVPBOT2_RESTART_')):
            del env[key]
    env.update(PVPBOT2_DUEL_START_BOUNDS=json.dumps(bounds),PVPBOT2_DUEL_PEER_OFFSET_XZ=json.dumps(offset),
               PVPBOT2_PRIMARY_CLOCK_RETRY='1',PVPBOT2_FROZEN_CPU_INFERENCE='1',
               PVPBOT2_HUMAN_SAMPLE_HANDOFF='1',PVPBOT2_FROZEN_DROP_PAIR_V2='1',PYTHONDONTWRITEBYTECODE='1',
               PVPBOT2_RESTART_VERSION=str(spec['weights_version']),PVPBOT2_RESTART_MASK=spec['signature'],
               PVPBOT2_RESTART_SOURCE=spec['checkpoint_sha256'])
    if spec['variant']=='v2231b_stationary_jump':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2231b'
    if spec['variant']=='v2255_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2255'
    if spec['variant']=='v2254_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2254'
    if spec['variant']=='v2253_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2253'
    if spec['variant']=='v2252_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2252'
    if spec['variant']=='v2251_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2251'
    if spec['variant']=='v2250_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2250'
    if spec['variant']=='v2249_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2249'
    if spec['variant']=='v2248_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2248'
    if spec['variant']=='v2247_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2247'
    if spec['variant']=='v2246_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2246'
    if spec['variant']=='v2245_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2245'
    if spec['variant']=='v2244_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2244'
    if spec['variant']=='v2243_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2243'
    if spec['variant']=='v2242_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2242'
    if spec['variant']=='v2241_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2241'
    if spec['variant']=='v2240_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2240'
    if spec['variant']=='v2239_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2239'
    if spec['variant']=='v2238_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2238'
    if spec['variant']=='v2237_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2237'
    if spec['variant']=='v2236_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2236'
    if spec['variant']=='v2235_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2235'
    if spec['variant']=='v2234_paired':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2234'
    if spec['variant']=='v2233_verified_turn':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2233'
    if spec['variant']=='v2232_joint_feedback':env['PVPBOT2_RESTART_JUMP_VARIANT']='V2232'
    return env

def trial_receipt(version):
    if version==2255:
        from runs.analysis.human_feedback2255.registry55 import trial_receipt as receipt55
        return receipt55()
    if version==2254:
        from runs.analysis.human_feedback2254.registry54 import trial_receipt as receipt54
        return receipt54()
    if version==2253:
        from runs.analysis.human_feedback2253.registry53 import trial_receipt as receipt53
        return receipt53()
    if version==2252:
        from runs.analysis.human_feedback2252.registry52 import trial_receipt as receipt52
        return receipt52()
    if version==2251:
        from runs.analysis.human_feedback2251.registry51 import trial_receipt as receipt51
        return receipt51()
    if version==2250:
        from runs.analysis.human_feedback2250.registry50 import trial_receipt as receipt50
        return receipt50()
    if version==2249:
        from runs.analysis.human_feedback2249.registry49 import trial_receipt as receipt49
        return receipt49()
    if version==2248:
        from runs.analysis.human_feedback2248.registry48 import trial_receipt as receipt48
        return receipt48()
    if version==2247:
        from runs.analysis.human_feedback2247.registry47 import trial_receipt as receipt47
        return receipt47()
    if version==2246:
        from runs.analysis.human_feedback2246.registry46 import trial_receipt as receipt46
        return receipt46()
    if version==2245:
        from runs.analysis.human_feedback2245.registry45 import trial_receipt as receipt45
        return receipt45()
    if version==2244:
        from runs.analysis.human_feedback2244.registry44 import trial_receipt as receipt44
        return receipt44()
    if version==2243:
        from runs.analysis.human_feedback2243.registry43 import trial_receipt as receipt43
        return receipt43()
    if version==2242:
        from runs.analysis.human_feedback2242.registry42 import trial_receipt as receipt42
        return receipt42()
    if version==2241:
        from runs.analysis.human_feedback2241.registry41 import trial_receipt as receipt41
        return receipt41()
    if version==2240:
        from runs.analysis.human_feedback2240.registry40 import trial_receipt as receipt40
        return receipt40()
    if version==2239:
        from runs.analysis.human_feedback2239.registry39 import trial_receipt as receipt39
        return receipt39()
    if version==2238:
        from runs.analysis.human_feedback2238.registry38 import trial_receipt as receipt38
        return receipt38()
    if version==2237:
        from runs.analysis.human_feedback2237.registry37 import trial_receipt as receipt37
        return receipt37()
    if version==2236:
        from runs.analysis.human_feedback2236.registry36 import trial_receipt as receipt36
        return receipt36()
    if version==2235:
        from runs.analysis.human_feedback2235.registry35 import trial_receipt as receipt35
        return receipt35()
    if version==2234:
        from runs.analysis.human_feedback2234.registry34 import trial_receipt as receipt34
        return receipt34()
    if version==2233:
        from runs.analysis.human_feedback2233.registry33 import trial_receipt as receipt33
        return receipt33()
    if version==2232:
        from runs.analysis.human_feedback2232.registry32 import trial_receipt as paired_receipt32
        return paired_receipt32()
    if version==2231:
        from runs.analysis.human_feedback2231.registry31 import trial_receipt as paired_receipt31
        return paired_receipt31()
    if version==2230:
        from runs.analysis.human_feedback2230.registry import trial_receipt as paired_receipt
        return paired_receipt()
    return qualification.check(version)

def _request(args):
    need(__debug__ and 1<=args.episodes<=18 and args.version in (2224,2225,2226,2227,2228,2229,2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255),'invalid actor or game count')
    if args.live:
        need(re.fullmatch('[A-Za-z0-9_]{1,24}',args.tag or ''),'live requires unique tag')

def _paired_trial(args):
    # One coherent validation of the frozen package per boundary. No caching
    # across room setup, dispatch, record verification, or separate processes.
    _request(args)
    if args.version==2255:
        from runs.analysis.human_feedback2255 import registry55 as bound
    elif args.version==2254:
        from runs.analysis.human_feedback2254 import registry54 as bound
    elif args.version==2253:
        from runs.analysis.human_feedback2253 import registry53 as bound
    elif args.version==2252:
        from runs.analysis.human_feedback2252 import registry52 as bound
    elif args.version==2251:
        from runs.analysis.human_feedback2251 import registry51 as bound
    elif args.version==2250:
        from runs.analysis.human_feedback2250 import registry50 as bound
    elif args.version==2249:
        from runs.analysis.human_feedback2249 import registry49 as bound
    elif args.version==2248:
        from runs.analysis.human_feedback2248 import registry48 as bound
    elif args.version==2247:
        from runs.analysis.human_feedback2247 import registry47 as bound
    elif args.version==2246:
        from runs.analysis.human_feedback2246 import registry46 as bound
    elif args.version==2245:
        from runs.analysis.human_feedback2245 import registry45 as bound
    elif args.version==2244:
        from runs.analysis.human_feedback2244 import registry44 as bound
    else:
        raise ValueError('unexpected paired trial')
    spec=bind.identity(args.version,True,jump_branch=getattr(args,'jump_branch',False))
    path=bound.FOLDER/'checkpoint'
    receipt=bound._receipt_for_digest(spec['checkpoint_sha256'])
    template=read(d.LAST_HUMAN/'configuration.json')['arguments']
    flags=SimpleNamespace(**dict(template,resume=path,root=ROOT,validate_only=True,eval_episodes=args.episodes))
    env=environment(spec,[0,0,d.probe.rule.FLOOR,d.probe.rule.HALF,.46],[0,0])
    need(env['PVPBOT2_RESTART_VERSION']==str(args.version) and env.get('PVPBOT2_RESTART_JUMP_VARIANT')==f'V{args.version}',
         'frozen profile mismatch')
    bind._validate_flags(flags,False,True,None,env,path,spec['checkpoint_sha256'],spec['signature'])
    return path,spec,receipt

def source(args):
    if args.version in (2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):
        return _paired_trial(args)[:2]
    _request(args)
    if args.live:
        trial_receipt(args.version)
    return bind.actor(args.version)[0],bind.identity(args.version,True,jump_branch=getattr(args,'jump_branch',False))

def offline(args):
    if args.version in (2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):return _paired_trial(args)[1]
    path,spec=source(args)
    template=read(d.LAST_HUMAN/'configuration.json')['arguments']
    flags=SimpleNamespace(**dict(template,resume=path,root=ROOT,validate_only=True,eval_episodes=args.episodes))
    env=environment(spec,[0,0,d.probe.rule.FLOOR,d.probe.rule.HALF,.46],[0,0])
    need(bind.validate(flags,False,True,None,env)==spec,'frozen profile mismatch')
    return spec

def confirm(out,spec,receipt,count):
    cfg=read(out/'configuration.json')
    rid=d.old.check_prior(out)
    ev=read(out/'evaluations/frozen.json')
    jobs=RUNS/'jobs'/out.name
    completion=read(jobs/'completion.json')
    need(not read(out/'journal_close.json')['errors'] and not read(out/'run_summary.json')['training_batches']
         and completion['returncode']==0 and completion['status']=='stopped_after_bounded_run'
         and read(jobs/'job.json')['source_manifest_sha256']==spec['checkpoint_sha256']
         and read(out/'profile_restart.json')==spec
         and not cfg.get('frozen_duel_handoff') and not cfg.get('frozen_model_opponent'),'invalid result')
    h=cfg['frozen_human_handoff']
    need(h['version']=='drop_unsubmitted_adjacent_30hz_v2' and h['mode']=='frozen_human_evaluation'
         and h['first_death_release_read']=='frozen_human_first_death_release_v1'
         and h['missed_decision_trainable'] is False and h['replay_expired_action'] is False
         and h['isolated_jitter_trainable'] is False,'wrong handoff')
    flags=cfg['arguments']
    need(flags['movement_decision_seconds']==5/30 and flags['opponent_styles']==['human335_v1']
         and flags['eval_episodes']==count and flags['roll_timing_gate'] and not flags['live_human_ppo']
         and not flags['no_capture'] and flags['eval_inference_device']=='cpu'
         and bind.sha(Path(flags['resume'])/'manifest.json')==spec['checkpoint_sha256'],'invalid mode')
    games=d.old.episodes(out)
    result,=ev['results']
    need(ev['policy_version']==spec['weights_version'] and result['policy_kind']=='model' and len(result['rows'])==len(games)==count
         and len({g['episode_id'] for g in games})==count and all(g['policy_version']==spec['weights_version']
         and g['opponent_style']=='human335_v1' and g['initial_hp']==[d.probe.HP]*2 and g['terminal']
         and not g['truncated'] and g['start_protocol']=='armed_commit_v2' for g in games),'incomplete games')
    paired=read(out/'human_partner/collection.json')
    need(paired['run_id']==rid and paired['raw_data_verified'] and all((out/p).stat().st_size>0 for p in (
         'events.jsonl','transitions.jsonl','learner/samples.jsonl','learner/input_events.jsonl',
         'human_partner/samples.jsonl','human_partner/human_inputs.jsonl','human_partner/review.mp4')),
         'incomplete capture')
    return dict(run_id=rid,outcomes=[g['outcome'] for g in games],host=(spec['branch']+' learned jump' if spec.get('branch') else 'V'+str(spec['weights_version'])+' jump disabled'),partner='human',
                human_trial_from_model_side=scorecard(games),qualification=receipt,
                capture_coverage=capture_coverage(out,games),updates=0,output=str(out),source=spec,duel=receipt['tags'])

def live(args):
    if args.version in (2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):
        path,spec,receipt=_paired_trial(args)
        print('Validated profile',spec['weights_version'],spec['variant'],flush=True)
        print('Frozen human trial',receipt['summary'],flush=True)
    else:
        path,spec=source(args)
        receipt=trial_receipt(args.version)
    D.mkdir(exist_ok=True)
    need(args.live and spec['weights_version']==args.version and os.name=='nt','requires verified trial actor')
    import psutil
    from pvpbot2 import desk_control as c
    from pvpbot2.input_runtime import WindowsControlMutex
    from runs.analysis.release2225.room.jar_templates import jar_templates
    from runs.analysis.day_1223.arena_observer import Follow
    from scripts.desk.tactical_review import confirmation_stop
    proc=psutil.Process()
    need(psutil.cpu_count()==20 and set(range(12))<=set(proc.cpu_affinity()),'host topology')
    proc.cpu_affinity(list(range(12)))
    prior=d.probe.last_arm()
    name='human_restart_v'+str(args.version)+('b' if getattr(args,'jump_branch',False) else '')+'_'+args.tag
    out=RUNS/'live'/name
    folder=D/args.tag
    ensure_fresh(name,folder)
    lock=WindowsControlMutex(c.MUTEX)
    lock.acquire()
    try:
        co=c.d.Coordinator(print)
        co.expected_max_hp=[d.probe.HP]*2
        ctl=c.d.legacy()
        def guard():
            d.old.guard(co,c)
            need(not c.s.worker_stop_ticket() and shutil.disk_usage(ROOT).free>=24*(1<<30),'stop or disk space')
        session=WindowsControlMutex(c.SESSION_MUTEX)
        session.acquire()
        try:
            d.check_idle(co,c,ctl,prior)
            guard()
            ensure_fresh(name,folder)
            folder.mkdir()
            save(folder/'tables.json',d.old.check_tables())
            with jar_templates(): c.s.ready(co,folder/'ready')
            center=tuple(read(d.probe.DUEL/'venue.json')['center_xz'])
            need(center==(0,0),'unexpected arena')
            offset=d.old.check_arena(folder/'ready/pair',d.probe.HP,center,loadout=d.probe.LOADOUT)
            bounds=[*center,d.probe.rule.FLOOR,d.probe.rule.HALF,.46]
            env=environment(spec,bounds,offset)
            save(folder/'plan.json',dict(name=name,duel=receipt["tags"],profile=spec,bounds=bounds,peer_offset=offset,
                                          qualification=receipt,
                                          previous=str(prior),episodes=args.episodes,training=False))
            pick=folder/'pick.json'
            save(pick,dict(recommended=dict(path=str(path),sha=spec['checkpoint_sha256'],version=spec['weights_version'],
                 previous_arm=str(prior)),intent='frozen_evaluation_only',episodes=args.episodes,partner='human'))
            monitor=Follow(d.probe.rule.FLOOR,(*center,d.probe.rule.HALF,0))
            monitor.poll(name)
            monitor.file=out/'learner/samples.jsonl'
            need(source(args)==(path,spec) and prior==d.probe.last_arm(),'source or prior changed')
            ctl.assert_no_local_controller()
            guard()
        finally:
            # record_partner_human acquires the session mutex itself.
            session.close()
        cmd=[sys.executable,'-B','-X','utf8','-u','scripts/record_partner_human.py','--desk-demonstration',
             '--review-pick',str(pick),'--episodes',str(args.episodes),'--seconds','180','--name',name]
        with (folder/'record.log').open('x',encoding='utf8') as log:
            guard()
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            watch(child,ctl,out,folder,guard,monitor,confirmation_stop)
            guard()
            need(source(args)==(path,spec),'source changed')
            if not (out/'human_partner/collection.json').is_file():
                subprocess.run([sys.executable,'-B','-X','utf8','-u','scripts/collect_human_capture.py',str(out)],
                    check=True,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
        guard()
        result=confirm(out,spec,receipt,args.episodes)
        save(folder/'result.json',result)
        print('verified',name,result['outcomes'],flush=True)
    finally:
        lock.close()



def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--tag')
    ap.add_argument('--version',required=True,choices=('2224','2225','2226','2227','2228','2229','2230','2231','2231b','2232','2233','2234','2235','2236','2237','2238','2239','2240','2241','2242','2243','2244','2245','2246','2247','2248','2249','2250','2251','2252','2253','2254','2255'))
    ap.add_argument('--episodes',type=int,default=6)
    ap.add_argument('--live',action='store_true')
    args=ap.parse_args()
    args.jump_branch=args.version=='2231b'
    args.version=int(args.version.rstrip('b'))
    if args.version in (2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):
        if args.live:
            return live(args)
        _,spec,receipt=_paired_trial(args)
        print('Validated profile',spec['weights_version'],spec['variant'],flush=True)
        print(receipt['summary'],flush=True)
        return
    spec=offline(args)
    print('Validated profile',spec['weights_version'],spec['variant'],flush=True)
    if args.live:
        print('Frozen human trial' if args.version in (2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255) else 'Qualified against original',trial_receipt(args.version)['summary'],flush=True)
        live(args)
    elif args.version in (2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):
        print(trial_receipt(args.version)['summary'])
    elif (H/qualification.receipt_name(args.version)).exists():
        print('Eligible',qualification.build([args.version],series=qualification.series_name(args.version))['results'][str(args.version)]['eligible'])
    else:print('Identity only, pending qualification. No control.')
if __name__=='__main__':main()
