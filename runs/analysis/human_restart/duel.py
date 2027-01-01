"""Human restart: jump-only frozen learner against untouched V2223. No training or publication."""
from __future__ import annotations
import argparse,os,re,sys,json,time,subprocess
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
D=Path(__file__).resolve().parent/'duels'
ROOT=D.parents[3]
RUNS=ROOT/'runs'
sys.path.insert(0,str(ROOT))
from runs.analysis.human_restart import binding as bind
from runs.analysis.continue2226 import recover27,startup_recovery27,spacing_recovery27,recover28,recover29,recover_arm29,recover_arm35
from runs.analysis.rebuild2230.duel import duel30 as legacy
from runs.analysis.repair2229.duel import duel as baseline
from runs.analysis.repair2229.retreat import probe
old,a=probe.old,probe.a
need,read,save,sha=a.need,a.read,a.save,a.sha
def actors(version):
    ref=a.actor(a.REF,2223,a.BASE)
    need(ref['sha']==bind.PARENT_SHA and ref['bundle_sha']==bind.BUNDLE_SHA,'wrong control')
    if version==2223:return ref.copy(),ref
    src,source_sha,signature=bind.actor(version)
    from pvpbot2.frozen_model_assets import preflight_bundle,_assets
    from scripts.export_full_frozen_opponent import export
    dest=D/('v'+str(version)+'_'+source_sha[:16])
    if not dest.exists():export(src,dest,expected_sha256=source_sha,decision_period_s=1/30)
    exported=dest/'manifest.json';manifest=read(exported)
    base=read(Path(ref['bundle']).parent/'manifest.json');meta=read(src/'manifest.json')
    need(manifest['source']==dict(policy_version=version,checkpoint_manifest_sha256=source_sha,
        model_zip_sha256=meta['files']['model.zip'])
        and manifest['weights_sha256']==meta['files']['model.zip']==sha(dest/'model.zip')==sha(src/'model.zip')
        and manifest['weights_sha256']!=ref['weights'] and all(manifest[k]==base[k] for k in
              ('schema','decision_period_s','learning','normalization','coverage_catalog','backend_options')),
        'checkpoint export mismatch')
    bundle=dict(read(ref['bundle']),manifest_path=exported.relative_to(ROOT).as_posix(),manifest_sha256=sha(exported))
    need(preflight_bundle(ROOT,bundle)==bundle,'bad export')
    path=dest/'bundle.json'
    if not path.exists():save(path,bundle)
    need(read(path)==bundle,'stale export')
    files={f['path']:f['local_sha256'] for f in _assets(ROOT,bundle)}
    return dict(ref,path=str(src),version=version,sha=source_sha,weights=manifest['weights_sha256'],
                bundle=str(path),bundle_sha=sha(path),exported_sha=sha(exported),asset_count=len(files),
                assets_sha=a.assets_digest(files)),ref
def verify_native(entry):
    # The archived release helper uses a version-only class lookup. This branch
    # reuses its numbers with a new manifest lineage and the native policy class.
    import torch,numpy as np
    from sb3_contrib import MaskablePPO
    from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
    version=entry['version']
    source,digest,_=bind.actor(version)
    folder=Path(entry['bundle']).parent
    m=read(folder/'manifest.json')
    archive=folder/'model.zip'
    need(Path(entry['path'])==source and entry['sha']==digest==m['source']['checkpoint_manifest_sha256']
         and m['source']['policy_version']==version and sha(archive)==entry['weights']==sha(source/'model.zip')
         and sha(folder/'manifest.json')==entry['exported_sha'] and sha(entry['bundle'])==entry['bundle_sha'],
         'not the signed human lineage')
    torch.set_num_threads(1)
    model=MaskablePPO.load(archive,env=None,device='cpu',force_reset=True)
    need(type(model.policy) is model.policy_class is bind.policy_type(version)
         and model.boundary_policy_version==version,'wrong native policy class or version')
    model.policy.set_training_mode(False)
    model.policy.requires_grad_(False)
    cfg=m['backend_options']['full_tactics_config']['punish_light_exploration']
    need(model.policy.punish_light_exploration==model.policy_kwargs['punish_light_exploration']==cfg,'model advice mismatch')
    dims=list(model.action_space.nvec)
    need(dims==m['normalization']['action_dimensions']==[9,3,16],'wrong axes')
    mask=np.zeros((1,sum(dims)),dtype=bool)
    mask[0,[0,9,12]]=True
    with torch.no_grad():
        sample=model.policy(torch.zeros((1,model.observation_space.shape[0])),deterministic=True,action_masks=mask)
    need(sample[0].tolist()==[[0,0,0]],'policy ignores zero-action mask')
    return type(model.policy).__module__+'.'+type(model.policy).__name__

def make_plan(args):
    need(__debug__ and re.fullmatch('[a-zA-Z0-9_]{1,24}',args.tag) and not (D/args.tag).exists()
         and not (D/args.tag).is_reserved() and 0<args.seed<2**31-2000000 and 1<=args.episodes<=18,'new tag and valid trials required')
    home,peer=actors(args.version)
    spec=bind.identity(args.version)
    name='duel_restart_'+args.tag+'_'+str(args.version)+'_2223'
    plan=a.make(name,home,peer,args.episodes,args.seed,args.distance)
    plan.update(profile=spec['signature'],variant=spec['variant'],profile_binding=spec,against='2223',
                learning=False,handoff_version=2)
    return plan
def environment(plan,bounds,offset):
    env=baseline.environment(plan,bounds,offset)
    del env['PVPBOT2_FROZEN_2229']
    env.update(PVPBOT2_RESTART_MASK=plan['profile'],PVPBOT2_RESTART_SOURCE=plan['host']['sha'],
               PVPBOT2_RESTART_VERSION=str(plan['host']['version']))
    if plan['distance']==6.0 and plan['peer']['version']==2223 and not plan['learning']:
        env['PVPBOT2_FROZEN_SPACING_HANDOFF']='restart_duel_6m'
    return env
def offline(plan):
    from pvpbot2.full_opponent_resources import load_full_resources
    from pvpbot2.frozen_inference import _cpu_policy_copy
    from pvpbot2.frozen_duel_handoff import FrozenDuelBackend
    from unittest.mock import patch
    home=plan['host'];v=home['version'];spec=bind.identity(v)
    need(spec==plan['profile_binding'] and spec['checkpoint_sha256']==home['sha'],'wrong candidate')
    for actor in (plan['peer'],home):
        need(verify_native(actor)==bind.policy_name(actor['version']),'not native')
        bundle=read(actor['bundle']);path=ROOT/bundle['manifest_path']
        inst=load_full_resources(ROOT,path,read(path),read(ROOT/bundle['equipment_path']),
            manifest_sha256=bundle['manifest_sha256'],equipment_sha256=bundle['equipment_sha256'],
            verification=dict(load_started_at=time.perf_counter(),offline_only=True))
        if actor is plan['peer']:baseline.verify_startup(plan,inst.public_metadata())
        else:
            bind.jump_only.attach(inst.adapter.backend)
            p=_cpu_policy_copy(inst.adapter.policy)
            need(not hasattr(p,'infer_v2230') and inst.adapter.backend.jump_only_attached and not p.training,'unexpected rules or copy')
    base=read(Path(read(legacy.D/'final01/plan.json')['output'])/'configuration.json')['arguments']
    opts=SimpleNamespace(**dict(base,resume=Path(home['path']),root=ROOT,eval_episodes=plan['episodes']))
    env=environment(plan,[0,0,probe.rule.FLOOR,probe.rule.HALF,.46],[0,0])
    with patch.dict(os.environ,env,clear=True):
        need(bind.validate(opts,True,False,read(plan['peer']['bundle']),env)==spec,'planned identity')
        need(FrozenDuelBackend.__new__(FrozenDuelBackend)._paired_expiry(),'expiry contract')
def verify_arm(tag):
    need(re.fullmatch('[a-zA-Z0-9_]{1,24}',tag) and (D/tag).resolve()==D/tag,'unsafe path')
    folder=D/tag;plan=read(folder/'plan.json');v=plan['host']['version']
    expected='duel_restart_'+tag+'_'+str(v)+'_2223';out=RUNS/'live'/expected
    need(Path(plan['output'])==out==out.resolve() and plan['tag']==expected and
         plan['profile_binding']==bind.identity(v) and plan['profile']==bind.jump_only.signature()
         and plan['host']['sha']==plan['profile_binding']['checkpoint_sha256']
         and plan['peer']['sha']==a.BASE and plan['peer']['bundle_sha']==a.BASE_BUNDLE,'unexpected identity')
    rid=read(out/'configuration.json')['run_id']
    release=read(folder/'release.json')
    need(release['host'] and release['returncode']==0 and old.check_prior(out)==rid,'not closed')
    old.verify_quiet(release['peer'],rid)
    pack=read(folder/'manifest.json')
    need(pack['run_id']==rid and pack['closed_status']['inputs_released'] and pack['closed_status']['phase']=='stopped'
         and pack['complete'] and sha(folder/'evidence.zip')==pack['archive_sha256']
         and all(Path(f['path']).name==f['path'] and sha(folder/'partner'/f['path'])==f['sha256'] for f in pack['files']),'bad evidence')
    result=audit(plan,folder)
    if (folder/'result.json').is_file():need(result==read(folder/'result.json'),'result changed')
    return result

def audit(plan,dest):
    out=Path(plan['output'])
    result=old.settle(plan,probe.HP)
    cfg=read(out/'configuration.json')
    need(read(out/'profile_restart.json')==plan['profile_binding'] and not list(out.glob('profile222*.json'))
         and probe.checked_handoff(cfg,plan) and read(dest/'release.json')['returncode']==0,'unexpected adapter or mode')
    startup=read(dest/'frozen_model_startup.json')
    baseline.verify_startup(plan,startup)
    v=startup['verification']
    need(v['loaded_before_control'] and v['game_semantics']['verified'] and v['game_semantics']['enabled']
         and not v.get('offline_only'),'unverified live peer')
    need(all((out/k).stat().st_size>0 for k in ('events.jsonl','transitions.jsonl','learner/samples.jsonl',
              'learner/input_events.jsonl')),'missing host records')
    lengths={}
    seq=set()
    with (dest/'partner/opponent_private.jsonl').open('rb') as f:
        for line in f:
            if b'frozen_model_decision' not in line:continue
            row=json.loads(line)
            if row['event']!='frozen_model_decision':continue
            need(row['run_id']==result['run_id'] and row['policy_version']==2223
                 and row['decision_origin']=='frozen_policy' and not row['learning']
                 and len(row['actual_mask'])==28 and len(row['sampled_action'])==3
                 and row['observation_sequence'] not in seq,'invalid peer decision')
            seq.add(row['observation_sequence'])
            key=str(row['round_id'])
            lengths[key]=lengths.get(key,0)+1
    need(len(lengths)==plan['episodes'] and seq,'incomplete peer decisions')
    with (dest/'partner/samples.jsonl').open('rb') as f:
        for line in f:
            if line.strip():seq.discard(json.loads(line)['sequence'])
    need(not seq,'missing peer observations')
    return dict(result,profile=plan['profile_binding'],opponent='V2223',learning=False,
                score=baseline.score(result['metrics']),partner_dir=str(dest/'partner'),peer_decisions=lengths)


def live(args,plan,prior):
    import psutil
    from pvpbot2 import desk_control as c
    from pvpbot2.input_runtime import WindowsControlMutex
    from runs.analysis.release2225.room.jar_templates import jar_templates
    sys.path.insert(0,str(RUNS/'analysis/day_1223'))
    from arena_observer import Follow
    proc=psutil.Process()
    need(psutil.cpu_count()==20 and set(range(12))<=set(proc.cpu_affinity()),'host topology')
    proc.cpu_affinity(list(range(12)))
    out=Path(plan['output'])
    dest=D/args.tag
    with ExitStack() as stack:
        for name in (c.MUTEX,c.SESSION_MUTEX):
            lock=WindowsControlMutex(name);lock.acquire();stack.callback(lock.close)
        co=c.d.Coordinator(print);co.expected_max_hp=[probe.HP,probe.HP]
        ctl=c.d.legacy()
        recovery=recover_arm35.check_idle(co,c,ctl,prior,plan)
        dest.mkdir()
        if recovery:save(dest/'startup_recovery.json',recovery)
        save(dest/'plan.json',plan)
        save(dest/'tables.json',old.check_tables())
        with jar_templates():c.s.ready(co,dest/'ready')
        center=tuple(read(probe.DUEL/'venue.json')['center_xz'])
        need(center==(0,0),'wrong arena')
        offset=old.check_arena(dest/'ready/pair',probe.HP,center,loadout=probe.LOADOUT)
        bounds=[*center,probe.rule.FLOOR,probe.rule.HALF,.46]
        save(dest/'bounds.json',dict(host=bounds,peer_offset=offset))
        env=environment(plan,bounds,offset)
        old.guard(co,c)
        need(bind.identity(args.version)==plan['profile_binding']
             and actors(args.version)==(plan['host'],plan['peer']),
             'source changed after ready')
        monitor=Follow(probe.rule.FLOOR,(*center,probe.rule.HALF,0))
        monitor.poll(out.name);monitor.file=out/'learner/samples.jsonl'
        old.guard(co,c)
        ctl.assert_no_local_controller()
        need(probe.last_arm()==prior,'new arm after ready')
        with (dest/'worker.log').open('x',encoding='utf8') as log:
            child=subprocess.Popen(plan['command'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                while child.poll() is None:
                    old.guard(co,c)
                    alert=monitor.poll(out.name)
                    if alert:
                        save(dest/'arena_alert.json',alert)
                        raise InterruptedError('arena exit')
                    time.sleep(.25)
            finally:
                if child.poll() is None:
                    try:save(RUNS/'STOP',dict(reason='duel_restart guard',tag=plan['tag']))
                    except FileExistsError:pass
                    child.wait()
                ctl.assert_no_local_controller()
                ctl.assert_local_release(out)
                ack=ctl.authenticated_peer(out)
                save(dest/'release.json',dict(host=True,returncode=child.returncode,peer=ack))
                run_id=read(out/'configuration.json')['run_id']
                old.verify_quiet(ack,run_id)
        old.guard(co,c)
        need(child.returncode==0,'check worker log and release')
        need(re.fullmatch('live_[0-9]{8}T[0-9]{6}_[0-9]{6}Z',run_id),'bad run ID')
        legacy.collect_peer(run_id,dest)
        result=audit(plan,dest)
        save(dest/'result.json',result)
        print('verified',out.name,result['score'],result['spacing'],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag',required=True)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--episodes',type=int,default=6)
    ap.add_argument('--distance',type=float,choices=(3.5,6.),default=6.)
    ap.add_argument('--version',type=int,choices=(2223,2224,2225,2226,2227,2228,2229),required=True)
    ap.add_argument('--live',action='store_true')
    args=ap.parse_args()
    D.mkdir(exist_ok=True)
    prior=probe.last_arm()
    print('previous',prior.name,recover_arm35.prior_receipt(prior),flush=True)
    plan=make_plan(args)
    need(prior!=legacy.focus.ATTEMPT,'prior attempt still open')
    offline(plan)
    print('LIVE' if args.live else 'OFFLINE',plan['tag'],plan['profile_binding'],flush=True)
    if args.live:
        need(os.name=='nt','requires Windows')
        live(args,plan,prior)


if __name__=='__main__':main()
