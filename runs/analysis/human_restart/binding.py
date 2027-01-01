"""Human trial lineage. The optional V2231b branch carries its own signed action distribution."""
from hashlib import sha256
from pathlib import Path
import json
from runs.analysis.rebuild2230.duel.binding30 import (ROOT, PARENT, PARENT_SHA, CONFIG_SHA, ROLL_SHA, BUNDLE, BUNDLE_SHA)
from runs.analysis.rebuild2230.human import jump_only
D=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def need(b,msg):
    if not b:raise ValueError('human restart: '+msg)
def actor(version):
    return _resolve_actor(version)[0]


def _resolve_actor(version):
    # The caller may need the same receipt already authenticated in this walk.
    # No process-wide cache survives a validation boundary.
    need(version in (2223,2224,2225,2226,2227,2228,2229,2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255),'unrecognized identity')
    need(sha(PARENT/'manifest.json')==PARENT_SHA and sha(BUNDLE)==BUNDLE_SHA,'reference identity')
    profile=jump_only.signature()
    if version==2223: return (PARENT,PARENT_SHA,profile),None
    if version==2255:
        from runs.analysis.human_feedback2255 import registry55
        need(registry55.EXPECTED!='UNSEALED' and registry55.COMPONENT_SHA!='UNSEALED',
             'V2255 not registered')
    if version==2254:
        from runs.analysis.human_feedback2254 import registry54
        need(registry54.EXPECTED!='UNSEALED' and registry54.COMPONENT_SHA!='UNSEALED',
             'V2254 not registered')
    if version==2253:
        from runs.analysis.human_feedback2253 import registry53
        need(registry53.EXPECTED!='UNSEALED' and registry53.COMPONENT_SHA!='UNSEALED',
             'V2253 not registered')
    if version==2252:
        from runs.analysis.human_feedback2252 import registry52
        need(registry52.EXPECTED!='UNSEALED' and registry52.COMPONENT_SHA!='UNSEALED',
             'V2252 not registered')
    if version==2251:
        from runs.analysis.human_feedback2251 import registry51
        need(registry51.EXPECTED!='UNSEALED' and registry51.COMPONENT_SHA!='UNSEALED',
             'V2251 not registered')
    if version==2250:
        from runs.analysis.human_feedback2250 import registry50
        need(registry50.EXPECTED!='UNSEALED' and registry50.COMPONENT_SHA!='UNSEALED',
             'V2250 not registered')
    if version==2249:
        from runs.analysis.human_feedback2249 import registry49
        need(registry49.EXPECTED!='UNSEALED' and registry49.COMPONENT_SHA!='UNSEALED',
             'V2249 not registered')
    if version==2248:
        from runs.analysis.human_feedback2248 import registry48
        need(registry48.EXPECTED!='UNSEALED' and registry48.COMPONENT_SHA!='UNSEALED',
             'V2248 not registered')
    if version==2247:
        from runs.analysis.human_feedback2247 import registry47
        need(registry47.EXPECTED!='UNSEALED' and registry47.COMPONENT_SHA!='UNSEALED',
             'V2247 not registered')
    if version==2246:
        from runs.analysis.human_feedback2246 import registry46
        need(registry46.EXPECTED!='UNSEALED' and registry46.COMPONENT_SHA!='UNSEALED',
             'V2246 not registered')
    if version==2245:
        from runs.analysis.human_feedback2245 import registry45
        need(registry45.EXPECTED!='UNSEALED' and registry45.COMPONENT_SHA!='UNSEALED',
             'V2245 not registered')
    if version==2244:
        from runs.analysis.human_feedback2244 import registry44
        need(registry44.EXPECTED!='UNSEALED' and registry44.COMPONENT_SHA!='UNSEALED',
             'V2244 not registered')
    if version==2243:
        from runs.analysis.human_feedback2243 import registry43
        need(registry43.EXPECTED!='UNSEALED' and registry43.COMPONENT_SHA!='UNSEALED',
             'V2243 not registered')
    if version==2242:
        from runs.analysis.human_feedback2242 import registry42
        need(registry42.EXPECTED!='UNSEALED' and registry42.COMPONENT_SHA!='UNSEALED',
             'V2242 not registered')
    if version==2241:
        from runs.analysis.human_feedback2241 import registry41
        need(registry41.EXPECTED!='UNSEALED' and registry41.COMPONENT_SHA!='UNSEALED',
             'V2241 not registered')
    if version==2240:
        from runs.analysis.human_feedback2240 import registry40
        need(registry40.EXPECTED!='UNSEALED' and registry40.COMPONENT_SHA!='UNSEALED',
             'V2240 not registered')
    if version==2239:
        from runs.analysis.human_feedback2239 import registry39
        need(registry39.EXPECTED!='UNSEALED' and registry39.COMPONENT_SHA!='UNSEALED',
             'V2239 not registered')
    if version==2238:
        from runs.analysis.human_feedback2238 import registry38
        need(registry38.EXPECTED!='UNSEALED' and registry38.COMPONENT_SHA!='UNSEALED',
             'V2238 not registered')
    if version==2237:
        from runs.analysis.human_feedback2237 import registry37
        need(registry37.EXPECTED!='UNSEALED' and registry37.COMPONENT_SHA!='UNSEALED',
             'V2237 not registered')
    folder=D/('v'+str(version));src=folder/'checkpoint';r=read(folder/'ready.json')
    need(Path(r['path'])==src.resolve(strict=True)==src and r['version']==version and not r['automatic_promotion']
         and r['adapter']==profile and all(r[k] for k in ('weights_checked','native_checkpoint','optimizer_checked','rng_checked')),
         'training receipt')
    digest=sha(src/'manifest.json');m=read(src/'manifest.json')
    # Branches can reuse a previous checkpoint while retaining later matches as data.
    parent_version = {2226:2224, 2227:2224, 2228:2224, 2229:2224,
                      2233:2231, 2236:2234, 2239:2237, 2253:2251}.get(version, version-1)
    need(r['sha']==digest and r['parent']==actor(parent_version)[1] and m['manifest']['policy_version']==version
         and m['manifest']['human_restart_parent_sha256']==r['parent']
         and m['manifest']['auxiliary_trial']['adapter']==profile and m['manifest']['auxiliary_trial']['new_ppo_updates']==0
         and m['manifest']['auxiliary_trial']['data_sha256']==sha(folder/'data.json')
         and sha(src/'model.zip')==m['files']['model.zip'],'mismatched snapshot or ancestry')
    if version in (2226,2227,2228,2229):
        t=m['manifest']['auxiliary_trial'];d=read(folder/'data.json')
        need(t['source_weights_version']==2224 and t['parent_sha']==r['parent']==d['source_sha']
             and d['source_version']==2224 and d['policy_version']==version and r['scope']=='human_only'
             and not d['machine_training'] and not d['scripted_demonstration']
             and d['new_ppo_updates']==d['old_ppo_replays']==0 and len(d['episodes'])==12
             and len({e['episode'] for e in d['episodes']})==12
             and all(e['group'] in ('first_human_01','fed_human_01','fed_human_02')for e in d['episodes']),
             'wrong V2226/V2227/V2228/V2229 human lineage')
    if version==2227:
        version_key='observed_run_heavy_residual_tanh3_v1'
        model=m['manifest'].get('running_heavy_readout',{})
        need(digest=='ed362cd15ab8ddbade00c8e7150ea30834eabe0d32e38cb78ec3f87e580c76f2' and r['readout']==model.get('version')==d.get('layout')==version_key
             and model['parameters']==10 and model['mask_change'] is False
             and model['actor_readout_sha']==sha(ROOT/'pvpbot2/running_heavy_readout.py')
             and d['transfer']['repeat_rewards']==0 and d['transfer']['probability_mask_changes']==0
             and d['episodes']==read(D/'v2226/data.json')['episodes']
             and d['used']==read(D/'v2226/data.json')['used'],'wrong sibling readout or data')
    if version==2228:
        h=m['manifest'].get('running_heavy_readout',{})
        prior=read(D/'v2226/data.json')
        keep=[x for x in prior['used']if not(x.get('tag')=='fed_human_01'and x['code']==1 and x['seq']==1003)]
        need(digest=='b605335da745d05603e5dc481e9fe309a738fdb5e77a57d667651a09c335c98d' and r['readout']==h.get('version')==d['layout']=='observed_run_heavy_residual_tanh3_v1'
             and h['parameters']==10 and h['mask_change'] is False
             and h['actor_readout_sha']==sha(ROOT/'pvpbot2/running_heavy_readout.py')
             and d['transfer']['repeat_rewards']==d['transfer']['probability_mask_changes']==0
             and d['episodes']==prior['episodes'] and len(keep)==156 and d['used']==keep
             and d['fit']['trajectories']['games']==list(range(12)),'invalid corrected human-only readout')
    if version==2229:
        h=m['manifest'].get('running_heavy_readout',{})
        a=m['manifest'].get('neutral_light_readout',{})
        prior=read(D/'v2228/data.json')
        coef=d['fit']['neutral_light']['coef']
        need(digest=='6df2e2d92d4496841edac474ef8c3f8351a790d6442daf1ac53e5b7a974edb40' and r['readout']==h.get('version')==d['layout']=='observed_run_heavy_residual_tanh3_v1'
             and r['neutral_readout']==a.get('version')=='paired_human_neutral_light_gap_radial_v1'
             and h['parameters']==10 and a['parameters']==3 and a['rows']==[27032000]
             and h['mask_change'] is a['mask_change'] is False
             and h['actor_readout_sha']==sha(ROOT/'pvpbot2/running_heavy_readout.py')
             and a['actor_readout_sha']==sha(ROOT/'pvpbot2/neutral_light_readout.py')
             and d['transfer']['repeat_rewards']==d['transfer']['probability_mask_changes']==0
             and d['episodes']==prior['episodes'] and len(d['used'])==156 and d['used']==prior['used']
             and list(coef)==['27032000'] and coef['27032000']['pos']==13 and coef['27032000']['neg']==4
             and d['fit']['trajectories']['games']==list(range(12)),'invalid neutral-light readout')
    if version==2230:
        from runs.analysis.human_feedback2230.registry import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2230 paired training evidence')
    if version==2231:
        from runs.analysis.human_feedback2231.registry31 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2231 paired history')
    if version==2232:
        from runs.analysis.human_feedback2232.registry32 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2232 paired history')
    if version==2255:
        from runs.analysis.human_feedback2255.registry55 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2255 paired data or sidecars')
    if version==2254:
        from runs.analysis.human_feedback2254.registry54 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2254 paired data or sidecars')
    if version==2253:
        from runs.analysis.human_feedback2253.registry53 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2253 paired data or sidecars')
    if version==2252:
        from runs.analysis.human_feedback2252.registry52 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2252 paired data or sidecars')
    if version==2251:
        from runs.analysis.human_feedback2251.registry51 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2251 paired data or sidecars')
    if version==2250:
        from runs.analysis.human_feedback2250.registry50 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2250 paired data or sidecars')
    if version==2249:
        from runs.analysis.human_feedback2249.registry49 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2249 paired data or sidecars')
    if version==2248:
        from runs.analysis.human_feedback2248.registry48 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2248 paired data or sidecars')
    if version==2247:
        from runs.analysis.human_feedback2247.registry47 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2247 paired data or sidecars')
    if version==2246:
        from runs.analysis.human_feedback2246.registry46 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2246 paired data or sidecars')
    if version==2245:
        from runs.analysis.human_feedback2245.registry45 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2245 paired data or sidecars')
    if version==2244:
        from runs.analysis.human_feedback2244.registry44 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2244 paired data or sidecars')
    if version==2243:
        from runs.analysis.human_feedback2243.registry43 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2243 paired data or sidecars')
    if version==2242:
        from runs.analysis.human_feedback2242.registry42 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2242 paired data or sidecars')
    if version==2241:
        from runs.analysis.human_feedback2241.registry41 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2241 paired data or sidecars')
    if version==2240:
        from runs.analysis.human_feedback2240.registry40 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2240 paired data or sidecars')
    if version==2239:
        from runs.analysis.human_feedback2239.registry39 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2239 paired data or sidecars')
    if version==2238:
        from runs.analysis.human_feedback2238.registry38 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2238 paired data or sidecars')
    if version==2237:
        from runs.analysis.human_feedback2237.registry37 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2237 paired data or sidecars')
    if version==2236:
        from runs.analysis.human_feedback2236.registry36 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2236 paired data or sidecars')
    if version==2235:
        from runs.analysis.human_feedback2235.registry35 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2235 paired data or sidecars')
    if version==2234:
        from runs.analysis.human_feedback2234.registry34 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2234 paired data or sidecars')
    if version==2233:
        from runs.analysis.human_feedback2233.registry33 import validate_data
        need(validate_data(digest,m['manifest'],r),'invalid V2233 paired data or sidecars')
    return (src,digest,profile),r

def identity(version,human=False,*,jump_branch=False):
    if version in (2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):need(human,'paired update is for human challenge only')
    if version in (2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):
        (src,digest,signature),receipt=_resolve_actor(version)
    else:
        src,digest,signature=actor(version)
    if jump_branch:
        need(version==2231 and human,'unsupported jump branch')
        from runs.analysis.human_feedback2231.branch import identity as jump_identity
        return jump_identity(identity(version,True))
    spec=dict(variant='original_jump_disabled',weights_version=version,checkpoint_sha256=digest,signature=signature,
        weights_sha256=sha(src/'model.zip'),base=PARENT_SHA,peer_bundle_sha256=None if human else BUNDLE_SHA,
        peer='human' if human else 'V2223',learning=False,jump_only=True)
    if version==2232:
        from runs.analysis.human_feedback2232.registry32 import identity as combined
        return combined(spec)
    if version==2255:
        from runs.analysis.human_feedback2255.registry55 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2254:
        from runs.analysis.human_feedback2254.registry54 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2253:
        from runs.analysis.human_feedback2253.registry53 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2252:
        from runs.analysis.human_feedback2252.registry52 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2251:
        from runs.analysis.human_feedback2251.registry51 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2250:
        from runs.analysis.human_feedback2250.registry50 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2249:
        from runs.analysis.human_feedback2249.registry49 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2248:
        from runs.analysis.human_feedback2248.registry48 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2247:
        from runs.analysis.human_feedback2247.registry47 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2246:
        from runs.analysis.human_feedback2246.registry46 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2245:
        from runs.analysis.human_feedback2245.registry45 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2244:
        from runs.analysis.human_feedback2244.registry44 import _identity_from_checked
        return _identity_from_checked(spec,receipt)
    if version==2243:
        from runs.analysis.human_feedback2243.registry43 import identity as combined43
        return combined43(spec)
    if version==2242:
        from runs.analysis.human_feedback2242.registry42 import identity as combined42
        return combined42(spec)
    if version==2241:
        from runs.analysis.human_feedback2241.registry41 import identity as combined41
        return combined41(spec)
    if version==2240:
        from runs.analysis.human_feedback2240.registry40 import identity as combined40
        return combined40(spec)
    if version==2239:
        from runs.analysis.human_feedback2239.registry39 import identity as combined39
        return combined39(spec)
    if version==2238:
        from runs.analysis.human_feedback2238.registry38 import identity as combined38
        return combined38(spec)
    if version==2237:
        from runs.analysis.human_feedback2237.registry37 import identity as combined37
        return combined37(spec)
    if version==2236:
        from runs.analysis.human_feedback2236.registry36 import identity as combined36
        return combined36(spec)
    if version==2235:
        from runs.analysis.human_feedback2235.registry35 import identity as combined35
        return combined35(spec)
    if version==2234:
        from runs.analysis.human_feedback2234.registry34 import identity as combined34
        return combined34(spec)
    if version==2233:
        from runs.analysis.human_feedback2233.registry33 import identity as combined33
        return combined33(spec)
    return spec
def validate(args,duel,human,bundle,env):
    v=int(env['PVPBOT2_RESTART_VERSION'])
    if v in (2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):
        need(human and not duel,'paired actor requires a human trial')
        need(env.get('PVPBOT2_RESTART_JUMP_VARIANT')==f'V{v}',f'missing or wrong V{v} profile')
        spec=identity(v,True)
        _validate_flags(args,duel,human,bundle,env,D/f'v{v}/checkpoint',spec['checkpoint_sha256'],spec['signature'])
        return spec
    source,digest,adapter=actor(v)
    if v in (2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):need(human and not duel,'paired actor requires a human trial')
    branch=env.get('PVPBOT2_RESTART_JUMP_VARIANT','')
    if v==2243:
        need(branch=='V2243','missing or wrong V2243 profile')
        adapter=identity(v,True)['signature']
    elif v==2242:
        need(branch=='V2242','missing or wrong V2242 profile')
        adapter=identity(v,True)['signature']
    elif v==2241:
        need(branch=='V2241','missing or wrong V2241 profile')
        adapter=identity(v,True)['signature']
    elif v==2240:
        need(branch=='V2240','missing or wrong V2240 profile')
        adapter=identity(v,True)['signature']
    elif v==2239:
        need(branch=='V2239','missing or wrong V2239 profile')
        adapter=identity(v,True)['signature']
    elif v==2238:
        need(branch=='V2238','missing or wrong V2238 profile')
        adapter=identity(v,True)['signature']
    elif v==2237:
        need(branch=='V2237','missing or wrong V2237 profile')
        adapter=identity(v,True)['signature']
    elif v==2236:
        need(branch=='V2236','missing or wrong V2236 profile')
        adapter=identity(v,True)['signature']
    elif v==2235:
        need(branch=='V2235','missing or wrong V2235 profile')
        adapter=identity(v,True)['signature']
    elif v==2234:
        need(branch=='V2234','missing or wrong V2234 profile')
        adapter=identity(v,True)['signature']
    elif v==2233:
        need(branch=='V2233','missing or wrong V2233 profile')
        adapter=identity(v,True)['signature']
    elif v==2232:
        need(branch=='V2232','missing or wrong V2232 jump weights')
        adapter=identity(v,True)['signature']
    else:
        need(not branch or (branch=='V2231b' and v==2231 and human and not duel),'invalid jump adapter')
        if branch:adapter=identity(v,True,jump_branch=True)['signature']
    _validate_flags(args,duel,human,bundle,env,source,digest,adapter)
    return identity(v,not duel,jump_branch=branch=='V2231b')


def _validate_flags(args,duel,human,bundle,env,source,digest,adapter):
    need(env['PVPBOT2_RESTART_SOURCE']==digest and env['PVPBOT2_RESTART_MASK']==adapter and
         (ROOT/args.resume).resolve()==source and args.mode=='evaluate' and args.root.resolve()==ROOT and args.stage=='D_pvp'
         and tuple(args.eval_policies)==('model',) and not args.live_human_ppo and args.start_protocol=='armed_commit_v2'
         and args.eval_inference_device=='cpu' and args.cpu_stochastic_evaluation and not args.deterministic_evaluation
         and env.get('PVPBOT2_FROZEN_DROP_PAIR_V2')=='1' and env.get('PVPBOT2_FROZEN_CPU_INFERENCE')=='1'
         and env.get('PVPBOT2_HUMAN_SAMPLE_HANDOFF')=='1' and abs(args.movement_decision_seconds-5/30)<1e-8
         and abs(args.control_period_seconds-1/30)<1e-8 and 1<=args.eval_episodes<=18 and args.roll_timing_gate
         and args.sprint_turn_guard and args.direction_on_roll_window,'not the approved frozen setting')
    need(not any(v for k,v in env.items() if k.startswith(('PVPBOT2_FROZEN_222','PVPBOT2_FROZEN_223','PVPBOT2_HUMAN_2230')))
         and not any(v for k,v in vars(args).items() if k.startswith(('migrate_','initialize_')))
         and getattr(args,'sprint_hold_odds_multiplier',None) is None and not getattr(args,'freeze_frame_timing_features',False),
         'old rules or migration')
    need(sha(ROOT/args.full_tactics_config)==CONFIG_SHA and sha(ROOT/args.roll_timing_config)==ROLL_SHA,'configuration mismatch')
    if duel:need(not human and tuple(args.opponent_styles)==('frozen_model',) and bundle==read(BUNDLE),'wrong frozen opponent')
    else:need(human and not args.no_capture and tuple(args.opponent_styles)==('human335_v1',) and bundle is None,'wrong human scope')


def policy_type(version):
    if version in (2229,2230,2231,2232,2233,2234,2235,2236,2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,2249,2250,2251,2252,2253,2254,2255):
        from pvpbot2.neutral_light_readout import NeutralLightPolicy
        return NeutralLightPolicy
    if version in (2227,2228):
        from pvpbot2.running_heavy_readout import RunningHeavyPolicy
        return RunningHeavyPolicy
    from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
    return FullTacticMaskablePolicy
def policy_name(version):
    t=policy_type(version)
    return t.__module__+'.'+t.__name__
def install(spec,model,backend,metadata):
    from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
    v=spec['weights_version']
    branch=spec.get('variant')=='v2231b_stationary_jump'
    need(spec==identity(v,spec['peer']=='human',jump_branch=branch) and model.boundary_policy_version==metadata['manifest']['policy_version']==v
         and type(model.policy) is model.policy_class is policy_type(v)
         and metadata['files']['model.zip']==spec['weights_sha256'] and metadata['normalization']['kind']=='fixed'
         and metadata['manifest']['full_tactics_configuration']['sha256']==CONFIG_SHA and not hasattr(model.policy,'infer_v2230'),
         'wrong live identity')
    if spec['peer']=='human':
        from pvpbot2.frozen_human_drain import FrozenHumanBackend
        need(type(backend) is FrozenHumanBackend and backend.frozen_human_handoff is True
             and backend.frozen_human_pair_v2 is True and backend.allow_short_miss_pair is True,'wrong human handoff')
        backend.human_animation_audit_only=True
    else:
        from pvpbot2.frozen_duel_handoff import FrozenDuelBackend
        need(type(backend) is FrozenDuelBackend and backend._paired_expiry(),'wrong duel handoff')
    if v==2255:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2255.registry55 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2254:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2254.registry54 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2253:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2253.registry53 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2252:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2252.registry52 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2251:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2251.registry51 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2250:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2250.registry50 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2249:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2249.registry49 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2248:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2248.registry48 import _attach_after_identity
        _attach_after_identity(backend,spec,model=model,metadata=metadata)
    elif v==2247:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2247.registry47 import _attach_after_identity
        _attach_after_identity(backend,spec)
    elif v==2246:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2246.registry46 import _attach_after_identity
        _attach_after_identity(backend,spec)
    elif v==2245:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2245.registry45 import _attach_after_identity
        _attach_after_identity(backend,spec)
    elif v==2244:
        # identity() above has already checked this descriptor and its entire lineage.
        from runs.analysis.human_feedback2244.registry44 import _attach_after_identity
        _attach_after_identity(backend,spec)
    elif v==2243:
        from runs.analysis.human_feedback2243.registry43 import attach
        attach(backend,spec)
    elif v==2242:
        from runs.analysis.human_feedback2242.registry42 import attach
        attach(backend,spec)
    elif v==2241:
        from runs.analysis.human_feedback2241.registry41 import attach
        attach(backend,spec)
    elif v==2240:
        from runs.analysis.human_feedback2240.registry40 import attach
        attach(backend,spec)
    elif v==2239:
        from runs.analysis.human_feedback2239.registry39 import attach
        attach(backend,spec)
    elif v==2238:
        from runs.analysis.human_feedback2238.registry38 import attach
        attach(backend,spec)
    elif v==2237:
        from runs.analysis.human_feedback2237.registry37 import attach
        attach(backend,spec)
    elif v==2236:
        from runs.analysis.human_feedback2236.registry36 import attach
        attach(backend,spec)
    elif v==2235:
        from runs.analysis.human_feedback2235.registry35 import attach
        attach(backend,spec)
    elif v==2234:
        from runs.analysis.human_feedback2234.registry34 import attach
        attach(backend,spec)
    elif v==2233:
        from runs.analysis.human_feedback2233.registry33 import attach
        attach(backend,spec)
    elif v==2232:
        from runs.analysis.human_feedback2232.registry32 import attach
        attach(backend,spec)
    elif branch:
        from runs.analysis.human_feedback2231.branch import attach
        attach(backend,spec)
    else:
        jump_only.attach(backend)
    backend.human_restart_profile=spec.copy()
