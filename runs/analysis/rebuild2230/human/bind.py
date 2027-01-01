"""V2230 solo human review. A separate scope from mirror deployment.
No modules here start workers, acquire controllers, write to disk or contact peers on import.
"""
from pathlib import Path
import json
import re

from runs.analysis.rebuild2230.duel import binding30 as duel
from runs.analysis.rebuild2230.human import jump_only

BASE=Path(__file__).resolve().parent.parent/'duel'
ROOT=duel.ROOT
need=duel.require


def read(path):
    return json.loads(path.read_bytes())


def tags(text):
    parts=(text or '').split(',')
    need(all(re.fullmatch('[a-zA-Z0-9_]{1,24}',tag) and not Path(tag).is_reserved() for tag in parts)
         and len(set(t.casefold() for t in parts))==len(parts),'invalid or repeated duel tag')
    return parts


def verified_arm(tag, spec):
    """Only fully scored, released, logged arms with the same rules and weights."""
    need(tags(tag)==[tag],'expected one valid duel tag')
    folder=BASE/tag
    need(folder.resolve()==folder,'unexpected duel path')
    plan,summary=read(folder/'plan.json'),read(folder/'result.json')
    need(plan['profile_binding']==summary['profile']==spec and plan['profile']==spec['signature']
         and spec['weights_version']==2230
         and plan['peer']['bundle_sha']==duel.BUNDLE_SHA and summary['peer']==plan['peer']
         and plan['host']==summary['host'] and summary['host']['sha']==spec['checkpoint_sha256']
         and summary['learning'] is False and summary['updates']==0 and summary['opponent']=='V2223'
         and summary['peer']['version']==2223 and summary['peer']['sha']==duel.PARENT_SHA,
         'different source, opponent or adapter')
    output=ROOT/'runs/live'/('duel2230_'+tag+'_2230_2223')
    need(output.resolve()==output==Path(plan['output'])==Path(summary['output'])
         and read(output/'profile2230.json')==spec
         and read(output/'run_summary.json')['status']=='stopped_after_bounded_run'
         and read(output/'configuration.json')['run_id']==summary['run_id']
         and read(folder/'manifest.json')['run_id']==summary['run_id'],'different worker')
    from runs.analysis.repair2229.duel.duel import score
    from runs.analysis.repair2229.retreat.probe import old
    release=read(folder/'release.json')
    need(release['host'] and release['returncode']==0,'duel was not released')
    old.verify_quiet(release['peer'],summary['run_id'])
    recomputed=old.settle(plan,2612)
    need(summary['metrics']==recomputed['metrics'] and len(summary['metrics'])==plan['episodes']
         and plan['episodes']>0 and summary['score']==score(summary['metrics'])
         and summary['score']['excluded']==0,'incomplete results against V2223')
    return summary['run_id'],summary['metrics']


def scorecard(games):
    need(games and all(g['outcome'] in ('win','loss','simultaneous_death') and all(
        type(g[key]) in (int,float) and 0<=g[key]<float('inf') for key in ('damage_dealt','damage_taken'))
        for g in games),'invalid outcome or damage')
    net=[g['damage_dealt']-g['damage_taken'] for g in games]
    return dict(n=len(games),win=sum(g['outcome']=='win' for g in games),
                loss=sum(g['outcome']=='loss' for g in games),
                simultaneous_death=sum(g['outcome']=='simultaneous_death' for g in games),
                damage_dealt=sum(g['damage_dealt'] for g in games),damage_taken=sum(g['damage_taken'] for g in games),
                net=sum(net))


def assessment(text,spec):
    arms,rows,run_ids=[],[],set()
    for tag in tags(text):
        rid,games=verified_arm(tag,spec)
        need(rid not in run_ids,'repeated duel run')
        run_ids.add(rid)
        for i in range(0,len(games),6):
            batch=games[i:i+6]
            arms.append(dict(tag=tag,run_id=rid,first=i+1,**scorecard(batch),
                             games=[[g['outcome'],g['damage_dealt']-g['damage_taken']] for g in batch]))
        rows.extend(games)
    need(len({g['episode_id'] for g in rows})==len(rows),'repeated episode')
    summary=scorecard(rows)
    eligible=summary['n']>=6 and summary['win']>=summary['loss'] and summary['net']>=0
    return dict(arms=arms,total=summary,eligible=eligible)


def winning_candidate(tag,expected_source,expected_adapter):
    spec=duel.identity(duel.learned_path(expected_source,expected_adapter),expected_source,expected_adapter)
    report=assessment(tag,spec)
    need(report['eligible'],'overall duel criteria not met: '+json.dumps(report))
    return spec


C_GROUPS='final01,final02r,final03'


def parent_control(tag,jump=False):
    """User-requested comparison, not an endorsement of the untrained control."""
    from pvpbot2 import profile2230c
    need(tag==C_GROUPS,'use the complete C reference for the original-weight control')
    trained=read(BASE/'final01/plan.json')['host']['sha']
    adapter=profile2230c.signature()
    need(duel.learned_path(trained,adapter)==duel.LEARNED.parent/'candidates/C/checkpoint',
         'reference is not C')
    reference=winning_candidate(tag,trained,adapter)
    need(reference['weights_version']==2230 and reference['signature']==adapter,'C reference mismatch')
    return duel.identity(duel.PARENT,duel.PARENT_SHA,jump_only.signature() if jump else adapter)


def trial_qualification(tag,spec):
    if spec['weights_version']==2223:
        jump=spec['signature']==jump_only.signature()
        need(spec==parent_control(tag,jump),'control mismatch')
        return dict(role='original_V2223_jump_disabled' if jump else 'original_V2223_weights_C_rules_only',reference_arms=tags(tag),
                    model_evaluated=False,automatic_promotion=False)
    return assessment(tag,spec)


def validate_human(args, authorized_scope, frozen_bundle, env):
    need(authorized_scope and frozen_bundle is None and args.mode=='evaluate' and args.stage=='D_pvp'
         and args.root.resolve()==ROOT and args.resume and tuple(args.opponent_styles)==('human335_v1',)
         and tuple(args.eval_policies)==('model',) and not args.live_human_ppo
         and args.start_protocol=='armed_commit_v2' and args.eval_inference_device=='cpu'
         and args.cpu_stochastic_evaluation and not args.deterministic_evaluation
         and env.get('PVPBOT2_HUMAN_SAMPLE_HANDOFF')=='1' and env.get('PVPBOT2_FROZEN_CPU_INFERENCE')=='1'
         and env.get('PVPBOT2_FROZEN_DROP_PAIR_V2')=='1' and abs(args.movement_decision_seconds-5/30)<1e-8
         and abs(args.control_period_seconds-1/30)<1e-8 and 1<=args.eval_episodes<=18
         and not args.no_capture and args.roll_timing_gate and args.sprint_turn_guard and args.direction_on_roll_window,
         'wrong human mode')
    need(not any(env.get('PVPBOT2_FROZEN_'+k) for k in
            ('2228','2229','2230','2230_SOURCE',*(f'2227R{i}' for i in range(1,6))))
         and not any(v for k,v in vars(args).items() if k.startswith(('migrate_','initialize_')))
         and getattr(args,'sprint_hold_odds_multiplier',None) is None
         and not getattr(args,'freeze_frame_timing_features',False),'incompatible additional profile')
    adapter=env.get('PVPBOT2_HUMAN_2230','')
    digest=env.get('PVPBOT2_HUMAN_2230_SOURCE','')
    control=env.get('PVPBOT2_HUMAN_2230_PARENT','')
    need(control in ('','1','jump'),'invalid control mode')
    if control:
        need(digest==duel.PARENT_SHA,'control requires V2223')
        origin=duel.PARENT
        signature=parent_control(env.get('PVPBOT2_HUMAN_2230_DUEL',''),control=='jump')['signature']
    else:
        origin,signature=duel.resolve_actor(None if digest==duel.PARENT_SHA else digest)
    need((ROOT/args.resume).resolve(strict=True)==origin and adapter==signature
         and duel.digest(duel.BUNDLE)==duel.BUNDLE_SHA
         and duel.digest(ROOT/args.full_tactics_config)==duel.CONFIG_SHA
         and duel.digest(ROOT/args.roll_timing_config)==duel.ROLL_SHA,'configuration or rules changed')
    tag=env.get('PVPBOT2_HUMAN_2230_DUEL','')
    spec=duel.identity(ROOT/args.resume,digest,adapter)
    if control:
        need(spec==parent_control(tag,control=='jump'),'invalid control identity')
    elif tag:
        need(spec==winning_candidate(tag,digest,adapter),'actor does not match winning candidate')
    else:
        need(args.validate_only,'a live human match requires the winning duel receipt')
    return dict(spec, scope='human',reference_match=tag or None,verified_without_game=bool(args.validate_only))


def install_human(receipt,model,backend,metadata):
    from pvpbot2.frozen_human_drain import FrozenHumanBackend
    need(type(backend) is FrozenHumanBackend and backend.frozen_human_handoff is True
         and backend.frozen_human_pair_v2 is True and backend.allow_short_miss_pair is True
         and receipt['scope']=='human','wrong runtime')
    backend.human_animation_audit_only=True
    spec={k:v for k,v in receipt.items() if k not in ('scope','reference_match','verified_without_game')}
    if spec['weights_version']==2223 and receipt['reference_match']:
        from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
        from pvpbot2 import profile2230c
        jump=spec['signature']==jump_only.signature()
        need(receipt['reference_match']==C_GROUPS and not receipt['verified_without_game']
             and duel.identity(duel.PARENT,duel.PARENT_SHA,jump_only.signature() if jump else profile2230c.signature())==spec
             and metadata['files']['model.zip']==spec['weights_sha256']
             and model.boundary_policy_version==metadata['manifest']['policy_version']==2223
             and type(model.policy) is model.policy_class is FullTacticMaskablePolicy
             and metadata['manifest']['full_tactics_configuration']['sha256']==duel.CONFIG_SHA
             and metadata['normalization']['kind']=='fixed','incorrect V2223 comparison actor')
        if jump:
            jump_only.attach(backend)
            return
        profile2230c.equip(model.policy)
        profile2230c.attach(backend)
        return
    duel.install(spec,model,backend,metadata)
