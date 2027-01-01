"""Frozen mirror ablation of the ordinary thrust's Guard reset exploration weight."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk


def prepare(source,folder,*,drop_distance_band=False,archive_parent=None):
    import numpy as np
    import torch
    from pvpbot2.boundary_ppo import BoundaryMaskablePPO
    from pvpbot2.checkpoint import load_checkpoint,save_checkpoint,capture_rng_state,restore_rng_state
    from pvpbot2.guard_reset_exploration import WHIFF_MIX_VERSION,prepare_guard_reset_exploration
    from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
    from scripts.train_human_clone import sha
    source=source.resolve(strict=True)
    if folder.exists():raise FileExistsError(folder)
    torch.set_num_threads(1)
    gen={'scenario':np.random.default_rng(0)}
    model,meta,extra=load_checkpoint(source,env=None,device='cpu',model_class=BoundaryMaskablePPO,generators=gen)
    rng=capture_rng_state(gen)
    manifest=deepcopy(meta['manifest'])
    cfg=deepcopy(manifest['full_tactics_configuration']['config'])
    old=cfg['guard_reset_exploration']
    if old!=model.policy.guard_reset_exploration or old['version']!=WHIFF_MIX_VERSION:
        raise ValueError('unexpected reference exploration')
    before=(parameter_hashes(model),optimizer_state_hashes(model),model.num_timesteps,model._n_updates)
    if drop_distance_band:
        band=cfg['spacing_band_preference']
        if band['maximum_cost_hp_per_second']<=0:raise ValueError('source already has free spacing')
        cfg['spacing_band_preference']=dict(band,maximum_cost_hp_per_second=0.)
        experiment='remove_distance_occupancy_cost'
        migration=dict(before=band,after=cfg['spacing_band_preference'])
    else:
        if old['light_attack_mix']!=.5:raise ValueError('unexpected reference ordinary thrust exploration')
        cfg['guard_reset_exploration']=dict(old,light_attack_mix=0.)
        experiment='ordinary_thrust_guard_reset_exploration'
        migration=prepare_guard_reset_exploration(model,cfg['guard_reset_exploration'],migrate=True)
    path=folder/'configuration.json'
    desk.save(path,cfg)
    v=model.boundary_policy_version+1
    if archive_parent is not None:
        parent=desk.read(archive_parent/'manifest.json')['manifest']
        if (not drop_distance_band or parent['full_tactics_configuration']['config']!=cfg or
                model.boundary_policy_version>=parent['policy_version']):raise ValueError('历史起点和对照方的战斗配置不匹配')
        v=parent['policy_version']+1
    model.boundary_policy_version=v
    if isinstance(extra,dict):extra['policy_version']=v
    report=dict(source=str(source),source_sha=sha(source/'manifest.json'),version=v,
                experiment=experiment,PPO_updates=0,
                migration=migration,full_tactics_before=manifest['full_tactics_configuration']['sha256'])
    if archive_parent is not None:
        report.update(archive_from=str(source),archive_sha=report['source_sha'],
                      source=str(archive_parent),source_sha=sha(archive_parent/'manifest.json'))
    manifest.update(policy_id=f'mirror_{experiment}_v{v}',policy_version=v,learning_role='main',
                    status='requires_frozen_live_validation',**{experiment:report},
                    full_tactics_configuration=dict(path=str(path),sha256=sha(path),config=cfg))
    manifest['arguments']['full_tactics_config']=str(path)
    restore_rng_state(rng,gen)
    candidate=folder/'checkpoint'
    save_checkpoint(model,candidate,manifest=manifest,extra_state=extra,
                    fixed_normalization=meta['normalization']['config'],generators=gen)
    other,_,_=load_checkpoint(candidate,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    if (before!=(parameter_hashes(other),optimizer_state_hashes(other),other.num_timesteps,other._n_updates)
            or other.policy.guard_reset_exploration!=cfg['guard_reset_exploration']):
        raise ValueError('saved candidate differs outside the treatment')
    desk.save(folder/'prepared.json',dict(report,candidate=str(candidate),candidate_sha=sha(candidate/'manifest.json')))
    return candidate


def conduct(folder,previous):
    import os
    from pvpbot2 import desk_mirror,desk_session
    from pvpbot2.input_runtime import WindowsControlMutex
    from scripts.desk import tactical_review as tactics
    from scripts.desk.branch_segments import series
    from scripts.train_human_clone import sha
    prepared=desk.read(folder/'prepared.json')
    course=desk.read(desk_mirror.COURSE)
    bundle=Path(course['anchor_bundle'])
    spec=desk.read(bundle)
    opponent = desk_mirror.frozen_model(bundle, expected_sha=course['anchor_sha'])
    if spec['manifest_sha256']!=course['anchor_sha']:raise ValueError('冻结陪练已改变')
    chain_observation = prepared.get('experiment') == 'chain_candidate_observation'
    projectile_trial = prepared.get('experiment') == 'flame_projectile_prior'
    if projectile_trial:
        label_pair = ('原轻击加权','火焰枪子弹期间撤去额外加权')
        prefix, seed = 'flame_projectile_prior_', 16121575
        treatment = '仅调整火焰枪飞行威胁与出刀时间相交时的额外探索，两组策略权重相同'
    elif chain_observation:
        label_pair = ('原观察','补齐候选连刺帧表')
        prefix, seed = 'chain_candidate_', 12121559
        treatment = '仅在已测当前相位与持键条件下补齐下一刀帧表和类别，两组策略权重相同'
    else:
        label_pair = ('原探索','普通轻刺取消额外探索')
        prefix, seed = 'guard_prior_', 90672107
        treatment = '取消普通轻刺后 50% 的额外防御重置探索；动作掩码和实际执行器相同'
    plan=dict(seed=seed,opponent_sha=spec['manifest_sha256'],source=prepared['source_sha'],
              candidate=prepared['candidate_sha'],games_each=6,
              treatment=treatment)
    planfile=folder/'pair_plan.json'
    if planfile.exists() and desk.read(planfile)!=plan:raise ValueError('配对计划已变化')
    desk.save(planfile,plan)
    lock=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1');lock.acquire()
    original=None
    try:
        ctl=desk.legacy();desk.Coordinator(print).guard()
        ctl.assert_no_local_controller();ctl.assert_local_release(previous);ctl.authenticated_peer(previous)
        state=desk.read(desk_session.CURRENT)
        if not state.get('ended') or state.get('human_trial'):raise ValueError('训练台尚未释放本轮控制')
        if projectile_trial and sha(ROOT/'pvpbot2/punish_light_exploration.py')!=prepared['requires_engine']:
            raise ValueError('独立复测需要已校验的火焰枪候选引擎')
        original=state
        results={}
        for number,role in enumerate(('source','candidate'),1):
            checkpoint=Path(prepared[role])
            if sha(checkpoint/'manifest.json')!=plan[role]:raise ValueError('考前检查点发生变化')
            arm=folder/role;run=ROOT/'runs/live'/(prefix+prepared['source_sha'][:12]+'_'+role)
            label=label_pair[number-1]
            desk.save(desk_session.CURRENT,dict(state,phase='冻结测试',pid=os.getpid(),ended=None,error=None,
                round=number,target=2,completed=number-1,games=0,trial_video_prefix=str(run),
                model=desk.read(checkpoint/'manifest.json')['manifest']['policy_version'],
                policy_label='冻结对照 · '+label,
                opponent_version=opponent['opponent_version'], opponent_sha=opponent['opponent_sha'],
                opponent_binding=opponent, opponent_name=f"火焰枪小刺 · 固定 v{opponent['opponent_version']}"))
            row=series(checkpoint,bundle,seed,run,previous,arm)
            if row['opponent_sha']!=plan['opponent_sha'] or row['checkpoint_sha256']!=plan[role]:
                raise ValueError('实战考卷的身份不符')
            report=tactics.review(row);tactics.videos(report,arm/'video')
            if not all(g['accounted'] for g in report['games']):raise ValueError('实战伤害未对齐')
            desk.save(arm/'review.json',report)
            results[role]=dict(exam=row,opening_health=tactics.opening_health(report),
                stationary=sum(g['stationary_followups'] for g in report['games']),
                lights=sum(g['observed_lights'] for g in report['games']),
                cases={k:tactics.counts(report,k) for k in tactics.KINDS if any(
                    c['kind']==k for g in report['games'] for c in g['cases'])})
            if projectile_trial:
                if any('flame_spear_roll' not in g for g in report['games']):
                    raise ValueError('候选复测缺少火焰枪翻滚动作记录')
                results[role]['projectile_roll']=[g['flame_spear_roll'] for g in report['games']]
            previous=Path(row.get('last_run') or run)
        if results['source']['opening_health']!=results['candidate']['opening_health']:
            raise ValueError('双端角色生命上限不同')
        desk.save(folder/'paired_result.json',dict(arms=results,last_run=str(previous),human_trial=False))
        if projectile_trial and state.get('options',{}).get('ds_round'):
            from pvpbot2 import desk_supervisor
            measured={}
            for role,arm in results.items():
                totals={key:sum(g.get(key,0) for g in arm['projectile_roll']) for key in
                        ('spawns','legal_steps','light_while_roll_legal','requests','confirmed')}
                measured[role]=dict(outcomes=arm['exam']['outcomes'],
                                    net=arm['exam']['mean_opening_hp_fraction_net'],projectile=totals)
            event=dict(event='火焰枪子弹探索复测',arms=measured,
                       要求='按逐组成绩和遇到的子弹次数报告。缺少实战出手机会时写明。')
            try:
                advice=desk.desk_assistant.advise(desk.KEY,event,['report'])
            except (OSError,RuntimeError,ValueError) as exc:
                advice=dict(error=desk.desk_assistant.failure_reason(exc))
            desk.save(folder/'observer.json',advice)
            desk_supervisor.post(event['event'],measured,advice,attention=False)
    finally:
        try:
            if original is not None:desk.save(desk_session.CURRENT,original)
        finally:lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','conduct'));parser.add_argument('folder',type=Path)
    parser.add_argument('source_or_previous_run',type=Path)
    args=parser.parse_args();folder=args.folder.resolve()
    if args.mode=='prepare':prepare(args.source_or_previous_run,folder)
    else:conduct(folder,args.source_or_previous_run.resolve(strict=True))
