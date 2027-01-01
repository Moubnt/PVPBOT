"""Compare two complete learner policies on the host, with the same frozen opponents."""
from pathlib import Path
from collections import Counter
import os
import time

from pvpbot2 import desk_session, desk_supervisor, training_desk as desk
from pvpbot2.desk_metrics import fractional_exchange
from scripts.desk import tactical_review
from scripts.desk.branch_segments import series
from scripts.train_human_clone import sha


def score(report):
    games = report['games']
    if len(games) != 6 or not all(g['accounted'] for g in games):
        raise ValueError('缺少六场已对账的冻结对局')
    net = fractional_exchange(games, 'opening_max_hp')
    if net is None:
        raise ValueError('缺少逐局双方血量上限')
    return dict(wins=sum(g['outcome'] == 'win' for g in games), net_fraction=net,
                outcomes=dict(Counter(g['outcome'] for g in games)),
                clean_techniques=dict(Counter(k for g in games for k in {c['kind'] for c in g['cases']})),
                games=[dict(episode=g['episode'], outcome=g['outcome'], clean=[c['kind'] for c in g['cases']],
                            observed_lights=g['observed_lights'], stationary_followups=g['stationary_followups'])
                       for g in games])


def improves(reference, alternative):
    return (alternative['wins'] >= reference['wins']
            and alternative['net_fraction'] > reference['net_fraction'])


def use_alternative(panels, protected):
    contender = 'alternative' if protected=='incumbent' else 'incumbent'
    improved = (all(improves(p[protected],p[contender]) for p in panels)
                and sum(p[contender]['wins']-p[protected]['wins'] for p in panels)>0)
    return improved if contender=='alternative' else not improved


def run(folder, latest, alternate, opponents, initial_state, *, protected='incumbent', first_seed=744194, second_seed=910271, previous_chain=None):
    """Requires the training desk's control mutex. All trials start at a fresh boundary."""
    source = Path(latest['checkpoint'])
    verify = desk.legacy().verify_checkpoint
    primary, other = verify(source), verify(alternate)
    sources = {'incumbent': source, 'alternative': alternate}
    identities = {'incumbent': primary['manifest_sha256'], 'alternative': other['manifest_sha256']}
    if identities['incumbent'] == identities['alternative']:
        raise ValueError('两个学习方检查点相同')
    configs = [desk.read(p/'manifest.json')['manifest']['full_tactics_configuration']['sha256']
               for p in sources.values()]
    if len(set(configs)) != 1 or len({desk.read(o)['manifest_sha256'] for o in opponents}) != 2:
        raise ValueError('需要相同的战斗配置和两名不同的冻结陪练')
    if (protected not in sources or first_seed==second_seed or
            any(type(value) is not int or not 0<=value<2**30 for value in (first_seed,second_seed))):
        raise ValueError('缺少应当保留的原策略')
    plan = dict(sources={k:str(p) for k,p in sources.items()}, identities=identities, config=configs[0],
                opponents=[dict(path=str(o),sha=desk.read(o)['manifest_sha256']) for o in opponents],
                seeds=[first_seed, second_seed], games_per_arm=6,
                rule='two matched panels, at least as many wins and better fraction net on each, more total wins')
    if protected!='incumbent':
        plan['protected']=protected
    if (folder/'plan.json').exists() and desk.read(folder/'plan.json') != plan:
        raise ValueError('原封存对照条件已变化')
    desk.save(folder/'plan.json',plan)
    if (folder/'result.json').is_file():
        result=desk.read(folder/'result.json')
        saved=[]
        for i in range(2):
            scores={}
            protocols,health=[],[]
            for arm,path in sources.items():
                place=folder/f'{folder.name}_p{i+1}_{arm}'
                row,report=desk.read(place/'exam.json'),desk.read(place/'review.json')
                if (Path(row['checkpoint'])!=path or row['opponent_sha']!=plan['opponents'][i]['sha']
                        or report['exam']!=row['exam'] or report['version']!=row['version']):
                    raise ValueError('已结算对照的模型或考卷身份不符')
                scores[arm]=score(report)
                protocols.append(report['protocol']);health.append(tactical_review.opening_health(report))
            if protocols[0]!=protocols[1] or health[0]!=health[1]:
                raise ValueError('已结算的两侧考卷协议不一致')
            saved.append(scores)
        if saved!=result['panels'] or use_alternative(saved,protected)!=result['use_alternative']:
            raise ValueError('所保存的判定与逐局结果不符')
        return result
    previous = Path(desk.read(Path(previous_chain or latest['chain'])/'completion.json')['current_run'])
    summaries = []
    for i, opponent in enumerate(opponents):
        progress=desk.read(folder/'progress.json') if (folder/'progress.json').is_file() else {}
        closed=progress.get('panels',[])
        if i<len(closed):
            pair={}; protocols=[]; hp=[]
            for arm,path in sources.items():
                place=folder/f'{folder.name}_p{i+1}_{arm}'
                row=desk.read(place/'exam.json'); report=desk.read(place/'review.json')
                exam=Path(row['exam'])
                if row.get('segments'):
                    sealed=desk.read(exam)
                    if sealed!=row or sealed['seed']!=plan['seeds'][i]:raise ValueError('已结算分段考卷身份不符')
                    signature=row['matched_protocol']
                    ids=[g['episode_id'] for seg in row['segments'] for g in seg['rows']]
                else:
                    panel=next(v for v in desk.read(exam)['results'] if v['policy_kind']=='model')
                    cfg=desk.read(exam.parent.parent/'configuration.json')
                    if cfg['frozen_model_opponent']!=desk.read(opponent) or panel['seed']!=plan['seeds'][i]:
                        raise ValueError('已结算对照的游戏条件已变化')
                    signature=tactical_review.signature(cfg,panel,run=exam.parent.parent,review_version=report['review_version'])
                    ids=[g['episode_id'] for g in panel['rows']]
                if (Path(row['checkpoint'])!=path or sha(path/'manifest.json')!=identities[arm]
                        or row['opponent_sha']!=plan['opponents'][i]['sha'] or report['exam']!=str(exam)
                        or report['version']!=row['version'] or report['protocol']!=signature
                        or [g['episode'] for g in report['games']]!=ids):
                    raise ValueError('已结算对照的证据不匹配')
                pair[arm]=score(report);protocols.append(signature);hp.append(tactical_review.opening_health(report))
            if pair!=closed[i] or protocols[0]!=protocols[1] or hp[0]!=hp[1]:raise ValueError('已结算对照的两侧条件变化')
            summaries.append(pair)
            previous=Path(progress['last_run'])
            continue
        pair = {}
        protocols, hp = [], []
        for arm in (('incumbent','alternative') if i == 0 else ('alternative','incumbent')):
            checkpoint = sources[arm]
            seed = plan['seeds'][i]
            label = f'{folder.name}_p{i+1}_{arm}'
            live = desk.ROOT/'runs/live'/label
            place = folder/label
            spec = desk.read(opponent)
            version = desk.read(desk.ROOT/spec['manifest_path'])['source']['policy_version']
            policy = desk.read(checkpoint/'manifest.json')['manifest']['policy_version']
            if seed==744194 and arm=='incumbent' and i==0 and latest['opponent_sha']==spec['manifest_sha256']:
                # The ordinary desk already closed this exact exam. Its detailed per-game review
                # survives retention. Bind it to the actual panel before using it in the comparison.
                ref = tactical_review.HOME/'selfplay'/f"v{latest['version']}"/'review.json'
                report = desk.read(ref)
                path = Path(latest['exam'])
                panel = next(p for p in desk.read(path)['results'] if p['policy_kind']=='model')
                cfg = desk.read(path.parent.parent/'configuration.json')
                if (panel['seed']!=seed or cfg['frozen_model_opponent']!=spec or report['exam']!=str(path)
                        or report['version']!=policy or report.get('post_exam_supply_unconfirmed')
                        or cfg['full_tactics_configuration']['sha256']!=configs[0]
                        or report['protocol']!=tactical_review.signature(cfg,panel,run=path.parent.parent)
                        or [g['episode'] for g in report['games']]!=[r['episode_id'] for r in panel['rows']]):
                    raise ValueError('主线固定考卷身份或逐局记录不符')
                row = latest
            else:
                desk.save(desk_session.CURRENT,dict(initial_state,phase='冻结测试',ended=None,error=None,
                    pid=os.getpid(),updated=time.time(),trial_video_prefix=str(live),games=0,exam_target=6,
                    model=policy,policy_label='我方 · '+('当前学习方' if arm=='incumbent' else '保留策略' if protected=='alternative' else '历史策略分支'),
                    opponent_version=version,opponent_name=f'冻结小刺 v{version}'))
                row = series(checkpoint,opponent,seed,live,previous,place)
                if row['checkpoint_sha256']!=identities[arm] or row['opponent_sha']!=spec['manifest_sha256']:
                    raise ValueError('对照实战身份不符')
                report = tactical_review.review(row)
                previous = Path(row.get('last_run') or live)
                tactical_review.videos(report,place/'video')
            if sha(checkpoint/'manifest.json')!=identities[arm]:
                raise ValueError('考卷期间源模型变化')
            protocols.append(report['protocol'])
            hp.append(tactical_review.opening_health(report))
            pair[arm] = score(report)
            desk.save(place/'review.json',report)
            desk.save(place/'exam.json',row)
        if protocols[0]!=protocols[1] or hp[0]!=hp[1]:
            raise ValueError('两套策略未在相同实战条件下比较')
        summaries.append(pair)
        desk.save(folder/'progress.json',dict(panels=summaries,last_run=str(previous)))
    qualified = use_alternative(summaries,protected)
    result = dict(panels=summaries, use_alternative=qualified, last_run=str(previous), human_trial=False)
    desk.save(folder/'result.json',result)
    lightweight = [{a: {k:p[a][k] for k in ('wins','net_fraction','clean_techniques')} for a in sources}
                   for p in summaries]
    event = dict(event='两套我方策略在两名冻结小刺陪练上的实测',逐对手对照=lightweight,采用备选继续采样=qualified)
    advice = None
    if initial_state['options']['ds_round'] or initial_state['options']['ds_fault']:
        try:
            advice = desk.desk_assistant.advise(desk.KEY,event,['report'])
        except Exception as exc:
            advice = dict(error=desk.desk_assistant.failure_reason(exc))
    desk_supervisor.post(event['event'],event,advice,attention=True)
    from .retain import learner_exam_runs
    for _, closed in learner_exam_runs():
        if closed.name.startswith(folder.name+'_'):
            desk_session.compact({'attempts':[dict(run=str(closed),status='stopped_after_bounded_run')]})
    return result


def select_checkpoint(folder, latest, alternate, *, contender=None):
    """Assign the chosen learner a new desk version. Keep its own PPO/Adam history."""
    plan = desk.read(folder/'plan.json')
    winner='alternative' if desk.read(folder/'result.json')['use_alternative'] else 'incumbent'
    tip=Path(latest['checkpoint'])
    tested=contender or tip
    if (plan['identities']['alternative'] != sha(alternate/'manifest.json')
            or plan['identities']['incumbent'] != sha(tested/'manifest.json')
            or (winner=='incumbent' and contender is None)):
        raise ValueError('缺少匹配的学习方对照结果')
    source_sha=sha(tip/'manifest.json')
    if contender is not None:
        nomination=desk.read(folder/'nomination.json')
        if (nomination['tip']!=str(tip) or nomination['tip_sha']!=source_sha
                or nomination['contender']!=str(tested) or nomination['contender_sha']!=plan['identities']['incumbent']):
            raise ValueError('候选版本与结算前封存的学习分支不符')
    selected=alternate if winner=='alternative' else tested
    target = folder/'selected'/'checkpoint'
    info = dict(source=latest['checkpoint'],source_sha=source_sha,
                selected_from=str(selected),selected_sha=plan['identities'][winner],
                comparison=str(folder/'result.json'),comparison_sha=sha(folder/'result.json'),
                version=latest['version']+1,PPO_updates=0)
    if contender is not None:
        info.update(selected_arm=winner,nomination_sha=sha(folder/'nomination.json'))
    return copy_learner(selected,target,info,'learner_selection')


def copy_learner(selected,target,info,field):
    from copy import deepcopy
    import numpy as np
    import torch
    from pvpbot2.boundary_ppo import BoundaryMaskablePPO
    from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
    from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
    receipt = target.parent/'prepared.json'
    if receipt.is_file():
        stamp = desk.read(receipt)
        if any(stamp.get(k)!=v for k,v in info.items()) or stamp['candidate_sha']!=sha(target/'manifest.json'):
            raise ValueError('已选学习方的收据不匹配')
        return target
    torch.set_num_threads(1)
    rng = {'scenario':np.random.default_rng(0)}
    model, metadata, extra = load_checkpoint(selected, env=None, device='cpu',
                                             model_class=BoundaryMaskablePPO,generators=rng)
    if model.rollout_buffer.pos or model._last_obs is not None:
        raise ValueError('须从独立的新局恢复所选学习方')
    version = info['version']
    before = (parameter_hashes(model),optimizer_state_hashes(model),model.num_timesteps,model._n_updates)
    model.boundary_policy_version = version
    if isinstance(extra,dict):
        extra['policy_version'] = version
    manifest = deepcopy(metadata['manifest'])
    manifest.update(policy_version=version,policy_id=f'mirror_selected_v{version}',learning_role='main')
    manifest[field]=info
    save_checkpoint(model,target,manifest=manifest,extra_state=extra,generators=rng,
                    fixed_normalization=metadata['normalization']['config'])
    check,_,_ = load_checkpoint(target,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    if before!=(parameter_hashes(check),optimizer_state_hashes(check),check.num_timesteps,check._n_updates):
        raise ValueError('所选学习方的参数、优化器或计数发生变化')
    desk.save(receipt,dict(info,candidate=str(target),candidate_sha=sha(target/'manifest.json')))
    return target


def take_handoff(folder):
    from pvpbot2.input_runtime import WindowsControlMutex
    co = desk.Coordinator(lambda event:None)
    request = desk.read(folder/'request.json')
    transfer = desk.read(folder/'handoff.json')
    marker = desk.ROOT/'runs/PAUSE'
    mutex = WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    mutex.acquire()
    initial = None
    try:
        state,latest = desk.read(desk_session.CURRENT),desk.read(desk_session.LATEST)
        if ((desk.ROOT/'runs/STOP').exists() or desk_session.HUMAN_TRIAL.exists()
                or state.get('session')!=request['session'] or not state.get('ended')
                or latest!=transfer['last'] or latest['chain']!=request['chain']
                or latest['mirror_round']!=request['round'] or transfer['ticket']!=request['ticket']):
            raise RuntimeError('训练台、停止信号或已结算模型已变化')
        match = desk.read(Path(latest['chain'])/'completion.json')
        if match['status']!='completed_all_segments' or match.get('pending_evaluation'):
            raise ValueError('上一轮还没有完成冻结结算')
        previous = Path(match['current_run'])
        ctl = desk.legacy()
        tactical_review.confirmation_stop(previous)
        ctl.assert_no_local_controller()
        ctl.assert_local_release(previous)
        ctl.authenticated_peer(previous)
        archived = folder/'boundary_pause'
        if marker.exists() and not archived.exists():
            snap = desk_session.stop_snapshot(marker)
            if snap is None or snap[-1]!=request['ticket'].encode():
                raise InterruptedError('收到其他暂停，保留原信号')
            marker.rename(archived)
            if desk_session.stop_snapshot(archived)!=snap:
                if not marker.exists():
                    archived.rename(marker)
                raise InterruptedError('交接期间暂停信号变化')
        if not archived.is_file() or archived.read_text('utf8')!=request['ticket']:
            raise RuntimeError('找不到本次交接的凭据')
        co.guard()
        initial = state
        alternate = Path(request['alternate'])
        result = run(folder,latest,alternate,list(map(Path,request['opponents'])),state)
        fresh = Path(result['last_run'])
        co.guard()
        tactical_review.confirmation_stop(fresh)
        ctl.assert_no_local_controller(); ctl.assert_local_release(fresh); ctl.authenticated_peer(fresh)
        target = select_checkpoint(folder,latest,alternate) if result['use_alternative'] else Path(latest['checkpoint'])
        desk.save(desk_session.CURRENT,dict(state,phase='已完成',error=None,ended=time.time(),
                                            learner_comparison=str(folder/'result.json')))
    except BaseException as exc:
        if initial:
            status = dict(desk.read(desk_session.CURRENT),phase='已停止' if isinstance(exc,InterruptedError) else '训练异常',
                          error=str(exc),ended=time.time(),learner_comparison=str(folder))
            desk.save(desk_session.CURRENT,status)
        raise
    finally:
        mutex.close()
    co.guard()
    desk_session.run(co,state['options'],initial_checkpoint=target)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('closed_round_folder',type=Path)
    args=parser.parse_args()
    take_handoff(args.closed_round_folder.resolve(strict=True))
