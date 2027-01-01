"""Protect a learner while another explores and trains for multiple complete updates."""
from pathlib import Path
import time

from pvpbot2 import desk_mirror, desk_session, desk_supervisor, training_desk as desk
from scripts.train_human_clone import sha


def stalled(results, anchor_sha):
    from . import tactical_review
    from pvpbot2.desk_metrics import fractional_exchange
    comparable = [r for r in results if r.get('opponent_sha')==anchor_sha]
    if len(comparable)<2:
        return False
    for row in comparable[-2:]:
        file = tactical_review.HOME/'selfplay'/f"v{row['version']}"/'review.json'
        if not file.is_file() or row['games']!=6 or row.get('post_exam_supply_unconfirmed'):
            return False
        report=desk.read(file)
        if (report.get('exam')!=row['exam'] or report.get('post_exam_supply_unconfirmed')
                or not all(g['accounted'] for g in report['games'])):
            return False
        net=fractional_exchange(report['games'],'opening_max_hp')
        if net is None or net>=0 or row['outcomes'].get('win',0)>=3:
            return False
    return True


def recent_panels(prior,latest,anchor_sha):
    recent={r['mirror_round']:r for r in prior.get('results',[]) if r.get('selfplay')
            and r['opponent_sha']==anchor_sha and r['mirror_round']<=latest['mirror_round']}
    if len(recent)<2:
        for file in (desk.STATE/'sessions').glob('*/session.json'):
            for row in desk.read(file).get('results',[]):
                if (row.get('selfplay') and row['opponent_sha']==anchor_sha
                        and row['mirror_round']<=latest['mirror_round']):
                    recent.setdefault(row['mirror_round'],row)
    return [recent[n] for n in sorted(recent)[-2:]]


def verify_training_line(record, latest):
    expected=Path(record['next_checkpoint'])
    if sha(expected/'manifest.json')!=record['next_sha']:
        raise ValueError('探索初始模型摘要不符')
    matches={};rows={}
    for receipt in (desk.STATE/'sessions').glob('*/session.json'):
        for row in desk.read(receipt).get('results',[]):
            n=row.get('mirror_round',0)
            if record['decision_round']<n<=latest['mirror_round'] and row.get('selfplay'):
                matches.setdefault(n,set()).add((row['checkpoint'],row['chain']))
                rows[n]=row
    for n in range(record['decision_round']+1,latest['mirror_round']+1):
        if len(matches.get(n,()))!=1:
            raise ValueError(f'第 {n} 轮缺少独立结算的学习方更新')
        target,chain=next(iter(matches[n]))
        completion=desk.read(Path(chain)/'completion.json')
        if (Path(completion['fixed']['source_initial'])!=expected or completion['completed_batches']!=1
                or completion['status']!='completed_all_segments'
                or completion['latest_recoverable_candidate']!=target):
            raise ValueError('备选学习方的训练轮次未连续承接')
        expected=Path(target)
    if expected!=Path(latest['checkpoint']):
        raise ValueError('最近模型与独立训练分支不一致')
    return [rows[n] for n in sorted(rows)]


def nominate_snapshot(rows, *, check_transfers=False):
    """Screen by genuine same-opponent improvement. Independent fixed panels decide retention."""
    scored=[]
    for row in rows:
        if row.get('games')!=6 or row.get('tactical_review_error') or row.get('post_exam_supply_unconfirmed'):
            continue
        before=desk_session.before_exam(desk.read(Path(row['chain'])/'completion.json'))
        if (not before or before['protocol']!=row['protocol'] or before['opponent_sha']!=row['opponent_sha']
                or before.get('games')!=6 or before['version']+1!=row['version']
                or any(entry.get('mean_opening_hp_fraction_net') is None for entry in (before,row))):
            continue
        wins=row['outcomes'].get('win',0)
        delta=wins-before['outcomes'].get('win',0)
        net=row['mean_opening_hp_fraction_net']-before['mean_opening_hp_fraction_net']
        scored.append((row,(delta,net,wins,row['mirror_round'])))
    if not scored:return rows[-1],[]
    def candidate(r):
        # Nomination only. The same two independent panels still decide retention.
        watch=r.get('spacing_watch') or {}
        return (watch.get('change_peer') is False and (watch.get('exam') or {}).get('games')==6
                and r['outcomes'].get('win',0)>=3 and r['mean_opening_hp_fraction_net']>0)
    eligible=[item for item in scored if candidate(item[0])] if check_transfers else []
    return max(eligible or scored,key=lambda item:item[1])[0],[dict(version=r['version'],round=r['mirror_round'],
        win_change=rank[0],fraction_change=rank[1],wins=rank[2],
        **({'positive_panel':candidate(r)} if check_transfers else {})) for r,rank in scored]


def fixed_opponents(specs):
    if len(specs)!=2:raise ValueError('选留需要两名冻结历史对手')
    result=[]
    for spec in specs:
        path=Path(spec['bundle'])
        opponent=desk_mirror.frozen_model(path,expected_sha=spec['sha'])
        if opponent['opponent_version']!=spec['version']:raise ValueError('冻结历史对手版本不符')
        result.append(path)
    if specs[0]['sha']==specs[1]['sha']:raise ValueError('历史对手重复')
    return result


def development_request(folder, protected_sha, start_after, *, interaction_conditioned=False):
    """Give a competitive challenger another training branch while the verified policy stays protected."""
    measured=desk.read(folder/'result.json')
    panels=measured['panels']
    if not measured['use_alternative'] or len(panels)!=2:
        return None
    wins=[p['incumbent']['wins']-p['alternative']['wins'] for p in panels]
    net=sum(p['incumbent']['net_fraction']-p['alternative']['net_fraction'] for p in panels)
    if min(wins)<0 or sum(wins)<=0 or net<=0:
        return None
    plan=desk.read(folder/'plan.json')
    nomination=desk.read(folder/'nomination.json')
    checkpoint=Path(nomination['contender'])
    digest=sha(checkpoint/'manifest.json')
    if (plan['protected']!='alternative' or plan['games_per_arm']!=6 or len({p['sha'] for p in plan['opponents']})!=2
            or plan['identities']['incumbent']!=digest or nomination['contender_sha']!=digest):
        raise ValueError('继续探索的候选与两套固定考试不符')
    index=folder/'development_parent.json'
    desk.save(index,dict(checkpoint=dict(path=str(checkpoint),manifest_sha256=digest),
                         result_sha=sha(folder/'result.json'),win_differences=wins,combined_net_difference=net))
    request=folder/('interaction_request.json' if interaction_conditioned else 'development_request.json')
    desk.save(request,dict(after_comparison=str(folder),protected_sha=protected_sha,start_after_round=start_after,
                           checkpoint=str(checkpoint),checkpoint_sha=digest,review=str(index),review_sha=sha(index),
                           exact_weights=not interaction_conditioned,interaction_conditioned=interaction_conditioned))
    return request


def next_source(co, prior, latest):
    """Called under the desk mutex, before the next finite training session."""
    course = desk.read(desk_mirror.SELFPLAY)
    cfg = course.get('learner_search')
    if not cfg or not latest.get('selfplay'):
        return None
    root = desk_mirror.SELFPLAY.parent/'learner_branches'
    ledger = root/'search.json'
    record = desk.read(ledger) if ledger.is_file() else {}
    current = Path(latest['checkpoint'])
    digest = sha(current/'manifest.json')
    number = latest['mirror_round']
    if record.get('decision_at_sha') == digest:
        target=Path(record['next_checkpoint'])
        if sha(target/'manifest.json')!=record['next_sha']:
            raise ValueError('记录中的学习方检查点已变化')
        return target
    if record.get('stage')=='training':
        if number < record['compare_at_round']:
            return None
        if latest.get('tactical_review_error') or latest.get('post_exam_supply_unconfirmed'):
            return None
        from . import learner_comparison as trial
        line=verify_training_line(record,latest)
        protected=Path(record['protected'])
        if sha(protected/'manifest.json')!=record['protected_sha']:
            raise ValueError('保留策略检查点的摘要不符')
        first=Path(latest['opponent_bundle'])
        second=Path(latest['confirmation_opponent']['opponent_bundle'])
        folder=root/f"exam_{number}_{digest[:12]}"
        contender=latest
        if cfg.get('fixed_selection_opponents'):
            first,second=fixed_opponents(cfg['fixed_selection_opponents'])
            contender,development=nominate_snapshot(line,check_transfers=record.get('check_transfers',False))
            proposal=dict(tip=str(current),tip_sha=digest,contender=contender['checkpoint'],
                          contender_sha=sha(Path(contender['checkpoint'])/'manifest.json'),development=development)
            file=folder/'nomination.json'
            if file.exists() and desk.read(file)!=proposal:raise ValueError('已封存的中途版本提名发生变化')
            desk.save(file,proposal)
        co.guard()
        try:
            # Bind the independent panel's seed before seeing either learner's results.
            seed=910271 if cfg.get('fixed_selection_opponents') else int(digest[-8:],16)%(2**30-1)
            if seed==744194:
                seed+=1
            first_seed=348127 if cfg.get('fixed_selection_opponents') else 744194
            # An in-progress trial keeps its sealed seeds through restarts.
            if (folder/'plan.json').exists():first_seed=desk.read(folder/'plan.json')['seeds'][0]
            measured=trial.run(folder,contender,protected,[first,second],prior,protected='alternative',
                               first_seed=first_seed,second_seed=seed,previous_chain=latest['chain'])
            co.guard()
            if contender['checkpoint']!=str(current):
                target=trial.select_checkpoint(folder,latest,protected,contender=Path(contender['checkpoint']))
            else:
                target=trial.select_checkpoint(folder,latest,protected) if measured['use_alternative'] else current
        except BaseException as exc:
            state=desk.read(desk_session.CURRENT)
            interrupted=dict(state,phase='已停止' if isinstance(exc,InterruptedError) else '训练异常',
                search_comparison=str(folder),error=str(exc),ended=time.time())
            if state.get('session')==prior.get('session') and state.get('trial_video_prefix'):
                # The owning desk also persists its in-memory state on exit. Keep
                # the exact interrupted arm available for an explicit resume.
                prior.update(interrupted)
            desk.save(desk_session.CURRENT,interrupted)
            raise
        desk.save(desk_session.CURRENT,dict(prior,learner_comparison=str(folder/'result.json')))
        decision=dict(stage='settled', decision_at_sha=digest, decision_round=number,
                      next_checkpoint=str(target), next_sha=sha(target/'manifest.json'),
                      protected=str(target),protected_sha=sha(target/'manifest.json'), comparison=str(folder))
        if cfg.get('fixed_selection_opponents'):
            winner='alternative' if measured['use_alternative'] else 'incumbent'
            if any(panel[winner]['wins']<3 or panel[winner]['net_fraction']<=0 for panel in measured['panels']):
                decision['resume_search_after_round']=number+1
                origin=Path(record['next_checkpoint']).parent/'prepared.json'
                # A retained policy has already had six real updates without parameter perturbation.
                # Keep its tested weights on disk while the next branch tries a distinct response.
                diversify=bool(cfg.get('interaction_search') and origin.is_file() and
                               desk.read(origin).get('experiment')=='retained_selfplay_archive')
                request=development_request(folder,decision['protected_sha'],number+1,interaction_conditioned=diversify)
                if request:
                    decision['development_request']=str(request)
        desk.save(ledger,decision)
        return target
    band=desk.read(current/'manifest.json')['manifest']['full_tactics_configuration']['config'].get('spacing_band_preference',{})
    if cfg.get('learn_distance_without_occupancy_cost') and band.get('maximum_cost_hp_per_second',0)>0:
        from .guard_prior_trial import prepare
        folder=root/f'free_distance_{number}_{digest[:12]}'
        if (folder/'prepared.json').is_file():
            stamp=desk.read(folder/'prepared.json')
            target=Path(stamp['candidate'])
            if (stamp['experiment']!='remove_distance_occupancy_cost' or stamp['source_sha']!=digest
                    or sha(target/'manifest.json')!=stamp['candidate_sha']):raise ValueError('距离配置迁移收据不符')
        else:
            target=prepare(current,folder,drop_distance_band=True)
        co.guard()
        desk.save(ledger,dict(stage='settled',decision_at_sha=digest,decision_round=number,
                             next_checkpoint=str(target),next_sha=sha(target/'manifest.json'),
                             protected=str(target),protected_sha=sha(target/'manifest.json'),previous_comparison=record.get('comparison')))
        return target
    retained=None
    for request in (cfg.get('retained_spacing_trial'),record.get('development_request')):
        if not request or record.get('stage')!='settled':
            continue
        requested=desk.read(Path(request))
        if (record.get('comparison')==requested['after_comparison'] and number==requested['start_after_round']
                and record['protected_sha']==requested['protected_sha']):
            retained=Path(requested['checkpoint'])
            index=Path(requested['review'])
            if (sha(retained/'manifest.json')!=requested['checkpoint_sha'] or sha(index)!=requested['review_sha']
                    or desk.read(index)['checkpoint']['manifest_sha256']!=requested['checkpoint_sha']):
                raise ValueError('留存的实战模型与录像索引身份不匹配')
            break
    retry_at=record.get('resume_search_after_round')
    retry=retry_at is not None and number>=retry_at
    if not retained and not retry and (number < cfg['first_round'] or number-record.get('decision_round',0)<cfg['training_rounds']):
        return None
    if not retained and not retry and (record or number!=cfg['first_round']) and not stalled(
            recent_panels(prior,latest,course['anchor_sha']),course['anchor_sha']):
        return None
    seed=int(digest[:8],16)
    folder=root/f'search_{number}_{digest[:12]}'
    protected=Path(record.get('protected',str(current)))
    if record and sha(protected/'manifest.json')!=record['protected_sha']:
        raise ValueError('原保留学习方身份不符')
    from .policy_space_trial import prepare
    interaction=cfg.get('interaction_search') if not retained or requested.get('interaction_conditioned') else None
    calibration_spec=interaction or cfg
    if retained and interaction and requested.get('interaction_conditioned'):
        folder=folder.with_name(f"{folder.name}_interaction_{requested['checkpoint_sha'][:12]}_{interaction['calibration_sha'][:12]}")
    evidence=requested.get('outcome_direction') if retained else None
    if evidence:folder=folder.with_name(folder.name+'_outcome_'+evidence['sha'][:12])
    calibration=Path(calibration_spec['calibration'])
    if sha(calibration)!=calibration_spec['calibration_sha']:
        raise ValueError('自博弈探索的校准状态摘要不符')
    if retained and requested.get('exact_weights'):
        from .learner_comparison import copy_learner
        # A boundary handoff may leave a different, uncommitted exploration
        # proposal for this same round. Keep both artifacts independently verifiable.
        folder=folder.with_name(f"{folder.name}_archive_{requested['checkpoint_sha'][:12]}_{requested['review_sha'][:12]}")
        retained_config=desk.read(retained/'manifest.json')['manifest']['full_tactics_configuration']['sha256']
        if retained_config!=desk.read(current/'manifest.json')['manifest']['full_tactics_configuration']['sha256']:
            raise ValueError('历史学习方与现在的实战规则不符')
        info=dict(source=str(current),source_sha=digest,archive_from=str(retained),archive_sha=requested['checkpoint_sha'],
                  evidence_sha=requested['review_sha'],experiment='retained_selfplay_archive',version=latest['version']+1,PPO_updates=0)
        target=copy_learner(retained,folder/'checkpoint',info,'archive_initialization')
    elif (folder/'prepared.json').is_file():
        proposal=desk.read(folder/'prepared.json')
        target=Path(proposal['candidate'])
        if (proposal['source_sha']!=digest or proposal['seed']!=seed or proposal['calibration_sha']!=calibration_spec['calibration_sha']
                or (retained and proposal.get('archive_sha')!=sha(retained/'manifest.json'))
                or proposal.get('outcome_evidence')!=evidence
                or proposal['candidate_sha']!=sha(target/'manifest.json')):
            raise ValueError('已生成探索策略的来源不符')
    else:
        target=prepare(retained or current,calibration,folder,seed,distance_conditioned=bool(cfg.get('distance_conditioned_search')),
                       archive_parent=current if retained else None,interaction_conditioned=bool(interaction),
                       outcome_direction=evidence)
    co.guard()
    desk.save(ledger,dict(stage='training',decision_at_sha=digest,decision_round=number,
                          next_checkpoint=str(target),next_sha=sha(target/'manifest.json'),
                          protected=str(protected),protected_sha=sha(protected/'manifest.json'),
                          check_transfers=bool(course.get('spacing_watch')),
                          compare_at_round=number+cfg['training_rounds']))
    desk_supervisor.post('保留当前策略，备选学习方开始独立自博弈',
        dict(原版本=latest['version'],备选初始版本=latest['version']+1,下一次对照轮=number+cfg['training_rounds']),
        None,attention=False)
    return target
