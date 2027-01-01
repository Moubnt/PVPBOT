"""Use a closed desk boundary to check a held-peer snapshot on a different frozen peer."""
from collections import Counter
import os
from pathlib import Path
import time

from pvpbot2 import training_desk as desk, desk_mirror as mirror, desk_session as session
from pvpbot2 import desk_supervisor
from pvpbot2.input_runtime import WindowsControlMutex
from scripts.train_human_clone import sha
from scripts.desk import branch_segments, tactical_review, spacing_watch


def evidence(report):
    games = report['games']
    net = tactical_review.fractional_exchange(games, 'opening_max_hp')
    if (len(games)!=6 or len({g['episode'] for g in games})!=6 or net is None or
            not all(g['accounted'] for g in games)):
        raise ValueError('独立压力复测需要六场完整对账')
    exchanges = spacing_watch.summarize([spacing_watch.classify(g,g['close_exchanges']) for g in games])
    wins = [g for g in games if g['outcome']=='win']
    hits = [g for g in games if g['first_light_whiff_hits']]
    first = [g for g in hits if g['outcome']=='win']
    mobile = [g for g in wins if any(x['damage_during']==0 for x in g['backroll_spacing'])
              and any(x['clean_hit'] for x in g['guard_cancel_light'])
              and 2*g['close_exchanges']['enemy_damage_with_self_damage_0p8s'] <
                  g['close_exchanges']['enemy_damage_edges']]
    return dict(outcomes=dict(Counter(g['outcome'] for g in games)),net=net,mutual=exchanges['mutual'],
                first_hits=len(hits),first_wins=len(first),mobile_wins=len(mobile),
                after_miss=sum(any(h['pressed_after_miss'] for h in g['first_light_whiff_hits']) for g in games),
                worthy=(len(wins)>=3 and net>0 and exchanges['mutual']<3 and
                        ((len(hits)>=2 and bool(first)) or len(mobile)>=2)))


def independent_panel(report):
    score=evidence(report)
    wins=[g for g in report['games'] if g['outcome']=='win']
    def technique(g):
        return bool(g['first_light_whiff_hits'] or any(x['clean_hit'] for x in g['guard_cancel_light']))
    demonstrated=[g for g in wins if technique(g)]
    score.update(technique_wins=len(demonstrated),guard_wins=sum(
        any(x['clean_hit'] for x in g['guard_cancel_light']) for g in wins),
        backroll_games=sum(bool(g['backroll_spacing']) for g in report['games']))
    score['review_mobile']=(len(wins)>=3 and score['net']>0 and score['mutual']<3 and len(demonstrated)>=2)
    return score


def run(folder):
    plan=desk.read(folder/'plan.json')
    independent=plan.get('protocol')=='holdout_three_peers_v1'
    count=3 if independent else 2
    if (len(plan['seeds'])!=count or len(plan['opponents'])!=count or
            len(set(plan['seeds']))!=count or len({x['sha'] for x in plan['opponents']})!=count):
        raise ValueError('复测需要足够的独立种子和冻结对手')
    co=desk.Coordinator(print)
    lock=WindowsControlMutex('Global\\PVPBOT2_DESK_SESSION_V1')
    lock.acquire()
    closed=None
    try:
        co.guard()
        state=desk.read(session.CURRENT)
        tip=desk.read(session.LATEST)
        ticket=desk.read(Path(state['chain'])/'experiment_handoff.json')
        if (state['session']!=plan['session'] or not state.get('ended') or
                ticket['session']!=state['session'] or ticket['version']!=tip['version'] or
                ticket['completed']!=state['completed'] or tip['mirror_round']!=plan['after_round'] or
                state.get('human_trial') or session.HUMAN_TRIAL.exists() or
                state['phase']!='已完成' or state.get('error') or tip['chain']!=state['chain']):
            raise ValueError('训练台没有结算指定交接轮次')
        prior=Path(desk.read(Path(state['chain'])/'completion.json')['current_run'])
        closed=state
        ctl=desk.legacy()
        ctl.assert_no_local_controller()
        ctl.assert_local_release(prior)
        ctl.authenticated_peer(prior)
        scores=[]
        for i,spec in enumerate(plan['opponents']):
            co.guard()
            source=Path(plan['checkpoint'])
            bundle=Path(spec['bundle'])
            peer=mirror.frozen_model(bundle,expected_sha=spec['sha'])
            seed=plan['seeds'][i]
            if (peer['opponent_version']!=spec['version'] or sha(source/'manifest.json')!=plan['source_sha']):
                raise ValueError('封存复测对象或种子不符')
            version=ctl.verify_checkpoint(source)['policy_version']
            if version!=plan['version']:raise ValueError('复测版本不一致')
            dest=folder/f'check_{i+1}'
            live=desk.ROOT/'runs/live'/f"spacing_transfer_v{version}_{seed}"
            desk.save(session.CURRENT,dict(state,phase='冻结测试',pid=os.getpid(),ended=None,
                      policy_label='驻留后独立复测',updated=time.time(),model=version,
                      opponent_version=spec['version'],opponent_name=f"固定 v{spec['version']}",
                      trial_video_prefix=str(live),games=0,exam_target=6))
            row=branch_segments.series(source,bundle,seed,live,prior,dest)
            if (row['checkpoint_sha256']!=plan['source_sha'] or row['opponent_sha']!=spec['sha'] or
                    row['version']!=version):
                raise ValueError('复测实际模型和陪练与封存条件不符')
            prior=Path(row.get('last_run') or live)
            tactical_review.confirmation_stop(prior)
            report=tactical_review.review(row)
            if tactical_review.opening_health(report)!=plan['health']:
                raise ValueError('复测实际角色血量与原考试不符')
            score=independent_panel(report) if independent else evidence(report)
            scores.append(dict(score,peer=spec['version']))
            desk.save(dest/'exam.json',row)
            desk.save(dest/'review.json',report)
            tactical_review.videos(report,dest/'video',range(6))
            desk.save(dest/'score.json',score)
            if not independent and not score['worthy']:break
        co.guard()
        ctl.assert_no_local_controller()
        ctl.assert_local_release(prior)
        ctl.authenticated_peer(prior)
        candidate=(len(scores)==2 and all(x['worthy'] for x in scores))
        if independent:
            candidate=all(x['review_mobile'] for x in scores[:2])
        receipt=dict(model=plan['version'],plan_sha=sha(folder/'plan.json'),scores=scores,
                     last_run=str(prior),inspect_video=candidate)
        desk.save(folder/'result.json',receipt)
        if closed['options']['ds_round']:
            event=dict(event='驻留后的跨对手验证',版本=plan['version'],压力测试=scores)
            try:advice=desk.desk_assistant.advise(desk.KEY,event,['report'])
            except Exception as error:advice=dict(error=desk.desk_assistant.failure_reason(error))
            desk_supervisor.post(event['event'],event,advice,attention=True)
        desk.save(session.CURRENT,dict(closed,phase='等待录像复核' if candidate else '已完成',
                  ended=time.time(),updated=time.time(),transfer_review=str(folder/'result.json')))
        return receipt
    except BaseException as error:
        if closed is not None:
            latest=desk.read(session.CURRENT)
            desk.save(session.CURRENT,dict(latest,phase='已停止' if isinstance(error,InterruptedError)
                      else '训练异常',ended=time.time(),error=str(error),transfer_plan=str(folder/'plan.json')))
        raise
    finally:
        lock.close()
