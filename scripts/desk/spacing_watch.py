"""Detect losing exchanges in completed mirror bouts and schedule frozen peers."""
from collections import Counter
import math
from pathlib import Path

from pvpbot2 import training_desk as desk
from scripts.desk import tactical_review


def bilateral_stationary(group, positions):
    """Count observed, repeated near-range Light onsets on both machines from the host's clock."""
    last = [None, None]
    counts = [0, 0]
    previous = None
    for step in group:
        frame = step['before']
        xy = positions.get(frame['sample_id'])
        now = frame['sampled_at']
        if not frame['valid'] or frame['external_gap'] or not xy or math.dist(*xy) >= 2.5:
            previous = None
            last = [None, None]
            continue
        if previous is not None and 0 < now-previous['sampled_at'] <= .1:
            for i, key in enumerate(('self_animation_clock', 'enemy_animation_clock')):
                old, current = previous[key], frame[key]
                if not old['observed'] or not current['observed']:
                    last[i] = None
                    continue
                if current['internal_id'] not in tactical_review.LIGHT or not tactical_review.restart(old,current):
                    continue
                prior = last[i]
                if prior and now-prior[0] <= 1.2 and math.dist(xy[i],prior[1]) < .65:
                    counts[i] += 1
                last[i] = (now,xy[i])
        else:
            last = [None, None]
        previous = frame
    return counts


def classify(game, metrics):
    samples = metrics.get('position_samples', 0)
    if not samples or samples < .9*metrics['observations'] or not game['accounted']:
        raise ValueError('缺少位置或伤害对账')
    own, peer = metrics['own_near_repeats'],metrics['peer_near_repeats']
    near = metrics.get('under_2p5_m',0) / samples
    edges = metrics.get('enemy_damage_edges',0)
    traded = metrics.get('enemy_damage_with_self_damage_0p8s',0) / max(1,edges)
    mutual = near >= .6 and min(own,peer) >= 3 and edges >= 4 and traded >= .6
    from pvpbot2.desk_metrics import fractional_exchange
    net = fractional_exchange([game],'opening_max_hp')
    if net is None:
        raise ValueError('缺少可对账的实战血量')
    return dict(episode=game['episode'],outcome=game['outcome'],near=near,trade=traded,
                own_repeats=own,peer_repeats=peer,net=net,mutual=mutual)


def summarize(games):
    """Only settled, distinct bouts can affect a future matchup. No per-action effects."""
    if not games or len({g['episode'] for g in games})!=len(games):
        raise ValueError('内战监视需要独立完整对局')
    stalled = [g for g in games if g['mutual']]
    losses = sum(g['outcome']=='loss' for g in stalled)
    net = sum(g['net'] for g in stalled)/len(stalled) if stalled else None
    change = (len(stalled)>=3 and 2*len(stalled)>=len(games) and
              losses*2>len(stalled) and net<0)
    return dict(games=len(games),mutual=len(stalled),mutual_losses=losses,mutual_net=net,
                outcomes=dict(Counter(g['outcome'] for g in games)),change_peer=change)


def optimized_games(completion, version):
    """Slice by actual optimizer boundaries, excluding the pre/post exams and retries."""
    accepted = []
    for attempt in completion['attempts']:
        if not attempt.get('completed_batches'):
            continue
        run = Path(attempt['run'])
        for batch in desk.read(run/'run_summary.json')['training_batches']:
            if batch['policy_version']==version and batch['rollout'].get('optimizer_completed'):
                accepted.append((run,batch))
    if len(accepted)!=1:
        raise ValueError('本轮已更新训练批次不唯一')
    run,batch = accepted[0]
    last = batch['rollout']['terminal_sample_id'].rsplit(':',1)[0]
    episodes = list(tactical_review.rows(run/'episodes.jsonl'))
    end, = [i+1 for i,g in enumerate(episodes) if g['episode_id']==last]
    total, start = 0, end
    # Episodes and local transitions count host time only. Peer observations
    # belong to those same fights and must never pull the pretest into training.
    host_steps = (batch['rollout'].get('paired') or {}).get('host_steps',batch['sampled_steps'])
    while total < host_steps and start:
        start -= 1
        total += episodes[start]['steps']
    games = episodes[start:end]
    if total!=host_steps or any(not g['terminal'] or g['truncated'] or
            g['policy_version']!=version-1 for g in games):
        raise ValueError('自博弈训练批次边界不符')
    return run,games


def training_records(run, games):
    groups = {g['episode_id']:[] for g in games}
    for row in tactical_review.rows(run/'transitions.jsonl'):
        if row.get('event')=='transition' and row['before']['episode_id'] in groups:
            groups[row['before']['episode_id']].append(row)
    needed = {int(t['before']['sample_id'].rsplit(':',1)[1]):t['before']['sample_id']
              for group in groups.values() for t in group}
    positions = {}
    for row in tactical_review.rows(run/'learner/samples.jsonl'):
        if row['sequence'] not in needed or row.get('external_gap'):
            continue
        xy = tuple((s['position_x'],s['position_z']) for s in row['slots'][:2] if s['valid'])
        if len(xy)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for pair in xy for v in pair):
            positions[needed[row['sequence']]] = xy
    records = []
    for g in games:
        trace = groups[g['episode_id']]
        if len(trace)!=g['steps'] or not trace[-1]['terminated']:
            raise ValueError('实际轨迹没有覆盖整局')
        frame = trace[0]['before']
        hp = [frame['self_max_hp'],frame['enemy_max_hp']]
        damage = Counter()
        for t in trace:
            for edge in t['hp_events']:
                if edge['kind']=='damage' and edge['scope']=='combat':
                    damage[edge['actor']] += edge['amount']
        checked = damage['self']==g['damage_taken'] and damage['enemy']==g['damage_dealt']
        metrics = tactical_review.close_exchanges(trace,positions)
        game = dict(g,episode=g['episode_id'],opening_max_hp=hp,accounted=checked)
        records.append(dict(classify(game,metrics),opponent_sha=g['opponent_model_manifest_sha256']))
    return records


def observe(result, completion):
    run, games = optimized_games(completion,result['version'])
    training = training_records(run,games)
    peer = result['opponent_sha']
    partner = result.get('paired_training')
    train_sha = desk.read(Path(partner['bundle']))['manifest_sha256'] if partner else peer
    trained = [g for g in training if g['opponent_sha']==train_sha]
    if partner and (len(trained)!=len(games) or partner['version']!=result['version']-1):
        raise ValueError('同版训练与冻结测试的对手身份不匹配')
    if not trained:
        raise ValueError('未核实当前冻结对手的训练对局')
    folder = tactical_review.HOME/'selfplay'/f"v{result['version']}"
    if result.get('tactical_review_error'):
        # Stock/menu verification and video export happen outside the bout.
        # A failure there must neither discard measured exchanges nor qualify a candidate.
        from pvpbot2.desk_session import before_exam
        baseline=before_exam(completion)
        if not baseline or baseline['opponent_sha']!=peer:
            raise ValueError('缺少同对手的训练前记录')
        before=tactical_review.review(baseline)
        report=tactical_review.review(result)
    else:
        report = desk.read(folder/'review.json')
        before = desk.read(folder/'before_review.json')
    if (report['exam']!=result['exam'] or len(report['games'])!=6 or
            before['protocol']!=report['protocol'] or len(before['games'])!=6 or
            before['version']+1!=report['version'] or report['version']!=result['version']):
        raise ValueError('监视结果与冻结考卷不符')
    frozen = [classify(g,g['close_exchanges']) for g in report['games']]
    initial = [classify(g,g['close_exchanges']) for g in before['games']]
    if result.get('frozen_pool'):
        from pvpbot2.desk_pool import record
        record(result,before['games'],report['games'])
    train_summary, exam_summary = summarize(trained),summarize(frozen)
    # A genuinely successful frozen panel takes precedence over noisy training losses.
    rescued = result['outcomes'].get('win',0)>=3 and result['mean_opening_hp_fraction_net']>0
    change = exam_summary['change_peer'] or (train_summary['change_peer'] and not rescued)
    return dict(training=train_summary,before=summarize(initial),exam=exam_summary,change_peer=change,
                train_games=training,frozen_games=frozen)


def settle(result, completion, course):
    if not course.get('spacing_watch') or result['mirror_round'] < course['spacing_watch']['start_round']:
        return None
    try:
        watch = observe(result, completion)
    except (OSError, ValueError, RuntimeError, ArithmeticError, KeyError, TypeError, IndexError, AssertionError) as error:
        result['spacing_watch_error'] = str(error)[:200] or type(error).__name__
        return None
    result['spacing_watch'] = watch
    return {k:watch[k] for k in ('before','training','exam','change_peer')}


def schedule(cfg, previous, number, recent, anchor, verify):
    """Hold the exact frozen manifest across updates. Never change an ongoing match."""
    start, span = cfg['start_round'], cfg['hold_updates']
    if span < 2 or number < start or previous.get('mirror_round')!=number-1:
        raise ValueError('冻结陪练轮次不连续')
    old = previous.get('opponent_sha')
    block = previous.get('frozen_block',{})
    switch = (previous.get('spacing_watch') or {}).get('change_peer',False)
    cursor = block.get('recovery_count',0)
    rotation = 'recent'
    opponent = recent
    first = number
    # Alternate multi-update and fresh-peer blocks for a descriptive comparison.
    phase = (number-start) % (2*span)
    limit = span-phase if phase < span else 1
    planned=cfg.get('opening_opponents',{}).get(str(number))
    if planned:
        if phase!=0 or planned['sha'] in (old,recent['opponent_sha'],anchor['opponent_sha']):
            raise ValueError('轮换实验开局须使用另一份冻结陪练')
        opponent = verify(Path(planned['bundle']),expected_sha=planned['sha'])
        if opponent['opponent_version']!=planned['version']:
            raise ValueError('轮换实验开局模型身份不符')
        rotation='cross'
    elif phase==2*span-1:
        opponent,rotation = anchor,'anchor'
    elif switch:
        pool = cfg['recovery_opponents']
        for _ in pool:
            entry = pool[cursor%len(pool)]
            cursor += 1
            if entry['sha'] in (old,recent['opponent_sha'],anchor['opponent_sha']):
                continue
            opponent = verify(Path(entry['bundle']),expected_sha=entry['sha'])
            if entry['version']!=opponent['opponent_version']:
                raise ValueError('恢复陪练版本与登记不符')
            rotation = 'recovery'
            limit = min(span,2*span-1-phase)
            break
        else:
            raise ValueError('缺少不同的冻结内战陪练')
    elif (block.get('start',0)>=start and number<block['start']+block['limit']):
        opponent = verify(Path(previous['opponent_bundle']),expected_sha=old)
        if opponent['opponent_version']!=previous['opponent_version']:
            raise ValueError('驻留陪练的版本不符')
        first,limit = block['start'],block['limit']
        rotation = 'held'
    reserve = recent if opponent['opponent_sha']==anchor['opponent_sha'] else anchor
    if reserve['opponent_sha']==opponent['opponent_sha']:
        raise ValueError('确认考卷与训练对手重合')
    return dict(opponent,mirror_round=number,selfplay=True,selfplay_rotation=rotation,
                confirmation_opponent=reserve,frozen_block=dict(start=first,limit=limit,
                age=number-first+1,recovery_count=cursor,triggered_by=number-1 if switch else None))
