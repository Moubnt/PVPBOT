"""Round-boundary rotation of frozen mirror policies. No changes to actor or reward."""
from pathlib import Path


def profile(games):
    """Describe the opponent as observed on the host in complete frozen exams."""
    if len(games)<6 or not all(g['accounted'] for g in games):
        return None
    samples = sum(g['close_exchanges']['position_samples'] for g in games)
    if not samples:
        return None
    def avg(count):
        return round(sum(count(g) for g in games)/len(games), 4)
    return dict(games=len(games), near=round(sum(g['close_exchanges'].get('under_2p5_m',0)
                for g in games)/samples,4),
                repeats=avg(lambda g:g['close_exchanges']['peer_near_repeats']),
                run=avg(lambda g:g['retreats']['enemy'].get('后跑',0)),
                roll=avg(lambda g:g['retreats']['enemy'].get('后滚',0)))


def distance(a,b):
    # Reporting heuristics, not action limits. Each axis uses its approximate
    # spread across the historical pressure and spacing reference opponents.
    return sum(((a[k]-b[k])/width)**2 for k,width in
               (('near',.3),('repeats',4),('run',4),('roll',4)))


def retire(members):
    """Keep three references. Drop the most redundant of two measured guests."""
    if any(not item.get('profile') for item in members):
        return 3,'oldest_unmeasured'
    def novelty(i):
        return min(distance(members[i]['profile'], other['profile'])
                   for j,other in enumerate(members) if i!=j)
    return min((3,4),key=lambda i:(novelty(i),members[i]['since'])),'closest_style'


def _archive_cycle(cfg, previous, number, recent):
    """Four references, two rotating historical styles and the last two snapshots.

    A snapshot joins only at a cycle boundary. Each member is the main and
    alternate exactly once per cycle. Failed attempts never advance the ledger.
    """
    start=cfg['start_round']
    epoch,slot=divmod(number-start,8)
    seeds=cfg['seeds']
    groups=cfg['archive_groups']
    if len(seeds)!=5 or len(groups)!=2 or any(len(g)<2 for g in groups):
        raise ValueError('扩展池需要四个对照、一个上期快照和两组轮换对手')
    roster=seeds+[m for group in groups for m in group]
    if any(len({m[k] for m in roster})!=len(roster) for k in ('version','sha')):
        raise ValueError('冻结对照与历史对手重复')
    removed=None
    rotated=[]
    if number==start:
        members=[dict(m,since=start) for m in seeds[:4]]
        incumbent=dict(seeds[4],since=start)
    else:
        old=previous['frozen_pool']
        if (old.get('format')!='archive8' or old.get('start_round')!=start
                or old['epoch']*8+old['slot']!=number-start-1 or len(old['members'])!=8):
            raise ValueError('扩展对手池记录与轮次不符')
        members=[dict(m) for m in old['members']]
        last_fixed=seeds[:4]+[g[old['epoch']%len(g)] for g in groups]
        if any(item[k]!=members[i][k] for i,item in enumerate(last_fixed)
               for k in ('sha','version','bundle')):
            raise ValueError('扩展对手池中的冻结对照或历史对手已变化')
        if not slot:
            incumbent=members[7]
            removed=dict(members[6],reason='two_snapshot_rotation')
            rotated=members[4:6]
            members=members[:4]
    if not slot:
        members.extend(dict(g[epoch%len(g)],since=number) for g in groups)
        members.extend([incumbent,dict(bundle=recent['opponent_bundle'],sha=recent['opponent_sha'],
                         version=recent['opponent_version'],since=number,style='本期冻结')])
    # Different offsets avoid a permanent partner for any fixed exam.
    offset=(5,3,2,6,7,1)[epoch%6]
    return (dict(format='archive8',start_round=start,epoch=epoch,slot=slot,members=members,
                 retired=removed,rotated=rotated), (slot+offset)%8)


def schedule(cfg, previous, number, recent, verify):
    """Only a committed result advances this ledger. Interrupted rounds replay the same pair."""
    start=cfg['start_round']
    if number<start or previous.get('mirror_round')!=number-1:
        raise ValueError('对手池轮次不连续')
    if 'archive_groups' in cfg:
        pool,other=_archive_cycle(cfg,previous,number,recent)
        return _match(pool,other,8,number,verify)
    epoch,slot=divmod(number-start,5)
    removed=None
    if number==start:
        members=[dict(entry,since=start) for entry in cfg['seeds']]
        if len(members)!=4:
            raise ValueError('对手池需要三个固定对照和一个历史陪练')
    else:
        old=previous['frozen_pool']
        if old['epoch']*5+old['slot']!=number-start-1 or len(old['members'])!=5:
            raise ValueError('对手池记录与轮次不符')
        members=[dict(item) for item in old['members']]
        if slot==0:
            idx,reason=retire(members)
            removed=dict(members.pop(idx),reason=reason)
    if slot==0:
        members.append(dict(bundle=recent['opponent_bundle'],sha=recent['opponent_sha'],
                       version=recent['opponent_version'],since=number,style='新入池'))
    other=([1,3,0,4,2] if epoch%2==0 else [2,4,3,1,0])[slot]
    pool=dict(epoch=epoch,slot=slot,members=members,retired=removed)
    return _match(pool,other,5,number,verify)


def _match(pool,other,size,number,verify):
    members=pool['members']
    slot=pool['slot']
    if len({m['sha'] for m in members})!=size or len({m['version'] for m in members})!=size:
        raise ValueError('对手池出现重复模型')
    def checked(i):
        m=members[i]
        frozen=verify(Path(m['bundle']),expected_sha=m['sha'])
        if frozen['opponent_version']!=m['version']:
            raise ValueError('对手池版本与冻结文件不符')
        return frozen
    main=checked(slot)
    checked(other)
    reserve=checked(1 if slot==0 else 0)
    return dict(main,mirror_round=number,selfplay=True,selfplay_rotation='pool',
                confirmation_opponent=reserve,training_alternate=members[other],
                frozen_pool=pool)


def record(result, before, after):
    """Use both frozen panels to refresh the observed style, never the optimizer batch."""
    pool=result.get('frozen_pool')
    if not pool:
        return
    if len(before)!=6 or len(after)!=6:
        raise ValueError('对手池需要训练前后各六场')
    member=pool['members'][pool['slot']]
    if member['sha']!=result['opponent_sha']:
        raise ValueError('对手池结算身份不符')
    stats=profile(before+after)
    if stats:
        member.update(profile=stats,measured_round=result['mirror_round'])
    hp=sorted({tuple(g['opening_max_hp']) for g in before+after})
    result['pool_opening_hp']=[list(x) for x in hp]
