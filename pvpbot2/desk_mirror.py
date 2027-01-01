"""Frozen opponents and human-trial nominations for the flame-spear mirror."""
from pathlib import Path

from . import training_desk as desk

COURSE = desk.STATE / 'mirror_selfplay' / 'active_course.json'
PRACTICE={'spacing_punish_v2':'控距抓后摇','delay_mix':'变节奏短连击','random_mobile_retreat_roll_v1':'移动退滚与追击'}
PRACTICE['stationary_light_spam_v1']='陪练原地连续轻刺，我方自由应对'
PRACTICE['stationary_r1_followup']='原地二连刺，观察第二刺打空后的反打机会'
PRACTICE['stationary_r1_followup_reengage']='原地二连刺后重新追近，练拉开后回刺'


def practice_identity(style,code):
    import hashlib
    if style not in PRACTICE:raise ValueError('未知专项陪练')
    identity=style+code['pvpbot2/frozen_opponents.py']
    if style=='random_mobile_retreat_roll_v1':identity+=code['pvpbot2/random_mobile_opponent.py']
    return hashlib.sha256(identity.encode()).hexdigest()


def bind_practice(args,style):
    if style not in PRACTICE:raise ValueError('未知专项陪练')
    index=args.index('--frozen-opponent-bundle')
    del args[index:index+2]
    args[args.index('--opponent-rotation')+1]=style


SELFPLAY = desk.STATE / 'mirror_selfplay' / 'selfplay.json'


def frozen_model(bundle, *, expected_sha=None):
    from hashlib import sha256
    spec = desk.read(bundle)
    path = desk.ROOT / spec['manifest_path']
    digest = sha256(path.read_bytes()).hexdigest()
    manifest = desk.read(path)
    if (digest != spec['manifest_sha256'] or (expected_sha and expected_sha != digest)
            or manifest.get('schema') != 'pvpbot2_frozen_full_policy_v1'
            or 'rule_opponent' in manifest or manifest.get('learning') is not False
            or manifest.get('decision_period_s') != .1):
        raise ValueError('陪练须为已核验的 100 ms 冻结模型')
    return dict(opponent_kind='self', opponent_version=manifest['source']['policy_version'],
                opponent_sha=digest, opponent_bundle=str(bundle))


def select(previous, source, assets, export_bundle):
    from hashlib import sha256
    course = desk.read(SELFPLAY)
    number = previous.get('mirror_round', 0) + 1
    manifest = source / 'manifest.json'
    model = desk.read(manifest)['manifest']
    if model.get('learning_role','main') != 'main':
        raise ValueError('自我迭代须从我方主线模型开始')
    digest = sha256(manifest.read_bytes()).hexdigest()
    destination = SELFPLAY.parent / 'opponents' / f"v{model['policy_version']}_{digest[:12]}"
    recent = frozen_model(Path(export_bundle(source, destination, assets / 'bundle.json')))
    anchor = frozen_model(Path(course['anchor_bundle']), expected_sha=course['anchor_sha'])
    slot = number - course['start_round'] - 1
    scheduled=course.get('history_matches',{}).get(str(number))
    watch=course.get('spacing_watch')
    pool=course.get('frozen_pool')
    if pool and number>=pool['start_round']:
        if scheduled or str(number) in course.get('training_opponent_pairs',{}):
            raise ValueError('对手池与旧的单轮安排重叠')
        from .desk_pool import schedule
        return schedule(pool,previous,number,recent,frozen_model)
    if watch and number>=watch['start_round']:
        if scheduled or str(number) in course.get('training_opponent_pairs',{}):
            raise ValueError('驻留试验与已约定的对手重叠')
        from scripts.desk.spacing_watch import schedule
        return schedule(watch,previous,number,recent,anchor,frozen_model)
    rotation='recent'
    if slot % 3 == 2:
        if scheduled:raise ValueError('固定考卷轮次与历史内战安排重叠')
        match, reserve = anchor, recent
        rotation='anchor'
    else:
        match, reserve = recent, anchor
        if scheduled:
            archive=frozen_model(Path(scheduled['bundle']),expected_sha=scheduled['sha'])
            if archive['opponent_version']!=scheduled['version'] or archive['opponent_sha'] in (recent['opponent_sha'],anchor['opponent_sha']):
                raise ValueError('历史内战模型的版本或身份不符')
            match=archive
            rotation='history'
    return dict(match, mirror_round=number, selfplay=True, selfplay_rotation=rotation, confirmation_opponent=reserve)


def nomination(previous, baseline, source, opponent, *, course=None):
    if not baseline or not previous.get('opponent_sha') or previous.get('checkpoint') != str(source):
        return None
    if previous['version'] != baseline['version'] or previous['version'] != desk.read(
            source / 'manifest.json')['manifest']['policy_version']:
        return None
    if ({previous.get('opponent_kind'), opponent['opponent_kind']} != {'clone', 'self'}
            or previous['opponent_sha'] == opponent['opponent_sha']
            or baseline.get('opponent_sha') != opponent['opponent_sha']):
        return None
    rows = [previous, baseline]
    if any(row['games'] != 6 or row['outcomes'].get('win', 0) < 4 or row['mean_raw_hp'] <= 0
           for row in rows):
        return None
    if course:
        if previous['version'] < course['start_version'] + course['minimum_updates']:
            return None
        exams={previous['opponent_sha']:previous,opponent['opponent_sha']:baseline}
        if set(exams)!={course['anchor_sha'],course['clone_sha']}:return None
        ref=course['reference']
        new=exams[course['clone_sha']]
        if (new['protocol']!=ref['protocol'] or new['win_rate']<ref['win_rate']
                or new['mean_raw_hp']<=ref['mean_raw_hp']):return None
    from hashlib import sha256
    return dict(version=previous['version'], checkpoint=str(source),
                checkpoint_sha256=sha256((source/'manifest.json').read_bytes()).hexdigest(),
                exams=[dict(opponent_version=who['opponent_version'], opponent_kind=who['opponent_kind'],
                           opponent_sha=who['opponent_sha'], exam=row['exam'], protocol=row['protocol'],
                           outcomes=row['outcomes'], mean_raw_hp=row['mean_raw_hp'])
                       for who, row in zip((previous, opponent), rows)])
