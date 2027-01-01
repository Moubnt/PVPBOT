"""Independent estimator-only views of the host in archived human exams.

No policy calls. Only the 25 named local features are reconstructed, and the
archive must never be supplied to actor or preference input builders.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.desk import experience_frozen as frozen
from scripts.desk.experience_data import Experience, WINDOWS, lines, read, require, sha
from scripts.desk.frozen_human_outcome_data import _checked

ORIGIN = 'human_exam_host'


def _seq(frame):
    return int(frame['sample_id'].rsplit(':',1)[-1])


def _verified_v2(config):
    from pvpbot2.trajectory import HUMAN_DROP_PERIOD, HUMAN_DROP_V2, human_drop_v2_limits
    meta = config.get('frozen_human_handoff') or {}
    if meta.get('version') != HUMAN_DROP_V2:
        return False
    args = config.get('arguments') or {}
    require(meta.get('mode') == 'frozen_human_evaluation'
            and meta.get('missed_decision_trainable') is False
            and meta.get('replay_expired_action') is False
            and meta.get('consecutive_misses_allowed') == 2
            and meta.get('short_miss_pair') == human_drop_v2_limits()
            and abs(args.get('control_period_seconds',0)-HUMAN_DROP_PERIOD) < 1e-8
            and args.get('mode') == 'evaluate' and args.get('stage') == 'D_pvp'
            and args.get('opponent_styles') == ['human335_v1']
            and args.get('eval_policies') == ['model'] and args.get('live_human_ppo') is False,
            'invalid 30Hz frozen human drop contract')
    return True


def _verified_misses(run, config, episodes, execution):
    """The original HP ledger still spans a missed turn. No action may be fitted there."""
    expected = sum(e.get('frozen_human_misses',0) for e in episodes)
    if not expected:
        return {}
    args = config['arguments']
    v2 = _verified_v2(config)
    require((v2 or (config.get('frozen_human_handoff') or {}).get('version')=='drop_unsubmitted_adjacent_v1')
            and args['mode']=='evaluate' and args['stage']=='D_pvp'
            and args['opponent_styles']==['human335_v1'] and args['eval_policies']==['model']
            and not args['live_human_ppo'], 'unexpected timing exception in frozen data')
    notices = {}
    for item in lines(run/'events.jsonl'):
        if item.get('event')!='frozen_human_missed_decision':
            continue
        aid = item['action_id']
        require(aid not in execution and aid not in notices and item['trainable'] is False
                and item['actual_request_submitted'] is False, 'conflicting dispatch evidence')
        if v2:
            from pvpbot2.trajectory import HUMAN_DROP_PERIOD
            require(0 <= item['checked_at']-item['read_ended'] <= HUMAN_DROP_PERIOD,
                    'missed decision beyond 30Hz limit')
        notices[aid] = item
    require(len(notices)==expected, 'unmatched missed-decision notice count')
    for item in lines(run/'learner/input_events.jsonl'):
        if item.get('event')=='action_sampled':
            require(item['request']['request_id'] not in notices, 'missed decision reached input queue')
    return notices


def _exclude_miss(t, notices, max_gap):
    from pvpbot2.trajectory import FrozenHumanMiss
    act = t['action']
    notice = notices.pop(act['action_id'], None)
    if notice is None:
        require(t['trainable'] and not t.get('frozen_human_miss'), 'unverified transition')
        return False
    proof = t.get('frozen_human_miss')
    require(t['trainable'] is False and not t.get('interruption_reason') and not t['terminated']
            and isinstance(proof,dict) and proof.get('actual_request_submitted') is False
            and all(notice[k]==v for k,v in proof.items())
            and act['sampled_at']==notice['sampled_at'] and act['sampled_action']==notice['sampled_action']
            and FrozenHumanMiss(**proof).matches(SimpleNamespace(**t['before']),SimpleNamespace(**t['after']),
                                                 SimpleNamespace(**act),max_gap),
            'inconsistent missed-decision evidence')
    return True


def _check_miss_pair(config, previous, current):
    from pvpbot2.trajectory import FrozenHumanMiss, short_miss_pair, human_drop_v2_pair
    meta = config.get('frozen_human_handoff') or {}
    v2 = _verified_v2(config)
    check = human_drop_v2_pair if v2 else short_miss_pair
    require(meta.get('consecutive_misses_allowed') == 2
            and (v2 or (meta.get('version', 'drop_unsubmitted_adjacent_v1') == 'drop_unsubmitted_adjacent_v1'
                        and meta.get('short_miss_pair') == {'max_late_s': .004, 'max_span_s': .080}))
            and not any(t.get('frozen_human_jitter') for t in (previous,current))
            and all((t['after'].get('hp_micro') or {}).get('complete') is True
                    for t in (previous,current))
            and previous['after']['sample_id'] == current['before']['sample_id']
            and previous['after']['sampled_at'] == current['before']['sampled_at']
            and check(FrozenHumanMiss(**previous['frozen_human_miss']),
                      FrozenHumanMiss(**current['frozen_human_miss']),
                      previous['before']['sampled_at'], current['after']['sampled_at']),
            'unverified adjacent dropped decisions')


def _boundary(rows, ledger, evidence, samples):
    """An unverified ending must never suppress or boost a retained target."""
    end = next(i for i,r in enumerate(rows) if any(
        s['hp']<=0 or s.get('animation_internal_id') in (60502,10060502) for s in r['slots']))
    total = Counter()
    withheld = []
    for i,entries in enumerate(ledger,1):
        local = rows[i]['hp_micro']
        actual = [(e['actor'],e['event_seq'],e['old']-e['new'],e['at']) for e in local['events']
                  if e['kind']=='damage' and e['reliable_interval']]
        logged = [(h['actor'],h['event_sequence'],h['amount'],h['interval_end']) for h in entries
                  if h['source']=='hp_micro']
        for h in entries:
            total[h['actor']]+=h['amount']
            if i>=end:
                withheld.append(dict(sample=rows[i]['sequence'],actor=h['actor'],amount=h['amount'],
                                     source=h['source'],time=h['interval_end']))
        if i<end:
            require(local['complete'] and len(logged)==len(entries) and Counter(actual)==Counter(logged),
                    'damage disagreement before death')
    require([total['enemy'],total['self']]==evidence['expected'], 'bad full damage ledger')
    if not evidence['terminal_verified']:
        by_seq = {row['sequence']:row['read_ended'] for row in rows}
        starts = np.array([by_seq[s] for s in samples['sequence']])
        # Require all used horizons to close on a fully verified pre-death row.
        allowed = starts[:,None]+np.asarray(WINDOWS)<=rows[end-1]['read_ended']
        samples['valid'] &= allowed
        samples['damage'][~samples['valid']] = 0.
        keep = samples['valid'].any(axis=1)
        require(keep.any(), 'no interval before unresolved ending')
        for k in samples:
            samples[k]=samples[k][keep]
        evidence.update(choices=int(keep.sum()),terminal_events_excluded=withheld,
                        cutoff_sequence=rows[end-1]['sequence'])


def _append(out, run, frames):
    source, episodes, rid = _checked(run)
    config = read(run/'configuration.json')
    schema = frozen.base_schema(config['fixed_normalization'])
    _, _, _, execution, corrections = frozen.records(run/'events.jsonl')
    notices = _verified_misses(run,config,episodes,execution)
    excluded = defaultdict(list)
    records, damage = defaultdict(list), defaultdict(list)
    previous_miss = None
    for t in lines(run/'transitions.jsonl'):
        if t.get('event')!='transition':
            continue
        a, b, act = t['before'],t['after'],t['action']
        require(not t['truncated'] and a['valid'] and b['valid']
                and a['episode_id']==b['episode_id'] and act['from_sample_id']==a['sample_id']
                and _seq(a)+1==_seq(b) and a['sampled_at']<b['sampled_at'], 'bad local transition')
        if _exclude_miss(t,notices,config['arguments'].get('max_step_gap_seconds')):
            if previous_miss and previous_miss['before']['episode_id']==a['episode_id']:
                _check_miss_pair(config, previous_miss, t)
            previous_miss = t
            excluded[a['episode_id']].append(_seq(a))
        else:
            previous_miss = None
        records[a['episode_id']].append((_seq(a),a['sampled_at'],b['sampled_at'],act,t['terminated']))
        damage[a['episode_id']].append([h for h in t['hp_events']
                                         if h['scope']=='combat' and h['kind']=='damage'])
    require(list(records)==[ep['episode_id'] for ep in episodes], 'unmatched evaluation episodes')
    require(not notices, 'missed-decision notice without ledger edge')
    samples = iter(lines(run/'learner/samples.jsonl'))
    for ep in episodes:
        group = records[ep['episode_id']]
        removed = excluded[ep['episode_id']]
        require(len(removed)==ep.get('frozen_human_misses',0)
                and all(y>x+2 for x,y in zip(removed,removed[2:])), 'unverified misses in episode')
        require(len(group)==ep['steps'] and group[-1][-1] and sum(t[-1] for t in group)==1,
                'incomplete host round')
        rows = []
        for row in samples:
            if row['sequence']>=group[0][0]:
                rows.append(row)
            if row['sequence']>=group[-1][0]+1:
                break
        require(len(rows)==len(group)+1,'missing boundary observation')
        decisions, ids, seqs = [], [], []
        for i,(seq,at,end,action,_) in enumerate(group):
            row = rows[i]
            require(seq==row['sequence'] and seq+1==rows[i+1]['sequence'] and row['read_ended']==at
                    and rows[i+1]['read_ended']==end and ep['policy_version']==action['policy_version'],
                    'host observation or policy mismatch')
            if seq in removed or sum(action['actual_mask'])<=3:
                continue
            aid = action['action_id']
            frozen.check_action(action,execution[aid],row)
            decisions.append(action)
            ids.append(aid)
            seqs.append(seq)
        frozen.add_view(out,ep,rows,seqs,ids,decisions,ORIGIN,frames,schema,corrections,0,False)
        evidence = out.audit[-1]
        require(len(evidence['reconstructed_columns'])==25 and not evidence['actor_input']
                and evidence['hp']==ep['initial_hp'] and not evidence['gaps'],
                'unsupported feature schema or unverified HP')
        _boundary(rows,damage[ep['episode_id']],evidence,out.groups[-1])
        if removed:
            evidence['unsubmitted_sequences_excluded'] = removed
        evidence.update(run_id=rid,policy_version=ep['policy_version'])
    return dict(run=str(run),run_id=rid,source=str(source),source_sha256=sha(source/'manifest.json'),
                files={name:sha(run/name) for name in ('events.jsonl','learner/samples.jsonl',
                       'transitions.jsonl','episodes.jsonl','run_summary.json','configuration.json')})


def crosscheck(training: Path):
    """Compare reconstructed features to real, previously saved PPO observations."""
    test = Experience()
    frozen.host(test,Path(read(training.with_suffix('.json'))['run']))
    with np.load(training,allow_pickle=False) as src:
        side = src['side']
        rows = {s:i for i,s in enumerate(src['request_id']) if side[i]==0}
        cols = list(test.audit[0]['reconstructed_columns'].values())
        obs = src['obs'][:,cols]
        masks, acts, seq = src['masks'],src['actions'],src['sequence']
        tested = 0
        for g in test.groups:
            ix = [rows[s] for s in g['request_id']]
            require(np.array_equal(obs[ix],g['obs'][:,cols]) and np.array_equal(masks[ix],g['masks'])
                    and np.array_equal(acts[ix],g['actions']) and np.array_equal(seq[ix],g['sequence']),
                    'reconstruction differs from recorded source')
            tested+=len(ix)
        require(tested==len(rows)>0 and len(cols)==25, 'incomplete feature crosscheck')
    return dict(run=str(training),sha256=sha(training),rows=tested,features=len(cols),exact=True)


def export(runs, target: Path, calibration: Path):
    """Build only the extra .npz for outcome_estimates.dataset."""
    if any(target.with_suffix(s).exists() for s in ('.npz','.json','.partial')):
        raise FileExistsError(target)
    validation = crosscheck(calibration)
    out = Experience()
    frames = frozen.FrameData.load()
    provenance = [_append(out,Path(p).resolve(),frames) for p in runs]
    require(len(out.audit)==len(out.games)>0, 'repeated host episode')
    for g,audit in zip(out.groups,out.audit,strict=True):
        columns = np.zeros(8822,dtype=bool)
        columns[list(audit['reconstructed_columns'].values())]=True
        require(np.all(g['origin']==ORIGIN) and not g['human'].any() and not g['side'].any()
                and not g['validation'].any() and not np.any(g['obs'][:,~columns]),
                'role or padding mismatch')
    out.save(target)
    receipt = target.with_suffix('.json')
    meta = read(receipt)
    meta.update(estimator_only=True,actor_input=False,preference_input=False,origin=ORIGIN,
                source_mode='frozen_human_evaluation',sources=provenance,calibration=validation)
    receipt.write_text(json.dumps(meta,indent=2),encoding='utf8')
    return meta


def verify_merged(previous, fresh, extra: Path):
    """Check group identity and the actual estimator subsampling, without fitting."""
    from scripts.desk.outcome_estimates import dataset
    receipt = read(extra.with_suffix('.json'))
    schema = read(Path(receipt['sources'][0]['source'])/'manifest.json')['normalization']['config']['schema']
    all_views = {}
    group_ids = {}
    for path in [*previous,*fresh,extra]:
        for item in read(path.with_suffix('.json'))['samples_by_game']:
            key = item['episode'],item['side']
            require(key not in all_views, 'duplicate side')
            all_views[key]=item
            group_ids.setdefault(key[0],len(group_ids))
    require(len(all_views)==2*len(group_ids), 'not every game has both sides')
    for episode in group_ids:
        left,right = (all_views[episode,s] for s in (0,1))
        require(left['validation']==right['validation'] and left['hp']==right['hp'][::-1],
                'game split or HP mismatch')
    source_games = {group_ids[a['episode']] for a in receipt['samples_by_game']}
    records = dataset([*previous,*fresh,extra],schema)
    mask = records['origin']==ORIGIN
    ids = records['game_id']
    require(set(ids)==set(group_ids.values()) and set(ids[mask])==source_games
            and set(ids[(records['side']==1) & np.isin(ids,list(source_games))])==source_games,
            'estimator subsampling lost a game')
    actors = (~records['validation']) & (records['origin']=='host_decision') & (records['side']==0)
    require(not (mask & actors).any() and not records['human'][mask].any()
            and not records['x'][mask,-1].any() and not records['validation'][mask].any()
            and not records['side'][mask].any(), 'wrong role or holdout membership')
    return dict(estimator_extra_path=str(extra),estimator_extra_sha=receipt['sha256'],
                games=len(set(ids)),views=len(all_views),validation_games=len(set(ids[records['validation']])),
                new_host_games=len(source_games),rows_after_cap=len(ids),
                source_rows_after_cap=int(mask.sum()),source_rows_by_group=Counter(map(int,ids[mask])),
                actor_query_rows_from_extra=int((mask & actors).sum()),slow_rows_from_extra=0,
                policy_and_preference_paths=list(map(str,[*previous,*fresh])))
