"""Export the human view of a completed frozen series as development evidence.

An evaluation has no original host observation tensor. Never substitute padded
actor inputs or reconstruct a PPO update. The archived split names come from
the input decoder. The exported development split is explicitly by whole game.
"""
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from scripts.desk.experience_data import Experience, lines, read, require, sha


def _checked(run):
    summary = read(run/'run_summary.json')
    config = read(run/'configuration.json')
    rid = summary['run_id']
    source = Path(config['arguments']['resume']).resolve()
    checkpoint = read(source/'manifest.json')
    version = checkpoint['manifest']['policy_version']
    require(summary['mode']==config['mode']=='evaluate' and config['run_id']==rid
            and summary['status']=='stopped_after_bounded_run' and not summary.get('error')
            and not summary['training_batches'] and config['arguments']['opponent_styles']==['human335_v1']
            and checkpoint==summary['initial_checkpoint_metadata']
            and config['fixed_normalization']==checkpoint['normalization']['config'],
            'not a verified human frozen evaluation')
    exam, = summary['evaluations']
    panel, = exam['results']
    episodes = list(lines(run/'episodes.jsonl'))
    require(len(episodes)==len(panel['rows'])>0 and panel['policy_kind']=='model'
            and panel['policy_version']==exam['policy_version']==version,
            'inconsistent evaluation version or length')
    for n,(ep,row) in enumerate(zip(episodes,panel['rows']),1):
        require(ep['episode_id']==row['episode_id']==f'{rid}:D_pvp:{n}'
                and row['steps']==ep['steps']>0 and ep['opponent_style']=='human335_v1'
                and ep['policy_version']==version and ep['terminal'] and not ep['truncated']
                and ep['boundary_kind']=='death' and ep['final_receipt_id'].startswith(ep['episode_id']+':'),
                'unverified frozen episode')
    raw = run/'human_partner'
    receipt = read(raw/'collection.json')
    capture = read(raw/'human_capture_result.json')
    require(receipt['raw_data_verified'] and receipt['paired_release']['peer_processes_quiet']
            and receipt['run_id']==receipt['paired_release']['run_id']==rid
            and capture['rounds']==len(episodes) and capture['human_side']=='partner'
            and capture['PPO_updates']==0 and not capture['journal_error']
            and not capture['automated_combat_requests_allowed']
            and capture['input_events']==sum(1 for _ in lines(raw/'human_inputs.jsonl')),
            'incomplete partner recording')
    return source, episodes, rid


def _add_games(out, labels, raw, source, episodes, rid):
    grouped = defaultdict(list)
    for row in lines(raw/'samples.jsonl'):
        state = row['input']
        if state.get('control_owner')=='human' and state.get('human_capture_phase')=='human_combat':
            grouped[state['human_round']].append(row)
    require(set(grouped)==set(range(1,len(episodes)+1)), 'unmatched human samples')
    expected = {str(p):sha(p) for p in (source/'manifest.json',raw/'human_inputs.jsonl',raw/'samples.jsonl')}
    splits = ['train','validation'] if len(episodes)>1 else ['train']
    for split in splits:
        p = labels/split
        receipt = read(p/'manifest.json')
        require(receipt['trusted_labels'] and receipt['no_future_features'] and receipt['split_by_whole_game']
                and receipt['dataset_sha256']==sha(p/'dataset.npz')
                and all(receipt['source_evidence'][k]==v for k,v in expected.items()), 'foreign replay archive')
        decoded = read(p/'source_rows.json')
        with np.load(p/'dataset.npz',allow_pickle=False) as z:
            obs,actions,masks = z['obs'],z['actions'],z['masks']
        require(np.array_equal(actions,[r['action'] for r in decoded]),'unmatched decoded actions')
        for number in sorted({r['round'] for r in decoded}):
            require((number in receipt['validation_rounds'])==(split=='validation'),'split mismatch')
            rows = grouped[number]
            ep = episodes[number-1]
            selected = [i for i,r in enumerate(decoded) if r['round']==number]
            by_seq = {r['sequence']:r['read_ended'] for r in rows}
            requests, origins, seq = [], [], []
            for i in selected:
                label = decoded[i]
                s = label['sequence']
                require(label['source_observation_end']==by_seq[s],'recording clock mismatch')
                seq.append(s)
                identity = f'{rid}:human:{number}:{s}'
                if label['action'][2]:
                    event = label['proof']['event']
                    require(not event.get('injected') and event['phase']=='human_combat'
                            and event['round']==number and 0<=event['at']-by_seq[s]<=.05,
                            'invalid human input source')
                    identity += ':'+str(event['os_ms'])
                    origins.append('physical_edge')
                else:
                    origins.append('observed_movement_or_wait')
                requests.append(identity)
            out.add(ep,rows,seq=np.asarray(seq),obs=obs[selected],actions=actions[selected],
                    masks=masks[selected],request=requests,origin=origins,side=1,human=True,validation=False)
            require(out.audit[-1]['hp']==ep['initial_hp'][::-1], 'mismatched player HP')
            out.audit[-1].update(decoder_split=split,policy_version=ep['policy_version'])
    require(len(out.games)==len(episodes)==len(out.audit),'missing development game')


def build(run: Path, work: Path) -> Path:
    """Use only a new destination and never overwrite a previous export."""
    run = Path(run).resolve()
    folder = Path(work).resolve()/run.name
    folder.mkdir(parents=True,exist_ok=True)
    source, episodes, rid = _checked(run)
    target = run/'outcome_fit/pair.npz'
    if target.parent.exists() or (run/'outcome_labels').exists():
        raise FileExistsError(run)
    labels = folder/'outcome_labels'
    if not labels.exists():
        from scripts.desk.human_outcome_data import _reconstruct
        _reconstruct(source,run/'human_partner',labels,list(range(1,len(episodes)+1)))
    out = Experience()
    _add_games(out,labels,run/'human_partner',source,episodes,rid)
    stage = folder/'pair.npz'
    if stage.exists() or stage.with_suffix('.json').exists():
        raise FileExistsError(stage)
    out.save(stage)
    info = read(stage.with_suffix('.json'))
    info.update(run=str(run),run_id=rid,source=str(source),source_sha256=sha(source/'manifest.json'),
                source_mode='frozen_human_evaluation',host_observations_available=False,
                sides=['human_partner'],split_by_whole_game=True,development_only=True,
                original_evaluation_reused=True,decoder_validation_is_not_holdout=True,
                original_evidence={name:sha(run/name) for name in (
                    'episodes.jsonl','run_summary.json','configuration.json','human_partner/collection.json',
                    'human_partner/human_capture_result.json','human_partner/samples.jsonl',
                    'human_partner/human_inputs.jsonl')})
    stage.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    # filter_human reads the two original decoder partitions alongside the raw
    # capture. Expose only those immutable entries, leaving decoder logs in work.
    dst = run/'outcome_labels'
    dst.mkdir()
    for split in ('train','validation'):
        if not (labels/split).exists():
            continue
        (dst/split).mkdir()
        for name in ('manifest.json','dataset.npz','source_rows.json'):
            os.link(labels/split/name,dst/split/name)
    target.parent.mkdir()
    os.link(stage.with_suffix('.json'),target.with_suffix('.json'))
    os.link(stage,target)
    return target
