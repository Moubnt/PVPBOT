"""Build paired outcome evidence from one closed human PPO batch, without learning."""
from pathlib import Path
import json
import os
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scripts.desk.experience_data import Experience, ROOT, human_data, lines, read, require, sha
from scripts.desk.experience_frozen import optimized


def _reconstruct(source, folder, destination, rounds, *, observe=None):
    # This offline replay checks observed inputs and masks. It never fits a clone.
    path = str(ROOT / 'scripts')
    sys.path.insert(0, path)
    try:
        from scripts import build_human_clone_dataset as replay
        from unittest.mock import patch
        # The human can use either mouse side buttons or the bound arrow keys.
        # Existing masks still decide whether these requests are admissible.
        with patch.dict(replay.KEYS, {'vk_37':'heavy','vk_39':'skill'}), patch.dict(
                replay.FAMILIES,{'light':replay.LIGHT | {27033030,27033040,27033050},
                                 'heavy':replay.HEAVY | {27033240},
                                 'jump':replay.FAMILIES['jump'] | {10202011,10202021}}):
            replay.build(source, folder, destination, closed_rounds=rounds,
                         actor_perspective=True,observe=observe)
    finally:
        sys.path.remove(path)


def _host(out, run, source, episodes, version):
    folder = run / 'diagnostics/first_complete_rollout'
    manifest = read(folder / 'manifest.json')
    archive = folder / 'rollout.npz'
    caller = manifest['caller_metadata']
    require(manifest['schema'] == 'pvpbot2_rollout_diagnostics'
            and manifest['files'][archive.name] == sha(archive)
            and manifest['policy_version'] == caller['policy_version'] == version
            and Path(caller['source_config']).resolve() == run / 'configuration.json'
            and Path(caller['source_checkpoint']).resolve() in (source, run / 'candidates/0001_initial')
            and manifest['boundary']['audit_status'] == 'complete_boundary'
            and manifest['boundary']['optimizer_completed'] is False, 'invalid host diagnostics')
    # Do not read rewards, logits, advantages or returns from the PPO archive.
    with np.load(archive, allow_pickle=False) as z:
        obs, acts, masks, starts = (z[k] for k in
            ('observations', 'actions', 'action_masks', 'episode_starts'))
    count = sum(e['steps'] for e in episodes)
    bounds = np.cumsum([0] + [e['steps'] for e in episodes])
    require(obs.shape == (count, 1, 8822) and acts.shape == (count, 1, 3)
            and masks.shape == (count, 1, 28) and starts.shape == (count, 1)
            and np.isin(starts, [0, 1]).all() and np.isin(masks, [0, 1]).all()
            and np.array_equal(np.flatnonzero(starts), bounds[:-1]), 'host batch boundary mismatch')
    ledger = (t for t in lines(run / 'transitions.jsonl') if t['event'] == 'transition')
    samples = iter(lines(run / 'learner/samples.jsonl'))
    for i, ep in enumerate(episodes):
        ident = ep['episode_id']
        seq, stamps, requests = [], [], []
        previous = None
        for j in range(bounds[i], bounds[i+1]):
            t = next(ledger, None)
            require(t and t['trainable'] and t['terminated'] == (j == bounds[i+1]-1)
                    and not t['truncated'], 'missing or truncated host transition')
            a, before, after = t['action'], t['before'], t['after']
            require(before['episode_id'] == after['episode_id'] == ident
                    and a['from_sample_id'] == before['sample_id']
                    and a['policy_version'] == version
                    and (previous is None or previous == before['sample_id'])
                    and np.array_equal(a['sampled_action'], acts[j, 0])
                    and np.array_equal(a['actual_mask'], masks[j, 0]), 'host decision mismatch')
            previous = after['sample_id']
            seq.append(int(before['sample_id'].rsplit(':', 1)[1]))
            stamps.append(before['sampled_at'])
            requests.append(a['action_id'])
        last = int(previous.rsplit(':', 1)[1])
        rows = []
        for row in samples:
            if row['sequence'] >= seq[0]:
                rows.append(row)
            if row['sequence'] >= last:
                break
        times = {r['sequence']: r['read_ended'] for r in rows}
        require(last in times and all(times.get(n) == t for n, t in zip(seq, stamps)),
                'host sample sequence or clock mismatch')
        span = slice(bounds[i], bounds[i+1])
        out.add(ep, rows, seq=np.asarray(seq), obs=obs[span, 0], actions=acts[span, 0],
                masks=masks[span, 0].astype(bool), request=requests, origin=['host_decision']*len(seq),
                side=0, human=False, validation=len(episodes)>1 and i==len(episodes)-1)
    require(next(ledger, None) is None, 'unexpected extra host steps')
    return manifest['files'][archive.name]


def build_batch(run: Path, source: Path, output: Path):
    """Use the pre-update checkpoint, and reserve the final game on both views."""
    run, source, output = (Path(p).resolve() for p in (run, source, output))
    receipt = output.with_suffix('.json')
    require(output.suffix == '.npz', 'expected a new npz file')
    if output.exists() or receipt.exists():
        raise FileExistsError(output)
    summary = read(run / 'run_summary.json')
    config = read(run / 'configuration.json')
    parent = read(source / 'manifest.json')
    version = parent['manifest']['policy_version']
    args = config['arguments']
    require(config['run_id'] == summary['run_id'] and args['live_human_ppo']
            and args['opponent_styles'] == ['human335_v1'] and Path(args['resume']).resolve() == source
            and summary['initial_checkpoint_metadata'] == parent
            and config['fixed_normalization'] == parent['normalization']['config']
            and not summary['evaluations'] and len(summary['training_batches']) == 1,
            'not a matching human training batch')
    episodes = list(lines(run / 'episodes.jsonl'))
    batch = summary['training_batches'][0]
    updated = Path(summary['latest_recoverable_candidate']).resolve()
    require(updated.parent == run/'candidates', 'foreign post-update checkpoint')
    current = read(updated/'manifest.json')
    require(optimized(summary, episodes) == episodes and batch['policy_version'] == version+1
            and current['manifest']['run_id'] == summary['run_id']
            and current['manifest']['policy_version'] == version+1
            and current['num_timesteps'] == summary['num_timesteps']
            and summary['num_timesteps'] - parent['num_timesteps'] == batch['sampled_steps']
            and all(e['policy_version'] == version and e['opponent_style'] == 'human335_v1'
                    and e['episode_id'] == f"{summary['run_id']}:D_pvp:{i}"
                    for i,e in enumerate(episodes, 1)), 'incomplete or foreign PPO span')
    raw = run / 'human_partner'
    peer = read(raw / 'human_capture_result.json')
    collected = read(raw / 'collection.json')
    require(collected['raw_data_verified'] and collected['paired_release']['peer_processes_quiet']
            and collected['run_id'] == summary['run_id'] and peer['rounds'] == len(episodes)
            and not peer['journal_error'] and not peer['automated_combat_requests_allowed']
            and peer['human_side'] == 'partner' and peer['PPO_updates'] == 0
            and sum(1 for _ in lines(raw / 'human_inputs.jsonl')) == peer['input_events'],
            'unverified human journal')
    out = Experience()
    diagnostic_sha = _host(out, run, source, episodes, version)
    labels = run / 'outcome_labels'
    numbers = list(range(1, len(episodes)+1))
    if not labels.exists():
        _reconstruct(source, raw, labels, numbers)
    source_hash = sha(source / 'manifest.json')
    for split in (['train', 'validation'] if len(episodes)>1 else ['train']):
        m = read(labels / split / 'manifest.json')
        require(m['source_evidence'][str(source / 'manifest.json')] == source_hash
                and m['validation_rounds'] == (numbers[-1:] if len(episodes)>1 else [])
                and m['split_by_whole_game'], 'reconstruction split or source mismatch')
    try:
        human_data(out, run, labels)
    except FileNotFoundError as exc:
        # A time-limited single bout has no validation directory. human_data
        # has already consumed train; the complete pair is checked below.
        if len(episodes) != 1 or Path(exc.filename) != labels/'validation/manifest.json':
            raise
    require(len(out.audit)==2*len(episodes) and len(out.games)==len(episodes), 'missing paired views')
    for e in episodes:
        views = sorted((a for a in out.audit if a['episode']==e['episode_id']), key=lambda a:a['side'])
        require([v['side'] for v in views]==[0,1] and views[0]['hp']==views[1]['hp'][::-1]
                and views[0]['validation']==views[1]['validation'], 'inconsistent paired views')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        out.save(stage)
        info = read(stage.with_suffix('.json'))
        info.update(source=str(source), source_sha256=source_hash, run=str(run),
                    ppo_checkpoint=str(updated), ppo_sha256=sha(updated/'manifest.json'),
                    diagnostics_sha256=diagnostic_sha, host_steps=batch['sampled_steps'])
        stage.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf8')
        os.link(stage, output)
        os.link(stage.with_suffix('.json'), receipt)
    return info
