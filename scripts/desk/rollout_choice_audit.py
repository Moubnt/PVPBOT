"""Replay a closed update on its actual states, without optimizing or controlling a game."""
from pathlib import Path

import numpy as np
import torch

from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import load_checkpoint
from pvpbot2 import training_desk as desk
from scripts.desk.tactical_review import rows


def replay(checkpoint, arrays, indices):
    model, _, _ = load_checkpoint(checkpoint, env=None, device='cpu',
                                  model_class=BoundaryMaskablePPO, restore_rng=False)
    model.policy.set_training_mode(False)
    logps, probabilities = [], []
    with torch.inference_mode():
        for start in range(0, len(indices), 48):
            ix = indices[start:start + 48]
            actions = torch.from_numpy(arrays['actions'][ix]).long()
            dist = model.policy.get_distribution(torch.from_numpy(arrays['observations'][ix]),
                                                 action_masks=arrays['action_masks'][ix])
            logps.extend(dist.log_prob(actions).tolist())
            scores = []
            for tactic in range(model.action_space.nvec[-1]):
                choice = actions.clone()
                choice[:, 2] = tactic
                scores.append(dist.log_prob(choice))
            probabilities.extend(torch.stack(scores, dim=1).softmax(1)[:, [0, 2]].tolist())
    return np.array(logps), np.array(probabilities)


def measure(run):
    diagnostic = run / 'diagnostics/first_complete_rollout'
    meta = desk.read(diagnostic / 'manifest.json')
    if meta['boundary']['audit_status'] != 'complete_boundary':
        raise ValueError('requires a closed on-policy batch')
    with np.load(diagnostic / 'rollout.npz') as buffer:
        arrays = {k: buffer[k][:, 0] for k in buffer.files}
    actions = arrays['actions']
    starts = np.flatnonzero(arrays['episode_starts'])
    bounds = np.r_[starts, len(actions)]
    config = desk.read(run / 'configuration.json')['arguments']
    n_before = 0 if config.get('skip_initial_evaluation') else config['eval_episodes'] * len(config['eval_policies'])
    games = list(rows(run / 'episodes.jsonl'))[n_before:n_before + len(starts)]
    if (starts[0] != 0 or [g['steps'] for g in games] != list(np.diff(bounds))
            or any(g['policy_version'] != meta['policy_version'] for g in games)):
        raise ValueError('recorded rounds do not align with the actual PPO batch')
    ix = np.flatnonzero((arrays['action_masks'][:, 14] > 0) & (arrays['action_masks'][:, 12] > 0))
    before_path = run / 'candidates/0001_initial'
    after_path = run / 'candidates/0002_batch_0001'
    if desk.read(after_path / 'manifest.json')['manifest']['policy_version'] != meta['policy_version'] + 1:
        raise ValueError('candidate is not the successor of the rollout policy')
    old_logps, before = replay(before_path, arrays, ix)
    _, after = replay(after_path, arrays, ix)
    error = float(np.max(np.abs(old_logps - arrays['old_logprobs'][ix])))
    if error > .0005:
        raise ValueError(f'old policy replay differs from the actual sample ({error})')
    selectable = (before[:, 0] > 1e-7) & (before[:, 1] > 1e-7)
    result = []
    for start, end, game in zip(bounds, bounds[1:], games):
        mask = (ix >= start) & (ix < end) & selectable
        selected = ix[mask]
        tactics = actions[selected, 2]
        result.append(dict(episode=game['episode_id'], outcome=game['outcome'], steps=int(end-start),
                           reward=float(arrays['rewards'][start:end].sum()),
                           eligible=int(mask.sum()), chose_light=int((tactics == 2).sum()),
                           chose_wait=int((tactics == 0).sum()),
                           mean_light_before=float(before[mask, 1].mean()) if len(selected) else None,
                           mean_light_after=float(after[mask, 1].mean()) if len(selected) else None))
    return dict(run=str(run.resolve()), source=meta['policy_version'], successor=meta['policy_version']+1,
                observed_direction_and_sprint_held_fixed=True, samples=len(actions),
                old_logp_max_error=error, games=result)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    desk.save(args.output, measure(args.run))
