"""Create a separately versioned LayerNorm candidate; GPU forward, no SGD/game."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import torch
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import load_checkpoint, save_checkpoint, capture_rng_state, restore_rng_state
from pvpbot2.layernorm_policy import migrate_first_layernorm
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes
from pvpbot2.source_snapshot import save_source_snapshot
from train_live import source_manifest


def forward(model, observations, masks, actions):
    values, probabilities, activations, logs = [], [], [], []
    with torch.inference_mode():
        for row, mask, action in zip(observations, masks, actions):
            obs = torch.as_tensor(row[None], device='cuda')
            distribution = model.policy.get_distribution(obs, action_masks=mask[None])
            probabilities.append(distribution.distributions[2].probs.cpu().numpy()[0])
            value, logp, _ = model.policy.evaluate_actions(obs,
                torch.as_tensor(action[None], device='cuda'), action_masks=mask[None])
            values.append(value.cpu().numpy()[0])
            logs.append(logp.cpu().numpy()[0])
            net = model.policy.mlp_extractor.policy_net
            activations.append(net[1](net[0](obs)).cpu().numpy()[0])
    return dict(values=np.asarray(values), log_probabilities=np.asarray(logs), probabilities=np.asarray(probabilities),
                actor_first_activations=np.asarray(activations))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--prepared', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this model migration diagnostic')
    torch.set_num_threads(1)
    sources = source_manifest(ROOT)
    args.output.mkdir(parents=True)
    generators = {'scenario': np.random.default_rng()}
    model, metadata, extra = load_checkpoint(args.source, env=None, device='cuda',
        model_class=BoundaryMaskablePPO, generators=generators)
    info = json.loads((args.prepared / 'prepared.json').read_text(encoding='utf-8'))
    data_path = args.prepared / 'observations.npz'
    if (hashlib.sha256(data_path.read_bytes()).hexdigest() != info['observations_sha256']
            or info['schema'] != metadata['normalization']['config']['schema']
            or info['policy_version'] != model.boundary_policy_version):
        raise ValueError('diagnostic observation hash/schema/policy mismatch')
    data = np.load(data_path, allow_pickle=False)
    observations, masks, actions = data['original'], data['mask'], data['action']
    count = len(info['records'])
    if (count == 0 or count != info['samples']
            or observations.shape != (count, *model.observation_space.shape)
            or observations.dtype != np.float32 or not np.isfinite(observations).all()
            or masks.shape != (count, 16) or not np.isin(masks, (0, 1)).all()
            or actions.shape != (count, 3) or not np.issubdtype(actions.dtype, np.integer)):
        raise ValueError('diagnostic observation/action/mask layout mismatch')
    for column, (offset, size) in enumerate(((0, 9), (9, 3), (12, 4))):
        if (not masks[:, offset:offset+size].any(axis=1).all()
                or not ((actions[:, column] >= 0) & (actions[:, column] < size)).all()
                or not masks[np.arange(count), offset + actions[:, column]].all()):
            raise ValueError('diagnostic action is invalid under its saved mask')
    model.policy.set_training_mode(False)
    saved_rng = capture_rng_state(generators)
    before = forward(model, observations, masks, actions)
    original_errors = dict(
        log_probability=float(np.max(np.abs(before['log_probabilities'] -
            np.asarray([row['original_log_probability'] for row in info['records']])))),
        value=float(np.max(np.abs(before['values'].reshape(-1) -
            np.asarray([row['original_value'] for row in info['records']])))))
    if max(original_errors.values()) > 3e-5:
        raise ValueError('original log probability/value reconstruction mismatch')
    migration = migrate_first_layernorm(model)
    after = forward(model, observations, masks, actions)
    restore_rng_state(saved_rng, generators)
    manifest = copy.deepcopy(metadata['manifest'])
    archive = save_source_snapshot(ROOT, args.output / 'source_snapshot', sources)
    manifest.update(policy_id=manifest['policy_id'] + ':first_layernorm_migration',
        status='architecture_migrated_candidate_not_certified', resume_from=str(args.source.resolve()),
        policy_variant=model.policy_variant, architecture_migration=migration,
        policy_class=f'{type(model.policy).__module__}.{type(model.policy).__name__}',
        code_sha256=sources, source_snapshot=archive,
        no_new_training=True, best_verified_usage_version=None,
        migration_evidence=str(args.output.resolve()))
    extra = {**(extra or {}), 'architecture_migration': migration['migration_id'],
             'restart_requires_new_episode': True, 'new_SGD_updates': 0}
    checkpoint = save_checkpoint(model, args.output / 'candidate', manifest=manifest,
        fixed_normalization=metadata['normalization']['config'], generators=generators, extra_state=extra)
    parameter_before_reload = parameter_hashes(model)
    optimizer_before_reload = optimizer_state_hashes(model)
    restored, restored_metadata, _ = load_checkpoint(checkpoint, env=None, device='cuda',
        model_class=BoundaryMaskablePPO, generators=generators)
    restored.policy.set_training_mode(False)
    reloaded = forward(restored, observations, masks, actions)
    errors = {key: float(np.max(np.abs(after[key] - reloaded[key]))) for key in after}
    if (any(errors.values()) or parameter_before_reload != parameter_hashes(restored)
            or optimizer_before_reload != optimizer_state_hashes(restored)
            or metadata['num_timesteps'] != restored_metadata['num_timesteps']
            or metadata['n_updates'] != restored_metadata['n_updates']):
        raise RuntimeError('new candidate save/load did not preserve exact values/state')
    np.savez_compressed(args.output / 'forward.npz',
        **{'before_' + k: v for k, v in before.items()}, **{'after_' + k: v for k, v in after.items()})
    result = dict(status='migrated_saved_reloaded_no_SGD', source=str(args.source.resolve()),
        candidate=str(checkpoint), prepared=str(args.prepared.resolve()),
        prepared_sha256=hashlib.sha256((args.prepared / 'observations.npz').read_bytes()).hexdigest(),
        device=str(model.device), observations=len(observations), no_game_control=True, new_SGD_updates=0,
        num_timesteps=model.num_timesteps, native_n_updates=model._n_updates,
        policy_version=model.boundary_policy_version, function_preserved=False,
        existing_parameters_and_adam_preserved=True, original_reconstruction_errors=original_errors,
        reload_max_absolute_errors=errors,
        before_actor_first_abs_ge_099=float(np.mean(np.abs(before['actor_first_activations']) >= .99)),
        after_actor_first_abs_ge_099=float(np.mean(np.abs(after['actor_first_activations']) >= .99)),
        mean_abs_roll_probability_change=float(np.mean(np.abs(before['probabilities'][:,1]-after['probabilities'][:,1]))),
        claim_limit='Normalization/forward check only; frozen live regression and actual PPO comparison still required')
    (args.output / 'migration.json').write_text(json.dumps(migration, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
