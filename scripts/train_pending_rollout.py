"""Explicit one-time CUDA optimization of a stopped run's sealed closed prefix."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.metadata
import json
import pickle
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--peer-result', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args(argv)
    from pvpbot2.pending_rollout import (verify_pending_rollout, reserve_pending, consume_pending, checkpoint_identity,
                                         require, sha256, ARRAY_KEYS)
    artifact = verify_pending_rollout(args.artifact, checkpoint=args.checkpoint)
    require(artifact['state'] == 'pending', 'artifact is not pending')
    run = Path(artifact['source_run'])
    config = read_json(run/'configuration.json')
    peer = read_json(args.peer_result)
    events = [json.loads(line) for line in (run/'events.jsonl').read_bytes().splitlines()]
    stopped = [event for event in events if event.get('event') == 'partner_stop_result']
    require(len(stopped) == 1, 'source paired stop receipt missing or duplicate')
    stop = stopped[0]['result']
    process = stop.get('process', {})
    require(stop.get('stop_acknowledged') is True and process.get('running') is False
            and process.get('forced') is False and process.get('exit_code') == 0,
            'source peer did not exit cleanly')
    require(peer.get('run_id') == config['run_id'] and peer.get('phase') == 'stopped'
            and peer.get('os_keys_verified') is True and peer.get('os_keys') == []
            and peer.get('inputs_disabled') is True and peer.get('maintenance_disabled') is True,
            'source peer release is unverified')
    require(peer.get('runtime', {}).get('enabled') is False
            and peer['runtime'].get('held') == [] and peer['runtime'].get('pending') == {},
            'source peer runtime still owns input')
    checkpoint_meta = read_json(args.checkpoint/'manifest.json')
    for package, version in checkpoint_meta['versions'].items():
        require(importlib.metadata.version(package) == version, 'dependency version changed: '+package)
    algorithm_files = ('pvpbot2/boundary_ppo.py', 'pvpbot2/checkpoint.py', 'pvpbot2/layernorm_policy.py')
    algorithm_hashes = {name: sha256(ROOT/name) for name in algorithm_files}
    require(all(config['code_sha256'].get(name) == digest for name, digest in algorithm_hashes.items()),
            'source learner algorithm implementation changed')
    output = args.output.resolve()
    require(output.is_relative_to(ROOT) and not output.exists(), 'output must be a new project directory')
    output.mkdir(parents=True)
    consumer_files = (Path(__file__), ROOT/'pvpbot2/pending_training.py', ROOT/'pvpbot2/pending_rollout.py')
    consumer_source = {str(file.relative_to(ROOT)).replace('\\', '/'): sha256(file) for file in consumer_files}
    for file in consumer_files:
        (output/file.name).write_bytes(file.read_bytes())
    write_json(output/'source_semantics.json', artifact['semantic_contract'])
    write_json(output/'stop_evidence.json', dict(source_run=str(run), source_event=stopped[0],
        peer_result=str(args.peer_result.resolve()), peer_result_sha256=sha256(args.peer_result),
        source_resources_sha256=sha256(run/'resources.jsonl'), run_summary_sha256=sha256(run/'run_summary.json')))
    import numpy as np
    import torch
    from stable_baselines3.common.logger import configure
    from pvpbot2.boundary_ppo import BoundaryMaskablePPO
    from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
    from pvpbot2.pending_training import prepare_buffer, native_update
    require(torch.cuda.is_available(), 'CUDA is required')
    torch.set_num_threads(1)
    with (args.checkpoint/'rng.pkl').open('rb') as stream:
        saved_rng = pickle.load(stream)
    generators = {name: np.random.Generator(getattr(np.random, state['bit_generator'])())
                  for name, state in saved_rng.get('generators', {}).items()}
    model, metadata, extra = load_checkpoint(args.checkpoint, env=None, model_class=BoundaryMaskablePPO,
                                             device='cuda', generators=generators)
    require(model.env is None, 'offline consumer must not have an environment')
    model.set_logger(configure(str(output/'native_logs'), ['json']))
    # Catch serialization/schema drift before reserving or changing Adam.
    roundtrip = output/'verified_before_update'
    save_checkpoint(model, roundtrip, manifest=metadata['manifest'],
        fixed_normalization=metadata['normalization']['config'], generators=generators, extra_state=extra)
    roundtrip_identity, _, _ = checkpoint_identity(roundtrip)
    require(roundtrip_identity == artifact['identity'], 'loaded checkpoint does not round-trip exact policy/Adam/semantics')
    with np.load(args.artifact/'arrays.npz', allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in ARRAY_KEYS}
    buffer, verification = prepare_buffer(model, arrays,
        closed_ends=[episode['end_exclusive'] for episode in artifact['closed_episodes']],
        behavior_inference_device=config.get('rollout_inference', {}).get('requested_device', 'model'))
    write_json(output/'verification.json', dict(**verification, algorithm_hashes=algorithm_hashes,
        source_batch_id=artifact['batch_id'], source_policy_version=artifact['identity']['policy_version'],
        checkpoint=str(args.checkpoint.resolve()), checkpoint_manifest_sha256=sha256(args.checkpoint/'manifest.json'),
        checkpoint_rng_sha256=sha256(args.checkpoint/'rng.pkl'), named_rng_keys=sorted(generators),
        consumer_source=consumer_source,
        device=str(model.device), peer_source_stopped=True, current_input_operations=0))
    if args.validate_only:
        print(json.dumps(dict(status='validated_no_update', **verification), ensure_ascii=False))
        return 0
    reservation = reserve_pending(args.artifact, consumer_id=str(output), checkpoint=args.checkpoint,
                                  expected_semantics=artifact['semantic_contract'])
    write_json(output/'reservation.json', reservation)
    try:
        result = native_update(model, buffer)
        model.last_rollout_audit = dict(status='completed_pending_closed_prefix',
            actual_steps=artifact['steps'], eligible_for_training_steps=artifact['steps'],
            optimizer_completed=True, source_batch_id=artifact['batch_id'],
            source_diagnostic_partial_steps=artifact['dropped_partial_steps'], **result)
        candidate = output/'candidate'
        new_manifest = copy.deepcopy(metadata['manifest'])
        new_manifest.update(policy_version=model.boundary_policy_version,
            policy_id=output.name+':v'+str(model.boundary_policy_version),
            status='candidate_not_certified', resume_from=str(args.checkpoint.resolve()),
            pending_prefix_update=result, source_pending_artifact=str(args.artifact.resolve()),
            pending_consumer_source=consumer_source, pending_consumer_snapshot=str(output),
            consumed_pending_batch_ids=[*new_manifest.get('consumed_pending_batch_ids', []), artifact['batch_id']],
            pending_rollout_reservations={**new_manifest.get('pending_rollout_reservations', {}),
                                          artifact['batch_id']: reservation['token']})
        save_checkpoint(model, candidate, manifest=new_manifest,
            fixed_normalization=metadata['normalization']['config'], generators=generators,
            extra_state={**(extra or {}), 'pending_prefix_update': result, 'restart_requires_new_episode': True})
        consume_pending(args.artifact, reservation, completed_checkpoint=candidate)
        model.logger.dump(step=model.num_timesteps)
        write_json(output/'result.json', dict(status='consumed', at_utc=datetime.now(timezone.utc).isoformat(),
            source_batch_id=artifact['batch_id'], candidate=str(candidate), **result))
        print(json.dumps(dict(status='consumed', candidate=str(candidate), **result), ensure_ascii=False))
        return 0
    except BaseException as error:
        write_json(output/'failure.json', dict(error=repr(error), reservation=reservation,
            state='in_flight_or_committed_verify_authority', automatic_retry_allowed=False,
            recovery_checkpoint=str(args.checkpoint.resolve())))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
