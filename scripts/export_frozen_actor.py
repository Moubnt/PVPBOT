"""Export a trusted local D checkpoint to a NumPy-only actor. No game access.

Does not unpickle SB3 metadata, optimizer, or RNG. Only policy.pth is read with
torch.load(weights_only=True, map_location='cpu') after source hash validation.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvpbot2.frozen_actor_numpy import (ARCHITECTURE, NORMALIZATION_SHA256, POLICY_SOURCE_SHA256,
    SCHEMA, SHAPES, VARIANTS, bytes_sha, valid_sha, validate_arrays, validate_normalization)


def read_trusted_source(checkpoint, *, expected_source_manifest_sha256):
    if not valid_sha(expected_source_manifest_sha256):
        raise ValueError('explicit trusted local source manifest SHA required')
    checkpoint = Path(checkpoint).resolve()
    raw_manifest = (checkpoint/'manifest.json').read_bytes()
    if bytes_sha(raw_manifest) != expected_source_manifest_sha256:
        raise ValueError('checkpoint manifest SHA mismatch')
    metadata = json.loads(raw_manifest)
    files = metadata.get('files', {})
    if (metadata.get('schema_version') != 1
            or metadata.get('algorithm') != 'pvpbot2.boundary_ppo.BoundaryMaskablePPO'
            or set(files) != {'model.zip', 'rng.pkl', 'extra_state.pkl'}
            or metadata.get('normalization', {}).get('kind') != 'fixed'):
        raise ValueError('unsupported source checkpoint format')
    for name, expected in files.items():
        file = (checkpoint/name).resolve()
        if file.parent != checkpoint or not valid_sha(expected) or bytes_sha(file.read_bytes()) != expected:
            raise ValueError(f'checkpoint file integrity failure: {name}')
    normalization = metadata['normalization']['config']
    validate_normalization(normalization)
    info = metadata['manifest']
    if (info.get('policy_class') != 'pvpbot2.layernorm_policy.FirstLayerNormMaskablePolicy'
            or info.get('policy_variant') not in VARIANTS or info.get('stage') != 'D_pvp'
            or info.get('code_sha256', {}).get('pvpbot2/layernorm_policy.py') != POLICY_SOURCE_SHA256
            or info.get('fixed_normalization') != normalization
            or type(info.get('policy_version')) is not int):
        raise ValueError('unrecognized policy implementation/normalization/source SHA')
    # Read already verified bytes, preventing path replacement between hash and zip read.
    model_bytes = (checkpoint/'model.zip').read_bytes()
    if bytes_sha(model_bytes) != files['model.zip']:
        raise ValueError('model changed during export')
    with zipfile.ZipFile(io.BytesIO(model_bytes)) as archive:
        entries = archive.infolist()
        known = {'data', 'pytorch_variables.pth', 'policy.pth', 'policy.optimizer.pth',
                 '_stable_baselines3_version', 'system_info.txt'}
        if len(entries) != len(known) or {entry.filename for entry in entries} != known:
            raise ValueError('unsupported SB3 archive members')
        data = json.loads(archive.read('data'))
        if (data.get('policy_kwargs') != {'net_arch': {'pi': [128, 128], 'vf': [128, 128]}}
                or data.get('use_sde') is not False or data.get('policy_variant') != info['policy_variant']
                or data.get('policy_class', {}).get('__module__') != 'pvpbot2.layernorm_policy'
                or data.get('observation_space', {}).get('_shape') != [7922]
                or data.get('observation_space', {}).get('dtype') != 'float32'
                or data.get('action_space', {}).get('nvec') != '[9 3 4]'
                or data.get('action_space', {}).get('start') != '[0 0 0]'
                or archive.read('_stable_baselines3_version').decode().strip() != '2.7.1'):
            raise ValueError('unsupported serialized policy architecture/action space')
        policy_bytes = archive.read('policy.pth')
    source = {'checkpoint_manifest_sha256': expected_source_manifest_sha256,
              'model_zip_sha256': files['model.zip'], 'policy_pth_sha256': bytes_sha(policy_bytes),
              'policy_source_sha256': POLICY_SOURCE_SHA256, 'policy_variant': info['policy_variant'],
              'policy_version': info['policy_version'], 'run_id': info['run_id']}
    return policy_bytes, normalization, source


def read_cpu_state(policy_bytes):
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    state = torch.load(io.BytesIO(policy_bytes), map_location='cpu', weights_only=True)
    shapes = dict(SHAPES)
    shapes.update({key.replace('policy_net', 'value_net'): shape
                   for key, shape in SHAPES.items() if 'policy_net' in key})
    shapes.update({'value_net.weight': (1, 128), 'value_net.bias': (1,)})
    if not isinstance(state, dict) or set(state) != set(shapes):
        raise ValueError('full source policy tensor keys outside exact whitelist')
    for key, value in state.items():
        if (type(value) is not torch.Tensor or tuple(value.shape) != shapes[key]
                or value.dtype != torch.float32 or value.device.type != 'cpu'
                or not torch.isfinite(value).all().item()):
            raise ValueError(f'unsupported tensor dtype/shape/device/value: {key}')
    return state


def export_checkpoint(checkpoint, destination, *, expected_source_manifest_sha256):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('frozen export destination must be new')
    policy_bytes, normalization, source = read_trusted_source(checkpoint,
        expected_source_manifest_sha256=expected_source_manifest_sha256)
    state = read_cpu_state(policy_bytes)
    arrays = {key: state[key].detach().contiguous().numpy().copy() for key in SHAPES}
    validate_arrays(arrays)
    import numpy as np
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    payload = buffer.getvalue()
    manifest = {'schema': SCHEMA, 'architecture': ARCHITECTURE,
                'normalization': normalization, 'normalization_sha256': NORMALIZATION_SHA256,
                'source': source, 'weights_file': 'actor.npz', 'weights_sha256': bytes_sha(payload),
                'weights': {key: {'shape': list(value.shape), 'dtype': 'float32',
                                  'sha256': bytes_sha(value.tobytes(order='C'))} for key, value in arrays.items()},
                'export_tool_sha256': bytes_sha(Path(__file__).read_bytes())}
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    destination.mkdir(parents=True)
    (destination/'actor.npz').write_bytes(payload)
    (destination/'manifest.json').write_bytes(manifest_bytes)
    return {'destination': str(destination), 'manifest_sha256': bytes_sha(manifest_bytes),
            'actor_sha256': bytes_sha(payload), 'actor_bytes': len(payload), 'source': source}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-source-manifest-sha256', required=True)
    parser.add_argument('--trusted-local', action='store_true', help='Explicit acknowledgement of trusted local checkpoint provenance')
    args = parser.parse_args(argv)
    if not args.trusted_local:
        parser.error('--trusted-local is required; do not export unknown downloaded checkpoints')
    # This process only. Does not change any already running training process.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    result = export_checkpoint(args.checkpoint, args.output,
                              expected_source_manifest_sha256=args.expected_source_manifest_sha256)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
