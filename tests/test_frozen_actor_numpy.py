"""NumPy runtime tests and a small one-thread PyTorch CPU comparison."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pvpbot2 import frozen_actor_numpy as mod


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    # Tiny synthetic normalization identity only in this test; production pins
    # the real complete 7922 schema. Real checkpoint parity is a separate audit.
    norm = {'test_only': 'normalization fixture'}
    monkeypatch.setattr(mod, 'NORMALIZATION_SHA256', mod.json_sha(norm))
    rng = np.random.default_rng(197)
    arrays = {key: (rng.normal(0, .04, shape)).astype('float32') for key, shape in mod.SHAPES.items()}
    arrays['mlp_extractor.policy_net.1.0.weight'][:] = 1
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    raw = buffer.getvalue()
    manifest = {'schema': mod.SCHEMA, 'architecture': mod.ARCHITECTURE,
        'normalization': norm, 'normalization_sha256': mod.NORMALIZATION_SHA256,
        'source': {'checkpoint_manifest_sha256': 'a'*64, 'model_zip_sha256': 'b'*64,
                   'policy_pth_sha256': 'c'*64, 'policy_source_sha256': mod.POLICY_SOURCE_SHA256,
                   'policy_variant': mod.VARIANTS[0], 'policy_version': 3, 'run_id': 'fixture'},
        'weights_file': 'actor.npz', 'weights_sha256': mod.bytes_sha(raw),
        'weights': {k: {'shape': list(v.shape), 'dtype': 'float32', 'sha256': mod.bytes_sha(v.tobytes())}
                    for k, v in arrays.items()}, 'export_tool_sha256': 'd'*64}
    (tmp_path/'actor.npz').write_bytes(raw)
    def save_manifest():
        value = json.dumps(manifest).encode()
        (tmp_path/'manifest.json').write_bytes(value)
        return mod.bytes_sha(value)
    return tmp_path, norm, arrays, manifest, save_manifest


def test_numpy_import_does_not_load_torch_or_devices():
    command = ('import sys; import pvpbot2.frozen_actor_numpy; '
               'import scripts.export_frozen_actor; '
               'assert "torch" not in sys.modules; assert "pymem" not in sys.modules; '
               'assert "pvpbot2.live_io" not in sys.modules; print("inert")')
    result = subprocess.run([sys.executable, '-c', command], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_strict_full_normalization_hash():
    with pytest.raises(ValueError): mod.validate_normalization({'kind': 'fixed_observable_scaling'})


def test_load_hash_schema_and_weight_integrity(bundle):
    path, norm, arrays, manifest, save = bundle
    actor = mod.FrozenActor.load(path, expected_manifest_sha256=save(), normalization=norm)
    assert actor.raw_logits(np.zeros(7922, np.float32)).shape == (16,)
    assert not actor.weights['action_net.bias'].flags.writeable
    with pytest.raises(ValueError): mod.FrozenActor.load(path, expected_manifest_sha256='0'*64, normalization=norm)
    content = bytearray((path/'actor.npz').read_bytes()); content[-8] ^= 1
    (path/'actor.npz').write_bytes(content)
    with pytest.raises(ValueError): mod.FrozenActor.load(path, expected_manifest_sha256=save(), normalization=norm)


@pytest.mark.parametrize('mutation', ['eps', 'unknown_key', 'path', 'source', 'shape', 'normalization'])
def test_unknown_manifest_contract_rejected(bundle, mutation):
    path, norm, arrays, manifest, save = bundle
    # architecture nested copy: don't mutate the module's actual contract.
    manifest['architecture'] = dict(manifest['architecture'])
    if mutation == 'eps': manifest['architecture']['layernorm_eps'] = 1e-4
    if mutation == 'unknown_key': manifest['extra'] = True
    if mutation == 'path': manifest['weights_file'] = '../actor.npz'
    if mutation == 'source': manifest['source']['policy_source_sha256'] = 'e'*64
    if mutation == 'shape': manifest['weights']['action_net.bias']['shape'] = [17]
    if mutation == 'normalization': manifest['normalization'] = {'test_only': 'different'}
    with pytest.raises(ValueError): mod.FrozenActor.load(path, expected_manifest_sha256=save(), normalization=norm)


@pytest.mark.parametrize('kind', ['float64', 'nan', 'wrong_shape', 'extra_tensor'])
def test_unrecognized_arrays_rejected(bundle, kind):
    _, norm, arrays, _, _ = bundle
    arrays = dict(arrays)
    if kind == 'float64': arrays['action_net.bias'] = arrays['action_net.bias'].astype('float64')
    if kind == 'nan': arrays['action_net.bias'][0] = np.nan
    if kind == 'wrong_shape': arrays['action_net.bias'] = np.zeros(17, np.float32)
    if kind == 'extra_tensor': arrays['extra'] = np.zeros(1, np.float32)
    with pytest.raises(ValueError): mod.FrozenActor(arrays, normalization=norm)


def test_mask_legality_none_only_and_stochastic_reproducibility():
    logits = np.linspace(-2, 2, 16, dtype=np.float32)
    mask = np.zeros(16, bool); mask[[0, 9, 12]] = True
    probs, logs = mod.masked_distribution(logits, mask)
    assert np.array_equal(probs[mask], np.ones(3)) and np.count_nonzero(probs) == 3
    action, logp = mod.choose_actions(probs, logs, rng=np.random.default_rng(13))
    assert action.tolist() == [0, 0, 0] and logp == 0
    mask[9] = False
    with pytest.raises(ValueError): mod.masked_distribution(logits, mask)
    with pytest.raises(ValueError): mod.masked_distribution(logits, np.ones(16, np.int32))
    probs, logs = mod.masked_distribution(logits, np.ones(16, bool))
    first = mod.choose_actions(probs, logs, rng=np.random.default_rng(13))
    second = mod.choose_actions(probs, logs, rng=np.random.default_rng(13))
    assert np.array_equal(first[0], second[0]) and first[1] == second[1]
    with pytest.raises(ValueError): mod.choose_actions(probs, logs)


def test_torch_cpu_reference_small_batch_and_population_variance(bundle):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    import torch.nn.functional as F
    from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1: torch.set_num_interop_threads(1)
    _, norm, arrays, _, _ = bundle
    actor = mod.FrozenActor(arrays, normalization=norm)
    rng = np.random.default_rng(91)
    x = rng.uniform(-1, 1, (8, 7922)).astype('float32')
    x[0] = 0; x[1] = 1; x[2] = -1
    w = {k: torch.from_numpy(v) for k, v in arrays.items()}
    linear = lambda value, stem: F.linear(value, w[stem+'.weight'], w[stem+'.bias'])
    def reference(values):
        first = linear(torch.from_numpy(values), 'mlp_extractor.policy_net.0')
        normed = F.layer_norm(first, (128,), w['mlp_extractor.policy_net.1.0.weight'],
                              w['mlp_extractor.policy_net.1.0.bias'], 1e-5)
        return linear(torch.tanh(linear(torch.tanh(normed), 'mlp_extractor.policy_net.2')), 'action_net')
    with torch.inference_mode():
        expected = reference(x)
        actual = actor.raw_logits(x)
        np.testing.assert_allclose(actual, expected.numpy(), rtol=0, atol=2e-5)
        masks = rng.random((8, 16)) > .5; masks[:, [0, 9, 12]] = True
        dist = MaskableMultiCategoricalDistribution([9, 3, 4]).proba_distribution(expected)
        dist.apply_masking(masks)
        probs, logs = mod.masked_distribution(actual, masks)
        np.testing.assert_allclose(probs, np.concatenate([d.probs.numpy() for d in dist.distributions], 1), atol=3e-6, rtol=0)
        action, logp = mod.choose_actions(probs, logs, deterministic=True)
        np.testing.assert_array_equal(action, dist.mode().numpy())
        np.testing.assert_allclose(logp, dist.log_prob(torch.from_numpy(action)).numpy(), atol=2e-5, rtol=0)
        # Exactly zero first-layer population variance exercises epsilon/affine.
        arrays['mlp_extractor.policy_net.0.weight'][:] = 0
        arrays['mlp_extractor.policy_net.0.bias'][:] = .37
        actual = mod.FrozenActor(arrays, normalization=norm).raw_logits(x[:1])
        np.testing.assert_allclose(actual, reference(x[:1]).numpy(), atol=2e-5, rtol=0)


def test_invalid_input_does_not_get_silently_scaled_or_clipped(bundle):
    _, norm, arrays, _, _ = bundle
    actor = mod.FrozenActor(arrays, normalization=norm)
    for value in (np.zeros(7922), np.zeros(7918, np.float32), np.full(7922, np.nan, np.float32)):
        with pytest.raises(ValueError): actor.raw_logits(value)
    assert np.isfinite(actor.raw_logits(np.full(7922, -2, np.float32))).all()
