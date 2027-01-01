"""Strict, CPU-only frozen actor. Import depends on NumPy and stdlib only.

Input is already scaled by the caller's matching observation adapter. This
module never reads a game, sends an action, loads pickle, or imports torch.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np

SCHEMA = 'pvpbot2_numpy_frozen_actor_v1'
DIMENSION = 7922
ACTION_DIMS = (9, 3, 4)
EPS = 1e-5
NORMALIZATION_SHA256 = '630848f5a9e8ce23c8b7879f4fa28a964832d39d8208b4cf83fd1bebcf5df53e'
POLICY_SOURCE_SHA256 = '2f279871ce0b4046558fc03084f83b7445d26a517c05470102b462e763182a5e'
VARIANTS = ('first_hidden_layernorm_tanh_v1',
            'first_hidden_layernorm_tanh_v1+roll_logit_prior_shift_v1')
SHAPES = {
    'mlp_extractor.policy_net.0.weight': (128, DIMENSION),
    'mlp_extractor.policy_net.0.bias': (128,),
    'mlp_extractor.policy_net.1.0.weight': (128,),
    'mlp_extractor.policy_net.1.0.bias': (128,),
    'mlp_extractor.policy_net.2.weight': (128, 128),
    'mlp_extractor.policy_net.2.bias': (128,),
    'action_net.weight': (16, 128), 'action_net.bias': (16,),
}
ARCHITECTURE = {'name': VARIANTS[0], 'input_dimension': DIMENSION,
                'hidden_dimensions': [128, 128], 'layernorm_eps': EPS,
                'layernorm_variance': 'population', 'activation': 'tanh',
                'action_dimensions': list(ACTION_DIMS), 'dtype': 'float32',
                'feature_extractor': 'FlattenExtractor', 'input_scaling': 'caller_already_scaled',
                'logits': '16_raw_linear_outputs_no_extra_prior'}


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def bytes_sha(value):
    return hashlib.sha256(value).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def validate_normalization(normalization):
    if json_sha(normalization) != NORMALIZATION_SHA256:
        raise ValueError('unsupported full fixed-normalization/schema hash')


def validate_arrays(arrays):
    if set(arrays) != set(SHAPES):
        raise ValueError('actor weight keys differ from the exact whitelist')
    for key, shape in SHAPES.items():
        value = arrays[key]
        if not isinstance(value, np.ndarray) or value.dtype != np.dtype('float32') or value.shape != shape:
            raise ValueError(f'unsupported weight dtype/shape: {key}')
        if not np.isfinite(value).all():
            raise ValueError(f'nonfinite weight: {key}')


def _matrix(value, dimension, name):
    value = np.asarray(value)
    if value.dtype != np.float32 or value.ndim not in (1, 2) or value.shape[-1] != dimension:
        raise ValueError(f'{name} must be float32 ({dimension},) or (batch,{dimension})')
    if value.ndim == 2 and not 1 <= value.shape[0] <= 64:
        raise ValueError('batch must have 1..64 rows')
    if not np.isfinite(value).all():
        raise ValueError(f'{name} is nonfinite')
    return value[None, :] if value.ndim == 1 else value, value.ndim == 1


def _log_softmax(values):
    maximum = np.max(values, axis=-1, keepdims=True)
    return values - (maximum + np.log(np.sum(np.exp(values-maximum), axis=-1, keepdims=True)))


def masked_distribution(logits, masks):
    """SB3 2.7.1 categorical normalization, then -1e8 mask per head.

Each head needs a legal action. All-false masks are rejected as invalid input,
instead of returning SB3's mathematically defined but mechanically illegal
uniform fallback. Valid masks retain SB3 probabilities/log-prob semantics.
"""
    logits, single = _matrix(logits, 16, 'logits')
    masks = np.asarray(masks)
    if masks.dtype != np.bool_ or masks.shape != ((16,) if single else logits.shape):
        raise ValueError('mask must be boolean with exactly the logits shape')
    masks = masks[None, :] if single else masks
    probabilities, logs = [], []
    start = 0
    for size in ACTION_DIMS:
        mask = masks[:, start:start+size]
        if not np.all(np.any(mask, axis=1)):
            raise ValueError('every action head must contain a legal option')
        original = _log_softmax(logits[:, start:start+size])
        masked = _log_softmax(np.where(mask, original, np.float32(-1e8)))
        # torch Categorical.probs is softmax(logits), not exp(logits).
        probabilities.append(np.exp(_log_softmax(masked)))
        logs.append(masked)
        start += size
    probs, log_probs = np.concatenate(probabilities, axis=1), np.concatenate(logs, axis=1)
    return (probs[0], log_probs[0]) if single else (probs, log_probs)


def choose_actions(probabilities, log_probabilities, *, rng=None, deterministic=False):
    """Independent categorical heads; explicit NumPy Generator for sampling.

Same categorical law as SB3, not the same PRNG stream or identical draws for
the same integer seed. Joint log-prob is the sum of the three selected logs.
"""
    probs, single = _matrix(probabilities, 16, 'probabilities')
    logs, single_log = _matrix(log_probabilities, 16, 'log probabilities')
    if probs.shape != logs.shape or single != single_log:
        raise ValueError('probability/log-probability shapes differ')
    if not deterministic and not isinstance(rng, np.random.Generator):
        raise ValueError('stochastic sampling requires an explicit NumPy Generator')
    actions = np.zeros((len(probs), 3), dtype=np.int64)
    joint = np.zeros(len(probs), dtype=np.float32)
    start = 0
    for head, size in enumerate(ACTION_DIMS):
        part = probs[:, start:start+size]
        if np.any(part < 0) or not np.allclose(part.sum(1), 1, rtol=0, atol=2e-6):
            raise ValueError('invalid categorical probabilities')
        if deterministic:
            selected = part.argmax(1)
        else:
            # Float64 CDF avoids accumulation rounding at its terminal edge.
            cdf = np.cumsum(part, axis=1, dtype=np.float64)
            cdf /= cdf[:, -1:]
            selected = (rng.random(len(part))[:, None] >= cdf).sum(1)
        actions[:, head] = selected
        joint += logs[np.arange(len(probs)), start + selected]
        start += size
    return (actions[0], joint[0]) if single else (actions, joint)


class FrozenActor:
    """Validated immutable weights; serial c_einsum avoids BLAS thread pools."""
    def __init__(self, arrays, *, normalization):
        validate_normalization(normalization)
        validate_arrays(arrays)
        self.weights = {key: np.array(value, dtype=np.float32, order='C', copy=True)
                        for key, value in arrays.items()}
        for value in self.weights.values():
            value.flags.writeable = False
        self.normalization_sha256 = NORMALIZATION_SHA256

    @classmethod
    def load(cls, directory, *, expected_manifest_sha256, normalization):
        """Caller supplies trusted manifest SHA; hashes provide integrity, not signatures."""
        if not valid_sha(expected_manifest_sha256):
            raise ValueError('explicit trusted manifest SHA256 required')
        directory = Path(directory)
        manifest_bytes = (directory/'manifest.json').read_bytes()
        if len(manifest_bytes) > 2_000_000 or bytes_sha(manifest_bytes) != expected_manifest_sha256:
            raise ValueError('frozen manifest integrity failure')
        manifest = json.loads(manifest_bytes)
        required = {'schema', 'architecture', 'normalization', 'normalization_sha256', 'source',
                    'weights_file', 'weights_sha256', 'weights', 'export_tool_sha256'}
        if set(manifest) != required or manifest['schema'] != SCHEMA or manifest['architecture'] != ARCHITECTURE:
            raise ValueError('unsupported frozen actor manifest/architecture')
        validate_normalization(normalization)
        validate_normalization(manifest['normalization'])
        if manifest['normalization_sha256'] != NORMALIZATION_SHA256:
            raise ValueError('normalization metadata mismatch')
        source = manifest['source']
        source_keys = {'checkpoint_manifest_sha256', 'model_zip_sha256', 'policy_pth_sha256',
                       'policy_source_sha256', 'policy_variant', 'policy_version', 'run_id'}
        if (not isinstance(source, dict) or set(source) != source_keys
                or any(not valid_sha(source[k]) for k in source_keys if k.endswith('sha256'))
                or source['policy_source_sha256'] != POLICY_SOURCE_SHA256
                or source['policy_variant'] not in VARIANTS
                or type(source['policy_version']) is not int or source['policy_version'] < 0
                or not isinstance(source['run_id'], str) or not source['run_id']
                or not valid_sha(manifest['export_tool_sha256'])):
            raise ValueError('unsupported/unidentified source policy')
        if manifest['weights_file'] != 'actor.npz' or set(manifest['weights']) != set(SHAPES):
            raise ValueError('unknown weight file or weight keys')
        raw = (directory/'actor.npz').read_bytes()
        if len(raw) > 8_000_000 or bytes_sha(raw) != manifest['weights_sha256']:
            raise ValueError('actor NPZ integrity failure')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (len(entries) != len(SHAPES) or {x.filename for x in entries} != {k+'.npy' for k in SHAPES}
                    or any(x.file_size > 5_000_000 for x in entries)):
                raise ValueError('NPZ members outside whitelist/size limit')
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        validate_arrays(arrays)
        for key, value in arrays.items():
            expected = {'shape': list(SHAPES[key]), 'dtype': 'float32', 'sha256': bytes_sha(value.tobytes(order='C'))}
            if manifest['weights'][key] != expected:
                raise ValueError(f'array hash/schema mismatch: {key}')
        actor = cls(arrays, normalization=normalization)
        actor.manifest = manifest
        actor.manifest_sha256 = expected_manifest_sha256
        return actor

    def raw_logits(self, observation):
        x, single = _matrix(observation, DIMENSION, 'already-scaled observation')
        weights = self.weights
        linear = lambda value, stem: np.einsum('bi,oi->bo', value, weights[stem+'.weight'],
                                               optimize=False) + weights[stem+'.bias']
        first = linear(x, 'mlp_extractor.policy_net.0')
        centered = first - first.mean(axis=1, keepdims=True, dtype=np.float32)
        variance = np.mean(centered*centered, axis=1, keepdims=True, dtype=np.float32)
        norm = centered / np.sqrt(variance + np.float32(EPS))
        norm = norm * weights['mlp_extractor.policy_net.1.0.weight'] + weights['mlp_extractor.policy_net.1.0.bias']
        hidden = np.tanh(linear(np.tanh(norm), 'mlp_extractor.policy_net.2'))
        result = linear(hidden, 'action_net')
        if not np.isfinite(result).all():
            raise ValueError('nonfinite actor output')
        return result[0] if single else result

    def predict(self, observation, masks, *, rng=None, deterministic=False):
        logits = self.raw_logits(observation)
        probabilities, logs = masked_distribution(logits, masks)
        action, log_prob = choose_actions(probabilities, logs, rng=rng, deterministic=deterministic)
        return {'action': action, 'log_prob': log_prob, 'raw_logits': logits, 'probabilities': probabilities}
