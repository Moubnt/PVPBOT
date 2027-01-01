"""Export source validation never deserializes SB3/Python checkpoint state."""
import io
import json
import zipfile

import pytest

from scripts import export_frozen_actor as export


@pytest.fixture
def source(tmp_path, monkeypatch):
    normalization = {'fixture': 'trusted source validation only'}
    monkeypatch.setattr(export, 'validate_normalization', lambda n: n == normalization or
                        (_ for _ in ()).throw(ValueError('normalization')))
    data = {'policy_kwargs': {'net_arch': {'pi': [128, 128], 'vf': [128, 128]}},
            'use_sde': False, 'policy_variant': export.VARIANTS[0],
            'policy_class': {'__module__': 'pvpbot2.layernorm_policy', ':serialized:': 'not loaded'},
            'observation_space': {'_shape': [7922], 'dtype': 'float32'},
            'action_space': {'nvec': '[9 3 4]', 'start': '[0 0 0]'}}
    info = {'policy_class': 'pvpbot2.layernorm_policy.FirstLayerNormMaskablePolicy',
            'policy_variant': export.VARIANTS[0], 'stage': 'D_pvp', 'policy_version': 23,
            'code_sha256': {'pvpbot2/layernorm_policy.py': export.POLICY_SOURCE_SHA256},
            'fixed_normalization': normalization, 'run_id': 'fixture'}
    metadata = {'schema_version': 1, 'algorithm': 'pvpbot2.boundary_ppo.BoundaryMaskablePPO',
                'normalization': {'kind': 'fixed', 'config': normalization}, 'manifest': info}
    def save():
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('data', json.dumps(data))
            archive.writestr('policy.pth', b'CPU weights would be decoded only after validation')
            for name in ('pytorch_variables.pth', 'policy.optimizer.pth', 'system_info.txt'):
                archive.writestr(name, b'NOT DESERIALIZED')
            archive.writestr('_stable_baselines3_version', b'2.7.1')
        (tmp_path/'model.zip').write_bytes(buffer.getvalue())
        for name in ('rng.pkl', 'extra_state.pkl'):
            (tmp_path/name).write_bytes(b'NOT DESERIALIZED')
        metadata['files'] = {name: export.bytes_sha((tmp_path/name).read_bytes())
                             for name in ('model.zip', 'rng.pkl', 'extra_state.pkl')}
        raw = json.dumps(metadata).encode()
        (tmp_path/'manifest.json').write_bytes(raw)
        return export.bytes_sha(raw)
    return tmp_path, data, info, metadata, save


def test_validation_reads_only_json_and_returns_policy_bytes(source):
    path, _, _, _, save = source
    payload, normalization, provenance = export.read_trusted_source(path, expected_source_manifest_sha256=save())
    assert payload.startswith(b'CPU weights') and provenance['policy_version'] == 23


@pytest.mark.parametrize('change', ['source_hash', 'architecture', 'actions', 'variant', 'corrupt_file'])
def test_unknown_export_sources_rejected_before_tensor_loading(source, change):
    path, data, info, metadata, save = source
    if change == 'source_hash': info['code_sha256']['pvpbot2/layernorm_policy.py'] = '0'*64
    if change == 'architecture': data['policy_kwargs']['net_arch']['pi'] = [256, 128]
    if change == 'actions': data['action_space']['nvec'] = '[9 3 5]'
    if change == 'variant': data['policy_variant'] = 'future_unknown_variant'
    sha = save()
    if change == 'corrupt_file': (path/'rng.pkl').write_bytes(b'changed')
    with pytest.raises(ValueError): export.read_trusted_source(path, expected_source_manifest_sha256=sha)


def test_untrusted_hash_and_existing_output_refuse_before_loading(source, monkeypatch):
    path, _, _, _, save = source
    save()
    with pytest.raises(ValueError): export.read_trusted_source(path, expected_source_manifest_sha256='0'*64)
    monkeypatch.setattr(export, 'read_trusted_source', lambda *a, **k: pytest.fail('must not read'))
    with pytest.raises(FileExistsError):
        export.export_checkpoint(path, path, expected_source_manifest_sha256='0'*64)
