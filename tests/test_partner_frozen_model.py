"""Coordinator startup composition with fake transport/threads only."""
import json
from types import SimpleNamespace

import pytest

from pvpbot2 import partner as module
from pvpbot2 import frozen_model_assets as assets
from pvpbot2 import reactive_assets


@pytest.fixture
def harness(tmp_path, monkeypatch):
    partner = module.Partner.__new__(module.Partner)
    partner.root, partner.host, partner.config = tmp_path, 'fake-peer', object()
    partner.run_id, partner.folder = 'fixture', 'runs/fixture/partner'
    partner.process = partner.renewer = partner.thread = None
    calls = []

    def rpc(host, config, method, args, *, timeout_s):
        assert host == partner.host and config is partner.config
        calls.append(('rpc', method, args, timeout_s))
        return {'process_id': 'fake-managed-process'}

    class Started:
        def __init__(self, *args, **kwargs):
            self.started = False
        def start(self):
            self.started = True

    monkeypatch.setattr(module, 'rpc', rpc)
    monkeypatch.setattr(module, 'push_file', lambda root, host, config, path:
                        calls.append(('push', path.relative_to(root).as_posix())))
    monkeypatch.setattr(module, 'RemoteProcessLeaseRenewer', Started)
    # Fake object replaces the module's threading reference; no global patch.
    monkeypatch.setattr(module, 'threading', SimpleNamespace(Thread=Started))
    return partner, calls


def test_default_start_keeps_original_paths_and_no_model_checks(harness, monkeypatch):
    partner, calls = harness
    monkeypatch.setattr(assets, 'preflight_bundle', lambda *a: pytest.fail('optional path used'))
    partner.start(capture=False, max_seconds=90)
    assert [c[1] for c in calls if c[0] == 'push'] == list(assets.WORKER_PATHS)
    start = calls[-1]
    assert start[0:2] == ('rpc', 'start_process')
    assert start[2]['args'] == ['--run-id', 'fixture', '--node-id', 'partner',
        '--output', 'runs/fixture/partner', '--max-seconds', '90', '--hp-micro-source', 'thread']
    assert start[2]['control_lease_ttl_s'] == 5
    assert partner.renewer.started and partner.thread.started


@pytest.mark.parametrize('explicit,environment,expected', [
    (None, 'process', 'process'), ('thread', 'process', 'thread'), ('process', 'thread', 'process')])
def test_hp_source_forwarded_with_child_asset_before_start(harness, monkeypatch, explicit, environment, expected):
    partner, calls = harness
    monkeypatch.setenv('PVPBOT2_PARTNER_HP_MICRO_SOURCE', environment)
    partner.start(capture=False, hp_micro_source=explicit)
    args = calls[-1][2]['args']
    assert args[args.index('--hp-micro-source') + 1] == expected
    assert ('push', 'scripts/hp_micro_worker.py') in calls[:-1]
    assert 'scripts/hp_micro_worker.py' in assets.WORKER_PATHS


@pytest.mark.parametrize('source', ['', 'invalid', False])
def test_invalid_hp_source_has_no_deploy_or_controller_effects(harness, source):
    partner, calls = harness
    with pytest.raises(ValueError, match='HP micro source'):
        partner.start(hp_micro_source=source)
    assert calls == [] and partner.process is None


def test_reactive_start_pushes_worker_and_bounded_writer_before_start(harness, monkeypatch):
    partner, calls = harness
    def sync(*args):
        calls.append(('reactive_sync',))
        return {'complete': True}
    monkeypatch.setattr(reactive_assets, 'sync_reactive_assets', sync)
    partner.start(capture=False, reactive_opponents=True)
    pushed = [c[1] for c in calls if c[0] == 'push']
    assert 'scripts/game_worker.py' in pushed
    assert 'pvpbot2/async_line_writer.py' in pushed
    assert calls[-2][0] == 'reactive_sync'
    assert calls[-1][0:2] == ('rpc', 'start_process')


def test_model_sync_is_once_before_start_and_uses_exact_four_flags(harness, monkeypatch):
    partner, calls = harness
    bundle = dict(manifest_path='runs/actor/manifest.json', manifest_sha256='a'*64,
                  equipment_path='runs/actor/equipment.json', equipment_sha256='b'*64,
                  configuration_id='fixed-f27', deterministic=False)
    canonical = dict(bundle)
    evidence = {'complete': True, 'files': [{'path': 'actor.npz', 'verified': True}]}
    def preflight(root, value):
        assert root == partner.root and value == bundle
        calls.append(('preflight',)); return canonical
    def sync(root, host, config, value):
        assert value is canonical
        calls.append(('frozen_sync',)); return evidence
    monkeypatch.setattr(assets, 'preflight_bundle', preflight)
    monkeypatch.setattr(assets, 'sync_frozen_model_assets', sync)
    monkeypatch.setattr(reactive_assets, 'sync_reactive_assets', lambda *a: pytest.fail('duplicate sync'))
    partner.start(max_seconds=180, reactive_opponents=True, frozen_model_bundle=bundle)
    assert [c[0] for c in calls] == ['preflight', 'frozen_sync', 'rpc']
    args = calls[-1][2]['args']
    assert args[-8:] == assets.worker_flags(bundle)
    assert '--capture' in args and '--enable-reactive-opponents' in args
    assert json.loads((partner.root/'runs/fixture/frozen_model_asset_sync.json').read_text()) == evidence


def test_invalid_model_never_pushes_or_starts(harness, monkeypatch):
    partner, calls = harness
    def reject(*args):
        raise ValueError('invalid trusted SHA')
    monkeypatch.setattr(assets, 'preflight_bundle', reject)
    with pytest.raises(ValueError, match='trusted SHA'):
        partner.start(frozen_model_bundle={})
    assert not calls and partner.process is None


def test_partial_model_sync_evidence_survives_without_start(harness, monkeypatch):
    partner, calls = harness
    evidence = {'complete': False, 'files': [{'path': 'partial.py'}]}
    monkeypatch.setattr(assets, 'preflight_bundle', lambda root, bundle: bundle)
    def failed(*args):
        raise assets.FrozenModelAssetError('final readback failed', evidence)
    monkeypatch.setattr(assets, 'sync_frozen_model_assets', failed)
    with pytest.raises(assets.FrozenModelAssetError, match='readback'):
        partner.start(frozen_model_bundle={})
    assert not calls and partner.process is None
    assert json.loads((partner.root/'runs/fixture/frozen_model_asset_sync.json').read_text()) == evidence
