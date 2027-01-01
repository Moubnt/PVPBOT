"""Safety boundaries for the live-proven precombat partner separation helper."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/spacing163/recover_corner265_peer.py'
spec = importlib.util.spec_from_file_location('corner265_helper', PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.mark.parametrize('fault', [None, 'damage', 'identity', 'user_stop'])
def test_only_unchanged_pair_can_complete_and_all_paths_close(tmp_path, monkeypatch, fault):
    output = tmp_path/'runs/recovery'
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    monkeypatch.setattr(m.sys, 'argv', ['helper', '--output', str(output)])
    calls = []

    class Backend:
        def __init__(self, *args, **kwargs):
            self.moving = False
            self.distance = 1.
            self.partner = SimpleNamespace(command=self.command, reached=lambda *a: True)
            self.local = SimpleNamespace(runtime=SimpleNamespace(snapshot=lambda: {'enabled': False, 'held': [], 'pending': {}}))

        def command(self, kind, args=None, **kwargs):
            calls.append((kind,args))
            self.moving = kind == 'opponent'
            return 1

        def start(self):
            calls.append(('start',None))

        def _prepare(self, *, position):
            if position:
                self.distance = 3.5

        def _tick(self, **kwargs):
            if self.moving and fault == 'user_stop':
                raise RuntimeError('user_stop')
            if self.moving:
                self.distance = 4.
            return {'read_ended': 1., 'slots': [
                {'hp': 99 if self.moving and fault=='damage' else 100, 'local_id': 1,
                 'position_x': 0., 'position_z': 0., 'valid': True},
                {'hp': 100, 'local_id': 3 if self.moving and fault=='identity' else 2,
                 'position_x': self.distance, 'position_z': 0., 'valid': True}]}

        def _distance(self, row):
            return row['slots'][1]['position_x']

        def _wait(self, condition, timeout):
            assert condition()

        def close(self):
            calls.append(('close',None))

    monkeypatch.setattr(m, 'LiveBackend', Backend)
    assert m.main() == (0 if fault is None else 1)
    assert calls[-1][0] == 'close'
    result = json.loads((output/'summary.json').read_text())
    assert result['PPO_updates'] == result['attack_requests'] == result['roll_requests'] == 0
    config = next(args['frozen_config'] for kind,args in calls if kind=='opponent')
    assert config['light_probability'] == config['roll_probability'] == config['run_probability'] == 0
    assert config['initial_tactic_delay_s'][0] > 5
    if fault is None:
        assert result['status'] == 'completed' and result['before']['hp'] == result['after']['hp']
    else:
        assert result['status'] == 'failed_or_interrupted'
        assert 'after' not in result


def test_existing_user_stop_prevents_device_start(tmp_path,monkeypatch):
    (tmp_path/'runs').mkdir()
    (tmp_path/'runs/STOP').touch()
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    monkeypatch.setattr(m.sys, 'argv', ['helper', '--output', str(tmp_path/'runs/new')])
    monkeypatch.setattr(m, 'LiveBackend', lambda *a,**k: pytest.fail('must not acquire devices'))
    with pytest.raises(RuntimeError, match='user_stop_before'):
        m.main()
