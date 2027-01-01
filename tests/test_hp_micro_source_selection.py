from pathlib import Path
from types import SimpleNamespace
import pytest
from pvpbot2.live_io import LiveSampler
from pvpbot2.hp_micro import HPMicroSampler


def test_default_uses_existing_thread_without_starting_it(tmp_path, monkeypatch):
    monkeypatch.delenv('PVPBOT2_HP_MICRO_SOURCE', raising=False)
    sampler = LiveSampler(tmp_path)
    assert type(sampler.hp_micro) is HPMicroSampler
    assert sampler.hp_micro.thread is None


def test_explicit_source_overrides_environment(tmp_path, monkeypatch):
    monkeypatch.setenv('PVPBOT2_HP_MICRO_SOURCE', 'process')
    sampler = LiveSampler(tmp_path, hp_micro_source='thread')
    assert type(sampler.hp_micro) is HPMicroSampler


def test_process_source_keeps_period_and_gap_limits(tmp_path, monkeypatch):
    import pvpbot2.hp_micro as hp
    seen = {}
    def fake(output, **kwargs):
        seen.update(output=Path(output), **kwargs)
        return object()
    monkeypatch.setattr(hp, 'HPProcessSampler', fake)
    monkeypatch.setenv('PVPBOT2_HP_MICRO_SOURCE', 'process')
    LiveSampler(tmp_path)
    assert seen == {'output': tmp_path, 'period_s': .005, 'max_gap_s': .020}


def test_invalid_source_fails_before_any_reader_starts(tmp_path):
    with pytest.raises(ValueError, match='HP micro source'):
        LiveSampler(tmp_path, hp_micro_source='unrecognized')


def test_process_diagnostics_share_the_existing_sampler_timing_artifact(tmp_path):
    sampler = LiveSampler(tmp_path, hp_micro=False)
    child = dict(child_runtime={'process_priority_class': 'ABOVE_NORMAL'}, child_slow_cycles=[{'sequence': 7}])
    sampler.hp_micro = SimpleNamespace(timing=SimpleNamespace(snapshot=lambda: {'name': 'receiver'}),
        diagnostics_snapshot=lambda: child, thread=None, log_writer=SimpleNamespace(snapshot=lambda: {}))
    snapshot = sampler.diagnostics_snapshot()
    assert snapshot['hp_micro']['name'] == 'receiver'
    assert snapshot['hp_micro_process'] == child
