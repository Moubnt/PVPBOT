"""CLI source selection and environment restoration; no device startup."""
import hashlib
import os
from unittest.mock import patch

import pytest

from scripts.train_live import main, parser, source_manifest


KEY = "PVPBOT2_HP_MICRO_SOURCE"


@pytest.mark.parametrize("original", [None, "process", ""])
def test_default_thread_applies_only_inside_main(monkeypatch, original):
    if original is None:
        monkeypatch.delenv(KEY, raising=False)
    else:
        monkeypatch.setenv(KEY, original)
    assert parser().parse_args([]).hp_micro_source == "thread"

    def run(args, *, runtime_metadata):
        assert os.environ[KEY] == "thread"
        assert runtime_metadata["hp_micro_source"]["original"] == original
        assert runtime_metadata["hp_micro_source"]["local_only"]
        return 0

    with patch("scripts.train_live._main", side_effect=run):
        assert main([]) == 0
    assert os.environ.get(KEY) == original


@pytest.mark.parametrize("fail", [False, True])
def test_process_selection_restores_existing_environment_on_normal_and_exception_exit(monkeypatch, fail):
    monkeypatch.setenv(KEY, "thread")

    def run(args, *, runtime_metadata):
        assert args.hp_micro_source == "process"
        assert os.environ[KEY] == "process"
        if fail:
            raise RuntimeError("source_fixture_failure")
        return 0

    with patch("scripts.train_live._main", side_effect=run):
        if fail:
            with pytest.raises(RuntimeError, match="source_fixture_failure"):
                main(["--hp-micro-source", "process"])
        else:
            assert main(["--hp-micro-source", "process"]) == 0
    assert os.environ[KEY] == "thread"


def test_worker_is_already_covered_by_existing_source_snapshot_glob(tmp_path):
    script = tmp_path / "scripts" / "hp_micro_worker.py"
    script.parent.mkdir()
    script.write_bytes(b"# inert worker fixture\n")
    assert source_manifest(tmp_path)["scripts/hp_micro_worker.py"] == hashlib.sha256(script.read_bytes()).hexdigest()


@pytest.mark.parametrize('original', [None, 'thread', 'process'])
@pytest.mark.parametrize('fail', [False, True])
def test_partner_source_independent_and_restored(monkeypatch, original, fail):
    peer_key = 'PVPBOT2_PARTNER_HP_MICRO_SOURCE'
    if original is None:
        monkeypatch.delenv(peer_key, raising=False)
    else:
        monkeypatch.setenv(peer_key, original)
    assert parser().parse_args([]).partner_hp_micro_source == 'thread'
    def run(args, *, runtime_metadata):
        assert os.environ[KEY] == 'thread'
        assert os.environ[peer_key] == 'process'
        assert args.partner_hp_micro_source == 'process'
        assert runtime_metadata['partner_hp_micro_source']['requested'] == 'process'
        if fail:
            raise RuntimeError('peer_source_fixture')
        return 0
    with patch('scripts.train_live._main', side_effect=run):
        if fail:
            with pytest.raises(RuntimeError, match='peer_source_fixture'):
                main(['--partner-hp-micro-source', 'process'])
        else:
            assert main(['--partner-hp-micro-source', 'process']) == 0
    assert os.environ.get(peer_key) == original
