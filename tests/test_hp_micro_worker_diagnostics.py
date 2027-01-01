"""Pure helper checks; importing the worker never opens game memory."""
import os

from scripts.hp_micro_worker import runtime_diagnostics


def test_runtime_diagnostics_is_small_and_read_only():
    snapshot = runtime_diagnostics()
    assert snapshot['pid'] == os.getpid()
    assert isinstance(snapshot['gc_enabled'], bool)
    assert snapshot['platform'] == os.name
    if os.name == 'nt':
        assert 'priority_error' not in snapshot
        assert snapshot['process_priority_class'] != 'UNKNOWN'
        assert isinstance(snapshot['thread_priority'], int)
