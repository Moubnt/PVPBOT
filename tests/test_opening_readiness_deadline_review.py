"""Readiness wait must not authorize input after its bounded deadline."""
from unittest.mock import Mock
import pytest
from pvpbot2.opening_flame_spear import run_opening
from tests.test_opening_flame_spear import row


@pytest.mark.parametrize('initial_nonidle', [True, False])
def test_fresh_idle_arriving_after_deadline_cannot_trigger_a_tap(initial_nonidle):
    now = [1.0]
    samples = [row(0, animation=10020111)] if initial_nonidle else []
    samples.append(row(8))  # Fresh at 1.4, beyond the 1.3 deadline.
    source = iter(samples)
    tap, release = Mock(), Mock()
    def read(sequence, timeout):
        value = next(source)
        now[0] = value['read_ended']
        return value
    with pytest.raises(RuntimeError, match='timeout'):
        run_opening(read_next=read, tap=tap, release=release, check=lambda:None,
            clock=lambda:now[0], timeout_s=.3)
    tap.assert_not_called()
    release.assert_called_once()
