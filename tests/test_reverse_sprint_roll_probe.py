"""Reverse probe must retain its requested heading until Roll confirmation."""
import subprocess
import sys

import pytest

from pvpbot2.sprint_roll_probe import ReverseSprintRollProbe
from tests.test_sprint_roll_probe import advance, edge, row


def armed_probe():
    probe = ReverseSprintRollProbe(row(0), now=.005)
    hold = advance(probe, row(1))
    edge(probe, hold[0], 'press', .051)
    sequence = 1
    while True:
        sequence += 1
        action = advance(probe, row(sequence, probe.RUN, held=('w','space')))
        if action[3] == 1:
            assert action[1:] == (3,0,1)
            return probe, sequence


def test_reverse_heading_survives_pending_and_confirms_actual_backward_roll():
    probe, seq = armed_probe()
    pending = advance(probe, row(seq+1, 10020011, held=('s',)))
    assert pending[1:] == (3,0,0)
    settle = advance(probe, row(seq+2, 27111, phase=.032, held=('s',)))
    assert settle[1:] == (0,0,0)
    result = probe.summary()
    assert result['required_roll_action'] == [3,0,1]
    assert result['trials'][0]['actual_roll_animation_id'] == 27111
    assert result['optimizer_steps'] == 0


def test_unexpected_body_animation_after_reverse_request_fails():
    probe, seq = armed_probe()
    with pytest.raises(RuntimeError, match='not_observed'):
        advance(probe, row(seq+1, 123456, held=('s',)))


@pytest.mark.parametrize('script,args', [
    ('scripts/run_p0_pair.py',['--name','should_not_start','--reverse-roll']),
    ('scripts/p0_worker.py',['release','--reverse-roll','--output','runs/should_not_start_reverse_probe']),
])
def test_reverse_cli_rejects_wrong_mode_before_node_access(script,args):
    p = subprocess.run([sys.executable,script,*args],capture_output=True,text=True)
    assert p.returncode != 0
    assert '--reverse-roll requires' in p.stderr
