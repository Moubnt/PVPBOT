"""Recorded peer failure: preserve interruption, only retry a fresh run."""
import json
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runs/analysis/full_tactics_001/spacing163'))
import run_long265 as m


def fixture():
    return json.loads((ROOT/'runs/analysis/full_tactics_001/spacing163/audit270/peer_worker_diagnostics.json').read_text())


def test_actual_86ms_gap_can_restart_but_remains_invalid():
    d=fixture()
    assert d['observation_failure']['micro']['complete'] is False
    assert m.short_peer_gap(d,d['run_id'])
    assert m.peer_gap_signature({'returncode':0,'status':'sampling_interrupted','error':None},
        {'last_stop_reason':"RuntimeError('Partner observation_external_interruption')"})


@pytest.mark.parametrize('field,value',[
    ('read_end_gap_s',.251),('read_end_gap_s',float('nan')),('read_end_gap_s',.06),
    ('pair_valid',False),('bad_sequence',True),('raw_external_gap',False),
    ('observation_age_s',.101),('observation_age_s',-1),('rejected_sequence',999)])
def test_other_observation_failures_still_stop(field,value):
    d=fixture();d['observation_failure'][field]=value
    assert not m.short_peer_gap(d,d['run_id'])


def test_identity_worker_fault_and_stop_cannot_be_retried():
    d=fixture()
    assert not m.short_peer_gap(d,'different_run')
    d['worker_exit_error']='input_release_failed'
    assert not m.short_peer_gap(d,d['run_id'])
    d=fixture();d['observation_failure']['slot_quality'][1]['valid']=False
    assert not m.short_peer_gap(d,d['run_id'])
    assert not m.peer_gap_signature({'returncode':0,'status':'sampling_interrupted'},
        {'last_stop_reason':'user_stop'})
    assert not m.peer_gap_signature({'returncode':0,'status':'sampling_interrupted','error':'user_stop'},
        {'last_stop_reason':"RuntimeError('Partner observation_external_interruption')"})


def test_local_release_required_before_any_peer_probe(monkeypatch,tmp_path):
    run=tmp_path/'run';job=tmp_path/'job';evidence=tmp_path/'proof.json'
    monkeypatch.setattr(m,'assert_no_local_controller',lambda _:None)
    def reject(_):raise RuntimeError('local_inputs_not_released')
    monkeypatch.setattr(m,'assert_local_release',reject)
    with pytest.raises(RuntimeError,match='local_inputs_not_released'):
        m.verified_peer_gap(run,job,evidence)
    assert not evidence.exists()
