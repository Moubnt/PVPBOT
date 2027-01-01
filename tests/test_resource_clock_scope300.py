import json,hashlib
from copy import deepcopy
from pathlib import Path
import pytest
from pvpbot2.frame_data import FrameData
from pvpbot2.resource_clock_scope import review,EVIDENCE,SHA256
ROOT=Path(__file__).resolve().parents[1]
RAW=(ROOT/EVIDENCE).read_bytes();RECORDS=json.loads(RAW)['records']

@pytest.fixture(scope='module')
def frames():return FrameData.load()

@pytest.mark.parametrize('record',RECORDS)
def test_actual_bounded_hiatus_never_invents_phase(record,frames):
    assert hashlib.sha256(RAW).hexdigest()==SHA256
    result=review(record,record['after'],frames.describe)
    assert result['accepted'] and not result['phase_reconstructed'] and not result['death_completed']
    assert all(r['slot']['animation_internal_id'] is None for r in record['missing'])

@pytest.mark.parametrize('mutation',['HP_gap','death','identity','phase','public','stale','duration','control_gap'])
@pytest.mark.parametrize('index',[0,1])
def test_missing_evidence_or_changed_case_still_rejects(index,mutation,frames):
    r=deepcopy(RECORDS[index]);middle=r['missing'][0];after=r['after']
    if mutation=='HP_gap':middle['hp_micro_complete']=False
    if mutation=='death':middle['slot']['hp']=0
    if mutation=='identity':middle['slot']['local_id']=123
    if mutation=='phase':after['slot']['animation_elapsed_seconds']+=.2
    if mutation=='public':middle['slot']['animation_b']=999999
    if mutation=='stale':middle['slot']['sample_ended']-=1
    if mutation=='duration':after['slot']['animation_duration_seconds']+=.1
    if mutation=='control_gap':middle['external_gap']=True
    assert not review(r,after,frames.describe)['accepted']
