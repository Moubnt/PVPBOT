"""Bounded backward Jump/Heavy probes use actual variants and current TAE windows."""
import ast
from types import SimpleNamespace

import pytest

from pvpbot2.action_window_gate import _clock, _result
from tests.test_probe_running_paths import PATH, row
from tests.test_probe_skill_recovery import frames


def harness(frames,rows):
    backend=SimpleNamespace(local=SimpleNamespace(row=row(0,10000000,0,())),frames=frames)
    case=dict(requests=[],observations=[]);iterator=iter(rows)
    def request(tactic,direction,sprint,role,required_source_sequence):
        assert required_source_sequence==backend.local.row['sequence']
        case['requests'].append(dict(action=[direction,sprint,tactic],role=role,source_sequence=required_source_sequence))
    def wait_for(predicate,**kwargs):
        for r in iterator:
            backend.local.row=r;case['observations'].append(r)
            if predicate(r):return r
        raise RuntimeError('probe_timeout:'+kwargs['reason'])
    tree=ast.parse(PATH.read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='observed_backward_jump_heavy')
    ns=dict(case=case,backend=backend,request=request,wait_for=wait_for,_clock=_clock,_result=_result,
        new_attack=lambda r:bool(frames.describe(r['slots'][0]['animation_internal_id'])['attack_windows']))
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(PATH),'exec'),ns)
    return ns['observed_backward_jump_heavy'],case


def short_rows():
    return [row(1,10202000,.05,()),row(2,10202000,.1,()),
        row(3,10202000,.166666,()),row(4,10202011,.200666,('s','a')),
        row(5,27033230,.01,('s','a'))]


def long_rows():
    return [row(1,10020111,.033,('s','a','space')),row(2,10202021,.0167,('s','a','space')),
        row(3,10202021,.0667,('s','space')),row(4,10202021,.1667,('s','space')),
        row(5,10202021,.2167,('s','space')),row(6,27033240,.01,('s','space'))]


def test_actual017_Jump00_source_submits_SA_and_Heavy_in_same_request(frames):
    probe,case=harness(frames,short_rows());probe('backward_jump_heavy')
    assert [(r['action'],r['source_sequence']) for r in case['requests']]==[
        ([0,0,12],0),([6,0,3],3),([0,0,0],5)]
    proof=case['backward_jump_probe']
    assert proof['heavy_source']['clock']['animation_id']==10202000
    assert proof['heavy_source']['right_attack_gate']['reason']=='cancel_window_within_request_lead'
    assert proof['simultaneous_SA_Heavy_replays_017'] is True
    assert proof['status']=='observed_expected_heavy'
    assert 'Backward' in frames.describe(10202011)['name']


def test_actual_SA_space_walk_then_long_backward21_and_S_heavy(frames):
    probe,case=harness(frames,long_rows());probe('backward_long_jump_heavy')
    assert [(r['action'],r['source_sequence']) for r in case['requests']]==[
        ([6,1,0],0),([6,0,12],1),([3,0,0],2),([3,0,3],5),([0,0,0],6)]
    proof=case['backward_jump_probe']
    assert proof['expected_heavy_id']==27033240
    assert proof['actual_SA_Hold_source']['held']==['s','a','space']
    assert proof['heavy_source']['clock']['animation_id']==10202021
    assert 'Backward' in frames.describe(10202021)['name']


@pytest.mark.parametrize('defect,reason',[
    ('different_variant','wrong_actual_variant'),('lost_direction','actual_direction_or_sprint_lost'),
    ('lost_sprint','actual_direction_or_sprint_lost'),('clock_unknown','source_unavailable'),
    ('control_disabled','source_unavailable'),('gap','discontinuity')])
def test_no_heavy_from_wrong_or_unreliable_source(frames,defect,reason):
    rows=long_rows()
    if defect=='different_variant':rows[1]['slots'][0]['animation_internal_id']=10202030
    elif defect=='lost_direction':rows[3]['input']['held']=['w','space']
    elif defect=='lost_sprint':rows[3]['input']['held']=['s']
    elif defect=='clock_unknown':rows[3]['slots'][0]['animation_clock_observed']=False
    elif defect=='control_disabled':rows[3]['input']['enabled']=False
    elif defect=='gap':rows[3]['sequence']=6
    probe,case=harness(frames,rows)
    with pytest.raises(RuntimeError,match=reason):probe('backward_long_jump_heavy')
    assert not any(r['action'][2]==3 for r in case['requests'])


def test_existing_reader_unknown_after_heavy_preserves_submitted_evidence(frames):
    rows=short_rows();rows[-1]['slots'][0]['animation_clock_observed']=False
    probe,case=harness(frames,rows)
    with pytest.raises(RuntimeError,match='source_unavailable'):probe('backward_jump_heavy')
    assert case['requests'][-1]['action']==[6,0,3]
    assert case['backward_jump_probe']['status']=='heavy_submitted_awaiting_raw_pair'
