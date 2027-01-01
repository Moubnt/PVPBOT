"""Execute the bounded source probe offline; no import-side device effects."""
import ast
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from pvpbot2.action_window_gate import _clock
from tests.test_sprint_attack_transition import FIXTURE


PATH=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/probe_tactics.py'


def row(seq,identity,phase,held):
    r=deepcopy(FIXTURE['source_row']);at=100.+seq*.05
    r.update(sequence=seq,read_ended=at,mode='combat')
    r['slots'][0].update(animation_internal_id=identity,animation_elapsed_seconds=phase,
        animation_duration_seconds=2.,sample_ended=at)
    r['input'].update(held=list(held),enabled=True)
    return r


def harness(rows):
    selected={'sprint_probe_joint_probabilities','sprint_probe_snapshot','sprint_transition_attack_gate_probe'}
    nodes=[n for n in ast.parse(PATH.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name in selected]
    backend=SimpleNamespace(local=SimpleNamespace(row=row(0,10000000,0,())),_distance=lambda r:3.)
    case=dict(requests=[],observations=[]);sources=iter(rows)
    def request(tactic,direction,sprint,role,**kw):
        source=backend.local.row
        if 'required_source_sequence' in kw:assert kw['required_source_sequence']==source['sequence']
        case['requests'].append(dict(role=role,action=[direction,sprint,tactic],source_sequence=source['sequence']))
    def wait_for(predicate,**kw):
        for r in sources:
            backend.local.row=r;case['observations'].append(r)
            if predicate(r):return r
        raise RuntimeError('probe_timeout:'+kw['reason'])
    ns=dict(backend=backend,case=case,request=request,wait_for=wait_for,math=math,_clock=_clock,
        new_attack=lambda r:r['slots'][0]['animation_internal_id']==27032000)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(PATH),'exec'),ns)
    return ns,case


def exact_sources():
    return [row(1,10020210,.1,('w','d','space')),row(2,10022100,0,('space',)),
        row(3,10026020,.133333,('space',)),row(4,10026020,.183333,('w','space')),
        row(5,10026020,.233333,('w','space')),row(6,10026020,.283333,('w','space')),
        row(7,10020210,0,('w','space')),row(8,27032210,0,('w','space'))]


def test_exact_transition_never_issues_attack_even_W100_then_actual_RUN_opens():
    ns,case=harness(exact_sources());ns['sprint_transition_attack_gate_probe']()
    proof=case['sprint_transition_probe']
    assert proof['status']=='exact_transition_blocked_then_actual_RUN_Heavy_confirmed'
    assert [(r['action'],r['source_sequence']) for r in case['requests']]==[
        ([8,1,0],0),([0,0,0],1),([1,0,0],3),([1,0,3],7),([0,0,0],8)]
    assert proof['W_transition_sources'][-1]['sprint_gate']['w_held_100ms']
    for record in [proof['blocked_source']]+proof['W_transition_sources']:
        assert all(record['joint_gate_probabilities'][d][s][t]==0
                   for d in range(9) for s in range(3) for t in (2,3,4))
    assert proof['allowed_source']['joint_gate_probabilities'][1][0][3]>0
    assert proof['actual_running_heavy']['held']==['w','space']


def test_not_reproduced_does_not_substitute_ordinary_RUN_or_emit_Heavy():
    ns,case=harness([row(1,10020210,.1,('w','d','space')),row(2,10000000,0,('space',))])
    ns['sprint_transition_attack_gate_probe']()
    assert case['sprint_transition_probe']['status']=='not_reproduced_no_substitute_source'
    assert all(r['action'][2]==0 for r in case['requests'])


def test_unknown_clock_fails_rather_than_inferring_transition():
    rows=exact_sources();rows[2]['slots'][0]['animation_clock_observed']=False
    ns,case=harness(rows)
    with pytest.raises(RuntimeError,match='source_unavailable'):ns['sprint_transition_attack_gate_probe']()
    assert all(r['action'][2]==0 for r in case['requests'])


def test_observed034_22200_predecessor_only_new_variant_and_not_020_chain_claim():
    rows=exact_sources();rows[1]['slots'][0]['animation_internal_id']=10022200
    ns,case=harness(rows)
    ns['sprint_transition_attack_gate_probe']('sprint_transition26020_gate_probe')
    p=case['sprint_transition_probe']
    assert p['actual_preceding_source']['own']['animation_internal_id']==10022200
    assert p['blocked_source']['source']['own']['animation_internal_id']==10026020
    assert p['status']=='exact_transition_blocked_then_actual_RUN_Heavy_confirmed'
    ns,case=harness(rows[:3]);ns['sprint_transition_attack_gate_probe']()
    assert case['sprint_transition_probe']['status']=='not_reproduced_no_substitute_source'


def test_snapshot_angle_is_target_relative_and_keeps_real_position_HP():
    ns,_=harness([]);r=row(0,10000000,0,())
    r['slots'][0].update(position_x=0,position_z=0,facing_x=0,facing_z=1)
    r['slots'][1].update(position_x=1,position_z=0)
    result=ns['sprint_probe_snapshot'](r)
    assert result['facing_target_angle_deg']==pytest.approx(90.)
    assert result['own']['hp']==r['slots'][0]['hp'] and result['enemy']['position_x']==1
