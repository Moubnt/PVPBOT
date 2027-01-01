"""Finite physical probe flow in a fake sampler; production gate is real."""
import ast
from pathlib import Path
from types import SimpleNamespace
import math

import pytest

from pvpbot2.action_window_gate import _clock
from pvpbot2.frame_data import FrameData
from tests.test_probe_sprint_transition import row

PATH=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/probe_tactics.py'


def harness(rows,monkeypatch):
    monkeypatch.setattr('pvpbot2.trajectory.micro_hp_events',lambda *a,**kw:([],(False,False),None,()))
    selected={'sprint_probe_joint_probabilities','sprint_probe_snapshot','crouch_sprint_attack_gate_probe'}
    nodes=[n for n in ast.parse(PATH.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name in selected]
    backend=SimpleNamespace(local=SimpleNamespace(row=row(0,10000000,0,())),frames=FrameData.load(),_distance=lambda r:3.)
    case=dict(requests=[],observations=[]);source=iter(rows)
    def request(t,d,s,role,**kw):
        r=backend.local.row
        if 'required_source_sequence' in kw:assert kw['required_source_sequence']==r['sequence']
        case['requests'].append(dict(action=[d,s,t],source=r['sequence'],role=role))
    def wait_for(predicate,**kw):
        for r in source:
            backend.local.row=r
            if predicate(r):return r
        raise RuntimeError('probe_timeout:'+kw['reason'])
    ns=dict(backend=backend,case=case,request=request,wait_for=wait_for,math=math,_clock=_clock,run_id='test')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(PATH),'exec'),ns)
    return ns,case


def test_negative_never_sends_attack_and_restores_standing(monkeypatch):
    ns,c=harness([row(1,10390000,.016,()),row(2,10320111,.3,('s','space')),
                  row(3,10000000,0,('space',))],monkeypatch)
    ns['crouch_sprint_attack_gate_probe']('crouch_sprint_negative_S_gate_probe')
    p=c['crouch_sprint_probe'];assert p['status'].startswith('actual_crouch_S_Space')
    assert [r['action'][2] for r in c['requests']]==[13,0,13]
    assert p['actual_stance_source']['source']['own']['animation_internal_id']==10320111


def test_positive_is_explicit_diagnostic_W100_and_keeps_actual_Attack_samples(monkeypatch):
    rows=[row(1,10390000,.016,())]
    rows += [row(i,10320111,.1+i*.05,('w','space')) for i in (2,3,4)]
    rows += [row(i,27032210,(i-5)*.05,('w','space')) for i in range(5,19)]
    ns,c=harness(rows,monkeypatch);ns['crouch_sprint_attack_gate_probe']('crouch_sprint_W_heavy_probe')
    p=c['crouch_sprint_probe'];assert p['positive_attack_bypasses_production_gate']
    assert p['actual_stance_source']['gate']['attackblocked']
    assert p['actual_stance_source']['actual_held_age_s']==pytest.approx(.1)
    assert p['Attack_window_observations'] and p['status'].startswith('diagnostic_crouch_W100')
    assert c['requests'][-1]['action']==[1,0,3] and c['requests'][-1]['source']==4


def test_ordinary_standing_RUN_is_not_a_substitute_for_missing_crouch_source(monkeypatch):
    ns,c=harness([row(1,10390000,.016,()),row(2,10020210,.5,('w','space'))],monkeypatch)
    ns['crouch_sprint_attack_gate_probe']('crouch_sprint_W_heavy_probe')
    assert c['crouch_sprint_probe']['status']=='not_reproduced_no_standing_RUN_substitution'
    assert all(r['action'][2]!=3 for r in c['requests'])


def test_unknown_source_does_not_trigger_diagnostic_Heavy(monkeypatch):
    rows=[row(1,10390000,.016,()),row(2,10320111,.4,('w','space'))]
    rows[1]['slots'][0]['animation_clock_observed']=False
    ns,c=harness(rows,monkeypatch)
    with pytest.raises(RuntimeError,match='source_unavailable'):
        ns['crouch_sprint_attack_gate_probe']('crouch_sprint_W_heavy_probe')
    assert all(r['action'][2]!=3 for r in c['requests'])
