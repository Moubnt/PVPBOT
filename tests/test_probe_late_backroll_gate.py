"""Only the finite mechanical regression function is executed; no device entry."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from pvpbot2.action_window_gate import _clock
from pvpbot2.frame_data import FrameData
from tests.test_probe_sprint_transition import row

PATH=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/probe_tactics.py'


def harness(rows):
    names={'sprint_probe_joint_probabilities','sprint_probe_snapshot','late_backroll_sprint_attack_gate_probe'}
    nodes=[n for n in ast.parse(PATH.read_text(encoding='utf-8')).body
           if isinstance(n,ast.FunctionDef) and n.name in names]
    backend=SimpleNamespace(local=SimpleNamespace(row=row(0,10000000,0,())),
        frames=FrameData.load(),_distance=lambda r:3.)
    case=dict(requests=[],observations=[]);source=iter(rows)
    def tick():
        backend.local.row=next(source);case['observations'].append(backend.local.row);return backend.local.row
    def wait_for(predicate,**kw):
        try:
            while True:
                r=tick()
                if predicate(r):return r
        except StopIteration:raise RuntimeError('probe_timeout:'+kw['reason'])
    def request(tactic,direction,sprint,role,**kw):
        seq=backend.local.row['sequence']
        if 'required_source_sequence' in kw:assert seq==kw['required_source_sequence']
        case['requests'].append(dict(action=[direction,sprint,tactic],role=role,source_sequence=seq))
    ns=dict(backend=backend,case=case,math=math,_clock=_clock,tick=tick,request=request,wait_for=wait_for,
        new_attack=lambda r:bool(backend.frames.describe(r['slots'][0]['animation_internal_id'])['attack_windows']))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(PATH),'exec'),ns)
    return ns,case


def sources():
    #039's actual50ms grid reaches.7167 then exits Roll at the next sample.
    #The audited condition is Move within50ms, not an already-active Move.
    return [row(1,27111,1/60,('s',))]+[row(i,27111,i*.05-1/30,('s','space')) for i in range(2,16)]+[
        row(16,27111,.8,('s','a','space')),row(17,10020110,0,('a','space')),
        row(18,10020210,0,('w','a','space'))]+[
        row(i,10020210,(i-18)*.05,('w','space')) for i in range(19,23)]+[row(23,27032210,0,('w','space'))]


def test_late_roll_emits_no_attack_until_actual_RUN_W100_and_turns_adjacently():
    ns,case=harness(sources());ns['late_backroll_sprint_attack_gate_probe']()
    p=case['late_backroll_probe']
    assert p['status']=='actual_late_backroll_closed_then_actual_RUN_Heavy_confirmed'
    assert p['blocked_source']['source']['sequence']==15
    assert p['blocked_source']['sprint_gate']['move_cancel_ready']
    assert not p['blocked_source']['sprint_gate']['move_cancel_context']['open']
    assert all(p['blocked_source']['joint_gate_probabilities'][d][s][t]==0
        for d in range(9) for s in range(3) for t in (2,3,4))
    attacks=[r for r in case['requests'] if r['action'][2] in (2,3,4)]
    assert len(attacks)==1 and attacks[0]['source_sequence']==22
    assert [r['action'][0] for r in case['requests'] if r['role']=='late_backroll_adjacent_turn']==[6,2,5,1]
    assert p['allowed_source']['joint_gate_probabilities'][1][0][3]>0


@pytest.mark.parametrize('fault',['wrong_variant','clock_unknown'])
def test_wrong_or_unknown_roll_source_never_submits_attack(fault):
    rows=sources()
    if fault=='wrong_variant':rows[0]['slots'][0]['animation_internal_id']=27110
    else:rows[5]['slots'][0]['animation_clock_observed']=False
    ns,case=harness(rows)
    with pytest.raises(RuntimeError,match='wrong_roll_variant|source_unavailable'):
        ns['late_backroll_sprint_attack_gate_probe']()
    assert not any(r['action'][2] in (2,3,4) for r in case['requests'])


@pytest.mark.parametrize('observed_roll',[27111,27110])
def test_038_walk_predecessor_waits_for_real_BackwardRoll_and_does_not_accept_other_Roll(observed_roll):
    rows=sources()
    #038 first source: reliable10020111 phase.0166666, actualS withoutSpace.
    rows[0]['slots'][0].update(animation_internal_id=10020111,
        animation_elapsed_seconds=.016666602343320847)
    rows[1]['slots'][0]['animation_internal_id']=observed_roll
    rows[1]['input']['held']=['s']
    ns,case=harness(rows)
    if observed_roll!=27111:
        with pytest.raises(RuntimeError,match='wrong_roll_variant'):
            ns['late_backroll_sprint_attack_gate_probe']()
        assert not any(r['action'][2] in (2,3,4) for r in case['requests'])
        return
    ns['late_backroll_sprint_attack_gate_probe']()
    proof=case['late_backroll_probe']
    assert proof['roll_first_observed']['sequence']==2
    assert proof['roll_first_observed']['own']['animation_internal_id']==27111
    assert proof['status']=='actual_late_backroll_closed_then_actual_RUN_Heavy_confirmed'
    assert [r['source_sequence'] for r in case['requests'] if r['action'][2] in (2,3,4)]==[22]
