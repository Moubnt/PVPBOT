"""Extract only mechanical case definitions; never execute the probe's live entry."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from pvpbot2.action_window_gate import _clock


PATH=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/probe_tactics.py'


def row(sequence, identity, phase, held=()):
    at=100.+sequence*.05
    return dict(sequence=sequence,read_ended=at,input=dict(held=list(held),enabled=True,pending={}),slots=[dict(
        valid=True,animation_clock_observed=True,animation_internal_id=identity,
        animation_elapsed_seconds=phase,animation_duration_seconds=2.,animation_speed=1.,sample_ended=at)])


def harness(rows):
    tree=ast.parse(PATH.read_text(encoding='utf-8'))
    names={'reset_guard_early300_sprint_light','reset_guard_sa_body20111_light',
           'reset_guard_sa_body20111_layer19001_light','reset_guard_d_space_light','reset_guard_chain'}
    only=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    backend=SimpleNamespace(local=SimpleNamespace(row=row(-1,10000000,0)))
    case={'requests':[]}; queue=iter(rows)
    def request(tactic,direction,sprint,role,**kwargs):
        source=backend.local.row
        if 'required_source_sequence' in kwargs:
            assert kwargs['required_source_sequence']==source['sequence']
        case['requests'].append(dict(at=source['read_ended']+.002,role=role,
            action=[direction,sprint,tactic],source_clock={k:source['slots'][0][k] for k in
                ('animation_internal_id','animation_elapsed_seconds')}))
    def wait_for(predicate,**kwargs):
        case.setdefault('wait_calls',[]).append(kwargs)
        for source in queue:
            backend.local.row=source
            if predicate(source):return source
        raise RuntimeError('probe_timeout:'+kwargs['reason'])
    def tick():
        backend.local.row=next(queue)
        return backend.local.row
    clock_id=lambda r:r['slots'][0]['animation_internal_id']
    namespace=dict(case=case,backend=backend,request=request,wait_for=wait_for,_clock=_clock,
        clock_id=clock_id,guard=lambda r:clock_id(r)==10019000,new_attack=lambda r:clock_id(r)==27032000,
        tick=tick,emit=lambda kind,**kwargs:case.setdefault('events',[]).append(dict(event=kind,**kwargs)))
    exec(compile(only,str(PATH),'exec'),namespace)
    return namespace,case


def test_early300_uses_real_phase_W_hold_and_waits_for_actual_guard_and_Space():
    sources=[row(i,27032000,i*.05) for i in range(7)]
    sources += [row(7,10019000,0,('guard',)),row(8,10019000,.05,('guard','w','space')),
                row(9,27032000,0,('w','space'))]
    namespace,case=harness(sources)
    namespace['reset_guard_chain']('guard_reset_early300_sprint_light')
    assert [r['action'] for r in case['requests']]==[[0,2,2],[1,1,10],[1,0,2]]
    proof=case['early_guard_probe']
    assert proof['actual_guard_request_source_clock']['animation_elapsed_seconds']==pytest.approx(.3)
    assert proof['guard_observed_sequence']==8 and case['reset_to_first_r1']
    assert proof['guard_observed_to_light_request_s']==pytest.approx(.002)
    assert proof['light_request_to_observed_s']==pytest.approx(.048)
    assert proof['production_cancel_rule_changed'] is False and proof['not_PPO_or_BC_data']


def test_early300_does_not_start_hold_after_interrupted_source():
    namespace,case=harness([row(0,27032000,0),row(1,5001,.05)])
    with pytest.raises(RuntimeError,match='exited_before_hold'):
        namespace['reset_guard_chain']('guard_reset_early300_sprint_light')
    assert len(case['requests'])==1


def test_key_intent_without_physical_space_cannot_trigger_reset_light():
    sources=[row(i,27032000,i*.05) for i in range(7)]+[row(7,10019000,0,('guard','w'))]
    namespace,case=harness(sources)
    with pytest.raises(RuntimeError,match='actual_guard_with_W_Space'):
        namespace['reset_guard_chain']('guard_reset_early300_sprint_light')
    assert [r['action'][2] for r in case['requests']]==[2,10]


def body20111_harness(target_body=10020111, *, guard_phase=.033, held=('guard','space'),guard_id=10019001):
    from pvpbot2.action_window_gate import _result
    sources=[row(i,27032000,i*.05) for i in range(15)]
    sources.append(row(15,27032000,.75,('s','a','guard','space')))
    target=row(16,target_body,.033,held)
    target['slots'][0]['animation_clock_companion']=dict(animation_id=guard_id,
        elapsed_seconds=guard_phase,duration_seconds=.5333333)
    sources += [target,row(17,27032000,0,('space',))]
    namespace,case=harness(sources)
    namespace['_result']=_result
    def describe(identity):
        name,start,end=('Block',22/30,2.2) if identity==27032000 else ('RightAttack',0.,.5333333)
        return dict(animation_known=True,cancels_known=True,cancels=[dict(kind=name,
            regular=dict(start_seconds=start,end_seconds=end,start_tae=int(start*30),end_tae=int(end*30)))])
    namespace['backend'].frames=SimpleNamespace(describe=describe)
    return namespace,case


def test_exact_body20111_case_requires_observed_companion_and_records_real_source():
    namespace,case=body20111_harness()
    namespace['reset_guard_chain']('guard_reset_sa_body20111_light')
    assert [r['action'] for r in case['requests']]==[[0,2,2],[6,1,10],[0,0,0],[0,0,2]]
    proof=case['body20111_probe']
    assert proof['status']=='observed_Light1'
    assert proof['exact_source']['body_clock']['animation_id']==10020111
    assert proof['exact_source']['guard_clock']['animation_id']==10019001
    assert proof['exact_source']['right_attack_gate']['allowed']
    assert proof['exact_source']['held']==['guard','space']
    assert proof['source_to_light_request_s']==pytest.approx(.002)


@pytest.mark.parametrize('body',[10019000,10020110,10020210,12345678])
def test_exact_case_does_not_substitute_direct_guard_walking_running_or_unknown_body(body):
    namespace,case=body20111_harness(body)
    namespace['reset_guard_chain']('guard_reset_sa_body20111_light')
    assert case['body20111_probe']['status']=='not_reproduced'
    assert len(case['requests'])==3
    assert not case.get('reset_to_first_r1')


@pytest.mark.parametrize('kwargs',[dict(guard_phase=None),dict(held=('guard',)),dict(held=('guard','space','s'))])
def test_exact_case_rejects_unknown_guard_phase_or_wrong_physical_keys(kwargs):
    namespace,case=body20111_harness(**kwargs)
    namespace['reset_guard_chain']('guard_reset_sa_body20111_light')
    assert case['body20111_probe']['status']=='not_reproduced'
    assert len(case['requests'])==3


def test_exact_request_cannot_silently_switch_to_a_newer_source():
    tree=ast.parse(PATH.read_text(encoding='utf-8'))
    only=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='request'],type_ignores=[])
    backend=SimpleNamespace(local=SimpleNamespace(row=row(16,10020111,.033)))
    namespace=dict(backend=backend,time=SimpleNamespace(perf_counter=lambda:101.))
    exec(compile(only,str(PATH),'exec'),namespace)
    with pytest.raises(RuntimeError,match='source_expired'):
        namespace['request'](2,0,0,'exact',required_source_sequence=16)
    with pytest.raises(RuntimeError,match='source_changed'):
        namespace['request'](2,0,0,'exact',required_source_sequence=15)


def test_SA19001_variant_keeps_SA_until_same_action_releases_it_and_requests_Light():
    namespace,case=body20111_harness(held=('s','a','guard','space'))
    namespace['reset_guard_chain']('guard_reset_sa_body20111_layer19001_light')
    assert [r['action'] for r in case['requests']]==[[0,2,2],[6,1,10],[0,0,2]]
    proof=case['body20111_SA_layer19001_probe']
    assert proof['status']=='observed_Light1' and proof['result_animation_id']==27032000
    assert proof['exact_source']['body_clock']['animation_id']==10020111
    assert proof['exact_source']['guard_clock']['animation_id']==10019001
    assert proof['exact_source']['held']==['a','guard','s','space']
    assert proof['differs_from_011_no_WASD_source']
    assert next(w for w in case['wait_calls'] if w['reason']=='SA19001_exact_guard_source')['timeout']==1.


@pytest.mark.parametrize('kwargs',[
    dict(target_body=10020210,held=('s','a','guard','space')),
    dict(target_body=10019000,held=('s','a','guard','space')),
    dict(target_body=12345678,held=('s','a','guard','space')),
    dict(guard_id=10019000,held=('s','a','guard','space')),
    dict(guard_phase=None,held=('s','a','guard','space')),
    dict(held=('guard','space')),dict(held=('s','a','guard')),
])
def test_SA19001_variant_never_substitutes_other_body_guard_or_input_source(kwargs):
    namespace,case=body20111_harness(**kwargs)
    namespace['reset_guard_chain']('guard_reset_sa_body20111_layer19001_light')
    assert case['body20111_SA_layer19001_probe']['status']=='not_reproduced'
    assert [r['action'][2] for r in case['requests']]==[2,10]


def test_D_Guard_probe_requires_actual_D_Space_and_retains_direction_for_Light():
    namespace,case=body20111_harness(target_body=10020113,guard_id=10019000,held=('d','guard','space'))
    namespace['reset_guard_chain']('guard_reset_d_space_light')
    assert [r['action'] for r in case['requests']]==[[0,2,2],[4,1,10],[4,0,2]]
    p=case['D_Space_Guard_probe']
    assert p['status']=='observed_Light1' and p['exact_source']['body_clock']['animation_id']==10020113
    assert p['exact_source']['held']==['d','guard','space']
    assert p['production_gate_bypassed_only_for_mechanical_diagnostic']


@pytest.mark.parametrize('kwargs',[dict(target_body=10020210),dict(held=('d','guard')),dict(guard_phase=None),dict(guard_id=12345678)])
def test_D_Guard_probe_no_substitution_for_RUN_missing_Space_or_unknown_layer(kwargs):
    data=dict(target_body=10020113,guard_id=10019000,held=('d','guard','space'));data.update(kwargs)
    namespace,case=body20111_harness(**data)
    namespace['reset_guard_chain']('guard_reset_d_space_light')
    assert case['D_Space_Guard_probe']['status']=='not_reproduced'
    assert [r['action'][2] for r in case['requests']]==[2,10]
