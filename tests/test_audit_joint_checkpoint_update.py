"""Row-specific direction audit must not attribute other head rows to movement."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PATH=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/audit_joint_checkpoint_update.py'
spec=importlib.util.spec_from_file_location('joint_update_audit',PATH)
tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)


def model():
    head=torch.nn.Linear(3,16)
    with torch.no_grad():head.weight.zero_();head.bias.zero_()
    state={p:{'step':torch.tensor(10.),'exp_avg':torch.zeros_like(p),'exp_avg_sq':torch.zeros_like(p)} for p in head.parameters()}
    return SimpleNamespace(policy=SimpleNamespace(action_net=head,optimizer=SimpleNamespace(state=state)))


def test_tactic_only_row_changes_never_claim_direction_learning():
    a,b=model(),model()
    with torch.no_grad():b.policy.action_net.weight[12,0]=1.
    b.policy.optimizer.state[b.policy.action_net.weight]['exp_avg'][12,0]=.1
    b.policy.optimizer.state[b.policy.action_net.weight]['step']+=1
    direction=tool.head_rows(a,b,0,9)
    assert not any(r['parameter']['changed'] or r['Adam_exp_avg']['changed'] for r in direction.values())
    assert direction['weight']['Adam_tensor_step_after']==11
    assert tool.head_rows(a,b,12,None)['weight']['parameter']['changed']


def test_direction_row_parameter_and_moments_are_independent_findings():
    a,b=model(),model()
    b.policy.optimizer.state[b.policy.action_net.weight]['exp_avg_sq'][8,2]=.02
    first=tool.head_rows(a,b,0,9)['weight']
    assert not first['parameter']['changed'] and first['Adam_exp_avg_sq']['changed']
    with torch.no_grad():b.policy.action_net.bias[1]=.03
    assert tool.head_rows(a,b,0,9)['bias']['parameter']['changed']


def test_absent_Adam_age_is_unknown_not_fabricated_zero():
    assert tool.adam_age({}) is None
    assert tool.tensor_change(None,None)['changed'] is False
    assert tool.tensor_change(None,torch.ones(3))['changed'] is True


@pytest.mark.parametrize('where',['source','candidate'])
def test_report_cannot_mutate_either_checkpoint(tmp_path,monkeypatch,where):
    a,b=tmp_path/'source',tmp_path/'candidate';a.mkdir();b.mkdir()
    monkeypatch.setattr(tool,'load_checkpoint',lambda *x,**k:pytest.fail('must reject before loading'))
    with pytest.raises(ValueError,match='outside both read-only checkpoints'):
        tool.main(['--source',str(a),'--candidate',str(b),'--output',str((a if where=='source' else b)/'audit.json')])
