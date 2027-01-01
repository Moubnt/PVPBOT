"""CLI/path protection only; core scope release already has native PPO tests."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/prepare_joint_ppo_scope.py'
spec=importlib.util.spec_from_file_location('prepare_joint_scope',PATH)
tool=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_source_and_destination_explicit_and_policy_version_cannot_be_invented():
    with pytest.raises(SystemExit):tool.parser().parse_args([])
    with pytest.raises(SystemExit):
        tool.parser().parse_args(['--source','source','--output','output','--policy-version','999'])


@pytest.mark.parametrize('kind',['same','descendant','existing'])
def test_target_guard_runs_before_loading_or_mutating_source(tmp_path,monkeypatch,kind):
    source=tmp_path/'source';source.mkdir();proof=source/'proof';proof.write_text('unchanged')
    target=source if kind=='same' else source/'child' if kind=='descendant' else tmp_path/'existing'
    if kind=='existing':target.mkdir()
    monkeypatch.setattr(tool,'load_checkpoint',lambda *a,**k:pytest.fail('checkpoint must not load'))
    with pytest.raises(ValueError,match='new independent'):
        tool.main(['--source',str(source),'--output',str(target)])
    assert proof.read_text()=='unchanged'


def test_full_output_comparison_does_not_hide_support_or_probability_changes():
    data={'joint_logp':np.array([-1.,-2.],np.float32),'joint_support':np.array([True,False])}
    tool.assert_exact(data,{k:v.copy() for k,v in data.items()})
    for key in data:
        changed={k:v.copy() for k,v in data.items()};changed[key][0]=0
        with pytest.raises(AssertionError,match=key):tool.assert_exact(data,changed)
