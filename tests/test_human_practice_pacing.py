import json
from types import SimpleNamespace
import time
from pvpbot2 import practice_pacing as pacing


def test_bounded_to_explicit_session_and_round(tmp_path):
    group="practice_456789abc012"
    plan=tmp_path/'runs/training_desk/human_practice'/group/'pacing.json'
    run=tmp_path/'runs/live'/(group+'_r007')
    plan.parent.mkdir(parents=True)
    assert not pacing.preference(run,root=tmp_path)
    d=dict(session=group,steps=12288,first_round=7,until=time.time()+60)
    plan.write_text(json.dumps(d))
    assert pacing.preference(run,root=tmp_path)==d
    assert not pacing.preference(run.with_name(group+'_r006'),root=tmp_path)
    assert not pacing.preference(run.with_name('practice_111111111111_r007'),root=tmp_path)
    plan.write_text(json.dumps(dict(d,until=time.time()-1)))
    assert not pacing.preference(run,root=tmp_path)


def test_no_influence_on_other_modes(monkeypatch):
    monkeypatch.setattr(pacing,'preference',lambda _:dict(steps=8192,until=200))
    base=dict(live_human_ppo=True,record_human_ppo=True,export_first_rollout_diagnostics=True,
              output='unused',steps_per_batch=4096,batches=1)
    for field in ('live_human_ppo','record_human_ppo','export_first_rollout_diagnostics','batches'):
        a=SimpleNamespace(**dict(base,**{field:0}))
        pacing.apply(a,200)
        assert a.steps_per_batch==4096
    a=SimpleNamespace(**base)
    pacing.apply(a,None)
    pacing.apply(a,250)
    assert a.steps_per_batch==4096
    pacing.apply(a,200)
    assert a.steps_per_batch==8192
