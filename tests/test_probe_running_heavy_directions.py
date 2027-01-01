"""Bounded direction comparison records actual attack-window geometry, not just onset."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import io

import pytest

from tests.test_probe_sprint_transition import row as make_row


PATH=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/probe_running_heavy_directions.py'
spec=importlib.util.spec_from_file_location('direction_probe_test_module',PATH)
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)


def row(seq,identity,phase,keys):
    value=make_row(seq,identity,phase,keys)
    value['slots'][0].update(position_x=0,position_z=0,facing_x=0,facing_z=1)
    value['slots'][1].update(position_x=0,position_z=3)
    return value


def harness(monkeypatch,direction,*,wrong_keys=False,unknown_clock=False,no_active=False):
    _,keys=probe.DIRECTIONS[direction];held=tuple(keys)+('space',)
    sources=[row(i,10020210,(i-1)*.05,held) for i in range(1,4)]
    sources+=[row(i,27032210,(i-4)*.05,held) for i in range(4,18)]
    sources+=[row(18,10000000,0,('space',))]
    if wrong_keys:sources[10]['input']['held']=['s','space']
    if unknown_clock:sources[10]['slots'][0]['animation_clock_observed']=False
    if no_active:
        for r in sources:
            if .53<r['slots'][0]['animation_elapsed_seconds']<.63:
                r['slots'][0]['animation_elapsed_seconds']=.50
    for r in sources:
        if r['sequence']>=15:r['slots'][0].update(facing_x=1,facing_z=0)
    source=iter(sources);submitted=[]
    backend=SimpleNamespace(local=SimpleNamespace(row=row(0,10000000,0,()),
        runtime=SimpleNamespace(submit=lambda r:submitted.append(r))),run_id='test',_distance=lambda r:3.,
        frames=SimpleNamespace(describe=lambda i:dict(attack_windows=[dict(start_seconds=16/30,end_seconds=19/30)]
            if i==27032210 else [])))
    def tick(**kwargs):
        backend.local.row=next(source);return backend.local.row
    backend._tick=tick
    monkeypatch.setattr(probe.time,'perf_counter',lambda:backend.local.row['read_ended']+.001)
    from pvpbot2.trajectory import HPEvent
    def micro(before,after,**kwargs):
        seq=backend.local.row['sequence']
        events=(HPEvent('enemy','damage',100.,2887.,100.,100.7,'diagnostic'),
                HPEvent('enemy','healing',60.,2887.,100.7,100.71,'diagnostic')) if seq==15 else ()
        return events,(False,False),None,()
    monkeypatch.setattr(probe,'micro_hp_events',micro)
    trial=dict(index=0,direction=direction,status='running');stream=io.StringIO()
    return backend,trial,stream,submitted


@pytest.mark.parametrize('direction',['w','wa','wd'])
def test_actual_RUN_100ms_then_direction_stays_through_Attack_windows(monkeypatch,direction):
    backend,trial,stream,submitted=harness(monkeypatch,direction)
    probe.run_trial(backend,trial,stream)
    assert trial['status']=='completed'
    code,keys=probe.DIRECTIONS[direction]
    assert [(r.direction,r.sprint,r.tactic) for r in submitted]==[(code,1,0),(code,0,3),(0,0,0)]
    assert trial['requests'][1]['source']['sequence']==3
    assert trial['running_source']['actual_RUN_direction_Space_stable_s']==pytest.approx(.1)
    assert trial['requests'][2]['source']['sequence']==17
    assert trial['attack_onset']['facing_target_angle_deg']==0.
    assert trial['attack_window_angle_degrees']==[90.,90.]  # Explicitly not onset-only.
    assert all(set(r['held']).intersection('wasd')==keys for r in trial['attack_window_samples'])
    assert trial['damage']=={'self':0.,'enemy':100.}
    assert len(trial['damage_events'])==2 and trial['healing_excluded_from_damage']
    assert len(stream.getvalue().splitlines())==18


@pytest.mark.parametrize('kwargs,reason',[({'wrong_keys':True},'keys_changed_during_attack'),
    ({'unknown_clock':True},'clock_unavailable'),({'no_active':True},'no_actual_Attack_window_sample')])
def test_incomplete_or_changed_inputs_cannot_be_a_success(monkeypatch,kwargs,reason):
    backend,trial,stream,submitted=harness(monkeypatch,'wa',**kwargs)
    with pytest.raises(RuntimeError,match=reason):probe.run_trial(backend,trial,stream)
    assert trial['status']!='completed'
    assert all(r.tactic in (0,3) for r in submitted)


def test_invalid_CLI_stops_before_creating_backend(monkeypatch):
    monkeypatch.setattr(probe,'LiveBackend',lambda *a,**k:pytest.fail('backend constructed'))
    with pytest.raises(SystemExit):probe.main(['--output','runs/no_device','--repeats','3'])
