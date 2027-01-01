import importlib.util
from pathlib import Path
import pytest
path=Path(__file__).resolve().parents[1]/'runs/analysis/full_tactics_001/spacing163/frozen_guard290.py'
spec=importlib.util.spec_from_file_location('guard290',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def exam(v,hp,wins=0,n=6,label='after_batch_0004'):
    rows=[dict(action_seed=744194+i*100003,actual_metrics=dict(damage_dealt=(1+hp)*2887,
        damage_taken=2612,outcome='win' if i<wins else 'loss')) for i in range(n)]
    return dict(policy_version=v,label=label,results=[dict(rows=rows,seed=744194)])

def baseline():return mod.update(None,[exam(695,0.,1,label='before_training')],run='base')

def test_requires_two_full_fixed_exams_and_duplicate_version_is_not_second_failure():
    s=baseline();s=mod.update(s,[exam(699,-.4)],run='one');assert not s['stop']
    s=mod.update(s,[exam(699,-.4),exam(703,-.8,n=3)],run='duplicate_partial');assert not s['stop']
    s=mod.update(s,[exam(703,-.4)],run='two');assert s['stop']

def test_single_variation_or_better_wins_resets_streak_and_preserves_baseline():
    s=baseline();s=mod.update(s,[exam(699,-.4),exam(703,-.4,wins=2)],run='x')
    assert not s['stop'] and s['bad_streak']==0 and s['baseline']['policy_version']==695
    s=mod.update(s,[exam(707,.2,wins=2)],run='better');assert s['best_development_exam']['policy_version']==707
    assert not s['formal_usage_promoted']

def test_incomplete_initial_or_changed_seed_never_becomes_an_exam():
    s=mod.update(None,[exam(695,0.,n=3,label='before_training')],run='partial')
    assert s['exams']==[]
    with pytest.raises(ValueError,match='initial baseline'):mod.update(s,[exam(699,0.)],run='later')
    x=exam(699,0.);x['results'][0]['rows'][0]['action_seed']=1
    with pytest.raises(ValueError,match='seeds changed'):mod.update(baseline(),[x],run='changed')

def test_actual_time_limit_and_simultaneous_death_are_complete_but_external_gap_is_not():
    x=exam(699,0.)
    x['results'][0]['rows'][0]['actual_metrics'].update(outcome=None,boundary_kind='time_limit')
    x['results'][0]['rows'][1]['actual_metrics']['outcome']='simultaneous_death'
    assert len(mod.update(baseline(),[x],run='time')['exams'])==2
    x['results'][0]['rows'][0]['actual_metrics']['boundary_kind']='external_interrupt'
    with pytest.raises(ValueError,match='unknown frozen outcome'):mod.update(baseline(),[x],run='gap')
