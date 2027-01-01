"""Accounting/stop isolation and reward forwarding without game control."""
import importlib.util
import json
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runs/analysis/full_tactics_001/spacing163'))
import run_long265 as ctl
from pvpbot2.training_track_state import state_path
from scripts.run_duel_selfplay import phase_command, settle_phase


def test_track_cannot_redirect_outside_project_runs(tmp_path,monkeypatch):
    monkeypatch.setenv('PVPBOT_TRAINING_TRACK_STATE',str(tmp_path/'bad.json'))
    with pytest.raises(ValueError):state_path(tmp_path)


def test_global_stop_wins_even_with_independent_role_state(tmp_path,monkeypatch):
    role=tmp_path/'runs/training_tracks/adversary/state.json';role.parent.mkdir(parents=True)
    role.write_text('{"requires_explicit_user_resume":false}')
    monkeypatch.setenv('PVPBOT_TRAINING_TRACK_STATE',str(role))
    global_state=tmp_path/'runs/当前状态.json'
    global_state.write_text('{"requires_explicit_user_resume":true}')
    assert ctl.stop_reason(tmp_path,f10=False)=='state_requires_explicit_user_resume'
    global_state.write_text('{"requires_explicit_user_resume":false}')
    role.write_text('{"requires_explicit_user_resume":true}')
    assert ctl.stop_reason(tmp_path,f10=False)=='track_requires_explicit_user_resume'
    role.write_text('{"requires_explicit_user_resume":false}')
    (tmp_path/'runs/STOP').touch()
    assert ctl.stop_reason(tmp_path,f10=False)=='runs/STOP'


def test_adversary_updates_never_replace_main_or_double_count():
    ledger=dict(main_checkpoint='main1075',adversary_checkpoint='peer1075',
        main_PPO_updates=0,adversary_PPO_updates=0,accounted_chains=[],history=[])
    result=dict(chain='peer_chain',checkpoint='peer1077',completed_batches=2)
    settle_phase(ledger,'adversary',result);settle_phase(ledger,'adversary',result)
    assert ledger['main_checkpoint']=='main1075' and ledger['main_PPO_updates']==0
    assert ledger['adversary_checkpoint']=='peer1077' and ledger['adversary_PPO_updates']==2
    settle_phase(ledger,'main_anchor',dict(chain='main_chain',checkpoint='main1079',completed_batches=4))
    assert ledger['main_checkpoint']=='main1079' and ledger['adversary_checkpoint']=='peer1077'
    settle_phase(ledger,'adversary',dict(chain='peer_chain',checkpoint='peer1078',completed_batches=3))
    assert ledger['adversary_PPO_updates']==3 and ledger['main_PPO_updates']==4
    assert len(ledger['accounted_chains'])==2
    with pytest.raises(ValueError):
        settle_phase(ledger,'adversary',dict(chain='peer_chain',checkpoint='peer1077',completed_batches=2))


@pytest.mark.parametrize('phase,expected', [('adversary','target'),('main_anchor','anchor'),('main_adversary','peer')])
def test_actual_commands_have_only_model_opponents_and_bound_reward(phase,expected):
    plan=dict(configuration='cfg',roll_timing_configuration='roll',handoff='handoff',
        anchor_bundle='anchor',attack_whiff_cost_hp=80,updates=dict(adversary=2,main_anchor=4,main_adversary=4))
    ledger=dict(main_checkpoint='main',adversary_checkpoint='adv',main_target_bundle='target',adversary_bundle='peer')
    _,role,args=phase_command(plan,ledger,phase,1,3000)
    assert args[args.index('--frozen-opponent-bundle')+1]==expected
    assert args[args.index('--source')+1]==('adv' if role=='adversary' else 'main')
    assert args[args.index('--attack-whiff-cost-hp')+1]=='80'
    assert args[args.index('--opponent-rotation')+1]=='frozen_model'
    assert 'frame_coverage_v1' not in args and '--skip-initial-evaluation' not in args
    assert '--no-opponent-opening-flame-spear' in args


def test_whiff_override_applies_to_train_and_eval_without_modifying_input():
    for mode in ('train','evaluate'):
        original=['--mode',mode,'--opponent-style','old','--opponent-opening-flame-spear']
        args=ctl.opponent_segment_arguments(original,segment=1,rotation=['frozen_model'],bundle='bundle',
            opening_flame_spear=False,attack_whiff_cost_hp=40)
        assert args[args.index('--attack-whiff-cost-hp')+1]=='40'
        assert '--opponent-opening-flame-spear' not in args
        assert original[-1]=='--opponent-opening-flame-spear'


def test_remaining_phase_uses_only_uncompleted_updates():
    plan=dict(configuration='cfg',roll_timing_configuration='roll',handoff='handoff',
        anchor_bundle='anchor',attack_whiff_cost_hp=80,updates=dict(main_adversary=4))
    ledger=dict(main_checkpoint='latest',adversary_bundle='peer',remaining_updates=dict(main_adversary=1))
    _,_,args=phase_command(plan,ledger,'main_adversary',4,3000)
    assert args[args.index('--opponent-update-counts')+1]=='1'
