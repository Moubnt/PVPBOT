"""Explicit reward opt-in and offline HP restoration, without live devices."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from pvpbot2.full_pvp_env import validate_reward_objective
from scripts.train_live import parser,_main


@pytest.mark.parametrize('cost',(0.,-.003,.051,float('nan'),float('inf'),True,'.003'))
def test_new_objective_requires_an_explicit_valid_positive_Roll_cost(cost):
    with pytest.raises(ValueError,match='explicit roll_request_cost'):
        validate_reward_objective('hp_and_stumble_roll',stage='D_pvp',roll_request_cost=cost)


def test_old_objective_and_CLI_defaults_remain_zero_cost():
    defaults=parser().parse_args([])
    assert defaults.reward_objective=='profile_default' and defaults.roll_request_cost==0.
    assert validate_reward_objective('hp_and_stumble',stage='D_pvp',roll_request_cost=0.)=='hp_and_stumble'
    with pytest.raises(ValueError,match='excludes roll'):
        validate_reward_objective('hp_and_stumble',stage='D_pvp',roll_request_cost=.003)
    with pytest.raises(ValueError,match='requires D_pvp'):
        validate_reward_objective('hp_and_stumble_roll',stage='A_roll',roll_request_cost=.003)


@pytest.mark.parametrize('objective,cost,error',[
    ('hp_and_stumble_roll','.003','Defense start distance'),
    ('hp_and_stumble_roll','0','explicit roll_request_cost'),
    ('hp_and_stumble','.003','excludes roll'),
])
def test_live_CLI_validates_goal_before_any_backend_or_model_creation(objective,cost,error):
    # Invalid distance is the next offline validation after reward validation;
    # reaching it proves the valid new target was accepted without any IO.
    args=parser().parse_args(['--stage','D_pvp','--reward-objective',objective,
        '--roll-request-cost',cost,'--defense-start-distance','0'])
    with pytest.raises(ValueError,match=error):_main(args,runtime_metadata={})


def summary_fixture(tmp_path,*,objective='hp_and_stumble_roll',roll_cost=.006,extra_cost=0.,omit_roll=False):
    run=tmp_path/'run';run.mkdir()
    coefficient=.003 if objective=='hp_and_stumble_roll' else 0.
    config={'arguments':{'reward_objective':objective,'roll_request_cost':coefficient}}
    # Two sampled Roll costs, only one physical Roll request. Never reconstruct
    # costs from request counts: an already sampled action may be cancelled.
    metrics=dict(episode_id='fixture:1',policy_version=1,damage_dealt=200,damage_taken=100,
        turn_stumble_cost_total=.1,roll_request_cost_total=roll_cost,frame_wait_cost_total=extra_cost,
        boundary_kind='time_limit',controllable_steps=10,light_requests=1,roll_requests=1,
        distance_sum=10,distance_samples=10,distance_over_3_steps=0)
    if omit_roll:metrics.pop('roll_request_cost_total')
    summary={'status':'completed','evaluations':[{'label':'fixture','policy_version':1,
        'results':[{'policy_kind':'model','seed':7,'rows':[{'trial':1,'return':.04-.1-roll_cost,
                                                        'actual_metrics':metrics}]}]}]}
    (run/'configuration.json').write_text(json.dumps(config),encoding='utf-8')
    (run/'run_summary.json').write_text(json.dumps(summary),encoding='utf-8')
    script=Path(__file__).resolve().parents[1]/'runs/analysis/symmetric_combat_001/summarize_frozen.py'
    output=tmp_path/'out'
    result=subprocess.run([sys.executable,str(script),'--run',str(run),'--output',str(output)],
                          text=True,capture_output=True,timeout=10)
    return result,output


@pytest.mark.parametrize('objective,roll_cost',[('hp_and_stumble',0.),('hp_and_stumble_roll',.006)])
def test_frozen_summary_adds_recorded_costs_back_without_changing_raw_HP(tmp_path,objective,roll_cost):
    result,output=summary_fixture(tmp_path,objective=objective,roll_cost=roll_cost)
    assert result.returncode==0,result.stderr
    summary=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    row=summary['groups'][0]['rows'][0]
    assert row['normalized_hp_net']==pytest.approx(.04)
    assert (row['damage_dealt'],row['damage_taken'],row['raw_net'])==(200,100,100)
    assert row['roll_request_cost']==roll_cost and row['turn_stumble_cost']==.1
    assert summary['groups'][0]['statistics']['roll_request_cost']['mean']==roll_cost
    assert 'Roll成本' in (output/'报告.md').read_text(encoding='utf-8')


@pytest.mark.parametrize('kwargs',[{'objective':'hp_and_stumble','roll_cost':.003},
                                  {'extra_cost':.005},{'omit_roll':True}])
def test_frozen_summary_rejects_other_costs_old_objective_drift_and_missing_new_cost(tmp_path,kwargs):
    result,output=summary_fixture(tmp_path,**kwargs)
    assert result.returncode!=0 and not output.exists()


def test_old_no_roll_cost_summary_still_accepts_omitted_roll_metric(tmp_path):
    result,output=summary_fixture(tmp_path,objective='hp_and_stumble',roll_cost=0.,omit_roll=True)
    assert result.returncode==0,result.stderr
    row=json.loads((output/'summary.json').read_text(encoding='utf-8'))['groups'][0]['rows'][0]
    assert row['roll_request_cost']==0.
    assert row['normalized_hp_net']==pytest.approx(.04)
