from copy import deepcopy
import pytest
from pvpbot2.human_clone_contract import apply_clone_contract, validate_runtime_contract
from scripts.run_duel_selfplay import phase_command, phase_sequence, settle_phase
from scripts.build_human_clone_dataset import labels_for, edges_for
from scripts.build_human_clone_dataset import consume_human_reset_opportunity


def test_clone_contract_cannot_silently_apply_to_main():
    config={'revision':'336_human_clone_test'}
    args=dict(movement_decision_seconds=1/30,roll_timing_gate=False,
              roll_attack_animation_gate=False,direction_on_roll_window=False)
    meta={'manifest':{'arguments':args,'full_tactics_configuration':{'config':config}}}
    cmd=['--roll-timing-gate','--roll-attack-animation-gate','--direction-on-roll-window',
         '--movement-decision-seconds','.3','--roll-timing-config','verified300',
         '--full-tactics-config','clone','--max-step-gap-seconds','.09']
    result=apply_clone_contract(cmd,meta,config)
    assert '--roll-timing-gate' not in result
    assert '--roll-timing-config' in result and '--max-step-gap-seconds' in result
    assert float(result[result.index('--movement-decision-seconds')+1])==1/30
    assert '--roll-timing-gate' in cmd
    from scripts.train_live import parser
    parsed=parser().parse_args(result)
    assert not parsed.roll_attack_animation_gate and not parsed.roll_timing_gate
    broken=deepcopy(meta);broken['manifest']['arguments']['roll_timing_gate']=True
    with pytest.raises(ValueError):apply_clone_contract(cmd,broken,config)
    with pytest.raises(ValueError):apply_clone_contract(cmd,meta,{'revision':'334_main'})
    from types import SimpleNamespace
    runtime=SimpleNamespace(**args,stage='D_pvp',control_period_seconds=.0333333333333333,
                            roll_timing_config='verified300')
    validate_runtime_contract(runtime,meta,config)
    runtime.control_period_seconds=.1
    with pytest.raises(ValueError):validate_runtime_contract(runtime,meta,config)


def test_clone_updates_are_separate_and_idempotent():
    ledger=dict(main_checkpoint='1211',adversary_checkpoint='1107',clone_checkpoint='BC',
                main_PPO_updates=136,adversary_PPO_updates=32,clone_PPO_updates=0,
                accounted_chains=[],history=[])
    result=dict(chain='clone1',checkpoint='clone_PPO2',completed_batches=2)
    settle_phase(ledger,'clone',result);settle_phase(ledger,'clone',result)
    assert ledger['clone_PPO_updates']==2
    assert (ledger['main_checkpoint'],ledger['main_PPO_updates'])==('1211',136)
    assert (ledger['adversary_checkpoint'],ledger['adversary_PPO_updates'])==('1107',32)
    with pytest.raises(ValueError):settle_phase(ledger,'main_clone',result)


def test_clone_schedule_routes_source_config_track_and_fixed_opponent():
    plan=dict(human_clone={'configuration':'clonecfg'},configuration='maincfg',
        roll_timing_configuration='roll300',handoff='handoff',anchor_bundle='1003',
        attack_whiff_cost_hp=80,updates=dict(clone=2,main_anchor=4,main_clone=4))
    ledger=dict(main_checkpoint='1211',clone_checkpoint='BC',main_target_bundle='fixed1211',
                clone_bundle='clone_export',remaining_updates={'main_clone':1})
    assert phase_sequence(plan)==('clone','main_anchor','main_clone')
    for phase,source,config,bundle in [('clone','BC','clonecfg','fixed1211'),
                                      ('main_clone','1211','maincfg','clone_export')]:
        _,role,args=phase_command(plan,ledger,phase,23,5400)
        assert args[args.index('--source')+1]==source
        assert args[args.index('--configuration')+1]==config
        assert args[args.index('--frozen-opponent-bundle')+1]==bundle
        assert ('--human-clone-contract' in args)==(role=='clone')
        assert args[args.index('--evaluation-episodes')+1]=='6'
    assert args[args.index('--opponent-update-counts')+1]=='1'


def test_label_confirmation_never_moves_observation_into_future():
    rows=[dict(read_ended=t,sequence=i,slots=[dict(animation_internal_id=a,
        animation_elapsed_seconds=p)]) for i,(t,a,p) in enumerate([
        (1.,0,.1),(1.033,0,.133),(1.066,27111,.01),(1.099,27111,.04)])]
    edges=[dict(key='space',down=True,i=0,at=1.01,event={'at':1.01}),
           dict(key='space',down=False,i=1,at=1.04,event={'at':1.04})]
    labels,proof,rejected=labels_for(rows,edges)
    assert labels=={0:1} and proof[0]['confirmation_sequence']==2
    assert proof[0]['label_confirmation_only_future_not_feature'] and not rejected
    # Without an observed roll, Space is ambiguous and cannot become a Roll label.
    for row in rows:row['slots'][0]['animation_internal_id']=0
    assert labels_for(rows,edges)[0]=={}


def test_unobservable_human_reset_consumes_source_without_starting_guard():
    from types import SimpleNamespace
    option=SimpleNamespace(deferred_intent=True,active=None,considered_source=None)
    source=dict(allowed=True,actor_id=12,source_animation_id=27032000,source_started_at=9.)
    option.entry=lambda:source
    manager=SimpleNamespace(guard_reset_option=option)
    mask=[True]*28
    assert consume_human_reset_opportunity(manager,mask)==source
    assert option.active is None and option.considered_source==source and option.considered_source is not source
    mask[22]=False
    assert consume_human_reset_opportunity(manager,mask) is None
