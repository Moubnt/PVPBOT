"""Promotion must use matched, independent evidence, not mixed self-play scores."""
from copy import deepcopy
import pytest
from scripts.promote_duel_anchor import qualifies
from scripts.run_duel_selfplay import phase_command


def evidence():
    a=dict(version=1200,opponent_manifest_sha256='same',configuration_sha256='same',
        decision_period_s=.1,protocol={'reward':'333'},seeds=list(range(6)),role='main',
        games=6,trusted=True,mean_normalized_HP=.25,mean_raw_HP=750,outcomes={'win':5,'loss':1})
    b=deepcopy(a);b['seeds']=list(range(10,16))
    return [a,b]


def test_matching_evidence_and_rejections():
    assert qualifies(evidence())
    for key,value in [('opponent_manifest_sha256','different'),('configuration_sha256','changed'),
                      ('decision_period_s',.0333),('version',1201),('protocol',{'reward':'old'}),
                      ('trusted',False),('role','adversary'),('seeds',list(range(6))),
                      ('mean_normalized_HP',-.05),('mean_raw_HP',-1),('outcomes',{'win':3})]:
        x=evidence();x[1][key]=value;assert not qualifies(x),key
    assert not qualifies(evidence()[:1])


def test_pool_picks_one_fixed_opponent_for_whole_segment():
    plan=dict(configuration='cfg',roll_timing_configuration='roll',handoff='handoff',
        anchor_bundle='a',anchor_pool=['a','b','c'],attack_whiff_cost_hp=80,updates={'main_anchor':4})
    ledger=dict(main_checkpoint='main')
    for cycle,opponent in [(1,'a'),(2,'b'),(3,'c'),(4,'a')]:
        _,_,args=phase_command(plan,ledger,'main_anchor',cycle,5400)
        assert args[args.index('--frozen-opponent-bundle')+1]==opponent
        assert args[args.index('--evaluation-episodes')+1]=='6'
    for invalid in [[],['a','a'],['a','b','c','d'],'a']:
        plan['anchor_pool']=invalid
        with pytest.raises(ValueError):phase_command(plan,ledger,'main_anchor',1,5400)


def test_carried_anchor_debt_keeps_identity_across_cycle_numbers(tmp_path):
    from scripts.run_duel_selfplay import sha
    bundle=tmp_path/'bundle.json';bundle.write_text('{"version":1107}')
    plan=dict(configuration='cfg',roll_timing_configuration='roll',handoff='handoff',
        anchor_bundle='a',anchor_pool=['a',str(bundle),'c'],attack_whiff_cost_hp=80,updates={'main_anchor':4})
    ledger=dict(main_checkpoint='latest',remaining_updates={'main_anchor':2},
        main_anchor_resume_opponent={'bundle':str(bundle),'sha256':sha(bundle)})
    for cycle in (33,34):
        _,_,args=phase_command(plan,ledger,'main_anchor',cycle,5400)
        assert args[args.index('--frozen-opponent-bundle')+1]==str(bundle)
        assert args[args.index('--opponent-update-counts')+1]=='2'
    ledger['remaining_updates'].clear()
    with pytest.raises(ValueError,match='explicit remaining'):phase_command(plan,ledger,'main_anchor',33,5400)
    ledger['remaining_updates']['main_anchor']=2
    plan['anchor_pool']=['a','c','d'];plan['anchor_pool_retired']=[str(bundle)]
    _,_,args=phase_command(plan,ledger,'main_anchor',33,5400)
    assert args[args.index('--frozen-opponent-bundle')+1]==str(bundle)
    bundle.write_text('{"version":changed}')
    with pytest.raises(ValueError,match='immutable anchor changed'):phase_command(plan,ledger,'main_anchor',33,5400)
