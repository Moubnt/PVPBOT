"""Predict the FIRST active instant from observable free state, before recovery."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pvpbot2.animation_categories import AnimationVocabulary
from pvpbot2.punish_light_exploration import TimingPrior,START_RULE_V2,digest,validate_config

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def setup():
    meta=json.loads((ROOT/'runs/live/spacing268_overnight_s09_a11/candidates/0005_batch_0004/manifest.json').read_text(encoding='utf8'))
    schema=meta['normalization']['config']['schema']
    cfg=json.loads((ROOT/'runs/analysis/full_tactics_001/spacing163/explore267_v488/configuration.json').read_text(encoding='utf8'))['punish_light_exploration']
    cfg.update(first_active_rule=START_RULE_V2,source_to_animation_s={'direct_idle':.05,'neutral_stop':.09,'moving_sprint':.09,'transition_stop':.23},early_bonus_fraction=.5)
    cfg['sha256']=digest(cfg)
    return schema,cfg


def inputs(setup,body,phase,sprint=True):
    schema,cfg=setup;p=TimingPrior(schema,cfg);v=AnimationVocabulary.from_manifest(schema['prefix_schema']['vocabulary'])
    x=torch.zeros((3,p.dimension))
    for n in ('sample_present','self_valid','enemy_valid','control_available','control_state_observed',
              'held_keys_observed','pending_observed','self_frame_phase_known','enemy_frame_phase_known',
              'self_animation_speed_known','enemy_animation_speed_known'):
        x[:,p.indices[n]]=1
    x[:,p.cat['animation_history_30_sample_present']]=1
    for who,i in [('self',body),('enemy',27032000)]:
        x[:,p.cat[f'animation_history_30_{who}_animation_internal_id_valid']]=1
        x[:,p.cat[f'animation_history_30_{who}_animation_internal_id_token']]=v.token(i)
    x[:,p.indices['self_animation_speed_over_3']]=1/3
    x[:,p.indices['self_frame_phase_s_over_3']]=.2/3
    if body in (10020210,10020111) and sprint:
        x[:,p.cat['animation_history_30_self_animation_a_valid']]=1
        x[:,p.cat['animation_history_30_self_animation_a_token']]=v.token(10026030)
    x[:,p.indices['enemy_animation_speed_over_3']]=1/3
    x[:,p.indices['enemy_frame_phase_s_over_3']]=phase/3
    x[:,p.indices['held_space']]=float(sprint)
    x[:,p.indices['distance_over_20']]=torch.tensor([.05,.25,.8])
    return p,x


@pytest.mark.parametrize('body,phase,sprint,expected',[
    (10000000,.09,True,True), # start .573s in [.5667,.7333), attack extends past gap
    (10020210,.02,True,True), # .02+.23+.433=.683; enemy is still in startup
    (10020210,.15,True,False), # old nominal stop wrongly considered this opportunity
    (10020111,.02,True,True),
    (10020111,.05,False,True),
    (10000000,.4,True,False),
    (27032000,.02,True,False), # attack/hurt/roll are NOT neutral Light1 sources
    (5000,.02,True,False),(27110,.02,True,False),
])
def test_source_calibrated_start_only_and_distance_independence(setup,body,phase,sprint,expected):
    p,x=inputs(setup,body,phase,sprint)
    assert p.context(x)['punish_opportunity'].tolist()==[expected]*3
    assert p.single_context(x[0].numpy())['punish_opportunity']==expected


def test_scalar_and_batched_cpu_cuda_replay_agree(setup):
    for body in (10000000,10020210,10020111):
        p,x=inputs(setup,body,0)
        batch=x[:1].repeat(251,1)
        batch[:,p.indices['enemy_frame_phase_s_over_3']]=torch.linspace(0,.5,251)/3
        expected=torch.tensor([p.single_context(r.numpy())['punish_opportunity'] for r in batch])
        assert torch.equal(p.context(batch)['punish_opportunity'],expected)
        if torch.cuda.is_available():assert torch.equal(p.context(batch.cuda())['punish_opportunity'].cpu(),expected)


def test_running_heavy_fit_only_reprices_eligible_startup(setup):
    schema,old=setup
    binding=dict(version='running_heavy_exploration_v1',source_sha='a'*64,retain=3/49)
    cfg=deepcopy(old)
    cfg['windows']['27032210']=[[19/30,32/30]]
    cfg['sha256']=digest(cfg)
    p,x=inputs((schema,cfg),10000000,.20,sprint=False)
    cfg['running_heavy_fit']=binding
    cfg['sha256']=digest(cfg)
    trial=TimingPrior(schema,cfg)
    obs=x[:1].repeat(8,1)
    obs[:,p.indices['position_valid']]=1
    obs[:,p.indices['distance_over_20']]=torch.tensor([4.,6.,6.25,6.5,5.,5.,4.,4.])/20
    obs[:,p.cat['animation_history_30_enemy_animation_internal_id_token']]=trial.running_heavy_token
    obs[4,p.indices['enemy_frame_phase_s_over_3']]=.55/3
    obs[5,p.cat['animation_history_30_enemy_animation_internal_id_token']]=x[0,p.cat['animation_history_30_enemy_animation_internal_id_token']]
    obs[6,p.indices['enemy_frame_phase_s_over_3']]=.049999986
    obs[7,p.indices['enemy_frame_phase_known']]=0
    a,b=p.context(obs),trial.context(obs)
    assert a['punish_opportunity'][:5].all()
    torch.testing.assert_close(b['punish_strength'][:6],a['punish_strength'][:6]*
        torch.tensor([3/49,3/49,.5+.5*3/49,1.,1.,1.]))
    assert not b['punish_opportunity'][7]
    for k in ('punish_opportunity','punish_strength'):
        torch.testing.assert_close(b[k],torch.tensor([trial.single_context(o.numpy())[k] for o in obs]))
        if torch.cuda.is_available():
            torch.testing.assert_close(trial.context(obs.cuda())[k].cpu(),b[k])
    for invalid in (0,-1,True,float('nan'),1.1):
        bad=deepcopy(cfg)
        bad['running_heavy_fit']['retain']=invalid
        with pytest.raises(ValueError):
            bad['sha256']=digest(bad)
            validate_config(bad)


def test_early_contact_preferred_but_last_frame_still_explored(setup):
    p,early=inputs(setup,10000000,.09)
    _,late=inputs(setup,10000000,.24)
    a,b=p.context(early),p.context(late)
    assert a['punish_opportunity'].all() and b['punish_opportunity'].all()
    assert (a['punish_strength']>b['punish_strength']).all()
    assert (b['punish_strength']>=1).all()
    torch.testing.assert_close(p.context(early[:1])['punish_strength'],a['punish_strength'][:1])


def test_stable_run_and_transition_run_have_different_input_delays(setup):
    p,x=inputs(setup,10020210,.15)
    assert not p.context(x)['punish_opportunity'].any()
    x[:,p.cat['animation_history_30_self_animation_a_valid']]=0
    assert p.context(x)['punish_opportunity'].all()
    assert p.single_context(x[0].numpy())['punish_opportunity']


@pytest.mark.parametrize('bad',[None,True,float('nan'),-.1,.8])
def test_bad_calibration_is_rejected(setup,bad):
    _,cfg=setup;cfg=deepcopy(cfg);cfg['source_to_animation_s']['moving_sprint']=bad;cfg['sha256']=digest(cfg) if bad is not None and not (isinstance(bad,float) and np.isnan(bad)) else ''
    with pytest.raises(ValueError):validate_config(cfg)
