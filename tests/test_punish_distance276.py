"""Distance changes the exploration prior, never action availability."""
from copy import deepcopy
import numpy as np
import pytest
import torch

from pvpbot2.punish_light_exploration import TimingPrior, PunishLightDistribution, digest, validate_config
from tests.test_punish_first_active272 import setup, inputs


def configured(setup):
    schema,cfg=setup;cfg=deepcopy(cfg);cfg['exploration_min_distance_m']=2.5;cfg['sha256']=digest(cfg)
    return schema,cfg


def test_threshold_scalar_cpu_cuda_and_timing_source_unmodified(setup):
    p,x=inputs(configured(setup),10000000,.09)
    x=x[:1].repeat(7,1)
    x[:,p.indices['position_valid']]=1
    x[:,p.indices['distance_over_20']]=torch.tensor([1.,2.49,2.5,2.5001,4.,8.,float('nan')])/20
    c=p.context(x)
    assert c['punish_opportunity'].all() and c['stop_light_source'].all()
    assert (c['punish_strength']>0).tolist()==[False,False,False,True,True,True,False]
    for i in range(len(x)):
        v=p.single_context(x[i].numpy())
        assert v['punish_opportunity']==bool(c['punish_opportunity'][i])
        assert v['punish_strength']==pytest.approx(float(c['punish_strength'][i]))
    if torch.cuda.is_available():
        gpu=p.context(x.cuda())
        for key in c:torch.testing.assert_close(gpu[key].cpu(),c[key])
    x[:,p.indices['position_valid']]=0
    assert not p.context(x)['punish_strength'].any()


def test_near_distance_equals_unboosted_policy_and_far_is_exactly_preserved(setup):
    schema,cfg=configured(setup);p,x=inputs((schema,cfg),10000000,.09)
    x[:,p.indices['position_valid']]=1
    x[:,p.indices['distance_over_20']]=torch.tensor([.1,.125,.2])
    old=TimingPrior(schema,setup[1]).context(x);new=p.context(x)
    assert torch.equal(old['stop_light_source'],new['stop_light_source'])
    assert torch.equal(old['punish_opportunity'],new['punish_opportunity'])
    logits=torch.randn(3,27);masks=np.ones((3,27),bool);masks[:,15:]=False
    def distribution(context):
        d=PunishLightDistribution((9,3,15),punish_config=cfg)
        yes=torch.ones(3,dtype=torch.bool)
        d.proba_distribution(logits).set_context(running=yes,locomotion=yes,sprint_held=yes,**context)
        d.apply_masking(masks)
        return d
    old_d,new_d=distribution(old),distribution(new)
    unboosted=distribution(dict(old,punish_strength=torch.zeros(3)))
    for direction in range(9):
        for sprint in range(3):
            directions=torch.full((3,),direction);sprints=torch.full((3,),sprint)
            a,b,u=[d._tactic_for(directions,sprints).probs for d in (old_d,new_d,unboosted)]
            assert torch.equal(a[2],b[2]) and torch.equal(b[:2],u[:2])
            # Zero support is identical: no Light/roll/movement mask was added.
            assert torch.equal(a==0,b==0)
    assert torch.equal(old_d.distributions[0].probs[2],new_d.distributions[0].probs[2])
    assert torch.equal(new_d.distributions[0].probs[:2],unboosted.distributions[0].probs[:2])


@pytest.mark.parametrize('value',[True,-1.,21.,'2.5'])
def test_bad_threshold_fails_config_validation(setup,value):
    _,cfg=configured(setup);cfg['exploration_min_distance_m']=value;cfg['sha256']=digest(cfg)
    with pytest.raises(ValueError):validate_config(cfg)


def test_temporary_four_metre_band_increases_only_boost_not_timing_or_source(setup):
    schema,cfg=configured(setup)
    cfg['exploration_distance_band']={'metres':[3.4,4.,4.5,5.0],'peak_multiplier':1.6}
    cfg['sha256']=digest(cfg)
    p,x=inputs((schema,cfg),10000000,.09)
    x=x[:1].repeat(7,1);x[:,p.indices['position_valid']]=1
    x[:,p.indices['distance_over_20']]=torch.tensor([2.5,3.4,4.,4.2,4.5,5.,7.])/20
    values=p.context(x);base=values['punish_strength'][1]
    torch.testing.assert_close(values['punish_strength'],base*torch.tensor([0,1,1.6,1.6,1.6,1,1]))
    assert values['punish_opportunity'].all() and values['stop_light_source'].all()
    for i,row in enumerate(x):
        assert p.single_context(row.numpy())['punish_strength']==pytest.approx(float(values['punish_strength'][i]))
    if torch.cuda.is_available():
        torch.testing.assert_close(p.context(x.cuda())['punish_strength'].cpu(),values['punish_strength'])
