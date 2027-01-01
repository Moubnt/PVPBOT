import json
from pathlib import Path
import numpy as np
import pytest
import torch
from pvpbot2.frame_data import FrameData
from pvpbot2.animation_categories import AnimationVocabulary
from pvpbot2.punish_light_exploration import (compile_config, vulnerable_gaps, TimingPrior,
    PunishLightDistribution, SOURCE_IDS)

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def config():
    return compile_config(FrameData.load())


@pytest.mark.parametrize('running,special,direction,sprint,tactics',[
    (True,False,0,0,(0,2)), (False,False,0,0,(0,2,12)), (True,True,0,0,(0,2,12)),
    (False,False,5,0,(0,10)), (True,True,0,0,(0,2,3,4,10)), (True,True,2,1,(0,2,3,4,10)),
    (False,False,5,2,(0,2,3,4,10)), (False,True,1,2,(0,8,10,11))])
def test_fixed_controls_preserve_conditional_probability_and_rng(config,running,special,direction,sprint,tactics):
    def flag(value):
        return torch.tensor([value])
    mask=np.zeros((1,28),bool)
    mask[0,[direction,9+sprint,*[12+t for t in tactics]]]=True
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(331)
        d=PunishLightDistribution([9,3,16],punish_config=config)
        d.lazy_conditional_inference=True
        d.proba_distribution(torch.randn(1,28))
        d.set_context(running=flag(running),locomotion=flag(False),sprint_held=flag(False),
                      stop_light_source=flag(special),punish_opportunity=flag(True),
                      guard_reset_mix=torch.tensor([.5]))
        state=torch.get_rng_state()
        action,logp=d.sample_fixed_controls(mask,direction,sprint)
        post=torch.get_rng_state()
        torch.set_rng_state(state)
        d.apply_masking(mask)
        expected=d.sample()
        torch.testing.assert_close(action,expected,atol=0,rtol=0)
        torch.testing.assert_close(logp,d.log_prob(expected),atol=0,rtol=0)
        assert torch.equal(post,torch.get_rng_state())

def test_fixed_controls_reject_empty_conditional_support(config):
    with torch.no_grad():
        d=PunishLightDistribution([9,3,16],punish_config=config)
        d.lazy_conditional_inference=True
        d.proba_distribution(torch.zeros(1,28))
        yes=torch.tensor([True])
        no=~yes
        d.set_context(running=yes,locomotion=no,sprint_held=no,stop_light_source=no,punish_opportunity=no,guard_reset_mix=torch.tensor([.5]))
        mask=np.zeros((1,28),bool)
        mask[0,[3,9,14]]=True
        with pytest.raises(ValueError,match='reachable direction/sprint branch has no legal tactic'):
            d.sample_fixed_controls(mask,3,0)
        d.apply_masking(mask)
        with pytest.raises(ValueError,match='reachable direction/sprint branch has no legal tactic'):
            d.sample()


def test_interhit_and_roll_gaps():
    w = lambda a,b: dict(start_seconds=a,end_seconds=b)
    d = dict(attack_windows=[w(.2,.3),w(.8,.9)],bullet_spawn_windows=[],
             iframes=[],cancels=[dict(kind='Dodge',regular=w(1.2,2),light_equip_load=None)])
    assert vulnerable_gaps(d)==[[.3,.8],[.9,1.2]]
    d['iframes']=[w(.5,.6)]
    assert vulnerable_gaps(d)==[[.3,.5],[.6,.8],[.9,1.2]]
    d['cancels'][0]['light_equip_load']=w(.7,2)
    assert vulnerable_gaps(d)==[[.3,.5],[.6,.7]]
    d.update(attack_windows=[],labels=['Dodge'],iframes=[w(0,.43),w(.43,.53)])
    assert vulnerable_gaps(d)==[[.53,.7]]
    d['cancels']=[]
    assert vulnerable_gaps(d)==[]

def test_catalog_and_source_distance_independence(config):
    m=json.loads((ROOT/'runs/live/spacing263_context_outcome_02/candidates/0005_batch_0004/manifest.json').read_text(encoding='utf-8'))
    schema=m['normalization']['config']['schema'];prior=TimingPrior(schema,config)
    assert len(config['windows'])>5000
    assert config['windows']['27032000']==[[17/30,22/30]]
    vocab=AnimationVocabulary.from_manifest(schema['prefix_schema']['vocabulary'])
    x=torch.zeros((3,prior.dimension))
    def col(n,v): x[:,prior.indices[n]]=v
    def cat(w,f,v): x[:,prior.cat[f'animation_history_30_{w}_animation_internal_id_{f}']]=v
    for n in ('sample_present','self_valid','enemy_valid','control_available','control_state_observed',
              'held_keys_observed','pending_observed','self_frame_phase_known','enemy_frame_phase_known',
              'self_animation_speed_known','enemy_animation_speed_known'): col(n,1)
    x[:,prior.cat['animation_history_30_sample_present']]=1
    for w in ('self','enemy'):cat(w,'valid',1)
    cat('self','token',vocab.token(10020210));cat('enemy','token',vocab.token(27032000))
    col('self_animation_speed_over_3',1/3);col('enemy_animation_speed_over_3',1/3)
    col('enemy_frame_phase_s_over_3',.14/3)
    x[:,prior.indices['distance_over_20']]=torch.tensor([.05,.25,.8])
    c=prior.context(x);assert c['punish_opportunity'].all() and c['stop_light_source'].all()
    for phase in np.linspace(0,.4,241):
        col('enemy_frame_phase_s_over_3',phase/3)
        batched=prior.context(x)
        single=prior.context(x[:1])
        for key in batched:assert bool(batched[key][0])==bool(single[key][0])
    col('enemy_frame_phase_s_over_3',.14/3)
    for body in SOURCE_IDS:
        cat('self','token',vocab.token(body));assert prior.context(x)['stop_light_source'].all()
    cat('self','token',vocab.token(27110));assert not prior.context(x)['stop_light_source'].any()
    cat('self','token',vocab.token(27032000));assert not prior.context(x)['stop_light_source'].any()
    cat('self','token',vocab.token(10000000));col('enemy_frame_phase_s_over_3',.4/3)
    assert not prior.context(x)['punish_opportunity'].any()
    col('self_animation_speed_over_3',0);assert not prior.context(x)['stop_light_source'].any()

@pytest.mark.parametrize('light_boost', [3., 4.5, 8., 12.])
def test_exact_joint_masks_entropy_gradient(config, light_boost):
    from pvpbot2.punish_light_exploration import digest
    config = dict(config, light_boost=light_boost)
    config['sha256'] = digest(config)
    torch.manual_seed(264)
    logits=torch.randn(4,27,dtype=torch.float64,requires_grad=True)
    d=PunishLightDistribution((9,3,15),punish_config=config)
    yes=torch.ones(4,dtype=torch.bool);no=~yes
    d.proba_distribution(logits).set_context(running=yes,locomotion=yes,sprint_held=yes,
        stop_light_source=torch.tensor([True,True,False,True]),punish_opportunity=torch.tensor([True,False,False,True]))
    masks=np.ones((4,27),bool);masks[:,15:]=False;masks[3,14]=False;masks[1,0]=False
    d.apply_masking(masks)
    entries=[]; logps=[]
    for direction in range(9):
        for sprint in range(3):
            directions=torch.full((4,),direction);sprints=torch.full((4,),sprint)
            conditional=d._tactic_for(directions,sprints).probs
            joint=d.distributions[0].probs[:,direction,None]*d.distributions[1].probs[:,sprint,None]*conditional
            entries.append(joint)
            for tactic in range(15):
                action=torch.tensor([[direction,sprint,tactic]]*4)
                logps.append(d.log_prob(action).exp())
    joint=torch.stack(entries,1).reshape(4,-1);actual=torch.stack(logps,1)
    torch.testing.assert_close(joint,actual,atol=1e-12,rtol=1e-10)
    torch.testing.assert_close(joint.sum(1),torch.ones(4,dtype=joint.dtype))
    h=-(torch.where(joint>0,joint*joint.clamp_min(1e-100).log(),0)).sum(1)
    torch.testing.assert_close(d.entropy(),h,atol=1e-10,rtol=1e-10)
    best=joint.argmax(1);mode=torch.stack((best//45,(best//15)%3,best%15),1)
    assert torch.equal(d.mode(),mode)
    assert d._tactic_for(torch.zeros(4,dtype=torch.long),torch.zeros(4,dtype=torch.long)).probs[0,2]>0
    assert d._tactic_for(torch.full((4,),3),torch.zeros(4,dtype=torch.long)).probs[0,2]<1e-12
    assert d._tactic_for(torch.zeros(4,dtype=torch.long),torch.zeros(4,dtype=torch.long)).probs[3,2]<1e-12
    (-d.log_prob(d.sample()).mean()-.01*d.entropy().mean()).backward()
    assert torch.isfinite(logits.grad).all()
