"""Check the optional roll reach estimate on replay-shaped observations."""
import pytest
import torch
from tests.test_thrust_response import example
from tests.test_punish_first_active272 import setup, inputs
from pvpbot2.thrust_response import Response,validate_response
from pvpbot2.punish_light_exploration import TimingPrior,digest

def reach():
    return dict(version='thrust_roll_spacing_v1',source_sha='2'*64,scale=1.,run=1.,
                coef=[1.667,1.012,-.73,.2,-.59,.296,1.44])

def test_response_cases(setup):
    a=Response(setup[0],dict(example(),reach_fit=reach()))
    base=Response(setup[0],example())
    _,o=inputs(setup,27032000,.55,False)
    v=o[:1].repeat(12,1)
    f=a.fields
    for n in ('position_valid','self_stamina_raw_valid','self_stamina_raw_fraction','facing_valid',
              'self_animation_speed_known','enemy_animation_speed_known','self_frame_phase_known','enemy_frame_phase_known'):
        v[:,f[n]]=1.
    for k in ('self','enemy'):v[:,f[k+'_animation_speed_over_3']]=1/3
    x=f['animation_history_30_enemy_animation_internal_id_token']
    v[:,x]=a.roll_ids[1]
    v[:,f['enemy_toward_self']]=.7
    v[:,f['distance_over_20']]=.87/20
    v[:,f['enemy_frame_phase_s_over_3']]=3.5/90
    v[1,f['enemy_toward_self']]=1.
    v[2,f['distance_over_20']]=1.8/20
    v[3,f['enemy_frame_phase_s_over_3']]=17/90
    for i,k in enumerate(('facing_valid','control_available','self_frame_phase_known','enemy_frame_phase_known'),4):
        v[i,f[k]]=0
    v[8,x]=a.first
    v[9,f['enemy_toward_self']]=float('nan')
    v[10,x]=a.rh_id
    v[10,f['distance_over_20']]=4./20
    v[11,f['enemy_age_over_1']]=.15
    u,y=a(v);b0,b1=base(v)
    assert torch.equal(u,b0) and torch.isfinite(y).all()
    assert y[0]>y[1] and y[0]>0>y[2] and y[10]<0
    assert torch.equal(y[4:10],b1[4:10]) and y[11]==b1[11]
    assert torch.allclose(torch.cat([a(row[None])[1]for row in v]),y,atol=5e-6)
    if torch.cuda.is_available():
        assert torch.allclose(a(v.cuda())[1].cpu(),y,atol=5e-6)

def test_strength_only(setup):
    schema,cfg=setup
    cfg=dict(cfg,contact_response=dict(example(),reach_fit=reach()))
    cfg['sha256']=digest(cfg)
    p=TimingPrior(schema,cfg);old=TimingPrior(*setup)
    _,x=inputs(setup,10000000,.2,False)
    x[:,p.indices['position_valid']]=1
    x[:,p.indices['distance_over_20']]=.2
    x[:,p.indices['enemy_frame_phase_s_over_3']]=3/90
    x[:,p.cat['animation_history_30_enemy_animation_internal_id_token']]=p.back_roll_token
    a,b=old.context(x),p.context(x)
    for k in ('punish_opportunity','stop_light_source'):assert torch.equal(a[k],b[k])
    assert torch.all(a['punish_strength']>b['punish_strength'])
    assert torch.allclose(p.context(x[:1])['punish_strength'],b['punish_strength'][:1])

@pytest.mark.parametrize('field,value',[('scale',-1.),('coef',[float('nan')]*7),('source_sha',None),('run',True)])
def test_invalid_reach(field,value):
    f=reach();f[field]=value
    with pytest.raises(ValueError):validate_response(dict(example(),reach_fit=f))
