"""Soft context response must preserve existing observations and action support."""
from copy import deepcopy

import pytest
import torch

from pvpbot2.animation_categories import AnimationVocabulary
from pvpbot2.punish_light_exploration import digest, validate_config
from pvpbot2.thrust_response import VERSION, Response, validate_response
from tests.test_punish_first_active272 import setup, inputs


def test_moving_away_after_hurt_is_not_an_attack_startup_or_a_delay(setup):
    base=example()
    base['reply_fit']=dict(version='hitstun_range_v4',source_sha='c'*64,coef=[.2,1.8])
    adjust=dict(version='post_stun_motion_v1',source_sha='c'*64,offset=-1.75)
    ref=Response(setup[0],base)
    new=Response(setup[0],dict(base,late_fit=adjust))
    _,template=inputs(setup,10020110,.2)
    x=template[:1].repeat(13,1)
    def at(k,j=0):return new.fields[k]-j*new.history_stride
    def key(j,k):return at(f'animation_history_{j}_'+k)
    for name in ('position_valid','self_hp_valid','enemy_hp_valid','enemy_hp_fraction'):
        x[:,at(name)]=1
    x[:,at('self_hp_fraction')]=.5
    x[:,at('distance_over_20')]=4/20
    x[:,at('distance_over_20',2)]=3.55/20
    x[:,at('position_valid',2)]=1
    x[:,at('self_hp_fraction',15)]=.65
    x[:,at('self_hp_valid',15)]=1
    for j in (2,15):
        x[:,at('sample_present',j)]=1
        x[:,at('age_fraction',j)]=j/30
    own='self_animation_internal_id_token'
    foe='enemy_animation_internal_id_token'
    x[:,key(30,foe)]=new.run_tokens[0]
    for j in range(21,30):
        x[:,key(j,'sample_present')]=1
        x[:,key(j,'age_fraction')]=(30-j)/30
        x[:,key(j,'self_animation_internal_id_valid')]=1
        x[:,key(j,own)]=new.stuns[0] if j<=22 else new.ground[1]
    x[1,key(30,foe)]=new.first
    x[2,key(26,own)]=new.first
    x[3,key(25,'sample_present')]=0
    x[4,at('self_hp_fraction',15)]=.49
    x[5,at('distance_over_20')]=2.78/20
    x[5,at('distance_over_20',2)]=2.25/20
    x[6,at('position_valid',2)]=0
    x[7,at('distance_over_20',2)]=4.3/20
    x[8,key(30,'enemy_animation_internal_id_valid')]=0
    x[9,key(22,'age_fraction')]=.4
    x[10,at('self_hp_valid')]=0
    x[11,at('distance_over_20',2)]=3.75/20
    x[12,key(30,foe)]=new.run_tokens[4]
    orig,change=ref(x),new(x)
    torch.testing.assert_close(change[0],orig[0])
    torch.testing.assert_close(change[1]-orig[1],torch.tensor([-1.75]+[0.]*10+[-.875,-1.75]))
    torch.testing.assert_close(change[1],torch.cat([new(row[None])[1] for row in x]))
    if torch.cuda.is_available():
        torch.testing.assert_close(change[1],new(x.cuda())[1].cpu())
    with pytest.raises(ValueError):
        validate_response(dict(example(),late_fit=adjust))
    v2=Response(setup[0],dict(base,late_fit=dict(adjust,version='post_stun_motion_v2')))
    y=x[:1].repeat(9,1)
    y[:,at('distance_over_20')]=3.6/20
    y[:,at('distance_over_20',2)]=3.49/20
    y[:,at('distance_over_20',6)]=2.9/20
    y[:,at('age_fraction',6)]=.20
    y[:,at('sample_present',6)]=1
    y[:,at('position_valid',6)]=1
    for j in (27,28,29):
        y[:,key(j,'enemy_animation_internal_id_valid')]=1
        y[:,key(j,foe)]=v2.brakes[0] if j>27 else v2.run_tokens[0]
    y[:,key(30,foe)]=v2.brakes[1]
    y[1,key(30,foe)]=new.first
    y[2,key(28,foe)]=new.first
    y[3,key(27,'enemy_animation_internal_id_valid')]=0
    y[4,key(29,'sample_present')]=0
    y[5,at('distance_over_20',2)]=3.65/20
    y[6,at('position_valid',6)]=0
    y[7,key(27,foe)]=v2.brakes[2]
    y[8,key(30,foe)]=v2.run_tokens[0]
    value=v2(y)
    torch.testing.assert_close(value[0],ref(y)[0])
    torch.testing.assert_close(value[1]-ref(y)[1],-1.75*torch.tensor([.75,0.,0.,0.,0.,0.,.025,0.,.75]))
    torch.testing.assert_close(value[1],torch.cat([v2(row[None])[1] for row in y]))
    if torch.cuda.is_available():
        torch.testing.assert_close(value[1],v2(y.cuda())[1].cpu())


def test_distant_commitment_keeps_intercepts_hurt_and_roll_support(setup):
    fit=dict(version='distant_thrust_v1',source_sha='4'*64,offset=-2.)
    before=Response(setup[0],example())
    newer=Response(setup[0],dict(example(),separation_fit=fit))
    vocab=AnimationVocabulary.from_manifest(setup[0]['prefix_schema']['vocabulary'])
    _,rows=inputs(setup,10000000,.25)
    x=rows[:1].repeat(12,1)
    n=newer.fields
    x[:,n['position_valid']]=1.
    x[:,n['distance_over_20']]=torch.tensor([5.6,7.,7.25,7.6,5.5,5.75,6.1,8.,9.,8.,8.,8.])/20
    own=n['animation_history_30_self_animation_internal_id_token']
    x[4:7,own]=vocab.token(27032000)
    x[7,own]=vocab.token(5001)
    x[8,own]=vocab.token(27111)
    x[9,n['position_valid']]=0
    x[10,n['animation_history_30_self_animation_internal_id_valid']]=0
    x[11,n['maintenance_active']]=1
    y,z=before(x),newer(x)
    assert torch.equal(y[0],z[0])
    torch.testing.assert_close(z[1]-y[1],torch.tensor([0.,0.,-1.,-2.,0.,-1.,-2.,0.,-2.,0.,0.,0.]))
    torch.testing.assert_close(z[1],torch.cat([newer(r[None])[1] for r in x]))
    if torch.cuda.is_available():
        torch.testing.assert_close(z[1],newer(x.cuda())[1].cpu())
    with pytest.raises(ValueError):
        validate_response(dict(example(),separation_fit=dict(fit,offset=-float('inf'))))


def example():
    return dict(version=VERSION, source_sha='a'*64, light=[-1.5, -1.],
                roll=[0., 1., 4., 5., 3., 2., 1.])


def test_optional_first_light_startup_distance_and_phase_fade(setup):
    fit=dict(version='observed_first_light_startup_v1',source_sha='b'*64,offset=-2.)
    base=Response(setup[0],example())
    model=Response(setup[0],dict(example(),opening_fit=fit))
    _,obs=inputs(setup,10000000,.1)
    x=obs[:1].repeat(10,1)
    f=model.fields
    x[:,f['animation_history_30_enemy_animation_internal_id_token']]=model.first
    x[:,f['position_valid']]=1
    x[:,f['distance_over_20']]=.15
    x[:,f['self_stamina_raw_fraction']]=1
    x[:,f['enemy_frame_phase_known']]=1
    x[:,f['enemy_frame_phase_s_over_3']]=3./90
    x[1,f['distance_over_20']]=3.75/20
    x[2,f['distance_over_20']]=4./20
    x[3,f['enemy_frame_phase_s_over_3']]=5./90
    x[4,f['enemy_frame_phase_s_over_3']]=6./90
    x[5,f['enemy_frame_phase_s_over_3']]=float('nan')
    x[6,f['enemy_frame_phase_known']]=0
    x[7,f['enemy_age_over_1']]=.09
    x[8,f['animation_history_30_enemy_animation_internal_id_token']]=model.flame[0]
    x[9,f['animation_history_30_self_animation_internal_id_valid']]=0
    before=base(x)
    now=model(x)
    torch.testing.assert_close(now[0],before[0])
    torch.testing.assert_close(now[1]-before[1],torch.tensor([-2.,-1.,0.,-1.,0.,0.,0.,0.,0.,0.]))
    for i in range(len(x)):
        torch.testing.assert_close(model(x[i:i+1]),tuple(t[i:i+1]for t in now))
    if torch.cuda.is_available():
        torch.testing.assert_close(tuple(t.cpu()for t in model(x.cuda())),now)
    with pytest.raises(ValueError):
        validate_response(dict(example(),opening_fit=dict(fit,offset=float('nan'))))


def test_running_heavy_roll_adjustment_is_optional_local_and_timed(setup):
    fit=dict(version='running_roll_calibration_v1',source_sha='5'*64,offset=4.8)
    base=Response(setup[0],example())
    adjusted=Response(setup[0],dict(example(),run_roll_fit=fit))
    _,sample=inputs(setup,10000000,.16)
    f=adjusted.fields
    x=sample[:1].repeat(10,1)
    k=f['animation_history_30_enemy_animation_internal_id_token']
    x[:,k]=adjusted.running_heavy
    x[:,f['position_valid']]=1
    x[:,f['enemy_frame_phase_s_over_3']]=.32/3
    x[1,k]=adjusted.first
    x[2,f['enemy_frame_phase_known']]=0
    x[3,f['enemy_frame_phase_s_over_3']]=.66/3
    x[4,f['enemy_frame_phase_s_over_3']]=float('nan')
    x[5,f['animation_history_30_enemy_animation_internal_id_valid']]=0
    x[6,f['maintenance_active']]=1
    x[7,f['control_available']]=0
    x[8,f['enemy_age_over_1']]=.12
    x[9,f['enemy_frame_phase_s_over_3']]=-.01
    r,l=adjusted(x)
    assert torch.equal(l,base(x)[1]) and torch.equal(r[1:],base(x)[0][1:])
    torch.testing.assert_close(r,torch.tensor([4.8]+[0.]*9))
    torch.testing.assert_close(r,torch.cat([adjusted(t[None])[0]for t in x]))
    for bad in [dict(fit,version=''),dict(fit,offset=11),dict(fit,offset=True),dict(fit,source_sha='?')]:
        with pytest.raises(ValueError):validate_response(dict(example(),run_roll_fit=bad))


def test_reply_after_visible_light_to_run_remains_in_same_stun(setup):
    cfg=dict(version='hitstun_range_v2',source_sha='c'*64,coef=[.35,2.1])
    new=Response(setup[0],dict(example(),reply_fit=cfg))
    old=Response(setup[0],dict(example(),reply_fit=dict(cfg,version='hitstun_range_v1')))
    _,sample=inputs(setup,5002,.25)
    rows=sample[:1].repeat(15,1)
    f=new.fields
    for k in ('position_valid','self_hp_valid','enemy_hp_valid','enemy_hp_fraction'):
        rows[:,f[k]]=1.
    rows[:,f['distance_over_20']]=.125
    rows[:,f['self_hp_fraction']]=.8
    def past(k):return f[k]-15*new.history_stride
    for k in ('self_hp_valid','self_hp_fraction','sample_present'):
        rows[:,past(k)]=1.
    rows[:,past('age_fraction')]=.5
    def hist(i,k):return f[f'animation_history_{i}_'+k]
    foe='enemy_animation_internal_id_token'
    own='self_animation_internal_id_token'
    for i in range(24,31):
        rows[:,hist(i,'age_fraction')]=(30-i)/30
        for k in ('sample_present','self_animation_internal_id_valid','enemy_animation_internal_id_valid'):
            rows[:,hist(i,k)]=1.
        rows[:,hist(i,own)]=new.stuns[2]
        rows[:,hist(i,foe)]=new.run_tokens[0] if i>=28 else new.first
    rows[1,hist(29,foe)]=new.replies[1]
    rows[2,hist(29,'sample_present')]=0
    rows[3,hist(28,own)]=new.stuns[0]
    rows[4,hist(29,foe)]=new.ground[1]
    rows[5,hist(29,'enemy_animation_internal_id_valid')]=0
    rows[6,hist(28,'self_internal_restarted')]=1
    rows[7,past('self_hp_fraction')]=.8
    rows[8,hist(30,own)]=new.ground[0]
    rows[9,hist(30,'self_internal_restarted')]=1
    rows[10,hist(28,'age_fraction')]=.5
    rows[11,hist(29,'age_fraction')]=0
    rows[12,f['enemy_frame_phase_known']]=0
    rows[13,f['enemy_frame_attack0_active']]=1
    rows[14,hist(30,foe)]=new.first
    rows[14,f['enemy_frame_phase_s_over_3']]=.22
    roll,light=new(rows)
    assert torch.equal(roll,old(rows)[0])
    assert (old(rows)[1][:-1]==0).all()
    assert torch.equal(light<0,torch.tensor([True,True]+[False]*12+[True]))
    assert light[0]==light[1]==light[-1]==old(rows)[1][-1]
    torch.testing.assert_close(light,torch.cat([new(row[None])[1] for row in rows]))
    v4=Response(setup[0],dict(example(),reply_fit=dict(cfg,version='hitstun_range_v4',coef=[7.,4.])))
    # v4 accepts a visible walk-to-run link. A gap, new stun or a
    # different intervening attack must break that link.
    extra=rows[4:5].repeat(5,1)
    for n in range(4):
        extra[n,hist(30,foe)]=new.ground[1+n]
    extra[4,hist(29,foe)]=new.ground[0]
    all_rows=torch.cat((rows,extra))
    expected=torch.tensor([True,True,False,False,True]+[False]*9+[True]*5+[False])
    delta=v4(all_rows)[1]
    assert torch.equal(delta,torch.where(expected,-8.,0.))
    assert torch.equal(v4(all_rows)[0],new(all_rows)[0])
    torch.testing.assert_close(delta,torch.cat([v4(row[None])[1] for row in all_rows]))
    if torch.cuda.is_available():
        torch.testing.assert_close(v4(all_rows.cuda())[1].cpu(),delta)
    # The opt-in fit can reprice confident attacks without changing eligibility.
    for version,limit in [('hitstun_range_v2',4.),('hitstun_range_v3',8.)]:
        response=Response(setup[0],dict(example(),reply_fit=dict(cfg,version=version,coef=[7.,4.])))
        roll_next,delta=response(rows)
        assert torch.equal(roll_next,roll)
        assert torch.equal(delta,torch.where(light<0,-limit,0.))
        torch.testing.assert_close(delta,torch.cat([response(row[None])[1] for row in rows]))
        if torch.cuda.is_available():
            torch.testing.assert_close(response(rows.cuda())[1].cpu(),delta)
    if torch.cuda.is_available():
        torch.testing.assert_close(new(rows.cuda())[1].cpu(),light)


def test_reprice_only_after_no_hp_change_with_known_reply(setup):
    fit=dict(version='first_light_reply_v1',source_sha='c'*64,offset=-2.3)
    obj=Response(setup[0],dict(example(),continuation_fit=fit))
    p,x=inputs(setup,27032000,.13)
    obs=x[:1].repeat(13,1)
    f=obj.fields
    old=lambda k: f[k]-obj.history_stride*12
    for k in ('position_valid','enemy_frame_attack0_present','enemy_frame_attack0_start_over_3'):
        obs[:,f[k]]=1.
    obs[:,f['self_frame_phase_s_over_3']]=.65/3.
    obs[:,old('sample_present')]=1.
    obs[:,old('age_fraction')]=.4
    for side in ('self','enemy'):
        for k in (side+'_hp_valid',side+'_hp_fraction'):
            obs[:,f[k]]=obs[:,old(k)]=1.
    obs[1,old('enemy_hp_valid')]=0
    obs[2,f['self_hp_fraction']]=.8
    obs[3,f['enemy_hp_fraction']]=.8
    obs[4,f['enemy_frame_phase_known']]=0
    obs[5,f['enemy_frame_attack0_active']]=1
    obs[6,f['self_frame_attack0_active']]=1
    obs[7,f['self_frame_phase_s_over_3']]=.55/3.
    obs[8,f['self_frame_phase_s_over_3']]=.85/3.
    obs[9,old('age_fraction')]=.2
    obs[10,p.cat['animation_history_30_enemy_animation_internal_id_token']]=obj.ground[0]
    obs[11,f['enemy_frame_attack0_start_over_3']]=float('nan')
    obs[12,f['control_available']]=0.
    roll,light=obj(obs)
    assert torch.equal(roll,Response(setup[0],example())(obs)[0])
    torch.testing.assert_close(light,torch.tensor([-2.3]+[0.]*12))
    torch.testing.assert_close(light,torch.cat([obj(row[None])[1] for row in obs]))
    if torch.cuda.is_available():
        torch.testing.assert_close(obj(obs.cuda())[1].cpu(),light)
    for bad in ({},dict(fit,offset=1),dict(fit,version='other'),dict(fit,offset=float('nan'))):
        with pytest.raises(ValueError):
            validate_response(dict(example(),continuation_fit=bad))


def test_move_window_fit_requires_a_real_held_intent_and_valid_move_clock(setup):
    schema,_=setup
    binding=dict(source_sha='b'*64,version='first_light_before_move_v1',offset=-1.5)
    updated=Response(schema,dict(example(),exit_fit=binding))
    old=Response(schema,example())
    p,x=inputs(setup,27032000,.09,sprint=True)
    obs=x[:1].repeat(11,1)
    for k in ('held_s','position_valid','self_frame_Move_regular_known'):
        obs[:,p.indices[k]]=1.
    obs[:,p.indices['self_frame_Move_regular_time_over_3']]=.25/3.
    for i,k in enumerate(('held_s','held_space','held_keys_observed','self_frame_Move_regular_known',
                          'control_available'),1):
        obs[i,p.indices[k]]=0.
    obs[6,p.indices['distance_over_20']]=.2
    obs[7,p.indices['self_frame_Move_regular_open']]=1.
    obs[8,p.indices['self_frame_Move_regular_time_over_3']]=.01
    obs[9,p.indices['self_frame_Move_regular_time_over_3']]=float('nan')
    obs[10,p.indices['self_frame_Move_regular_time_over_3']]=.6/3
    rb,lb=old(obs)
    r,l=updated(obs)
    assert torch.equal(r,rb)
    assert torch.equal(l[1:],lb[1:])
    assert l[0]==-1.5 and lb[0]==0.
    assert torch.equal(l,torch.cat([updated(o[None])[1]for o in obs]))
    for bad in ({},dict(binding,offset=1.),dict(binding,offset=-5.),dict(binding,source_sha='bad')):
        with pytest.raises(ValueError):validate_response(dict(example(),exit_fit=bad))


def test_post_contact_fit_preserves_unearned_and_interrupted_inputs(setup):
    cfg=dict(example(),exit_fit=dict(version='first_light_before_move_v1',source_sha='b'*64,offset=-2.))
    extra=dict(version='post_contact_stride_v1',source_sha='c'*64,offset=-2.5)
    old=Response(setup[0],cfg)
    new=Response(setup[0],dict(cfg,post_contact_fit=extra))
    with pytest.raises(ValueError):
        validate_response(dict(example(),post_contact_fit=extra))
    with pytest.raises(ValueError):
        validate_response(dict(cfg,post_contact_fit=dict(extra,offset=-12.)))
    _,x=inputs(setup,27032000,.09,sprint=True)
    obs=x[:1].repeat(12,1)
    f=new.fields
    for k in ('held_s','position_valid','self_frame_Move_regular_known','self_frame_phase_known',
              'self_hp_valid','enemy_hp_valid','self_hp_fraction'):
        obs[:,f[k]]=1.
    obs[:,f['enemy_hp_fraction']]=.65
    obs[:,f['self_frame_phase_s_over_3']]=.2
    obs[:,f['self_frame_Move_regular_time_over_3']]=.23/3
    def past(k): return f[k]-8*new.history_stride
    for k in ('self_hp_valid','enemy_hp_valid','self_hp_fraction','enemy_hp_fraction','sample_present'):
        obs[:,past(k)]=1.
    obs[:,past('age_fraction')]=.27
    for j in range(22,31):
        head=f'animation_history_{j}_'
        obs[:,f[head+'sample_present']]=1
        obs[:,f[head+'self_animation_internal_id_valid']]=1
        obs[:,f[head+'self_animation_internal_id_token']]=new.first
        obs[:,f[head+'self_internal_restarted']]=0
    obs[1,past('enemy_hp_fraction')]=.65
    obs[2,f['self_hp_fraction']]=.5
    obs[3,past('age_fraction')]=.39
    obs[4,past('enemy_hp_valid')]=0
    obs[5,f['held_s']]=0
    obs[6,f['held_space']]=0
    obs[7,f['animation_history_25_self_internal_restarted']]=1
    obs[8,f['animation_history_24_self_animation_internal_id_token']]=new.ground[0]
    obs[9,f['self_frame_Move_regular_open']]=1
    obs[10,f['animation_history_24_sample_present']]=0
    obs[11,f['enemy_hp_fraction']]=0
    r,l=new(obs)
    assert l[0]==-4.5 and torch.equal(l[1:],old(obs)[1][1:])
    assert torch.equal(r,old(obs)[0])
    torch.testing.assert_close(l,torch.cat([new(row[None])[1] for row in obs]))
    if torch.cuda.is_available():
        torch.testing.assert_close(new(obs.cuda())[1].cpu(),l)


def test_fit_receipt_and_bounds(setup):
    _, base = setup
    cfg = deepcopy(base)
    cfg['contact_response'] = example()
    cfg['sha256'] = digest(cfg)
    assert validate_config(cfg) == cfg
    cfg['contact_response']['light'][0] = -.5
    with pytest.raises(ValueError):
        validate_config(cfg)
    for field, value in [('source_sha', 'bad'), ('light', [0, 1]),
                         ('roll', [1]*7), ('roll', [float('nan')]*7), ('light', [-9., -1.])]:
        with pytest.raises(ValueError):
            validate_response(dict(example(), **{field: value}))


def test_distance_and_motion_match_inference_and_replay(setup):
    schema, _ = setup
    ctx = Response(schema, example())
    p, obs = inputs(setup, 10000000, .09)
    x = obs[:1].repeat(7, 1)
    t = AnimationVocabulary.from_manifest(schema['prefix_schema']['vocabulary'])
    for k in ['velocity_valid', 'position_valid', 'self_stamina_raw_valid', 'self_stamina_raw_fraction']:
        x[:, p.indices[k]] = 1
    x[:, p.indices['distance_over_20']] = .3
    x[:, p.indices['forward_over_20']] = .3
    x[:, p.cat['animation_history_30_enemy_animation_internal_id_token']] = t.token(884040001)
    x[1, p.indices['relative_forward_speed_over_15']] = -10/15
    x[2, p.indices['self_stamina_raw_fraction']] = .05
    x[3, p.cat['animation_history_30_self_animation_internal_id_token']] = t.token(10020210)
    x[4, p.cat['animation_history_30_enemy_animation_internal_id_token']] = t.token(27032000)
    x[5, p.indices['position_valid']] = 0
    x[6, p.indices['distance_over_20']] = float('nan')
    roll, light = ctx(x)
    torch.testing.assert_close(roll, torch.tensor([5.,5.,5.,5.,0.,0.,0.]))
    torch.testing.assert_close(light, torch.tensor([-1.5,0.,-2.5,0.,-1.5,0.,0.]))
    for i in range(len(x)):
        torch.testing.assert_close(ctx(x[i:i+1]), (roll[i:i+1], light[i:i+1]))
    if torch.cuda.is_available():
        torch.testing.assert_close(tuple(a.cpu() for a in ctx(x.cuda())), (roll, light))


def test_near_nonempty_flame_and_stale_evidence(setup):
    ctx = Response(setup[0], example())
    p, x = inputs(setup, 10000000, .09)
    x[:, p.indices['position_valid']] = 1
    x[:, p.indices['distance_over_20']] = torch.tensor([2., 4.5, 7.])/20
    x[:, p.cat['animation_history_30_enemy_animation_internal_id_token']] = ctx.flame[0]
    x[2, p.indices['enemy_age_over_1']] = .09
    torch.testing.assert_close(ctx(x)[0], torch.tensor([0., 2.5, 0.]))
