"""Probability and interface regressions for the optional duel calibration."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from pvpbot2.duel_contacts import Contacts, TERMS, VERSION, redistribute, validate
from pvpbot2.frame_data import FrameData
from pvpbot2.punish_light_exploration import (PunishLightDistribution, compile_config,
                                             digest, validate_config)


def calibration():
    return dict(version=VERSION, source_sha='a'*64, **dict.fromkeys(TERMS, 1.5))


@pytest.fixture(scope='module')
def config():
    cfg = compile_config(FrameData.load())
    cfg['geometry_fit'] = calibration()
    cfg['sha256'] = digest(cfg)
    return validate_config(cfg)


@pytest.mark.parametrize('bad', [True, float('nan'), -1, 3.01, '1', None])
def test_config_bound(bad):
    with pytest.raises(ValueError):
        validate(dict(calibration(), edge=bad))


def test_mass_conservation_and_backward():
    logits = torch.randn(6, 16, requires_grad=True)
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[:,1] = False
    mask[0,1], mask[1,0], mask[2,2] = True, False, False
    out = redistribute(logits, mask, torch.tensor([[1.,0.]]*3 + [[0.,0.],[1.5,0.],[-1.,0.]]))
    assert torch.equal(out[:4], logits[:4])
    p, q = logits.softmax(1), out.softmax(1)
    torch.testing.assert_close(q[:,3:], p[:,3:])
    torch.testing.assert_close(q[:,1], p[:,1])
    torch.testing.assert_close(q[:,0]+q[:,2], p[:,0]+p[:,2])
    assert q[4,2]>p[4,2] and q[5,2]<p[5,2]
    q[:,2].sum().backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad[:,2]>0).all()


@pytest.mark.parametrize('guard', [None, torch.tensor([.2])])
@pytest.mark.parametrize('roll', [False, True])
@pytest.mark.parametrize('special', [False, True])
def test_unchanged_roll_and_sampling(config, guard, roll, special):
    flag = torch.tensor([True])
    mask = np.zeros((1,28), dtype=bool)
    mask[0,[0,1,3,9,12,14,22]]=True
    mask[0,13]=roll
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        d = PunishLightDistribution([9,3,16], punish_config=config)
        def build(delta):
            d.lazy_conditional_inference = True
            d.proba_distribution(torch.zeros(1,28))
            d.set_context(running=~flag, locomotion=~flag, sprint_held=~flag,
                          stop_light_source=flag if special else ~flag,
                          punish_opportunity=~flag, guard_reset_mix=guard,
                          contact_delta=delta)
            d.apply_masking(mask)
            z = torch.zeros(1, dtype=torch.long)
            return d.distributions[0].probs.clone(), d._tactic_for(z,z).probs.clone()
        old, prior = build(None)
        new, post = build(torch.tensor([[1.5,1.]]))
        if roll:
            assert torch.equal(old,new) and torch.equal(prior,post)
        else:
            assert new[0,1]>old[0,1] and post[0,2]>prior[0,2]
            torch.testing.assert_close(prior[0,10],post[0,10])
        act, logp = d.sample_variable_controls(mask)
        torch.testing.assert_close(d.log_prob(act),logp)
        again, restored = build(None)
        assert torch.equal(again,old) and torch.equal(restored,prior)


@pytest.mark.parametrize('revision', [1, 2])
def test_contact_cases_and_all_validity_guards(revision):
    def cat(w,f):
        return f'animation_history_30_{w}_animation_internal_id_{f}'
    state = dict.fromkeys(('sample_present','self_valid','enemy_valid','control_available',
        'self_stamina_raw_valid','position_valid','velocity_valid','facing_valid',
        'self_frame_phase_known','enemy_frame_phase_known','control_state_observed',
        'self_animation_speed_known','enemy_animation_speed_known','pending_observed',
        'animation_history_30_sample_present','self_toward_enemy','enemy_toward_self',
        'self_stamina_raw_fraction',cat('self','valid'),cat('enemy','valid')), 1.)
    state.update(dict.fromkeys(('self_age_over_1','enemy_age_over_1',
        'pending_light','pending_heavy','pending_roll','maintenance_active',
        'animation_history_30_age_fraction','self_speed_over_15'),0.))
    state.update(self_animation_speed_over_3=1/3,enemy_animation_speed_over_3=1/3,
                 distance_over_20=4.5/20,enemy_frame_phase_s_over_3=2/90)
    ids = [27110,27111,27032000,27032010,27032020,27032030,10000000,10020110,10020111,10020112,10020113,10020210]
    token = {k:i+3 for i,k in enumerate(ids)}.__getitem__
    state[cat('self','token')],state[cat('enemy','token')] = token(10000000),token(27032000)
    n = len(state)
    col = {k:3*n+i for i,k in enumerate(state)}
    cfg=calibration()
    if revision==2:
        from pvpbot2.duel_contacts import VERSION2
        cfg.update(version=VERSION2, run_back=1., hit=1.7, miss=1.8)
    contacts = Contacts(cfg, SimpleNamespace(token=token), col, {}, n)
    x = torch.tensor([list(state.values())*4]*9)
    x[1,col['enemy_frame_phase_known']]=0
    x[2,col['position_valid']-3*n]=0
    x[3,col['self_age_over_1']]=.2
    x[4,col[cat('enemy','token')]]=token(27111)
    x[5,col[cat('enemy','token')]]=token(27110)
    x[6,col['enemy_frame_phase_s_over_3']]=20/90
    x[7,col['enemy_frame_phase_s_over_3']]=.5/90
    x[7,col['distance_over_20']]=x[7,col['distance_over_20']-3*n]=4/20
    x[8,col['enemy_frame_phase_s_over_3']]=float('nan')
    y=contacts(x)
    assert y[0,0]>0 and y[4,0]<0 and y[4,1]>0 and y[5,0]>0 and y[7,1]<0
    assert not y[[1,2,3,6,8]].any()
    for a,b in zip(x,y):
        s=contacts(a[None])
        torch.testing.assert_close(b,s[0] if s is not None else torch.zeros_like(b))
    if revision==2:
        assert y[0,2]>0 and y[4,2]<0
        r=x[4].repeat(6,1)
        r[:,col[cat('self','token')]]=token(10020210)
        r[:,col['enemy_frame_phase_s_over_3']]=1/90
        r[:,col['self_speed_over_15']]=6/15
        r[:,col['distance_over_20']]=4/20
        r[1,col['self_speed_over_15']]=0
        r[2,col['enemy_frame_phase_s_over_3']]=2/90
        r[3,col[cat('enemy','token')]]=token(27110)
        r[4,col['self_stamina_raw_fraction']]=.08
        r[5,col['self_toward_enemy']]=.85
        assert contacts(r)[:,4].tolist()==[1.,0.,0.,0.,0.,0.]
        torch.testing.assert_close(contacts(r[:1]), contacts(r)[:1])
        # Facing away and moving away: a "forward roll" is not an approach.
        r=x[5].repeat(2,1)
        r[:,col[cat('self','token')]]=token(27032000)
        r[:,col['distance_over_20']]=1.5/20
        r[:,col['distance_over_20']-3*n]=1.15/20
        r[:,col['enemy_toward_self']]=-.93
        assert (contacts(r)[:,2]<0).all()


def test_specific_choice_adjustment_is_conditional_and_differentiable():
    x=torch.zeros(6,16,requires_grad=True)
    d=torch.tensor([[0.,0.,1.,.40,1.]]*4+[[0.,0.,1.8,.56,0.],[0.,0.,-1.8,.4,0.]])
    mask=torch.ones_like(x,dtype=torch.bool)
    mask[:,1]=False
    mask[1,1]=True
    mask[2,3]=False
    mask[3,0]=False
    y=redistribute(x,mask,d)
    assert torch.equal(x[1:4],y[1:4])
    p,q=x.softmax(1),y.softmax(1)
    torch.testing.assert_close(q[:,4:],p[:,4:])
    torch.testing.assert_close(q[:4,2],p[:4,2])
    torch.testing.assert_close(q[4:,3],p[4:,3])
    assert q[0,3]>p[0,3] and q[4,2]>p[4,2] and q[5,2]<p[5,2]
    (q[0,3]+q[4,2]+q[5,2]).backward()
    assert torch.isfinite(x.grad).all() and x.grad[0,3]>0 and x.grad[4,2]>0
