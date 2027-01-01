"""Opt-in table tests. No game, network, or training process."""
import json
from pathlib import Path

import torch
from pvpbot2.space_policy import SpacePolicy, tactic_distribution, OUTPUTS, VERSION
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import Scene, LIGHT, RUN_H, RUN, IDLE
from pvpbot2.three28 import Three28, punish


def test_preserve_legal_defense():
    x = torch.tensor([[.1,.3,-.5,.8]+[.1]*12]*4, requires_grad=True)
    shift = torch.zeros(4,8)
    shift[:,0] = 1.7
    shift[:2,7] = 1
    m = torch.ones(4,16,dtype=torch.bool)
    m[1,2] = False
    m[3,1] = False
    for mix in (None,torch.full((4,),.5)):
        calc=lambda v:tactic_distribution(x,m,mix,v,torch.zeros(4,dtype=torch.bool)).probs
        before,after=calc(shift*0.),calc(shift)
        assert torch.allclose(before[:,1],after[:,1])
        assert torch.allclose(before[:,3:],after[:,3:])
        assert torch.allclose(before[1:3],after[1:3])
        assert after[0,2]>before[0,2] and after[3,2]>before[3,2]
        assert not after[~m].any()
        assert torch.isfinite(torch.autograd.grad(after[:,2].sum(),x)[0]).all()


def test_reserve_without_spatial_snapshot():
    schema=json.loads((Path(__file__).parents[1]/'runs/analysis/space24/bridge/schema.json').read_bytes())
    a=Three28()
    cfg=dict(feature_names=list(a.feature_names),table_sha=a.digest,version=VERSION,limit=2.,
             weights={name:[0.]*len(a.feature_names) for name in OUTPUTS})
    pol=SpacePolicy(schema,cfg)
    idx=pol.adapter.columns[-64:]
    obs=torch.zeros((4,8822))
    obs[:,idx[:5]]=1.
    obs[:,idx[6]]=135/250.
    obs[:,idx[7]]=torch.tensor([.0,7.,8.,.0])/135
    obs[3,idx[5]]=1.
    result=pol(obs)
    assert result.shape==(4,8) and not result[2:].any()
    assert torch.allclose(result[:2,4].exp(),torch.full((2,),1/101))
    assert torch.equal(pol(obs[:1]), result[:1]) and pol(obs[2:3]) is None
    assert pol.adapter.scenes(obs.numpy())==pol.adapter.scenes(obs)


def test_neutral_still_and_late_brake():
    def view(foe,f,d,body,keys,v=0.,h=.0):
        return Snapshot(Scene(d,body,foe,5.,f,our_speed=v),h,frozenset(keys))
    assert punish(view(LIGHT,3.,4.7,IDLE,[]),False,.6)==(0.,1.,0.)
    assert not any(punish(view(LIGHT,3.,4.7,IDLE,[],h=.2),False,.6))
    assert not any(punish(view(LIGHT,4.5,4.37,RUN,['s','space'],-.19),True,.6))
    assert not any(punish(view(LIGHT,2.5,4.6,IDLE,[]),True,.05))
    assert not any(punish(view(27032300,3.,4.6,IDLE,[]),False,.9))
    assert not any(punish(view(RUN_H,1.,2.9,IDLE,['space']),False,.9))
    assert not any(Three28.features((view(27111,.1,2.4,IDLE,[]),.99,False)))

