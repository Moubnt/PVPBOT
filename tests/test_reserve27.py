import json
from pathlib import Path

import numpy as np
import torch
from pvpbot2.reserve27_policy import Reserve27
from pvpbot2.space_policy import OUTPUTS, SpacePolicy, VERSION, tactic_distribution


def test_raw_band():
    schema = json.loads((Path(__file__).resolve().parents[1]/'runs/analysis/space24/bridge/schema.json').read_bytes())
    rule = Reserve27()
    cfg = dict(feature_names=list(rule.feature_names), table_sha=rule.digest,
               version=VERSION, limit=1.75, weights={k:[0.]*4 for k in OUTPUTS})
    p = SpacePolicy(schema,cfg)
    obs = torch.zeros(7,8822)
    idx = p.adapter.reserve_columns
    obs[:,idx[:5]] = 1
    obs[:,idx[6]] = 135/250
    obs[:,idx[7]] = torch.tensor([0.,1.,7.,8.,0.,0.,0.])/135
    obs[4,idx[4]] = 0
    obs[5,idx[5]] = 1
    obs[6,idx[6]] = .5
    delta = p(obs)
    assert not delta[:,:4].any() and not delta[3:].any()
    assert torch.allclose(delta[:3,4].exp(),torch.full((3,),1/101))
    assert torch.allclose(p(obs[:1]),delta[:1]) and p(obs[3:4]) is None
    assert p.adapter.scenes(obs.numpy())==p.adapter.scenes(obs)


def test_fatigue_does_not_move_roll_or_unrelated_mass():
    mask = torch.zeros(4,16,dtype=torch.bool)
    mask[:,[0,12]] = True
    mask[1,1] = True
    mask[2,2] = True
    mask[3,12] = False
    shift = torch.zeros(4,5)
    shift[:,4] = -np.log(101)
    logits = torch.zeros_like(mask,dtype=torch.float32,requires_grad=True)
    for mix in (None,torch.full((4,),.5)):
        run = torch.zeros(4,dtype=torch.bool)
        orig = tactic_distribution(logits,mask,mix,shift*0,run).probs
        adjusted = tactic_distribution(logits,mask,mix,shift,run).probs
        assert torch.allclose(adjusted[[1,3]],orig[[1,3]])
        assert torch.allclose(adjusted[2,2],orig[2,2])
        assert torch.allclose(adjusted[0,12],torch.tensor(1./102))
        assert not adjusted[~mask].any()
        assert torch.isfinite(torch.autograd.grad(adjusted[0,12],logits)[0]).all()
