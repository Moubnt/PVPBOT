"""Temperature must reach learned distance/animation Light suppression too."""
from types import SimpleNamespace
import torch
import pytest
from pvpbot2.full_tactic_policy import FullTacticMaskablePolicy
from pvpbot2.light_choice_exploration import validate_light_choice_exploration


@pytest.mark.parametrize('scope', [None, 'all_light_readouts_v1'])
def test_full_light_odds_include_both_learned_readouts_without_changing_other_logits(scope):
    base=torch.zeros((1,27),requires_grad=True)
    with torch.no_grad():base[0,12]=1.;base[0,14]=2.
    distance=torch.tensor([[-2.]],requires_grad=True)
    spacing=torch.tensor([[-10.]],requires_grad=True)
    config=dict(temperature=2.,offset=0.)
    if scope:config['scope']=scope
    config=validate_light_choice_exploration(config)
    policy=SimpleNamespace(light_choice_exploration=config,action_net=lambda z:base,
        tactic_only_residual_version='test',tactic_only_residual=lambda x,y:torch.zeros((1,15)),
        _tactic_only_tail=None,_defense_roll_observation=None,
        distance_local_light_version='test',distance_local_light=lambda o:distance,
        spacing_light_readout_version='test',spacing_light_readout=lambda o,e:spacing,
        mlp_extractor=SimpleNamespace(animation_embedding=None))
    out=FullTacticMaskablePolicy.action_logits_from_latent(policy,torch.zeros((1,2)))
    assert out[0,14].item()==(-4.5 if scope else -10.5)
    assert torch.equal(out[:,:14],base[:,:14]) and torch.equal(out[:,15:],base[:,15:])
    g=torch.autograd.grad(out[0,14],(distance,spacing))
    assert all(x.item()==(.5 if scope else 1.) for x in g)
