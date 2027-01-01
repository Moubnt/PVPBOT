from dataclasses import replace

import pytest
import torch

from pvpbot2.follow27_policy import Follow27
from pvpbot2.extend27_policy import Snapshot
from pvpbot2.space_table import Scene, RUN, RUN_H
from pvpbot2.space_policy import tactic_distribution


def test_prepare_requires_current_contact_and_held_advance():
    f = Follow27()
    keys = frozenset(('w', 'space'))
    s = Scene(1.4, RUN_H, 5204, 32.5, 14.)
    def signal(t, k=keys, height=0.):
        return f.features(Snapshot(t, height, k))[-2:]
    assert signal(s) == (1., 1.)
    assert signal(replace(s, our_f=28., enemy_f=10.)) == (1., 0.)
    assert signal(s, frozenset(('space',))) == (0., 0.)
    assert signal(replace(s, enemy=5214)) == (0., 0.)
    assert signal(s, height=.35) == (0., 0.)
    assert signal(replace(s, us=RUN, our_f=2., enemy_f=21.)) == (0., 1.)
    assert signal(replace(s, us=RUN, our_f=2., enemy_f=21., enemy=27032000)) == (0., 0.)
    assert signal(replace(s, us=RUN, our_f=5., enemy_f=0., enemy=27111)) == (0., 0.)
    assert not any(f.features(None))


@pytest.mark.parametrize('mix', [True, False])
def test_wait_exploration_keeps_legal_set_and_previous_mixture(mix):
    x = torch.zeros(6, 16)
    x[:, 2] = 10.
    x.requires_grad_()
    m = torch.zeros_like(x, dtype=torch.bool)
    m[:, [0, 2, 3]] = True
    m[1, 1] = True
    m[2, 10] = True
    m[3, 0] = False
    m[4, 2] = False
    s = torch.ones(6, dtype=torch.bool)
    delta = torch.zeros(6, 6)
    delta[:5, 5] = 1
    alpha = torch.full((6,), .3) if mix else None
    old = tactic_distribution(x, m, alpha, delta[:, :5], s)
    new = tactic_distribution(x, m, alpha, delta, s)
    assert torch.equal(new.probs[1:], old.probs[1:])
    assert torch.allclose(new.probs[:, 3:], old.probs[:, 3:], atol=1e-7)
    assert .17 < new.probs[0, 2] < .20
    assert new.probs[0, 0] > .80
    assert new.probs[~m].count_nonzero() == 0
    new.probs[0, 2].log().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0, 2] > 0 and x.grad[0, 0] < 0
