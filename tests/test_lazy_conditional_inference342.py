"""Lazy single-row inference preserves reachable support and native likelihood."""
from copy import deepcopy
import pytest
import torch
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution, _DeferredTactic


def make(logits, masks, *, lazy, running=True):
    dist = SprintAttackDistribution((9, 3, 16))
    dist.lazy_conditional_inference = lazy
    dist.proba_distribution(logits).set_running([running] * logits.shape[0])
    dist.apply_masking(masks)
    return dist


def test_only_selected_conditional_is_built_and_rng_is_preserved():
    torch.manual_seed(342)
    logits = torch.randn(1, 28)
    mask = torch.zeros(1, 28, dtype=torch.bool)
    mask[:, [1, 9, 12, 14]] = True
    with torch.no_grad():
        eager = make(logits, mask, lazy=False, running=False)
        lazy = make(logits, mask, lazy=True, running=False)
        assert isinstance(lazy.blocked_tactic, _DeferredTactic)
        rng = torch.get_rng_state()
        expected = eager.sample(); after = torch.get_rng_state()
        torch.set_rng_state(rng)
        actual = lazy.sample()
        assert torch.equal(expected, actual) and torch.equal(after, torch.get_rng_state())
        torch.testing.assert_close(eager.log_prob(expected), lazy.log_prob(actual), atol=0, rtol=0)
        assert lazy.blocked_tactic._distribution is None
        # A different conditional still applies the original run restriction.
        lazy.set_running([True]); eager.set_running([True])
        d, s = torch.tensor([3]), torch.tensor([1])
        torch.testing.assert_close(eager._tactic_for(d,s).probs, lazy._tactic_for(d,s).probs, atol=0, rtol=0)
        assert lazy.blocked_tactic._distribution is not None
        assert lazy._tactic_for(d,s).probs[0,2] == 0


@pytest.mark.parametrize('underflow', [False, True])
def test_lazy_still_rejects_any_reachable_empty_branch(underflow):
    logits = torch.zeros(1,28)
    if underflow: logits[:,3] = -1e30
    mask = torch.zeros(1,28,dtype=torch.bool)
    mask[:,[1,3,9,14]] = True
    with torch.no_grad():
        dist = make(logits,mask,lazy=True)
        with pytest.raises(ValueError,match='reachable direction/sprint branch has no legal tactic'):
            dist.sample()


@pytest.mark.parametrize('batch', [1,2])
def test_gradients_never_use_lazy_branch(batch):
    logits = torch.randn(batch,28,requires_grad=True)
    dist = make(logits,torch.ones(batch,28,dtype=torch.bool),lazy=True,running=False)
    assert not dist.lazy_conditional_inference
    (-dist.log_prob(dist.sample()).mean() - .01*dist.entropy().mean()).backward()
    assert torch.isfinite(logits.grad).all()


def test_batch_inference_is_eager():
    with torch.no_grad():
        dist = make(torch.zeros(2,28),torch.ones(2,28,dtype=torch.bool),lazy=True)
        assert not dist.lazy_conditional_inference


def test_deferred_categorical_captures_guard_context_at_creation():
    with torch.no_grad():
        dist = make(torch.zeros(1,28),torch.ones(1,28,dtype=torch.bool),lazy=True)
        dist.guard_reset_mix = torch.tensor([.5])
        mask = torch.ones(1,16,dtype=torch.bool)
        deferred = dist._tactic_categorical(torch.zeros(1,16),mask,defer=True)
        dist.guard_reset_mix = torch.tensor([0.])
        assert deferred.probs[0,10] > .5
