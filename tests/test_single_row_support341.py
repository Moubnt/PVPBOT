"""Sparse live masks retain every reachable conditional-action restriction."""
import pytest
import torch

from pvpbot2.sprint_attack_distribution import SprintAttackDistribution


def make_distribution(directions, sprints, *, running=True, batch=1):
    logits = torch.zeros(batch, 16)
    dist = SprintAttackDistribution().proba_distribution(logits).set_running([running] * batch)
    masks = torch.zeros(batch, 16, dtype=torch.bool)
    masks[:, directions] = True
    masks[:, [9 + s for s in sprints]] = True
    masks[:, 14] = True  # Light, subject to the original conditional run gate.
    dist.apply_masking(masks)
    return dist


def test_single_legal_running_light_checks_one_branch_and_keeps_native_sample(monkeypatch):
    dist = make_distribution([1], [0])
    checked = []
    original = dist._empty_tactic_for

    def observe(directions, sprints):
        checked.append((directions.item(), sprints.item()))
        return original(directions, sprints)

    monkeypatch.setattr(dist, '_empty_tactic_for', observe)
    assert dist.sample().tolist() == [[1, 0, 2]]
    assert dist.log_prob(torch.tensor([[1, 0, 2]])).item() == 0
    assert checked == [(1, 0)]


@pytest.mark.parametrize('batch', [1, 2])
@pytest.mark.parametrize('directions', [[0], [1, 2]])
def test_any_reachable_forbidden_attack_still_rejected(batch, directions):
    dist = make_distribution(directions, [0, 1, 2], batch=batch)
    with pytest.raises(ValueError, match='reachable direction/sprint branch has no legal tactic'):
        dist.sample()


def test_underflowed_probability_does_not_hide_allowed_but_invalid_direction():
    logits = torch.zeros(1, 16)
    logits[:, 2] = -1e30
    dist = SprintAttackDistribution().proba_distribution(logits).set_running([True])
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[:, [1, 2, 9, 14]] = True
    dist.apply_masking(mask)
    assert dist.distributions[0].probs[0, 2] == 0
    with pytest.raises(ValueError, match='reachable direction/sprint branch has no legal tactic'):
        dist.sample()


def test_single_row_without_explicit_mask_still_checks_unrestricted_support():
    dist = make_distribution([1], [0])
    dist.distributions[0].apply_masking(None)
    with pytest.raises(ValueError, match='reachable direction/sprint branch has no legal tactic'):
        dist.sample()


def test_cross_row_masks_do_not_create_a_fake_reachable_branch():
    dist = make_distribution([1], [0], batch=2)
    dist.set_running([True, False])
    mask = torch.zeros(2, 16, dtype=torch.bool)
    mask[0, [1, 9, 14]] = True
    mask[1, [2, 11, 14]] = True
    dist.apply_masking(mask)
    assert dist.sample().tolist() == [[1, 0, 2], [2, 2, 2]]
