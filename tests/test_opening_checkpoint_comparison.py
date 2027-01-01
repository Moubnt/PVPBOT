import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / 'runs/analysis/full_tactics_001/new_module_exploration013_audit/compare_checkpoints.py'
spec = importlib.util.spec_from_file_location('opening_checkpoint_comparison', SCRIPT)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ConditionalFixture:
    def __init__(self, extra_shift=0.):
        pd = torch.zeros((1, 9), dtype=torch.float64)
        pd[0, 0], pd[0, 1] = .75, .25
        ps = torch.tensor([[.4, .6, 0.]], dtype=torch.float64)
        self.distributions = [SimpleNamespace(probs=pd), SimpleNamespace(probs=ps)]
        self.extra_shift = extra_shift

    def _tactic_for(self, directions, sprints):
        logits = torch.full((1, 15), -20., dtype=torch.float64)
        # Deliberate dependency makes multiplying marginal None by W/Hold wrong.
        logits[0, 0] = 2. if int(directions[0]) == 1 and int(sprints[0]) == 1 else -2.
        logits[0, 1:3] = torch.tensor([0., 1.])
        logits[0, 3:] += self.extra_shift
        return torch.distributions.Categorical(logits=logits)


def test_joint_probability_integrates_conditional_tactic_instead_of_multiplying_marginals():
    fixture = ConditionalFixture()
    result = comparison.distribution_probabilities(fixture)
    conditional_none = fixture._tactic_for(torch.tensor([1]), torch.tensor([1])).probs[0, 0].item()
    assert result['joint_W_hold_None'][0] == pytest.approx(.25*.6*conditional_none)
    assert result['joint_W_hold_None'][0] != pytest.approx(.25*.6*result['tactic_marginal'][0, 0])
    np.testing.assert_allclose(result['tactic_marginal'].sum(axis=1), 1.)
    assert comparison.js_mean(result['direction'], result['direction']) == 0.


def test_old_three_comparison_ignores_heavy_and_new_slot_mass():
    initial = comparison.distribution_probabilities(ConditionalFixture())
    shifted = comparison.distribution_probabilities(ConditionalFixture(extra_shift=30.))
    assert initial['tactic_marginal'][0, :3].sum() > .9
    assert shifted['tactic_marginal'][0, :3].sum() < .01
    np.testing.assert_allclose(initial['old3_conditional_marginal'], shifted['old3_conditional_marginal'], atol=1e-14)
    assert comparison.js_mean(initial['tactic_marginal'], shifted['tactic_marginal']) > .5
    assert comparison.js_mean(initial['old3_conditional_marginal'], shifted['old3_conditional_marginal']) < 1e-14


def test_old_three_relative_statistic_preserves_exact_masked_zero():
    class MaskedRollFixture(ConditionalFixture):
        def _tactic_for(self, directions, sprints):
            probabilities = super()._tactic_for(directions, sprints).probs.clone()
            probabilities[:, 1] = 0.
            return torch.distributions.Categorical(probs=probabilities)
    result = comparison.distribution_probabilities(MaskedRollFixture())
    assert result['tactic_marginal'][0, 1] == 0.
    assert result['old3_conditional_marginal'][0, 1] == 0.


def test_missing_candidate_is_immediate_and_does_not_load_or_create_output(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, 'ROOT', tmp_path)
    source = tmp_path/'runs/source'
    source.mkdir(parents=True)
    def unexpected_load():
        raise AssertionError('No model or observation load before checkpoint existence validation')
    monkeypatch.setattr(comparison, 'load_fixed_inputs', unexpected_load)
    output = tmp_path/'runs/new_audit'
    with pytest.raises(FileNotFoundError, match='does not wait or poll'):
        comparison.main(['--source', str(source), '--candidate', str(tmp_path/'missing'), '--output', str(output)])
    assert not output.exists()
