import torch
from scripts.train_human_clone import tactic_probabilities, train
import pytest


def test_wrapped_joint_probability_conditions_on_demonstrated_movement():
    class Joint:
        def log_prob(self,actions):
            p=torch.tensor([[.1,.2,.7],[.5,.4,.1]])
            return p[torch.arange(len(actions)),actions[:,2]].log()+torch.tensor([.3,.8]).log()
    actions=torch.tensor([[1,0,0],[4,1,2]])
    assert torch.allclose(tactic_probabilities(Joint(),actions,3),torch.tensor([[.1,.2,.7],[.5,.4,.1]]))


def test_main_conservative_limit_is_checked_before_cuda_or_file_io(tmp_path):
    for kw in [dict(epochs=3,lr=.000025),dict(epochs=2,lr=.0001),dict(epochs=2,lr=.000025,event_weight=4)]:
        with pytest.raises(ValueError,match='two small unweighted epochs'):
            train(tmp_path/'source',tmp_path/'data',tmp_path/'new',learning_role='main',**kw)
