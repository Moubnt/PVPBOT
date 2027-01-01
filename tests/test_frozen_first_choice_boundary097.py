"""The extra frozen diagnostic must never delay a live action submission."""
from copy import deepcopy
import json
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.train_live import evaluate_frozen, frozen_first_choice_at_closed_boundary
from tests.test_evaluation_horizon import Backend, Env, Policy


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)


class ReusedArrayEnv(Env):
    def begin_next_episode(self,version):
        super().begin_next_episode(version)
        self.observation=np.array([[.25,-.5]],dtype=np.float32)
        self.mask=super().action_masks()
        self.tick=0
        return self.observation
    def action_masks(self):return self.mask
    def step(self,action):
        if self.fail_step:raise RuntimeError('fixture sampling failure')
        self.observation[:]=.9
        self.mask[0,13]=False
        self.tick+=1
        if self.tick<3:
            self.now+=.025
            return self.observation,np.array([0.]),np.array([False]),[{}]
        return super().step(action)


def run(tmp_path,fail=False):
    backend=Backend(.15)
    backend.output=tmp_path
    backend.frame_build_timing={'source_at':.1,'started_at':.11,'completed_at':.112}
    backend.step_build_timing={'source_sequence':1,'ledger_completed_at':.113}
    backend.local=SimpleNamespace(last_tick_timing={'sequence':1,'wait_next_seconds':.012})
    env=ReusedArrayEnv(backend,fail_step=fail)
    seen=[]
    class CheckedPolicy(Policy):
        def get_distribution(self,observation,**kwargs):
            assert not backend.active and env.waiting_for_begin
            seen.append((observation.clone(),kwargs['action_masks'].copy(),env.tick))
            return super().get_distribution(observation,**kwargs)
    model=SimpleNamespace(policy=CheckedPolicy(),device=torch.device('cpu'),_n_updates=0,boundary_policy_version=7)
    def evaluate():return evaluate_frozen(model,env,backend,kinds=('model',),episodes=1,seed=31,
        deterministic=False,rhythm_period=.4,rhythm_jitter=.1,stop_file=tmp_path/'STOP')
    if fail:
        with pytest.raises(RuntimeError,match='fixture sampling failure'):evaluate()
        return seen,json.loads((tmp_path/'frozen_inference_timing.json').read_text())
    return seen,evaluate(),json.loads((tmp_path/'frozen_inference_timing.json').read_text())


def test_only_closed_episode_computes_original_choice_and_arrays_are_owned(tmp_path):
    seen,result,timing=run(tmp_path)
    assert len(seen)==1 and seen[0][2]==3
    np.testing.assert_array_equal(seen[0][0].numpy(),[[.25,-.5]])
    assert seen[0][1][0,13]  # The environment reused/mutated its original mask.
    choice=result[0]['rows'][0]['first_choice']
    assert choice['model_tactic_probabilities']==[.5,.5,0.,0.]
    assert choice['sampled_action_log_probability']==pytest.approx(-.69314718)
    assert result[0]['rows'][0]['tactic_requests']==[3,0,0,0]
    assert 'first_choice_diagnostic' not in timing['timing']['stage_totals']
    assert timing['first_choice_diagnostics'][0]['boundary']=='completed_episode'
    assert timing['last_source_pipeline_on_failure'] is None


def test_interruption_keeps_capture_without_extra_forward(tmp_path):
    seen,timing=run(tmp_path,fail=True)
    assert seen==[]
    pending=timing['first_choice_diagnostics'][0]
    assert pending['boundary']=='interrupted_diagnostic_not_computed'
    assert pending['captured_first_choice']['observation']==[[.25,-.5]]
    assert pending['captured_first_choice']['action']==[0,0,0]
    pipeline=timing['last_source_pipeline_on_failure']
    assert pipeline['frame_build']['source_at']==.1
    assert pipeline['step_build']['source_sequence']==1
    assert pipeline['local_tick']['wait_next_seconds']==.012


def test_boundary_helper_rejects_active_battle_and_preserves_rng():
    backend=Backend(.15)
    env=Env(backend)
    captured=dict(observation=np.zeros((1,2),np.float32),masks=env.action_masks(),
                  action=np.array([0,0,0]),log_probability=-.5)
    class DrawingPolicy(Policy):
        def get_distribution(self,*args,**kwargs):
            random.random();np.random.random();torch.rand(1);backend.rng.random()
            return super().get_distribution(*args,**kwargs)
    policy=DrawingPolicy()
    backend.active=True
    with pytest.raises(RuntimeError,match='closed battle boundary'):
        frozen_first_choice_at_closed_boundary(policy,'cpu',captured,env=env,backend=backend,kind='model',deterministic=False)
    backend.active=False
    py=random.getstate();npstate=pickle.dumps(np.random.get_state());cpu=torch.get_rng_state().clone()
    scenario=deepcopy(backend.rng.bit_generator.state)
    frozen_first_choice_at_closed_boundary(policy,'cpu',captured,env=env,backend=backend,kind='model',deterministic=False)
    assert py==random.getstate() and npstate==pickle.dumps(np.random.get_state())
    assert torch.equal(cpu,torch.get_rng_state()) and scenario==backend.rng.bit_generator.state
