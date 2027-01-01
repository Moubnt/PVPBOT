import time
import torch
import pytest
from pvpbot2.boundary_ppo import BoundaryMaskablePPO, DeferredBoundaryVecEnv
from scripts.verify_boundary_timeline import TimelineBackend


@pytest.mark.parametrize("elapsed,expected", [(True, 2), (False, 4)])
def test_session_finishes_at_real_boundary_and_updates_once(tmp_path,elapsed,expected):
    torch.set_num_threads(1)
    backend=TimelineBackend(length=2)
    env=DeferredBoundaryVecEnv(backend, clock=lambda:backend.now)
    model=BoundaryMaskablePPO("MlpPolicy",env,n_steps=3,batch_size=3,n_epochs=1,
                              seed=22,device="cpu",interruption_dir=tmp_path/"interruptions")
    model.get_env().human_finish_at=time.time()+(-20 if elapsed else 300)
    model.learn(1,reset_num_timesteps=False)
    assert model.num_timesteps==expected
    assert model.boundary_policy_version==1
    assert model.last_rollout_audit["optimizer_completed"]
    assert model.last_rollout_audit["discarded_steps"]==0
    assert not backend.active and env.waiting_for_begin
    env.close()
