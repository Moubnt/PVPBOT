"""Native gamma override without policy forward, training, or device setup."""
from io import BytesIO
from types import SimpleNamespace
import hashlib
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from scripts.train_live import parser, _main, validate_gamma_override, apply_gamma_override
from tests.test_entropy_coef_override import UnusedEnv


def test_default_none_preserves_model_and_buffer_without_mutation():
    assert parser().parse_args([]).gamma is None
    assert parser().parse_args(['--gamma','1']).gamma==1.
    model=SimpleNamespace(gamma=.995,rollout_buffer=SimpleNamespace(gamma=.995))
    result=apply_gamma_override(model,None)
    assert model.gamma==model.rollout_buffer.gamma==.995
    assert result['before']==result['after'] and not result['enabled']
    assert result['source'] is None


@pytest.mark.parametrize('value',[0.,-.1,1.0001,float('nan'),float('inf'),-float('inf'),True,'.999'])
def test_invalid_gamma_rejected_before_any_model_or_backend_creation(value):
    with pytest.raises(ValueError,match='--gamma'):
        _main(SimpleNamespace(mode='train',gamma=value),runtime_metadata={})


@pytest.mark.parametrize('value',[.5,.995,.999,1.])
def test_valid_finite_discount_includes_undiscounted_limit(value):
    assert validate_gamma_override(value)==value


@pytest.mark.parametrize('override',[None,.999,1.])
def test_actual_model_buffer_checkpoint_and_nonzero_adam_are_preserved(tmp_path,monkeypatch,override):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    torch.set_num_threads(1)
    model=MaskablePPO('MlpPolicy',UnusedEnv(),device='cpu',seed=91,gamma=.995,gae_lambda=.97,
        n_steps=8,batch_size=8,policy_kwargs={'net_arch':{'pi':[8],'vf':[8]}})
    # Nonzero synthetic optimizer fixture; no learning/forward/environment call.
    for p in model.policy.parameters():
        model.policy.optimizer.state[p]={'step':torch.tensor(11.),
            'exp_avg':torch.full_like(p,.001),'exp_avg_sq':torch.full_like(p,.002)}
    source=save_checkpoint(model,tmp_path/'source',manifest={'fixture':'untrained_with_synthetic_Adam_state'})
    source_sha=hashlib.sha256((source/'model.zip').read_bytes()).hexdigest()
    restored,_,_=load_checkpoint(source,env=None,device='cpu',restore_rng=False)
    before_weights={k:v.detach().clone() for k,v in restored.policy.state_dict().items()}
    before_optimizer=BytesIO();torch.save(restored.policy.optimizer.state_dict(),before_optimizer)
    optimizer=restored.policy.optimizer
    rng=torch.get_rng_state().clone()
    counts=(restored.num_timesteps,restored._n_updates)
    settings=(restored.gae_lambda,restored.rollout_buffer.gae_lambda,restored.learning_rate,
              restored.ent_coef,restored.target_kl)
    result=apply_gamma_override(restored,override)
    expected=.995 if override is None else override
    assert restored.gamma==restored.rollout_buffer.gamma==expected
    assert result['after']=={'model':expected,'rollout_buffer':expected}
    assert optimizer is restored.policy.optimizer
    after_optimizer=BytesIO();torch.save(restored.policy.optimizer.state_dict(),after_optimizer)
    assert before_optimizer.getvalue()==after_optimizer.getvalue()
    assert torch.equal(rng,torch.get_rng_state())
    assert counts==(restored.num_timesteps,restored._n_updates)
    assert settings==(restored.gae_lambda,restored.rollout_buffer.gae_lambda,restored.learning_rate,
                      restored.ent_coef,restored.target_kl)
    for name,value in before_weights.items():assert torch.equal(value,restored.policy.state_dict()[name])
    candidate=save_checkpoint(restored,tmp_path/'candidate',manifest={'gamma_override':result,
        'native_credit_assignment':{'gamma':restored.gamma,'gae_lambda':restored.gae_lambda}})
    again,metadata,_=load_checkpoint(candidate,env=None,device='cpu',restore_rng=False)
    assert again.gamma==again.rollout_buffer.gamma==expected
    assert metadata['manifest']['native_credit_assignment']['gamma']==expected
    assert metadata['manifest']['gamma_override']==result
    assert not apply_gamma_override(again,None)['enabled']
    assert again.gamma==again.rollout_buffer.gamma==expected
    saved_optimizer=BytesIO();torch.save(again.policy.optimizer.state_dict(),saved_optimizer)
    assert saved_optimizer.getvalue()==before_optimizer.getvalue()
    assert hashlib.sha256((source/'model.zip').read_bytes()).hexdigest()==source_sha
