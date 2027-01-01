import numpy as np
import pytest
import torch
from pvpbot2.boundary_ppo import BoundaryMaskablePPO, DeferredBoundaryVecEnv
from scripts.verify_boundary_timeline import TimelineBackend
from pvpbot2.paired_rollout import OptimizerCoverage


def exercise(tmp_path, fault=None):
    torch.set_num_threads(1)
    backend=TimelineBackend(length=2)
    backend.paired_manifest={'paired_sampling':'mirror_paired_ppo_v1'}
    env=DeferredBoundaryVecEnv(backend, clock=lambda: backend.now)
    model=BoundaryMaskablePPO("MlpPolicy",env,n_steps=4,batch_size=4,n_epochs=1,gae_lambda=1.,
                            seed=3,device='cpu',interruption_dir=tmp_path/'interrupt')
    x=torch.tensor([[3.,2.,1.],[4.,2.,1.]],dtype=torch.float32)
    masks=np.array([[True]*6, [True,False]*3])
    with torch.no_grad():
        a,v,p=model.policy(x,action_masks=masks)
    v[1]=float('nan')
    rows=dict(obs=x.numpy(),seq=np.arange(2),actions=a.numpy(),masks=masks,
              rewards=np.array([0.,-2.],np.float32),values=v.numpy().flatten(),logp=p.numpy())
    meta=dict(source=dict(policy_version=model.boundary_policy_version),receipt='one',count=2)
    backend.paired_bouts=[(meta,rows)]
    late=(dict(receipt="late",source=meta["source"],count=0,rejected=True,reject_reason="observation_gap",
               invalid_timing={"reason":"observation_gap"}),None)
    if fault=='late':
        backend.paired_bouts=[late]
    if fault=='wrong':meta['source']['policy_version']+=1
    if fault=='gap':rows['seq'][1]+=1
    if fault=='logp':rows['logp'][0]-=.5
    if fault=='missing':backend.paired_bouts=[]
    try:
        model.learn(4)
        return model
    finally:
        env.close()


def test_two_real_disjoint_returns_and_native_gradient(tmp_path):
    m=exercise(tmp_path)
    assert m.num_timesteps==4
    np.testing.assert_allclose(m.rollout_buffer.returns.flatten(),[9.9,10.,-1.98,-2.],atol=1e-5)
    assert m.last_rollout_audit['paired']['optimizer_coverage']=={
        k:dict(unique=2,presentations=2) for k in ('host','peer')}


@pytest.mark.parametrize('fault',['wrong','gap','logp','missing','late'])
def test_refuse_unmatched_bouts(tmp_path,fault):
    with pytest.raises(ValueError):
        exercise(tmp_path,fault)


def test_kld_rejected_minibatch_does_not_count():
    class Buffer:
        buffer_size=4
        def _get_samples(self,i):return i
    buf=Buffer()
    counter=OptimizerCoverage(buf,2)
    buf._get_samples([1,3])
    counter.stepped()
    buf._get_samples([0,2])
    assert counter.report()=={k:dict(unique=1,presentations=1) for k in ('host','peer')}


def test_late_partner_bout_dropped_without_mixing_previous_or_next():
    from pvpbot2.paired_rollout import expand_bouts
    class Policy:
        def evaluate_actions(self,x,a,action_masks):
            return torch.ones((2,1)),torch.zeros(2),None
    meta=dict(receipt='A',source=dict(policy_version=2),count=2)
    arr=dict(seq=np.array([10,11]),masks=np.ones((2,6),bool),logp=np.zeros(2),
             values=np.ones(2),obs=np.zeros((2,3)),actions=np.zeros((2,3),int),rewards=np.array([0.,3.]))
    late=dict(meta,receipt='B',rejected=True,count=0,reject_reason='action_outside_observed_interval')
    parts=[(meta,arr),(late,None),(dict(meta,receipt='C'),arr)]
    joined=expand_bouts(parts,Policy(),'cpu',2)
    assert [x['episode_start'].item() for x in joined]==[True,False,True,False]
    assert [x['reward'].item() for x in joined]==[0,3,0,3]


def test_spacing_watch_excludes_exam_when_combined_count_larger_than_host(tmp_path):
    from scripts.desk import spacing_watch as watch
    import json
    rows=[dict(episode_id=name,steps=3,policy_version=4,terminal=True,truncated=False)
          for name in ['exam','train']]
    (tmp_path/'episodes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    batch=dict(policy_version=5,sampled_steps=6,rollout=dict(optimizer_completed=True,
        terminal_sample_id='train:38',paired=dict(host_steps=3,peer_steps=3)))
    (tmp_path/'run_summary.json').write_text(json.dumps(dict(training_batches=[batch])))
    completion=dict(attempts=[dict(completed_batches=1,run=str(tmp_path))])
    assert watch.optimized_games(completion,5)[1]==rows[1:]


def test_desk_binds_both_optimization_receipts_to_same_games():
    from pvpbot2.desk_metrics import frozen_pair_summary
    config=dict(frozen_model_opponent=dict(manifest_sha256="exam"),
                training_only_opponent_pair=dict(selection="paired_training_only",
                    versions=[88,120],alternate=dict(manifest_sha256="same")))
    paired=dict(host_steps=12,peer_steps=10,
        optimizer_coverage={k:dict(unique=8) for k in ('host','peer')},
        episodes=[dict(receipt='ok',host_episode='x',count=10,source=dict(policy_version=120))])
    one=dict(episode_id='x',opponent_arm_verified_sha='same',opponent_model_manifest_sha256='same',
             steps=12,policy_version=120,terminal=True,truncated=False)
    batch=dict(frozen_opponent_bouts=[one],sampled_steps=22,rollout=dict(paired=paired),policy_version=121)
    assert frozen_pair_summary(batch,config)['both_sampled']
    for key,value in [('opponent_arm_verified_sha','exam'),('episode_id','y'),('steps',22),('policy_version',88)]:
        with pytest.raises(ValueError):
            frozen_pair_summary(dict(batch,frozen_opponent_bouts=[dict(one,**{key:value})]),config)
    paired['optimizer_coverage']['peer']['unique']=0
    with pytest.raises(ValueError):
        frozen_pair_summary(batch,config)


def test_human_join_cannot_commit_foreign_labels(tmp_path,monkeypatch):
    from pvpbot2 import desk_human as h
    from types import SimpleNamespace
    target=tmp_path/'joint_candidate'
    co=SimpleNamespace(guard=lambda:None)
    monkeypatch.setattr(h.d,'legacy',lambda:SimpleNamespace(verify_checkpoint=lambda p:dict(
        policy_version=12,manifest_sha256='combined')))
    h.d.save(tmp_path/'human_partner/collection.json',{})
    source=tmp_path/'candidates/round'
    original=dict(checkpoint=str(source),version=11,manifest_sha256='ppo',steps=50)
    proof=dict(run=tmp_path.name,ppo_checkpoint=str(source),ppo_sha256='ppo',ppo_steps=50,
               demo_rows=22,actor_steps=1,metrics={},critic_unchanged=True,ppo_adam_unchanged=True)
    def check():
        h.d.save(target/'human_update.json',proof)
        h.d.save(target/'manifest.json',dict(manifest=dict(human_practice_update=proof)))
        return h.merge_demonstration(co,tmp_path,original,lambda **kw:None,tmp_path/'log')
    assert check()['version']==12
    assert original['version']==11
    proof['ppo_sha256']='wrong_branch'
    with pytest.raises(ValueError):
        check()
