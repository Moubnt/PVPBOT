"""Calibrate a frozen candidate on observed human R1/wait choices during attack or hitstun."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import load_checkpoint,save_checkpoint,capture_rng_state,restore_rng_state
from pvpbot2.light_choice_exploration import FollowupLightContext,configure_light_choice_exploration
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from scripts.train_human_clone import dataset,sha


def examples(folder,normal,scope,device,config_hash):
    (obs,actions,masks),info=dataset(folder,normal)
    bound=Path(info['source_checkpoint'])
    if desk.read(bound/'manifest.json')['manifest']['full_tactics_configuration']['sha256']!=config_hash:
        raise ValueError('demonstrated action contract differs from live source')
    rows=desk.read(folder/'source_rows.json')
    if len(rows)!=len(obs):raise ValueError('missing physical human sources')
    obs=torch.as_tensor(obs,device=device)
    selected=scope(obs).cpu().numpy() & masks[:,12] & masks[:,14] & np.isin(actions[:,2],[0,2])
    indices=np.flatnonzero(selected)
    if not len(indices):raise ValueError('no choices observed')
    return (obs[indices],torch.as_tensor(actions[indices],device=device),torch.as_tensor(masks[indices],device=device),
            np.array([rows[i]['round'] for i in indices]))


@torch.no_grad()
def measure(policy,data):
    obs,actions,masks,games=data
    probabilities=[];valid=[]
    for pos in range(0,len(obs),128):
        sl=slice(pos,pos+128)
        d=policy.get_distribution(obs[sl],action_masks=masks[sl])
        a=actions[sl].clone()
        a[:,2]=0;wait=d.log_prob(a).clone()
        a[:,2]=2;light=d.log_prob(a)
        valid.extend(((wait>-1e5)&(light>-1e5)).cpu().tolist())
        probabilities.extend(torch.sigmoid(light-wait).cpu().tolist())
    good=np.array(valid);p=np.clip(np.array(probabilities)[good],1e-8,1-1e-8)
    labels=(actions[:,2].cpu().numpy()[good]==2);games=games[good]
    if not len(games):raise ValueError('no jointly legal alternatives')
    loss=np.where(labels,-np.log(p),-np.log1p(-p))
    return dict(rows=len(p),games=len(set(games)),human_R1=int(labels.sum()),human_wait=int((~labels).sum()),
                mean_R1_given_wait=float(p[~labels].mean()),mean_R1_given_R1=float(p[labels].mean()) if labels.any() else None,
                NLL=float(np.mean([loss[games==g].mean() for g in set(games)])))


def fit(source,demonstrations,destination):
    if destination.exists():raise FileExistsError(destination)
    source=source.resolve(strict=True);out=destination/'checkpoint'
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    generators={'scenario':np.random.default_rng(0)}
    model,meta,extra=load_checkpoint(source,env=None,device=device,model_class=BoundaryMaskablePPO,generators=generators)
    rng=capture_rng_state(generators);policy=model.policy;policy.set_training_mode(False)
    state=parameter_hashes(model),optimizer_state_hashes(model)
    manifest=deepcopy(meta['manifest']);normal=meta['normalization']['config']
    normal_config_hash=manifest['full_tactics_configuration']['sha256']
    original=deepcopy(policy.light_choice_exploration)
    if original.get('scope')!='all_light_readouts_v1' or original.get('followup'):raise ValueError('unsupported source calibration')
    scope=FollowupLightContext(policy.full_tactic_schema)
    training=examples(demonstrations/'train',normal,scope,device,normal_config_hash)
    validation=examples(demonstrations/'validation',normal,scope,device,normal_config_hash)
    if set(training[-1])&set(validation[-1]):raise ValueError('games overlap')
    old={name:measure(policy,data) for name,data in [('train',training),('validation',validation)]}
    grid=[]
    for temperature in (2.,4.,8.):
        for offset in (-1.,-2.,-3.,-4.):
            cfg=dict(original,followup=dict(temperature=temperature,offset=offset))
            configure_light_choice_exploration(model,cfg)
            grid.append(dict(config=cfg,train=measure(policy,training)))
    best=min(grid,key=lambda g:g['train']['NLL'])
    if best['train']['NLL']>=old['train']['NLL']:raise ValueError('no demonstrated calibration benefit')
    configure_light_choice_exploration(model,best['config'])
    newval=measure(policy,validation)
    if newval['NLL']>=old['validation']['NLL']:raise ValueError('held-out human choices did not improve')
    assert state==(parameter_hashes(model),optimizer_state_hashes(model))
    cfg=deepcopy(manifest['full_tactics_configuration']['config'])
    cfg['followup_light_calibration']=best['config']
    path=destination/'configuration.json';desk.save(path,cfg)
    report=dict(source=str(source),source_sha256=sha(source/'manifest.json'),demonstrations=str(demonstrations),
                old=old,selected=best,validation=newval,training_grid=grid,fit='mean binary NLL per physical training game',
                scope='own current observed ordinary thrust or hurt animation; other logits and legal actions unchanged',
                guard_reset_exploration=cfg['guard_reset_exploration'],new_PPO=0,policy_version=model.boundary_policy_version,
                tensors_optimizer_and_counters_preserved=True)
    manifest.update(followup_calibration=report,full_tactics_configuration=dict(path=str(path),sha256=sha(path),config=cfg))
    manifest['arguments']['full_tactics_config']=str(path)
    model._last_obs=None
    if getattr(model,'rollout_buffer',None) is not None:model.rollout_buffer.reset()
    restore_rng_state(rng,generators)
    save_checkpoint(model,out,manifest=manifest,extra_state=extra,fixed_normalization=normal,generators=generators)
    fresh,_,_=load_checkpoint(out,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    assert state==(parameter_hashes(fresh),optimizer_state_hashes(fresh))
    assert fresh.policy.light_choice_exploration==best['config'] and fresh._n_updates==model._n_updates
    desk.save(destination/'fit.json',report)
    print(json.dumps(dict(selected=best,validation=newval,previous=old)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','demonstrations','destination'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();fit(a.source,a.demonstrations.resolve(),a.destination.resolve())
