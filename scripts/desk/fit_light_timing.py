"""Fit only the existing spacing/timing R1 head to physical human R1 versus wait choices."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2 import training_desk as desk
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import capture_rng_state,load_checkpoint,restore_rng_state,save_checkpoint
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes
from scripts.train_human_clone import dataset,sha
from scripts.desk.human_roll_focus import groups,add_outside_choices


def odds(policy,data,indices):
    obs,actions,masks=[v[indices] for v in data]
    distribution=policy.get_distribution(obs,action_masks=masks)
    a=actions.clone()
    a[:,2]=0
    wait=distribution.log_prob(a)
    a=a.clone()
    a[:,2]=2
    light=distribution.log_prob(a)
    return light-wait,(wait>-1e5)&(light>-1e5)


def split(policy,folder,normal,source):
    arrays,meta=dataset(folder,normal)
    if Path(meta['source_checkpoint']).resolve()!=source or meta['source_evidence'].get(str(source/'manifest.json'))!=sha(source/'manifest.json'):
        raise ValueError('rebuild split for this source checkpoint')
    labels=groups(folder,arrays,meta)
    add_outside_choices(folder,arrays,meta,labels)
    data=[torch.as_tensor(x,device=policy.device) for x in arrays]
    _,actions,masks=arrays
    rows=desk.read(folder/'source_rows.json')
    known=np.zeros(len(rows),dtype=bool)
    possible=np.flatnonzero(masks[:,12]&masks[:,14]&np.isin(actions[:,2],[0,2]))
    with torch.no_grad():
        for i in range(0,len(possible),128):
            ids=possible[i:i+128]
            _,valid=odds(policy,data,ids)
            known[ids]=valid.cpu().numpy()
    pools={name:{} for name in ('wait','light','outside_wait','recovery_light')}
    last={}
    for i in np.flatnonzero(known):
        row=rows[i];game=row['round']
        if actions[i,2]==0:
            if row['at']-last.get(game,-1e10)<.15:continue
            last[game]=row['at'];name='wait'
        else:
            if not (row.get('proof') or {}).get('actual_animation'):continue
            name='light'
        pools[name].setdefault(game,[]).append(i)
    for name in ('outside_wait','recovery_light'):
        for game,items in labels[name].items():
            ids=[i for i in items if known[i]]
            if ids:pools[name][game]=ids
    if not all(pools.values()):raise ValueError('missing human choice type')
    return data,pools


@torch.no_grad()
def metrics(policy,data,pools):
    result={}
    for name,games in pools.items():
        losses=[]
        for indices in games.values():
            parts=[]
            for i in range(0,len(indices),128):
                ids=indices[i:i+128]
                logit,valid=odds(policy,data,ids)
                if not valid.all():raise ValueError('conditional support changed')
                parts.extend(F.binary_cross_entropy_with_logits(logit,(data[1][ids,2]==2).float(),reduction='none').cpu().tolist())
            losses.append(float(np.mean(parts)))
        result[name]=dict(games=len(games),choices=sum(map(len,games.values())),loss=float(np.mean(losses)))
    return result


def fit(source,demo,out):
    if out.exists():raise FileExistsError(out)
    source=source.resolve(strict=True);torch.set_num_threads(1)
    generators={'scenario':np.random.default_rng(0)}
    model,meta,extra=load_checkpoint(source,env=None,device='auto',model_class=BoundaryMaskablePPO,generators=generators)
    rng=capture_rng_state(generators)
    policy=model.policy;policy.set_training_mode(False)
    normal=meta['normalization']['config']
    training,tr=split(policy,demo/'train',normal,source)
    validation,va=split(policy,demo/'validation',normal,source)
    if set(tr['wait'])&set(va['wait']):raise ValueError('overlapping games')
    before=metrics(policy,validation,va)
    params=dict(policy.named_parameters())
    flags={n:p.requires_grad for n,p in params.items()}
    before_parameters=parameter_hashes(model);before_optimizer=optimizer_state_hashes(model)
    optimizer=policy.optimizer;rates=[g['lr'] for g in optimizer.param_groups]
    for group in optimizer.param_groups:group['lr']=.0005
    names={n for n in params if n.startswith('spacing_light_readout.net.')}
    if len(names)!=4:raise ValueError('expected existing spacing readout')
    for n,p in params.items():p.requires_grad_(n in names)
    generator=np.random.default_rng(1414)
    # Fixed budget and equal mass to R1 and wait. Give real recovery/outside
    # encounters one quarter of the draws; never label an unobserved action.
    for _ in range(128):
        ids=[]
        for name,count in [('wait',48),('light',48),('outside_wait',16),('recovery_light',16)]:
            games=list(tr[name].values())
            ids.extend(generator.choice(games[j]) for j in generator.integers(len(games),size=count))
        logit,valid=odds(policy,training,ids)
        if not valid.all():raise ValueError('lost conditional support')
        loss=F.binary_cross_entropy_with_logits(logit,(training[1][ids,2]==2).float())
        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_([params[n] for n in names],.5);optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for group,lr in zip(optimizer.param_groups,rates):group['lr']=lr
    for n,p in params.items():p.requires_grad_(flags[n])
    after_parameters=parameter_hashes(model);after_optimizer=optimizer_state_hashes(model)
    for n in set(params)-names:
        if before_parameters[n]!=after_parameters[n] or before_optimizer['state'].get(n)!=after_optimizer['state'].get(n):
            raise RuntimeError('unrelated parameters or optimizer state changed')
    after=metrics(policy,validation,va)
    improved=all(after[n]['loss']<before[n]['loss'] for n in before)
    report=dict(source=str(source),source_sha256=sha(source/'manifest.json'),demonstrations=str(demo),
                before=before,after=after,improved_all_four=improved,new_PPO=0,BC_updates=128,
                scope=sorted(names),budget='fixed 128 minibatches, whole-game holdout')
    desk.save(out/'fit.json',report)
    if improved:
        manifest=deepcopy(meta['manifest'])
        version=model.boundary_policy_version+1;model.boundary_policy_version=version
        if isinstance(extra,dict):extra['policy_version']=version
        manifest.update(policy_id=f'main_light_timing_BC_v{version}',policy_version=version,light_timing_fit=report,
                        status='requires_frozen_live_validation',learning_role='main')
        restore_rng_state(rng,generators)
        save_checkpoint(model,out/'checkpoint',manifest=manifest,extra_state=extra,fixed_normalization=normal,generators=generators)
        restored,_,_=load_checkpoint(out/'checkpoint',env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
        if parameter_hashes(restored)!=after_parameters or optimizer_state_hashes(restored)!=after_optimizer:
            raise RuntimeError('checkpoint round trip mismatch')
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('source','demo','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();fit(args.source,args.demo,args.out)
