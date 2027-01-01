"""Supervised adjustment of direction logits using recorded human movement choices."""
import argparse
from copy import deepcopy
import json
import math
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
from pvpbot2.model_migration import optimizer_state_hashes,parameter_hashes
from scripts.train_human_clone import dataset,sha


def movement_data(folder,normal,source,device):
    arrays,meta=dataset(folder,normal)
    if Path(meta['source_checkpoint']).resolve()!=source or meta['source_evidence'].get(str(source/'manifest.json'))!=sha(source/'manifest.json'):
        raise ValueError('movement demonstrations must match source')
    samples=next(Path(f) for f in meta['source_evidence'] if Path(f).name=='samples.jsonl')
    if sha(samples)!=meta['source_evidence'][str(samples)]:raise ValueError('human game capture changed')
    sources=desk.read(folder/'source_rows.json')
    index={(v['round'],v['sequence']):i for i,v in enumerate(sources)}
    pools={'all':{},'after_backroll':{}}
    previous=roll=None
    with samples.open(encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line);control=row['input'];own,opponent=row['slots'][:2]
            if control.get('human_capture_phase')!='human_combat' or not all(s['valid'] and s['animation_clock_observed'] for s in (own,opponent)):
                previous=roll=None;continue
            game=control['human_round'];now=row['read_ended']
            if previous is None or previous[0]!=game or not 0<now-previous[1]<=.10:roll=None
            previous=(game,now)
            a=(own['position_x'],own['position_z']);b=(opponent['position_x'],opponent['position_z'])
            distance=math.dist(a,b)
            if own['animation_internal_id']==27111:
                if roll is None or now-roll[1]>.10:roll=[distance,now]
                roll[1]=now
            i=index.get((game,row['sequence']))
            if i is None or arrays[2][i,:9].sum()<2:continue
            if sources[i]['at']!=now or sources[i]['action']!=arrays[1][i].tolist():raise ValueError('human observation/label mismatch')
            pools['all'].setdefault(game,[]).append(i)
            if roll and .04<=now-roll[1]<=2 and distance>=roll[0]+.5:
                pools['after_backroll'].setdefault(game,[]).append(i)
    if not all(pools.values()):raise ValueError('no physically observed retreat choices')
    return [torch.as_tensor(v,device=device) for v in arrays],pools


def direction_loss(policy,data,ids):
    # Compare real native joint probabilities with the demonstrated sprint
    # and tactic held fixed. Neither is supplied as a new policy feature.
    obs,actions,masks=[v[ids] for v in data]
    distribution=policy.get_distribution(obs,action_masks=masks)
    scores=[]
    for direction in range(9):
        alternative=actions.clone();alternative[:,0]=direction
        scores.append(distribution.log_prob(alternative))
    logits=torch.stack(scores,dim=-1)
    if not (logits.gather(1,actions[:,:1])>-1e5).all():raise ValueError('recorded direction outside support')
    return F.cross_entropy(logits,actions[:,0],reduction='none')


@torch.no_grad()
def measure(policy,data,pools):
    metrics={}
    for key,by_game in pools.items():
        metrics[key]={}
        for game,ids in by_game.items():
            loss=sum(direction_loss(policy,data,ids[i:i+128]).sum().item() for i in range(0,len(ids),128))
            metrics[key][game]={'choices':len(ids),'direction_NLL':loss/len(ids)}
    return metrics


def fit(source,folder,dest):
    if dest.exists():raise FileExistsError(dest)
    torch.set_num_threads(1);source=source.resolve(strict=True)
    gen={'scenario':np.random.default_rng(0)}
    model,meta,extra=load_checkpoint(source,env=None,device='auto',model_class=BoundaryMaskablePPO,generators=gen)
    policy=model.policy;policy.set_training_mode(False);normal=meta['normalization']['config']
    train,tr=movement_data(folder/'train',normal,source,policy.device)
    validation,va=movement_data(folder/'validation',normal,source,policy.device)
    if set(tr['all'])&set(va['all']):raise ValueError('game overlap')
    rng=capture_rng_state(gen);shuffle=np.random.default_rng(671241)
    before=measure(policy,validation,va)
    old=parameter_hashes(model);moments=optimizer_state_hashes(model)
    params=dict(policy.named_parameters());flags={n:v.requires_grad for n,v in params.items()}
    selected=['action_net.weight','action_net.bias']
    head=[params[n] for n in selected]
    saved=[p.detach().clone() for p in head]
    for n,p in params.items():p.requires_grad_(n in selected)
    # Use a separate optimizer so PPO's previous moments cannot move any
    # masked rows. Sprint, tactics, value and embeddings stay byte-identical.
    optimizer=torch.optim.Adam(head,lr=.00015)
    for _ in range(96):
        ids=[]
        for key,count in [('all',48),('after_backroll',16)]:
            games=list(tr[key].values())
            ids.extend(shuffle.choice(games[j]) for j in shuffle.integers(len(games),size=count))
        loss=direction_loss(policy,train,ids).mean()
        if not torch.isfinite(loss):raise ValueError('nonfinite direction loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        for p in head:p.grad[9:].zero_()
        torch.nn.utils.clip_grad_norm_(head,.5);optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for n,p in params.items():p.requires_grad_(flags[n])
    for p,original in zip(head,saved):
        if not torch.equal(p[9:],original[9:]):raise ValueError('non-direction tensor row changed')
    after=measure(policy,validation,va)
    final=parameter_hashes(model)
    if any(final[n]!=old[n] for n in old if n not in selected) or optimizer_state_hashes(model)!=moments:
        raise ValueError('protected parameters or native optimizer changed')
    improved=all(after[k][g]['direction_NLL']<v['direction_NLL'] for k,m in before.items() for g,v in m.items())
    report=dict(source=str(source),hash=sha(source/'manifest.json'),before=before,after=after,improved_every_game_and_group=improved,
                new_PPO=0,supervised_updates=96,trained='first nine original direction rows only',native_Adam_unchanged=True,
                real_games_train=list(tr['all']),whole_game_holdout=list(va['all']))
    desk.save(dest/'fit.json',report)
    if improved:
        model.boundary_policy_version+=1;v=model.boundary_policy_version
        if isinstance(extra,dict):extra['policy_version']=v
        manifest=deepcopy(meta['manifest'])
        manifest.update(policy_id=f'main_human_direction_v{v}',policy_version=v,learning_role='main',
                        status='requires_frozen_live_validation',movement_demonstrations=report)
        restore_rng_state(rng,gen)
        save_checkpoint(model,dest/'checkpoint',manifest=manifest,extra_state=extra,fixed_normalization=normal,generators=gen)
        other,_,_=load_checkpoint(dest/'checkpoint',env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
        assert parameter_hashes(other)==final and optimizer_state_hashes(other)==moments
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('source','folder','dest'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();fit(args.source,args.folder,args.dest)
