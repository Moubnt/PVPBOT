"""Finite GPU behavior cloning of physical demonstrations, using native policy probabilities.

PPO counters and critic stay unchanged. BC advances actor Adam only, separately
reported, and the resulting complete checkpoint can later continue native PPO.
"""
from pathlib import Path
from copy import deepcopy
import argparse, hashlib, json, math, sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.checkpoint import load_checkpoint,save_checkpoint,capture_rng_state,restore_rng_state
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dataset(folder,normalization):
    manifest=read(folder/'manifest.json');archive=folder/'dataset.npz'
    if manifest['dataset_sha256']!=sha(archive) or manifest['schema']!=normalization['schema'] or manifest['action_dimensions']!=normalization['action_dimensions']:
        raise ValueError('demonstration hash/schema/actions mismatch')
    if not manifest.get('demonstration_not_ppo') or not manifest.get('trusted_labels') or not manifest.get('split_by_whole_game'):
        raise ValueError('causal whole-game dataset provenance required')
    with np.load(archive,allow_pickle=False) as f: arrays=[f[k] for k in ['obs','actions','masks']]
    obs,actions,masks=arrays;dims=normalization['action_dimensions'];n=len(obs)
    if not n or obs.shape!=(n,normalization['schema']['flat_shape'][0]) or actions.shape!=(n,3) or masks.shape!=(n,sum(dims)) or not np.isfinite(obs).all():raise ValueError('dataset shape/finite error')
    offset=0
    for i,size in enumerate(dims):
        if not ((actions[:,i]>=0)&(actions[:,i]<size)).all() or not masks[np.arange(n),offset+actions[:,i]].all():raise ValueError('illegal marginal label')
        offset+=size
    return arrays,manifest

def tactic_probabilities(distribution, actions, count):
    # Exploration wrappers expose the full joint distribution, not the private
    # conditional helper. Sum that actual joint support, including its mixture.
    if hasattr(distribution,'_tactic_for'):
        return distribution._tactic_for(actions[:,0],actions[:,1]).probs
    logps=[]
    for tactic in range(count):
        probe=actions.clone();probe[:,2]=tactic
        logps.append(distribution.log_prob(probe))
    return torch.softmax(torch.stack(logps,dim=1),dim=1)


def measure(policy,data,batch=256,event_weight=1.):
    loss=correct=light_on_wait=wait_n=weighted=weight_sum=0
    by_tactic={}
    with torch.no_grad():
        for lo in range(0,len(data[0]),batch):
            obs,actions,masks=[x[lo:lo+batch] for x in data]
            d=policy.get_distribution(obs,action_masks=masks);lp=d.log_prob(actions)
            if not torch.isfinite(lp).all() or lp.min() < -1e5:raise ValueError('demonstration outside actual conditional policy support')
            loss-=lp.sum().item();pred=d.get_actions(deterministic=True);correct+=(pred==actions).all(1).sum().item()
            weights=torch.where(actions[:,2]!=0,event_weight,1.)
            weighted+=(-lp*weights).sum().item();weight_sum+=weights.sum().item()
            probabilities=tactic_probabilities(d,actions,masks.shape[1]-12)
            for tactic in actions[:,2].unique().tolist():
                select=actions[:,2]==tactic
                record=by_tactic.setdefault(str(tactic),dict(count=0,probability_sum=0.))
                record['count']+=int(select.sum())
                record['probability_sum']+=probabilities[select,tactic].sum().item()
            # Given the demonstrated direction/sprint, actual native Light probability.
            wait=(actions[:,2]==0)&masks[:,14]
            if wait.any():
                light_on_wait+=probabilities[wait,2].sum().item();wait_n+=wait.sum().item()
    return dict(joint_NLL=loss/len(data[0]),event_weighted_NLL=weighted/weight_sum,
        per_tactic={k:dict(count=v['count'],mean_target_probability=v['probability_sum']/v['count']) for k,v in by_tactic.items()},joint_accuracy=correct/len(data[0]),
        mean_conditional_Light_on_human_wait=light_on_wait/max(1,wait_n),human_wait_with_Light_available=wait_n)

def focus_metrics(policy,data,categories):
    result={}
    with torch.no_grad():
        for label,by_game in categories.items():
            per_game=[]
            for indices in by_game.values():
                scores=[]
                for start in range(0,len(indices),128):
                    obs,actions,masks=[value[indices[start:start+128]] for value in data]
                    d=policy.get_distribution(obs,action_masks=masks)
                    p=tactic_probabilities(d,actions,masks.shape[1]-12)
                    scores.extend(p.gather(1,actions[:,2,None]).flatten().cpu().tolist())
                per_game.append(float(np.mean(-np.log(np.maximum(scores,1e-30)))))
            result[label]=dict(games=len(by_game),choices=sum(map(len,by_game.values())),
                               game_mean_conditional_NLL=float(np.mean(per_game)))
    return result


def train(source,data_root,output,epochs=32,lr=.0001,seed=936336,event_weight=1.,learning_role='human_clone',roll_focus=False,wait_index=None,outside_focus=False):
    if output.exists():raise FileExistsError(output)
    if learning_role not in ('human_clone','main'):raise ValueError('unknown supervised learning role')
    if outside_focus and (not roll_focus or wait_index):raise ValueError('outside choices require a separate focused run')
    if wait_index and not roll_focus:raise ValueError('ranked choices require the targeted experiment')
    if learning_role=='main' and (epochs>(8 if wait_index else 2) or lr>.000025 or event_weight!=1.):
        limit='eight ranked epochs' if wait_index else 'two small unweighted epochs'
        raise ValueError(f'main actor transfer permits at most {limit}, lr <= 0.000025, event_weight = 1')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    source_digest=sha(source/'manifest.json');gen={'scenario':np.random.default_rng(0)}
    model,meta,extra=load_checkpoint(source,env=None,device='cuda',model_class=BoundaryMaskablePPO,generators=gen)
    normal=meta['normalization']['config'];train_data,train_meta=dataset(data_root/'train',normal);val_data,val_meta=dataset(data_root/'validation',normal)
    if learning_role=='main':
        for split in (train_meta,val_meta):
            bound=Path(split['source_checkpoint'])
            if bound.resolve()!=source.resolve() or split['source_evidence'].get(str(bound/'manifest.json'))!=source_digest:
                raise ValueError('main demonstrations must be rebuilt under this exact main action contract')
    if train_meta['dataset_sha256']==val_meta['dataset_sha256']:raise ValueError('validation must be separate games')
    if roll_focus:
        from scripts.desk.human_roll_focus import groups,epoch_order,add_contested_choices,sampling_mix
        if learning_role!='main':raise ValueError('targeted experiment requires a main source')
        train_groups=groups(data_root/'train',train_data,train_meta)
        val_groups=groups(data_root/'validation',val_data,val_meta)
        if outside_focus:
            from scripts.desk.human_roll_focus import add_outside_choices
            add_outside_choices(data_root/'train',train_data,train_meta,train_groups)
            add_outside_choices(data_root/'validation',val_data,val_meta,val_groups)
        if wait_index:
            add_contested_choices(data_root/'train',train_data,train_groups,wait_index)
            add_contested_choices(data_root/'validation',val_data,val_groups,wait_index)
        train_games={k for by_game in train_groups.values() for k in by_game}
        val_games={k for by_game in val_groups.values() for k in by_game}
        if train_games & val_games:raise ValueError('overlap between whole-game splits')
    tensor=lambda values:[torch.as_tensor(x,device='cuda') for x in values]
    training,validation=tensor(train_data),tensor(val_data)
    policy=model.policy;policy.set_training_mode(False)
    parameters=dict(policy.named_parameters());before=parameter_hashes(model);before_adam=optimizer_state_hashes(model)
    original_flags={n:p.requires_grad for n,p in parameters.items()}
    # Separate actor networks/readouts; shared embedding and every value path
    # are protected to preserve the source critic exactly for future PPO.
    names=[n for n in parameters if 'value' not in n and 'animation_embedding' not in n and original_flags[n]]
    for n,p in parameters.items():p.requires_grad_(n in names)
    optimizer=policy.optimizer;saved_lr=[g['lr'] for g in optimizer.param_groups]
    for group in optimizer.param_groups:group['lr']=lr
    sampling_rng=capture_rng_state(gen);shuffle=np.random.default_rng(seed)
    counters=(model.num_timesteps,model._n_updates,model._episode_num)
    def metrics_for(data):
        result=measure(policy,data,event_weight=event_weight)
        if roll_focus:
            result['roll_focus']=focus_metrics(policy,data,train_groups if data is training else val_groups)
        return result
    initial=dict(train=metrics_for(training),validation=metrics_for(validation));history=[]
    best=None;best_loss=math.inf;updates=0;patience=0
    for epoch in range(1,epochs+1):
        order=(epoch_order(len(training[0]),train_groups,shuffle) if roll_focus else shuffle.permutation(len(training[0])))
        for start in range(0,len(order),128):
            ids=order[start:start+128];obs,actions,masks=[x[ids] for x in training]
            d=policy.get_distribution(obs,action_masks=masks)
            weights=torch.where(actions[:,2]!=0,event_weight,1.)
            loss=(-d.log_prob(actions)*weights).sum()/weights.sum()
            if not torch.isfinite(loss) or loss.item()>1e5:raise ValueError('invalid native BC loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([parameters[n] for n in names],.5);optimizer.step();updates+=1
        metrics=dict(epoch=epoch,BC_Adam_updates=updates,train=metrics_for(training),validation=metrics_for(validation));history.append(metrics)
        score=metrics['validation']['event_weighted_NLL']
        if roll_focus:
            focused=metrics['validation']['roll_focus']
            mixture=sampling_mix(train_groups); ordinary=1-sum(mixture.values())
            weights=[(label,w) for label,w in mixture.items()
                     if label in focused]
            score=(ordinary*score+sum(w*focused[label]['game_mean_conditional_NLL'] for label,w in weights))/(ordinary+sum(w for _,w in weights))
        print(json.dumps(metrics),flush=True)
        if score<best_loss-1e-4:
            best_loss=score;patience=0
            best=(deepcopy(policy.state_dict()),deepcopy(optimizer.state_dict()),epoch,updates)
        else:patience+=1
        if epoch>=12 and patience>=6:break
    policy.load_state_dict(best[0]);optimizer.load_state_dict(best[1]);optimizer.zero_grad(set_to_none=True)
    for group,saved in zip(optimizer.param_groups,saved_lr):group['lr']=saved
    for n,p in parameters.items():p.requires_grad_(original_flags[n])
    after=parameter_hashes(model);adam=optimizer_state_hashes(model)
    protected=set(parameters)-set(names)
    assert all(after[n]==before[n] and adam['state'].get(n)==before_adam['state'].get(n) for n in protected)
    assert counters==(model.num_timesteps,model._n_updates,model._episode_num)
    version=model.boundary_policy_version+1;model.boundary_policy_version=version
    if isinstance(extra,dict):extra['policy_version']=version
    report=dict(method='native_masked_joint_behavior_cloning_not_PPO',source=str(source),source_manifest_sha256=source_digest,
        train_dataset=str(data_root/'train'),validation_dataset=str(data_root/'validation'),train_sha=train_meta['dataset_sha256'],validation_sha=val_meta['dataset_sha256'],
        initial=initial,final=dict(train=metrics_for(training),validation=metrics_for(validation)),history=history,event_weight=event_weight,
        selected_epoch=best[2],saved_BC_Adam_updates=best[3],attempted_BC_updates=updates,new_PPO=0,native_counters_unchanged=True,
        protected_critic_and_embedding_exact=True,trained_names=names,seed=seed,learning_rate=lr,learning_role=learning_role,
        limitation='Heldout games used for early stopping. Strength requires independent evaluation. Physical preinputs outside masks were rejected.')
    if roll_focus:
        report['focused_sampling_fractions']=sampling_mix(train_groups)
        if wait_index:report['ranked_wait_source']=dict(path=str(wait_index.resolve()),sha256=sha(wait_index))
        report['sampler_sha256']=sha(ROOT/'scripts/desk/human_roll_focus.py')
    manifest=deepcopy(meta['manifest']);manifest.update(policy_id=f'{learning_role}_human_BC_v{version}',policy_version=version,status='human_BC_candidate_requires_live_validation',
        human_clone_BC=report,learning_role=learning_role)
    restore_rng_state(sampling_rng,gen)
    save_checkpoint(model,output,manifest=manifest,extra_state=extra,fixed_normalization=normal,generators=gen)
    restored,_,_=load_checkpoint(output,env=None,device='cpu',model_class=BoundaryMaskablePPO,restore_rng=False)
    assert parameter_hashes(restored)==after and optimizer_state_hashes(restored)==adam
    assert sha(source/'manifest.json')==source_digest
    (output/'BC_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=32);p.add_argument('--learning-rate',type=float,default=.0001)
    p.add_argument('--event-weight',type=float,default=1.)
    p.add_argument('--roll-focus',action='store_true')
    p.add_argument('--outside-focus',action='store_true');p.add_argument('--wait-index',type=Path)
    p.add_argument('--learning-role',choices=['human_clone','main'],default='human_clone')
    a=p.parse_args()
    if not 1<=a.event_weight<=8:p.error('event weight must be in [1,8]')
    if not 1<=a.epochs<=64 or not 0<a.learning_rate<=.001:p.error('finite conservative BC limits required')
    r=train(a.source,a.dataset,a.output,a.epochs,a.learning_rate,event_weight=a.event_weight,learning_role=a.learning_role,roll_focus=a.roll_focus,wait_index=a.wait_index,outside_focus=a.outside_focus);print(json.dumps({k:r[k] for k in ['selected_epoch','saved_BC_Adam_updates','final']}))
