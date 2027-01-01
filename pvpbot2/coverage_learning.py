"""Small episodic policy for coverage-plan positioning; no online optimization.

Move diversity is scheduled independently. This learns only whether to retain
the current position, approach, or withdraw before that plan. It is not PPO,
nor a claim that the entire coverage script has become a learned combat actor.
"""
from copy import deepcopy
import math
import numpy as np

VERSION='coverage_position_reinforce_v1'
VARIANTS=('current_position','approach_3m','withdraw_4_25m')


def initial_policy(plans):
    return dict(schema=VERSION, version=0, plans=list(plans), variants=list(VARIANTS),
        # Three current-distance bins per categorical move plan.
        logits=np.tile(np.log([.75,.125,.125]),(len(plans),3,1)).tolist(),
        rounds_per_update=4, minimum_training_episodes=12,
        setup_seconds=.8, approach_m=3., withdraw_m=4.25)


def validate_policy(policy, plans):
    if policy.get('schema')!=VERSION or policy.get('plans')!=list(plans) or policy.get('variants')!=list(VARIANTS):
        raise ValueError('coverage learning schema/plans mismatch')
    logits=np.asarray(policy['logits'],dtype=np.float64)
    if logits.shape!=(len(plans),3,3) or not np.isfinite(logits).all():
        raise ValueError('coverage logits invalid')
    if not 0<=policy['setup_seconds']<=1. or policy['version']<0:
        raise ValueError('coverage learning bounds invalid')
    if (policy['approach_m'],policy['withdraw_m'])!=(3.,4.25):
        raise ValueError('unverified positioning variant')
    return logits


def sample(policy, plan, distance, rng):
    logits=validate_policy(policy,policy['plans'])
    if not math.isfinite(distance) or distance<0:raise ValueError('invalid observed distance')
    index=policy['plans'].index(plan)
    bucket=0 if distance<2.5 else (1 if distance<4.5 else 2)
    values=logits[index,bucket];probs=np.exp(values-values.max());probs/=probs.sum()
    variant=int(rng.choice(3,p=probs))
    return dict(policy_version=policy['version'],context=[index,bucket],variant=variant,
        probabilities=probs.tolist(),log_probability=float(np.log(probs[variant])),distance_m=distance)


def update(policy, episodes, *, optimizer_state=None, learning_rate=.05):
    """One GPU REINFORCE update on complete on-policy training episodes.

    Returns are opponent-perspective actual normalized HP, recomputed outside
    from the validated learner ledger. No healing, setup reward, win bonus or
    coverage reward is manufactured. Hold-out exams are explicitly rejected.
    """
    import torch
    logits=validate_policy(policy,policy['plans'])
    if len(episodes)<policy['minimum_training_episodes']:raise ValueError('too few complete coverage episodes')
    ids=[e['episode_id'] for e in episodes]
    if len(set(ids))!=len(ids):raise ValueError('duplicate episode')
    if any(e.get('mode')!='train' or e.get('complete') is not True or
           e.get('boundary_kind') not in ('death','time_limit') or not e.get('choices')
           or not math.isfinite(e['opponent_hp_return']) for e in episodes):
        raise ValueError('invalid/exam/incomplete coverage episode')
    if not torch.cuda.is_available():raise RuntimeError('coverage update requires authorized GPU')
    parameter=torch.nn.Parameter(torch.tensor(logits,dtype=torch.float32,device='cuda'))
    optimizer=torch.optim.Adam([parameter],lr=learning_rate)
    if optimizer_state is not None:optimizer.load_state_dict(optimizer_state)
    returns=[e['opponent_hp_return'] for e in episodes];total=sum(returns)
    terms=[]
    for episode,ret in zip(episodes,returns):
        # Leave-one-episode-out baseline does not use this episode's actions.
        advantage=ret-(total-ret)/(len(returns)-1)
        logps=[]
        for choice in episode['choices']:
            if choice['policy_version']!=policy['version']:raise ValueError('off-policy coverage choice')
            i,j=choice['context'];k=choice['variant']
            if not (0<=i<len(policy['plans']) and 0<=j<3 and 0<=k<3):raise ValueError('choice index')
            expected=np.exp(logits[i,j]-logits[i,j].max());expected/=expected.sum()
            if not np.allclose(choice['probabilities'],expected,atol=1e-7,rtol=0):raise ValueError('behavior probabilities changed')
            logps.append(torch.log_softmax(parameter[i,j],dim=-1)[k])
        terms.append(-float(advantage)*torch.stack(logps).sum())
    loss=torch.stack(terms).mean();optimizer.zero_grad();loss.backward()
    torch.nn.utils.clip_grad_norm_([parameter],1.);optimizer.step()
    new=deepcopy(policy);new['version']+=1;new['logits']=parameter.detach().cpu().tolist()
    return new,optimizer.state_dict(),dict(algorithm='episodic_REINFORCE',device='cuda',
        episodes=len(episodes),choices=sum(len(e['choices']) for e in episodes),
        mean_opponent_hp_return=float(np.mean(returns)),loss=float(loss.detach().cpu()),
        optimizer_steps=1,learner_PPO_updates=0,improvement_certified=False)
