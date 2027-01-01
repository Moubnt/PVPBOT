"""Read a settled PPO batch and summarize the original advantages of close-range decisions."""
from collections import defaultdict
from pathlib import Path
import json
import math

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.buffers import RolloutBuffer

from pvpbot2 import training_desk as desk
from . import tactical_review as tactics


def training_choices(run):
    episodes = {}
    choices = {}
    mode = None
    with (run/'events.jsonl').open('rb') as stream:
        for line in stream:
            if b'"event": "execution_mode"' in line:
                mode = json.loads(line)['mode']
            elif mode == 'training':
                if b'"event": "episode_started"' in line:
                    event = json.loads(line)
                    episodes[event['episode_id']] = event['policy_version']
                elif b'"event": "full_tactic_decision"' in line:
                    event = json.loads(line)
                    mask = event.get('conditional_tactic_mask')
                    if mask and mask[0] and mask[2]:
                        choices[event['action_id']] = event['action'][2]
    return episodes, choices


def sample_distances(run, sample_ids):
    needed = {int(i.rsplit(':', 1)[1]):i for i in sample_ids}
    distances = {}
    for row in tactics.rows(run/'learner/samples.jsonl'):
        sample_id = needed.get(row['sequence'])
        if sample_id is None:
            continue
        sides = row['slots'][:2]
        xy = [(v['position_x'], v['position_z']) for v in sides if v['valid']]
        if len(xy) == 2 and all(isinstance(n,(float,int)) and math.isfinite(n) for point in xy for n in point):
            distances[sample_id] = math.dist(*xy)
    return distances


def advantages(rewards, values, gamma, lam):
    # Only fully observed death terminals enter here, so no time-limit bootstrap is needed.
    buf = RolloutBuffer(len(values), spaces.Box(-1., 1., (1,)), spaces.Discrete(1),
                        device='cpu', gamma=gamma, gae_lambda=lam)
    buf.rewards[:, 0] = rewards
    buf.values[:, 0] = values
    buf.episode_starts[0, 0] = 1
    buf.compute_returns_and_advantage(torch.zeros(1), np.ones(1, dtype=bool))
    return buf.advantages[:, 0]


def review(run):
    cfg = desk.read(run/'configuration.json')['native_credit_assignment']
    batches = desk.read(run/'run_summary.json')['training_batches']
    if len(batches) != 1 or not batches[0]['rollout'].get('optimizer_completed'):
        raise ValueError('需要一次已经结算的原生 PPO 更新')
    audit = batches[0]['rollout']
    episodes, choices = training_choices(run)
    games = defaultdict(list)
    for x in tactics.rows(run/'transitions.jsonl'):
        if x.get('event') != 'transition' or x['before']['episode_id'] not in episodes:
            continue
        before, action = x['before'], x['action']
        if not x['trainable'] or not action or action['policy_version'] != episodes[before['episode_id']]:
            raise ValueError('训练动作、版本或有效性不一致')
        choice = choices.get(action['action_id'])
        if choice is not None and choice != action['sampled_action'][2]:
            raise ValueError('条件决策与实际采样不一致')
        games[before['episode_id']].append((before['sample_id'], x['after']['sample_id'], x['reward'],
            action['value_estimate'], choice, before['enemy_animation_clock'], before['self_animation_clock'],
            x['outcome'], x['terminated'], x['truncated']))
    ordered = [g for rows in games.values() for g in rows]
    if (not ordered or len(ordered) != audit['actual_steps'] or ordered[-1][1] != audit['terminal_sample_id']
            or abs(sum(float(np.float32(r[2])) for r in ordered) - audit['raw_reward_sum']) > 1e-4):
        raise ValueError('动作数量、奖励总和或尾帧与 PPO 收到的批次不一致')
    distances = sample_distances(run,(r[0] for r in ordered if r[4] in (0,2)))
    by_game = []
    for episode, rows in games.items():
        if (rows[-1][9] or not rows[-1][8] or rows[-1][7] not in ('loss','win','simultaneous_death')):
            continue
        if any(a[1] != b[0] or a[8] or a[9] for a,b in zip(rows,rows[1:])):
            raise ValueError('试次中出现观察缺口或提前终止')
        raw = advantages([r[2] for r in rows],[r[3] for r in rows],cfg['gamma'],cfg['gae_lambda'])
        groups = defaultdict(list)
        for r,adv in zip(rows,raw):
            sample,choice,foe,own = r[0],r[4],r[5],r[6]
            if sample not in distances or choice not in (0,2) or not (own['observed'] and foe['observed']):
                continue
            dist = distances[sample]
            band = '近于2.5米' if dist<2.5 else '2.5至4米' if dist<4 else '4米及以外'
            theirs = tactics.classify(foe)[0] if tactics.attack(foe) else '无已知近战判定'
            ours = '自身攻击中' if tactics.attack(own) else '自身未处于已知近战攻击'
            groups[' / '.join((band,ours,theirs,'轻击请求' if choice==2 else '无新战术请求'))].append(float(adv))
        summary = {k:dict(steps=len(v),mean_advantage=float(np.mean(v)),positive_steps=sum(a>0 for a in v))
                   for k,v in sorted(groups.items())}
        by_game.append(dict(episode=episode,outcome=rows[-1][7],steps=len(rows),groups=summary))
    return dict(run=str(run.resolve()),policy_version=sorted(set(episodes.values())),batch_steps=len(ordered),
                gamma=cfg['gamma'],gae_lambda=cfg['gae_lambda'],games=by_game,episodes_seen=len(games),
                scope='只列完整死亡终局。轻击和无新战术请求在当时的条件掩码中均合法。分组为观察性的原始 GAE，包含实际方向、压跑及后续行动，不是反事实因果估计或小批次标准化后的梯度。')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=review(args.run)
    desk.save(args.output,result)
    print(result['policy_version'],result['batch_steps'],len(result['games']),flush=True)
