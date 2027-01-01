"""Offline P0 mathematics/learning evidence, explicitly not game capability.

Run: .venv/Scripts/python.exe scripts/verify_delayed_feedback.py
This file never connects to a node or sends keyboard/mouse events.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pvpbot2.checkpoint import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint


class DelayedFeedbackEnv(gym.Env):
    """An observable synthetic cue and one decision, then five forced None steps.

    A request earns +1 for the positive cue, -1 for the negative cue, only at the
    final transition. Waiting earns 0. Cue is an artificial current observation,
    not a game feature or an opponent's future plan. Pending request stays visible.
    All intermediate and final transitions are retained in standard PPO.
    """
    action_space = gym.spaces.MultiDiscrete([9, 3, 2])
    observation_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)

    def __init__(self, delay: int = 6):
        super().__init__()
        self.delay = delay
        self.phase = 0
        self.cue = 1
        self.request = 0

    def _obs(self):
        return np.array([self.cue, self.phase / self.delay, self.request, float(self.phase == 0)], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.phase, self.request = 0, 0
        self.cue = int(self.np_random.choice([-1, 1])) if options is None or "cue" not in options else int(options["cue"])
        return self._obs(), {}

    def action_masks(self):
        return np.array([False] * 8 + [True] + [False, False, True] + [True, self.phase == 0], dtype=bool)

    def step(self, action):
        action = np.asarray(action, dtype=int)
        mask = self.action_masks()
        if not (mask[action[0]] and mask[9 + action[1]] and mask[12 + action[2]]):
            raise ValueError(f"Illegal unmasked action: {action.tolist()}")
        if self.phase == 0:
            self.request = int(action[2])
        self.phase += 1
        done = self.phase == self.delay
        reward = float(self.cue * self.request) if done else 0.0
        return self._obs(), reward, done, False, {"cue": self.cue, "request": self.request, "phase": self.phase}


def mathematical_checks():
    gamma = 0.99
    cases = [
        ("delayed_positive_terminal", [0, 0, 10], [0, 0, 0], 0, True, 1, [9.801, 9.9, 10]),
        ("delayed_negative_terminal", [0, 0, -10], [0, 0, 0], 0, True, 1, [-9.801, -9.9, -10]),
        ("nonzero_values_gae", [0, 0, 10], [1, 2, 3], 0, True, .95,
         [1 + .98 + .9405 * .97 + .9405 ** 2 * 7, 2 + .97 + .9405 * 7, 10]),
        ("ordinary_batch_bootstrap", [0, 0, 2], [1, 2, 3], 5, False, 1,
         [.99 ** 2 * (2 + .99 * 5), .99 * (2 + .99 * 5), 2 + .99 * 5]),
        ("time_limit_terminal_observation_bootstrap", [0, 0, 2 + .99 * 5], [1, 2, 3], 999, True, 1,
         [.99 ** 2 * (2 + .99 * 5), .99 * (2 + .99 * 5), 2 + .99 * 5]),
        ("true_terminal_no_bootstrap", [0, 0, 2], [1, 2, 3], 999, True, 1, [.99 ** 2 * 2, .99 * 2, 2]),
    ]
    results = []
    for name, rewards, values, final_value, done, gae_lambda, expected_returns in cases:
        buf = MaskableRolloutBuffer(3, gym.spaces.Box(-1, 1, (1,), dtype=np.float32),
                                   DelayedFeedbackEnv.action_space, gamma=gamma, gae_lambda=gae_lambda, device="cpu")
        for t in range(3):
            buf.add(np.array([[0]], dtype=np.float32), np.array([[8, 2, 0]]), np.array([rewards[t]]),
                    np.array([t == 0]), torch.tensor([values[t]], dtype=torch.float32), torch.tensor([0.]),
                    action_masks=np.array([[False] * 8 + [True, False, False, True, True, False]]))
        buf.compute_returns_and_advantage(torch.tensor([final_value], dtype=torch.float32), np.array([done]))
        actual_returns = buf.returns[:, 0]
        np.testing.assert_allclose(actual_returns, expected_returns, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(buf.advantages[:, 0], np.array(expected_returns) - values, rtol=1e-6, atol=1e-6)
        results.append({"case": name, "reward_stored": rewards, "value": values, "gamma": gamma,
                        "gae_lambda": gae_lambda, "last_value": final_value, "done": done,
                        "expected_returns": expected_returns, "returns": actual_returns.tolist(),
                        "advantages": buf.advantages[:, 0].tolist(), "passed": True})
    logits = torch.randn(1, 14, requires_grad=True)
    dist = MaskableMultiCategoricalDistribution([9, 3, 2]).proba_distribution(logits)
    dist.apply_masking(np.array([[False] * 8 + [True, False, False, True, True, False]]))
    log_prob = dist.log_prob(torch.tensor([[8, 2, 0]]))
    log_prob.sum().backward()
    assert torch.count_nonzero(logits.grad).item() == 0
    results.append({"case": "all_categories_forced_none", "log_prob": log_prob.item(),
                    "max_abs_choice_gradient": logits.grad.abs().max().item(), "passed": True,
                    "meaning": "No action choice gradient; rewards and critic targets remain in the buffer."})
    return results


class TimeLimitProbe(gym.Env):
    observation_space = gym.spaces.Box(0, 10, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([0.], dtype=np.float32), {}

    def action_masks(self):
        return np.array([True, False])

    def step(self, action):
        return np.array([7.], dtype=np.float32), 2., False, True, {}


class ContinueCallback(BaseCallback):
    def _on_step(self):
        return True


class TrainingAuditCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.transitions = 0
        self.terminated_episodes = 0
        self.forced_none_transitions = 0
        self.nonzero_rewards_on_forced_none = 0
        self.positive_reward_events = 0
        self.negative_reward_events = 0

    def _on_step(self):
        for action, reward, info, done in zip(self.locals["actions"], self.locals["rewards"],
                                             self.locals["infos"], self.locals["dones"]):
            self.transitions += 1
            self.terminated_episodes += int(done)
            forced_none = info["phase"] > 1
            self.forced_none_transitions += int(forced_none)
            self.nonzero_rewards_on_forced_none += int(forced_none and reward != 0 and action[2] == 0)
            self.positive_reward_events += int(reward > 0)
            self.negative_reward_events += int(reward < 0)
        return True

    def result(self):
        return {key: value for key, value in vars(self).items() if key in {
            "transitions", "terminated_episodes", "forced_none_transitions",
            "nonzero_rewards_on_forced_none", "positive_reward_events", "negative_reward_events"}}


def collector_time_limit_check():
    model = MaskablePPO("MlpPolicy", TimeLimitProbe(), n_steps=2, batch_size=2, seed=4, device="cpu")
    _, callback = model._setup_learn(2, callback=ContinueCallback())
    model.policy.predict_values = lambda obs: obs[:, :1]
    model.collect_rollouts(model.env, callback, model.rollout_buffer, n_rollout_steps=2)
    stored = model.rollout_buffer.rewards[:, 0].copy()
    np.testing.assert_allclose(stored, [2 + .99 * 7] * 2, rtol=1e-6)
    model.env.close()
    return {"case": "actual_maskableppo_collector_time_limit", "raw_reward": 2,
            "terminal_observation_value": 7, "autoreset_observation_value": 0,
            "stored_rewards": stored.tolist(), "passed": True}


def evaluate(model, normalizer, *, seed, episodes=256, deterministic=False, baseline=None):
    # Evaluation does not mutate training RNG or normalization statistics.
    saved_rng = capture_rng_state()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = DelayedFeedbackEnv()
    rows = []
    for trial in range(episodes):
        cue = 1 if trial % 2 == 0 else -1
        obs, _ = env.reset(seed=int(rng.integers(0, 2**31)), options={"cue": cue})
        total, steps, trace = 0., 0, []
        done = False
        while not done:
            mask = env.action_masks()
            if baseline is not None:
                tactic = int(rng.integers(0, 2)) if baseline == "random" and env.phase == 0 else 0
                action = np.array([8, 2, tactic])
            else:
                normalized = normalizer.normalize_obs(obs.copy())
                action, _ = model.predict(normalized, deterministic=deterministic, action_masks=mask)
            next_obs, reward, done, _, info = env.step(action)
            trace.append({"t": steps, "observation": obs.tolist(), "mask": mask.tolist(),
                          "action": action.tolist(), "reward": reward, "terminated": done})
            obs, total, steps = next_obs, total + reward, steps + 1
        rows.append({"trial": trial, "cue": cue, "request": info["request"], "return": total,
                     "correct": info["request"] == int(cue == 1), "steps": steps,
                     "trace": trace if trial < 4 else None})
    restore_rng_state(saved_rng)
    positive = [row["request"] for row in rows if row["cue"] == 1]
    negative = [row["request"] for row in rows if row["cue"] == -1]
    return {"episodes": episodes, "seed": seed, "deterministic": deterministic, "baseline": baseline,
            "mean_return": float(np.mean([r["return"] for r in rows])),
            "correct_choice_rate": float(np.mean([r["correct"] for r in rows])),
            "positive_request_rate": float(np.mean(positive)), "negative_request_rate": float(np.mean(negative)),
            "rows": rows}


def tensor_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tensor_tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(tensor_tree_equal(x, y) for x, y in zip(a, b))
    return a == b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=24576)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.output or Path("runs/offline_feedback") / stamp
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    checks = mathematical_checks() + [collector_time_limit_check()]
    (out / "mathematical_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    sources = {}
    for name, obj in [("standard_gae", RolloutBuffer.compute_returns_and_advantage),
                      ("maskable_collection", MaskablePPO.collect_rollouts), ("ppo_optimizer", MaskablePPO.train)]:
        source = inspect.getsource(obj)
        (out / f"source_{name}.py.txt").write_text(source, encoding="utf-8")
        sources[name] = {"path": inspect.getsourcefile(obj), "sha256": hashlib.sha256(source.encode()).hexdigest()}
    runs = []
    for seed in args.seeds:
        env = VecNormalize(DummyVecEnv([lambda: DelayedFeedbackEnv() for _ in range(4)]), norm_obs=True, norm_reward=False)
        model = MaskablePPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=256, batch_size=256,
                            n_epochs=10, gamma=.99, gae_lambda=.95, learning_rate=3e-4,
                            ent_coef=.005, policy_kwargs={"net_arch": dict(pi=[32, 32], vf=[32, 32])})
        before = evaluate(model, env, seed=10000, deterministic=False)
        initial_parameters = {name: tensor.clone() for name, tensor in model.policy.state_dict().items()}
        train_start = time.perf_counter()
        audit = TrainingAuditCallback()
        model.learn(args.steps, callback=audit)
        train_seconds = time.perf_counter() - train_start
        assert audit.transitions == model.num_timesteps
        assert audit.nonzero_rewards_on_forced_none == audit.positive_reward_events + audit.negative_reward_events
        after = evaluate(model, env, seed=10000, deterministic=False)
        after_det = evaluate(model, env, seed=20000, deterministic=True)
        baselines = {kind: evaluate(model, env, seed=10000, baseline=kind) for kind in ["none", "random"]}
        generator = np.random.default_rng(seed + 100)
        checkpoint = save_checkpoint(model, out / f"seed_{seed}_checkpoint", manifest={
            "stage": "P0_offline_synthetic_only", "policy_id": f"offline_seed_{seed}", "opponent": "none_synthetic_task",
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "config": {"delay_steps": 6, "logical_step_seconds": .05, "n_steps": 256, "num_envs": 4},
            "frame_data": "not_used_offline", "game_capability_claim": False,
        }, extra_state={"completed_steps": model.num_timesteps, "next_episode_required": True}, generators={"experiment": generator})
        expected_rng = [random.random(), float(np.random.random()), float(torch.rand(())), float(generator.random())]
        restored, metadata, extra = load_checkpoint(checkpoint, env=DummyVecEnv([lambda: DelayedFeedbackEnv() for _ in range(4)]),
                                                    generators={"experiment": generator})
        actual_rng = [random.random(), float(np.random.random()), float(torch.rand(())), float(generator.random())]
        assert expected_rng == actual_rng
        assert tensor_tree_equal(model.policy.state_dict(), restored.policy.state_dict())
        assert tensor_tree_equal(model.policy.optimizer.state_dict(), restored.policy.optimizer.state_dict())
        np.testing.assert_array_equal(env.obs_rms.mean, restored.get_vec_normalize_env().obs_rms.mean)
        np.testing.assert_array_equal(env.obs_rms.var, restored.get_vec_normalize_env().obs_rms.var)
        restored_eval = evaluate(restored, restored.get_vec_normalize_env(), seed=10000, deterministic=False)
        assert restored_eval["rows"] == after["rows"]
        old_steps = restored.num_timesteps
        restored.learn(1024, reset_num_timesteps=False)
        assert restored.num_timesteps == old_steps + 1024
        changed = [name for name, tensor in model.policy.state_dict().items() if not torch.equal(initial_parameters[name], tensor)]
        critic_changed = [name for name in changed if "value" in name]
        actor_changed = [name for name in changed if "policy" in name or "action_net" in name]
        assert critic_changed and actor_changed
        run = {"seed": seed, "steps": model.num_timesteps, "training_seconds": train_seconds,
               "before": before, "after_stochastic": after, "after_deterministic": after_det, "baselines": baselines,
               "checkpoint": str(checkpoint.resolve()), "restore": {"rng_equal": True, "weights_equal": True,
               "optimizer_equal": True, "normalization_equal": True, "frozen_evaluation_equal": True,
               "continued_new_episode_steps": restored.num_timesteps - old_steps},
               "sampling_audit": audit.result(), "critic_parameters_changed": len(critic_changed),
               "actor_parameters_changed": len(actor_changed),
               "changed_parameter_names": changed,
               "last_buffer": {"steps": int(model.rollout_buffer.buffer_size * model.rollout_buffer.n_envs),
                   "nonzero_reward_transitions": int(np.count_nonzero(model.rollout_buffer.rewards)),
                   "forced_none_transitions": int(np.sum(~model.rollout_buffer.action_masks[..., -1].astype(bool)))}}
        (out / f"seed_{seed}_results.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        compact = copy.deepcopy(run)
        for key in ["before", "after_stochastic", "after_deterministic"]:
            compact[key].pop("rows")
        for baseline in compact["baselines"].values():
            baseline.pop("rows")
        runs.append(compact)
        print(json.dumps({"seed": seed, "steps": model.num_timesteps, "before": before["correct_choice_rate"],
                          "after": after["correct_choice_rate"], "restore_passed": True}), flush=True)
        env.close()
        restored.env.close()
    summary = {"scope": "offline synthetic delayed-feedback verification only; no game capability evidence",
               "checks": checks, "source_hashes": sources, "runs": runs, "wall_seconds": time.perf_counter() - start,
               "sources": ["https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html",
                           "https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/"],
               "batch_boundary_note": "Offline simulation halts while PPO optimizes. This does not verify live game boundary scheduling.",
               "development_note": "Fixed evaluation seeds are development validation; no unobserved final game test is claimed."}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# P0 离线延迟反馈核验", "", "本实验只验证标准学习链路，不是实机攻击、看滚或 PVP 能力证据。", "",
             "方向固定 None、压跑固定保持，战术在首次观察可选 None/请求，后续五步只允许 None。奖励只在第六步记录；中间等待与强制 None 样本完整保留。", "",
             "标准 SB3 GAE 已核对延迟正负奖励、非零价值、真实终局、普通批次 bootstrap、时间截断；直接运行 MaskablePPO 采样器确认 TimeLimit 使用终局观察价值而非自动 reset 观察。", "",
             "| 种子 | 有效步数 | 训练前正确选择 | 训练后随机决策 | 训练后确定性 | 恢复 |", "|---|---:|---:|---:|---:|---|"]
    for run in runs:
        lines.append(f"| {run['seed']} | {run['steps']} | {run['before']['correct_choice_rate']:.3f} | {run['after_stochastic']['correct_choice_rate']:.3f} | {run['after_deterministic']['correct_choice_rate']:.3f} | 权重、优化器、归一化、随机状态、冻结评估相同；新局续训 1024 步 |")
    lines += ["", "每个冻结评估 256 个独立试次，正负条件各半；未训练、无操作和随机合法基线及逐试次数据见各 seed 结果。相同开发考卷已用于检查，不能称为封存测试。", "",
              "检查点包含标准 SB3 模型与优化器、VecNormalize、Python/NumPy/PyTorch/命名随机生成器状态、代码摘要、配置与进度。恢复清理旧首观察，从新局采样，不拼接中断前后轨迹。", "",
              "实机仍需核验：真实 HP 奖励、执行延迟、双端死亡刷新、采样到边界后优化及更新后的新首观察。离线环境可以暂停，游戏不能，因此本结果不能替代这些条件。", "",
              "运行：`.venv/Scripts/python.exe scripts/verify_delayed_feedback.py`。默认三种子各 24576 步；各次产物独立保存，不覆盖旧证据。"]
    (out / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(out.resolve()), flush=True)


if __name__ == "__main__":
    main()
