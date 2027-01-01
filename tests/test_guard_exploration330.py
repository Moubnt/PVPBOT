import itertools
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from pvpbot2.guard_reset_exploration import MIX_VERSION, ResetMixPrior, prepare_guard_reset_exploration
from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
from pvpbot2.punish_light_exploration import PunishLightDistribution
from pvpbot2.attack_facing_gate import GUARD_ORIGIN_RULE
from pvpbot2.heavy_tap_scope import HEAVY_TAP_SCOPE
from tests.test_guard_reset_exploration289 import prepare, single_cpu_thread, punish_config
from tests.test_exploration303 import hit_observations
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes

CFG = dict(version=MIX_VERSION, entry_bonus=2., light_hit_mix=.5,
           roll_attack_mix=1/3, running_heavy_hit_mix=.98)


@pytest.fixture
def source(tmp_path, monkeypatch):
    import test_full_tactic_policy as factory
    from pvpbot2.animation_categories import AnimationVocabulary, make_animation_category_schema
    old = factory._schema()
    vocab = AnimationVocabulary(tuple(sorted(set(old['vocabulary']['identities']) |
                                             {27032000, 27032010, 27032210, 27032300})), {})
    schema = make_animation_category_schema(old['prefix_schema'], vocab)
    monkeypatch.setattr(factory, '_schema', lambda: schema)
    return factory.source.__wrapped__(tmp_path)


def observations(schema):
    _, x = hit_observations(schema)
    p = ResetMixPrior(schema)
    b = x[:, :p.rows*p.width].reshape(6, p.rows, p.width)
    c = x[:, p.cat_start:p.cat_start+p.rows*p.cat_width].reshape(6, p.rows, p.cat_width)
    # Six reliable identical histories before mutating one property per case.
    x[:] = x[0].clone()
    b[:, -11, p.indices['self_frame_attack0_active']] = 1
    c[0, :, p.cat_indices['self_animation_internal_id_token']] = p.light1_token
    c[1, :, p.cat_indices['self_animation_internal_id_token']] = p.roll_attack_token
    b[1, :, p.indices['enemy_hp_fraction']] = 1  # rolling attack need not hit
    b[3, :, p.indices['enemy_hp_fraction']] = 1  # Heavy whiff
    b[4, -5, p.indices['sample_present']] = 0  # gap AFTER hit
    c[5, -4:, p.cat_indices['self_internal_restarted']] = 1
    return p, x


def test_past_hit_cues_fail_closed_cpu_gpu(source):
    prepare(source); p, x = observations(source.policy.full_tactic_schema)
    expected = torch.tensor([.5, 1/3, .98, 0, 0, 0])
    torch.testing.assert_close(p.mixture(x, CFG), expected)
    for i in range(6):
        torch.testing.assert_close(p.mixture(x[i:i+1], CFG), expected[i:i+1])
    if torch.cuda.is_available():
        torch.testing.assert_close(p.mixture(x.cuda(), CFG).cpu(), expected)


@pytest.mark.parametrize('punish', [False, True])
def test_exact_joint_entropy_gradient_mask_and_sampling(punish, punish_config):
    torch.manual_seed(330)
    cls = PunishLightDistribution if punish else SprintAttackDistribution
    extra = dict(punish_config=punish_config) if punish else {}
    logits = torch.randn(4, 28, dtype=torch.float64, requires_grad=True)
    dist = cls((9, 3, 16), attack_facing_rule=GUARD_ORIGIN_RULE,
               heavy_tap_scope=HEAVY_TAP_SCOPE, **extra)
    yes = torch.ones(4, dtype=torch.bool)
    ctx = dict(running=yes, locomotion=yes, sprint_held=yes,
               guard_reset_mix=torch.tensor([.5, 1/3, .98, .98]))
    if punish:
        ctx.update(stop_light_source=yes, punish_opportunity=yes)
    dist.proba_distribution(logits).set_context(**ctx)
    mask = torch.zeros(4, 28, dtype=torch.bool)
    mask[:, [0, 1, 2, 9, 10, 11, 12, 13, 14, 15, 22, 27]] = True
    mask[3, 22] = False
    dist.apply_masking(mask)
    actions = torch.tensor(list(itertools.product(range(9), range(3), range(16))))
    lp = torch.stack([dist.log_prob(a.expand(4, -1)) for a in actions], 1)
    probs = lp.exp()
    torch.testing.assert_close(probs.sum(1), torch.ones(4, dtype=torch.float64))
    mass = probs[:, actions[:, 2] == 10].sum(1)
    assert torch.all(mass[:3] >= ctx['guard_reset_mix'][:3]) and mass[3] == 0
    entropy = -(probs * torch.where(probs > 0, lp, 0)).sum(1)
    torch.testing.assert_close(dist.entropy(), entropy, atol=1e-10, rtol=1e-9)
    g = torch.autograd.grad(dist.entropy().sum(), logits, retain_graph=True)[0]
    exact = torch.autograd.grad(entropy.sum(), logits, retain_graph=True)[0]
    torch.testing.assert_close(g, exact, atol=1e-10, rtol=1e-9)
    assert torch.isfinite(g).all() and torch.count_nonzero(g) > 0
    assert torch.equal(dist.mode(), actions[probs.argmax(1)])
    counts = torch.zeros(4)
    for _ in range(600): counts += dist.sample()[:, 2] == 10
    torch.testing.assert_close(counts/600, mass.float(), atol=.065, rtol=0)
    saved = probs.detach().clone()
    dist.apply_masking(mask)  # repeated mask application must not mix twice
    replay = torch.stack([dist.log_prob(a.expand(4, -1)).exp() for a in actions], 1)
    torch.testing.assert_close(replay, saved)


def test_policy_save_replay_and_native_ppo(source, tmp_path):
    import gymnasium as gym
    prepare(source); _, x = observations(source.policy.full_tactic_schema)
    params, adam = parameter_hashes(source), optimizer_state_hashes(source)
    prepare_guard_reset_exploration(source, CFG, migrate=True)
    masks = np.zeros((6, 27), bool); masks[:, [0, 1, 9, 12, 13, 22]] = True
    masks[3, 22] = False
    a, v, lp = source.policy(x, action_masks=masks)
    ev, elp, h = source.policy.evaluate_actions(x, a, action_masks=masks)
    torch.testing.assert_close(v, ev); torch.testing.assert_close(lp, elp)
    source.save(tmp_path/'model'); loaded = MaskablePPO.load(tmp_path/'model', device='cpu')
    _, rlp, rh = loaded.policy.evaluate_actions(x, a, action_masks=masks)
    torch.testing.assert_close(lp, rlp); torch.testing.assert_close(h, rh)
    assert parameter_hashes(loaded) == params and optimizer_state_hashes(loaded) == adam
    class Env(gym.Env):
        observation_space = source.observation_space
        action_space = source.action_space
        def reset(self, *, seed=None, options=None):
            self.steps = 0
            return x[0].numpy().copy(), {}
        def action_masks(self): return masks[0 if self.steps % 2 == 0 else 3]
        def step(self, action):
            assert self.action_masks()[12+action[2]]
            self.steps += 1
            return x[0].numpy().copy(), float(action[2] == 10), self.steps == 8, False, {}
    loaded.set_env(Env()); loaded.n_epochs = 1
    loaded.learn(total_timesteps=8)
    assert parameter_hashes(loaded) != params and loaded.num_timesteps == 8
