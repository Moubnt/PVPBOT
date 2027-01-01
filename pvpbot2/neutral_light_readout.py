"""Learned calibration of an existing optional neutral-Light preference.

The embedding rows are trained on contrasts between human interactions. Each
row has just three free parameters. Neither the base Light logit nor movement
marginals change here. Nothing is vetoed and no roll is requested by this module.
"""
import numpy as np
import torch
from torch import nn

from .animation_categories import AnimationVocabulary
from .defense_roll_readout import _schema_layout
from .running_heavy_readout import RunningHeavyPolicy, RunningHeavyReadout, LAYOUT as RUN_LAYOUT

LAYOUT = 'paired_human_neutral_light_gap_radial_v1'
NAMES = ('sample_present', 'position_valid', 'velocity_valid', 'distance_over_20',
         'forward_over_20', 'right_over_20',
         'relative_forward_speed_over_15', 'relative_right_speed_over_15')


def indices(schema, rows):
    base, _ = _schema_layout(schema)
    t, w = base['short_shape']
    cat = schema['prefix_schema']
    if (not rows or tuple(sorted(set(rows))) != tuple(rows) or t < 1
            or w != len(base['short_names']) or any(base['short_names'].count(n) != 1 for n in NAMES)):
        raise ValueError('invalid relative motion input schema')
    cols = [(t-1)*w + base['short_names'].index(n) for n in NAMES]
    for k in ('valid', 'token'):
        key = 'animation_history_30_enemy_animation_internal_id_' + k
        if cat['appended_names'].count(key) != 1:
            raise ValueError('missing categorical observation')
        cols.append(cat['prefix_dimension'] + cat['appended_names'].index(key))
    vocab = AnimationVocabulary.from_manifest(cat['vocabulary'])
    tokens = [vocab.token(i) for i in rows]
    if min(tokens) < 3 or len(set(tokens)) != len(rows):
        raise ValueError('an unrecognized animation cannot identify a fitted row')
    return cols, tokens


class NeutralLightReadout(nn.Module):
    def __init__(self, schema, layout, rows, *, dtype, device):
        super().__init__()
        if layout != LAYOUT or schema['tactic_names'][2] != 'light':
            raise ValueError('incompatible neutral Light head')
        cols, tokens = indices(schema, rows)
        self.register_buffer('cols', torch.tensor(cols, device=device, dtype=torch.long))
        self.register_buffer('tokens', torch.tensor(tokens, device=device, dtype=torch.long))
        self.weight = nn.Parameter(torch.zeros((len(rows), 3), dtype=dtype, device=device))
        # A freshly constructed unfitted module leaves the inherited distribution intact.
        self.register_buffer('fitted', torch.zeros((len(rows),), device=device, dtype=torch.bool))

    def forward(self, observation, opportunity, original_bonus):
        raw = observation.index_select(1, self.cols).to(dtype=self.weight.dtype)
        x = torch.where(torch.isfinite(raw), raw, 0.)
        valid = (opportunity & raw.isfinite().all(1) & x[:, :3].eq(1).all(1) & x[:, 8].eq(1))
        f, r, vf, vr = x[:, 4:8].unbind(dim=1)
        length = torch.sqrt(f.square()+r.square()).clamp_min(0.001/20.)
        # Stored speeds are divided by 15. Training uses radial velocity in units of 5 m/s.
        radial = 3. * (f*vf+r*vr)/length
        features = torch.stack((20.*x[:, 3], radial, torch.ones_like(radial)), dim=1)
        logits = features @ self.weight.t()
        match = (x[:, 9:10] == self.tokens[None, :]) & valid[:, None] & self.fitted[None, :]
        correction = torch.where(match, torch.sigmoid(-logits), 0.).sum(1)
        return -(correction * original_bonus).to(dtype=original_bonus.dtype)


class NeutralLightPolicy(RunningHeavyPolicy):
    def __init__(self, *args, neutral_light_readout_version, neutral_light_rows, **kwargs):
        super().__init__(*args, **kwargs)
        self.neutral_light_readout_version = neutral_light_readout_version
        self.neutral_light_rows = tuple(neutral_light_rows)
        self.neutral_light_readout = NeutralLightReadout(
            self.full_tactic_schema, neutral_light_readout_version, self.neutral_light_rows,
            dtype=self.action_net.weight.dtype, device=self.action_net.weight.device)
        self.optimizer.param_groups[0]['params'].extend(self.neutral_light_readout.parameters())

    def _punish_context(self, obs):
        ctx = super()._punish_context(obs)
        # Use the existing additive slot in the neutral-stop branch only. Traits
        # for unobserved clocks, ordinary movement and unknown rows are unchanged.
        active = ctx['punish_opportunity']
        if obs.shape[0] == 1 and obs.device.type == 'cpu' and not bool(active[0]):
            return ctx
        amplitude = ctx['punish_strength'] * self.punish_light_exploration['light_boost']
        change = self.neutral_light_readout(obs, active, amplitude)
        before = ctx.get('stop_light_delta')
        return dict(ctx, stop_light_delta=change if before is None else before + change)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(),
                    neutral_light_readout_version=self.neutral_light_readout_version,
                    neutral_light_rows=self.neutral_light_rows)

    def forward(self, obs, deterministic=False, action_masks=None):
        # Older archived policies use a closed dispatch list. Reuse their validated
        # primitives on this subclass without changing those policies or altering
        # the ordinary training path. Only the enrolled single-row CPU actor opts in.
        if (type(self) is NeutralLightPolicy and not deterministic and not self.training
                and not torch.is_grad_enabled() and self.retreat_roll_exploration
                and getattr(self, 'frozen_human_native_roll', False)
                and tuple(obs.shape) == (1, 8822) and obs.device.type == 'cpu'
                and isinstance(action_masks, np.ndarray) and action_masks.shape == (1, 28)):
            from . import boundary_ppo as bp
            from .pressure29 import PressureDistribution
            m = np.asarray(action_masks, dtype=bool)
            if (type(self.action_dist) is PressureDistribution and m[0, 12] and m[0, :9].any()
                    and m[0, 9:12].any()):
                if m[0, 13]:
                    return bp._infer_release_roll(self, obs, m, native=True)
                if not m[0, 14:].any():
                    return bp._infer_fixed_direction_sprint(self, obs, m, False)
                self._set_sprint_attack_context(obs, include_retreat=False)
                latent, value = bp._actor_and_value(self, obs)
                law = bp._frozen_action_branch(self, latent)
                if isinstance(law, PressureDistribution) and law.guard_reset_mix is not None:
                    indices_ = np.flatnonzero(m[0])
                    if indices_[1] >= 9 and indices_[2] >= 12:
                        a, lp = law.sample_fixed_controls(m, int(indices_[0]), int(indices_[1])-9)
                    else:
                        a, lp = law.sample_variable_controls(m)
                    return a, value, lp
        return super().forward(obs, deterministic=deterministic, action_masks=action_masks)


def verified_model(model, manifest):
    """Match the stored coefficients, legacy readout and categorical layout."""
    policy = model.policy
    head = manifest.get('running_heavy_readout') or {}
    data = manifest.get('auxiliary_trial') or {}
    stats = data.get('training_stats') or {}
    heavy = stats.get('running_heavy') or {}
    light = stats.get('neutral_light') or {}
    ref = manifest.get('neutral_light_readout') or {}
    if (type(policy) is not NeutralLightPolicy or model.policy_class is not NeutralLightPolicy
            or model.policy_kwargs.get('running_heavy_readout_version') != RUN_LAYOUT
            or policy.running_heavy_readout_version != RUN_LAYOUT or head.get('version') != RUN_LAYOUT
            or model.policy_kwargs.get('neutral_light_readout_version') != LAYOUT
            or policy.neutral_light_readout_version != LAYOUT or ref.get('version') != LAYOUT
            or manifest.get('policy_class') != __name__+'.NeutralLightPolicy'
            or data.get('source_weights_version') != 2224 or data.get('new_ppo_updates') != 0
            or data.get('automatic_promotion') is not False or head.get('mask_change') is not False
            or ref.get('mask_change') is not False or data.get('old_ppo_replays') != 0
            or data.get('parent_sha') != manifest.get('human_restart_parent_sha256')
            or head.get('parameters') != 10 or len(heavy.get('params', [])) != 4
            or light.get('names') != ['gap', 'relative'] or not light.get('coef')):
        return False
    ids = tuple(sorted(int(k) for k in light['coef']))
    if (policy.neutral_light_rows != ids or tuple(model.policy_kwargs.get('neutral_light_rows', [])) != ids
            or len(ids)*3 != ref.get('parameters') or list(ids) != ref.get('rows')):
        return False
    layer = policy.running_heavy_readout
    edge = policy.neutral_light_readout
    if (type(layer) is not RunningHeavyReadout or type(edge) is not NeutralLightReadout
            or not bool((layer.scale > 0).all()) or not bool(edge.fitted.all())):
        return False
    cols,tokens = indices(policy.full_tactic_schema,ids)
    coef = [light['coef'][str(i)] for i in ids]
    if any(not (p['pos'] and p['neg']) for p in coef):
        return False
    w,b,v,c = heavy['params']
    for p, value in ((layer.hidden_weight,w), (layer.hidden_bias,b), (layer.projection,[v]),
                     (layer.offset,c), (layer.center,heavy['center']), (layer.scale,heavy['scale']),
                     (edge.cols,cols), (edge.tokens,tokens),
                     (edge.weight,[list(t['weight'])+[t['bias']] for t in coef])):
        if not torch.equal(p, torch.as_tensor(value, device=p.device, dtype=p.dtype)) or not torch.isfinite(p).all():
            return False
    return True
