"""Optional, trainable running-heavy policy residual.

Use the same latest observation as the inherited actor. There is no new action,
game rule, mask, estimate of a hit, or change to input scheduling. It can be
optimized with the rest of the policy; the installed parameters are copied
from a recorded offline fit. New, untrained heads contribute exactly zero.
"""
import torch
from torch import nn
from torch.nn import functional as F

# A saved layout is part of the policy identity. The old policy has no head.
LAYOUT = 'observed_run_heavy_residual_tanh3_v1'
NAMES = ('sample_present', 'position_valid', 'distance_over_20')

def indices(schema):
    a = schema
    while 'prefix_schema' in a:
        a = a['prefix_schema']
    t, w = a['short_shape']
    if t < 1 or w != len(a['short_names']) or any(a['short_names'].count(k) != 1 for k in NAMES):
        raise ValueError('running-heavy observation layout requires the original short history')
    return [(t - 1) * w + a['short_names'].index(k) for k in NAMES]


class RunningHeavyReadout(nn.Module):
    def __init__(self, schema, version: str, *, device, dtype):
        super().__init__()
        if version != LAYOUT or schema['tactic_names'][3] != 'heavy_tap':
            raise ValueError('incompatible running-heavy readout')
        self.register_buffer('cols', torch.tensor(indices(schema), device=device), persistent=False)
        options = dict(device=device, dtype=dtype)
        # Frozen centering and unit conversion from the training games.
        self.register_buffer('center', torch.zeros(1, **options))
        self.register_buffer('scale', torch.ones(1, **options))
        self.hidden_weight = nn.Parameter(torch.zeros(3, 1, **options))
        self.hidden_bias = nn.Parameter(torch.zeros(3, **options))
        self.projection = nn.Parameter(torch.zeros(1, 3, **options))
        self.offset = nn.Parameter(torch.zeros(1, **options))

    def forward(self, observation, running, jumping):
        x = observation.index_select(1, self.cols)
        # Unknown position never stands for zero distance. Retain the old logit.
        present = x[:, 0].eq(1) & x[:, 1].eq(1)
        features = torch.where(present[:, None], 20. * x[:, 2:3], self.center)
        z = (features - self.center) / self.scale
        hidden = torch.tanh(F.linear(z, self.hidden_weight, self.hidden_bias))
        score = F.linear(hidden, self.projection, self.offset)
        return torch.where((present & running & ~jumping)[:, None], score, 0.)

from .full_tactic_policy import FullTacticMaskablePolicy


class RunningHeavyPolicy(FullTacticMaskablePolicy):
    """Native human-trained sibling. All original action masks are inherited."""

    def __init__(self, *args, running_heavy_readout_version, **kwargs):
        # Preserve the original constructor's exact class checks and ordered
        # optimizer groups, consistent with the other full policy derivatives.
        base = FullTacticMaskablePolicy(*args, **kwargs)
        self.__setstate__(base.__getstate__())
        if (self.defense_roll_readout_version is None or not self.attack_facing_rule
                or not self.heavy_tap_scope or not self.punish_light_exploration):
            raise ValueError('incompatible running-heavy parent policy')
        self.running_heavy_readout_version = running_heavy_readout_version
        self.running_heavy_readout = RunningHeavyReadout(
            self.full_tactic_schema, running_heavy_readout_version,
            device=self.action_net.bias.device, dtype=self.action_net.bias.dtype)
        self.optimizer.param_groups[0]['params'].extend(self.running_heavy_readout.parameters())

    def action_logits_from_latent(self, latent_pi):
        logits = super().action_logits_from_latent(latent_pi)
        context = self._sprint_attack_context
        score = self.running_heavy_readout(self._defense_roll_observation,
                                          context['running'], context['jumping'])
        return torch.cat((logits[:, :15], logits[:, 15:16] + score, logits[:, 16:]), dim=-1)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(),
                    running_heavy_readout_version=self.running_heavy_readout_version)


def verified_model(model, manifest):
    """Accept only this serialized subclass, its recorded parent and its actual fit."""
    policy = model.policy
    head = manifest.get('running_heavy_readout') or {}
    data = manifest.get('auxiliary_trial') or {}
    fit = data.get('training_stats', {}).get('running_heavy', {})
    if (type(policy) is not RunningHeavyPolicy or model.policy_class is not RunningHeavyPolicy
            or model.policy_kwargs.get('running_heavy_readout_version') != LAYOUT
            or policy.running_heavy_readout_version != LAYOUT or head.get('version') != LAYOUT
            or manifest.get('policy_class') != __name__ + '.RunningHeavyPolicy'
            or data.get('source_weights_version') != 2224 or data.get('new_ppo_updates') != 0
            or data.get('automatic_promotion') is not False or head.get('mask_change') is not False
            or data.get('parent_sha') != manifest.get('human_restart_parent_sha256')
            or head.get('parameters') != 10 or len(fit.get('params', [])) != 4):
        return False
    layer = policy.running_heavy_readout
    if type(layer) is not RunningHeavyReadout or not bool((layer.scale > 0).all()):
        return False
    w,b,v,c = fit['params']
    for p, val in ((layer.hidden_weight,w), (layer.hidden_bias,b), (layer.projection,[v]),
                   (layer.offset,c), (layer.center,fit['center']), (layer.scale,fit['scale'])):
        if not torch.equal(p, torch.as_tensor(val, device=p.device, dtype=p.dtype)) or not torch.isfinite(p).all():
            return False
    return True
