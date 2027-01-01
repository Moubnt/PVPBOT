"""Saved Light/None log-odds tempering; native masks/log-probabilities remain authoritative."""
import math


def validate_light_choice_exploration(value):
    if value is None:
        return None
    if (not isinstance(value, dict)
            or set(value) not in ({'temperature', 'offset'}, {'temperature', 'offset', 'scope'},
                                  {'temperature','offset','scope','followup'})):
        raise ValueError('Light exploration requires temperature and offset')
    if 'scope' in value and value['scope'] != 'all_light_readouts_v1':
        raise ValueError('Unknown Light exploration scope')
    t, o = value['temperature'], value['offset']
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (t, o)):
        raise ValueError('Light exploration values must be finite numbers')
    if not 1 <= t <= 8 or not -4 <= o <= 4:
        raise ValueError('Light exploration requires temperature in [1,8], offset in [-4,4]')
    result=dict(temperature=float(t), offset=float(o),
                **({'scope': value['scope']} if 'scope' in value else {}))
    if 'followup' in value:
        alternate=value['followup']
        if not isinstance(alternate,dict) or set(alternate)!={'temperature','offset'}:
            raise ValueError('follow-up exploration requires temperature and offset')
        result['followup']=validate_light_choice_exploration(alternate)
    return result


class FollowupLightContext:
    """Use only the actor's current measured body, shared by inference and PPO."""
    def __init__(self,schema):
        from .animation_categories import AnimationVocabulary
        from .melee_hurt_scope import SHARED_HURT_LIFECYCLE_IDS
        cat=schema['prefix_schema']
        cols=cat['history_names']
        last=cat['prefix_dimension']+(cat['history_shape'][0]-1)*cat['history_shape'][1]
        self.columns=[last+cols.index(name) for name in
                      ('sample_present','self_animation_internal_id_valid','self_animation_internal_id_token')]
        vocab=AnimationVocabulary.from_manifest(cat['vocabulary'])
        bodies=set(SHARED_HURT_LIFECYCLE_IDS)|{27032000,27032010,27032020,27032030,27032040,27032050}
        self.tokens=tuple(sorted({vocab.token(body) for body in bodies if vocab.token(body)>=3}))
        self.device_tokens={}

    def __call__(self,obs):
        import torch
        present,valid,body=(obs[:,i] for i in self.columns)
        if obs.device.type=='cpu' and len(obs)==1:
            return torch.tensor([present.item()==1 and valid.item()==1 and body.item() in self.tokens])
        if obs.device not in self.device_tokens:
            self.device_tokens[obs.device]=torch.tensor(self.tokens,device=obs.device,dtype=obs.dtype)
        return (present==1)&(valid==1)&torch.isin(body,self.device_tokens[obs.device])


def temper_light_logits(logits, configuration, followup=None):
    if configuration is None or (not configuration.get('followup') and configuration['temperature'] == 1 and configuration['offset'] == 0):
        return logits
    import torch
    if logits.shape[-1] != 27:
        raise ValueError('Full fifteen-tactic logits required')
    none = logits[..., 12:13]
    light = none + (logits[..., 14:15] - none) / configuration['temperature'] + configuration['offset']
    if 'followup' in configuration:
        if followup is None or followup.shape!=logits.shape[:-1]:
            raise ValueError('follow-up context must match the observation batch')
        alt=configuration['followup']
        alternative=none+(logits[...,14:15]-none)/alt['temperature']+alt['offset']
        light=torch.where(followup[...,None],alternative,light)
    return torch.cat((logits[..., :14], light, logits[..., 15:]), dim=-1)


def configure_light_choice_exploration(model, configuration):
    from .full_tactic_policy import FullTacticMaskablePolicy
    if type(model.policy) is not FullTacticMaskablePolicy:
        raise ValueError('FullTacticMaskablePolicy required')
    value = validate_light_choice_exploration(configuration)
    before = getattr(model.policy, 'light_choice_exploration', None)
    model.policy.light_choice_exploration = value
    model.policy_kwargs = {**model.policy_kwargs, 'light_choice_exploration': value}
    return dict(before=before, after=value, weights_and_optimizer_unchanged=True,
                policy_distribution_changed=True, initialization_is_not_learning=True,
                contract='Light-None log odds divided by temperature plus offset; Roll-None odds unchanged. Same transform for sampling and PPO, no probability floor.')
