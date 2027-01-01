"""Saved Guard-entry logit preference, shared by sampling and PPO evaluation."""
from copy import deepcopy
import math

VERSION = 'guard_reset_entry_logit_bonus_v1'
HIT_VERSION = 'guard_reset_observed_running_heavy_hit_bonus_v2'
SOURCE_VERSION = 'guard_reset_light1_and_running_heavy_hit_bonus_v3'
MIX_VERSION = 'guard_reset_observed_hit_mixture330_v4'
WHIFF_MIX_VERSION = 'guard_reset_attack_mixture331_v5'
OUTCOME_MIX_VERSION = 'guard_reset_free_running_heavy_choice25_v6'


def validate_guard_reset_exploration(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError('Guard reset exploration requires a dictionary')
    if value.get('version') in (MIX_VERSION, WHIFF_MIX_VERSION, OUTCOME_MIX_VERSION):
        fields = ({'version', 'entry_bonus', 'light_hit_mix', 'roll_attack_mix', 'running_heavy_hit_mix'}
                  if value['version'] == MIX_VERSION else
                  {'version', 'entry_bonus', 'light_attack_mix', 'roll_attack_mix', 'running_heavy_attack_mix'})
        if set(value) != fields:
            raise ValueError('Guard reset mixture requires the complete versioned contract')
        for name in fields - {'version'}:
            x = value[name]
            upper = 4 if name == 'entry_bonus' else .99
            if isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or not 0 <= x <= upper:
                raise ValueError('invalid Guard reset mixture weight: ' + name)
        if value['version'] == OUTCOME_MIX_VERSION and value['running_heavy_attack_mix'] != 0:
            raise ValueError('running Heavy outcome choice must have zero reset mixture')
        return {k: v if k == 'version' else float(v) for k, v in value.items()}
    fields = {'version', 'entry_bonus'}
    if value.get('version') in (HIT_VERSION, SOURCE_VERSION):
        fields.add('running_heavy_hit_bonus')
    if value.get('version') == SOURCE_VERSION:
        fields.add('light1_bonus')
    if value.get('version') not in (VERSION, HIT_VERSION, SOURCE_VERSION) or set(value) != fields:
        raise ValueError('Guard reset exploration requires a supported version and entry_bonus')
    bonus = value['entry_bonus']
    if (isinstance(bonus, bool) or not isinstance(bonus, (int, float))
            or not math.isfinite(bonus) or not 0 <= bonus <= 4):
        raise ValueError('Guard reset entry_bonus must be finite in [0,4]')
    result = dict(version=value['version'], entry_bonus=float(bonus))
    if value['version'] in (HIT_VERSION, SOURCE_VERSION):
        hit = value['running_heavy_hit_bonus']
        if isinstance(hit, bool) or not isinstance(hit, (int, float)) or not math.isfinite(hit) or not 0 <= hit <= 8:
            raise ValueError('running Heavy hit bonus must be finite in [0,8]')
        result['running_heavy_hit_bonus'] = float(hit)
    if value['version'] == SOURCE_VERSION:
        light = value['light1_bonus']
        if isinstance(light, bool) or not isinstance(light, (int, float)) or not math.isfinite(light) or not 0 <= light <= 4:
            raise ValueError('Light1 Guard preference must be finite in [0,4]')
        result['light1_bonus'] = float(light)
    return result


def boost_guard_reset_logits(logits, configuration, running_heavy_hit=None, light1=None,
                             running_heavy_source=None):
    if configuration is None:
        return logits
    if logits.shape[-1] != 27:
        raise ValueError('Full fifteen-tactic logits required')
    import torch
    bonus = configuration['entry_bonus']
    if configuration['version'] == OUTCOME_MIX_VERSION:
        if running_heavy_source is None or running_heavy_source.shape != logits.shape[:-1]:
            raise ValueError('outcome preference requires current attack identity')
        bonus = bonus * (~running_heavy_source.bool()).to(logits.dtype)[..., None]
    if configuration['version'] in (HIT_VERSION, SOURCE_VERSION):
        if running_heavy_hit is None or running_heavy_hit.shape != logits.shape[:-1]:
            raise ValueError('running Heavy hit preference requires saved observation context')
        bonus = bonus + running_heavy_hit.to(logits.dtype)[..., None]*configuration['running_heavy_hit_bonus']
    if configuration['version'] == SOURCE_VERSION:
        if light1 is None or light1.shape != logits.shape[:-1]:
            raise ValueError('Light1 preference requires saved observation context')
        bonus = bonus + light1.to(logits.dtype)[..., None]*configuration['light1_bonus']
    # GuardHold is tactic 10. The saved actual mask still removes illegal
    # entries entirely; no action or probability floor is added here.
    return torch.cat((logits[..., :22], logits[..., 22:23] + bonus,
                      logits[..., 23:]), dim=-1)


class RunningHeavyHitPrior:
    """Derive a preference from existing history, never a future hit label.

    Require an observed enemy HP drop during this same running Heavy's active
    phase. A missing/restarted clock or changed HP scale cannot create evidence.
    This is an exploration cue, not unique causal damage ownership or safety.
    The real earliest-Block mask remains authoritative.
    """
    def __init__(self, schema):
        from .defense_roll_readout import _schema_layout
        from .animation_categories import AnimationVocabulary
        base, self.dimension = _schema_layout(schema)
        self.rows, self.width = base['short_shape']
        self.indices = {n:i for i,n in enumerate(base['short_names'])}
        self.seconds = base['config']['short_seconds']
        cat = schema['prefix_schema']
        self.cat_start = cat['prefix_dimension']
        self.cat_width = cat['history_shape'][1]
        assert cat['history_shape'][0] == self.rows
        self.cat_indices = {n:i for i,n in enumerate(cat['history_names'])}
        self.token = AnimationVocabulary.from_manifest(cat['vocabulary']).token(27032210)
        self.light1_token = AnimationVocabulary.from_manifest(cat['vocabulary']).token(27032000)

    def light1_context(self, obs):
        import torch
        if obs.ndim != 2 or obs.shape[1] != self.dimension:
            raise ValueError('Light1 Guard observation shape mismatch')
        numpy = obs.device.type == 'cpu' and obs.shape[0] == 1
        x = obs.detach().numpy() if numpy else obs
        b = x[:, :self.rows*self.width].reshape(-1,self.rows,self.width)[:, -1]
        c = x[:, self.cat_start:self.cat_start+self.rows*self.cat_width].reshape(-1,self.rows,self.cat_width)[:, -1]
        good = (c[:,self.cat_indices['sample_present']]==1)&(c[:,self.cat_indices['self_animation_internal_id_valid']]==1)
        good = good & (c[:,self.cat_indices['self_animation_internal_id_token']]==self.light1_token)
        for n in ('sample_present','self_valid','self_frame_phase_known','control_available'):
            good = good & (b[:,self.indices[n]]==1)
        good = good & (b[:,self.indices['maintenance_active']]==0) & (b[:,self.indices['age_fraction']]==0)
        return torch.as_tensor(good,device=obs.device) if numpy else good

    def _compute(self, obs):
        b = obs[:, :self.rows*self.width].reshape(-1,self.rows,self.width)
        c = obs[:, self.cat_start:self.cat_start+self.rows*self.cat_width].reshape(-1,self.rows,self.cat_width)
        col = lambda n: b[:,:,self.indices[n]]
        cat = lambda n: c[:,:,self.cat_indices[n]]
        age, phase = col('age_fraction')*self.seconds, col('self_frame_phase_s_over_3')*3
        good = (cat('sample_present')==1)&(cat('self_animation_internal_id_valid')==1)&(cat('self_animation_internal_id_token')==self.token)
        for n in ('sample_present','self_valid','enemy_valid','self_frame_phase_known','self_animation_speed_known','enemy_hp_valid','control_available'):
            good = good & (col(n)==1)
        good = good & (col('maintenance_active')==0) & (abs(col('self_animation_speed_over_3')*3-1)<1e-6)
        good = good & (cat('self_internal_restarted')==0) & (abs(phase+age-phase[:,-1:])<.04)
        good = good & (col('enemy_max_hp_over_5000')==col('enemy_max_hp_over_5000')[:,-1:])
        hp=col('enemy_hp_fraction')
        # 16..19 TAE is the current small-thrust running Heavy active window.
        # Include up to one observed 50ms history interval after its final tick.
        hit = (good[:,:-1]&good[:,1:] & (age[:,:-1]>age[:,1:])
               & (age[:,:-1]-age[:,1:]<=.076) & (hp[:,1:]<hp[:,:-1])
               & (phase[:,1:]>=16/30) & (phase[:,:-1]<=19/30+.05))
        return good[:,-1] & (age[:,-1]==0) & hit.any(axis=1)

    def context(self, obs):
        import torch
        if obs.ndim != 2 or obs.shape[1] != self.dimension:
            raise ValueError('running Heavy hit observation shape mismatch')
        if obs.device.type == 'cpu' and obs.shape[0] == 1:
            return torch.as_tensor(self._compute(obs.detach().numpy()), device=obs.device)
        return self._compute(obs)


class ResetMixPrior(RunningHeavyHitPrior):
    """Past observed hit in the same continuous attack, not a future outcome.

    Only currently verified reset sources are recognized. Roll attack needs no
    hit, as requested. The saved actual Guard mask still owns timing/admission.
    """
    def __init__(self, schema):
        super().__init__(schema)
        from .animation_categories import AnimationVocabulary
        vocabulary = AnimationVocabulary.from_manifest(schema['prefix_schema']['vocabulary'])
        self.light_tokens = tuple(vocabulary.token(i) for i in (27032000, 27032010))
        self.roll_attack_token = vocabulary.token(27032300)

    def running_heavy_source(self, obs):
        """Use the current observation only, including on misses."""
        if self.token < 3:
            raise ValueError('running heavy missing from the attack vocabulary')
        j=self.cat_start+(self.rows-1)*self.cat_width+self.cat_indices['self_animation_internal_id_token']
        return obs[:,j] == self.token

    def _mix_context(self, obs, configuration):
        import numpy as np
        import torch
        is_numpy = isinstance(obs, np.ndarray)
        b = obs[:, :self.rows*self.width].reshape(-1, self.rows, self.width)
        c = obs[:, self.cat_start:self.cat_start+self.rows*self.cat_width].reshape(-1, self.rows, self.cat_width)
        col = lambda n: b[:, :, self.indices[n]]
        cat = lambda n: c[:, :, self.cat_indices[n]]
        age = col('age_fraction') * self.seconds
        phase = col('self_frame_phase_s_over_3') * 3
        token = cat('self_animation_internal_id_token')
        good = (cat('sample_present') == 1) & (cat('self_animation_internal_id_valid') == 1)
        for name in ('sample_present', 'self_valid', 'self_frame_phase_known', 'self_animation_speed_known', 'control_available'):
            good = good & (col(name) == 1)
        good = (good & (col('maintenance_active') == 0)
                & (abs(col('self_animation_speed_over_3')*3-1) < 1e-6)
                & (token == token[:, -1:]) & (cat('self_internal_restarted') == 0)
                & (abs(phase + age - phase[:, -1:]) < .04))
        current = good[:, -1] & (age[:, -1] == 0)
        if configuration['version'] in (WHIFF_MIX_VERSION, OUTCOME_MIX_VERSION):
            # User331: a miss may reset too. Current reliable source and saved
            # legal mask are sufficient; no retrospective hit attribution.
            light = current & (((self.light_tokens[0] >= 3) & (token[:, -1] == self.light_tokens[0]))
                               | ((self.light_tokens[1] >= 3) & (token[:, -1] == self.light_tokens[1])))
            roll = current & (self.roll_attack_token >= 3) & (token[:, -1] == self.roll_attack_token)
            heavy = current & (self.token >= 3) & (token[:, -1] == self.token)
            return (light * configuration['light_attack_mix'] + roll * configuration['roll_attack_mix']
                    + heavy * configuration['running_heavy_attack_mix'])
        # Every history edge from a qualifying hit through the present must be
        # reliable. A hole, clock restart or intervening attack clears the cue.
        reliable = good & (col('enemy_valid') == 1) & (col('enemy_hp_valid') == 1)
        reliable = reliable & (col('enemy_max_hp_over_5000') == col('enemy_max_hp_over_5000')[:, -1:])
        gaps = age[:, :-1] - age[:, 1:]
        links = reliable[:, :-1] & reliable[:, 1:] & (gaps > 0) & (gaps <= .076)
        suffix = (np.cumprod(links[:, ::-1], axis=1)[:, ::-1].astype(bool) if is_numpy
                  else links.flip(1).long().cumprod(1).flip(1).bool())
        hp = col('enemy_hp_fraction')
        active = col('self_frame_attack0_active') == 1
        hit = (suffix & (hp[:, 1:] < hp[:, :-1]) & (hp[:, 1:] > 0)
               & (active[:, :-1] | active[:, 1:])).any(axis=1)
        light = current & hit & (((self.light_tokens[0] >= 3) & (token[:, -1] == self.light_tokens[0]))
                                 | ((self.light_tokens[1] >= 3) & (token[:, -1] == self.light_tokens[1])))
        roll = current & (self.roll_attack_token >= 3) & (token[:, -1] == self.roll_attack_token)
        heavy = current & hit & (self.token >= 3) & (token[:, -1] == self.token)
        return (light * configuration['light_hit_mix'] + roll * configuration['roll_attack_mix']
                + heavy * configuration['running_heavy_hit_mix'])

    def mixture(self, obs, configuration):
        import torch
        if obs.ndim != 2 or obs.shape[1] != self.dimension:
            raise ValueError('Guard mixture observation shape mismatch')
        if obs.device.type == 'cpu' and obs.shape[0] == 1:
            return torch.as_tensor(self._mix_context(obs.detach().numpy(), configuration), device=obs.device, dtype=obs.dtype)
        return self._mix_context(obs, configuration).to(obs.dtype)


def prepare_guard_reset_exploration(model, configuration, *, migrate=False):
    """Change only the saved distribution contract at a new rollout boundary."""
    from .full_tactic_policy import FullTacticMaskablePolicy
    if type(model.policy) is not FullTacticMaskablePolicy:
        raise ValueError('Guard reset exploration requires the explicit full15 policy')
    value = validate_guard_reset_exploration(configuration)
    policy = model.policy
    before = validate_guard_reset_exploration(getattr(policy, 'guard_reset_exploration', None))
    if model.policy_kwargs.get('guard_reset_exploration') != before:
        raise ValueError('Saved Guard reset exploration differs from policy configuration')
    if before == value:
        return None
    if not migrate:
        raise ValueError('checkpoint Guard reset exploration differs: explicit migration required')
    buffer = getattr(model, 'rollout_buffer', None)
    discarded = dict(pos=getattr(buffer, 'pos', 0), full=getattr(buffer, 'full', False),
                     last_observation_present=getattr(model, '_last_obs', None) is not None)
    if buffer is not None:
        buffer.reset()
    model._last_obs = None
    policy.guard_reset_exploration = deepcopy(value)
    model.policy_kwargs = {**model.policy_kwargs, 'guard_reset_exploration': deepcopy(value)}
    manifest = dict(version=VERSION, before=before, after=deepcopy(value),
                    old_rollout_discarded=discarded, old_samples_reinterpreted=False,
                    parameters_optimizer_and_rng_unchanged=True, requires_new_episode=True,
                    policy_distribution_changed=True, initialization_is_not_learning=True,
                    sampling_evaluation_and_PPO_share_distribution=True)
    model.guard_reset_exploration_migration_manifest = manifest
    return manifest
