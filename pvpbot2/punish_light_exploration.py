"""Frame-table timing prior for separately sampled neutral-stop first Light.

No reward, opponent plans or predicted collision enters eligibility. An
explicit optional distance threshold suppresses the exploration boost only.
The saved conditional distribution applies the same prior during PPO replay.
"""
from copy import deepcopy
import hashlib
import json
import math
import numpy as np

import torch
from .animation_categories import AnimationVocabulary
from .defense_roll_readout import _schema_layout
from .sprint_attack_distribution import SprintAttackDistribution
from sb3_contrib.common.maskable.distributions import MaskableCategorical

VERSION = 'frame_gap_neutral_first_light_exploration_v1'
START_RULE_V2 = 'source_calibrated_first_active_v2'
SOURCE_IDS = {10000000, 10020110, 10020111, 10020112, 10020113, 10020210}


def merge(windows):
    result = []
    for start, end in sorted(windows):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([float(start), float(end)])
    return result


def vulnerable_gaps(description):
    """Inter-hit gaps and final recovery, clipped at earliest known Dodge.

    Bullet spawn is treated as near melee only, per current task scope. This
    does not model persistent/remote projectiles. Optional iframes are included.
    A cancel earlier than a gap conservatively removes that opportunity.
    """
    cancels = [w['start_seconds'] for c in description.get('cancels', ())
               if c['kind'] == 'Dodge' for w in (c['regular'], c['light_equip_load']) if w]
    if not cancels:
        return []
    end = min(cancels)
    attacks = merge((w['start_seconds'], w['end_seconds']) for w in
                    description.get('attack_windows', []) + description.get('bullet_spawn_windows', []))
    iframes = merge((w['start_seconds'], w['end_seconds']) for w in description.get('iframes', []))
    intervals = []
    if attacks:
        intervals = [[a[1], min(end, attacks[i+1][0] if i+1 < len(attacks) else end)]
                     for i, a in enumerate(attacks)]
    elif 'Dodge' in description.get('labels', []) and iframes:
        intervals = [[iframes[-1][1], end]]
    for lo, hi in iframes:
        intervals = [part for a, b in intervals for part in
                     ([[a, b]] if hi <= a or lo >= b else [[a, min(b, lo)], [max(a, hi), b]])]
    return [[a, b] for a, b in intervals if b-a > .002]


def digest(config):
    return hashlib.sha256(json.dumps({k:v for k,v in config.items() if k != 'sha256'},
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def compile_config(frames, *, input_delay_bounds=(.015, .075), light_boost=2., neutral_boost=1.):
    own = frames.describe(27032000)
    windows = {}
    for identity in frames.catalog.entries.values():
        identifier = identity.identity.model_id
        gaps = vulnerable_gaps(frames.describe(identifier))
        if gaps:
            windows[str(identifier)] = gaps
    value = dict(version=VERSION, frame_catalog_sha256=frames.manifest['catalog']['sha256'],
        first_light_id=27032000, first_light_start_s=own['attack_windows'][0]['start_seconds'],
        stop_s=1/30, input_delay_bounds=list(input_delay_bounds), light_boost=light_boost,
        neutral_boost=neutral_boost, windows=windows, source_ids=sorted(SOURCE_IDS),
        near_bullets_only=True, own_playback_speed=1.)
    value['sha256'] = digest(value)
    return validate_config(value)


def validate_config(config):
    if config is None:
        return None
    c = deepcopy(config)
    if 'space_fit' in c:
        if 'geometry_fit' in c:
            raise ValueError('choose a single spatial policy calibration')
        from .space_policy import validate
        validate(c['space_fit'])
    if 'geometry_fit' in c:
        from .duel_contacts import validate
        validate(c['geometry_fit'])
    if 'contact_response' in c:
        from .thrust_response import validate_response
        validate_response(c['contact_response'])
    if 'stop_spacing' in c:
        from .stop_spacing import validate_fit
        validate_fit(c['stop_spacing'])
    transition = c.get('ready_stop_transition')
    if transition is not None:
        if (not isinstance(transition, dict) or set(transition) != {'animation_ids','minimum_phase_s','source_to_animation_s','evidence'}
                or transition['animation_ids'] != [10026020,10026030] or transition['minimum_phase_s'] != .1
                or type(transition['source_to_animation_s']) not in (int,float)
                or not .03 <= transition['source_to_animation_s'] <= .35
                or not isinstance(transition['evidence'],str) or not transition['evidence']
                or c.get('first_active_rule') != START_RULE_V2):
            raise ValueError('invalid ready-stop-transition calibration')
    expected_sources = SOURCE_IDS | ({10026020,10026030} if transition is not None else set())
    if (c.get('version') != VERSION or c.get('sha256') != digest(c)
            or c.get('source_ids') != sorted(expected_sources) or c.get('first_light_id') != 27032000
            or c.get('stop_s') != 1/30 or c.get('own_playback_speed') != 1.):
        raise ValueError('punish Light contract mismatch')
    lo, hi = c['input_delay_bounds']
    keep = c.get('keep_boost', 0.)
    if (not 0 <= lo <= hi <= .15 or not 0 <= c['light_boost'] <= 12
            or not 0 <= c['neutral_boost'] <= 4 or isinstance(keep, bool)
            or not isinstance(keep, (int, float)) or not math.isfinite(keep) or not 0 <= keep <= 4):
        raise ValueError('invalid timing/exploration bounds')
    rule=c.get('first_active_rule')
    if 'running_heavy_fit' in c:
        fit=c['running_heavy_fit']
        if (rule!=START_RULE_V2 or not isinstance(fit,dict)
                or set(fit)!={'version','source_sha','retain'}
                or fit['version']!='running_heavy_exploration_v1'
                or not isinstance(fit['source_sha'],str) or len(fit['source_sha'])!=64
                or any(x not in '0123456789abcdef' for x in fit['source_sha'])
                or type(fit['retain']) not in (int,float) or not math.isfinite(fit['retain'])
                or not 0<fit['retain']<=1):
            raise ValueError('invalid running heavy exploration fit')
    minimum=c.get('exploration_min_distance_m')
    if minimum is not None and (rule != START_RULE_V2 or isinstance(minimum,bool)
            or not isinstance(minimum,(int,float)) or not math.isfinite(minimum)
            or not 0 <= minimum <= 20):
        raise ValueError('invalid exploration-only distance threshold')
    band=c.get('exploration_distance_band')
    if band is not None:
        values=band.get('metres') if isinstance(band,dict) else None
        scale=band.get('peak_multiplier') if isinstance(band,dict) else None
        if (rule != START_RULE_V2 or not isinstance(values,list) or len(values)!=4
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in values)
                or not 0<=values[0]<values[1]<=values[2]<values[3]<=20
                or type(scale) not in (int,float) or not math.isfinite(scale) or not 1<=scale<=2):
            raise ValueError('invalid temporary exploration distance band')
    movement=c.get('post_hit_movement')
    if movement is not None:
        if (not isinstance(movement,dict) or set(movement)!={'seconds','direction_bonus','sprint_hold_bonus'}
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in movement.values())
                or not 0 < movement['seconds'] <= 1.5 or not 0 <= movement['direction_bonus'] <= 4
                or not 0 <= movement['sprint_hold_bonus'] <= 2):
            raise ValueError('invalid post-hit movement preference')
    if rule is not None:
        delays=c.get('source_to_animation_s')
        if (rule != START_RULE_V2 or not isinstance(delays,dict)
                or set(delays) != {'direct_idle','neutral_stop','moving_sprint','transition_stop'}
                or any(isinstance(v,bool) or not isinstance(v,(int,float))
                       or not math.isfinite(v) or not .03 <= v <= .35 for v in delays.values())
                or not isinstance(c.get('early_bonus_fraction',0),(int,float))
                or not 0 <= c.get('early_bonus_fraction',0) <= 1):
            raise ValueError('invalid calibrated first-active timing rule')
    for gaps in c['windows'].values():
        if any(not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b) for a,b in gaps):
            raise ValueError('invalid frame gap')
    return c


class TimingPrior:
    def __init__(self, schema, config):
        self.config = validate_config(config)
        base, self.dimension = _schema_layout(schema)
        offset = (base['short_shape'][0]-1)*base['short_shape'][1]
        self.indices = {n:offset+i for i,n in enumerate(base['short_names'])}
        cat = schema['prefix_schema']
        self.tail = {n:schema['prefix_dimension']+i for i,n in enumerate(schema['appended_names'])}
        self.cat = {n:cat['prefix_dimension']+i for i,n in enumerate(cat['appended_names'])}
        vocab = AnimationVocabulary.from_manifest(cat['vocabulary'])
        self.contacts = None
        self.spatial = None
        if 'space_fit' in self.config:
            from .space_policy import SpacePolicy
            self.spatial = SpacePolicy(schema, self.config['space_fit'])
        if 'geometry_fit' in self.config:
            from .duel_contacts import Contacts
            self.contacts = Contacts(self.config['geometry_fit'], vocab, self.indices, self.cat,
                                     base['short_shape'][1])
        self.spacing = None
        if 'stop_spacing' in self.config:
            from .stop_spacing import StopSpacing
            self.spacing = StopSpacing(self.config['stop_spacing'], vocab, self.indices, self.cat)
        self.base_source_tokens = [vocab.token(i) for i in sorted(SOURCE_IDS)]
        self.source_tokens = [vocab.token(i) for i in self.config['source_ids']]
        self.ready_transition_tokens = [vocab.token(i) for i in self.config.get('ready_stop_transition',{}).get('animation_ids',[])]
        self.idle_token = vocab.token(10000000)
        self.back_roll_token = vocab.token(27111)
        if 'running_heavy_fit' in self.config:
            self.running_heavy_token = vocab.token(27032210)
            if self.running_heavy_token<3:
                raise ValueError('missing running heavy token')
        self.transition_tokens = [vocab.token(i) for i in (10026020,10026030)]
        width = max(len(v) for v in config['windows'].values())
        table = torch.zeros((len(vocab.identities)+3, width, 2))
        for identity in vocab.identities:
            for i, pair in enumerate(config['windows'].get(str(identity), [])):
                table[vocab.token(identity), i] = torch.tensor(pair)
        self.table = table
        self._tables = {}
        self.post_hit_prior = None
        if config.get('post_hit_movement') is not None:
            from .post_hit_exploration import PostHitMovementPrior
            self.post_hit_prior = PostHitMovementPrior(schema,config['post_hit_movement'])

    def single_context(self, obs):
        """Same float32 predicates for the one-row environment/CPU hot path."""
        if obs.ndim != 1 or len(obs) != self.dimension:
            raise ValueError('punish Light scalar observation mismatch')
        col = lambda n: obs[self.indices[n]]
        category = lambda who, field: obs[self.cat[f'animation_history_30_{who}_animation_internal_id_{field}']]
        source = (all(col(n)==1 for n in ('sample_present','self_valid','control_available',
            'control_state_observed','held_keys_observed','pending_observed','self_frame_phase_known','self_animation_speed_known'))
            and 0<=col('self_age_over_1')<=.075 and col('maintenance_active')==0
            and obs[self.cat['animation_history_30_sample_present']]==1
            and obs[self.cat['animation_history_30_age_fraction']]==0 and category('self','valid')==1
            and abs(col('self_animation_speed_over_3')*np.float32(3)-1)<1e-6
            and all(col(n)==0 for n in ('pending_roll','pending_light','pending_heavy','held_mouse_left','held_mouse_right','held_shift','held_e'))
            and all(obs[self.tail[n]]==0 for n in ('self_guard_active','self_charge_active','held_guard','held_heavy','held_skill'))
            and category('self','token') in self.source_tokens)
        ready_transition = category('self','token') in self.ready_transition_tokens
        if ready_transition:
            source = source and col('self_frame_phase_s_over_3') >= np.float32(self.config['ready_stop_transition']['minimum_phase_s']/3)
        enemy = category('enemy','token')
        opportunity = False
        strength = 0.
        if (source and category('enemy','valid')==1 and col('enemy_valid')==1
                and 0<=col('enemy_age_over_1')<=.075 and col('enemy_frame_phase_known')==1
                and col('enemy_animation_speed_known')==1 and np.isfinite(enemy)
                and enemy==np.floor(enemy) and 3<=enemy<len(self.table)):
            phase,speed=col('enemy_frame_phase_s_over_3')*np.float32(3),col('enemy_animation_speed_over_3')*np.float32(3)
            if np.isfinite(phase) and np.isfinite(speed) and phase>=0 and speed>0:
                cfg=self.config
                gap=self.table.numpy()[int(enemy)]
                if cfg.get('first_active_rule') == START_RULE_V2:
                    braking=category('self','token')!=self.idle_token and col('held_space')==1
                    direct=(category('self','token')==self.idle_token
                        and col('self_frame_phase_s_over_3')*3>=.1
                        and all(col('held_'+k)==0 for k in 'wasd'))
                    transitional=braking and any(obs[self.cat[f'animation_history_30_self_animation_{k}_valid']]==1
                        and obs[self.cat[f'animation_history_30_self_animation_{k}_token']] in self.transition_tokens for k in ('a','b'))
                    delay=cfg['source_to_animation_s']['direct_idle' if direct else 'transition_stop' if transitional else 'moving_sprint' if braking else 'neutral_stop']
                    if ready_transition:delay=cfg['ready_stop_transition']['source_to_animation_s']
                    contact=phase+speed*np.float32(cfg['first_light_start_s']+delay)
                    fits=(contact>=gap[:,0])&(contact<gap[:,1])
                    opportunity=bool(fits.any())
                    if opportunity:
                        valid=gap[fits]
                        strength=float(np.max(1+cfg.get('early_bonus_fraction',0)*(valid[:,1]-contact)/(valid[:,1]-valid[:,0])))
                else:
                    lo,hi=(np.float32(cfg['stop_s']+cfg['first_light_start_s']+d) for d in cfg['input_delay_bounds'])
                    opportunity=bool(((phase+speed*lo>gap[:,0]+np.float32(.001))
                        &(phase+speed*hi<gap[:,1]-np.float32(.001))).any())
        minimum=self.config.get('exploration_min_distance_m')
        if minimum is not None and not (col('position_valid')==1
                and np.isfinite(col('distance_over_20'))
                and col('distance_over_20')>np.float32(minimum/20)):
            strength=0.
        band=self.config.get('exploration_distance_band')
        if band is not None and strength and col('position_valid')==1 and np.isfinite(col('distance_over_20')):
            a,b,c,d=(np.float32(v/20) for v in band['metres'])
            distance=col('distance_over_20')
            blend=np.maximum(np.float32(0),np.minimum(np.float32(1),np.minimum((distance-a)/(b-a),(d-distance)/(d-c))))
            strength*=float(1+(band['peak_multiplier']-1)*blend)
        # A predicted punish *after* their hitbox does not account for being
        # interrupted *by* it. Scale only the old exploration bonuses. The
        # network still has its full action support and can initiate freely.
        fit=self.config.get('running_heavy_fit')
        if (fit and strength and enemy==self.running_heavy_token
                and phase<np.float32(16/30) and col('position_valid')==1
                and 0<=col('distance_over_20')<=1):
            distance=col('distance_over_20')*np.float32(20.)
            outer=min(1.,max(0.,(distance-np.float32(6.))*np.float32(2.)))
            strength*=fit['retain']+(1.-fit['retain'])*float(outer)
        reach=(self.config.get('contact_response') or {}).get('reach_fit')
        if reach and strength and enemy==self.back_roll_token:
            # Existing ground-only exploration applies above 3.4 m. A retreat
            # at this range moves away even if the timing alone would fit.
            strength*=1.-.96*reach['scale']
        result=dict(stop_light_source=bool(source),punish_opportunity=opportunity)
        if self.config.get('first_active_rule')==START_RULE_V2:result['punish_strength']=strength
        if self.spacing is not None:
            result['stop_light_delta'] = self.spacing.one(obs) if source and not opportunity else 0.
        if self.post_hit_prior is not None:
            movable=(category('self','token') in self.base_source_tokens or col('self_frame_attack_count_over_32')>0)
            result['post_hit_movement']=bool(movable and self.post_hit_prior._compute(obs[None,:])[0])
        return result

    def context(self, obs):
        result = self._base_context(obs)
        if getattr(self, 'contacts', None) is not None:
            result['contact_delta'] = self.contacts(obs)
        if getattr(self, 'spatial', None) is not None:
            result['space_delta'] = self.spatial(obs)
        return result

    def _base_context(self, obs):
        if obs.ndim != 2 or obs.shape[1] != self.dimension:
            raise ValueError('punish Light observation mismatch')
        if obs.device.type=='cpu' and obs.shape[0]==1 and obs.dtype==torch.float32:
            values=self.single_context(obs.detach().numpy()[0])
            return {k:torch.tensor([v],device=obs.device,dtype=obs.dtype if k in ('punish_strength','stop_light_delta') else torch.bool) for k,v in values.items()}
        col = lambda n: obs[:, self.indices[n]]
        category = lambda who, field: obs[:, self.cat[f'animation_history_30_{who}_animation_internal_id_{field}']]
        ready = ((col('sample_present') == 1) & (col('self_valid') == 1)
                 & (col('self_age_over_1') >= 0) & (col('self_age_over_1') <= .075)
                 & (col('control_available') == 1) & (col('control_state_observed') == 1)
                 & (col('maintenance_active') == 0) & (col('held_keys_observed') == 1)
                 & (obs[:,self.cat['animation_history_30_sample_present']] == 1)
                 & (obs[:,self.cat['animation_history_30_age_fraction']] == 0)
                 & (category('self','valid') == 1))
        ready &= ((col('self_frame_phase_known') == 1) & (col('self_animation_speed_known') == 1)
                  & ((col('self_animation_speed_over_3')*3-1).abs() < 1e-6)
                  & (col('pending_observed') == 1))
        for name in ('pending_roll','pending_light','pending_heavy','held_mouse_left','held_mouse_right','held_shift','held_e'):
            ready &= col(name) == 0
        for name in ('self_guard_active','self_charge_active','held_guard','held_heavy','held_skill'):
            ready &= obs[:,self.tail[name]] == 0
        source = ready & torch.isin(category('self','token'), torch.tensor(self.source_tokens, device=obs.device))
        ready_transition = torch.isin(category('self','token'), torch.tensor(self.ready_transition_tokens, device=obs.device))
        if self.ready_transition_tokens:
            source &= (~ready_transition) | (col('self_frame_phase_s_over_3') >= self.config['ready_stop_transition']['minimum_phase_s']/3)
        enemy = category('enemy','token')
        valid_enemy = ((category('enemy','valid') == 1) & (col('enemy_valid') == 1)
            & (col('enemy_age_over_1') >= 0) & (col('enemy_age_over_1') <= .075)
            & (col('enemy_frame_phase_known') == 1) & (col('enemy_animation_speed_known') == 1)
            & torch.isfinite(enemy) & (enemy == enemy.floor()) & (enemy >= 3) & (enemy < len(self.table)))
        indices = torch.where(valid_enemy, enemy, 0).long()
        key = (str(obs.device), obs.dtype)
        if key not in self._tables:
            self._tables[key] = self.table.to(device=obs.device, dtype=obs.dtype)
        gap = self._tables[key][indices]
        phase, speed = col('enemy_frame_phase_s_over_3')*3, col('enemy_animation_speed_over_3')*3
        cfg = self.config
        if cfg.get('first_active_rule') == START_RULE_V2:
            braking=(category('self','token')!=self.idle_token)&(col('held_space')==1)
            direct=(category('self','token')==self.idle_token)&(col('self_frame_phase_s_over_3')*3>=.1)
            for k in 'wasd':direct &= col('held_'+k)==0
            delays=cfg['source_to_animation_s']
            transitional=torch.zeros_like(braking)
            for k in ('a','b'):
                transitional |= (obs[:,self.cat[f'animation_history_30_self_animation_{k}_valid']]==1)&torch.isin(
                    obs[:,self.cat[f'animation_history_30_self_animation_{k}_token']],torch.tensor(self.transition_tokens,device=obs.device))
            transitional &= braking
            delay=torch.where(direct,delays['direct_idle'],torch.where(transitional,delays['transition_stop'],
                torch.where(braking,delays['moving_sprint'],delays['neutral_stop'])))
            if self.ready_transition_tokens:
                delay=torch.where(ready_transition,cfg['ready_stop_transition']['source_to_animation_s'],delay)
            contact=phase+speed*(cfg['first_light_start_s']+delay)
            if 'running_heavy_fit' in cfg:
                # Round after addition, as in single_context. The old policy
                # keeps its historical batch rounding at gap boundaries.
                def start(key):
                    return obs.new_tensor(cfg['first_light_start_s']+delays[key])
                arrival=torch.where(direct,start('direct_idle'),torch.where(transitional,
                    start('transition_stop'),torch.where(braking,start('moving_sprint'),start('neutral_stop'))))
                if self.ready_transition_tokens:
                    arrival=torch.where(ready_transition,
                        cfg['first_light_start_s']+cfg['ready_stop_transition']['source_to_animation_s'],arrival)
                contact=torch.where(enemy==self.running_heavy_token,phase+speed*arrival,contact)
            # An exploration preference, not a guaranteed hit: only the
            # estimated START of our active frames must enter the gap.
            fit_segments=(contact[:,None]>=gap[:,:,0])&(contact[:,None]<gap[:,:,1])
            fits=fit_segments.any(1)
            strength=torch.where(fit_segments,1+cfg.get('early_bonus_fraction',0)
                *(gap[:,:,1]-contact[:,None])/(gap[:,:,1]-gap[:,:,0]).clamp_min(1e-6),0.).amax(1)
        else:
            low, high = (cfg['stop_s'] + cfg['first_light_start_s'] + d for d in cfg['input_delay_bounds'])
            earliest, latest = phase + speed*low, phase + speed*high
            fits = ((earliest[:,None] > gap[:,:,0]+.001) & (latest[:,None] < gap[:,:,1]-.001)).any(1)
        opportunity = source & valid_enemy & torch.isfinite(phase) & torch.isfinite(speed) & (phase>=0) & (speed>0) & fits
        minimum=cfg.get('exploration_min_distance_m')
        if minimum is not None:
            distance_eligible=(col('position_valid')==1)&torch.isfinite(col('distance_over_20'))&(col('distance_over_20')>minimum/20)
            strength=torch.where(distance_eligible,strength,0.)
        band=cfg.get('exploration_distance_band')
        if band is not None:
            a,b,c,d=(v/20 for v in band['metres'])
            distance=col('distance_over_20')
            blend=torch.minimum((distance-a)/(b-a),(d-distance)/(d-c)).clamp(0,1)
            blend=torch.where((col('position_valid')==1)&torch.isfinite(distance),blend,0.)
            strength*=1+(band['peak_multiplier']-1)*blend
        fit=cfg.get('running_heavy_fit')
        if fit:
            distance=col('distance_over_20')*20.
            startup=((enemy==self.running_heavy_token)&(phase<16/30)&(col('position_valid')==1)
                     &(distance>=0)&(distance<=20))
            outer=((distance-6.)*2.).clamp(0.,1.)
            scale=fit['retain']+(1.-fit['retain'])*outer
            strength=torch.where(startup,strength*scale,strength)
        reach=(cfg.get('contact_response') or {}).get('reach_fit')
        if reach:
            strength=torch.where(enemy==self.back_roll_token,strength*(1.-.96*reach['scale']),strength)
        result=dict(stop_light_source=source, punish_opportunity=opportunity)
        if cfg.get('first_active_rule')==START_RULE_V2:
            result['punish_strength']=torch.where(opportunity,strength,0.)
        if self.spacing is not None:
            result['stop_light_delta']=torch.where(source & ~opportunity, self.spacing.batch(obs), 0.)
        if self.post_hit_prior is not None:
            movable=torch.isin(category('self','token'),torch.tensor(self.base_source_tokens,device=obs.device))|(col('self_frame_attack_count_over_32')>0)
            result['post_hit_movement']=movable & self.post_hit_prior.context(obs)
        return result


class PunishLightDistribution(SprintAttackDistribution):
    """Exact joint probability, including one neutral/Keep conditional variant."""
    def __init__(self, *args, punish_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.punish_config = validate_config(punish_config)

    def proba_distribution(self, action_logits):
        self.contact_delta = None
        self.space_delta = None
        super().proba_distribution(action_logits)
        self._direction_logits = action_logits[:, :9]
        self._sprint_logits = action_logits[:, 9:12]
        self.stop_light_source = torch.zeros_like(self.running)
        self.punish_opportunity = torch.zeros_like(self.running)
        self.punish_strength = torch.ones_like(self.running,dtype=action_logits.dtype)
        self.stop_light_delta = None
        self.post_hit_movement = torch.zeros_like(self.running)
        self._direction_masks = torch.ones_like(self._direction_logits, dtype=torch.bool)
        self._sprint_masks = torch.ones_like(self._sprint_logits, dtype=torch.bool)
        self._prior_dirty = True
        return self

    def set_context(self, *, stop_light_source, punish_opportunity, punish_strength=None, post_hit_movement=None, stop_light_delta=None, contact_delta=None, space_delta=None, **kwargs):
        self.contact_delta = contact_delta
        self.space_delta = space_delta
        super().set_context(**kwargs)
        self.stop_light_source, self.punish_opportunity = stop_light_source, punish_opportunity
        self.stop_light_delta = stop_light_delta
        if punish_strength is not None:self.punish_strength=punish_strength
        if post_hit_movement is not None:self.post_hit_movement=post_hit_movement
        self._prior_dirty = True
        return self

    def apply_masking(self, masks):
        super().apply_masking(masks)
        if (self.contact_delta is not None or self.space_delta is not None) and self.guard_reset_mix is None:
            self.distributions[2] = self._tactic_categorical(self._tactic_logits, self._base_tactic_masks)
        self._direction_masks = (torch.ones_like(self._direction_logits, dtype=torch.bool) if masks is None
            else torch.as_tensor(masks,device=self.running.device,dtype=torch.bool).reshape(-1,self.total_logits)[:,:9])
        self._sprint_masks = (torch.ones_like(self._sprint_logits, dtype=torch.bool) if masks is None
            else torch.as_tensor(masks,device=self.running.device,dtype=torch.bool).reshape(-1,self.total_logits)[:,9:12])
        self._refresh_prior()

    def _contact_logits(self, logits, masks):
        if self.contact_delta is None:
            return logits
        from .duel_contacts import redistribute
        return redistribute(logits, masks, self.contact_delta)

    def _tactic_categorical(self, logits, masks, *, defer=False, stop_light=False):
        if self.space_delta is not None:
            from .space_policy import tactic_distribution
            mixture, delta = self.guard_reset_mix, self.space_delta
            running = self.running & ~self.jumping
            # In actual run, only the existing neutral + Keep executor branch
            # requests a stop into ordinary R1. A running R1 has a different
            # contact curve and must not receive that ordinary Light bias.
            if not stop_light:
                delta = delta.clone()
                delta[:, 0] = torch.where(running, 0., delta[:, 0])
                if delta.shape[1] == 8:
                    # All positive light probes used a neutral stop. A different
                    # movement choice must not inherit their hit timing.
                    delta[:, 0] = delta[:, 0].clamp_max(0.)
                    delta[:, 7] = 0.
            if defer and self.lazy_conditional_inference:
                from .sprint_attack_distribution import _DeferredTactic
                return _DeferredTactic(lambda: tactic_distribution(logits, masks, mixture, delta, running))
            return tactic_distribution(logits, masks, mixture, delta, running)
        return super()._tactic_categorical(self._contact_logits(logits, masks), masks, defer=defer)

    def _movement_logits_with_prior(self, direction_mask, sprint_mask, tactic_mask):
        active = self.punish_opportunity & tactic_mask[:,2]
        direction = self._direction_logits.clone()
        if self.contact_delta is not None:
            step = torch.where(~tactic_mask[:,1], self.contact_delta[:,1], 0.)
            direction[:,1] += step.clamp(min=0)
            direction[:,3] += (-step).clamp(min=0)
        if self.space_delta is not None:
            # A positive suggestion favours W and a negative one S. Keep
            # diagonals available near the edge, subject to the original mask.
            step = torch.where(tactic_mask[:,0] & ~tactic_mask[:,1], self.space_delta[:,2], 0.)
            direction[:,1] += step.clamp(min=0)
            direction[:,3] += (-step).clamp(min=0)
            direction[:,[5,8]] += .5 * step[:,None].clamp(min=0)
            direction[:,[6,7]] += .5 * (-step[:,None]).clamp(min=0)
            if self.space_delta.shape[1] == 8:
                ready = tactic_mask[:,0] & ~tactic_mask[:,1] & tactic_mask[:,2] & sprint_mask[:,0]
                neutral = torch.where(ready & direction_mask[:,0], self.space_delta[:,5], 0.)
                direction[:,0] += neutral
        direction[:,0] += active.to(direction.dtype)*self.punish_strength*self.punish_config['neutral_boost']
        movement = self.punish_config.get('post_hit_movement')
        if movement:
            direction[:,[1,3,5,6,7,8]] += self.post_hit_movement.to(direction.dtype)[:,None]*movement['direction_bonus']
        sprint = None
        keep_bonus = self.punish_config.get('keep_boost', 0.)
        if keep_bonus or movement:
            sprint = self._sprint_logits.clone()
            branch = active & direction_mask[:,0] & sprint_mask[:,0]
            sprint[:,0] += branch.to(sprint.dtype)*self.punish_strength*keep_bonus
            if movement:
                sprint[:,1] += (self.post_hit_movement & ~(active & (self.punish_strength>0))).to(sprint.dtype)*movement['sprint_hold_bonus']
        if self.space_delta is not None and self.space_delta.shape[1] == 8:
            if sprint is None:
                sprint = self._sprint_logits.clone()
            sprint[:,0] += torch.where(ready & direction_mask[:,0], self.space_delta[:,6], 0.)
        return active, direction, sprint

    def _refresh_prior(self):
        self._prior_dirty = False
        active, direction, sprint = self._movement_logits_with_prior(
            self._direction_masks, self._sprint_masks, self._base_tactic_masks)
        self.distributions[0] = MaskableCategorical(logits=direction,masks=self._direction_masks)
        if sprint is not None:
            self.distributions[1] = MaskableCategorical(logits=sprint,masks=self._sprint_masks)
        # Only Light is exempt from the running-direction gate in neutral-stop.
        zero = torch.zeros_like(self.running,dtype=torch.long)
        masks = self._base_tactic_masks.clone()
        blocked = self._blocked_for(zero,zero)
        masks[:,3] &= ~blocked
        if self.require_w_100ms: masks[:,4] &= ~blocked
        if self._heavy_scope_v2(): masks[:,3] &= ~self._heavy_blocked_for(zero)
        logits = self._tactic_logits.clone()
        logits[:,2] += self._special_light_offset(active, logits.dtype)
        self._stop_light_empty = ~masks.any(-1)
        self.stop_light_tactic = self._tactic_categorical(logits, self._dummy_if_empty(masks),
                                                         defer=True, stop_light=True)
        self._support_needs_validation = True

    def _empty_tactic_for(self, directions, sprints):
        return torch.where(self._special(directions, sprints), self._stop_light_empty,
                           super()._empty_tactic_for(directions, sprints))

    def _special(self, directions, sprints):
        return self.stop_light_source & (directions==0) & (sprints==0)

    def _special_light_offset(self, active, dtype):
        offset = active.to(dtype) * self.punish_strength * self.punish_config['light_boost']
        if self.stop_light_delta is not None:
            offset = offset + self.stop_light_delta
        return offset

    def sample_fixed_controls(self, mask, direction_index, sprint_index):
        """Single CPU row with one reachable direction/sprint pair and no Roll.

        Build only the conditional tactical distribution the two fixed controls
        can reach. Preserve each native categorical draw and normalization.
        """
        device = self.running.device
        direction = torch.tensor([direction_index], dtype=torch.long, device=device)
        sprint = torch.tensor([sprint_index], dtype=torch.long, device=device)
        selected, special = self._single_tactic_branch(mask,direction,sprint)
        for size, index in ((9, direction_index), (3, sprint_index)):
            point = torch.zeros((1, size), device=device, dtype=self._tactic_logits.dtype)
            point[:, index] = 1
            torch.distributions.Categorical(probs=point).sample()
        choice = torch.distributions.Categorical(probs=selected.probs)
        if not special:
            choice = torch.distributions.Categorical(probs=choice.probs)
        tactic = choice.sample()
        return torch.stack((direction, sprint, tactic), 1), selected.log_prob(tactic)

    def _single_tactic_branch(self, mask, direction, sprint):
        allowed = torch.as_tensor(mask[:, 12:], dtype=torch.bool, device=self.running.device).clone()
        special = bool(self._special(direction, sprint)[0])
        blocked = bool(self._blocked_for(direction, sprint)[0])
        logits = self._tactic_logits
        if special:
            logits = logits.clone()
            active = self.punish_opportunity & allowed[:, 2]
            logits[:, 2] += self._special_light_offset(active, logits.dtype)
        if blocked:
            if not special:
                allowed[:, 2] = False
            allowed[:, 3] = False
            if self.require_w_100ms:
                allowed[:, 4] = False
        elif self._heavy_scope_v2() and bool(self._heavy_blocked_for(sprint)[0]):
            allowed[:, 3] = False
        if not allowed.any():
            raise ValueError('reachable direction/sprint branch has no legal tactic')
        selected = self._tactic_categorical(logits, allowed, stop_light=special)
        return selected, special

    def sample_variable_controls(self, mask):
        """One CPU row with None always legal and no retreat mixture mass."""
        direction_mask = torch.as_tensor(mask[:,:9],dtype=torch.bool,device=self.running.device)
        sprint_mask = torch.as_tensor(mask[:,9:12],dtype=torch.bool,device=self.running.device)
        tactic_mask = torch.as_tensor(mask[:,12:],dtype=torch.bool,device=self.running.device)
        _, direction_logits, sprint_logits = self._movement_logits_with_prior(direction_mask,sprint_mask,tactic_mask)
        direction_dist = MaskableCategorical(logits=direction_logits,masks=direction_mask)
        if sprint_logits is None:
            sprint_dist = self.distributions[1]
            sprint_dist.apply_masking(sprint_mask)
        else:
            sprint_dist = MaskableCategorical(logits=sprint_logits,masks=sprint_mask)
        direction, sprint = direction_dist.sample(), sprint_dist.sample()
        branch, special = self._single_tactic_branch(mask,direction,sprint)
        choice = torch.distributions.Categorical(probs=branch.probs)
        if not special:
            choice = torch.distributions.Categorical(probs=choice.probs)
        tactic = choice.sample()
        actions = torch.stack((direction,sprint,tactic),1)
        return actions, direction_dist.log_prob(direction)+sprint_dist.log_prob(sprint)+branch.log_prob(tactic)

    def _tactic_for(self, directions, sprints):
        if self._prior_dirty:self._refresh_prior()
        if self.lazy_conditional_inference and bool(self._special(directions, sprints)[0]):
            return torch.distributions.Categorical(probs=self.stop_light_tactic.probs)
        normal = super()._tactic_for(directions,sprints)
        if self.lazy_conditional_inference:
            return torch.distributions.Categorical(probs=normal.probs)
        return torch.distributions.Categorical(probs=torch.where(self._special(directions,sprints)[:,None],
            self.stop_light_tactic.probs,normal.probs))

    def log_prob(self, actions):
        if self._prior_dirty:self._refresh_prior()
        direction,sprint,tactic = actions.reshape(-1,3).long().unbind(1)
        if self.lazy_conditional_inference:
            self._validate_conditional_support()
            if bool(self._special(direction, sprint)[0]):
                return (self.distributions[0].log_prob(direction)+self.distributions[1].log_prob(sprint)
                        +self.stop_light_tactic.log_prob(tactic))
            return super().log_prob(actions)
        original = super().log_prob(actions)
        return torch.where(self._special(direction,sprint),
            self.distributions[0].log_prob(direction)+self.distributions[1].log_prob(sprint)
            +self.stop_light_tactic.log_prob(tactic), original)

    def entropy(self):
        if self._prior_dirty:self._refresh_prior()
        zero = torch.zeros_like(self.running,dtype=torch.long)
        normal = super()._tactic_for(zero,zero)
        mass = self.distributions[0].probs[:,0]*self.distributions[1].probs[:,0]*self.stop_light_source
        return super().entropy()+mass*(self.stop_light_tactic.entropy()-normal.entropy())

    def sample(self):
        if self._prior_dirty:self._refresh_prior()
        return super().sample()

    def mode(self):
        if self._prior_dirty:self._refresh_prior()
        return super().mode()
