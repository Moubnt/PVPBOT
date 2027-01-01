"""Exact direction/sprint-conditioned tactical masking; no game/input effects.

Legacy transport remains MultiDiscrete[9,3,4]; explicit full-tactic migration
uses [9,3,15] with a measured 100ms W condition. PPO records the original direction,
sprint and tactic and evaluates the SAME joint probability used to sample.
The existing observation saves the actual-run flag, categorical identity and
held controls; PPO recomputes the same tactic mask for the sampled (d,s) pair.
"""
from __future__ import annotations

import torch
from sb3_contrib.common.maskable.distributions import (
    MaskableCategorical, MaskableMultiCategoricalDistribution,
)

from .sprint_attack_gate import (
    REVIEWED_SPRINT_LOCOMOTION_IDS, REVIEWED_STANDING_NEUTRAL_ID, VERSION as GATE_VERSION,
    MOVE_CANCEL_LEAD_OVER_3, REVIEWED_CROUCH_SPRINT_ENTRY_IDS,
)
from .attack_facing_gate import (VERSION as FACING_VERSION, FORWARD_DIRECTION_VERSION,
    LANDING_DIRECTION_VERSION, LANDING_SCOPE_VERSIONS, INTRINSIC_LANDRUN_VERSION, INTRINSIC_LANDRUN_IDS,
    INTRINSIC_RUN_SCOPE_VERSIONS,
    FORWARD_RULE_VERSIONS, JUMP_SOURCE_IDS,
    AIRBORNE_SOURCE_IDS_V3, LANDING_SPRINT_ENTRY_IDS,
                                  normalize_rule, cosine_threshold)
from .heavy_tap_scope import normalize_heavy_tap_scope, VERSION as HEAVY_SCOPE_V2

SAFE_DIRECTIONS = (1,)  # Current production baseline; WA/WD await actual-hit experiments.
DISTRIBUTION_VERSION = "w-only-direction-sprint-with-standing-neutral-tactics-v3"
FULL_TACTIC_DISTRIBUTION_VERSION = "stance-and-move-sprint-intent-actual-run-w100ms-full-tactics-v4"


class _DeferredTactic:
    """Construct an inference-only conditional categorical on first use."""
    def __init__(self, factory):
        self._factory, self._distribution = factory, None

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        if self._distribution is None:
            self._distribution = self._factory()
        return getattr(self._distribution, name)


def sprint_attack_observation_layout(schema):
    """Resolve the existing saved schema strictly; never guess numeric offsets.

    These metadata lookups do not add observation dimensions or parameters.
    Category numbers are used only as equality keys, never ordinal magnitudes.
    """
    from .animation_categories import validate_animation_category_schema
    from .defense_semantic_policy import _schema_layout
    vocabulary = validate_animation_category_schema(schema)
    base, dimension, _ = _schema_layout(schema)
    prefix = schema["prefix_dimension"]
    count, width = base["short_shape"]
    current = (count - 1) * width
    required = ("sample_present", "self_valid", "self_age_over_1", "held_keys_observed", "held_space",
                "held_w", "held_a", "held_s", "held_d",
                "control_state_observed", "control_available", "maintenance_active")
    if any(name not in base["short_names"] for name in required):
        raise ValueError("sprint attack policy requires named current source/control validity fields")
    indices = {name: current + base["short_names"].index(name) for name in required}
    for name in ('enemy_valid','enemy_age_over_1','position_valid','facing_valid',
                 'self_toward_enemy','distance_over_20'):
        if name in base['short_names']:indices[name]=current+base['short_names'].index(name)
    for key,name in (('move_known','self_frame_Move_regular_known'),('move_open','self_frame_Move_regular_open'),
                     ('move_time','self_frame_Move_regular_time_over_3'),('move_phase_known','self_frame_phase_known')):
        if name in base['short_names']:indices[key]=current+base['short_names'].index(name)
    last = schema["history_shape"][0] - 1
    for key, name in (("category_present", f"animation_history_{last:02d}_sample_present"),
                      ("category_age", f"animation_history_{last:02d}_age_fraction"),
                      ("category_token", f"animation_history_{last:02d}_self_animation_internal_id_token"),
                      ("category_valid", f"animation_history_{last:02d}_self_animation_internal_id_valid"),
                      ("running_flag", "self_running_attack_direction_guard")):
        if name not in schema["appended_names"]:
            raise ValueError("sprint attack policy requires the saved current categorical history and run flag")
        indices[key] = prefix + schema["appended_names"].index(name)
    known = set(vocabulary.identities) & REVIEWED_SPRINT_LOCOMOTION_IDS
    # Unknown=1 is never included: that would classify every unseen animation
    # as locomotion. A wholly incompatible vocabulary must fail explicitly.
    tokens = sorted(vocabulary.token(identity) for identity in known)
    if not tokens or any(token < 3 for token in tokens):
        raise ValueError("saved vocabulary has no explicit reviewed locomotion identity tokens")
    return {"indices": indices, "dimension": dimension, "locomotion_tokens": tokens,
            'jump_tokens': sorted(vocabulary.token(i) for i in set(vocabulary.identities)&JUMP_SOURCE_IDS),
            'airborne_v3_tokens': sorted(vocabulary.token(i) for i in set(vocabulary.identities)&AIRBORNE_SOURCE_IDS_V3),
            'landing_sprint_v3_tokens': sorted(vocabulary.token(i) for i in set(vocabulary.identities)&LANDING_SPRINT_ENTRY_IDS),
            'intrinsic_landrun_v4_tokens': sorted(vocabulary.token(i) for i in set(vocabulary.identities)&INTRINSIC_LANDRUN_IDS),
            "full_stance_locomotion_tokens": sorted(vocabulary.token(identity) for identity in
                (set(vocabulary.identities) & (REVIEWED_SPRINT_LOCOMOTION_IDS | REVIEWED_CROUCH_SPRINT_ENTRY_IDS))),
            "standing_neutral_token": (vocabulary.token(REVIEWED_STANDING_NEUTRAL_ID)
                if REVIEWED_STANDING_NEUTRAL_ID in known else None),
            "missing_reviewed_locomotion_ids": sorted(REVIEWED_SPRINT_LOCOMOTION_IDS - known),
            "missing_reviewed_crouch_sprint_entry_ids": sorted(REVIEWED_CROUCH_SPRINT_ENTRY_IDS - set(vocabulary.identities)),
            "schema_sha256": schema["sha256"], "gate_version": GATE_VERSION,
            "actual_running_flag_semantics_unchanged": True}


def sprint_attack_context_from_observation(obs, layout, *, include_move_cancel=False,
                                          include_crouch_sprint_entry=False, facing_rule=None):
    """Pure tensor reconstruction from source observations already in rollout.

    Combat mode and external gaps are enforced by the environment before a
    policy observation is admitted. Current categories never fall back to an
    older history row. Reliable actual running is carried by its existing flag.
    """
    if obs.ndim != 2 or obs.shape[1] != layout["dimension"]:
        raise ValueError("sprint attack source observation shape differs from saved schema")
    index = layout["indices"]
    column = lambda name: obs[:, index[name]]
    age, token = column("self_age_over_1"), column("category_token")
    reliable = ((column("sample_present") > .5) & (column("self_valid") > .5)
                & (column("category_present") > .5) & (column("category_valid") > .5)
                & (column("category_age") == 0) & torch.isfinite(age) & (age >= 0) & (age <= .075)
                & (column("held_keys_observed") > .5) & (column("control_state_observed") > .5)
                & (column("control_available") > .5) & (column("maintenance_active") < .5))
    token_key = "full_stance_locomotion_tokens" if include_crouch_sprint_entry else "locomotion_tokens"
    tokens = torch.as_tensor(layout[token_key], device=obs.device, dtype=obs.dtype)
    locomotion = reliable & torch.isin(token, tokens)
    sprint_held = (column("held_keys_observed") > .5) & (column("held_space") > .5)
    running = column("running_flag") > .5
    neutral_keys = torch.stack([column("held_" + key) == 0 for key in "wasd"], dim=1).all(dim=1)
    standing_token = layout["standing_neutral_token"]
    standing_neutral = (reliable & ~running & neutral_keys & (token == standing_token)
                        if standing_token is not None else torch.zeros_like(running))
    context={"running": running, "locomotion": locomotion,
             "sprint_held": sprint_held, "standing_neutral": standing_neutral}
    if include_move_cancel:
        if any(key not in index for key in ('move_known','move_open','move_time','move_phase_known')):
            raise ValueError('full sprint cancellation gate needs existing named Move fields')
        remaining=column('move_time')
        context['move_cancel_ready']=(reliable & (column('move_known')==1)
            & (column('move_phase_known')==1) & ((column('move_open')==1)
                | (torch.isfinite(remaining) & (remaining>0) & (remaining<=MOVE_CANCEL_LEAD_OVER_3))))
    if facing_rule is not None:
        rule=normalize_rule(facing_rule)
        if rule['version'] in LANDING_SCOPE_VERSIONS:
            landing=reliable & torch.isin(token,torch.as_tensor(layout['landing_sprint_v3_tokens'],device=obs.device,dtype=obs.dtype))
            context['locomotion']=context['locomotion']|landing
        if rule['version'] in INTRINSIC_RUN_SCOPE_VERSIONS:
            context['intrinsic_running_risk']=reliable & torch.isin(token,
                torch.as_tensor(layout['intrinsic_landrun_v4_tokens'],device=obs.device,dtype=obs.dtype))
        if any(k not in index for k in ('enemy_valid','enemy_age_over_1','position_valid','facing_valid',
                                        'self_toward_enemy','distance_over_20')):
            raise ValueError('facing rule needs existing current geometry and both actor freshness fields')
        cosine,enemy_age=column('self_toward_enemy'),column('enemy_age_over_1')
        geometry_valid=(reliable & (column('enemy_valid')==1) & (column('position_valid')==1)
            & (column('facing_valid')==1) & torch.isfinite(enemy_age) & (enemy_age>=0) & (enemy_age<=.075)
            & torch.isfinite(cosine) & (cosine>=-1) & (cosine<=1)
            & torch.isfinite(column('distance_over_20')) & (column('distance_over_20')>0))
        jump_tokens=layout['airborne_v3_tokens'] if rule['version'] in LANDING_SCOPE_VERSIONS else layout['jump_tokens']
        context.update(jumping=reliable & torch.isin(token,torch.as_tensor(jump_tokens,device=obs.device,dtype=obs.dtype)),
            running_aligned=(geometry_valid & (cosine>=cosine_threshold(rule,'running'))
                             if 'running_degrees' in rule else torch.zeros_like(running)),
            jumping_aligned=geometry_valid & (cosine>=cosine_threshold(rule,'jumping')))
    return context


class SprintAttackDistribution(MaskableMultiCategoricalDistribution):
    def __init__(self, action_dims=(9, 3, 4), *, attack_facing_rule=None, heavy_tap_scope=None):
        if tuple(action_dims) not in ((9, 3, 4), (9, 3, 15), (9, 3, 16)):
            raise ValueError("direction-conditioned attacks require [9,3,4] or [9,3,15]")
        super().__init__(list(action_dims))
        self.tactic_count = action_dims[2]
        self.total_logits = sum(action_dims)
        self.require_w_100ms = self.tactic_count in (15,16)
        self.attack_facing_rule=normalize_rule(attack_facing_rule)
        self.heavy_tap_scope=normalize_heavy_tap_scope(heavy_tap_scope)
        if self.heavy_tap_scope is not None and (not self.require_w_100ms
                or self.attack_facing_rule is None or self.attack_facing_rule['version'] not in INTRINSIC_RUN_SCOPE_VERSIONS):
            raise ValueError('HeavyTap conditional scope requires full15 v4')
        if self.attack_facing_rule is not None and not self.require_w_100ms:
            raise ValueError('facing rule is an explicit full15-only contract')
        self.version = FULL_TACTIC_DISTRIBUTION_VERSION if self.require_w_100ms else DISTRIBUTION_VERSION
        if self.attack_facing_rule is not None:self.version=self.attack_facing_rule['version']
        self.running = None
        self.locomotion = None
        self.sprint_held = None
        self.standing_neutral = None
        self.blocked_tactic = None
        self.lazy_conditional_inference = False

    def proba_distribution(self, action_logits):
        self.lazy_conditional_inference = (
            self.lazy_conditional_inference and not torch.is_grad_enabled()
            and action_logits.device.type == 'cpu' and action_logits.shape[0] == 1)
        super().proba_distribution(action_logits)
        self.running = torch.zeros(action_logits.shape[0], dtype=torch.bool,
                                   device=action_logits.device)
        self.locomotion = self.running.clone()
        self.sprint_held = self.running.clone()
        self.standing_neutral = self.running.clone()
        self.w_held_100ms = self.running.clone()
        self.move_cancel_ready = self.running.clone()
        self.jumping = self.running.clone()
        self.running_aligned = self.running.clone()
        self.jumping_aligned = self.running.clone()
        self.intrinsic_running_risk = self.running.clone()
        self._tactic_logits = action_logits.reshape(-1, self.total_logits)[:, 12:]
        self._base_tactic_masks = torch.ones_like(self._tactic_logits, dtype=torch.bool)
        self.guard_reset_mix = None
        self._refresh_blocked()
        return self

    def set_running(self, running):
        """Compatibility API for direct actual-run-only distribution callers."""
        return self.set_context(running=running, locomotion=self.locomotion, sprint_held=self.sprint_held,
                                standing_neutral=self.standing_neutral, w_held_100ms=self.w_held_100ms,
                                move_cancel_ready=self.move_cancel_ready, jumping=self.jumping,
                                running_aligned=self.running_aligned, jumping_aligned=self.jumping_aligned,
                                intrinsic_running_risk=self.intrinsic_running_risk)

    def set_context(self, *, running, locomotion, sprint_held, standing_neutral=None, w_held_100ms=None,
                    move_cancel_ready=None, jumping=None, running_aligned=None, jumping_aligned=None,
                    intrinsic_running_risk=None, guard_reset_mix=None):
        self.guard_reset_mix = guard_reset_mix
        if standing_neutral is None:
            standing_neutral = torch.zeros_like(self.running)
        if w_held_100ms is None:
            w_held_100ms = torch.zeros_like(self.running)
        if move_cancel_ready is None:move_cancel_ready=torch.zeros_like(self.running)
        if jumping is None:jumping=torch.zeros_like(self.running)
        if running_aligned is None:running_aligned=torch.zeros_like(self.running)
        if jumping_aligned is None:jumping_aligned=torch.zeros_like(self.running)
        if intrinsic_running_risk is None:intrinsic_running_risk=torch.zeros_like(self.running)
        for name, value in (("running", running), ("locomotion", locomotion), ("sprint_held", sprint_held),
                            ("standing_neutral", standing_neutral), ("w_held_100ms", w_held_100ms),
                            ('move_cancel_ready',move_cancel_ready),('jumping',jumping),
                            ('running_aligned',running_aligned),('jumping_aligned',jumping_aligned),
                            ('intrinsic_running_risk',intrinsic_running_risk)):
            condition = torch.as_tensor(value, device=self._tactic_logits.device, dtype=torch.bool).reshape(-1)
            if condition.shape[0] != self._tactic_logits.shape[0]:
                raise ValueError(f"{name} condition batch mismatch")
            setattr(self, name, condition)
        self._support_needs_validation = True
        return self

    def _refresh_blocked(self):
        masks = self._base_tactic_masks.clone()
        masks[:, 2:4] = False  # Light and Heavy tap; never release or Skill.
        if self.require_w_100ms:
            masks[:, 4] = False  # Heavy hold may produce the running Heavy.
        self._blocked_empty = ~masks.any(-1)
        self.blocked_tactic = self._tactic_categorical(self._tactic_logits, self._dummy_if_empty(masks), defer=True)
        self._support_needs_validation = True
        if self._heavy_scope_v2():
            heavy_masks=self._base_tactic_masks.clone();heavy_masks[:,3]=False
            self._heavy_blocked_empty = ~heavy_masks.any(-1)
            self.heavy_blocked_tactic=self._tactic_categorical(self._tactic_logits, self._dummy_if_empty(heavy_masks), defer=True)

    def _tactic_categorical(self, logits, masks, *, defer=False):
        # Snapshot the exact context: the distribution object is reused on the
        # next observation. Masks/support are still computed and checked eagerly.
        mixture = self.guard_reset_mix
        if defer and self.lazy_conditional_inference:
            build = self._build_tactic_categorical
            return _DeferredTactic(lambda: build(logits, masks, mixture))
        return self._build_tactic_categorical(logits, masks, mixture)

    @staticmethod
    def _build_tactic_categorical(logits, masks, mixture):
        base = MaskableCategorical(logits=logits, masks=masks)
        if mixture is None:
            return base
        # User-authorized exploration is part of the exact sampled policy,
        # including PPO log-probabilities and entropy; never replace an action.
        alpha = mixture.to(logits.dtype) * masks[:, 10].to(logits.dtype)
        target = torch.zeros_like(base.probs)
        target[:, 10] = 1
        probs = (1-alpha[:, None])*base.probs + alpha[:, None]*target
        return MaskableCategorical(probs=probs, masks=masks)

    @staticmethod
    def _dummy_if_empty(masks):
        # Conditional variants for masked-out direction/sprint pairs still
        # need finite categorical arithmetic. Their dummy None has zero joint
        # mass; reachable empty variants are rejected before any action use.
        result = masks.clone()
        result[:, 0] |= ~masks.any(-1)
        return result

    def _empty_tactic_for(self, directions, sprints):
        normal_empty = ~self._base_tactic_masks.any(-1)
        if self._heavy_scope_v2():
            normal_empty = torch.where(self._heavy_blocked_for(sprints),
                                       self._heavy_blocked_empty, normal_empty)
        return torch.where(self._blocked_for(directions, sprints), self._blocked_empty, normal_empty)

    def _validate_conditional_support(self):
        if not self._support_needs_validation:
            return
        # Check masks, not rounded/underflowed probabilities: every allowed
        # marginal pair must have a legal conditional tactic.
        if (self._blocked_empty.any() or not self._base_tactic_masks.any(-1).all()
                or (self._heavy_scope_v2() and self._heavy_blocked_empty.any())):
            for distribution in self.distributions[:2]:
                if distribution.masks is not None and not distribution.masks.any(-1).all():
                    raise ValueError('direction/sprint mask has no legal choice')
            directions, sprints = range(9), range(3)
            if self.running.numel() == 1:
                # Live inference has one row. Masked-out marginal choices have
                # zero reachable joint support, so their conditional branches
                # need no evaluation. Keep all checks for the allowed pairs;
                # minibatch validation and the native sampler are unchanged.
                direction_mask, sprint_mask = (d.masks for d in self.distributions[:2])
                if direction_mask is not None:
                    directions = direction_mask[0].nonzero(as_tuple=True)[0].tolist()
                if sprint_mask is not None:
                    sprints = sprint_mask[0].nonzero(as_tuple=True)[0].tolist()
            for direction in directions:
                d = torch.full_like(self.running, direction, dtype=torch.long)
                for sprint in sprints:
                    s = torch.full_like(self.running, sprint, dtype=torch.long)
                    legal = torch.ones_like(self.running)
                    for distribution, index in ((self.distributions[0], direction),
                                                (self.distributions[1], sprint)):
                        if distribution.masks is not None:
                            legal &= distribution.masks[:, index]
                    if (legal & self._empty_tactic_for(d, s)).any():
                        raise ValueError('reachable direction/sprint branch has no legal tactic')
        self._support_needs_validation = False

    def _heavy_scope_v2(self):
        return (getattr(self,'heavy_tap_scope',None) or {}).get('version')==HEAVY_SCOPE_V2

    def _heavy_blocked_for(self, sprints):
        if not self._heavy_scope_v2():return torch.zeros_like(self.running)
        return self.running & ~self.jumping & (~self.sprint_held | (sprints==2))

    def apply_masking(self, masks):
        super().apply_masking(masks)
        self._base_tactic_masks = (torch.ones_like(self._tactic_logits, dtype=torch.bool)
            if masks is None else torch.as_tensor(masks, dtype=torch.bool,
                device=self._tactic_logits.device).reshape(-1, self.total_logits)[:, 12:])
        if self.guard_reset_mix is not None:
            self.distributions[2] = self._tactic_categorical(self._tactic_logits, self._base_tactic_masks)
        self._refresh_blocked()

    def _blocked_for(self, directions, sprints):
        sources=self.locomotion | (self.move_cancel_ready if self.require_w_100ms else torch.zeros_like(self.running))
        intrinsic=self.intrinsic_running_risk if self.version in INTRINSIC_RUN_SCOPE_VERSIONS else torch.zeros_like(self.running)
        risk = self.running | intrinsic | (sources & (self.sprint_held | (sprints == 1)))
        neutral_exception = self.standing_neutral & ~self.running & ~intrinsic & (directions == 0)
        if self.attack_facing_rule is not None:
            if self.version in FORWARD_RULE_VERSIONS:
                forward=(directions==1)|(directions==5)|(directions==8)
                return torch.where(self.jumping,~self.jumping_aligned,risk & ~forward & ~neutral_exception)
            return (self.jumping & ~self.jumping_aligned) | (risk & ~self.running_aligned & ~neutral_exception)
        safe_w = directions == 1
        if self.require_w_100ms:
            safe_w = safe_w & self.w_held_100ms & self.running
        return risk & ~safe_w & ~neutral_exception

    def _tactic_for(self, directions, sprints):
        blocked = self._blocked_for(directions, sprints)
        if self.lazy_conditional_inference:
            # One CPU inference row only. Keep the native categorical and its
            # normalization, but do not construct an unselected conditional.
            if bool(blocked[0]):
                selected = self.blocked_tactic
            elif self._heavy_scope_v2() and bool(self._heavy_blocked_for(sprints)[0]):
                selected = self.heavy_blocked_tactic
            else:
                selected = self.distributions[2]
            return torch.distributions.Categorical(probs=selected.probs)
        normal=self.distributions[2].probs
        if self._heavy_scope_v2():
            normal=torch.where(self._heavy_blocked_for(sprints)[:,None],self.heavy_blocked_tactic.probs,normal)
        probs = torch.where(blocked[:, None], self.blocked_tactic.probs,normal)
        return torch.distributions.Categorical(probs=probs)

    def sample(self):
        self._validate_conditional_support()
        direction, sprint = self.distributions[0].sample(), self.distributions[1].sample()
        return torch.stack((direction, sprint, self._tactic_for(direction, sprint).sample()), dim=1)

    def log_prob(self, actions):
        self._validate_conditional_support()
        direction, sprint, tactic = actions.reshape(-1, 3).long().unbind(dim=1)
        if self.lazy_conditional_inference:
            if bool(self._blocked_for(direction, sprint)[0]):
                selected = self.blocked_tactic
            elif self._heavy_scope_v2() and bool(self._heavy_blocked_for(sprint)[0]):
                selected = self.heavy_blocked_tactic
            else:
                selected = self.distributions[2]
            return (self.distributions[0].log_prob(direction)
                    + self.distributions[1].log_prob(sprint) + selected.log_prob(tactic))
        normal_logp=self.distributions[2].log_prob(tactic)
        if self._heavy_scope_v2():
            normal_logp=torch.where(self._heavy_blocked_for(sprint),self.heavy_blocked_tactic.log_prob(tactic),normal_logp)
        tactic_logp = torch.where(self._blocked_for(direction, sprint),
            self.blocked_tactic.log_prob(tactic), normal_logp)
        return (self.distributions[0].log_prob(direction)
                + self.distributions[1].log_prob(sprint) + tactic_logp)

    def entropy(self):
        self._validate_conditional_support()
        if self.attack_facing_rule is not None:
            hold_mass=self.distributions[1].probs[:,1]
            sources=self.locomotion|self.move_cancel_ready
            intrinsic=self.intrinsic_running_risk if self.version in INTRINSIC_RUN_SCOPE_VERSIONS else torch.zeros_like(self.running)
            risk_mass=torch.where(self.running|intrinsic|(sources&self.sprint_held),torch.ones_like(hold_mass),
                                  sources.to(hold_mass.dtype)*hold_mass)
            neutral_mass=(self.standing_neutral & ~self.running & ~intrinsic).to(hold_mass.dtype)*self.distributions[0].probs[:,0]
            if self.version in FORWARD_RULE_VERSIONS:
                forward_mass=self.distributions[0].probs[:,[1,5,8]].sum(1)
                blocked_mass=torch.where(self.jumping,(~self.jumping_aligned).to(hold_mass.dtype),
                    risk_mass*(1.-forward_mass-neutral_mass))
            else:
                blocked_mass=torch.where(self.jumping & ~self.jumping_aligned,torch.ones_like(hold_mass),
                    risk_mass*(~self.running_aligned).to(hold_mass.dtype)*(1.-neutral_mass))
            result=(self.distributions[0].entropy()+self.distributions[1].entropy()
                +(1.-blocked_mass)*self.distributions[2].entropy()+blocked_mass*self.blocked_tactic.entropy())
            if self._heavy_scope_v2():
                # v2 permits only actual RUN (with Space) or initial Jump in
                # its saved base mask. On a forward RUN source, Release drops
                # only Heavy, not Light. Other directions already use B(all).
                heavy_only_mass=(self.running & ~self.jumping).to(hold_mass.dtype)*forward_mass*torch.where(
                    self.sprint_held,self.distributions[1].probs[:,2],torch.ones_like(hold_mass))
                result=result+heavy_only_mass*(self.heavy_blocked_tactic.entropy()-self.distributions[2].entropy())
            return result
        safe_mass = self.distributions[0].probs[:, 1]
        if self.require_w_100ms:
            safe_mass = safe_mass * (self.w_held_100ms & self.running).to(safe_mass.dtype)
        safe_mass = safe_mass + (self.standing_neutral & ~self.running).to(safe_mass.dtype) * self.distributions[0].probs[:, 0]
        hold_mass = self.distributions[1].probs[:, 1]
        # E_{direction,sprint}[H(tactic | direction,sprint)]. Direction and
        # sprint stay independent marginals; tactic conditions on BOTH.
        sources=self.locomotion | (self.move_cancel_ready if self.require_w_100ms else torch.zeros_like(self.running))
        risk_mass = torch.where(self.running | (sources & self.sprint_held),
                                torch.ones_like(hold_mass),
                                sources.to(hold_mass.dtype) * hold_mass)
        blocked_mass = risk_mass * (1. - safe_mass)
        return (self.distributions[0].entropy() + self.distributions[1].entropy()
                + (1. - blocked_mass) * self.distributions[2].entropy()
                + blocked_mass * self.blocked_tactic.entropy())

    def mode(self):
        self._validate_conditional_support()
        # True joint mode over all 9*3*tactic_count outcomes. Choosing an independent
        # sprint argmax would be wrong when Hold removes attack choices.
        direction_probs = self.distributions[0].probs
        sprint_probs = self.distributions[1].probs
        rows = []
        for direction in range(9):
            selected = torch.full_like(self.running, direction, dtype=torch.long)
            for sprint in range(3):
                selected_sprint = torch.full_like(self.running, sprint, dtype=torch.long)
                rows.append(direction_probs[:, direction, None] * sprint_probs[:, sprint, None]
                            * self._tactic_for(selected, selected_sprint).probs)
        count = self.tactic_count
        joint = torch.stack(rows, dim=1).reshape(-1, 27 * count)
        best = joint.argmax(dim=1)
        return torch.stack((best // (3 * count), (best // count) % 3, best % count), dim=1)


class SprintAttackPolicyMixin:
    """Opt-in policy mixin; flag column belongs to the saved named schema."""
    def _set_sprint_attack_context(self, obs):
        if getattr(self, "_sprint_attack_observation_layout", {}).get("gate_version") != GATE_VERSION:
            if not hasattr(self, "animation_category_schema"):
                raise ValueError("W-only sprint attack policy requires an explicit saved animation-category schema")
            self._sprint_attack_observation_layout = sprint_attack_observation_layout(self.animation_category_schema)
        self._sprint_attack_context = sprint_attack_context_from_observation(obs, self._sprint_attack_observation_layout)

    def forward(self, obs, deterministic=False, action_masks=None):
        self._set_sprint_attack_context(obs)
        return super().forward(obs, deterministic=deterministic, action_masks=action_masks)

    def evaluate_actions(self, obs, actions, action_masks=None):
        self._set_sprint_attack_context(obs)
        return super().evaluate_actions(obs, actions, action_masks=action_masks)

    def get_distribution(self, obs, action_masks=None):
        self._set_sprint_attack_context(obs)
        return super().get_distribution(obs, action_masks=action_masks)

    def _get_action_dist_from_latent(self, latent_pi):
        # frozen_inference rebuilds a native empty distribution during deepcopy.
        # Restore this stateless distribution before BOTH sampling and training.
        dims = tuple(int(value) for value in self.action_space.nvec)
        rule=getattr(self,'attack_facing_rule',None)
        scope=getattr(self,'heavy_tap_scope',None)
        if (not isinstance(self.action_dist, SprintAttackDistribution) or tuple(self.action_dist.action_dims) != dims
                or self.action_dist.attack_facing_rule!=rule or getattr(self.action_dist,'heavy_tap_scope',None)!=scope):
            self.action_dist = SprintAttackDistribution(dims,attack_facing_rule=rule,heavy_tap_scope=scope)
        distribution = super()._get_action_dist_from_latent(latent_pi)
        return distribution.set_context(**self._sprint_attack_context)
