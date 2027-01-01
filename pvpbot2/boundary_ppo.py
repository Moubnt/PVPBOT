"""Single-game boundary collection around unmodified sb3-contrib 2.7.1 PPO.

Collection extends transitions to a verified boundary, then native
MaskableRolloutBuffer, GAE and MaskablePPO.train are used. Explicit versioned
head-coordinate learning-rate factors follow the native LR schedule. The game
backend owns fixed-rate observation, actual input, reward, paired stopping and
reset. Importing this module never connects to a game or node.

Protocol (all timestamps are from the learner's own monotonic clock):
* begin_next_episode(policy_version, seed=None) prepares both ends and returns a
  fresh BoundaryFrame after this call began. Rebuild history and HP baseline.
* step(action) records exactly one trustworthy fixed-rate transition. A done
  result must include the last damage BEFORE paired stopping, and boundary_closed
  proves no fighting continues. Refresh preparation may overlap optimization.
* action_masks() describes mechanical availability for the current frame only.
* Optional record_policy_sample records the exact sampled action/log probability/
  value/mask before step, using this learner's clock; it never executes input.
* on_update_start()/on_update_end(policy_version) never start a new fight.
* stop(reason) disables both controllers and releases inputs with finite timeout.
  A broken read/connection raises ExternalInterruption, never a fake done step.

DeferredBoundaryVecEnv.reset returns a placeholder and never starts a fight.
The collector discards it and calls begin_next_episode explicitly. This first
adapter supports one direct DeferredBoundaryVecEnv with fixed feature scaling;
VecNormalize and other VecEnv wrappers are deliberately rejected, since their
reset/normalization paths would otherwise consume a placeholder as real data.
"""
from __future__ import annotations

import copy
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer, MaskableRolloutBuffer
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv

from .stage_timing import StageTiming


Observation = np.ndarray | dict[str, np.ndarray]


class ExternalInterruption(RuntimeError):
    """No trustworthy transition is available for the most recent attempt."""


def _known_native_policy(policy, base_type):
    # Exact types only. The sibling changes just the heavy logit and inherits
    # the original direction, sprint, no-tactic and roll distributions.
    if type(policy) is base_type:
        return True
    if type(policy).__module__ == 'pvpbot2.running_heavy_readout':
        from .running_heavy_readout import RunningHeavyPolicy
        return type(policy) is RunningHeavyPolicy
    return False


def infer_masked_boundary_policy(policy, observation, *, action_masks, deterministic=False):
    """Avoid unused actor branches under proven restricted action masks.

    The first two paths are point masses with log-probability zero. The third
    retains direction/sprint choices and their exact native masked likelihood.
    Value inference, actual dispatch timestamps, rewards and step validation
    remain unchanged. No earlier action timestamp or fabricated frame is used.
    The historical literal None path consumes no categorical RNG draws. A
    fixed nonzero direction/Keep/None preserves all three original categorical
    draws, including their dimensions, so later stochastic choices retain RNG.
    """
    dims=tuple(getattr(getattr(policy,'action_space',None),'nvec',()))
    masks=np.asarray(action_masks,dtype=bool)
    if (dims in ((9,3,4),(9,3,15),(9,3,16)) and masks.shape==(1,sum(dims))
            and np.array_equal(np.flatnonzero(masks[0]),[0,9,12])):
        values=policy.predict_values(observation)
        return (torch.zeros((1,3),device=values.device,dtype=torch.long), values,
                torch.zeros(1,device=values.device,dtype=values.dtype))
    if dims in ((9,3,15),(9,3,16)) and masks.shape==(1,sum(dims)):
        indices=np.flatnonzero(masks[0])
        if len(indices)==3 and 0<indices[0]<9 and np.array_equal(indices[1:],[9,12]):
            values=policy.predict_values(observation)
            chosen=(int(indices[0]),0,0)
            if not deterministic:
                # No Roll or Guard is legal, hence neither exploration mixture
                # adds a random draw. Reproduce the base D/S/T categorical draws.
                for size,index in zip(dims,chosen):
                    probs=torch.zeros((1,int(size)),device=values.device,dtype=values.dtype)
                    probs[:,index]=1
                    torch.distributions.Categorical(probs=probs).sample()
            return (torch.tensor([chosen],device=values.device,dtype=torch.long),values,
                    torch.zeros(1,device=values.device,dtype=values.dtype))
        # Direction/sprint choices with no new tactic. Both marginals are
        # independent of conditional attack/retreat/reset logic when None is
        # the only legal tactic. Keep any existing post-hit movement preference.
        # Keep native D/S/T sampling (including the point-mass draws), the exact
        # sprint residual, critic and completion timestamp. This is not an early
        # forced-None commitment and must still pass the ordinary trajectory gate.
        if (masks[0,:9].any() and masks[0,9:12].any()
                and np.array_equal(np.flatnonzero(masks[0,12:]),[0])
                # Pressure29 reuses its own movement marginal with Wait.
                # Other spatial policies retain the full conditional path.
                and 'geometry_fit' not in (getattr(policy,'punish_light_exploration',None) or {})
                and ('space_fit' not in (getattr(policy,'punish_light_exploration',None) or {})
                     or (observation.device.type=='cpu' and not deterministic
                         and getattr(policy,'retreat_roll_exploration',None)
                         and policy.punish_light_exploration['space_fit'].get('feature_names',[])[-1:]==['pressure29']))
                and not torch.is_grad_enabled()):
            from .full_tactic_policy import FullTacticMaskablePolicy
            if (_known_native_policy(policy, FullTacticMaskablePolicy) or _release_distribution_type(policy)) and not policy.training:
                return _infer_fixed_direction_sprint(policy,observation,masks,deterministic)
        if (not deterministic and not masks[0,13] and not torch.is_grad_enabled()
                and observation.device.type=='cpu' and getattr(policy,'retreat_roll_exploration',None)):
            from .full_tactic_policy import FullTacticMaskablePolicy
            if (_known_native_policy(policy, FullTacticMaskablePolicy) or _release_distribution_type(policy)) and not policy.training:
                # The retreat mixture has exactly zero mass without Roll. Keep
                # the native base sample and its likelihood, including Guard.
                policy._set_sprint_attack_context(observation,include_retreat=False)
                latent,values=_actor_and_value(policy,observation)
                if (dims==(9,3,16) and _known_native_policy(policy, FullTacticMaskablePolicy)
                        and tuple(observation.shape)==(1,8822)
                        and getattr(policy,'frozen_human_native_roll',False)
                        and masks[0,12] and masks[0,14:].any() and masks[0,:9].any() and masks[0,9:12].any()):
                    distribution=_frozen_action_branch(policy,latent)
                else:
                    distribution=policy._get_base_action_dist_from_latent(latent)
                from .punish_light_exploration import PunishLightDistribution
                if (isinstance(distribution,PunishLightDistribution) and distribution.guard_reset_mix is not None
                        and len(indices)>=3 and indices[0]<9<=indices[1]<12<=indices[2]):
                    actions,log_probs=distribution.sample_fixed_controls(masks,int(indices[0]),int(indices[1])-9)
                    return actions,values,log_probs
                if (isinstance(distribution,PunishLightDistribution) and distribution.guard_reset_mix is not None
                        and masks[0,12] and masks[0,:9].any() and masks[0,9:12].any()):
                    actions,log_probs=distribution.sample_variable_controls(masks)
                    return actions,values,log_probs
                distribution.apply_masking(masks)
                actions=distribution.get_actions(deterministic=False)
                return actions,values,distribution.log_prob(actions)
        if (not deterministic and masks[0,13] and masks[0,12] and masks[0,:9].any()
                and masks[0,9:12].any() and not torch.is_grad_enabled()
                and getattr(policy,'retreat_roll_exploration',None)
                and torch.is_tensor(observation) and observation.device.type=='cpu'
                and not policy.training):
            if _release_distribution_type(policy):
                return _infer_release_roll(policy, observation, masks)
            if (dims == (9,3,16) and tuple(observation.shape) == (1,8822)
                    and getattr(policy,'frozen_human_native_roll',False)):
                from .full_tactic_policy import FullTacticMaskablePolicy
                from .pressure29 import PressureDistribution
                if (_known_native_policy(policy, FullTacticMaskablePolicy)
                        and type(policy.action_dist) is PressureDistribution):
                    return _infer_release_roll(policy, observation, masks, native=True)
    return policy(observation,action_masks=action_masks,deterministic=deterministic)


def _frozen_action_branch(policy, latent):
    """Sample-ready, single-row PressureDistribution for the native CPU actor.

    Called after the current observation's context has been populated. The
    single-branch APIs consume raw movement logits and construct the selected
    conditional themselves. Building three unconditional categoricals plus
    dummy blocked branches first discards them without using their values.
    Keep legacy, training and all Roll paths on the original implementation.
    """
    from copy import copy
    from .pressure29 import PressureDistribution
    context = policy._sprint_attack_context
    if (type(policy.action_dist) is not PressureDistribution
            or context.get('guard_reset_mix') is None or context.get('space_delta') is None
            or tuple(context['space_delta'].shape) != (1, 8)):
        return policy._get_base_action_dist_from_latent(latent)
    logits = policy.action_logits_from_latent(latent)
    if tuple(logits.shape) != (1, 28) or not torch.isfinite(logits).all():
        raise ValueError('invalid frozen CPU policy logits')
    law = copy(policy.action_dist)
    law.lazy_conditional_inference = True
    law._direction_logits, law._sprint_logits, law._tactic_logits = logits.split((9,3,16), dim=1)
    # proba_distribution also initializes these two optional fields. Never
    # let a previous row supply optional data to a selected branch.
    ctx = dict(context)
    if ctx.get('punish_strength') is None:
        ctx['punish_strength'] = logits.new_ones((1,))
    if ctx.get('post_hit_movement') is None:
        ctx['post_hit_movement'] = torch.zeros(1, dtype=torch.bool, device=logits.device)
    advice = ctx.get('ground_advice')
    if advice is not None and tuple(advice.shape) == (1,19):
        # Each version of GroundTiming delegates the prefix and applies
        # additive mass transfers with coefficients in its own suffix.
        # An entirely zero suffix is the identity. Keep the exact prefix
        # arithmetic, order, support and guard/reset normalization.
        row = advice[0].tolist()
        width = 19
        for start in (16, 14, 11, 7, 5, 4, 0):
            if any(row[start:width]):
                break
            width = start
        ctx['ground_advice'] = advice[:,:width] if width else None
    return law.set_context(**ctx)


def _infer_release_roll(policy, observation, masks, *, native=False):
    """Sample one conditional branch only if *both* roll overrides are inert.

    A legal Roll alone need not activate the retreat mixture. Keep all three
    native draws and the original tactical gating when waiting is available.
    Compulsory dodges and any eligible retreat retain the original path,
    including its extra random draws and exact mixture likelihood.
    """
    from .retreat_roll_exploration import DIRECTIONS

    policy._set_sprint_attack_context(observation)
    latent,values = _actor_and_value(policy,observation)
    law = policy._get_action_dist_from_latent(latent)
    base = law.base
    # ReleaseDistribution.apply_masking requires Keep for a forced roll.
    # Treat even an unused trapped flag conservatively and run the full law.
    # The unmodified human policy has no forced-roll override. Its separate
    # retreat mixture still needs all the original draws when eligible.
    if native:
        from .pressure29 import PressureDistribution
        trapped = type(base) is not PressureDistribution
    else:
        trapped = bool(base.release[0][0,10])
    retreat = masks[0,9] and any(masks[0,d] and bool(law.eligible[0,i])
                                  for i,d in enumerate(DIRECTIONS))
    if not trapped and not retreat and base.guard_reset_mix is not None:
        actions,log_probs = base.sample_variable_controls(masks)
        return actions,values,log_probs
    law.apply_masking(masks)
    actions = law.get_actions(deterministic=False)
    return actions,values,law.log_prob(actions)


def _release_distribution_type(policy):
    """Only the validated frozen subclasses have these movement marginals."""
    if type(policy).__module__ == 'pvpbot2.release2225':
        from .release2225 import ReleaseDistribution, is_release_policy
        if is_release_policy(policy):
            return ReleaseDistribution
    elif type(policy).__module__ == 'pvpbot2.release2226':
        from .release2226 import ReleaseDistribution, is_release_policy
        if is_release_policy(policy):
            return ReleaseDistribution
    elif type(policy).__module__ == 'pvpbot2.release2227':
        from .release2227 import ReleaseDistribution, is_release_policy
        if is_release_policy(policy):
            # The R3 catch overlay can only narrow a legal strike. When
            # Wait is the only tactic it has the identical movement law.
            # Reuse its initialized distributions, including on CPU copies.
            if type(policy.action_dist).__module__ == 'pvpbot2.profile2227r3':
                from .profile2227r3 import CatchDistribution, CatchSignals
                reader = type(policy.release_read)
                known = reader is CatchSignals
                if not known and reader.__module__ == 'pvpbot2.profile2227r5':
                    # R5 changes only the stop-light veto (column 16).
                    # Never rebuild an identical movement law in a Wait-only
                    # frame. Keep unknown signal classes on the full path.
                    from .profile2227r5 import NeutralSignals
                    known = reader is NeutralSignals
                if (type(policy.action_dist) is CatchDistribution
                        and known
                        and CatchDistribution._movement_logits_with_prior is
                        ReleaseDistribution._movement_logits_with_prior):
                    return CatchDistribution
            return ReleaseDistribution
    return None


def _actor_and_value(policy, observation):
    features=policy.extract_features(observation)
    if policy.share_features_extractor:
        latent_pi,latent_vf=policy.mlp_extractor(features)
    else:
        pi_features,vf_features=features
        latent_pi=policy.mlp_extractor.forward_actor(pi_features)
        latent_vf=policy.mlp_extractor.forward_critic(vf_features)
    return latent_pi,policy.value_net(latent_vf)


def _infer_fixed_direction_sprint(policy, observation, masks, deterministic):
    """Exact movement marginals, including free direction, for tactic None.

    The historical helper name is retained for existing callers. This path
    does not make a movement decision before native inference completes.
    """
    from sb3_contrib.common.maskable.distributions import MaskableCategorical
    from .full_tactic_policy import PREFIX_DIMENSION

    latent_pi,values=_actor_and_value(policy,observation)
    logits=policy.action_net(latent_pi)
    sprint=logits[:,9:12]
    if (getattr(policy,'tactic_only_residual_version',None) is not None
            and getattr(policy,'sprint_only_residual_version',None) is not None):
        sprint=sprint+policy.sprint_only_residual(latent_pi,observation[:,PREFIX_DIMENSION:].detach())
    punish=getattr(policy,'punish_light_exploration',None)
    movement=(punish or {}).get('post_hit_movement')
    direction_logits=logits[:,:9]
    pressure=(punish or {}).get('space_fit',{}).get('feature_names',[])[-1:]==['pressure29']
    if pressure:
        # Only Wait is legal. Reuse both movement marginals of the live
        # distribution without evaluating tactical readouts or modifying
        # distribution state. All values used by this branch are refreshed.
        from .pressure29 import PressureDistribution
        ctx=policy._punish_context(observation)
        cls=_release_distribution_type(policy) or PressureDistribution
        dist=(copy.copy(policy.action_dist) if type(policy.action_dist) is cls else
              cls(tuple(policy.action_space.nvec), attack_facing_rule=policy.attack_facing_rule,
                                   heavy_tap_scope=policy.heavy_tap_scope, punish_config=punish))
        if cls is not PressureDistribution:
            dist.release=ctx['release']
        dist._direction_logits,dist._sprint_logits=direction_logits,sprint
        dist.punish_opportunity=ctx['punish_opportunity']
        dist.punish_strength=ctx.get('punish_strength')
        if dist.punish_strength is None:
            dist.punish_strength=direction_logits.new_ones((1,))
        dist.post_hit_movement=ctx.get('post_hit_movement')
        dist.contact_delta=ctx.get('contact_delta')
        dist.space_delta=ctx['space_delta']
        m=torch.as_tensor(masks,dtype=torch.bool,device=observation.device)
        _,direction_logits,sprint=dist._movement_logits_with_prior(m[:,:9],m[:,9:12],m[:,12:])
    elif movement:
        # None-only masks disable the stop-Light branch, but its separate
        # post-hit movement preference can still affect Hold. Preserve that
        # observed context and bonus; it is not a conditional attack branch.
        active=policy._punish_context(observation)['post_hit_movement']
        direction_logits=direction_logits.clone()
        direction_logits[:,[1,3,5,6,7,8]]+=active.to(direction_logits.dtype)[:,None]*movement['direction_bonus']
        sprint=sprint.clone()
        sprint[:,1]+=active.to(sprint.dtype)*movement['sprint_hold_bonus']
    if punish:
        # Match PunishLightDistribution._refresh_prior's normalization order;
        # constructing then re-masking changes rounding for non-point masses.
        direction_dist=MaskableCategorical(logits=direction_logits,masks=masks[:,:9])
    else:
        direction_dist=MaskableCategorical(logits=direction_logits)
        direction_dist.apply_masking(masks[:,:9])
    if punish and (punish.get('keep_boost',0.) or movement or pressure):
        sprint_dist=MaskableCategorical(logits=sprint,masks=masks[:,9:12])
    else:
        sprint_dist=MaskableCategorical(logits=sprint)
        sprint_dist.apply_masking(masks[:,9:12])
    if deterministic:
        direction=direction_dist.probs.argmax(1)
        selected_sprint=sprint_dist.probs.argmax(1)
        tactic=torch.zeros_like(direction)
    else:
        direction=direction_dist.sample()
        selected_sprint=sprint_dist.sample()
        probs=torch.zeros((1,int(policy.action_space.nvec[2])),device=values.device,dtype=values.dtype)
        probs[:,0]=1
        tactic=torch.distributions.Categorical(probs=probs).sample()
    actions=torch.stack((direction,selected_sprint,tactic),1)
    # Native masked tactic log-probability is exactly zero for this point mass;
    # alpha is zero for both exploration mixtures because Guard/Roll are masked.
    log_prob=direction_dist.log_prob(direction)+sprint_dist.log_prob(selected_sprint)
    return actions,values,log_prob




def prepare_forced_none_sampling(backend, mask, *, decision_committed_at):
    """Return a backend proof token for an already-determined None decision.

    Backends without the narrow no-submit hook retain the ordinary path.
    The caller still runs its native inference after this point.
    """
    prepare = getattr(backend, "prepare_forced_none_sampling", None)
    return None if prepare is None else prepare(mask, decision_committed_at=decision_committed_at)


def verify_forced_none_sampling(backend, token, *, action, log_probability,
                                mask, inference_completed_at):
    """Reject a token if native inference or the backend state disproves it."""
    if token is None:
        return
    verify = getattr(backend, "verify_forced_none_sampling", None)
    if verify is None:
        raise ExternalInterruption("forced_None_sampling_hook_lost")
    verify(token, action=action, log_probability=log_probability, mask=mask,
           inference_completed_at=inference_completed_at)
@dataclass(frozen=True)
class BoundaryFrame:
    observation: Observation
    sample_id: str
    episode_id: str
    sampled_at: float


@dataclass(frozen=True)
class BoundaryStep:
    frame: BoundaryFrame
    reward: float
    terminated: bool = False
    truncated: bool = False
    boundary_closed: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class BoundaryBackend(Protocol):
    observation_space: gym.Space
    action_space: gym.Space

    def begin_next_episode(self, policy_version: int, *, seed: int | None = None) -> BoundaryFrame: ...
    def step(self, action: np.ndarray | int) -> BoundaryStep: ...
    def action_masks(self) -> np.ndarray: ...
    def on_update_start(self) -> None: ...
    def on_update_end(self, policy_version: int) -> None: ...
    def stop(self, reason: str) -> Any: ...
    def close(self) -> None: ...


def _batch(obs: Observation) -> Observation:
    if isinstance(obs, dict):
        return {key: np.expand_dims(np.array(value, copy=True), 0) for key, value in obs.items()}
    return np.expand_dims(np.array(obs, copy=True), 0)


def _zeros(space: gym.Space) -> Observation:
    if isinstance(space, gym.spaces.Dict):
        return {key: _zeros(value) for key, value in space.spaces.items()}
    return np.zeros(space.shape, dtype=space.dtype)


def _finite_observation(obs: Observation) -> bool:
    if isinstance(obs, dict):
        return all(_finite_observation(value) for value in obs.values())
    return bool(np.all(np.isfinite(obs)))


def _rollout_timing_snapshot(timings, *, error=None):
    """Close diagnostics at a boundary/abort; never write between samples."""
    for timing in timings.values():
        timing.end_cycle(error=error)
    return {"policy_sampling": timings["policy_sampling"].snapshot(),
            "post_step_bookkeeping": timings["post_step_bookkeeping"].snapshot(),
            "env_step_and_episode_preparation_excluded": True,
            "semantics": "Host wall/thread CPU timings only; asynchronous GPU work may complete during host conversion. No additional device synchronization, control gates or per-step file IO."}


class DeferredBoundaryVecEnv(VecEnv):
    """No autoreset and no battle start from reset; only an explicit begin starts."""

    def __init__(self, backend: BoundaryBackend, *, clock: Callable[[], float] = time.monotonic,
                 max_observation_age_s: float = .1, max_step_gap_s: float = .2):
        self.backend = backend
        self.clock = clock
        if max_observation_age_s <= 0 or max_step_gap_s <= 0:
            raise ValueError("Freshness and step-gap limits must be positive")
        self.max_observation_age_s = max_observation_age_s
        self.max_step_gap_s = max_step_gap_s
        self.waiting_for_begin = True
        self.updating = False
        self.latest_frame: BoundaryFrame | None = None
        self._previous_episode_id: str | None = None
        self._pending_action = None
        self.events: list[dict] = []
        self.render_mode = None
        super().__init__(1, backend.observation_space, backend.action_space)

    def _emit(self, event, **data):
        self.events.append({"event": event, "at": self.clock(), **data})

    def _validate_frame(self, frame: BoundaryFrame, *, fresh: bool, after: float | None = None):
        if (not isinstance(frame, BoundaryFrame) or not frame.sample_id or not frame.episode_id
                or not np.isfinite(frame.sampled_at) or not _finite_observation(frame.observation)
                or not self.observation_space.contains(frame.observation)):
            raise ExternalInterruption("invalid_observation")
        now = self.clock()
        if frame.sampled_at > now + 1e-6:
            raise ExternalInterruption("observation_from_future_clock")
        if after is not None and frame.sampled_at < after:
            raise ExternalInterruption("first_observation_predates_begin")
        if fresh and now - frame.sampled_at > self.max_observation_age_s:
            diagnostic = dict(sample_id=frame.sample_id, source_at=frame.sampled_at,
                validation_at=now, age_s=now-frame.sampled_at,
                age_limit_s=self.max_observation_age_s,
                frame_build_timing=getattr(self.backend, "frame_build_timing", None))
            self._emit("stale_observation_rejected", **diagnostic)
            emit = getattr(self.backend, "emit", None)
            if callable(emit):
                try:
                    emit("stale_observation_rejected", **diagnostic)
                except Exception as exc:
                    self._emit("stale_observation_diagnostic_write_failed", error=repr(exc))
            raise ExternalInterruption("stale_observation")

    def reset(self):
        if not self.waiting_for_begin:
            self.stop("explicit_reset_during_episode")
        self.waiting_for_begin = True
        self.latest_frame = None
        self._pending_action = None
        self._emit("reset_placeholder", used_for_policy=False)
        return _batch(_zeros(self.observation_space))

    def begin_next_episode(self, policy_version: int):
        if not self.waiting_for_begin or self.updating:
            raise RuntimeError("begin requires a closed boundary and completed optimizer")
        called_at = self.clock()
        previous_episode = self._previous_episode_id
        frame = self.backend.begin_next_episode(policy_version, seed=self._seeds[0])
        self._validate_frame(frame, fresh=True, after=called_at)
        if frame.episode_id == previous_episode:
            raise ExternalInterruption("episode_identity_reused")
        self._reset_seeds()
        self._reset_options()
        self.latest_frame = copy.deepcopy(frame)
        self._previous_episode_id = frame.episode_id
        self.waiting_for_begin = False
        self._emit("fresh_episode_begin", policy_version=policy_version, episode_id=frame.episode_id,
                   sample_id=frame.sample_id, sampled_at=frame.sampled_at, called_at=called_at)
        return _batch(frame.observation)

    def action_masks(self):
        if self.waiting_for_begin or self.updating or self.latest_frame is None:
            raise RuntimeError("No policy action is allowed before fresh episode begin")
        masks = np.asarray(self.backend.action_masks(), dtype=bool)
        if isinstance(self.action_space, gym.spaces.MultiDiscrete):
            dimensions = self.action_space.nvec.tolist()
        elif isinstance(self.action_space, gym.spaces.Discrete):
            dimensions = [self.action_space.n]
        elif isinstance(self.action_space, gym.spaces.MultiBinary):
            dimensions = [2] * int(self.action_space.n)
        else:
            raise ValueError("Unsupported masked action space")
        if masks.shape != (sum(dimensions),):
            raise ExternalInterruption("invalid_mask_shape")
        offset = 0
        for length in dimensions:
            if not masks[offset:offset + length].any():
                raise ExternalInterruption("empty_action_category")
            offset += length
        return masks.copy()[None, :]

    def step_async(self, actions):
        if self.waiting_for_begin or self.updating or self._pending_action is not None:
            raise RuntimeError("Cannot step outside an active episode")
        assert self.latest_frame is not None
        self._validate_frame(self.latest_frame, fresh=True)
        self._pending_action = np.array(actions[0], copy=True)
        if isinstance(self.action_space, gym.spaces.Discrete):
            self._pending_action = int(self._pending_action)

    def step_wait(self):
        if self._pending_action is None:
            raise RuntimeError("step_async was not called")
        action, self._pending_action = self._pending_action, None
        previous = self.latest_frame
        assert previous is not None
        result = self.backend.step(action)
        if not isinstance(result, BoundaryStep):
            raise ExternalInterruption("invalid_step_result")
        done = result.terminated or result.truncated
        self._validate_frame(result.frame, fresh=not done)
        gap = result.frame.sampled_at - previous.sampled_at
        if (result.frame.episode_id != previous.episode_id or result.frame.sample_id == previous.sample_id
                or not 0 < gap <= self.max_step_gap_s):
            raise ExternalInterruption("noncontinuous_observation")
        if not np.isfinite(result.reward):
            raise ExternalInterruption("nonfinite_reward")
        if result.terminated and result.truncated:
            raise ExternalInterruption("ambiguous_terminal_kind")
        if result.info.get("boundary_kind") == "external_interrupt":
            raise ExternalInterruption("external_interrupt_must_not_be_a_transition")
        if done and not result.boundary_closed:
            raise ExternalInterruption("terminal_without_closed_battle")
        if result.boundary_closed and not done:
            raise ExternalInterruption("closed_boundary_without_terminal_kind")
        if result.truncated and result.info.get("boundary_kind") != "time_limit":
            raise ExternalInterruption("only_reliable_time_limit_may_bootstrap")
        self.latest_frame = copy.deepcopy(result.frame)
        self.waiting_for_begin = bool(done)
        info = dict(result.info)
        info.update({"boundary_closed": bool(done), "raw_reward": float(result.reward),
                     "sample_id": result.frame.sample_id, "episode_id": result.frame.episode_id,
                     "sampled_at": result.frame.sampled_at, "step_dt": gap,
                     "TimeLimit.truncated": bool(result.truncated)})
        if done:
            info["terminal_observation"] = copy.deepcopy(result.frame.observation)
            self._emit("episode_boundary", episode_id=result.frame.episode_id, sample_id=result.frame.sample_id,
                       reward=result.reward, kind=info.get("boundary_kind", "termination"))
        return (_batch(result.frame.observation), np.array([result.reward], dtype=np.float32),
                np.array([done]), [info])

    def on_update_start(self):
        if not self.waiting_for_begin or self.updating:
            raise RuntimeError("Optimizer requires a closed battle boundary")
        self.updating = True
        self.backend.on_update_start()
        self._emit("optimizer_begin")

    def on_update_end(self, policy_version):
        if not self.updating or not self.waiting_for_begin:
            raise RuntimeError("Invalid optimizer completion")
        self.backend.on_update_end(policy_version)
        self.updating = False
        self._emit("optimizer_end", policy_version=policy_version)

    def stop(self, reason):
        try:
            return self.backend.stop(reason)
        finally:
            self.waiting_for_begin = True
            self.updating = False
            self._pending_action = None
            self._emit("paired_stop_requested", reason=reason)

    def close(self):
        try:
            self.stop("environment_close")
        finally:
            self.backend.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name) if hasattr(self, attr_name) else getattr(self.backend, attr_name)
                for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        for _ in self._get_indices(indices):
            setattr(self.backend, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if method_name == "action_masks":
            return [self.action_masks()[0] for _ in self._get_indices(indices)]
        return [getattr(self.backend, method_name)(*method_args, **method_kwargs)
                for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


class BoundaryMaskablePPO(MaskablePPO):
    """Extend each frozen-policy rollout to done, then use native PPO/GAE.

    max_tail_steps is a fault bound, not an artificial terminal. Reaching it
    stops both nodes and saves the trustworthy prefix without optimizing it.
    callback stop has the same behavior. Fresh observation is acquired only at
    the next collection entry or the next episode before the target is reached.
    """

    def __init__(self, *args, max_tail_steps=20000, interruption_dir="runs/boundary_interruptions",
                 rollout_inference_device="model", **kwargs):
        if max_tail_steps < 0:
            raise ValueError("max_tail_steps must be nonnegative")
        if rollout_inference_device not in ("model", "cpu"):
            raise ValueError("rollout inference device must be model or cpu")
        self.max_tail_steps = max_tail_steps
        self.rollout_inference_device = rollout_inference_device
        self.interruption_dir = str(interruption_dir)
        self.boundary_policy_version = 0
        self.boundary_events: list[dict] = []
        self.last_rollout_audit: dict = {}
        self.last_stop_reason: str | None = None
        self._batch_ready = False
        self._optimizer_tainted = False
        super().__init__(*args, **kwargs)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["boundary_events", "_batch_ready"]

    def _update_learning_rate(self, optimizers):
        # SB3 sets every group to the same schedule value. Only the explicit
        # optimizer versions restore their saved multipliers afterward.
        super()._update_learning_rate(optimizers)
        self.logger.record('train/direction_entropy_multiplier', getattr(self.policy, 'direction_entropy_multiplier', 1.))
        if getattr(self.policy, 'full_tactic_head_optimizer_version', None) is not None:
            from .full_tactic_policy import apply_full_tactic_head_optimizer_lr_multipliers
            for optimizer in optimizers if isinstance(optimizers, list) else [optimizers]:
                apply_full_tactic_head_optimizer_lr_multipliers(self.policy, optimizer)
                self.logger.record('train/head_coordinate_learning_rate', optimizer.param_groups[1]['lr'])
                self.logger.record('train/head_coordinate_epsilon', optimizer.param_groups[1]['eps'])
        if getattr(self.policy, 'defense_roll_readout_optimizer_version', None) is not None:
            from .full_tactic_policy import apply_defense_roll_readout_lr_multipliers
            for optimizer in optimizers if isinstance(optimizers, list) else [optimizers]:
                apply_defense_roll_readout_lr_multipliers(self.policy, optimizer)
                self.logger.record('train/semantic_actor_first_learning_rate', optimizer.param_groups[1]['lr'])
                self.logger.record('train/direct_roll_readout_learning_rate', optimizer.param_groups[2]['lr'])
                if getattr(self.policy, 'distance_local_roll_lr_multiplier', None) is not None:
                    self.logger.record('train/distance_local_roll_learning_rate', optimizer.param_groups[3]['lr'])
        elif getattr(self.policy, 'semantic_actor_first_optimizer_version', None) is not None:
            from .full_tactic_policy import apply_semantic_actor_first_lr_multiplier
            for optimizer in optimizers if isinstance(optimizers, list) else [optimizers]:
                apply_semantic_actor_first_lr_multiplier(self.policy, optimizer)
                self.logger.record('train/semantic_actor_first_learning_rate', optimizer.param_groups[1]['lr'])

    def _require_env(self, env):
        if not isinstance(env, DeferredBoundaryVecEnv) or env.num_envs != 1:
            raise ValueError("BoundaryMaskablePPO requires one direct DeferredBoundaryVecEnv; wrappers are unsupported")
        return env

    def _event(self, event, **payload):
        clock = self.env.clock if isinstance(self.env, DeferredBoundaryVecEnv) else time.monotonic
        self.boundary_events.append({"event": event, "at": clock(), "num_timesteps": self.num_timesteps,
                                     "policy_version": self.boundary_policy_version, **payload})

    def _abort(self, env, reason, records, *, untrusted_transition, stage_timings=None):
        self.last_stop_reason = reason
        self._batch_ready = False
        self.last_rollout_audit = {"target_steps": self.last_rollout_audit.get("target_steps"),
            "rollout_inference": self.last_rollout_audit.get("rollout_inference"),
            "status": "interrupted", "actual_steps": len(records), "eligible_for_training_steps": 0,
            "discarded_untrusted_transitions": int(untrusted_transition), "optimizer_completed": False,
            "raw_reward_sum": float(sum(record["raw_reward"][0] for record in records)), "reason": reason}
        if stage_timings is not None:
            self.last_rollout_audit["stage_timing"] = _rollout_timing_snapshot(stage_timings, error=reason)
        stop_error = None
        try:
            env.stop(reason)
        except Exception as error:
            stop_error = repr(error)
        self._last_obs = None
        self._last_episode_starts = np.ones(1, dtype=bool)
        folder = Path(self.interruption_dir) / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        folder.mkdir(parents=True, exist_ok=False)
        arrays = {}
        if records:
            for key in ("action", "reward", "raw_reward", "episode_start", "value", "log_prob", "mask"):
                arrays[key] = np.stack([record[key] for record in records])
            if isinstance(records[0]["obs"], dict):
                for key in records[0]["obs"]:
                    arrays[f"obs_{key}"] = np.stack([record["obs"][key] for record in records])
            else:
                arrays["obs"] = np.stack([record["obs"] for record in records])
        frame = env.latest_frame
        if frame is not None:
            if isinstance(frame.observation, dict):
                for key, value in frame.observation.items():
                    arrays[f"last_trusted_obs_{key}"] = value
            else:
                arrays["last_trusted_obs"] = frame.observation
        np.savez_compressed(folder / "trusted_prefix.npz", **arrays)
        audit = {"reason": reason, "policy_version": self.boundary_policy_version,
                 "trusted_transitions": len(records), "untrusted_transition_discarded": untrusted_transition,
                 "training_disposition": "diagnostic_only_entire_batch_not_updated_do_not_replay",
                 "last_trusted_sample_id": frame.sample_id if frame else None,
                 "stop_error": stop_error, "restart_requires_new_episode": True,
                 "transitions": [record["info"] for record in records]}
        if "stage_timing" in self.last_rollout_audit:
            audit["stage_timing"] = self.last_rollout_audit["stage_timing"]
        def encode(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            return repr(value)
        (folder / "interruption.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=encode), encoding="utf-8")
        self._event("rollout_interrupted", evidence=str(folder.resolve()), **{k: v for k, v in audit.items() if k != "transitions"})

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps, use_masking=True):
        env = self._require_env(env)
        if self._optimizer_tainted:
            raise RuntimeError("Optimizer failed partway; load a verified complete checkpoint before collecting again")
        if not use_masking:
            raise ValueError("Boundary collection requires stored action masks")
        self.policy.set_training_mode(False)
        self._batch_ready = False
        self.last_stop_reason = None
        self.last_rollout_audit = {"status": "collecting", "target_steps": n_rollout_steps}
        # Separate cycles exclude step's expected wait for the next observation
        # and episode preparation from policy latency. Fixed stage names and
        # bounded slow-event rings keep per-step diagnostics entirely in memory.
        sampling_timing = StageTiming("training_rollout_policy", slow_stage_s=.005,
                                      slow_cycle_s=.015, max_events=128)
        bookkeeping_timing = StageTiming("training_rollout_post_step", slow_stage_s=.005,
                                         slow_cycle_s=.015, max_events=128)
        stage_timings = {"policy_sampling": sampling_timing,
                         "post_step_bookkeeping": bookkeeping_timing}
        records = []
        attempted_transition = False
        self._event("collection_begin", target_steps=n_rollout_steps)
        paired = bool(getattr(env.backend, "paired_manifest", None))
        peer_audit = None
        try:
            callback.on_rollout_start()
            # _setup_learn/reset may leave a placeholder or a terminal frame.
            # No policy inference is permitted before this explicit fresh begin.
            if not env.waiting_for_begin or env.updating or env._pending_action is not None:
                raise RuntimeError("Collection must start at a closed boundary")
            from .frozen_inference import frozen_rollout_policy
            snapshot_started = time.perf_counter()
            inference_policy, inference_device = frozen_rollout_policy(
                self, device=self.rollout_inference_device)
            inference_metadata = {"requested_device": self.rollout_inference_device,
                "sampling_device": str(inference_device), "training_device": str(self.device),
                "policy_version": self.boundary_policy_version,
                "independent_frozen_copy": self.rollout_inference_device == "cpu",
                "sampling_rng": "torch_cpu" if torch.device(inference_device).type == "cpu" else "torch_cuda",
                "snapshot_seconds": time.perf_counter()-snapshot_started}
            self.last_rollout_audit["rollout_inference"] = inference_metadata
            self._event("rollout_policy_ready", **inference_metadata)
            self._last_obs = env.begin_next_episode(self.boundary_policy_version)
            self._last_episode_starts = np.ones(1, dtype=bool)
            while True:
                sampling_timing.begin_cycle(len(records))
                sampling_timing.enter("action_masks")
                action_masks = env.action_masks()
                forced_none = prepare_forced_none_sampling(
                    env.backend, action_masks[0], decision_committed_at=env.clock())
                with torch.no_grad():
                    sampling_timing.enter("observation_to_tensor")
                    obs_tensor = obs_as_tensor(self._last_obs, inference_device)
                    sampling_timing.enter("policy_forward")
                    actions, values, log_probs = infer_masked_boundary_policy(inference_policy,obs_tensor,
                                                            action_masks=action_masks)
                sampling_timing.enter("host_action_log_probability_value_and_mask")
                actions = actions.cpu().numpy()
                record_sample = getattr(env.backend, "record_policy_sample", None)
                if record_sample is not None:
                    sampled_action = actions[0].copy()
                    sampled_log_probability = float(log_probs[0].item())
                    sampled_value = float(values[0].item())
                    sampled_mask = action_masks[0].copy()
                    inference_completed_at = env.clock()
                    verify_forced_none_sampling(
                        env.backend, forced_none, action=sampled_action,
                        log_probability=sampled_log_probability, mask=sampled_mask,
                        inference_completed_at=inference_completed_at)
                    sampling_timing.enter("record_policy_sample")
                    record_sample(
                        action=sampled_action, log_probability=sampled_log_probability,
                        value_estimate=sampled_value, mask=sampled_mask,
                        policy_version=self.boundary_policy_version,
                        sampled_at=(forced_none["decision_committed_at"]
                                    if forced_none is not None else env.clock()),
                    )
                    if forced_none is not None:
                        emit = getattr(env.backend, "emit_forced_none_sampling", None)
                        if emit is not None:
                            emit(forced_none, inference_completed_at=inference_completed_at)
                sampling_timing.end_cycle()
                attempted_transition = True
                new_obs, rewards, dones, infos = env.step(actions)
                attempted_transition = False
                bookkeeping_timing.begin_cycle(len(records))
                bookkeeping_timing.enter("reward_and_timeout_bootstrap")
                raw_rewards = rewards.copy()
                if dones[0] and infos[0].get("TimeLimit.truncated", False):
                    # Same timeout adjustment as upstream 2.7.1, using the real
                    # final observation, never the deferred reset placeholder.
                    terminal_obs = inference_policy.obs_to_tensor(infos[0]["terminal_observation"])[0]
                    with torch.no_grad():
                        rewards[0] += self.gamma * inference_policy.predict_values(terminal_obs)[0].item()
                bookkeeping_timing.enter("record_transition_and_update_info")
                if isinstance(self.action_space, gym.spaces.Discrete):
                    actions = actions.reshape(-1, 1)
                records.append({"obs": copy.deepcopy(self._last_obs), "action": actions.copy(),
                                "reward": rewards.copy(), "raw_reward": raw_rewards,
                                "episode_start": self._last_episode_starts.copy(),
                                "value": values.detach().cpu().numpy().copy(),
                                "log_prob": log_probs.detach().cpu().numpy().copy(), "mask": action_masks.copy(),
                                "info": copy.deepcopy({key: value for key, value in infos[0].items() if key != "terminal_observation"})})
                self.num_timesteps += 1
                self._update_info_buffer(infos, dones)
                self._last_obs = new_obs
                self._last_episode_starts = dones
                bookkeeping_timing.enter("callback")
                callback.update_locals(locals())
                if not callback.on_step():
                    self._abort(env, "callback_requested_stop", records, untrusted_transition=False,
                                stage_timings=stage_timings)
                    return False
                bookkeeping_timing.enter("boundary_bookkeeping")
                count = len(records)
                if count == n_rollout_steps:
                    self._event("sample_target_reached", boundary_closed=bool(dones[0]))
                bookkeeping_timing.end_cycle()
                if dones[0]:
                    deadline = getattr(env, "human_finish_at", None)
                    if deadline and time.time() >= deadline and count >= 2:
                        self._event("human_session_deadline", actual_steps=count)
                        break
                    extra = sum(m['count'] for m,_ in env.backend.paired_bouts) if paired else 0
                    if count + extra >= n_rollout_steps:
                        break
                    self._last_obs = env.begin_next_episode(self.boundary_policy_version)
                    self._last_episode_starts = np.ones(1, dtype=bool)
                elif count >= n_rollout_steps + self.max_tail_steps:
                    raise ExternalInterruption("boundary_tail_limit_exceeded")
            if paired:
                from .paired_rollout import expand_bouts
                bouts = env.backend.paired_bouts
                if len(bouts) != sum(int(r['episode_start'][0]) for r in records) or not bouts:
                    raise ValueError('not all host bouts have a peer receipt')
                peer_records = expand_bouts(bouts, inference_policy, inference_device, self.boundary_policy_version)
                peer_audit = dict(host_steps=len(records), peer_steps=len(peer_records),
                                  host_rows_with_choices=sum(int(r['mask'].sum()>3) for r in records),
                                  rejected_peer_bouts=sum(int(not m['count']) for m,_ in bouts),
                                  episodes=[m for m,_ in bouts])
                records.extend(peer_records)
                self.num_timesteps += len(peer_records)
                bouts.clear()
            buffer_class = MaskableDictRolloutBuffer if isinstance(self.observation_space, gym.spaces.Dict) else MaskableRolloutBuffer
            self.rollout_buffer = buffer_class(len(records), self.observation_space, self.action_space,
                                              self.device, gamma=self.gamma, gae_lambda=self.gae_lambda,
                                              n_envs=1, **self.rollout_buffer_kwargs)
            for record in records:
                self.rollout_buffer.add(record["obs"], record["action"], record["reward"], record["episode_start"],
                                        torch.as_tensor(record["value"], device=self.device),
                                        torch.as_tensor(record["log_prob"], device=self.device), action_masks=record["mask"])
            # Every accepted batch ends at a true terminal or a TimeLimit whose
            # final state was already bootstrapped above. No cross-episode value.
            self.rollout_buffer.compute_returns_and_advantage(last_values=torch.zeros(1, device=self.device),
                                                              dones=np.ones(1, dtype=bool))
            self.last_rollout_audit = {"target_steps": n_rollout_steps, "actual_steps": len(records),
                                       "rollout_inference": inference_metadata,
                                       "status": "complete_boundary", "eligible_for_training_steps": len(records),
                                       "optimizer_completed": False,
                                       "tail_steps": max(0, len(records) - n_rollout_steps), "discarded_steps": 0,
                                       "raw_reward_sum": float(sum(r["raw_reward"][0] for r in records)),
                                       "learning_reward_sum": float(sum(r["reward"][0] for r in records)),
                                       "terminal_sample_id": env.latest_frame.sample_id,
                                       "mask_shape": list(self.rollout_buffer.action_masks.shape),
                                       "stage_timing": _rollout_timing_snapshot(stage_timings)}
            if peer_audit:
                self.last_rollout_audit['paired'] = peer_audit
            self._last_obs = None
            self._batch_ready = True
            self._event("collection_closed_at_boundary", **self.last_rollout_audit)
            callback.on_rollout_end()
            return True
        except ExternalInterruption as error:
            self._abort(env, str(error), records, untrusted_transition=attempted_transition,
                        stage_timings=stage_timings)
            return False
        except BaseException as error:
            self._abort(env, f"collector_error:{type(error).__name__}:{error}", records,
                        untrusted_transition=attempted_transition, stage_timings=stage_timings)
            raise

    def train(self):
        from .policy_training_scope import apply_saved_training_scope
        apply_saved_training_scope(self)
        env = self._require_env(self.env)
        if not self._batch_ready or self.rollout_buffer.buffer_size < 2:
            raise RuntimeError("No complete boundary batch is ready for native PPO")
        configured_batch_size = self.batch_size
        size = self.rollout_buffer.buffer_size
        effective = min(configured_batch_size or size, size)
        # 2.7.1 normalizes each minibatch advantage without a singleton guard.
        # Variable boundary sizes must avoid a remainder of one; no data is cut.
        if self.normalize_advantage:
            while effective >= 2 and size % effective == 1:
                effective -= 1
            if effective < 2:
                effective = size
        self.batch_size = effective
        self._current_progress_remaining = max(0., self._current_progress_remaining)
        self._event("native_optimizer_begin", actual_steps=size, effective_batch_size=effective,
                    configured_batch_size=configured_batch_size)
        started = time.perf_counter()
        optimizer_step_calls = 0
        paired = self.last_rollout_audit.get('paired')
        if paired:
            from .paired_rollout import OptimizerCoverage
            coverage = OptimizerCoverage(self.rollout_buffer,paired['host_steps'])

        def count_optimizer_step(_optimizer, _args, _kwargs):
            nonlocal optimizer_step_calls
            optimizer_step_calls += 1
            if paired:
                coverage.stepped()

        step_hook = self.policy.optimizer.register_step_post_hook(count_optimizer_step)
        try:
            self._optimizer_tainted = True
            env.on_update_start()
            super().train()
            if paired:
                paired['optimizer_coverage'] = coverage.report()
                if not all(x['unique'] for x in paired['optimizer_coverage'].values()):
                    raise ValueError('paired optimizer did not consume both perspectives')
            self.boundary_policy_version += 1
            self._optimizer_tainted = False
            self.last_rollout_audit["optimizer_completed"] = True
            self.last_rollout_audit["native_optimizer_step_calls"] = optimizer_step_calls
            self._event("native_optimizer_end", actual_steps=size, effective_batch_size=effective,
                        optimizer_wall_seconds=time.perf_counter() - started,
                        native_optimizer_step_calls=optimizer_step_calls)
            # The optimizer consumed an already closed, trusted batch. A later
            # paired-monitor failure cannot turn that completed update into a
            # partial Adam step. Stop before any new episode, but let the normal
            # caller account and checkpoint this complete candidate.
            try:
                env.on_update_end(self.boundary_policy_version)
            except ExternalInterruption as error:
                self.last_stop_reason = f"post_update_environment_interruption: {error}"
                self._event("post_update_environment_interruption", error=str(error),
                            optimizer_completed=True)
                env.stop(self.last_stop_reason)
        except BaseException as error:
            self.last_stop_reason = "optimizer_failure"
            self._event("native_optimizer_failed", error=f"{type(error).__name__}:{error}")
            env.stop("optimizer_failure")
            raise
        finally:
            step_hook.remove()
            if paired:
                del self.rollout_buffer._get_samples
            self.batch_size = configured_batch_size
            self._batch_ready = False
            self._last_obs = None
