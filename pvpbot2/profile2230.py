"""Opt-in 2230 mechanics for a native V2223 actor. No change to its weights.

One set of observation-only restrictions shared by sampling, replay and learning.
Movement is the separately retained approach/rest rule. No policy from the
2225-2229 revisions is loaded, no opponent input or future outcome is used.
"""
from hashlib import sha256
from copy import copy
from math import hypot
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from sb3_contrib.common.maskable.distributions import MaskableCategorical

from . import reach2230 as reach
from .full_tactic_policy import FullTacticMaskablePolicy
from .guard_reset_option import GuardResetOption
from .pressure29 import PressureDistribution
from .release2225 import Signals as Layout
from .space_table import LIGHT, RUN, Scene
from .sprint_attack_distribution import _DeferredTactic


def signature():
    root = Path(__file__).parent
    files = [root / name for name in (
        'profile2230.py', 'reach2230.py', 'space_table.py', 'reach2227.py',
        'release2225.py', 'pressure29.py', 'guard_reset_option.py',
        'full_tactics.py', 'full_tactic_policy.py', 'sprint_attack_distribution.py',
        'melee_hurt_scope.py', 'punish_light_exploration.py', 'space_policy.py',
        'full_pvp_env.py', 'ground30_v2.py', 'three28.py')]
    files.append(root.parent/'configs/space24/mirror.json')
    return sha256(b''.join(sha256(p.read_bytes()).digest() for p in files)).hexdigest()


class Signals(Layout):
    def __init__(self, schema):
        super().__init__(schema)
        self.light_token = list(self.clock.ids).index(LIGHT)
        self.past_ids = [self.cols[f'animation_history_{j:02d}_self_animation_internal_id_token']
                         for j in range(30, -1, -1)]

    def missed_first(self, r):
        # Require uninterrupted observations of this exact strike and a
        # settlement interval after the last blade frame. No decision is made
        # from an HP sample that arrives after the current request.
        c = self.cols
        lo, hi = reach.T.a[LIGHT]['active']
        now_f = float(r[c['self_frame_phase_s_over_3']])*90.
        if now_f < hi + 2.95:
            return False
        hp = r[c['enemy_hp_fraction']]
        maximum = r[c['enemy_max_hp_over_5000']]
        prev = None
        for j, tok in enumerate(self.past_ids):
            offset = self.width * j
            def get(key):
                return float(r[c[key]-offset])
            if (r[tok] != self.light_token or not all(get(k) == 1. for k in
                    ('sample_present', 'self_valid', 'self_frame_phase_known',
                     'enemy_valid', 'enemy_hp_valid')) or get('enemy_age_over_1') > .075
                    or get('enemy_hp_fraction') != hp or get('enemy_max_hp_over_5000') != maximum
                    or hp <= 0. or maximum <= 0.):
                return False
            f = get('self_frame_phase_s_over_3')*90.
            age = get('age_fraction')*self.clock.history_secs
            if prev and not (0 < age-prev[0] <= .076 and -.001 <= prev[1]-f <= 2.6):
                return False
            if abs(now_f-f-age*30.) > 1.5:
                return False
            if f < lo:
                return True
            prev = age, f
        return False

    def read(self, obs):
        x = obs.detach().cpu().numpy()
        def col(k):
            return x[:, self.cols[k]]
        def flags(names, val=1):
            return np.logical_and.reduce([col(k)==val for k in names.split()])
        spatial = (flags('sample_present self_valid enemy_valid position_valid self_lock_observed '
                         'self_locked control_available control_state_observed') &
                   (col('maintenance_active')==0))
        cap = col('self_max_stamina_over_250')*250.
        pts = np.rint(cap*col('self_stamina_raw_fraction'))
        measured = ((col('self_stamina_raw_valid')==1) & (cap>0) & (pts>=0) & (pts<=cap+.01))
        d = col('distance_over_20')*20.
        us, foe = x[:, self.tokens].T
        clear = (spatial & flags('facing_valid velocity_valid') &
                 flags('held_heavy held_skill pending_light pending_heavy pending_roll self_charge_active '
                       'held_guard self_guard_active self_guard_reset_attack_ready',0) &
                 (abs(col('height_over_5'))<=.032) & (d>.1) & (d<=20.01) &
                 np.isin(us,self.ids) & np.isin(foe,self.ids) & (col('self_toward_enemy')>.72))
        # Keep the 2229 diagnostic column numbering. No forced actions or
        # stamina/reach/interruption reweighting. 20 means jump is available.
        z = np.zeros((len(x),22), np.float32)
        z[:,3] = clear & measured & (pts>=60+np.maximum(0.,d-8.)*2.) & (d>4.45)
        z[:,4] = clear & (d>4.5) & ((pts<=34)|~measured)
        z[:,5] = measured
        z[:,6] = np.where(measured,pts,0.)
        z[:,7] = d
        z[:,8] = col('held_space')
        z[:,12:16] = 1.
        z[:,18] = 1.
        sprinting = (flags('held_keys_observed held_w held_space self_w_held_100ms '
                           'self_running_attack_direction_guard velocity_valid facing_valid') &
                     flags('held_a held_s held_d',0))
        for i, q in enumerate(self.clock.scenes(self.calibrated_prior(obs))):
            if not spatial[i]:
                continue
            r = x[i]
            s = reach.scene_from_observation(self,r,q)
            miss = s.us == LIGHT and s.distance > 3.45 and self.missed_first(r)
            a = reach.advice(s,first_missed=miss)
            z[i,[0,1,2,16,17]] = a
            z[i,21] = miss
            if r[self.cols['self_guard_reset_attack_ready']]:
                # This key initiates an R1, regardless of the previous combo.
                z[i,0] = z[i,1] = z[i,16] = reach.blocked(s,LIGHT,reset=True,lag=2.)
            if (sprinting[i] and s.us == RUN and 8.75-1e-6 <= s.distance <= 9.+1e-6
                    and s.our_cos>.85 and s.our_speed>.12):
                z[i,20] = 1.
        return torch.as_tensor(z,dtype=obs.dtype,device=obs.device)


class Distribution(PressureDistribution):
    def proba_distribution(self, action_logits):
        self.release = None
        return super().proba_distribution(action_logits)

    def set_context(self, *, release, **kw):
        self.release = release
        return super().set_context(**kw)

    def _movement_logits_with_prior(self, dm, sm, tm):
        active,d,s = super()._movement_logits_with_prior(dm,sm,tm)
        z,_ = self.release
        ready = tm[:,0] & ~tm[:,1]
        # Rule 12 retains the old movement-only constant. No cost model.
        amount = z[:,3]*ready*(.45+1.65*torch.sigmoid(z.new_tensor(2.3848230838775635)))
        amount = amount*((z[:,7]-4.45)/1.6).clamp(0.,1.)
        rest = z[:,4]*ready
        d = d.clone()
        s = (self._sprint_logits if s is None else s).clone()
        d[:,1] += amount
        d[:,[5,8]] += .26*amount[:,None]
        s[:,1] += 1.15*amount-5.*rest
        d[:,0] += 4.5*rest*z[:,8]
        return active,d,s

    def _tactic_categorical(self, logits, masks, *, defer=False, stop_light=False):
        base = super()._tactic_categorical(logits,masks,defer=defer,stop_light=stop_light)
        if self.release is None:
            return base
        z,_ = self.release
        running = self.running & ~self.jumping
        def build():
            # Only new choices have a Wait action. The guard's committed
            # R1/release path is checked separately before its final mask.
            wait = masks[:,0]
            allow = masks.clone()
            light = z[:,16] if stop_light else torch.where(running,z[:,1],z[:,0])
            allow[:,2] &= ~(wait & light.bool())
            allow[:,3:5] &= ~(wait & z[:,2].bool() & ~self.jumping)[:,None]
            allow[:,10] &= ~(wait & z[:,17].bool())
            allow[:,12] &= z[:,20].bool()
            if not bool(allow.any(1).all()):
                raise ValueError('invalid jump-only control mask')
            # Move withheld probability to waiting, leaving legal close
            # decisions and roll probabilities unchanged.
            q = base.probs
            v = torch.where(allow,q,0.)
            v[:,0] += (q-v).sum(1)*wait
            return MaskableCategorical(probs=v,masks=allow)
        return _DeferredTactic(build) if defer and self.lazy_conditional_inference else build()


def _context(policy, obs):
    context = FullTacticMaskablePolicy._punish_context(policy,obs)
    context['release'] = policy.release_read.read(obs),None
    return context


def _distribution(policy,latent):
    if type(policy.action_dist) is not Distribution:
        policy.action_dist = Distribution(tuple(policy.action_space.nvec),
            attack_facing_rule=policy.attack_facing_rule,heavy_tap_scope=policy.heavy_tap_scope,
            punish_config=policy.punish_light_exploration)
    dist = policy.action_dist
    dist.lazy_conditional_inference = (not policy.training and not torch.is_grad_enabled()
                                       and latent.device.type=='cpu' and latent.shape[0]==1)
    return dist.proba_distribution(policy.action_logits_from_latent(latent)).set_context(
        **policy._sprint_attack_context)


def _infer(policy, obs, *, action_masks, deterministic=False):
    """Reuse the warmed distribution in wait-only movement decisions.

    Native V2223's fallback revalidates a large configuration every time
    the cached distribution has another type. It also loses rule 12.
    Never mutate a cached conditional branch during a movement-only read.
    """
    from .boundary_ppo import infer_masked_boundary_policy, _actor_and_value, _infer_release_roll
    masks = np.asarray(action_masks, dtype=bool)
    if (not deterministic and not policy.training and obs.device.type == 'cpu'
            and not torch.is_grad_enabled() and masks.shape == (1,28)
            and masks[0,12] and masks[0,:9].any() and masks[0,9:12].any()
            and policy.retreat_roll_exploration):
        if masks[0,13]:
            return _infer_release_roll(policy,obs,masks)
        if not masks[0,13:].any() and (masks[0,:12].sum()>2 or not masks[0,9]):
            if type(policy.action_dist) is not Distribution:
                # Initial warm-up outside the battle loop.
                return policy(obs,action_masks=masks,deterministic=False)
            latent,values = _actor_and_value(policy,obs)
            logits = policy.action_net(latent)
            sprint = logits[:,9:12]
            if policy.sprint_only_residual_version is not None:
                from .full_tactic_policy import PREFIX_DIMENSION
                sprint = sprint + policy.sprint_only_residual(latent,obs[:,PREFIX_DIMENSION:].detach())
            ctx = policy._punish_context(obs)
            dist = copy(policy.action_dist)
            dist.release = ctx['release']
            dist._direction_logits,dist._sprint_logits = logits[:,:9],sprint
            dist.punish_opportunity = ctx['punish_opportunity']
            dist.punish_strength = ctx.get('punish_strength')
            if dist.punish_strength is None:
                dist.punish_strength = logits.new_ones((1,))
            dist.post_hit_movement = ctx.get('post_hit_movement')
            dist.contact_delta = ctx.get('contact_delta')
            dist.space_delta = ctx['space_delta']
            m = torch.as_tensor(masks,device=obs.device)
            _,d,s = dist._movement_logits_with_prior(m[:,:9],m[:,9:12],m[:,12:])
            dirs = MaskableCategorical(logits=d,masks=m[:,:9])
            runs = MaskableCategorical(logits=s,masks=m[:,9:12])
            direction,sprint = dirs.sample(),runs.sample()
            one = logits.new_zeros((1,16))
            one[:,0] = 1.
            tactic = torch.distributions.Categorical(probs=one).sample()
            return (torch.stack((direction,sprint,tactic),1),values,
                    dirs.log_prob(direction)+runs.log_prob(sprint))
    return infer_masked_boundary_policy(policy,obs,action_masks=masks,deterministic=deterministic)


def equip(policy):
    if type(policy) is not FullTacticMaskablePolicy or tuple(policy.action_space.nvec)!=(9,3,16):
        raise ValueError('native V2223 actor required')
    policy.release_read = Signals(policy.full_tactic_schema)
    policy._punish_context = MethodType(_context,policy)
    policy._get_base_action_dist_from_latent = MethodType(_distribution,policy)
    policy.infer_v2230 = MethodType(_infer,policy)
    return policy


class Guard(GuardResetOption):
    """Use local row history before the prefix and again at the Light input."""
    previous = None

    def observe(self,row,control_available):
        super().observe(row,control_available)
        prev,self.previous = self.previous,None
        if not control_available or row.get('external_gap'):
            return
        me,other = row['slots'][:2]
        if not (me.get('valid') and other.get('valid') and me.get('locked') and
                me.get('lock_target_handle') is not None and me['lock_target_handle']==other.get('local_id')):
            return
        now = row['read_ended']
        pair = (me['local_id'],other['local_id'])
        p = tuple((v['position_x'],v['position_z']) for v in (me,other))
        self.previous = (now,pair,p)
        if not self.active or self.active['light_request_id']:
            return
        prefix = self.prefix_due()
        if not prefix and self.light_source(row) is None:
            return
        dx,dz = p[1][0]-p[0][0],p[1][1]-p[0][1]
        gap = hypot(dx,dz)
        if gap<.1:
            return
        speeds = [0.,0.]
        across = [0.,0.]
        if prev and prev[1]==pair and .012 <= now-prev[0] <= .076:
            for i in (0,1):
                vx,vz = ((p[i][j]-prev[2][i][j])/(30*(now-prev[0])) for j in (0,1))
                speeds[i] = (1-2*i)*(vx*dx+vz*dz)/gap
                across[i] = abs(vz*dx-vx*dz)/gap
        state = Scene(gap,me.get('animation_internal_id') or 0,other.get('animation_internal_id') or 0,
                      (me.get('animation_elapsed_seconds') or 0)*30,
                      (other.get('animation_elapsed_seconds') or 0)*30,
                      our_speed=speeds[0],enemy_speed=speeds[1],our_side=across[0],enemy_side=across[1])
        if reach.blocked(state,LIGHT,reset=True,lag=None if prefix else 2.):
            self.abort('v2230_reset_out_of_reach',release=not prefix)


def attach(backend):
    m = backend.full_tactic_manager
    opt = m.guard_reset_option
    if (type(opt) is not GuardResetOption or opt.active or opt.roll_cleanup or
            opt.considered_source or opt.last_result or not opt.deferred_intent):
        raise ValueError('fresh native reset manager required')
    m.guard_reset_option = Guard(m,version=opt.version)
