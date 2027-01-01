"""Optional F27 mirror calibration. Read observed states only, never script inputs."""
import math
import re

import numpy as np
import torch

VERSION = 'f27_contact_opportunities_v1'
VERSION2 = 'f27_contact_opportunities_v2'
TERMS = ('front', 'follow', 'close_back', 'edge', 'short', 'pursue', 'withdraw')


def validate(config):
    v2 = isinstance(config, dict) and config.get('version') == VERSION2
    terms = TERMS + (('run_back', 'hit', 'miss') if v2 else ())
    if (not isinstance(config, dict) or config.keys() != {'version', 'source_sha', *terms}
            or config['version'] not in (VERSION, VERSION2) or not isinstance(config['source_sha'], str)
            or not re.fullmatch('[0-9a-f]{64}', config['source_sha'])
            or any(type(config[k]) not in (int, float) or not math.isfinite(config[k])
                   or not 0 <= config[k] <= 3 for k in terms)):
        raise ValueError('invalid F27 contact calibration')


def redistribute(logits, masks, delta):
    """Only move mass between the two legal choices Wait and Light.

    Preserve every branch with a legal dodge. Compute the logits in the
    conditional branch, including its existing neutral-stop exploration.
    """
    if delta is None:
        return logits
    if delta.shape[1] == 5:
        # Columns 2,3 encode log odds and confidence. Interpolate only in
        # the supported direction. No extra draw and no probability floor.
        target, confidence = delta[:, 2], delta[:, 3]
        heavy = delta[:, 4] > 0
        pick = torch.where(heavy, 3, 2)
        idx = torch.arange(len(pick), device=logits.device)
        old = logits[idx, pick]
        wait = logits[:, 0]
        legal = masks[:, 0] & ~masks[:, 1] & masks[idx, pick]
        gap = target - (old - wait)
        correction = confidence * torch.where(target > 0, gap.clamp(min=0), gap.clamp(max=0))
        amount = torch.where(confidence > 0, correction, delta[:, 0])
        change = legal & (amount != 0)
        shifted = old + torch.where(change, amount, 0.)
        adjust = torch.logaddexp(wait, old) - torch.logaddexp(wait, shifted)
        result = logits.clone()
        result[:, 0] = torch.where(change, wait + adjust, wait)
        result[idx, pick] = torch.where(change, shifted + adjust, old)
        return result
    amount = delta[:, 0]
    change = masks[:, 0] & masks[:, 2] & ~masks[:, 1] & (amount != 0)
    shift = torch.where(change, amount, 0.)
    wait, light = logits[:, 0], logits[:, 2]
    adjust = torch.logaddexp(wait, light) - torch.logaddexp(wait, light + shift)
    result = logits.clone()
    result[:, 0] = torch.where(change, wait + adjust, wait)
    result[:, 2] = torch.where(change, (light + shift) + adjust, light)
    return result


class Contacts:
    """Small, bounded prior. The first column affects Light, the second walking.

    The 30 Hz TAE estimates intersect the actual active interval of *the next*
    attack with [16,20). Do not equate overlap with a hit. Do not promote
    unmeasured side rolls, jumps or running responses.
    """
    def __init__(self, cfg, vocab, indices, cat, width):
        validate(cfg)
        self.cfg, self.width = cfg, width
        self.col = {**indices, **cat}
        self.v2 = cfg['version'] == VERSION2
        self.run = vocab.token(10020210) if self.v2 else None
        if self.v2 and self.run < 3:
            raise ValueError('missing running animation token')
        self.tokens = tuple(vocab.token(i) for i in (
            27110, 27111, 27032000, 27032010, 27032020, 27032030,
            10000000, 10020110, 10020111, 10020112, 10020113))
        if min(self.tokens) < 3 or len(set(self.tokens)) != len(self.tokens):
            raise ValueError('missing contact animation token')

    def __call__(self, obs):
        one = len(obs) == 1 and obs.device.type == 'cpu'
        x = obs.detach().numpy()[0] if one else obs.detach()
        def v(k, age=0):
            return x[..., self.col[k] - self.width * age]
        def anim(who, field):
            return v('animation_history_30_' + who + '_animation_internal_id_' + field)
        foe = anim('enemy', 'token')
        front, back, first, second, third, fourth, idle, w, s, a, d = self.tokens
        if one and foe not in (front, back, first):
            return None
        us = anim('self', 'token')
        phase = v('enemy_frame_phase_s_over_3') * np.float32(90)
        ground = (us == idle) | (us == w) | (us == s) | (us == a) | (us == d)
        chain = (us == first) | (us == second) | (us == third) | (us == fourth)
        running = (us == self.run) if self.v2 else False
        reserve = v('self_stamina_raw_fraction') > .20
        ok = ((ground | chain | running) & (phase >= 0) & (phase < 18)
              & (v('animation_history_30_age_fraction') == 0)
              & (anim('self', 'valid') == 1) & (anim('enemy', 'valid') == 1)
              & (v('self_toward_enemy') > .76) & (v('self_toward_enemy') <= 1.001)
              & (abs(v('enemy_toward_self')) <= 1.001)
              & (v('self_stamina_raw_fraction') > (0. if self.v2 else .20))
              & (v('self_stamina_raw_fraction') <= 1.001))
        for k in ('sample_present', 'self_valid', 'enemy_valid', 'control_available',
                  'self_stamina_raw_valid', 'position_valid', 'velocity_valid', 'facing_valid',
                  'self_frame_phase_known', 'enemy_frame_phase_known', 'control_state_observed',
                  'self_animation_speed_known', 'enemy_animation_speed_known', 'pending_observed',
                  'animation_history_30_sample_present'):
            ok = ok & (v(k) == 1)
        for k in ('pending_light', 'pending_roll', 'pending_heavy', 'maintenance_active'):
            ok = ok & (v(k) == 0)
        for who in ('self', 'enemy'):
            age = v(who + '_age_over_1')
            speed = v(who + '_animation_speed_over_3') * np.float32(3)
            ok = ok & (age >= 0) & (age <= .075) & (abs(speed - 1) < .001)
        dist = v('distance_over_20') * np.float32(20)
        ago = v('distance_over_20', 3) * np.float32(20)
        ok = (ok & (dist > .1) & (dist < 8.) & (ago > .1) & (ago < 10.)
              & (v('sample_present', 3) == 1) & (v('position_valid', 3) == 1)
              & (abs(ago - dist) < 1.65))
        if one and not ok:
            return None
        def clip(t):
            return max(0., min(1., t)) if one else t.clamp(0., 1.)
        def where(test, yes, no):
            if one:
                return yes if test else no
            return torch.where(test, yes, no)
        def band(value, lo, hi, margin):
            return clip((value-lo)/margin) * clip((hi-value)/margin)
        c = self.cfg
        # Our previous stroke determines which thrust actually comes out.
        active = phase + 1.5 + where((us == first) | (us == third), 12., where(us == fourth, 14., 13.))
        if self.v2:
            active = active + where(ground & (us != idle), 1.2, 0.)
        length = where(ground, 4., 3.)
        timing = clip((active + length - 16.) / 2.) * clip((20. - active) / 2.)
        approach = v('enemy_toward_self')
        forward = where(ground & (approach > .65), c['front'] * band(dist, 2.5, 4.7, .38),
                        where(chain, c['follow'] * band(dist, .45, 2.55, .48), 0.))
        # Early near backroll: Light II has a shorter startup and different reach.
        short = ((us == first) & (dist <= 1.1) & (phase >= 2) & (phase < 5))
        backward = where(short, c['close_back'] * timing,
                         -c['short'] * clip((dist-1.25)/.85) * clip((14.-phase)/3.))
        # A short retreat can create the gap before opponent F13. Use actual
        # change in separation, not held keys or instantaneous velocity alone.
        edge = ((foe == first) & ground & (approach > .86) & (phase < 4.25))
        opening = clip((dist - ago + .04)/.25)
        retreat = (edge & (phase < 1.6) & (dist > 3.86) & (dist < 4.28)
                   & (abs(ago-dist) < .23) & (us != s))
        counter = band(dist, 4.17, 4.86, .16) * clip((4.25-phase)/1.35)
        counter = where(dist < 4.38, counter * opening, counter)
        light = where(foe == front, timing * forward, where(foe == back, backward,
                      where(edge, c['edge'] * counter - where(retreat, c['withdraw'], 0.), 0.)))
        # Follow a receding roll without trying a short-range stab from far
        # outside. Leave the sprint head and the entire defense mask alone.
        chase = ((foe == back) & (phase < 15.5) & (dist > 2.35) & (dist < 6.1)
                 & (dist >= ago-.15) & (approach > .6))
        move = where(chase, c['pursue'] * band(dist, 2.35, 6.1, .8),
                     where(retreat, -c['withdraw'], 0.))
        if self.v2:
            # Use *only* the observed running stance. With a delayed start
            # even a forward-only run can spend 14+ frames before R2 is legal.
            heavy = ((foe == back) & running & reserve & (phase <= 1.25)
                     & (approach > .8) & (v('self_toward_enemy') > .92)
                     & (v('self_speed_over_15') > .23) & (dist > 2.55) & (dist < 4.35))
            # Only grant the stationary timing calibration before either
            # player has moved appreciably. Motion may invalidate the range.
            reply = (edge & (us == idle) & reserve & (phase >= 1.) & (phase < 3.)
                     & (dist >= 4.32) & (dist <= 4.91) & (abs(dist-ago) < .18))
            # Distinguish a first follow-up from Light III after Light II.
            # The four clean short cases used Light II. Low stamina is
            # not a reason to ignore a well-supported out-of-range risk.
            overreach = ((foe == back) & (phase <= 5.75) & (approach > .48)
                         & ((chain & (dist >= 1.18)) | (ground & (dist >= 1.5))))
            # The animation is relative to the roller's facing. A player
            # facing away can travel away from us even on a forward roll.
            reversed_roll = ((foe == front) & chain & (phase < 6.) & (approach < -.65)
                             & (dist >= 1.35) & (dist - ago > .17))
            overreach = overreach | reversed_roll
            confidence = where(heavy, .40, where(reply, .56,
                         where(overreach, .72 * clip((dist-1.12)/.25), 0.)))
            confidence = where(reversed_roll, .35, confidence)
            target = where(heavy, c['run_back'], where(reply, c['hit'],
                           where(overreach, -c['miss'], 0.)))
            light = where(reserve & ~running, light, 0.)
            move = where(reserve & ~running, move, 0.)
            terms = (light, move, target, confidence, where(heavy, 1., 0.))
            if one:
                return obs.new_tensor([terms]) if any(terms) else None
            return torch.stack([where(ok, y, 0.) for y in terms], 1)
        if one:
            return obs.new_tensor([[light, move]]) if light or move else None
        return torch.stack([where(ok, light, 0.), where(ok, move, 0.)], 1)
