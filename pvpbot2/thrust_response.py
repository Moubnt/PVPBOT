"""Optional small-thrust transfer of measured attack and projectile responses.

Offsets are finite log-odds corrections. They see only the actor's current
observation and its causal history. The conditional distribution, masks and PPO replay
are unchanged. No event from the future or the other machine is queried.
"""
import math
import numpy as np
import torch
from .animation_categories import AnimationVocabulary
from .defense_roll_readout import _schema_layout

VERSION = 'thrust_duel_response_fit_v1'
GROUND = (10000000,10020110,10020111,10020112,10020113,10026020,10026030)
FLAME = (884040000,884040001)

def validate_response(value):
    if value is None:
        return
    if (not isinstance(value,dict) or set(value)-{'observed_recovery','exit_fit','continuation_fit','reply_fit','run_roll_fit','opening_fit','reach_fit','post_contact_fit','separation_fit','late_fit'}!={'version','source_sha','light','roll'}
            or value['version']!=VERSION or not isinstance(value['source_sha'],str)
            or len(value['source_sha'])!=64 or any(c not in '0123456789abcdef' for c in value['source_sha'])):
        raise ValueError('Unverified response table')
    if 'observed_recovery' in value:
        if (value['observed_recovery']!='library_2612_783_v1' or
                (value.get('reply_fit') or {}).get('version')!='hitstun_range_v4'):
            raise ValueError('Unknown recovery evidence or missing hitstun response')
    for key,count,lo,hi in (('light',2,-4,0),('roll',7,0,10)):
        vals=value[key]
        if (not isinstance(vals,list) or len(vals)!=count or
                any(type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi for x in vals)):
            raise ValueError('Invalid response coefficients: '+key)
    if value['roll'][0]!=0:
        raise ValueError('Near roll must stay unchanged')
    if 'reach_fit' in value:
        fit=value['reach_fit']
        if (not isinstance(fit,dict) or set(fit)!={'version','source_sha','coef','scale','run'}
                or fit['version']!='thrust_roll_spacing_v1'
                or not isinstance(fit['source_sha'],str) or len(fit['source_sha'])!=64
                or any(c not in '0123456789abcdef' for c in fit['source_sha'])
                or not isinstance(fit['coef'],list) or len(fit['coef'])!=7
                or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>5 for x in fit['coef'])
                or any(type(fit[k]) not in (int,float) or not 0<=fit[k]<=1 for k in ('scale','run'))):
            raise ValueError('Invalid thrust reach fit')
    if 'run_roll_fit' in value:
        fit=value['run_roll_fit']
        if (not isinstance(fit,dict) or set(fit)!={'version','source_sha','offset'}
                or fit['version']!='running_roll_calibration_v1'
                or not isinstance(fit['source_sha'],str) or len(fit['source_sha'])!=64
                or any(c not in '0123456789abcdef' for c in fit['source_sha'])
                or type(fit['offset'])not in (int,float) or not 0<=fit['offset']<=10):
            raise ValueError('Invalid running heavy roll calibration')
    if 'reply_fit' in value:
        fit=value['reply_fit']
        if (not isinstance(fit,dict) or set(fit)!={'source_sha','version','coef'}
                or fit['version'] not in ('hitstun_range_v1','hitstun_range_v2','hitstun_range_v3','hitstun_range_v4') or not isinstance(fit['source_sha'],str)
                or len(fit['source_sha'])!=64 or any(c not in '0123456789abcdef' for c in fit['source_sha'])
                or not isinstance(fit['coef'],list) or len(fit['coef'])!=2
                or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>8 for x in fit['coef'])):
            raise ValueError('Invalid hitstun range fit')
    if 'post_contact_fit' in value and 'exit_fit' not in value:
        raise ValueError('Post-contact adjustment requires the optional movement context')
    if 'late_fit' in value and value.get('reply_fit',{}).get('version')!='hitstun_range_v4':
        raise ValueError('Re-entry adjustment requires verified hitstun and walk tokens')
    for field,version in (('post_contact_fit','post_contact_stride_v1'),
                          ('late_fit','post_stun_motion_v1'),
                          ('separation_fit','distant_thrust_v1'),
                          ('exit_fit','first_light_before_move_v1'),('continuation_fit','first_light_reply_v1'),
                          ('opening_fit','observed_first_light_startup_v1')):
        if field not in value:
            continue
        fit=value[field]
        if (not isinstance(fit,dict) or set(fit)!={'source_sha','version','offset'}
                or not (fit['version']==version or (field=='late_fit' and fit['version']=='post_stun_motion_v2'))
                or not isinstance(fit['source_sha'],str) or len(fit['source_sha'])!=64
                or any(c not in '0123456789abcdef' for c in fit['source_sha'])
                or type(fit['offset']) not in (float,int) or not math.isfinite(fit['offset'])
                or not (-6 if field=='post_contact_fit' else -4) <= fit['offset'] <= 0):
            raise ValueError('Invalid response fit: '+field)

class Response:
    late=None
    separation=None
    post_contact=None
    reach=None
    opening=None
    continuation=None  # older checkpoints may have a cached response
    reply=None
    run_tokens=None
    run_roll=None
    def __init__(self,schema,config):
        validate_response(config)
        base,self.width=_schema_layout(schema)
        self.config=config
        offset=(base['short_shape'][0]-1)*base['short_shape'][1]
        self.fields={k:offset+i for i,k in enumerate(base['short_names'])}
        cat=schema['prefix_schema']
        self.fields.update({k:cat['prefix_dimension']+i for i,k in enumerate(cat['appended_names'])})
        vocab=AnimationVocabulary.from_manifest(cat['vocabulary'])
        self.ground=[vocab.token(a) for a in GROUND]
        self.flame=[vocab.token(a) for a in FLAME]
        self.first=vocab.token(27032000)
        self.late=config.get('late_fit')
        self.separation=config.get('separation_fit')
        if self.separation:
            self.distant_ground=tuple(self.ground)+tuple(vocab.token(a) for a in (10020210,2020210,27110,27111,27112,27113))
            self.distant_chain=tuple(vocab.token(a) for a in (27032000,27032010,27032020,27032300))
            if min(*self.distant_chain,*self.distant_ground)<3:
                raise ValueError('Missing distant thrust identity')
        self.reach=config.get('reach_fit')
        if self.reach:
            self.roll_ids=tuple(vocab.token(a) for a in range(27110,27114))
            self.combo_ids=tuple(vocab.token(a) for a in (27032000,27032010,27032020,27032300))
            self.rh_id=vocab.token(27032210)
            if min(*self.roll_ids,*self.combo_ids,self.rh_id)<3:
                raise ValueError('Missing small-thrust roll context')
        self.opening=config.get('opening_fit')
        if self.opening and self.first<3:
            raise ValueError('Missing first light identity')
        self.run_roll=config.get('run_roll_fit')
        if self.run_roll:
            self.running_heavy=vocab.token(27032210)
            if self.running_heavy<3:
                raise ValueError('Missing running heavy token')
        self.exit_fit=config.get('exit_fit')
        self.post_contact=config.get('post_contact_fit')
        if self.post_contact and base['short_shape'][0]<13:
            raise ValueError('Missing post-hit history')
        self.continuation=config.get('continuation_fit')
        self.reply=config.get('reply_fit')
        if self.reply:
            self.stuns=tuple(vocab.token(a) for a in (5000,5001,5002))
            self.replies=(self.first,vocab.token(27032300))
            if min(*self.stuns,*self.replies)<3 or base['short_shape'][0]<16:
                raise ValueError('Missing hitstun context')
            if self.reply['version'] in ('hitstun_range_v2','hitstun_range_v3','hitstun_range_v4'):
                self.run_tokens=tuple(vocab.token(a) for a in (10020210,2020210))
                if self.reply['version']=='hitstun_range_v4':
                    # The first visible step can be a walk before a run. Only
                    # carry across verified walks, never through a new attack.
                    self.run_tokens+=tuple(vocab.token(a) for a in range(10020110,10020114))
                    if self.late and self.late['version']=='post_stun_motion_v2':
                        self.brakes=tuple(vocab.token(a) for a in (10020010,10026020,10026030))
                        if min(self.brakes)<3:raise ValueError('Unknown stop context')
                if min(self.run_tokens)<3:
                    raise ValueError('Missing post-hit locomotion context')
        self.history_stride=base['short_shape'][1]
        if self.continuation and base['short_shape'][0]<13:
            raise ValueError('Missing health history')
        if (self.exit_fit or self.continuation) and self.first<3:
            raise ValueError('Missing first light token')
        if any(t<3 for t in self.ground+self.flame):
            raise ValueError('Missing small-thrust response token')

    def _light_to_run(self,x,own,enemy):
        # Continue the fitted estimate while still in the SAME stun and
        # observing a continuous transition from an opposing light to a run.
        # No state survives a history break, new hit, or different move.
        def locomotion(token):
            if isinstance(x,np.ndarray):
                return token in self.run_tokens
            match=token==self.run_tokens[0]
            for value in self.run_tokens[1:]:
                match=match | (token==value)
            return match
        running=locomotion(enemy)
        if isinstance(x,np.ndarray) and not running:
            return False
        def h(i,key):return x[...,self.fields[f'animation_history_{i}_'+key]]
        valid=running & (h(30,'self_internal_restarted')==0)
        found=running & False
        last_age=h(30,'age_fraction')
        for i in range(29,23,-1):
            age=h(i,'age_fraction')
            valid=(valid & (h(i,'sample_present')==1) & (age>last_age) & (age<=.25)
                   & (h(i,'self_animation_internal_id_valid')==1)
                   & (h(i,'self_animation_internal_id_token')==own)
                   & (h(i,'enemy_animation_internal_id_valid')==1))
            token=h(i,'enemy_animation_internal_id_token')
            found=found | (valid & ((token==self.replies[0])|(token==self.replies[1])))
            valid=(valid & (h(i,'self_internal_restarted')==0)
                   & locomotion(token))
            last_age=age
            if isinstance(x,np.ndarray) and not valid:
                break
        return found

    def _clean_contact(self,x):
        # Called only for the existing first-light, held back+sprint context.
        # Compare against the beginning of this very swing. Reject trades,
        # stale history, a missing clock and a different or restarted attack.
        def f(k):return x[...,self.fields[k]]
        # History is spaced at 50 ms (1.5 seconds / 30 intervals), not 30 Hz.
        # Eight intervals reach before first contact even at the last offer.
        def old(k):return x[...,self.fields[k]-8*self.history_stride]
        prior='animation_history_22_self_animation_internal_id_'
        phase=f('self_frame_phase_s_over_3')*3.
        known=((f('self_frame_phase_known')==1)&(phase>=.55)&(phase<.86)
               &(old('sample_present')==1)&(old('age_fraction')>=.24)&(old('age_fraction')<=.30)
               &(f('animation_history_22_sample_present')==1)
               &(f(prior+'valid')==1)&(f(prior+'token')==self.first))
        for j in range(23,31):
            prefix=f'animation_history_{j}_'
            known=known & (f(prefix+'sample_present')==1)&(f(prefix+'self_internal_restarted')==0)
            known=known & (f(prefix+'self_animation_internal_id_valid')==1)&(f(prefix+'self_animation_internal_id_token')==self.first)
        for side in ('self','enemy'):
            h=side+'_hp_fraction'
            known=known & (f(side+'_hp_valid')==1)&(old(side+'_hp_valid')==1)&(f(h)>0)&(old(h)>0)
        return known & (f('enemy_hp_fraction')<old('enemy_hp_fraction')) & (f('self_hp_fraction')==old('self_hp_fraction'))

    def _reply_limit(self):
        # The v3 fit accounts for the learner's existing preference for R1.
        # Keep the legacy limit even when restoring cached v1/v2 policies.
        return 8. if self.reply['version'] in ('hitstun_range_v3','hitstun_range_v4') else 4.

    def _after_stun(self,x,own,other,distance):
        """Re-evaluate visible separation in the first ground motion after a hit.

        Roll and attack startups break the test. No timer, queued action or
        prediction of an unseen opponent input crosses decisions.
        """
        one=isinstance(x,np.ndarray)
        def val(k,n=0):
            return x[...,self.fields[k]-n*self.history_stride]
        def has(token,values):
            return token in values if one else torch.isin(token,x.new_tensor(values))
        def clip(y):
            return min(1.,max(0.,float(y))) if one else y.clamp(0.,1.)
        def hist(i,k):return val(f'animation_history_{i}_'+k)
        own_ground=tuple(self.ground)+self.run_tokens[:2]
        longer=self.late['version']=='post_stun_motion_v2'
        visible_motion=has(other,self.run_tokens)
        if one and (distance<=3. or not has(own,own_ground) or not (visible_motion or (longer and has(other,self.brakes)))):
            return 0.
        # A short stop animation after an observed run can still leave the
        # attacker outside reach. Do not treat a new attack as a stop.
        if longer:
            rolling_stop=has(other,self.brakes)
            walked=rolling_stop & False
            for j in (29,28,27):
                tok=hist(j,'enemy_animation_internal_id_token')
                rolling_stop=(rolling_stop & (hist(j,'sample_present')==1)
                              & (hist(j,'enemy_animation_internal_id_valid')==1)
                              & (hist(j,'age_fraction')>0.) & (hist(j,'age_fraction')<=.14))
                walked=walked | (rolling_stop & has(tok,self.run_tokens))
                rolling_stop=rolling_stop & has(tok,self.brakes)
            visible_motion=visible_motion | walked
        old=val('distance_over_20',2)*20.
        valid=(has(own,own_ground) & visible_motion
               & (hist(30,'self_animation_internal_id_valid')==1)
               & (hist(30,'enemy_animation_internal_id_valid')==1)
               & (val('self_hp_valid')==1)&(val('self_hp_fraction')>0)
               & (val('enemy_hp_valid')==1)&(val('enemy_hp_fraction')>0)
               & (val('sample_present',15)==1)&(val('self_hp_valid',15)==1)
               & (val('age_fraction',15)>=.4)&(val('age_fraction',15)<=.6)
               & self._recent_loss(x)
               & (val('position_valid',2)==1)&(val('sample_present',2)==1)
               & (val('age_fraction',2)>=.05)&(val('age_fraction',2)<=.09)
               & (old>0)&(old<distance)&(distance>3.))
        if one and not valid:return 0.
        age=hist(30,'age_fraction')
        found=valid & False
        for j in range(29,20,-1):
            prev=hist(j,'age_fraction')
            token=hist(j,'self_animation_internal_id_token')
            valid=(valid & (hist(j,'sample_present')==1) & (prev>age) & (prev<=.33)
                    & (hist(j,'self_animation_internal_id_valid')==1))
            found=found | (valid & has(token,self.stuns))
            valid=valid & has(token,own_ground)
            if one and not valid:break
            age=prev
        short=clip((distance-old-.10)/.30)
        if longer:
            prev=val('distance_over_20',6)*20.
            reliable=((val('position_valid',6)==1)&(val('sample_present',6)==1)
                      &(val('age_fraction',6)>=.16)&(val('age_fraction',6)<=.24)
                      &(prev>0.)&(prev<old))
            trend=clip((distance-prev-.25)/.40)*clip((distance-old)*10.)
            if one:
                if reliable:short=max(short,trend)
            else:
                short=torch.where(reliable,torch.maximum(short,trend),short)
        level=clip((distance-3.)*1.25)*short
        if one:return self.late['offset']*level if found else 0.
        return torch.where(found,self.late['offset']*level,0.)

    def _recent_loss(self,x):
        """Original net drop, or an observed low-HP recovery inside a stun.

        This is evidence only for the pre-existing stun predicates. Never
        change a reward, synthesize an HP event, or enable a new action.
        The 16-sample window is about .75 seconds at the current encoding.
        """
        stride=self.history_stride
        k=self.fields['self_hp_fraction']
        prior=x[...,k-15*stride]
        now=x[...,k]
        net=prior>now
        one=isinstance(x,np.ndarray)
        if 'observed_recovery' not in self.config or (one and (net or now<=prior)):
            return net
        def window(name):
            i=self.fields[name]
            return x[...,i-15*stride:i+1:stride]
        def every(v):return v.all(-1)
        # The game profile used to verify this small window has a 2612 HP
        # maximum and one 783 recovery at low HP. Retain the original
        # predicate on other profiles. No gaps or death/reset transitions.
        hp=window('self_hp_fraction')*2612.
        age=window('age_fraction')
        dt=age[...,:-1]-age[...,1:]
        good=(every(window('sample_present')==1)&every(window('self_hp_valid')==1)
              &every(abs(window('self_max_hp_over_5000')*5000.-2612.)<.02)
              &every((hp>0)&(hp<=2612.01))&every((dt>.005)&(dt<.06))
              &(age[...,0]>=.40)&(age[...,0]<=.60)&(age[...,-1]==0)&(now>prior))
        if one and not good:return net
        delta=hp[...,1:]-hp[...,:-1]
        rise=delta>.02
        trough=hp[...,:-1]
        # A visible drop followed within two samples by the observed heal,
        # or the exact simultaneous changes for two verified thrust damages
        # (783-315, 783-351). An isolated heal is never a fresh hit.
        drop=(delta<-.5)
        pair=(rise[...,1:] & (abs(delta[...,1:]-783.)<.02) & drop[...,:-1])
        near=(rise[...,2:] & (abs(delta[...,2:]-783.)<.02)
              & (abs(delta[...,1:-1])<.02) & drop[...,:-2])
        visible=((pair.any(-1)|near.any(-1)) & (drop.sum(-1)==1)
                 & every(~rise | (trough<=522.01)))
        merged=((((abs(delta-432.)<.02)|(abs(delta-468.)<.02))
                 &(hp[...,1:]>783.)&(hp[...,1:]<=1305.01)).any(-1)
                & (drop.sum(-1)==0))
        recovery=(good &(rise.sum(-1)==1)&every(~rise | (age[...,1:]<=.35))
                  & (visible|merged))
        return net | recovery

    def _in_stun(self,x):
        # Do not infer the opponent's future direction. The old HP sample
        # distinguishes receiving a hit from the attacker being in hitstun.
        def f(k):return x[...,self.fields[k]]
        def old(k):return x[...,self.fields[k]-15*self.history_stride]
        a=f('animation_history_30_self_animation_internal_id_token')
        b=f('animation_history_30_enemy_animation_internal_id_token')
        context=(((b==self.replies[0])|(b==self.replies[1]))&(f('enemy_frame_phase_s_over_3')*3.>=.5))
        if self.run_tokens:
            context=context|self._light_to_run(x,a,b)
        return (((a==self.stuns[0])|(a==self.stuns[1])|(a==self.stuns[2]))&context
                &(f('animation_history_30_enemy_animation_internal_id_valid')==1)
                &(f('animation_history_30_self_animation_internal_id_valid')==1)
                &(f('self_frame_phase_known')==1)&(f('enemy_frame_phase_known')==1)
                &(f('enemy_frame_attack0_active')==0)
                &(old('sample_present')==1)&(old('age_fraction')>=.4)&(old('age_fraction')<=.6)
                &(old('self_hp_valid')==1)&(f('self_hp_valid')==1)&(f('self_hp_fraction')>0)
                &self._recent_loss(x)
                &(f('enemy_hp_valid')==1)&(f('enemy_hp_fraction')>0))

    def _reply_window(self,x):
        # Shared between single-row inference and training. Require a visible
        # opposing startup, our first hitbox closed and no observed HP change.
        def f(k):return x[..., self.fields[k]]
        def old(k):return x[..., self.fields[k]-12*self.history_stride]
        phase=f('self_frame_phase_s_over_3')*3.
        enemy=f('enemy_frame_phase_s_over_3')*3.
        eligible=((phase>=.5666)&(phase<.84)&(f('self_frame_attack0_active')==0)
                  &(enemy>=0)&(enemy<.434)&(f('enemy_frame_attack0_present')==1)
                  &(f('enemy_frame_attack0_active')==0)&(f('enemy_frame_attack0_start_over_3')>0)
                  &(old('sample_present')==1)&(old('age_fraction')>=.3)&(old('age_fraction')<=.5))
        for side in ('self','enemy'):
            key='animation_history_30_'+side+'_animation_internal_id_'
            hp=side+'_hp_fraction'
            eligible=eligible&(f(key+'valid')==1)&(f(key+'token')==self.first)&(
                f(side+'_frame_phase_known')==1)&(f(side+'_hp_valid')==1)&(
                old(side+'_hp_valid')==1)&(f(hp)>0)&(f(hp)==old(hp))
        return eligible

    def _reach_delta(self, x, ok, own, enemy, dist):
        """Finite log-odds only, no change to timing gates or pending actions.

        The range fit is for follow-up thrusts only. Its target was the
        separation at first activation, NOT the opponent's full roll length.
        Apply the identical arithmetic for a single CPU row and PPO batches.
        """
        scalar=isinstance(x,np.ndarray)
        def f(k):return x[...,self.fields[k]]
        def clip(v):return np.clip(v,0.,1.) if scalar else v.clamp(0.,1.)
        def where(c,a,b):return (a if c else b) if scalar else torch.where(c,a,b)
        def finite(v):return np.isfinite(v) if scalar else torch.isfinite(v)
        front,back,left,right=self.roll_ids
        first,second,third,roll_light=self.combo_ids
        chain=(own==first)|(own==second)|(own==third)|(own==roll_light)
        rolling=(enemy==front)|(enemy==back)|(enemy==left)|(enemy==right)
        phase=f('enemy_frame_phase_s_over_3')*90.
        valid=(ok & (f('animation_history_30_self_animation_internal_id_valid')==1)
               & (f('animation_history_30_enemy_animation_internal_id_valid')==1)
               & (f('self_frame_phase_known')==1)&(f('enemy_frame_phase_known')==1)
               & (f('enemy_animation_speed_known')==1)&(abs(f('enemy_animation_speed_over_3')*3.-1.)<.001)
               & (f('self_animation_speed_known')==1)&(abs(f('self_animation_speed_over_3')*3.-1.)<.001)
               & (phase>=0.)&(phase<25.)&finite(dist))
        heading=f('enemy_toward_self')
        calibrated=valid & (f('facing_valid')==1) & (abs(heading)<=1.001)
        c=self.reach['coef']
        # The second thrust leads to a third thrust, with one more
        # startup frame. Median observed request-to-animation lag is 1.5.
        gap=(c[0]+dist*c[1]+clip(phase/16.)*(2*c[2])+
             (enemy==back)*c[3]+(enemy==front)*c[4]+(own==second)*c[5]+
             (enemy==back)*c[6]*(heading-.9))
        arrival=phase+13.5+(own==second)*1.
        timing=clip((arrival-14.)/2.)*clip((20.5-arrival)/1.5)
        # The observed spread is several tenths of a metre. Smooth over it.
        near=clip((2.8-gap)/.5)
        miss=clip((gap-2.55)/.63)
        score=(1.9*timing*near-3.7*miss-1.25*clip((arrival-20.)/4.)*clip((gap-2.2)/.7)
               -.8*clip((16.-arrival)/2.))
        delta=where(calibrated & rolling & chain,score,0.)
        # From the ground the standing thrust has different travel.
        # Avoid rewarding an already distant retreat as a free opening.
        floor=(own==self.ground[0])
        for token in self.ground[1:]:floor=floor|(own==token)
        first_contact=phase+14.6
        direct=clip((first_contact-14.6)/1.5)*clip((20.-first_contact)/1.5)
        neutral=(1.25*direct*clip((3.1-dist)/1.2)*((enemy==front)|((enemy!=back)&(dist<2.2)))
                 -2.6*clip((dist-1.3)/1.7)*(enemy==back))
        delta=where(calibrated & rolling & floor,neutral,delta)*self.reach['scale']
        rh=valid & (enemy==self.rh_id) & (phase<16.) & (floor|chain)
        cost=clip((dist-1.8)/1.2)*clip((6.6-dist)/.7)*clip((16.-phase)/4.)
        return where(rh,-2.*self.reach['run']*cost,delta)

    def _one(self, obs):
        # Keep the CPU single-row path off the tensor dispatcher. Batched and
        # CUDA optimization still use the same equations below.
        x=obs.detach().numpy()[0]
        def f(name):return x[self.fields[name]]
        def cat(who,key):return f('animation_history_30_'+who+'_animation_internal_id_'+key)
        d=f('distance_over_20')*np.float32(20.)
        zero=obs.new_zeros(1)
        if not (0<=d<=20 and f('sample_present')==1 and f('position_valid')==1
                and f('self_valid')==1 and f('enemy_valid')==1 and f('control_available')==1
                and f('maintenance_active')==0 and f('animation_history_30_sample_present')==1
                and f('animation_history_30_age_fraction')==0
                and 0<=f('self_age_over_1')<=np.float32(.075) and 0<=f('enemy_age_over_1')<=np.float32(.075)):
            return zero,zero
        roll=light=zero
        # Only the logit changes. The actual roll mask remains authoritative.
        if (self.run_roll and cat('enemy','valid')==1 and cat('enemy','token')==self.running_heavy
                and f('enemy_frame_phase_known')==1 and
                0<=f('enemy_frame_phase_s_over_3')*np.float32(3)<=np.float32(19/30)):
            roll=obs.new_tensor([self.run_roll['offset']])
        if d>3 and cat('enemy','valid')==1 and cat('enemy','token') in self.flame:
            z=min(d-np.float32(3),np.float32(6))
            lo=min(5,int(z))
            a,b=map(np.float32,self.config['roll'][lo:lo+2])
            roll=obs.new_tensor([a+(z-np.float32(lo))*(b-a)])
        if cat('self','valid')==1 and cat('self','token') in self.ground:
            approach=0.
            if f('velocity_valid')==1 and d>4.25:
                radial=(f('relative_forward_speed_over_15')*f('forward_over_20')+
                        f('relative_right_speed_over_15')*f('right_over_20'))*np.float32(300)/d
                if math.isfinite(radial):approach=min(max(-radial,0.),12.)
            far=min(max((d-np.float32(.2)*np.float32(approach)-np.float32(4.25))/np.float32(1.75),0.),1.)
            st=f('self_stamina_raw_fraction')
            low=0.
            if f('self_stamina_raw_valid')==1 and math.isfinite(st):
                low=min(max((np.float32(.24)-st)/np.float32(.16),0.),1.)
            if far or low:
                w=self.config['light']
                light=obs.new_tensor([max(-4.,np.float32(far)*np.float32(w[0])+np.float32(low)*np.float32(w[1]))])
        elif (self.exit_fit and cat('self','valid')==1 and cat('self','token')==self.first
              and f('distance_over_20')<=np.float32(.165)
              and f('held_keys_observed')==f('held_s')==f('held_space')==1
              and f('self_frame_Move_regular_known')==1 and f('self_frame_Move_regular_open')==0
              and np.float32(.05)<f('self_frame_Move_regular_time_over_3')*np.float32(3)<=np.float32(.36)):
            # The actor already holds Back+Sprint during a first light. Only
            # reprice the optional follow-up. Do not issue or sustain any key.
            weight=self.exit_fit['offset']
            if self.post_contact and self._clean_contact(x):
                weight+=self.post_contact['offset']
            light=obs.new_tensor([weight])
        if self.reply and cat('self','token') in self.stuns and self._in_stun(x):
            bias,slope=map(np.float32,self.reply['coef'])
            score=bias+slope*(d-np.float32(2.))
            light=obs.new_tensor([-min(self._reply_limit(),np.logaddexp(np.float32(0.),score))])
        if (self.continuation and cat('self','token')==self.first
                and cat('enemy','token')==self.first and self._reply_window(x)):
            light=light.clamp_max(self.continuation['offset'])
        # A soft, measured alternative to committing during the first frames of
        # a visible enemy thrust. Never stack corrections or edit the legal set.
        if (self.opening and cat('self','valid')==1 and cat('enemy','valid')==1
                and cat('enemy','token')==self.first and f('enemy_frame_phase_known')==1):
            frame=f('enemy_frame_phase_s_over_3')*np.float32(90.)
            if 0<=frame<6 and d<4.:
                fade=min(1.,(4.-float(d))*2.)*min(1.,(6.-float(frame))*.5)
                light=light.clamp_max(self.opening['offset']*fade)
        if self.reach and (cat('enemy','token') in self.roll_ids or cat('enemy','token')==self.rh_id):
            change=self._reach_delta(x,True,cat('self','token'),cat('enemy','token'),d)
            light=light+obs.new_tensor([change])
        if self.separation and d>5.5 and cat('self','valid')==1:
            own=cat('self','token')
            if own in self.distant_ground or own in self.distant_chain:
                start=5.5 if own in self.distant_chain else 7.
                light=light+self.separation['offset']*min(max((float(d)-start)*2.,0.),1.)
        if self.late:
            delta=self._after_stun(x,cat('self','token'),cat('enemy','token'),d)
            if delta:light=light+delta
        return roll,light

    def __call__(self, obs):
        if obs.ndim!=2 or obs.shape[1]!=self.width:
            raise ValueError('Unexpected observation width for response table')
        if obs.shape[0]==1 and obs.device.type=='cpu' and obs.dtype==torch.float32:
            return self._one(obs)
        def f(k):return obs[:,self.fields[k]]
        def cat(who,key):return f('animation_history_30_'+who+'_animation_internal_id_'+key)
        raw=f('distance_over_20')*20
        d=torch.where(torch.isfinite(raw),raw,0.)
        ok=((f('sample_present')==1)&(f('position_valid')==1)&(f('self_valid')==1)&(f('enemy_valid')==1)
            &(f('control_available')==1)&(f('maintenance_active')==0)&(f('animation_history_30_sample_present')==1)
            &(f('animation_history_30_age_fraction')==0)&(f('self_age_over_1')>=0)&(f('self_age_over_1')<=.075)
            &(f('enemy_age_over_1')>=0)&(f('enemy_age_over_1')<=.075)&(raw>=0)&(raw<=20))
        own=cat('self','token')
        opp=cat('enemy','token')
        firing=ok&(cat('enemy','valid')==1)&((opp==self.flame[0])|(opp==self.flame[1]))
        # Linear interpolation of measured distance offsets at 3,4,...,9m.
        z=(d-3).clamp(0,6)
        lut=obs.new_tensor(self.config['roll'])
        low=z.long().clamp_max(5)
        roll=lut[low]+(z-low)*(lut[low+1]-lut[low])
        roll=torch.where(firing,roll,0.)
        if self.run_roll:
            phase=f('enemy_frame_phase_s_over_3')*3.
            visible=(ok & (cat('enemy','valid')==1)&(opp==self.running_heavy)
                     &(f('enemy_frame_phase_known')==1)&(phase>=0.)&(phase<=19/30))
            roll=torch.where(visible,self.run_roll['offset'],roll)
        standing=ok & (cat('self','valid')==1) & torch.isin(own,obs.new_tensor(self.ground))
        radial=(f('relative_forward_speed_over_15')*f('forward_over_20')+
                f('relative_right_speed_over_15')*f('right_over_20'))*300/d.clamp_min(.1)
        approach=torch.where((f('velocity_valid')==1)&torch.isfinite(radial),(-radial).clamp(0.,12.),0.)
        far=((d-.2*approach-4.25)/1.75).clamp(0,1)
        st=f('self_stamina_raw_fraction')
        low_energy=torch.where((f('self_stamina_raw_valid')==1)&torch.isfinite(st),((.24-st)/.16).clamp(0,1),0.)
        w=self.config['light']
        light=torch.where(standing,(far*w[0]+low_energy*w[1]).clamp_min(-4.),0.)
        if self.exit_fit:
            time_to_move=f('self_frame_Move_regular_time_over_3')*3.
            waiting=(ok&(cat('self','valid')==1)&(own==self.first)&(f('distance_over_20')<=.165)
                     &(f('held_keys_observed')==1)&(f('held_s')==1)&(f('held_space')==1)
                     &(f('self_frame_Move_regular_known')==1)&(f('self_frame_Move_regular_open')==0)
                     &(time_to_move>.05)&(time_to_move<=.36))
            light=torch.where(waiting,self.exit_fit['offset'],light)
            if self.post_contact:
                light=torch.where(waiting & self._clean_contact(obs),light+self.post_contact['offset'],light)
        if self.reply:
            bias,slope=self.reply['coef']
            offset=-torch.nn.functional.softplus(bias+slope*(d-2.)).clamp_max(self._reply_limit())
            light=torch.where(ok & self._in_stun(obs),offset,light)
        if self.continuation:
            light=torch.where(ok & self._reply_window(obs),
                              light.clamp_max(self.continuation['offset']),light)
        if self.opening:
            frame=f('enemy_frame_phase_s_over_3')*90.
            early=(ok & (cat('self','valid')==1) & (cat('enemy','valid')==1)
                   & (opp==self.first) & (f('enemy_frame_phase_known')==1)
                   & (frame>=0.) & (frame<6.) & (d<4.))
            fade=((4.-d)*2.).clamp(0,1)*((6.-frame)*.5).clamp(0,1)
            cap=torch.where(early,self.opening['offset']*fade,torch.zeros_like(light))
            light=torch.where(early,torch.minimum(light,cap),light)
        if self.reach:
            light=light+self._reach_delta(obs,ok,own,opp,raw)
        if self.separation:
            # Distinct support for a follow-up vs a fresh intercept.
            # Do not infer a miss from position. Only scale the log odds.
            chain=torch.isin(own,obs.new_tensor(self.distant_chain))
            grounded=torch.isin(own,obs.new_tensor(self.distant_ground))
            valid=ok & (cat('self','valid')==1) & (chain | grounded)
            start=torch.where(chain,5.5,7.)
            delta=self.separation['offset']*((d-start)*2.).clamp(0.,1.)
            light=torch.where(valid,light+delta,light)
        if self.late:
            light=light+torch.where(ok,self._after_stun(obs,own,opp,d),0.)
        return roll,light

