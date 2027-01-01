"""Observed-roll catch, reachable retreat, and R1 riposte for a single duel.

Only inputs already recorded in this observation are used. No changes to
legality, action timers, roll windows, guard mix, or commitments across steps.
"""
from pathlib import Path
import hashlib
import numpy as np

from . import catch28, escape28
from .space_table import RUN, IDLE, LIGHT, RUN_H
from .extend27_policy import WindowAdapter
from .reserve27_policy import Reserve27


class Adapter(WindowAdapter):
    def __init__(self, schema):
        super().__init__(schema)
        while 'prefix_schema' in schema:
            schema = schema['prefix_schema']
        count, width = schema['short_shape']
        names = ('sample_present','self_valid','control_available','control_state_observed',
                 'self_stamina_raw_valid','maintenance_active','self_max_stamina_over_250',
                 'self_stamina_raw_fraction','held_space','age_fraction')
        offset = (count-1)*width
        ix = [offset + schema['short_names'].index(k) for k in names]
        self.columns = np.concatenate((self.columns, ix,
            [ix[j]-i*width for i in range(1,19) for j in (0,8,9)]))

    def _scenes(self, x):
        states = super()._scenes(x[:, :-64])
        cur = x[:, -64:-54]
        ok = ((cur[:,:5]==1).all(1) & (cur[:,5]==0) &
              (np.abs(cur[:,6]*250-135)<.01) & np.isfinite(cur[:,7]) &
              (cur[:,7]>=0) & (cur[:,7]<=1))
        past = x[:, -54:].reshape(len(x),18,3)
        charged = ((cur[:,8]==1) & (past[:,:,:2]==1).all((1,2)) &
                   (past[:,-1,2]*self.history_secs >= .54) &
                   (past[:,-1,2]*self.history_secs <= .70))
        return [(s,float(c[7]),bool(ch)) if valid else None
                for s,c,ch,valid in zip(states,cur,charged,ok)]


def punish(snapshot, loaded, stamina):
    """Three separate cues: begin withdrawing / stationary R1 / braking R1.
    The second and third must be established anew on the actual request row.
    """
    if snapshot is None or stamina*135 < 30:
        return 0.,0.,0.
    s,h,keys = snapshot
    if (abs(h)>.08 or s.our_cos<.98 or s.enemy_cos<.96 or
            s.our_side>.045 or s.enemy_side>.065 or s.committed):
        return 0.,0.,0.
    start = stop = now = False
    still = s.us==IDLE and abs(s.our_speed)<=.025
    back = s.us==RUN and keys=={'space','s'} and -.23<=s.our_speed<=-.115
    f,d=s.enemy_f,s.distance
    if s.enemy==LIGHT:
        # M/P: early step. An actual neutral brake is tested separately in U2.
        # U2: the 4-5 frame sprint followed by neutral-stop was too late.
        # At the very end of a prior R1 or a short stun take account of
        # the remaining move gate before suggesting even the first step.
        move = {LIGHT:25.,5000:11.,5001:11.,5002:11.}.get(s.us)
        delay = 0. if still else max(0.,move-s.our_f) if move is not None else 90.
        if (loaded and f<=.56 and s.delay==0 and delay<=1.05 and abs(s.enemy_speed)<.045
                and 3.82<=d<=4.28 and abs(s.our_speed)<=.065):
            # Directional hint only; a later rapid RUN is not a stop-R1
            # opportunity. Re-evaluate in the actual new posture every tick.
            start = .30
        # D/F/U2: already clear and facing the incoming thrust.
        now = (still and not keys.intersection('wasd') and 2.45<=f<=3.55 and
               4.43<=d<=5.02 and abs(s.enemy_speed)<.045)
        # The subject has already slowed to a walk or a brake transition.
        # Limit this to actual stop-into-light branches and central motion.
        grounded = (s.us==10020111 or
                   (s.us in (10026020,10026030) and s.our_f>=3.97))
        stop = (grounded and -.095<=s.our_speed<=.012 and
                4.40<=d<=4.90 and .48<=f<=2.55 and abs(s.enemy_speed)<.05)
    if s.enemy==RUN_H:
        # D/F rearward run, verified neutral stop into ordinary R1.
        start = (still and loaded and keys=={'space'} and s.delay==0 and
                 f<=.56 and 5.10<=d<=5.72)
        stop = (back and 6.3<=s.our_f<=7.15 and 7.95<=f<=8.55 and 4.87<=d<=5.40)
    return float(start),float(now),float(stop)


def heavy_risk(snapshot):
    if snapshot is None:
        return 0.
    s,h,keys=snapshot
    # D2/V1 + fresh C: standing opponent with a 150 ms reaction, straight line.
    return float(s.us==RUN and keys=={'w','space'} and s.enemy==IDLE and
        .13<=s.our_speed<=.215 and abs(s.enemy_speed)<.025 and
        s.our_cos>=.98 and s.enemy_cos>=.96 and s.our_side<.045 and
        s.enemy_side<.05 and abs(h)<.08 and 4.60<=s.distance<=6.75)


class Three28:
    feature_names = ('catch_r1','catch_r2',*escape28.Escape28.feature_names,
                     'heavy_exit','step_out','punish_still','punish_stop','reserve28')
    adapter=Adapter

    def __init__(self):
        code = b''.join(Path(__file__).with_name(k+'.py').read_bytes() for k in
                        ('three28','extend27_policy','reserve27_policy','catch28',
                         'space_policy','punish_light_exploration','running_heavy_bounds25'))
        self.digest = hashlib.sha256(code+bytes.fromhex(escape28.Escape28().digest)).hexdigest()

    @staticmethod
    def features(row):
        if row is None:
            return (0.,)*9
        snap,energy,loaded=row
        low=float(0<=energy*135<=7.01)
        if snap is None or low:
            return (0.,)*8+(low,)
        a,b=catch28.advise(snap,energy)
        start,still,stop=punish(snap,loaded,energy)
        risk=escape28.Escape28.features(snap) if not (a or b or start or stop or still) else (0.,0.)
        if snap.scene.us==IDLE and risk[1]:
            # C's standing response was possible but 160 of 205 natural
            # attacks still connected. Preserve almost all neutral pressure.
            risk=(0.,.15)
        return a,b,*risk,heavy_risk(snap),start,still,stop,low

    @staticmethod
    def adjust(values,x):
        # Neutral + Keep selects the existing stop-R1 executor. This remains
        # conditional on current masks and grants no future key event.
        Reserve27.adjust(values,x[:,-1])
        target=(x[:,0]+x[:,6]+x[:,7])*(values[:,0]>0)
        return np.column_stack((values,1.65*target,1.2*target,x[:,6]+x[:,7]))

