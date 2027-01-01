"""Opt-in V16. Calibrate excessive commitments after the frozen V15 distribution.

The contract carries fitted coefficients. No version-dependent behavior is
selected from a filename, a device identity, or the opposing policy.
"""
from .ground30_v15 import *
from .ground30_v15 import (_table, _envelope, _ZERO, _guide, _horizon, _NIL,
                           _AERIAL_HEAVY, _TAKEOFF, _JUMP_HEAVY, _ROLL_ATTACK, _NO_CHANGE)
from . import ground30_v15 as v15
from . import ground30_v14 as v14
from . import ground30_v12 as v12
from math import isfinite, tanh

def timing_contract(parameters):
    """Policy-side soft adjustment, preserving the original frame and cancel tables."""
    if (not isinstance(parameters, list) or len(parameters) != 7 or
            any(type(x) not in (float,int) or not isfinite(x) or abs(x)>4. for x in parameters)):
        raise ValueError('invalid timing coefficients')
    parent = reaction_contract()
    stamp = sha256(Path(__file__).read_bytes()+bytes.fromhex(parent['source'])).hexdigest()
    return dict(version='mirror_ground30_v16', base=parent['base'],
                source=stamp, coefficients=parameters.copy())


def timing_basis(distance, velocity, advance, lateral, facing):
    """Range relative to attack reach and early motion, in metres per combat tick."""
    reach, ticks = _envelope(RUN_H)
    # Small radial projection uses the observed velocities only. An opponent
    # may turn around, so do not assume continued retreat for the full swing.
    lead = min(9.,ticks*.4)
    speed = min(.2,max(-.2,velocity))
    projected = distance - lead*speed
    gap = max(0.,min(1.,(projected - (reach-2.1))/1.8))
    return (gap, gap*max(0.,-speed/.2), gap*min(1.,max(0.,advance/.18)),
            gap*min(1.,abs(lateral)/.17),gap*min(1.,max(0.,1.-facing)))


def timing(row, weights):
    """Return defer-R2, defer-roll-attack, visible-thrust response."""
    off=(0.,0.,0.)
    if not row or not row[0]:return off
    (s,h,_), energy, _ = row
    if (s.committed or not .1<s.distance<10. or not 0<=s.enemy_f<90 or
            not 0<=s.our_f<90 or not 0<=energy*135<=136 or not abs(h)<.3 or
            not abs(s.our_speed)<=.33 or not abs(s.enemy_speed)<=.33 or
            not abs(s.enemy_side)<=.33 or not abs(s.our_cos)<=1.01):
        return off
    if s.us in (27110,27111,27112,27113):
        if s.enemy==10202000 and s.enemy_f<=6 and s.distance<=distances()[0]:
            return 0.,.38*max(0.,tanh(weights[6])),0.
        return off
    if s.us not in MOBILE:return off
    if s.enemy==LIGHT and energy*135>=10 and 3<=_table().a[LIGHT]['active'][0]-s.enemy_f<=13:
        # Only comes into effect on a branch with an open roll window.
        if s.distance<=distances()[0]+.70 and s.our_speed>=-.02 and s.enemy_cos>=.45:
            return 0.,0.,.42*max(0.,tanh(weights[5]))
    if s.enemy not in MOBILE or abs(h)>.09:return off
    z=timing_basis(s.distance,s.enemy_speed,s.our_speed,s.enemy_side,s.our_cos)
    # Preserve the approach when the projected range is comfortably covered.
    # Fade the restraint in near the limit instead of applying it to every run.
    confidence = max(0., min(1., (z[0] - .80) * 5.))
    return .40*confidence*max(0.,tanh(sum(u*v for u,v in zip(z,weights)))),0.,0.


class GroundTiming(v15.GroundTiming):
    def __init__(self, schema, config):
        self.timing_weights=None
        entry=config['ground30']
        if entry.get('version')=='mirror_ground30_v16':
            if entry!=timing_contract(entry.get('coefficients')):
                raise ValueError('ground timing contract mismatch')
            self.timing_weights=tuple(entry['coefficients'])
            previous=dict(config,ground30=reaction_contract())
            previous['sha256']=digest(previous)
        else:
            previous=config
        ver = previous['ground30'].get('version')
        self.reaction_enabled = ver == 'mirror_ground30_v15'
        self.response_enabled = self.reaction_enabled or ver == 'mirror_ground30_v14'
        self.coverage_enabled = self.response_enabled or ver == 'mirror_ground30_v13'
        if not self.coverage_enabled:
            v12.GroundTiming.__init__(self,schema, previous)
            return
        expected = (reaction_contract if self.reaction_enabled else
                    response_contract if self.response_enabled else coverage_contract)
        if previous['ground30'] != expected():
            raise ValueError('ground coverage contract mismatch')
        parent = dict(previous, ground30=reach_contract())
        parent['sha256'] = digest(parent)
        v12.GroundTiming.__init__(self,schema, parent)
        self.coverage_clock = ClockAdapter(schema)

        self.config=config

    def context(self, obs):
        if self.timing_weights is None:
            return super().context(obs)
        result=v12.GroundTiming.context(self,obs)
        rows=self.coverage_clock.scenes(obs)
        extra=obs.new_tensor([coverage(r)+response(r)+reaction(r)+timing(r,self.timing_weights)
                              for r in rows]).reshape(-1,12)
        result['ground_advice']=torch.cat([result['ground_advice'],extra],dim=1)
        return result


def reweight(probs,masks,advice,running,stop_light):
    if advice.shape[1]!=19:
        return v15.reweight(probs,masks,advice,running,stop_light)
    q=v15.reweight(probs,masks,advice[:,:16],running,stop_light)
    heavy,rolling,entry=advice[:,16:].unbind(dim=1)
    can=masks[:,0]
    # Timing features are mutually exclusive. No new legal action, no
    # alteration of direction, no redistribution out of a chosen dodge.
    h=q[:,3]*heavy*(can & masks[:,3] & running)
    r=q[:,2]*rolling*(can & masks[:,2] & ~running)
    e=q[:,3]*entry*(can & masks[:,1] & masks[:,3] & running)
    out=q.clone()
    out[:,3]=q[:,3]-h-e
    out[:,2]=q[:,2]-r
    out[:,0]=q[:,0]+h+r
    out[:,1]=q[:,1]+e
    return out
