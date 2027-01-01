"""Unpublished shadow estimate for the running R2 -> backrun -> first R1 line.

An observed attack always supersedes the hypothesis. Timing bands use
host-visible hurt animation, not a remote key timestamp.
"""
from . import light_routes25 as light
from .extended_frames25 import eligible
from .spatial_precision import RUN_H, pos, clamp


def reversal_band(obs,i):
    """Predict the distance *at* the reply, including remaining push and steps.

    Suspending input makes the distance forecast inapplicable. Speed is in
    metres per 30 Hz frame. The band is an engineering sensitivity check,
    not a 95% confidence interval.
    """
    if not 0<=i<len(obs) or not eligible(obs[i]):
        return None
    a=obs[i]
    if (a['me']['id']!=RUN_H or a['foe']['id'] not in light.HEAVY_HURT or
            'space' not in a['held'] or not 22<=a['me']['f']<24):
        return None
    t=light._Scene(light._guide(),light._history(obs,i),'pre_punish',0.)
    if not t.setup(27111,0.) or not t.meta or t.box is None or not t.hot:
        return None
    if t.meta['source']!=RUN_H or t.meta['support']<=0:
        return None
    # Observed at the local actor: G saw an R1 up to 1.538f earlier
    # than the historical conditional median of 25.538f. Compute remaining
    # displacement again at the early transition; never reuse full travel.
    low=max(0.,24.-a['foe']['f'])
    high=max(t.delay,26.02-a['foe']['f'])
    push=t.meta['push']
    origin=pos(a['foe'])
    direction=t.target(t.delay)-origin
    if abs(direction)<.01:
        return None
    direction/=abs(direction)
    dist=[]
    clipped=False
    for delay,p in ((low,push[0]),(t.delay,push[1]),(high,push[-1])):
        here=t.origin+t.axis*t.travel('release_s',max(0.,delay-t.wait))
        there=origin+direction*p
        clipped|=any(abs(v-clamp(v,t.box))>.005 for v in (here,there))
        dist.append(abs(clamp(there,t.box)-clamp(here,t.box)))
    flags=sorted(t.flags)
    # Keep enough clearance to release S+Space on the inner part of the
    # incoming thrust. The actual pulse still needs an observed animation.
    ok=not clipped and not {'wall','lateral_push'}.intersection(flags) and min(dist)>=2.94
    return dict(distance_m=[round(x,4)for x in dist],delay_f=[round(x,4)for x in
                (low,t.delay,high)],move_f=t.wait,clipped=clipped,flags=flags,
                room_to_retreat=ok,advisory=True,validated=False)
