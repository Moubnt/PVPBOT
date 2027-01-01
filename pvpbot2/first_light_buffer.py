"""Conditional on immediate first R1 after our light caused short hitstun.

Only evaluate the prepared S+Space, release Space, tap after one frame
branch in the paired first-light experiment. Keep the broader historical
reply distribution in FirstLightGuide intact. No key events or actions.
"""
import math

from .first_light_guide import LIGHT
from .spatial_precision import _val, pos, unit, dot, clamp


def immediate_reply(guide, obs, i):
    """Return release phases relative to the *hypothetical* foe R1.

    Times before that event are provisional. Real movement and the observed
    response supersede this hypothesis. Start from F2 of actual hitstun.
    """
    pre = guide.followup(obs, i, 'r1')
    if not pre or pre['source']!=LIGHT:
        return None
    v = obs[i]
    f = v['foe']['f']
    if not 1.98<=f<3.:
        return None
    x, y = pos(v['me']), pos(v['foe'])
    axis = unit(y-x)
    j = i
    while j>0 and obs[j-1]['foe']['id']==v['foe']['id']:
        j -= 1
    push = y-pos(obs[j]['foe'])
    heading = unit(push) if abs(push)>.05 else axis
    if dot(heading, axis)<.85:
        return None
    box = guide.ph.room(v)
    a = guide.ph.a[LIGHT]
    pressed = guide.cfg['keep_s']
    # Previous attack recovery into movement, p2/p3/p4 before the drop.
    accel = [0.,0.,0.,.04,.09,.17,.28,.40,.55,.74]
    origin = x + axis*(_val(a['advance'],22)-_val(a['advance'],v['me']['f']))
    def retreat(age):
        return _val(accel,age)+max(0.,age-9)*.1915
    def branch(f0, release, pushed):
        lead = f0-f-pre['release']+.5
        y0 = y+heading*pushed
        stop = False
        def at(t):
            nonlocal stop
            moved = retreat(lead+min(t,release))-_val(pressed,t-release)
            raw = origin-axis*moved
            goal = y0-axis*_val(a['advance'],t)
            me, foe = clamp(raw,box),clamp(goal,box)
            stop |= abs(me-raw)>.025 or abs(foe-goal)>.025
            return foe-me
        margin = []
        danger = []
        for k in range(13,17):
            for sub in (0.,.5):
                t = release+2+k+sub
                if 17<=t<22:
                    margin.append(guide.ph.margin(LIGHT,k,at(t),axis))
                danger.append(guide.ph.margin(LIGHT,k,-at(k+sub),-axis))
        m = max(margin,default=-10.)
        return dict(onset=f0,advantage=round(lead-.5,3),
                    launch_m=round(abs(at(release+2)),3),
                    clear_m=round(-max(danger),3),reach_m=round(m,3),
                    window=m>=0 and max(danger)<0,wall=stop)
    rows=[]
    for half in range(14):
        q = half*.5
        center = branch(8.,q,pre['push'][1])
        trials = [branch(on,q,p) for on in (7.,7.5,8.,8.5) for p in pre['push']]
        n = sum(s['window'] for s in trials)
        uncertain = (n not in (0,len(trials)) or box is None or any(s['wall'] for s in trials)
                     or min(abs(center['clear_m']),abs(center['reach_m']))<.18
                     or center['advantage']+q<6.)
        rows.append(dict(release_phase=q,press_phase=q+1.,start_phase=q+2.,
                         nominal=center,uncertain=uncertain,matching_scenarios=n,
                         tested_scenarios=len(trials)))
    return dict(hypothesis='short_hurt_buffered_R1',advisory=True,rows=rows)
