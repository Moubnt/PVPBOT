"""Small, bounded tactical readouts learned offline from V2226. No future state."""
from .space_table import LIGHT, RUN_L, RUN_H, ROLL_L, SpaceTable

def _reach():
    table=SpaceTable()
    return {i:max(a.get('advance_forward',a['advance'])[k]+a['reach'][k] for k in range(*a['active']))
            for i,a in table.a.items() if i in (LIGHT,RUN_L,RUN_H,ROLL_L) or i in range(LIGHT+10,LIGHT+51,10)}
RANGES=_reach()

def risk_features(s,move):
    # m and m/TAE tick, normalized. Lateral motion can inform a learned
    # preference only. It is never permission to override a blocked attack.
    return (1.,max(-2.,min(2.,s.distance-RANGES.get(move,RANGES[LIGHT]))),
            max(-1.,min(1.,-8.*s.enemy_speed)),min(1.,s.enemy_side*8.),min(1.,max(-1.,s.our_speed*8.)))

def reserve_features(points,cost):
    return (1.,max(-4.,min(3.,(cost+12.-points)/12.)))


def reset_veto(row):
    """Never dispatch the R1 reset prefix against a distant target or in debt."""
    import math
    own, foe = row['slots'][:2]
    points=own.get('stamina_raw')
    if isinstance(points,(int,float)) and points<11:
        return 'insufficient_reset_reserve'
    if own.get('valid') and foe.get('valid'):
        delta=math.hypot(own['position_x']-foe['position_x'],
                         own['position_z']-foe['position_z'])
        if delta>RANGES[LIGHT]+.28:
            return 'reset_target_outside_reach'
    return None
