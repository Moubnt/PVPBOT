"""Shadow-only environment checks for the library F27 weapon pair.

The actor clipping rectangle is an empirical boundary for pivots, not the
engine's wall collision mesh. Even a clear projected sweep is not proof
of a hit. Flag uncertain cases, never block a normal action or legal roll.
"""
from functools import lru_cache
from math import hypot
from .spatial_precision import LIGHT, RUN_H, PhysicalTable, pos, unit


@lru_cache(maxsize=1)
def _table():
    return PhysicalTable()


def _clearance(center, box):
    return min(center.real-box[0], box[1]-center.real,
               center.imag-box[2], box[3]-center.imag)


def sword_sweep(row, side, attack, *, origin=None, heading=None):
    """Boundary uncertainty using the longitudinal sweep and lateral envelope.

    The tip offset is unsigned. Include both possible sides of the weapon.
    Use measured remaining steps for an existing thrust. For future attacks
    supply a predicted origin and heading. Do not add target radius to blade
    length. This only downgrades certainty in the review, never certifies it.
    """
    if side not in ('me','foe') or attack not in (LIGHT,RUN_H):
        raise ValueError('only first thrust or running heavy')
    actor=row[side]
    t=_table()
    box=t.room(row)
    if box is None:
        return dict(uncertain=True,reason='unverified_map_or_height')
    if origin is None:
        if actor.get('id')!=attack or actor.get('f') is None:
            return dict(uncertain=True,reason='no_launch')
        origin=pos(actor)
        phase=actor['f']
        heading=complex(actor['fx'],actor['fz']) if heading is None else heading
    else:
        phase=0.
    if heading is None or not abs(heading)>.2:
        return dict(uncertain=True,reason='no_heading')
    axis=unit(heading)
    a=t.a[attack]
    start,end=a['active']
    if phase>=end:
        return dict(uncertain=True,reason='already_ended')
    # Use both baseline and forward steps if the observed launch speed
    # cannot be trusted. The envelope is for caution, not hit prediction.
    minimum=_clearance(origin,box)
    at=None
    for curve in (a['advance'],a.get('advance_forward',a['advance'])):
        anchor=curve[min(len(curve)-1,int(phase))]
        for k in range(start,end):
            if k+1<=phase:
                continue
            tip=origin+axis*(curve[k]-anchor+a['reach'][k])
            off=a['tip_offset_abs'][k-start]
            for sign in (-1,1):
                v=tip+1j*axis*off*sign
                edge=_clearance(v,box)
                if edge<minimum:
                    minimum=edge
                    at=k
    return dict(uncertain=minimum<a['uncertainty'],reason='weapon_near_boundary'
                if minimum<a['uncertainty'] else 'outside_boundary_band',
                nearest_m=round(minimum,4),band_m=a['uncertainty'],frame=at)


def context(row):
    """Separate possible wall bounce and lost direction from clean timing."""
    foe=row['foe']
    aid=foe['id']
    if aid not in (LIGHT,RUN_H):
        return dict(uncertain=True,reason='unsupported')
    heading=complex(foe['fx'],foe['fz'])
    towards=unit(pos(row['me'])-pos(foe))
    if hypot(heading.real,heading.imag)<.2:
        return dict(uncertain=True,reason='no_heading')
    if (unit(heading)*towards.conjugate()).real<.9:
        return dict(uncertain=True,reason='turning')
    return sword_sweep(row,'foe',aid)
