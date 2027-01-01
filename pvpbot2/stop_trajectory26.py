"""Two possible paths for first light after releasing Space while holding S.

Read-only experiment. The lateral sign is unresolved at the decision.
The second estimate can use the visual turn at drop + 4, never a later hit.
Coordinates are complex XZ metres. Offsets are 30 Hz host reads from drop.
"""
from dataclasses import dataclass
from math import isfinite
from .spatial_precision import clamp, dot, unit


@dataclass(frozen=True)
class StopTrace:
    origin: complex
    axis: complex
    box: tuple
    offsets: tuple

    @classmethod
    def create(cls, origin, axis, box, calibration):
        if not all(isfinite(abs(v)) for v in (origin, axis)) or abs(axis)<.2:
            raise ValueError('unmeasured position or direction')
        if (not box or len(box)!=4 or not all(isfinite(v) for v in box)
                or box[0]>=box[1] or box[2]>=box[3] or clamp(origin,box)!=origin):
            raise ValueError('unverified arena')
        curve=calibration['curve']
        if len(curve)!=17 or any(not r['n'] or r['side']<0 or
                not isfinite(r['side']) or not isfinite(r['along']) for r in curve):
            raise ValueError('expected measured offsets from 0 to 16')
        offsets=tuple(complex(r['along'],r['side']) for r in curve)
        if abs(offsets[0])>1e-5:
            raise ValueError('anchor at release')
        return cls(origin,unit(axis),tuple(box),offsets)

    def review(self, tick, *, elapsed=0, facing_at_four=None):
        """Forecast a future point or the present. No retrospective selection.

        Keep both original predictions even if visible turning later identifies
        one path. Clipped positions are for display only. No branch decides
        which weapon or input to use.
        """
        if not isinstance(tick,int) or not isinstance(elapsed,int) or not 0<=elapsed<=tick<len(self.offsets):
            raise ValueError('outside observed horizon')
        if facing_at_four is not None and elapsed<4:
            raise ValueError('turn not observable at decision')
        def candidates(i):
            d=self.offsets[i]
            return tuple(self.origin+self.axis*x for x in (d.conjugate(),d))
        clipped=any(clamp(v,self.box)!=v for i in range(tick+1) for v in candidates(i))
        positions=tuple(clamp(v,self.box) for v in candidates(tick))
        selected=None
        if not clipped and facing_at_four is not None and isfinite(abs(facing_at_four)):
            turn=dot(facing_at_four,1j*self.axis)
            if abs(turn)>.08:
                selected=positions[int(turn>0)]
        return dict(positions=positions,after_turn=selected,clipped=clipped,validated=False)
