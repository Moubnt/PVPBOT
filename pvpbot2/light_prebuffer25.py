"""Conditional backroll displacement after a confirmed running-heavy hit.

The remote actor's displacement is measured from the first visible backroll
sample on the host. Median per 30 Hz animation frame, metres. Historical
fit split only, reproduced by runs/analysis/heavy25/light/backcurve.py.
This is an opportunity estimate, never a cached permission to attack.
"""
from copy import copy
import hashlib
from pathlib import Path

from .light_choices25 import LightChoices25, RUN_H


HEAVY_BACKROLL = (
    0., .0148, .0468, .1101, .2098, .36, .5608, .7899,
    1.0222, 1.2433, 1.4519, 1.6547, 1.8449, 2.0208, 2.1893,
    2.3572, 2.5338, 2.6895, 2.8134, 2.9262, 3.0224, 3.0965,
)


class LightPrebuffer25(LightChoices25):
    """Query a live hit as soon as its damage and hitstun are both visible.

    Keep the existing ordinary roll curve everywhere except for a hypothetical
    immediate backroll following RUN_H. No control changes or state carryover.
    """
    def __init__(self):
        super().__init__()
        self.choices_digest = self.digest
        self.digest = hashlib.sha256(self.digest.encode()+Path(__file__).read_bytes()).hexdigest()
        # Isolate this one hypothesis. All other paths still see the original
        # table, even during another query in a different thread.
        specialised = copy(self.ph)
        specialised.roll = copy(self.ph.roll)
        specialised.roll.curves = dict(self.ph.roll.curves)
        specialised.roll.curves['foe',27111] = HEAVY_BACKROLL
        self._after_heavy = specialised

    def _walk(self,obs,i,z,roll_id,offset,only_now):
        if z['source']!=RUN_H or roll_id!=27111 or z['reply']!='roll':
            return super()._walk(obs,i,z,roll_id,offset,only_now)
        temp = copy(self)
        temp.ph = self._after_heavy
        out = LightChoices25._walk(temp,obs,i,z,roll_id,offset,only_now)
        if out:
            out['buffered']['roll_curve']='host_foe_after_running_heavy'
        return out
