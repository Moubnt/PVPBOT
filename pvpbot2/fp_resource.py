"""Current observed FP and neutral-state admission; no automatic item use."""
import math
from .roll_timing_gate import _clock

VERSION = 'user_small_thrust_FP10_neutral_blue_flask_v1'
TACTIC = 15
FREE_IDS = frozenset((10000000, 10020110, 10020111, 10020112, 10020113, 10020210))


def resource_gate(row, *, required_fp=10):
    if type(required_fp) not in (int, float) or not math.isfinite(required_fp) or required_fp <= 0:
        raise ValueError('positive configured normal-skill FP threshold required')
    result = dict(version=VERSION, required_fp=required_fp, observed=False,
        skill_allowed=False, flask_allowed=False, reason='FP_unknown')
    if not isinstance(row, dict) or row.get('external_gap') is not False:
        return result
    slots = row.get('slots', ())
    if len(slots) != 2:
        return result
    own = slots[0]; now = row.get('read_ended'); fp = own.get('fp'); maximum = own.get('max_fp')
    errors = own.get('read_errors')
    if (type(now) not in (float, int) or not math.isfinite(now)
            or own.get('valid') is not True or not isinstance(errors, dict)
            or 'fp' in errors or 'max_fp' in errors
            or type(fp) not in (float, int) or type(maximum) not in (float, int)
            or not math.isfinite(fp) or not math.isfinite(maximum) or not 0 <= fp <= maximum or maximum <= 0
            or type(own.get('sample_ended')) not in (float, int)
            or not 0 <= now-own['sample_ended'] <= .075):
        return result
    clock, error = _clock(own, now, .075)
    neutral = not error and clock['animation_id'] in FREE_IDS
    result.update(observed=True, fp=fp, max_fp=maximum, neutral=neutral,
        skill_allowed=fp >= required_fp, flask_allowed=fp < required_fp and neutral,
        reason='sufficient_FP' if fp >= required_fp else 'low_FP_neutral' if neutral else 'low_FP_not_neutral')
    return result
