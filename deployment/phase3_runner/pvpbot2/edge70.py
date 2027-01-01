"""Single-row mirror adjustment. The caller controls legality and versioning."""
from math import isfinite

from pvpbot2.escape28 import _guide
from pvpbot2.ground30_v2 import MOBILE
from pvpbot2.space_table import LIGHT, ROLL_L, RUN, _val


def adjust(row, widening, hint, *, stale=False):
    """Only discount a discretionary R1 versus waiting. Keep every other hint."""
    if stale or not row or not row[0] or hint.exposed:
        return hint
    (s, height, _), _, _ = row
    d = s.distance
    if (s.committed or not abs(height) <= .08 or not 0 < d < 9.
            or not abs(s.enemy_speed) <= .33 or not abs(widening) <= .32
            or not isfinite(s.enemy_f) or not 0 <= s.enemy_f < 90
            or not 0 <= s.our_f < 90):
        return hint

    def soften(reason, amount):
        return hint._replace(reason=reason, first=amount) if amount > hint.first else hint

    if s.enemy == 27111 and s.us in (LIGHT, LIGHT + 10, ROLL_L) and s.enemy_f <= 24:
        # Identical axial estimate to V5. It ignores wall contact and steps.
        curve = _guide().ph.legacy.rolls[27111]['travel_other']
        end = d + curve[20] - _val(curve, min(s.enemy_f, 20))
        if end > 3.60:
            if s.us == LIGHT + 10:
                return soften('third_after_backroll', .992 if end >= 4. else .965)
            if end >= 3.80 and widening >= .05 and s.enemy_speed <= -.05:
                return soften('separating_backroll', .992)
        return hint

    # Do not damp a running attack or an enemy thrust still advancing.
    if s.us not in MOBILE or s.us == RUN or not -.27 <= s.our_speed <= .08:
        return hint
    if (s.enemy == RUN and 2.35 <= d < 4.15 and s.enemy_f >= 2.5
            and abs(s.enemy_cos) <= .45 and s.our_cos >= .75
            and s.enemy_speed <= -.04 and widening >= .03 and .075 <= s.enemy_side <= .30):
        return soften('diagonal_run_away', .62)
    if (s.enemy == LIGHT and s.enemy_f >= _guide().ph.a[LIGHT]['active'][1]
            and 4.0 <= d < 5.2 and s.our_speed <= .035 and abs(s.enemy_speed) <= .045
            and s.our_cos >= .90 and s.enemy_cos >= .90 and s.enemy_side <= .15):
        return soften('late_distant_reply', .38)
    return hint
