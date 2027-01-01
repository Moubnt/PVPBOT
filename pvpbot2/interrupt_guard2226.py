"""Pre-commit interrupt advice for the verified V2226 Fire Spear mirror only.

Columns are Light (including roll R1), running R1, running R2, new skill.
The caller keeps the original legality mask, releases, dodge priority and
pending inputs. A risk is a soft preference, never a prohibition.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from math import hypot, sqrt
from pathlib import Path
from typing import NamedTuple

from .duel_reach2225 import _MOBILE, _SHORT, trapped_in_reach
from .space_table import LIGHT, ROLL_L, RUN_L, RUN_H, Scene, SpaceTable, _val


class InterruptAdvice(NamedTuple):
    block: tuple[bool, bool, bool, bool]
    risk: tuple[bool, bool, bool, bool]


_CLEAR = (False,) * 4
_NONE = InterruptAdvice(_CLEAR, _CLEAR)
_TABLE = SpaceTable()
# Only these single-contact PVP attacks exceed even the 123 point upper
# bound seen in the approved 95-poise loadout. The short vector does not
# contain current poise. Never guess a broken bar to extend this to R1 #2.
# Verified against the local 1.17 catalog in test_interrupt_guard2226.
_CUT = {LIGHT: 135.2, LIGHT + 50: 140.4, RUN_L: 135.2, RUN_H: 228.8, ROLL_L: 135.2}
_MAX_POISE = 123.
_EARLY_SKILL_ARMOUR = 12.  # 884040000. The 884040001 release is never a new start.
_SEPARATION = 2.  # TAE frames of separation from a possible clash.
_CURVES = {i: tuple(a[k] for k in ('advance', 'other_advance_forward', 'other_advance_back')
                    if k in a) for i, a in _TABLE.a.items() if i in _CUT}


@lru_cache(maxsize=1)
def contract() -> str:
    root = Path(__file__).parent
    return sha256(Path(__file__).read_bytes() + (root/'duel_reach2225.py').read_bytes()
                  + bytes.fromhex(_TABLE.digest)).hexdigest()


def _consistent(s, observed, cols, lo, hi):
    """Only the fitted equipment and a matching current attack clock.

    The mirror loadout carries Fire Spear, not Endure. The older encoder
    sometimes omits Endure observations. Any explicit protection overrides
    this matchup restriction. The roll effect *is* available and required.
    """
    def v(k):
        return float(observed[cols[k]])

    try:
        return (abs(250*v('self_max_stamina_over_250')-155) < .01
                and abs(5000*v('self_max_hp_over_5000')-2612) < .01
                and v('self_hp_valid') == v('self_locked') == v('self_lock_observed') == 1
                and v('self_roll_iframe_effect_known') == 1
                and v('self_roll_iframe_effect_present') == v('self_endure_effect_present') == 0
                and v('self_frame_hyperarmour_active') == v('self_frame_superarmour_active') == 0
                and v('self_charge_active') == v('held_guard') == v('self_guard_active') == 0
                and v('pending_roll') == v('pending_light') == v('pending_heavy') == 0
                and v('enemy_frame_attacks_known') == v('enemy_frame_phase_known') == 1
                and v('enemy_frame_attack0_present') == 1
                and v('enemy_frame_attack0_active') == v('enemy_frame_attack1_present') == 0
                and abs(v('enemy_frame_attack0_start_over_3')*90 - (lo-s.enemy_f)) < .001
                and abs(v('enemy_frame_attack0_end_over_3')*90 - (hi-s.enemy_f)) < .001)
    except (KeyError, IndexError, TypeError, ValueError):
        return False


def interrupt_advice(s: Scene | None, *, height, charged, observed, cols) -> InterruptAdvice:
    """Use the pre-action vector and current Scene. No outcome or future path.

    A hard veto needs the V2225 conservative escape envelope and an incoming
    contact strictly before our earliest possible active/armour frame. Soft
    advice includes a locked turn or forward attack stepping into the blade.
    No advice on unknown attacks, current combos, cancels or already-active
    strikes. A late choice from a known stagger or roll uses its real gate.
    """
    if (s is None or s.committed or s.enemy not in _CUT or s.enemy not in _SHORT
            or _CUT[s.enemy] <= _MAX_POISE or not (.1 < s.distance < 8 and abs(height) <= .08
            and 0 <= s.our_f < 90 and abs(s.our_cos) <= 1.001 and .50 <= s.enemy_cos <= 1.001
            and 0 <= s.our_side <= .20 and 0 <= s.enemy_side <= .14
            and abs(s.our_speed) <= .33 and abs(s.enemy_speed) <= .33)):
        return _NONE
    incoming = _TABLE.a[s.enemy]
    lo, hi = incoming['active']
    if not 0 < s.enemy_f < lo or not _consistent(s, observed, cols, lo, hi):
        return _NONE
    roll = s.us in _TABLE.rolls
    if s.us not in _MOBILE:
        if not (roll or (5000 <= s.us < 5400 and s.us in _TABLE.rows)):
            return _NONE
        gate = _TABLE.gates(s.us, s.our_f)['attack']
        if gate is None or gate > _TABLE.lag:
            return _NONE
        if roll and any(start <= s.our_f < end for start, end in _TABLE.rows[s.us]['iframes']):
            return _NONE

    # The skill acquires protection before it can hit. Unknown postures and
    # the release half of the skill must never be interrupted by this check.
    moves = (ROLL_L if roll else LIGHT, ROLL_L if roll else RUN_L, RUN_H, None)
    first = tuple(_TABLE.a[m]['active'][0] if m else _EARLY_SKILL_ARMOUR for m in moves)
    hard = [False] * 4
    risk = [False] * 4
    mobile = s.us in _MOBILE
    certain = trapped_in_reach(s, height=height, charged=charged)
    curves = _CURVES[s.enemy]
    origin = tuple(_val(xs, s.enemy_f) for xs in curves)
    # Same-frame geometry. Never add the largest advance and reach from
    # different phases. Test each possible enemy startup on that frame.
    for k in range(lo, hi):
        dt = k - s.enemy_f
        travel = [xs[k]-start for xs, start in zip(curves, origin)]
        blade = incoming['reach'][k]
        retreat = max(0., -s.our_speed*dt)
        if certain:
            move_at = 0. if mobile else _TABLE._our_gates(s.us,s.our_f)['move']
            if move_at is not None:
                retreat = max(retreat, _TABLE._walk(dt-move_at, back=True, running=True)
                              + max(0., -_TABLE._me(s, min(move_at, dt))))
        side = max(map(abs, travel))*sqrt(max(0., 1.-s.enemy_cos**2)) + dt*s.our_side
        gap = s.distance + retreat - min(travel)*s.enemy_cos
        solid = (certain and side <= incoming['half_width'] and gap >= -.15
                 and hypot(gap, side) + incoming['uncertainty'] < blade)
        for j, move in enumerate(moves):
            # Give the selected attack a zero-lag start for the hard timing
            # bound. An equal frame or plausible simultaneous hit stays open.
            if dt + _SEPARATION >= first[j] or (roll and j >= 2):
                continue
            if solid:
                hard[j] = True
                continue
            if risk[j] or hard[j]:
                continue
            # Risk only. A turn toward the lock can close the gap as soon as
            # a running attack starts. Do not project continued retreat after
            # that choice, or treat a future turn as an established hit.
            step = 0.
            if move:
                own = _TABLE.a[move]
                step = _val(own.get('advance_forward',own['advance']), dt)
            close_turn = s.distance <= 1.55 and s.enemy_cos >= .50
            aligned = s.enemy_cos >= .94 and s.enemy_side < .10
            if (aligned or close_turn) and s.distance < blade + max(travel)*s.enemy_cos + step:
                risk[j] = True
    return InterruptAdvice(tuple(hard), tuple(r and not b for r,b in zip(risk,hard)))


def interrupt_blocks(s, *, height, charged, observed, cols):
    return interrupt_advice(s, height=height, charged=charged, observed=observed, cols=cols).block
