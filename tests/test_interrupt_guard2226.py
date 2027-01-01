"""The policy sees the current mirror scene only, never the future HP result."""
from dataclasses import replace

import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.interrupt_guard2226 import (
    _CUT, _EARLY_SKILL_ARMOUR, _MAX_POISE, _TABLE, contract,
    interrupt_advice, interrupt_blocks,
)
from pvpbot2.space_table import IDLE, LIGHT, ROLL_L, RUN, RUN_H, RUN_L, Scene


CLOSE = Scene(1.10, IDLE, LIGHT, 2., 8.)
ZERO = (False,) * 4


def inputs(s):
    lo, hi = _TABLE.a.get(s.enemy, _TABLE.a[LIGHT])['active']
    v = dict(self_max_stamina_over_250=155/250, self_max_hp_over_5000=2612/5000,
             self_hp_valid=1, self_locked=1, self_lock_observed=1,
             self_roll_iframe_effect_known=1, self_roll_iframe_effect_present=0,
             self_endure_effect_present=0, self_frame_hyperarmour_active=0,
             self_frame_superarmour_active=0, self_charge_active=0,
             held_guard=0, self_guard_active=0, pending_roll=0, pending_light=0,
             pending_heavy=0, enemy_frame_attacks_known=1, enemy_frame_phase_known=1,
             enemy_frame_attack0_present=1, enemy_frame_attack0_active=0,
             enemy_frame_attack1_present=0, enemy_frame_attack0_start_over_3=(lo-s.enemy_f)/90,
             enemy_frame_attack0_end_over_3=(hi-s.enemy_f)/90)
    return v


def advise(s, *, height=0., **fields):
    v = inputs(s)
    v.update(fields)
    kw = dict(observed=list(v.values()), cols={k:i for i,k in enumerate(v)},
              height=height, charged=False)
    result = interrupt_advice(s, **kw)
    assert not any(hard and soft for hard,soft in zip(*result))
    assert result.block == interrupt_blocks(s, **kw)
    return result


def test_frame_table_poise_and_startup_contract():
    frames = FrameData.load()
    assert len(contract()) == 64
    assert set(_CUT) == {LIGHT, LIGHT+50, RUN_H, RUN_L, ROLL_L}
    for i in (*_CUT, LIGHT+10, LIGHT+20, LIGHT+30, LIGHT+40):
        hit, = frames.describe(i)['attack_windows']
        assert hit['poise_damage_known']
        assert [hit['start_tae'], hit['end_tae']] == _TABLE.a[i]['active']
        if i in _CUT:
            assert hit['poise_damage_min'] == _CUT[i] > _MAX_POISE
        else:
            assert hit['poise_damage_max'] < 95.
    effect, = frames.describe(884040000)['action_poise']
    assert effect['mode'] == 'hyperarmour'
    assert effect['start_tae'] == _EARLY_SKILL_ARMOUR


def test_hard_blocks_only_before_earliest_active_or_armour():
    assert advise(CLOSE).block == (True, True, True, True)
    assert advise(replace(CLOSE, enemy=RUN_H, distance=2.25, enemy_f=9.)).block == (True,)*4
    guarded_skill = advise(replace(CLOSE,enemy_f=5.))
    assert guarded_skill.block == (True, True, True, False)
    # The two-frame separation permits the fast clash but not slower run attacks.
    early = advise(replace(CLOSE,enemy_f=2.))
    assert early.block == ZERO and early.risk == (False, True, True, False)


@pytest.mark.parametrize("move", [LIGHT+10, LIGHT+20, LIGHT+30, LIGHT+40,
                                  27033230, 884040001, 27111, 999999])
def test_nonbreaking_unknown_or_uncalibrated(move):
    assert advise(replace(CLOSE, enemy=move)) == (ZERO, ZERO)


@pytest.mark.parametrize("fields", [
    dict(self_locked=0), dict(self_lock_observed=0), dict(self_charge_active=1),
    dict(self_frame_hyperarmour_active=1), dict(self_frame_superarmour_active=1),
    dict(self_endure_effect_present=1), dict(self_roll_iframe_effect_known=0),
    dict(self_roll_iframe_effect_present=1), dict(pending_heavy=1), dict(pending_light=1),
    dict(pending_roll=1), dict(held_guard=1), dict(self_guard_active=1),
    dict(enemy_frame_attack0_active=1), dict(enemy_frame_attack0_present=0),
    dict(enemy_frame_attack1_present=1), dict(enemy_frame_attack0_start_over_3=0.),
    dict(enemy_frame_attack0_end_over_3=float('nan')), dict(enemy_frame_attacks_known=0),
    dict(self_max_stamina_over_250=.54), dict(self_max_hp_over_5000=.50), dict(height=.15),
])
def test_missing_or_protected_state_preserves_original_distribution(fields):
    assert advise(CLOSE, **fields) == (ZERO, ZERO)
    assert interrupt_advice(CLOSE, height=0., charged=False, observed=[],cols={}) == (ZERO,ZERO)


@pytest.mark.parametrize('fields', [
    dict(distance=7.), dict(enemy_f=13.), dict(enemy_f=0.), dict(us=LIGHT),
    dict(enemy_cos=.1), dict(enemy_side=.25), dict(our_speed=float('nan')),
    dict(committed=True), dict(us=27111, our_f=10.), dict(us=5204,our_f=8.),
])
def test_no_intervention_outside_evidence(fields):
    assert advise(replace(CLOSE, **fields)) == (ZERO, ZERO)


def test_human_2225_reconstructed_decisions():
    # Order is ordinary/roll R1, running R1, running R2, skill initiation.
    # Seq 800: turning opponent, the punishment was plausible but not certain.
    stunned = Scene(1.16344, 5204, LIGHT, 22.9999, 2.5, .90091, .52611,
                    -.01722, .05686, .09446, 0., delay=3.00683)
    assert advise(stunned) == (ZERO, (True, True, True, False))
    # Seq 2216: retreating at the edge, a running attack steps into danger.
    turned = Scene(4.80684, RUN, LIGHT, 4.3958, 7., -.77058, .99969,
                   -.14520, -.00604, .00401, .12777)
    assert advise(turned) == (ZERO, (False, True, True, False))
    # Seq 614: a roll counter at 4.24 m cleared the blade and hit.
    retreat = Scene(4.24170, 27111, LIGHT, 19.9999, 12., .90341, .99748,
                    -.08387, .16581, .03918, 0., delay=3.02268)
    assert advise(retreat) == (ZERO, ZERO)
