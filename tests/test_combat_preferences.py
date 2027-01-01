import pytest

from pvpbot2.combat_preferences import (
    CombatPreferenceConfig, ConfirmedLight, ContinuousDamageEvent, PreferenceSample,
    PreferenceState, SlotSnapshot, advance_preferences,
)
from pvpbot2.frame_data import FrameData


class Frames:
    def describe(self, animation_id, phase_seconds=None):
        if animation_id == 27032000:
            return {"animation_known": True, "attacks_known": True, "iframes_known": False, "labels": ["Attack"],
                    "attack_windows": [{"start_seconds": .10, "end_seconds": .20,
                                        "active_now": .10 <= phase_seconds < .20}], "iframes": []}
        if animation_id == 27110:
            return {"animation_known": True, "attacks_known": False, "iframes_known": True, "labels": ["Dodge"],
                    "attack_windows": [], "iframes": [{"start_seconds": .12, "end_seconds": .22, "optional": False}]}
        if animation_id == 27111:
            return {"animation_known": True, "attacks_known": False, "iframes_known": False, "labels": ["Dodge"],
                    "attack_windows": [], "iframes": []}
        if animation_id == 27031710:
            return {"animation_known": True, "attacks_known": True, "iframes_known": False, "labels": ["Attack"], "attack_windows": [], "iframes": []}
        return {"animation_known": True, "attacks_known": False, "iframes_known": False, "labels": ["Idle"], "attack_windows": [], "iframes": []}


def slot(animation_id=10000000, phase=.0, *, x=0., z=0., valid=True, clock_reliable=True):
    return SlotSnapshot(valid, x, z, animation_id, phase, 1.0, clock_reliable)


def sample(at, own_id=10000000, own_phase=.0, enemy_id=10000000, enemy_phase=.0, *, distance=1., hp=True, maintenance=False, gap=False, terminal=False, clock_reliable=True):
    return PreferenceSample(at, slot(own_id, own_phase, x=0, clock_reliable=clock_reliable), slot(enemy_id, enemy_phase, x=distance, clock_reliable=clock_reliable),
                            hp_complete=hp, maintenance_active=maintenance, external_gap=gap, terminal_or_reset=terminal)


def step(state, before, after, *, confirmations=(), damage=(), config=CombatPreferenceConfig(), frames=None):
    return advance_preferences(state, before, after, Frames() if frames is None else frames, tuple(damage), tuple(confirmations), config)


def test_far_cost_uses_real_reliable_dt_and_never_fixed_wait():
    result = step(PreferenceState(), sample(0., distance=9.), sample(.05, distance=8.2))
    assert result.cost == pytest.approx(-2.5)
    far = result.evidence[0]
    assert far.status == "charged" and far.detail["dt_s"] == pytest.approx(.05)
    result = step(PreferenceState(), sample(0., distance=9.), sample(.05, distance=7.9))
    assert result.cost == 0 and not any(x.status == "charged" for x in result.evidence)
    # A fresh position/HP edge remains usable when just the animation clock is absent.
    result = step(PreferenceState(), sample(0., distance=9., clock_reliable=False),
                  sample(.05, distance=9., clock_reliable=False))
    assert result.cost == pytest.approx(-2.5)


def test_light_whiff_requires_confirmed_actual_window_and_continuous_settlement():
    state = PreferenceState(); cfg = CombatPreferenceConfig(settlement_grace_s=.25)
    confirmation = ConfirmedLight("a1", 27032000, .05)
    r = step(state, sample(0.), sample(.05, own_id=27032000, own_phase=.15), confirmations=(confirmation,), config=cfg)
    state = r.state
    assert any(x.reason == "confirmed_light_bound_to_actual_animation_instance" for x in r.evidence)
    r = step(state, sample(.05, own_id=27032000, own_phase=.15), sample(.10, own_id=27032000, own_phase=.25), config=cfg); state = r.state
    for at in (.15, .20, .25, .30, .35):
        r = step(state, sample(at-.05, own_id=10000000), sample(at, own_id=10000000), config=cfg); state = r.state
    whiffs = [x for x in r.evidence if x.status == "whiff"]
    assert len(whiffs) == 1 and whiffs[0].cost == -50 and whiffs[0].decision_action_id == "a1"


@pytest.mark.parametrize("initial,final,new_id,old_id,late_damage,want", [
    (623, 1184, 5001, 27032000, False, "unknown"),
    (623, 1184, 5001, 27032000, True, "damage_observed"),
    (623, 1184, 10000000, 27032000, False, "whiff"),
    (623, 623, 5001, 27032000, False, "whiff"),
    (623, 1184, 5001, 5001, False, "whiff"),
    (None, 1184, 5001, 27032000, False, "whiff"),
])
def test_hit_reaction_on_apparent_enemy_refill(initial,final,new_id,old_id,late_damage,want):
    # A remote HP loss and a mod refill can both occur between two host samples.
    from dataclasses import replace
    cfg=CombatPreferenceConfig(settlement_grace_s=.25)
    def obs(t, hp, enemy, phase):
        return replace(sample(t,own_id=27032000,own_phase=t+.10,enemy_id=enemy,
                              enemy_phase=phase),enemy_hp=hp)
    frames=[obs(0.,initial,old_id,0.),obs(.05,initial,old_id,.05),obs(.10,initial,old_id,.10)]
    frames.extend(obs(t,final,new_id,t-.14) for t in (.15,.20,.25,.30,.35))
    state=PreferenceState()
    final_events=[]
    for i,(a,b) in enumerate(zip(frames,frames[1:])):
        hit=(ContinuousDamageEvent("enemy","damage","combat",.16,.17,100),) if late_damage and i==3 else ()
        result=step(state,a,b,config=cfg,confirmations=(ConfirmedLight("trial",27032000,.05),) if i==0 else (),damage=hit)
        state=result.state
        final_events.extend(e for e in result.evidence if e.decision_action_id=="trial" and e.status not in ("bound","pending"))
    assert len(final_events)==1
    event=final_events[0]
    assert event.status==want
    if want=="unknown":
        assert event.reason=="enemy_hp_rise_with_new_hit_reaction"
    assert event.cost==(-50 if want=="whiff" else 0)


def test_enemy_verified_roll_iframe_overlap_is_evaded_not_whiff():
    state = PreferenceState(); confirmation = ConfirmedLight("a2", 27032000, .05)
    r = step(state, sample(0.), sample(.05, own_id=27032000, own_phase=.15, enemy_id=27110, enemy_phase=.15), confirmations=(confirmation,)); state = r.state
    assert any(x.status == "evaded" for x in r.evidence) and r.cost == 0


def test_damage_interruptions_and_critical_or_unreliable_cases_never_penalize_whiff():
    confirmation = ConfirmedLight("a3", 27032000, .05)
    r = step(PreferenceState(), sample(0.), sample(.05, own_id=27032000, own_phase=.15), confirmations=(confirmation,)); state = r.state
    damage = ContinuousDamageEvent("enemy", "damage", "combat", .06, .07, 100)
    r = step(state, sample(.05, own_id=27032000, own_phase=.15), sample(.10, own_id=27032000, own_phase=.25), damage=(damage,))
    assert any(x.status == "damage_observed" for x in r.evidence) and r.cost == 0
    critical = step(PreferenceState(), sample(0.), sample(.05, own_id=27031710, own_phase=.1), confirmations=(ConfirmedLight("a4", 27031710, .05),))
    assert any(x.reason == "critical_or_ambiguous_light_animation" for x in critical.evidence) and critical.cost == 0
    gap = step(PreferenceState(), sample(0., distance=9.), sample(.05, distance=9., gap=True))
    assert gap.cost == 0 and any(x.status == "unknown" for x in gap.evidence)


def test_unverified_roll_iframe_or_unobserved_confirmation_is_unknown_without_cost():
    confirmation = ConfirmedLight("a5", 27032000, .05)
    result = step(PreferenceState(), sample(0.),
                  sample(.05, own_id=27032000, own_phase=.15, enemy_id=27111, enemy_phase=.15),
                  confirmations=(confirmation,))
    assert result.cost == 0
    assert any(item.reason == "enemy_roll_iframe_track_unknown" for item in result.evidence)

    state = PreferenceState((confirmation,))
    result = step(state, sample(.40), sample(.45))
    assert result.cost == 0
    assert any(item.reason == "confirmed_light_actual_animation_not_observed" for item in result.evidence)


def test_multiple_confirmations_do_not_guess_a_second_actual_instance():
    first = ConfirmedLight("a6", 27032000, .05)
    second = ConfirmedLight("a7", 27032000, .05)
    result = step(PreferenceState(), sample(0.), sample(.05, own_id=27032000, own_phase=.15),
                  confirmations=(first, second))
    assert result.cost == 0
    assert any(item.decision_action_id == "a7" and item.reason == "another_light_instance_already_pending"
               for item in result.evidence)


def test_real_frame_data_uses_bound_attack_instance_not_later_own_animation():
    frames = FrameData.load()
    # 27032000 has the real Attack window [13,17]/30; 27110's mandatory
    # Roll iframe starts at frame zero.  These values exercise FrameData's
    # actual ``remaining window`` behaviour rather than the tiny fake above.
    confirmation = ConfirmedLight("actual-roll", 27032000, .45)
    evaded = step(PreferenceState(), sample(.40, own_id=0),
                  sample(.45, own_id=27032000, own_phase=.45, enemy_id=27110, enemy_phase=.10),
                  confirmations=(confirmation,), frames=frames)
    assert any(item.status == "evaded" for item in evaded.evidence)

    state = PreferenceState()
    result = step(state, sample(.40, own_id=0), sample(.45, own_id=27032000, own_phase=.45, enemy_id=0),
                  confirmations=(ConfirmedLight("late-roll", 27032000, .45),), frames=frames)
    state = result.state
    for before_at, before_phase, after_at, after_phase in ((.45, .45, .50, .50), (.50, .50, .56, .56), (.56, .56, .60, .60)):
        result = step(state, sample(before_at, own_id=27032000, own_phase=before_phase, enemy_id=0),
                      sample(after_at, own_id=27032000, own_phase=after_phase, enemy_id=0), frames=frames)
        state = result.state
    # The actual attack ended at .5667.  This later Roll begins at .64 and
    # therefore cannot retroactively turn the completed attack into evaded.
    result = step(state, sample(.60, own_id=0, enemy_id=0), sample(.65, own_id=0, enemy_id=27110, enemy_phase=.01), frames=frames)
    state = result.state
    assert not any(item.status == "evaded" for item in result.evidence)
    for at in (.70, .75, .80, .85):
        result = step(state, sample(at - .05, own_id=0, enemy_id=0), sample(at, own_id=0, enemy_id=0), frames=frames)
        state = result.state
    assert any(item.status == "whiff" for item in result.evidence)


def test_same_id_phase_restart_before_completion_is_unknown():
    frames = FrameData.load()
    result = step(PreferenceState(), sample(.40, own_id=0), sample(.45, own_id=27032000, own_phase=.45),
                  confirmations=(ConfirmedLight("same-id-restart", 27032000, .45),), frames=frames)
    result = step(result.state, sample(.45, own_id=27032000, own_phase=.45),
                  sample(.50, own_id=27032000, own_phase=.10), frames=frames)
    assert result.cost == 0
    assert any(item.reason == "actual_light_same_id_restarted_before_all_attack_windows_completed"
               for item in result.evidence)
