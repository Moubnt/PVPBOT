"""Small, local checks. No game process or policy loading."""
from copy import deepcopy
import json

import pytest

from pvpbot2.roll_attack27 import review, warm_up
from pvpbot2.spatial_precision import IDLE, RUN, ROLL_L, LIGHT, RUN_H, ROLL


def scene(distance=3., attack=ROLL_L, phase=0., target=IDLE, target_f=0., side="foe"):
    row = dict(t=1.,h=30,gap=False,mode="combat",held=[])
    for role in ("me","foe"):
        a = role == side
        row[role] = dict(id=attack if a else target, f=phase if a else target_f,
                         x=distance if a else 0., z=-8., y=-2.562, fx=-1. if a else 1., fz=0.,
                         valid=True,actor=role,hp=100,lock=True,speed=1.)
    return row


def raw(v):
    row = dict(sequence=v["h"], read_ended=v["t"], external_gap=False,
               slots=[], input=dict(enabled=True,held=[],pending={}))
    for i,s in enumerate(("me","foe")):
        body=v[s]
        row["slots"].append(dict(valid=True,sample_ended=v["t"],local_id=i,
            animation_a=body["id"],animation_b=body["id"],animation_internal_id=body["id"],
            animation_elapsed_seconds=body["f"]/30,animation_duration_seconds=2.,animation_speed=1.,
            animation_clock_observed=True,animation_clock_status="observed",
            locked=i==0,lock_target_handle=1,stamina_raw=134,max_stamina=135))
    return row


def prior(v):
    u=deepcopy(v)
    u.update(h=v["h"]-1,t=v["t"]-1/30)
    for role in ("me","foe"):
        u[role]["f"]=max(0.,u[role]["f"]-1)
    return u


@pytest.mark.parametrize("aid",ROLL)
def test_four_rolls_and_actual_attack(aid):
    v=scene(5.,aid)
    z=review([v])
    assert z["timing"]["earliest_window_f"]==[28.,31.]
    assert z["timing"]["light_request_in_f"]==19.
    assert z["dodge"]["timing"] is None and z["watch_dodge"]
    assert z["retreat"]["outside"] is None  # first remote facing may be stale
    v["foe"]["f"]=19.
    z=review([prior(v),v])
    assert z["timing"]["light_request_in_f"]==0.
    assert z["timing"]["earliest_window_f"]==[9.,12.]
    v["foe"]["f"]=20.5
    assert review([v])["timing"] is None
    v["foe"].update(id=ROLL_L,f=.5)
    assert review([v])["timing"]["earliest_window_f"]==[7.5,10.5]


def test_step_at_observed_phase_is_not_counted_twice():
    v=scene()
    z=review([v])
    rows=z["retreat"]["samples"]
    assert [x["k"]for x in rows]==[8,9,10]
    assert [x["step_m"]+x["reach_m"] for x in rows]==pytest.approx([2.23563,3.16918,3.64603])
    v["foe"]["f"]=9.5
    rows=review([v])["retreat"]["samples"]
    assert [x["k"] for x in rows]==[9,10] and rows[0]["step_m"]==0.
    assert rows[-1]["step_m"]==pytest.approx((.96983-.68478)/2)
    v["foe"]["f"]=11.
    assert review([v])["timing"] is None


def test_retreat_reaction_and_actual_clearance_are_separate():
    v=scene()
    orig=deepcopy(v)
    hot=review([v])
    late=review([v],reaction_ms=150.)
    cold=review([v],mode="cold")
    assert hot["retreat"]["outside"] and hot["retreat"]["latest_start_f"]==0
    assert hot["watch_dodge"] and hot["dodge"]["timing"] is None
    assert late["retreat"]["start_f"]==4.5 and late["retreat"]["outside"] is not True
    assert cold["retreat"]["motion_lag_f"]==2.
    assert review([v],direction_wait_f=2.)["retreat"]["start_f"]==2.
    assert review([scene(5.)])["watch_dodge"] is False
    assert hot["hit"] is None and orig==v
    json.dumps(hot,allow_nan=False)


def test_reverse_and_already_retreating():
    v=scene(3.,side="me")
    x=review([v],attacker="me",reaction_ms=150.)
    assert x["retreat"]["start_f"]==4.5 and x["dodge"] is None
    v["foe"]["id"]=RUN
    assert review([v],attacker="me")["retreat"]["outside"] is None
    u=prior(v)
    u["foe"]["x"]+=.19
    y=review([u,v],attacker="me",reaction_ms=150.,mode="cold")
    assert y["retreat"]["already_retreating"] and y["retreat"]["start_f"]==0
    assert y["retreat"]["margin_m"]<x["retreat"]["margin_m"]
    assert y["hit"] is None
    v=scene(5.,27110,15.,side="me")
    z=review([v],attacker="me",reaction_ms=150.,reaction_from="attack")
    assert z["retreat"]["start_f"]==9.5


def test_temporal_order_does_not_predict_interruption():
    v=scene(2.,27110,19.,LIGHT,3.,side="me")
    z=review([v],attacker="me")
    assert z["timing"]["earliest_lead_f"]==1. and z["timing"]["earliest_before"]
    assert z["timing"]["before_opponent"] is None and z["hit"] is None
    assert z["retreat"]["outside"] is None
    assert review([v],attacker="me",extra_start_f=(0.,.5))["timing"]["before_opponent"]
    assert review([v],attacker="me",extra_start_f=(0.,1.))["timing"]["before_opponent"] is None
    v["foe"]["f"]=4.
    assert review([v],attacker="me")["timing"]["before_opponent"] is False
    v["foe"].update(id=RUN_H,f=2.)
    v["me"].update(id=ROLL_L,f=1.)
    assert review([v],attacker="me")["timing"]["before_opponent"] is True
    v["foe"].pop("speed")
    assert review([v],attacker="me")["timing"]["before_opponent"] is None


def test_committed_actors_keep_remaining_steps_and_separate_move_and_fast_exit():
    v=scene(4.,ROLL_L,0.,LIGHT,15.)
    z=review([v])["retreat"]
    assert z["move_gate_f"]==z["release_f"]==10.
    assert z["dodge_gate_f"]==7. and not z["projected_early_exit"]
    curve=warm_up().a[LIGHT]["advance"]
    # Target cannot yet run on F8. It advances from F15 to F23.
    assert z["samples"][0]["distance_m"]==pytest.approx(
        4.-(curve[23]-curve[15])-warm_up().a[ROLL_L]["advance"][8])
    v=scene(4.,ROLL_L,0.,LIGHT,15.,side="me")
    z=review([v],attacker="me",reaction_ms=150.)["retreat"]
    assert z["start_f"]==7. and z["projected_early_exit"] and z["move_gate_f"]==10.
    z=review([v],attacker="me",mode="cold",reaction_ms=150.)["retreat"]
    assert z["start_f"]==10. and not z["projected_early_exit"]


def test_no_implied_sprint_out_of_back_walk():
    v=scene(3.,target=10020111)
    u=prior(v)
    u["me"]["x"]+=.12
    a=review([u,v],reaction_ms=150.)["retreat"]
    assert a["mode"]=="keep_back_walk" and a["start_f"]==0.
    assert a["samples"][0]["distance_m"]==pytest.approx(
        3.+8*warm_up().c["walk"]-warm_up().a[ROLL_L]["advance"][8])


def test_no_continuation_across_gaps_walls_or_untrusted_positions():
    v=scene(3.)
    u=prior(v)
    u["h"]-=1
    assert review([u,v])["timing"] is None
    v["me"]["y"]=9.
    assert review([v])["retreat"]["outside"] is None
    v["me"].update(y=-2.562,x=-9.2)
    v["foe"]["x"]=-6.2
    z=review([v])
    assert z["retreat"]["outside"] is None and "retreat_wall" in z["retreat"]["flags"]
    v["foe"]["f"]=float("nan")
    assert review([v])["timing"] is None
    assert warm_up().legacy.rows[27110]["windows"]["attack"][0][0]==20


def test_lateral_miss_does_not_prove_safe_against_turning_blade():
    v=scene(2.)
    v["foe"].update(fx=-.1,fz=1.)
    z=review([v],reaction_ms=500.)
    assert z["retreat"]["margin_m"]<0 and z["watch_dodge"]
    assert z["retreat"]["outside"] is None


@pytest.mark.parametrize("target,last",[(IDLE,4.),(RUN,3.5)])
def test_native_current_clock_not_a_forecast_or_permission(target,last):
    v=scene(2.,ROLL_L,last,target)
    v["mask"]=[False]*28
    now=raw(v)
    z=review([v],row=now)
    assert z["dodge"]["timing"] and z["dodge"]["attack_visible"]
    assert z["dodge"]["mask_roll"] is False and z["watch_dodge"]
    assert review([v],row=dict(now,sequence=29))["dodge"] is None
    v["foe"]["f"]+=.5
    assert review([v],row=now)["dodge"] is None
    assert review([v],row=raw(v))["dodge"]["timing"] is False
