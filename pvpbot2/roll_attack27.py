"""Read-only roll -> rolling R1 review for the locked F27 mirror.

Input is an extend25.liveplan.observe prefix ending at this sample. Times
are relative to it in 30 Hz frames. Intervals are half-open. A hypothesised
follow-up is not an observed attack, an action mask, or a hit label.
"""
from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path

from .spatial_precision import (
    IDLE, RUN, ROLL, ROLL_L, PhysicalTable, _val, clamp, continuous, dot, other, pos, unit,
)

HZ = 30
_PHYSICS = "0e76be70e48b882860064752de0ed6fd08ff64f0b0e3479145770e93d960cce7"


@lru_cache(maxsize=1)
def warm_up():
    """Verify the same physics, geometry, roll curves and timing as space24."""
    path = Path(__file__).resolve().parents[1] / "configs/precision24/physics.json"
    if sha256(path.read_bytes()).hexdigest() != _PHYSICS:
        raise ValueError("unreviewed F27 physics")
    ph = PhysicalTable()
    rows = ph.legacy.rows
    if not all(rows[k]["windows"]["attack"] == [[20, 60]] for k in ROLL) or (
        rows[ROLL_L]["active"] != [[8, 11]] or ph.a[ROLL_L]["active"] != [8, 11]
    ):
        raise ValueError("unexpected roll or rolling R1 windows")
    return ph


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _next_attack(actor, ph):
    """The current attack or a conditional earliest reply out of a roll."""
    aid, f = actor["id"], actor["f"]
    speed = actor.get("speed", 1.)
    if aid in ROLL:
        lo = ph.legacy.rows[aid]["windows"]["attack"][0][0]
        if f > lo:  # missed the earliest branch, no known end to the rolling R1 mapping
            return None
        onset = (lo-f)/speed
        return dict(kind="if_roll_light", first_f=onset+8, end_f=onset+11)
    if aid in ph.a:
        for lo, end in ph.legacy.rows[aid]["active"]:
            if f < end:
                return dict(kind="observed_attack", first_f=(lo-f)/speed, end_f=(end-f)/speed)
    return None


def _timing(a, b, ph, extra_start_f):
    roll = a["id"] in ROLL
    f, speed = a["f"], a.get("speed", 1.)
    target = _next_attack(b, ph)
    if roll:
        opening = ph.legacy.rows[a["id"]]["windows"]["attack"][0][0]
        if f > opening:
            return None
        onset = (opening-f)/speed
        first, end = onset+8, onset+11
        # One control period is the light-request lead, not an early hit.
        request = max(0., onset-1.)
    elif a["id"] == ROLL_L and f < 11:
        onset = -f/speed
        first, end = (8-f)/speed, (11-f)/speed
        request = None
    else:
        return None
    both_clocks = "speed" in a and "speed" in b
    gap = None if not target else target["first_f"]-first
    bounds = extra_start_f if roll else (0., 0.)
    order = None
    # A positive earliest lead only proves a possible ordering. If an onset
    # interval was measured, require the entire interval to be on one side.
    if both_clocks and gap is not None and target["kind"] == "observed_attack":
        if gap <= 0 or (bounds and gap <= bounds[0]):
            order = False
        elif bounds and gap > bounds[1]:
            order = True
    return dict(kind="if_roll_light" if roll else "observed_roll_light",
                onset_f=onset, earliest_window_f=[first,end], light_request_in_f=request,
                observed_speeds=both_clocks, opponent=target, earliest_lead_f=gap,
                earliest_before=None if gap is None else gap>0,
                start_delay_bounds_f=bounds, before_opponent=order)


def _dodge(v, row):
    """Confirm only native timing, never override mask, ownership or inputs."""
    result = dict(timing=None, reason="need_same_sample")
    if v["foe"]["id"] in ROLL:
        return dict(timing=None, reason="roll_only_no_attack")
    if not row:
        return result
    from .escape27 import warm_up as gate_data
    from .action_window_gate import evaluate_action_windows
    from .attack_animation_gate import observed_attack_animation
    from .roll_timing_gate import evaluate_roll_timing

    frames, cfg, _ = gate_data()
    now = row["read_ended"]
    me, foe = row["slots"]
    attack = observed_attack_animation(frames,foe,now=now)
    cancel = evaluate_action_windows(frames,me,now,request_lead_s=1/HZ,light_request_lead_s=1/HZ)["roll"]
    check = evaluate_roll_timing(frames,row,now,cfg)
    result.update(timing=check["allowed"], reason=check["reason"],
                  attack_visible=attack["allowed"], cancel=cancel["allowed"])
    targets = check.get("target_attack_windows")
    protected = check.get("predicted_mandatory_iframe_guarantee_bounds")
    if targets and protected:
        # Only a forecast for the same current animation and locomotion.
        hi = (targets[0]["start_at"]-protected[0]["guaranteed_start_at"])*HZ
        result["timing_slack_f"] = hi
    mask = v.get("mask")
    result["mask_roll"] = bool(mask[13]) if mask is not None and len(mask)>13 else None
    return result


def _velocity(prefix, side):
    if len(prefix)<2:
        return None
    p,q = prefix[-2:]
    if p[side]["id"] != q[side]["id"]:
        return None
    return (pos(q[side])-pos(p[side]))/((q["t"]-p["t"])*HZ)


def _retreat(prefix, side, timing, ph, reaction, direction_wait, mode, lead):
    v = prefix[-1]
    target = other(side)
    a,b = v[side],v[target]
    unknown = dict(latest_start_f=None, outside=None, reason="unsupported_motion")
    if any(not _number(body.get(k)) for body in (a,b) for k in ("x","z","fx","fz")):
        return dict(unknown, reason="missing_geometry")
    if a.get("speed",1.) != 1. or b.get("speed",1.) != 1.:
        return dict(unknown, reason="uncalibrated_speed")
    axis = unit(pos(b)-pos(a))
    if not axis:
        return dict(unknown, reason="coincident_centers")
    flags = set()
    if not timing["observed_speeds"]:
        flags.add("nominal_speed")
    box = ph.room(v)
    if box is None:
        flags.add("map_unknown")
    pose = ph.a[ROLL_L]
    band = pose["uncertainty"]
    phase = 0.
    if a["id"] in ROLL:
        projection = ph.roll.predict(prefix,len(prefix)-1,side,target_f=20.)
        if not projection:
            return dict(unknown,reason="missing_roll_track")
        flags.update(projection["flags"])
        band += projection["uncertainty"]
        start = complex(projection["x"],projection["z"])
        # Hypothetical locked turn, not the direction of travel during the roll.
        face = unit(pos(b)-start)
    else:
        start, phase = pos(a), a["f"]
        face = unit(complex(a["fx"],a["fz"]))
    if not face:
        return dict(unknown,reason="no_attack_heading")
    if dot(face,pos(b)-start)<=0:
        flags.add("turn_or_crossing")
    begin,end = pose["active"]
    samples = []
    for k in range(begin,end):
        # The current centre already contains the step up to the observed phase.
        until = timing["onset_f"]+k-lead
        if until+1 <= 0:
            continue
        step = _val(pose["advance"],max(k,phase))-_val(pose["advance"],phase)
        raw = start+face*step
        here = clamp(raw,box)
        if raw != here or clamp(raw+pose["reach"][k]*face,box) != raw+pose["reach"][k]*face:
            flags.add("wall")
        samples.append((k,max(0.,until),here))
    if not samples:
        return dict(unknown,reason="past_projection")
    vel = _velocity(prefix,target)
    walking_back = b["id"] == 10020111
    already = (b["id"] == RUN or walking_back) and vel is not None and dot(vel,axis)>0
    if (b["id"] == RUN or walking_back) and not already:
        return dict(unknown,reason="unverified_run_direction")
    # A committed thrust still moves the defender before the Move gate.
    # Only the defender's remaining stride counts. The observed earlier
    # sprint exit on a prepared opponent is a separate hypothesis, never
    # permission to take a Block exit as a free Move on the local actor.
    gate = 0.
    gates = ph.legacy.gates(b["id"],b["f"])
    carry = lambda t: pos(b)
    if b["id"] in ph.a:
        if gates["move"] is None:
            return dict(unknown,reason="unknown_move_gate")
        gate = gates["run"] if target=="foe" and mode=="hot" else gates["move"]
        heading = unit(complex(b["fx"],b["fz"]))
        if not heading:
            return dict(unknown,reason="missing_target_heading")
        curve = ph.a[b["id"]]["advance"]
        initial = _val(curve,b["f"])
        def carry(t):
            return pos(b)+heading*(_val(curve,b["f"]+min(t,gate))-initial)
    elif b["id"] not in (IDLE,RUN) and not walking_back:
        return dict(unknown,reason="unsupported_target_animation")
    if already:
        mode = "hot"
        if abs(dot(vel,1j*axis))>abs(dot(vel,axis)):
            flags.add("oblique_retreat")
    first = 0. if already else max(reaction,direction_wait,gate)
    lag = ph.c["input_frames"] if mode=="cold" else 0.
    route = ph.route(prefix,len(prefix)-1,target,mode=mode)
    if not route:
        return unknown
    anchor = route.displacement(route.wait)

    def sweep(delay):
        rows = []
        clipped = False
        for k,at,here in samples:
            u = max(0.,at-delay-lag)
            travel = (ph.c["walk"]*u if walking_back else
                      route.displacement(route.wait+u)-anchor)
            raw = carry(at)-route.axis*travel
            there = clamp(raw,box)
            clipped |= there != raw
            z = there-here
            # A lateral miss in one pose is not proof that a locked turn
            # cannot catch up. Also test the radial extent over all headings.
            # reach and half_width already include the target allowance.
            width = pose["half_width"]
            tip = math.hypot(pose["reach"][k]-width,
                             pose["tip_offset_abs"][k-begin])+width
            radial = abs(there-start)-abs(here-start)-tip
            rows.append(dict(k=k, at_f=at, distance_m=abs(z),
                             margin_m=ph.margin(ROLL_L,k,z,face),
                             radial_clearance_m=radial,
                             step_m=abs(here-start), reach_m=pose["reach"][k]))
        return rows,clipped

    rows,clipped = sweep(first)
    if clipped:
        flags.add("retreat_wall")
    peak = max(x["margin_m"] for x in rows)
    # Only claim a projection outside the empirical band. The band is not
    # a statistical bound. A possible intersect is never evidence of damage.
    def outside_band(points):
        return all(x["margin_m"] < -band and x["radial_clearance_m"] > band
                   for x in points)

    static, _ = sweep(samples[-1][1]+1)
    outside_still = outside_band(static)
    deadline = None
    if not already and not outside_still and not flags:
        # Last whole-frame launch on the host clock, inclusive. Do not
        # binary-search a possibly non-monotone side-roll/wall trajectory.
        for k in range(math.floor(samples[-1][1]),math.ceil(gate)-1,-1):
            waits, blocked = sweep(k)
            if not blocked and outside_band(waits):
                deadline = k
                break
    return dict(mode="keep_back_walk" if walking_back else mode, already_retreating=already,
                start_f=first, motion_lag_f=lag, release_f=gate, move_gate_f=gates["move"],
                dodge_gate_f=gates["dodge"], projected_early_exit=gate<gates["move"],
                latest_start_f=deadline, outside_still=outside_still if not flags else None,
                outside=None if flags else True if outside_band(rows) else False if peak>band else None,
                margin_m=peak, band_m=band, flags=sorted(flags), samples=rows,
                reason="conditional" if not flags else "uncertain_geometry")


def review(prefix, *, attacker="foe", reaction_ms=0., reaction_from="now",
           direction_wait_f=0., mode="hot", remote_lead_f=0., extra_start_f=None, row=None):
    """Return conditional timing, withdrawal geometry and current gate evidence.

    attacker='foe': defend against a possible enemy R1, then re-evaluate
    after animation 27032300 actually appears. For our own roll use 'me'.
    reaction_from='now' starts the reaction clock at this observation.
    'attack' instead uses the projected or observed rolling R1 onset.
    hot = sprint already prepared. cold = measured walk-to-run path.
    Already retreating targets keep moving in either scenario. Deadlines
    concern *movement curves*, not guaranteed key dispatch times.

    extra_start_f=(min,max) optionally supplies supported extra frames
    between the F20 gate and R1 onset. It affects only the timing verdict.
    Geometry always tests the earliest branch. remote_lead_f can advance
    its projected contact times, never the native dodge gate. Missing
    evidence returns None. No output authorizes a key or guarantees a hit.
    """
    if (attacker not in ("foe","me") or reaction_from not in ("now","attack")
            or mode not in ("hot","cold") or any(not _number(x) or x<0 for x in
                                                  (reaction_ms,direction_wait_f,remote_lead_f))):
        raise ValueError("invalid timing or motion scenario")
    if extra_start_f is not None and (len(extra_start_f)!=2 or
            not all(_number(x) for x in extra_start_f) or not 0<=extra_start_f[0]<=extra_start_f[1]):
        raise ValueError("invalid additional startup interval")
    res = dict(attacker=attacker, advisory=True, hit=None, timing=None, retreat=None,
               dodge=None, watch_dodge=None, reason="invalid_source")
    if not prefix:
        return res
    v = prefix[-1]
    if (v.get("mode")!="combat" or v.get("gap") is not False or v.get("maintenance")
            or not _number(v.get("t")) or type(v.get("h")) is not int):
        return res
    res["source_h"] = v["h"]
    if row is None:
        row = v.get("gate_row")
    if row is not None and (row.get("read_ended")!=v["t"] or row.get("sequence")!=v["h"]
            or row.get("external_gap") is not False or len(row.get("slots") or ())!=2):
        return dict(res,reason="source_mismatch")
    v = dict(v)
    for index,side in enumerate(("me","foe")):
        actor = v.get(side) or {}
        if (actor.get("valid") is not True or type(actor.get("id")) is not int or
                not _number(actor.get("f")) or actor["f"]<0 or not _number(actor.get("hp"))
                or actor["hp"]<=0 or actor.get("phase_status","observed")!="observed"):
            return res
        if row is not None:
            raw = row["slots"][index]
            elapsed = raw.get("animation_elapsed_seconds")
            stamp = raw.get("sample_ended")
            if (raw.get("valid") is not True or raw.get("animation_clock_observed") is not True
                    or raw.get("animation_clock_status") not in (None,"observed")
                    or raw.get("animation_internal_id")!=actor["id"] or not _number(elapsed)
                    or abs(elapsed*HZ-actor["f"])>.001 or not _number(stamp)
                    or not 0<=v["t"]-stamp<=.075):
                return dict(res,reason="clock_mismatch")
            v[side] = actor = dict(actor,speed=raw.get("animation_speed"))
        if not _number(actor.get("speed",1.)) or actor.get("speed",1.)<=0:
            return dict(res,reason="invalid_speed")
    if v["me"].get("lock") is not True:
        return dict(res,reason="unlocked")
    obs = [*prefix[-13:-1],v]
    # Historical continuity must not cross a reset or actor replacement.
    for j in range(len(obs)-1,0,-1):
        try:
            ok = continuous(obs[j-1],obs[j])
            ok = ok and all(_number(obs[j-1][s].get(k)) for s in ("me","foe")
                            for k in ("x","z","f","fx","fz"))
        except (KeyError,TypeError,ValueError):
            ok = False
        if not ok:
            if j==len(obs)-1:
                return dict(res,reason="discontinuity")
            obs = obs[j:]
            break
    ph = warm_up()
    timing = _timing(v[attacker],v[other(attacker)],ph,extra_start_f)
    if not timing:
        if attacker=="foe" and v[attacker]["id"] in ROLL:
            res.update(watch_dodge=True,dodge=_dodge(v,row))
        return dict(res,reason="no_supported_roll_branch")
    react = reaction_ms*HZ/1000.
    if reaction_from=="attack":
        react = max(0.,timing["onset_f"]+react)
    retreat = _retreat(obs,attacker,timing,ph,react,direction_wait_f,mode,remote_lead_f)
    res.update(timing=timing,retreat=retreat,reason="conditional")
    if attacker=="foe":
        # A forecast that backing away *could* work is not observed clearance.
        res.update(dodge=_dodge(v,row),watch_dodge=retreat.get("outside_still") is not True)
    return res
