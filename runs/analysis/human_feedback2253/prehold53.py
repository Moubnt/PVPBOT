"""Explicit two-source dry-distance actuator calibration. Does nothing on import.

Run only by the designated operator with --live. One running R2 and one
forward roll R1, each followed by exactly one KEYS Guard -> ordinary Light.
Read-only replay via --verify <result-directory>. No model update.
"""
import argparse
from contextlib import ExitStack
import gc
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace as N

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN_HEAVY, ROLL_LIGHT, LIGHT = 27032210, 27032300, 27032000
SOURCES = (RUN_HEAVY, ROLL_LIGHT)
IDLE, RUN, FORWARD_ROLL = 10000000, 10020210, 27110
SETUP_DISTANCE = 15.75
MIN_ATTACK = 11.
MIN_RESET = 6.8
DIR=7
KEYS={"s","d","space"}


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def xy(actor):
    return actor["position_x"], actor["position_z"]


def lines(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def verify(path, expected):
    """Independent post-release check of keys, animation, identity, HP and movement."""
    release = json.loads((path/"release.json").read_bytes())
    need(release["inputs_quiet"] and release["inputs_disabled"] and not release["os_keys"], "release")
    events = list(lines(path/"learner"/"input_events.jsonl"))
    receipts = [e for e in events if e.get("event") == "guard_reset_light_completed"]
    need(not any(e.get("event") == "guard_reset_light_cancelled" for e in events), "cancellation")
    need([r["source"]["source_animation_id"] for r in receipts] == list(expected), "wrong sources")
    frames = {r["sequence"]: r for r in lines(path/"learner"/"samples.jsonl")}
    log = list(lines(path/"play.jsonl"))
    need(log[-1]["event"] == "finished", "unfinished demonstration")
    start, end = log[0]["seq"], log[-1]["seq"]
    signatures = {tuple((a["local_id"], a["hp"]) for a in frames[n]["slots"])
                  for n in range(start, end+1)}
    need(len(signatures) == 1, "identity or HP changed")
    actions = [r for r in log if r["event"] == "source_input"]
    need([r["source"] for r in actions] == list(expected), "wrong input count")
    report = []
    for begin, rec in zip(actions, receipts):
        source = rec["source"]
        g, k = rec["guard_receipt"]["sequence"], rec["new_light"]["sequence"]
        need(source["direction"] == DIR and rec["guard_observed"] and rec["light_pressed"]
             and rec["guard_receipt"]["direction"] == DIR, "no KEYS guard")
        seq = frames[g]
        me, foe = seq["slots"]
        actor = lambda i: frames[i]["slots"][0]
        need(begin["dist"] >= MIN_ATTACK and begin["seq"] < g < k, "attack window")
        need(actor(g-1)["animation_internal_id"] == begin["source"], "intervening animation")
        need(actor(k)["animation_internal_id"] == LIGHT and rec["new_light"]["clock"]["animation_id"] == LIGHT,
             "not an ordinary Light")
        for i in range(g, k):
            need((actor(i).get("animation_clock_companion") or {}).get("animation_id") in (10019000, 10019001)
                 and set(frames[i]["input"]["held"])-{"light"} == KEYS | {"guard"}, "guard or keys changed")
        presses = [e for e in events if e.get("event") == "key_event" and e["operation"] == "press"
                   and e["request_id"] in (rec["request_id"], source["guard_request_id"]) or (e.get("event")=="key_event" and e.get("operation")=="press" and str(e.get("request_id","")).endswith("_prehold"))]
        need({e["key"] for e in presses[:-2]}==KEYS-{"space"}
             and [e["key"] for e in presses[-2:]]==["guard","light"], "missing direction physical press")
        need(set(presses[-2]["held_after"])==KEYS|{"guard"}
             and set(presses[-1]["held_after"])==KEYS|{"guard","light"},"physical keys changed")
        x, z = xy(me)
        u, v = xy(foe)
        length = math.hypot(u-x, v-z)
        need(length >= MIN_RESET, "unexpected reset distance")
        j = next(i for i in range(k, k+14) if actor(i)["animation_internal_id"] == LIGHT
                 and actor(i)["animation_elapsed_seconds"] >= .049)
        a, b = xy(actor(j))
        fwd = 100*((a-x)*(u-x)+(b-z)*(v-z))/length
        right = 100*((a-x)*(v-z)-(b-z)*(u-x))/length
        report.append(dict(source=begin["source"], direction=DIR, guard_seq=g, light_seq=k,
                           attack_at_m=begin["dist"], guard_at_m=length, target=LIGHT,
                           guard_to_light_ms=1000*(frames[k]["read_ended"]-seq["read_ended"]),
                           light_phase=actor(j)["animation_elapsed_seconds"],
                           forward_cm=fwd, right_cm=right, backward=fwd<0))
    return dict(released=True, no_damage=True, checks=report)


def position_key(x, z, u, v, half):
    """Move on the open side of the square without touching lock-on."""
    dist = math.hypot(x-u, z-v)
    radius = math.hypot(u, v)
    need(radius > 1 and dist > .15, "no safe placement")
    ux, uz = (x-u)/dist, (z-v)/dist
    tx, tz = -u/radius, -v/radius
    need(max(abs(u+tx*SETUP_DISTANCE), abs(v+tz*SETUP_DISTANCE)) < half-.7,
         "partner too central for safe setup")
    angle = math.atan2(ux*tz-uz*tx, ux*tx+uz*tz)
    if abs(angle) > .13:
        return 4 if angle > 0 else 2
    if dist < SETUP_DISTANCE-.2:
        need(max(abs(u+ux*SETUP_DISTANCE), abs(v+uz*SETUP_DISTANCE)) < half-.35,
             "insufficient retreat space")
        return 3
    return 1 if dist > SETUP_DISTANCE+.3 else 0


def play(game, folder, hwnd, sources, cal, journal):
    rt = game.runtime
    manager = N(backend=N(_light_exhaustion_proof=None, local=game),
                sampled_guard_reset_source=lambda *a, **k: None)
    opt = cal.GuardResetOption(manager, version=cal.OUTCOME_VERSION)
    opt.enable_direction_policy(N(choose=lambda obs, aid: (DIR, [float(i==DIR) for i in range(9)])))
    clock = time.perf_counter
    game.start()
    for _ in range(4):
        game.tick()
    need(cal.win32gui.GetForegroundWindow() == hwnd, "focus")
    def ready():
        need(cal.win32gui.GetForegroundWindow()==hwnd and not (cal.win32api.GetAsyncKeyState(121)&32768)
            and not any((ROOT/"runs"/k).exists() for k in ("STOP","PAUSE")) and not (folder/"END").exists(),"stop/focus")
        r=game.tick()
        a,b=r["slots"]
        need(a["name"]=="ExampleHost" and b["name"]=="ExampleGuest" and all(q["valid"] and q["max_hp"]==2612 and q["hp"]>1 and q["max_stamina"]==155 and abs(q["position_y"]-cal.FLOOR)<.46 and max(map(abs,xy(q)))<cal.HALF for q in (a,b)) and not r["input"].get("fault_reason"),"arena before maintenance")
        return a,b
    def maintenance(kind):
        ready()
        game.start_maintenance(kind)
        until=clock()+18.
        while not game.maintenance_done():
            need(clock()<until,"timeout")
            ready()
        cal.d.save(folder/("maintenance_"+kind+".json"),game.finish_maintenance())
    a,b=ready()
    need(b["hp"]>=2000,"partner not ready")
    if a["hp"]<2000:
        maintenance("prepare_reset")
        maintenance("reset")
        until=clock()+8
        while ready()[0]["hp"]!=2612:need(clock()<until,"no refill")
    if not ready()[0]["locked"]:maintenance("prepare")
    until=clock()+6.
    while True:
        a,b=ready()
        if a["animation_internal_id"]==IDLE and a["stamina_raw"]>=150:break
        need(clock()<until,"not idle")
    game.resume()
    deadline = clock()+42.
    since = clock()
    state, index, uid, movement = "place", 0, 0, None
    identity = stationary = None
    completed = None
    parked=False
    tick_valid = since

    def log(event, **details):
        info = dict(event=event, state=state, seq=r["sequence"], time=t, dist=distance, anim=aid,
                    phase=phase, held=inp["held"], source=source, **details)
        journal.write(json.dumps(info)+"\n")
        print(event, r["sequence"], round(distance, 2), aid, round(phase, 3), flush=True)

    def send(name, move, sprint, tactic, **kw):
        nonlocal uid, movement
        need(clock()-t <= .024 and cal.win32gui.GetForegroundWindow() == hwnd, "stale input or focus")
        uid += 1
        req = f"other_guard_{uid}_{name}"
        rt.submit(cal.ActionRequest(req, move, sprint, tactic, "animation_demonstration", **kw))
        movement = move
        log(name, action=[move, sprint, tactic], request=req)
        return req

    while clock() < deadline:
        source = sources[index]
        r = game.tick()
        me, en = r["slots"]
        inp, t = r["input"], r["read_ended"]
        need(not cal.win32api.GetAsyncKeyState(121) & 32768 and not (ROOT/"runs/PAUSE").exists()
             and not (ROOT/"runs/STOP").exists() and not (folder/"END").exists()
             and cal.win32gui.GetForegroundWindow() == hwnd, "stop or focus")
        need(not r["external_gap"] and not inp.get("fault_reason"), "gap or input fault")
        need(me["name"] == "ExampleHost" and en["name"] == "ExampleGuest"
             and all(a["valid"] and a["max_hp"] == 2612 and a["max_stamina"] == 155
                     and abs(a["position_y"]-cal.FLOOR) < .46 and max(map(abs, xy(a))) < cal.HALF
                     and a["hp"] > 1 and a["animation_internal_id"] != 60502 for a in (me, en)), "unsafe arena")
        actors = tuple((a["local_id"], a["hp"]) for a in (me, en))
        if identity is None:
            need(min(me["hp"], en["hp"]) >= 2000 and me["stamina_raw"] >= 150, "low initial resources")
            identity, stationary = actors, xy(en)
        need(actors == identity and me["locked"] and me["lock_target_observed"]
             and me["lock_target_handle"] == en["local_id"], "lost lock, identity or HP change")
        need(en["animation_internal_id"] in (IDLE,None) and math.dist(stationary, xy(en)) < .12, "partner moved")
        x, z = xy(me)
        u, v = xy(en)
        distance = math.hypot(x-u, z-v)
        need(distance > .15 and (state == "place" or distance > 5.1), "distance lost")
        need(t-tick_valid < .12, "observation gap")
        if not inp["enabled"]:
            need(uid == 0, "control disabled")
            continue
        rt.observe_guard_reset_source(r, control_available=True, consume_result=False)
        for rec in rt.drain_guard_reset_results(observed_at=t):
            need(rec.get("status") != "cancelled", f"reset cancelled {rec.get('reason')}")
            if rec.get("status") == "completed":
                need(state == "light" and rec["request_id"] == reset_id and rec["guard_observed"]
                     and rec["new_light"]["clock"]["animation_id"] == LIGHT, "unexpected receipt")
                completed = rec["new_light"]["sequence"]
        current = cal._clock(me, t)
        if current is None or en["animation_internal_id"] is None or clock()-t > .024:
            continue
        tick_valid = t
        aid, phase = current["animation_id"], current["elapsed_s"]
        base = current["sample_ended"]-phase
        held, pending = set(inp["held"]), inp.get("pending")
        aligned = ((u-x)*me["facing_x"]+(v-z)*me["facing_z"])/distance > .95
        if state == "place":
            need(t-since < 12., "placement timeout")
            key = position_key(x, z, u, v, cal.HALF)
            if movement != key:
                send("move", key, 0, 0)
            if not key:
                state, since = "ready", t
        elif state == "ready":
            need(t-since < 5., "idle timeout")
            if t-since < .4 or aid != IDLE or not aligned or held or pending or me["stamina_raw"] < 150:
                continue
            need(15.1 < distance < 16.5, "setup failed")
            if source == RUN_HEAVY:
                send("run", 1, 1, 0)
                state = "running"
            else:
                send("roll", 1, 0, 1)
                state = "rolling"
            since = t
        elif state in ("running", "rolling"):
            need(distance >= MIN_ATTACK and t-since < 1.15, "no safe attack opening")
            if state == "running":
                if aid != RUN or phase < .02 or t-since < .10 or not aligned or held != {"space", "w"} or pending:
                    continue
                send("source_input", 1, 0, 3)
            else:
                if aid != FORWARD_ROLL:
                    continue
                need(phase < .70, "missed roll attack")
                if .14 <= phase < .38 and "space" not in held and not pending:
                    send("roll_sprint", 1, 1, 0)
                    state = "roll_hold"
                    continue
                continue
            state, since = "source", t
        elif state == "roll_hold":
            need(aid == FORWARD_ROLL and phase < .70 and distance >= MIN_ATTACK and t-since < 1.15,
                 "unsafe roll attack")
            if phase >= .63 and aligned and held == {"space", "w"} and not pending:
                send("source_input", 1, 0, 2)
                state, since = "source", t
        elif state == "source":
            need(t-since < .36, "missing source animation")
            if aid != source:
                need(aid in (RUN, FORWARD_ROLL), "wrong attack")
                continue
            need(phase < .15, "late source")
            origin, state = base, "swing"
            log("attack", expected=source)
        elif state == "swing":
            need(aid == source and abs(base-origin) <= .05 and t-origin < 1.3, "source interrupted")
            block = cal.BLOCK_PHASES[source]
            need(phase <= block+.0001, "missed block")
            if not parked and not pending and .86<=phase<block-.10:
                need(held=={"space","w"} and distance>=MIN_RESET, "unsafe pre-hold")
                send("prehold",DIR,1,0)
                parked=True
                continue
            if phase < block-.044 or pending:
                continue
            need(distance >= MIN_RESET and parked and held==KEYS and me["stamina_raw"] > 30, "unsafe guard")
            direction, _ = opt._choose_direction(r, aid)
            need(direction == DIR, "KEYS direction mismatch")
            prefix = send("guard", DIR, 1, 10)
            opt.active = dict(guard_dispatched=True, guard_direction=DIR, guard_request_id=prefix,
                              source_animation_id=source, source_started_at=base, block_s=block,
                              actor_id=me["local_id"], light_request_id=None)
            state, since = "guard", t
        elif state == "guard":
            need(t-since < .18 and distance >= MIN_RESET, "no safe reset")
            if (me.get("animation_clock_companion") or {}).get("animation_id") not in (10019000, 10019001):
                continue
            proof = opt.light_source(r)
            if proof is None:
                continue
            need(held == KEYS | {"guard"} and proof["direction"] == DIR, "unexpected guard direction")
            reset_id = send("reset", DIR, 0, 2, guard_reset_light_source=proof)
            opt.active["light_request_id"] = reset_id
            completed, since, state = None, t, "light"
        elif state == "light":
            need(t-since < .32, "no new Light1")
            if completed is None:
                continue
            need(aid == LIGHT and phase < .18, "wrong target")
            log("ordinary_light", onset=completed)
            state, since = "recover", t
        elif state == "recover":
            need(t-since < 1.1, "guard release timeout")
            if t-since > .55 and held == KEYS and not pending:
                send("end", 0, 2, 0)
                state, since = "idle", t
        elif state == "idle":
            need(t-since < 2.8 and aid not in (27110, 27111, 27112, 27113), "abnormal recovery")
            if aid != IDLE or held or pending:
                continue
            opt.active = None
            if index+1 == len(sources):
                log("finished", total=len(sources))
                return
            index += 1
            state, since = "place", t
    raise RuntimeError("demonstration timeout")


def main():
    global DIR,KEYS
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir",type=int,choices=[7,6,3],default=7)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--only", choices=("heavy", "roll"))
    args = parser.parse_args()
    DIR=args.dir
    KEYS={7:{"s","d","space"},6:{"s","a","space"},3:{"s","space"}}[DIR]
    sources = SOURCES if not args.only else (SOURCES[int(args.only == "roll")],)
    need(args.only=="heavy" and DIR==7,"this test is only for heavy SD")
    if args.verify:
        print(json.dumps(verify(args.verify, sources), indent=2))
        return
    # The established helper is deliberately not imported by offline replay.
    sys.path.insert(0,str(HERE.parent/"guard_demo_2232"))
    import cal_guard as cal
    from runs.analysis.human_feedback2252 import trial52
    from unittest.mock import patch
    previous=trial52.previous
    trial52.verified_receipt()
    rel=trial52.h.read(trial52.h.D/"next_v2252_01/release.json")
    need(rel["host"] and rel["peer_verified"] and not rel["abort"] and not rel["errors"], "last release")
    hwnd = cal.find_game_window()
    need(hwnd, "game missing")
    with ExitStack() as stack:
        for name in (cal.c.MUTEX, cal.c.SESSION_MUTEX):
            mutex = cal.WindowsControlMutex(name)
            mutex.acquire()
            stack.callback(mutex.close)
        for key,value in (("MANUAL_FILE",previous.ack),("MANUAL_ID",previous.rid),("MANUAL_SHA",previous.fingerprint)):
            stack.enter_context(patch.object(cal.d.probe,key,value))
        prior = cal.d.probe.last_arm()
        need(prior.name == "human_restart_v2252_next_v2252_01", "unexpected prior")
        coordinator, ctl = cal.c.d.Coordinator(print), cal.c.d.legacy()
        cal.d.check_idle(coordinator, cal.c, ctl, prior)
        need(not any(cal.win32api.GetAsyncKeyState(k) & 32768 for k in
                     (87, 65, 83, 68, 1, 2, 32, 37, 39, 70, 81, 121)), "keys still down")
        need(not any((ROOT/"runs"/n).exists() for n in ("STOP", "PAUSE")), "stopped")
        if args.live and hwnd != cal.win32gui.GetForegroundWindow():
            from pvpbot.input.action_executor import focus_game_window
            focus_game_window(move_cursor=False)
        need(hwnd == cal.win32gui.GetForegroundWindow(), "game not focused")
        if args.check:
            print("idle precheck passed")
            return
        path = HERE/("prehold_guard_"+time.strftime("%Y%m%d_%H%M%S"))
        path.mkdir(exist_ok=False)
        cal.d.save(path/"plan.json", dict(sources=sources, direction=DIR, attack_min_m=MIN_ATTACK,
                                         reset_min_m=MIN_RESET, learning=False, scripted=True))
        print(path, flush=True)
        game = cal.LocalGame(ROOT, path/"learner", capture=False, control_period_s=.01,
                             max_gap_s=.075, full_tactics=True, resource_tactics=True)
        gc.collect()
        gc.disable()
        try:
            with (path/"play.jsonl").open("x", encoding="utf8", buffering=1) as out:
                play(game, path, hwnd, sources, cal, out)
        finally:
            try:
                game.stop("demo_end")
            finally:
                game.close()
                gc.enable()
            proof = game._inputs_disabled_proof("demo_end", event="verified_after_close")
            cal.d.save(path/"release.json", proof)
            need(proof["inputs_quiet"] and not proof["os_keys"], "input release failed")
            print("released", flush=True)
    report = verify(path, sources)
    cal.d.save(path/"assessment.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
