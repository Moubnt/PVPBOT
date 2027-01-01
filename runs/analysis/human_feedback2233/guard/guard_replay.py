"""Compare real calibration and peer Guard resets. Read-only except report."""
from collections import Counter, defaultdict
import math
from statistics import median

from prepare import (HERE, DIRECTIONS, GUARD_LAYER_IDS, LIGHT, OPTION_GUARD_BODY_IDS,
                     body, digest, lines, read, verify, write)


CAL = HERE.parents[1]/"guard_demo_2232"
DEMOS = ("guardcal_110805", "show_wd_103449", "other_guard_20261230_111554", "other_guard_20261230_111717")
LABELS = {2: "A", 3: "S", 4: "D", 7: "SD", 8: "WD"}


def actor(r):
    return r["slots"][0]


def when(r):
    return actor(r)["sample_ended"]


def phase(r):
    return actor(r)["animation_elapsed_seconds"]


def measure(s, first, light, d, origin, human):
    key = "human_os_held" if human else "held"
    up = s[first]
    source = body(s[first-1])
    own, foe = up["slots"]
    start = when(up) - own["animation_clock_companion"]["elapsed_seconds"]
    entry = when(s[light]) - phase(s[light])
    assert body(s[light]) == LIGHT and 0 <= phase(s[light]) < .055 and start < entry
    assert body(s[first-1]) == source and 0 < light-first < 12
    expected = set(DIRECTIONS[d]) | {"guard", "space"}
    for n in range(first, light+1):
        r = s[n]
        assert set(r["input"][key])-{"light"} == expected
        if n != light:
            assert body(r) in OPTION_GUARD_BODY_IDS
            assert actor(r)["animation_clock_companion"]["animation_id"] in GUARD_LAYER_IDS
    # Continuous real sampling in the LOCAL clock only. Stop interpolation
    # at the earliest new body, interruption or gap.
    end = light
    while phase(s[end]) < .10001 and when(s[end])-entry < .17:
        if end+1 not in s or body(s[end+1]) != LIGHT:
            break
        end += 1
    ids = [o["local_id"] for o in up["slots"]]
    for n in range(first, end+1):
        r = s[n]
        assert not r["external_gap"] and not r["missed_slots"]
        assert all(o["valid"] and o["local_id"] == i for i, o in zip(ids, r["slots"]))
        assert actor(r)["locked"] and actor(r)["lock_target_handle"] == ids[1]
        assert 0 < when(r)-when(s[n-1]) <= .075
    # Both result axes use the original own -> opponent line and only
    # the own actor's horizontal displacement, never a distance delta.
    ux = foe["position_x"] - own["position_x"]
    uz = foe["position_z"] - own["position_z"]
    scale = 100/math.hypot(ux, uz)

    def offset(n):
        x = actor(s[n])["position_x"]-own["position_x"]
        z = actor(s[n])["position_z"]-own["position_z"]
        return ((x*ux+z*uz)*scale, (x*uz-z*ux)*scale)

    def estimate(t, by_light=False):
        fn = phase if by_light else lambda r: when(r)-start
        begin = light if by_light else first
        j = next(i for i in range(begin, end+1) if fn(s[i]) >= t-.0001)
        a, b = offset(j-1), offset(j)
        frac = 1. if abs(fn(s[j])-t) <= .0001 else (t-fn(s[j-1]))/(fn(s[j])-fn(s[j-1]))
        assert 0 <= frac <= 1.
        f, h = (x + frac*(y-x) for x,y in zip(a,b))
        keys = DIRECTIONS[d]
        p = (f*(("w" in keys)-("s" in keys)) + h*(("d" in keys)-("a" in keys)))/math.sqrt(len(keys))
        return dict(forward_cm=f, right_cm=h, along_cm=p,
                    bracket=[j-1, j], fraction=frac,
                    stable=all(set(s[n]["input"][key]) & set("wasd") == set(keys)
                               for n in range(first, j+1)))

    return dict(origin=origin, seq_guard=first, seq_light=light,
                direction=LABELS[d], source=source, target=body(s[light]), human=human,
                guard_to_light_ms=(entry-start)*1000,
                median_sample_ms=median((when(s[n])-when(s[n-1]))*1000 for n in range(first, end+1)),
                guard_50=estimate(.05), guard_67=estimate(2/30), guard_100=estimate(.1),
                first_light_sample=estimate(phase(s[light]), True), light_50=estimate(.05, True))


def machine(path):
    release = read(path/"release.json")
    assert release["inputs_disabled"] and release["inputs_quiet"] and not release["os_keys"]
    frames = {r["sequence"]: r for r in lines(path/"learner"/"samples.jsonl")}
    events = list(lines(path/"learner"/"input_events.jsonl"))
    done = [e for e in events if e.get("event") == "guard_reset_light_completed"]
    assert len(done) == sum(e.get("event") == "guard_reset_light_scheduled" for e in events)
    for e in done:
        proof = e["source"]
        first = proof["sequence"]
        light = e["new_light"]["sequence"]
        d = proof["direction"]
        presses = [ev for ev in events if ev.get("event") == "key_event" and ev["operation"] == "press"
                   and ev.get("request_id") in (proof["guard_request_id"], e["request_id"])]
        if path.name.startswith("other_guard_"):
            assert read(path/"assessment.json")["no_damage"]
            assert {k["key"] for k in presses[:-2]}==set(DIRECTIONS[d])-{"w"}
            presses = presses[-2:]
        assert [k["key"] for k in presses] == ["guard", "light"]
        assert set(presses[0]["held_after"]) == set(DIRECTIONS[d]) | {"guard", "space"}
        assert set(presses[1]["held_after"]) == set(presses[0]["held_after"]) | {"light"}
        assert e["status"] == "completed" and e["guard_receipt"]["direction"] == d
        assert e["new_light"]["clock"]["animation_id"] == LIGHT
        val = measure(frames, first, light, d, path.name, False)
        assert val["source"] == proof["source_animation_id"]
        val["physical_guard_to_click_ms"] = 1000*(presses[1]["monotonic"]-presses[0]["monotonic"])
        yield val


def peers():
    assert digest(HERE/"audit.json") == read(HERE/"summary.json")["hashes"]["audit.json"]
    accepted = [j for j in read(HERE/"audit.json") if j["reason"] == "accepted"]
    for v in ("2231b", "2232"):
        group = [r for r in accepted if r["version"] == v]
        keep = {n for r in group for n in range(r["guard"]-1, r["light"]+10)}
        frames = {r["sequence"]: r for r in lines(verify(v)/"samples.jsonl") if r["sequence"] in keep}
        for r in group:
            item = measure(frames, r["guard"], r["light"], r["observed_direction"], v, True)
            assert item["source"] == r["animation"]
            assert abs(item["first_light_sample"]["along_cm"] - r["shift"]["along"]*100) < 1e-6
            yield dict(item, game=r["game"])


def describe(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["source"], r["direction"], "human" if r["human"] else "machine")].append(r)
    for (source, direction, side), group in sorted(grouped.items()):
        ms = median(r["guard_to_light_ms"] for r in group)
        vals = {}
        for phase_key in ("first_light_sample", "light_50", "guard_50", "guard_67", "guard_100"):
            points = [r[phase_key]["along_cm"] for r in group]
            stable = [r[phase_key]["along_cm"] for r in group if r[phase_key]["stable"]]
            vals[phase_key] = dict(median_cm=median(points), min_cm=min(points), max_cm=max(points),
                                   stable_n=len(stable), stable_median_cm=median(stable) if stable else None)
        yield dict(source=source, direction=direction, side=side, n=len(group),
                   median_guard_to_light_ms=ms, **vals)


def main():
    if not __debug__:
        raise RuntimeError("verification requires asserts")
    bot = [e for folder in DEMOS for e in machine(CAL/folder)]
    human = list(peers())
    assert [e["direction"] for e in bot] == ["SD", "S", "D"]+["WD"]*12+["S","SD"]
    assert len(human) == 51 and len(bot) == 17
    summary = list(describe(bot+human))
    report = dict(controls=len(bot), demonstrations=len(human), by_entrance=summary, samples=bot+human,
                  hashes={f"{p}/{name}": digest(CAL/p/name) for p in DEMOS for name in
                          ("learner/samples.jsonl", "learner/input_events.jsonl", "release.json")})
    write(HERE/"guard_replay.json", report)
    for r in summary:
        print(r["source"], r["direction"], r["side"], r["n"], round(r["median_guard_to_light_ms"], 1),
              *(round(r[k]["median_cm"], 2) for k in ("guard_50", "guard_67", "guard_100", "light_50")),
              r["guard_67"]["stable_n"])
    for group in (bot, human):
        print("interval_ms", median(j["median_sample_ms"] for j in group))
        for key in ("guard_50", "guard_67", "guard_100", "light_50"):
            print(key, min(r[key]["along_cm"] for r in group),
                  Counter((r["direction"], r[key]["stable"]) for r in group))


if __name__ == "__main__":
    main()
