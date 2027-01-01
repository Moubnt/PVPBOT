"""Rebuild the direction-only evidence from both original peer journals.

No imports of the V2232 mapping, no policy fitting, no dispatch. The current
observation at the Block gate is the only model input. All later fields are
label checks and audit data only.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from pvpbot2.guard_direction_policy import context
from pvpbot2.guard_reset_execution import BLOCK_PHASES, GUARD_LAYER_IDS, OPTION_GUARD_BODY_IDS
from pvpbot2.input_runtime import DIRECTIONS
from pvpbot2.tactic_confirmation import _clock, _finite, _new_instance

FILES = ("samples.jsonl", "human_inputs.jsonl")
PINNED = {
    "2231b": ("66d3321347ecf64f2b566a134f096ae78c3f1f5679eb5ab2707c6bdd6bb7ff70",
              "7c672c884dbb314797393dc5cc36db6c49131f13fc6bbfc1326a048674896cd5"),
    "2232": ("35939cfcbdb408f64f093c76d04f2b6c729c396b90c93e65991f9e795d58b357",
             "5e00b5fc7ae6198f866f865f5c5d94103e1fe78820ce249fdb543173aaa53e37"),
}
KEYS = {32: "space", **{ord(c.upper()): c for c in "wasd"}}
MOUSE = {513: "light", 514: "light", 516: "guard", 517: "guard"}
LIGHT = 27032000


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True), encoding="utf8")


def verify(tag):
    path = ROOT/"runs"/"live"/f"human_restart_v{tag}_next_v{tag}_01"
    peer = path/"human_partner"
    info = read(peer/"human_capture_result.json")
    archive = read(peer/"export_manifest.json")
    collection = read(peer/"collection.json")
    rid = read(path/"configuration.json")["run_id"]
    assert collection["run_id"] == archive["run_id"] == rid
    assert archive["source_hashes_verified_before_during_after"] and archive["complete"]
    assert collection["raw_data_verified"] and not info["journal_error"]
    assert info["human_side"] == "partner" and not info["automated_combat_requests_allowed"]
    assert not info["PPO_updates"] and info["rounds"] == 12
    eps = list(lines(path/"episodes.jsonl"))
    assert len(eps) == 12
    for i, ep in enumerate(eps, 1):
        assert ep["terminal"] and not ep["truncated"] and ep["opponent_style"] == "human335_v1"
        assert ep["policy_version"] == int(tag[:4]) and ep["episode_id"] == f"{rid}:D_pvp:{i}"
    manifest = {r["path"]: r["sha256"] for r in archive["files"]}
    for name, expected in zip(FILES, PINNED[tag]):
        assert manifest[name] == expected == digest(peer/name), name
    return peer


class Keys:
    """State reconstructed from independent down/up edges, including long holds."""
    def __init__(self, events):
        self.states, self.clicks, self.times = [], [], []
        self.injected = []
        held = set()
        for e in events:
            msg, t = e["message"], e["at"]
            if e["injected"]:
                # Teardown releases may still carry the combat phase. Do
                # not cross one or treat it as a voluntary player choice.
                assert msg in (257, 514, 517)
                self.injected.append(t)
                held.clear()
                self.times.append(t)
                self.states.append(frozenset())
                continue
            k = KEYS.get(e.get("vk")) if e["kind"] == "keyboard" else MOUSE.get(msg)
            if k is None:
                continue
            if msg in (256, 513, 516):
                if k in held:  # physical auto-repeat is not another press
                    continue
                held.add(k)
                if k == "light":
                    self.clicks.append(t)
            elif msg in (257, 514, 517):
                held.discard(k)
            else:
                continue
            self.times.append(t)
            self.states.append(frozenset(held))
        assert self.times == sorted(self.times)

    def during(self, a, b):
        first = bisect_right(self.times, a) - 1
        return self.states[first:bisect_right(self.times, b)] if first >= 0 else []


def guarded(r):
    slot = r["slots"][0]
    return (slot["animation_internal_id"] in GUARD_LAYER_IDS or
            (slot.get("animation_clock_companion") or {}).get("animation_id") in GUARD_LAYER_IDS)


def body(r):
    return r["slots"][0]["animation_internal_id"]


def pairs(rr):
    starts = []
    last = None
    for i, row in enumerate(rr):
        clock = _clock(row["slots"][0], row["read_ended"])
        if clock is None:
            continue
        if clock["animation_id"] in BLOCK_PHASES and (last is None or _new_instance(last, clock)):
            starts.append(i)
        last = clock
    for i, j in zip(starts, starts[1:]):
        if body(rr[j]) != LIGHT or rr[j]["read_ended"] - rr[i]["read_ended"] > 1.95:
            continue
        if any(guarded(row) for row in rr[i:j]):
            yield rr[i:j+1]


def displacement(a, b, direction):
    own, enemy = a["slots"]
    x, z = own["position_x"], own["position_z"]
    u, v = enemy["position_x"]-x, enemy["position_z"]-z
    dist = math.hypot(u, v)
    if dist < 1e-4:
        return None
    dx, dz = b["slots"][0]["position_x"]-x, b["slots"][0]["position_z"]-z
    forward, right = (dx*u+dz*v)/dist, (dx*v-dz*u)/dist
    k = DIRECTIONS[direction]
    along = (forward*(("w" in k)-("s" in k)) + right*(("d" in k)-("a" in k)))/math.sqrt(len(k))
    return dict(forward=forward, right=right, along=along, distance=math.hypot(dx, dz))


def audit(chunk, keys, out):
    src, nxt = chunk[0], chunk[-1]
    aid = body(src)
    first = next(i for i, row in enumerate(chunk) if guarded(row))
    guard = chunk[first]
    out.update(source=src["sequence"], animation=aid, guard=guard["sequence"], light=nxt["sequence"])
    if any(src["read_ended"] <= t <= nxt["read_ended"] for t in keys.injected):
        return "injected_release"
    if first == 0:
        return "no_source"
    ids = [p["local_id"] for p in src["slots"]]
    for row in chunk:
        own, foe = row["slots"]
        t = row["read_ended"]
        if (row["external_gap"] or row.get("missed_slots") or [own["local_id"], foe["local_id"]] != ids
                or not own["locked"] or not own["lock_target_observed"] or own["lock_target_handle"] != ids[1]
                or own.get("animation_speed") != 1. or _clock(own, t) is None
                or not row["input"]["human_input_events_are_authoritative"]
                or any(not s["valid"] or s["hp"] <= 0 or s.get("read_errors")
                       or not 0 <= t-s["sample_ended"] <= .025
                       or not all(_finite(s[k]) for k in ("position_x", "position_z"))
                       for s in row["slots"])):
            return "unreliable_sample"
    if any(a["sequence"]+1 != b["sequence"] or not 0 < b["read_ended"]-a["read_ended"] <= .075
           for a, b in zip(chunk, chunk[1:])):
        return "sample_gap"
    if any(body(r) != aid for r in chunk[:first]):
        return "intervening_motion"
    if nxt["slots"][0]["animation_elapsed_seconds"] > .055:
        return "late_light_evidence"
    for r in chunk[first:-1]:
        c = r["slots"][0].get("animation_clock_companion") or {}
        if (body(r) not in OPTION_GUARD_BODY_IDS or c.get("animation_id") not in GUARD_LAYER_IDS
                or not _finite(c.get("elapsed_seconds")) or not _finite(c.get("duration_seconds"))
                or not 0 <= c["elapsed_seconds"] < c["duration_seconds"]):
            return "not_continuous_guard"
    valid = [(r, context(r, aid)) for r in chunk[:first] if
             BLOCK_PHASES[aid]-.0501 <= r["slots"][0]["animation_elapsed_seconds"] <= BLOCK_PHASES[aid]+.0001]
    if not valid or valid[0][1] is None:
        return "missing_prefix"
    prefix, x = valid[0]
    b, g, e = [r["read_ended"] for r in (prefix, guard, nxt)]
    slot = prefix["slots"][0]
    block = slot["sample_ended"]-slot["animation_elapsed_seconds"]+BLOCK_PHASES[aid]
    out.update(sample=prefix["sequence"], guard_to_light=e-g, prefix_to_guard=g-b)
    if not -.025 <= g-block <= .075 or not 0 < e-block <= .15:
        return "outside_fast_window"
    presses = [t for t in keys.clicks if b < t <= e]
    if len(presses) != 1:
        return "light_edge_ambiguous"
    click = presses[0]
    out.update(click_after_guard=click-g, click_to_light=e-click)
    observed = frozenset(guard["input"]["human_os_held"]) - {"light"}
    dirs = observed & set("wasd")
    d = next((i for i, k in enumerate(DIRECTIONS) if i and dirs == set(k)), None)
    if d is None or observed != dirs | {"guard", "space"}:
        return "missing_prefix_keys"
    out["observed_direction"] = d
    # Ignore only the left-button release. Verify independent sampled keys
    # and physical edges over the prefix, Guard, and new Light onset.
    if any(set(r["input"]["human_os_held"])-{"light"} != observed
           for r in chunk if r["sequence"] >= prefix["sequence"]):
        return "held_keys_changed"
    states = keys.during(b, e)
    if not states or any(s-{"light"} != observed for s in states):
        return "physical_edges_disagree"
    shift = displacement(guard, nxt, d)
    out["shift"] = shift
    if (shift is None or shift["along"] < .004 or shift["along"] < .5*shift["distance"]
            or shift["distance"] > 8*(e-g)+.04):
        return "movement_uncertain"
    out["record"] = dict(game=out["game"], sample=prefix["sequence"], x=list(x), direction=d)
    return "accepted"


def collect():
    result = []
    for vnum, tag in enumerate(PINNED):
        path = verify(tag)
        keys, groups = defaultdict(list), defaultdict(list)
        for evt in lines(path/"human_inputs.jsonl"):
            if evt["phase"] == "human_combat":
                keys[evt["round"]].append(evt)
        for row in lines(path/"samples.jsonl"):
            state = row["input"]
            if row["mode"] == "opponent" and state.get("human_capture_phase") == "human_combat":
                groups[state["human_round"]].append(row)
        assert sorted(groups) == sorted(keys) == list(range(1, 13))
        for i, group in groups.items():
            edges = Keys(keys[i])
            for chunk in pairs(group):
                out = dict(version=tag, round=i, game=i+12*vnum)
                out["reason"] = audit(chunk, edges, out)
                result.append(out)
    return result


def host_contexts():
    """Optional coverage check only. Use the exact local host Block timestamp."""
    result = []
    for vnum, tag in enumerate(PINNED):
        path = ROOT/"runs"/"live"/f"human_restart_v{tag}_next_v{tag}_01"
        rid = read(path/"configuration.json")["run_id"]
        events = {}
        with (path/"events.jsonl").open("rb") as f:
            for line in f:
                if b'"guard_reset_intent_dispatched"' not in line:
                    continue
                ev = json.loads(line)
                if ev["event"] != "guard_reset_intent_dispatched":
                    continue
                state, clock = ev["state"], ev["source_clock"]
                assert ev["actual_guard_gate"]["allowed"] and state["guard_dispatched"]
                assert state["source_animation_id"] == clock["animation_id"]
                req = state["guard_request_id"]
                assert req.startswith(rid+":D_pvp:") and clock["sample_ended"] not in events
                i = int(req.split(":")[2])
                assert 1 <= i <= 12
                events[clock["sample_ended"]] = (12*vnum+i, clock["animation_id"])
        for r in lines(path/"learner"/"samples.jsonl"):
            sample = r["slots"][0]["sample_ended"]
            if sample in events:
                game, aid = events.pop(sample)
                assert r["slots"][0]["animation_internal_id"] == aid
                result.append(dict(game=game, sample=r["sequence"], source=aid, x=context(r, aid)))
        assert not events
    return result


def main():
    if not __debug__:
        raise RuntimeError("verification requires asserts")
    events = collect()
    records = [q["record"] for q in events if "record" in q]
    host = host_contexts()
    assert len({(r["game"], r["sample"]) for r in records}) == len(records)
    write(HERE/"audit.json", events)
    write(HERE/"records.json", records)
    write(HERE/"host_contexts.json", host)
    report = dict(guards_considered=len(events), accepted=len(records), verified_games=24,
                  host_check_only=Counter(r["source"] for r in host),
                  games_with_examples=len({r["game"] for r in records}),
                  reasons=Counter(q["reason"] for q in events), by_source={
                      a: Counter(r["direction"] for r in records if r["x"][0] == a) for a in BLOCK_PHASES},
                  by_direction=Counter(r["direction"] for r in records),
                  by_version=Counter(q["version"] for q in events if "record" in q),
                  recordings=PINNED, hashes={p.name: digest(p) for p in (
                      HERE/"audit.json", HERE/"records.json", HERE/"host_contexts.json", Path(__file__),
                      ROOT/"pvpbot2"/"guard_direction_policy.py")})
    write(HERE/"summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
