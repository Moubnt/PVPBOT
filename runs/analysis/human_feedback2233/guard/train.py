"""Explicitly fit a small conditional demonstration memory. No live actions.

Guard entry and all original actor weights stay separate. Evaluation measures
direction imitation and exposure only. Neither is a claim of combat benefit.
"""
from collections import Counter
import math
from statistics import mean

from prepare import HERE, ROOT, PINNED, digest, read, write
from pvpbot2.guard_direction_policy import GuardDirectionPolicy, MAX_CHANGE, FORWARD


def verified_data():
    report = read(HERE/"summary.json")
    assert report["recordings"] == {key: list(v) for key, v in PINNED.items()}
    for path in (HERE/"prepare.py", HERE/"audit.json", HERE/"records.json",
                 HERE/"host_contexts.json", ROOT/"pvpbot2"/"guard_direction_policy.py"):
        assert report["hashes"][path.name] == digest(path), path
    audit = read(HERE/"audit.json")
    demo = read(HERE/"records.json")
    host = read(HERE/"host_contexts.json")
    assert demo == [q["record"] for q in audit if q["reason"] == "accepted"]
    assert demo and len(demo) == report["accepted"]
    assert len(host) == sum(report["host_check_only"].values())
    # Only direction at the Block boundary is learned. Compare that movement
    # at equal internal times, not the player's variable-length reset delay.
    replay = read(HERE/"guard_replay.json")
    assert all(digest(HERE.parents[1]/"guard_demo_2232"/f) == expected
               for f, expected in replay["hashes"].items())
    by_guard = {(s["game"],s["seq_guard"]):s for s in replay["samples"] if s["human"]}
    assert len(by_guard) == len(demo)
    selected = []
    for r in audit:
        if r["reason"] != "accepted":
            continue
        p = by_guard[r["game"],r["guard"]]
        assert p["target"] == 27032000 and p["source"] == r["animation"]
        def aligned(bot):
            if bot["human"] or any(bot[k]!=p[k] for k in ("source","direction","target")):
                return False
            # Two-dimensional displacement within two centimeters for both
            # sampled ages. No reward, later attack location or forced timing.
            for key in ("guard_50","guard_67"):
                x,y = bot[key], p[key]
                if not (x["stable"] and y["stable"] and min(x["along_cm"],y["along_cm"])>0):
                    return False
                if math.hypot(x["forward_cm"]-y["forward_cm"],x["right_cm"]-y["right_cm"])>2.:
                    return False
            return True
        if any(aligned(bot) for bot in replay["samples"]):
            selected.append(r["record"])
    assert selected
    return selected, host


def fold(records, held_out):
    examples = [r for r in records if r["game"] not in held_out]
    assert not {e["game"] for e in examples}.intersection(held_out)
    return GuardDirectionPolicy.from_records(examples, seed=2233)


def check_distribution(policy, x):
    p = policy.distribution(x)
    assert len(p) == 9 and p[0] == 0 and all(0. <= v <= 1. for v in p)
    assert p[1] >= 1. - MAX_CHANGE and math.isclose(sum(p), 1.)
    return p


def evaluate(folds, records):
    def brier(p, y):
        return sum((v-(i == y))**2 for i, v in enumerate(p))

    details = []
    for r in records:
        g, d = r["game"], r["direction"]
        p = check_distribution(folds[g], r["x"])
        details.append(dict(game=g, sample=r["sample"], label=d, p=p,
                            brier=brier(p, d), baseline=brier(FORWARD, d)))
    active = [r for r in details if r["p"][1] < 1]
    matched = [r for r in active if r["p"][r["label"]] > 0]
    return dict(records=len(details), changed=len(active), matching_support=len(matched),
                matching_games=len(set(r["game"] for r in matched)),
                mean_label_probability=mean(r["p"][r["label"]] for r in details),
                mean_brier=mean(r["brier"] for r in details),
                baseline_brier=mean(r["baseline"] for r in details),
                # The comparison has no W examples if all observed labels
                # were lateral. Report that bias, do not call it a win rate.
                labels=Counter(r["label"] for r in details), rows=details)


def coverage(folds, host):
    ps = [(r, check_distribution(folds[r["game"]], r["x"])) for r in host]
    return dict(contexts=len(ps), non_forward_possible=sum(p[1] < 1 for _, p in ps),
                expected_non_forward_draws=sum(1.-p[1] for _, p in ps),
                possible_by_source=Counter(r["source"] for r, p in ps if p[1] < 1),
                probability_mass_by_direction=[sum(p[i] for _, p in ps) for i in range(9)])


def main():
    if not __debug__:
        raise RuntimeError("training requires enabled checks")
    records, host = verified_data()
    games = set(range(1, 25))
    leave_one_out = {g: fold(records, {g}) for g in games}
    by_version = {}
    for split in (set(range(1, 13)), set(range(13, 25))):
        other = fold(records, split)
        by_version.update({g: other for g in split})
    assert GuardDirectionPolicy().distribution(records[0]["x"]) == FORWARD
    final = GuardDirectionPolicy.from_records(records, seed=2233)
    checks = dict(leave_one_game=evaluate(leave_one_out, records),
                  physical_alignment_sha=digest(HERE/"guard_replay.json"),
                  cross_version=evaluate(by_version, records),
                  host_leave_one_game=coverage(leave_one_out, host),
                  host_full_replay=coverage({g: final for g in games}, host),
                  training_sha256=digest(HERE/"train.py"),
                  source_sha256=digest(HERE/"summary.json"))
    path = HERE/"guard.json"
    write(path, final.export())
    restored = GuardDirectionPolicy.load(path, seed=2233)
    assert restored.export() == final.export()
    for r in records+host:
        assert restored.distribution(r["x"]) == check_distribution(final, r["x"])
    checks["guard_sha256"] = digest(path)
    write(HERE/"validation.json", checks)
    for k, v in checks.items():
        print(k, {a: b for a, b in v.items() if a != "rows"} if isinstance(v, dict) else v)


if __name__ == "__main__":
    main()
