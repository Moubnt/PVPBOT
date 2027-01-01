"""Recompute the frozen-trial scorecard from anonymous per-duel data. Standard library only."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


OUTCOMES = ("win", "loss", "simultaneous_death")
MOVES = ("running_light", "jump_heavy", "rolling_attack")
KEY = ("version", "session", "game")
COUNTS = ("dealt", "taken", *(c for move in MOVES for c in (move, move + "_hit")),
          "punished", "benefit")
COLUMNS = (*KEY, "result", *COUNTS)

# Reference values for this snapshot. None of these totals feed into report().
SESSIONS = {2253: (6, 6, 3), 2254: (6, 3, 6), 2255: (3, 6)}
# W, L, double KO, damage dealt, damage taken, punished, benefit, incoming hits/attempts.
EXPECTED = {
    2253: (10, 4, 1, 47006, 40138, 12, 14, (8, 44), (28, 65), (41, 63)),
    2254: (12, 3, 0, 49293, 41269, 18, 21, (10, 26), (5, 17), (47, 76)),
    2255: (5, 3, 1, 29944, 27820, 6, 10, (10, 46), (6, 18), (30, 47)),
}


def load(path):
    """Reject unknown columns, duplicate games and impossible counts."""
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("Unexpected scorecard columns")
        for line, row in enumerate(reader, 2):
            if None in row or row["result"] not in OUTCOMES:
                raise ValueError(f"Invalid record on line {line}")
            game = {"result": row["result"]}
            for k in (*KEY, *COUNTS):
                v = row[k]
                if not v or not v.isascii() or not v.isdecimal():
                    raise ValueError(f"Invalid {k} on line {line}")
                game[k] = int(v)
            key = tuple(game[k] for k in KEY)
            if key in seen or min(key) < 1:
                raise ValueError(f"Duplicate or invalid game ID on line {line}")
            seen.add(key)
            for move in MOVES:
                if game[move + "_hit"] > game[move]:
                    raise ValueError(f"More hits than attempts for {move} on line {line}")
            yield game


def report(episodes):
    totals = Counter()
    for game in episodes:
        totals[game["result"]] += 1
        totals.update({k: game[k] for k in COUNTS})
    return {
        **{k: totals[k] for k in (*OUTCOMES, "dealt", "taken", "punished", "benefit")},
        "net": totals["dealt"] - totals["taken"],
        "incoming": {k: (totals[k + "_hit"], totals[k]) for k in MOVES},
    }


def verify(games):
    expected_ids = {
        (version, session, game)
        for version, sizes in SESSIONS.items()
        for session, size in enumerate(sizes, 1)
        for game in range(1, size + 1)
    }
    ids = {tuple(g[k] for k in KEY) for g in games}
    if ids != expected_ids or len(games) != len(expected_ids):
        raise ValueError("Trial IDs do not match this snapshot")
    for version, expected in EXPECTED.items():
        r = report(g for g in games if g["version"] == version)
        values = tuple(r[k] for k in (*OUTCOMES, "dealt", "taken", "punished", "benefit"))
        if values + tuple(r["incoming"][k] for k in MOVES) != expected:
            raise ValueError(f"V{version} does not match the documented scorecard")


def main():
    games = list(load(Path(__file__).with_name("duels.csv")))
    verify(games)
    print(f"{len(games)} completed duels. Outcomes and damage are from the model's side.")
    by_version = defaultdict(list)
    for game in games:
        by_version[game["version"]].append(game)
    for version, events in sorted(by_version.items()):
        r = report(events)
        print(f"V{version} | {len(events)} duels | W/L/double KO "
              f"{r['win']}/{r['loss']}/{r['simultaneous_death']} | net {r['net']:+d}")
        delta = [g["dealt"] - g["taken"] for g in events]
        print(f"  dealt {r['dealt']} | taken {r['taken']} | "
              f"mean net {mean(delta):+.1f} | median net {median(delta):+g}")
        print("  human hits / attempts", r["incoming"])
        print("  recovery punish taken / landed", r["punished"], r["benefit"])
        folding = [r["net"] - d for d in delta]
        print("  total net damage excluding any one duel", min(folding), max(folding))
        for session in sorted({g["session"] for g in events}):
            group = [g for g in events if g["session"] == session]
            sub = report(group)
            hits, attempts = sub["incoming"]["running_light"]
            print(f"  session {session} | {len(group)} duels | net {sub['net']:+d} | "
                  f"human running light hits / attempts {hits}/{attempts}")
    print("Descriptive results only. One opponent, repeated sessions, no population estimate.")


if __name__ == "__main__":
    main()
