"""Conditional direction demonstrations, sampled only for an accepted Guard.

The original tactic, cadence, movement legality and execution remain the
caller's responsibility. No key history, human-only fields, successor state
or outcome are inference features. No file is opened at import or on choose.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from .guard_reset_execution import BLOCK_PHASES
from .melee_hurt_scope import SHARED_HURT_LIFECYCLE_IDS
from .tactic_confirmation import _clock, _finite


VERSION = "guard_direction_local_demonstrations_2233_v2"
FORWARD = (0., 1., 0., 0., 0., 0., 0., 0., 0.)
MAX_CHANGE = .20


def context(row, source_animation_id):
    """Read only the current Block submission sample in either local view."""
    if (not isinstance(row, dict) or row.get("external_gap") or row.get("missed_slots")
            or type(source_animation_id) is not int or source_animation_id not in BLOCK_PHASES
            or not _finite(row.get("read_ended"))):
        return None
    slots = row.get("slots")
    if not isinstance(slots, (tuple, list)) or len(slots) != 2:
        return None
    now = row["read_ended"]
    for slot in slots:
        if (not isinstance(slot, dict) or _clock(slot, now) is None
                or type(slot.get("local_id")) is not int or slot["local_id"] <= 0
                or not _finite(slot.get("sample_ended")) or now - slot["sample_ended"] > .025
                or slot.get("read_errors") or slot.get("death_animation") or slot.get("self_death_animation")
                or not _finite(slot.get("hp")) or slot["hp"] <= 0
                or not all(_finite(slot.get(k)) for k in ("position_x", "position_z", "facing_x", "facing_z"))):
            return None
    own, foe = slots
    block = BLOCK_PHASES[source_animation_id]
    if (own.get("locked") is not True or own.get("lock_target_observed") is not True
            or own.get("lock_target_handle") != foe["local_id"] or own["local_id"] == foe["local_id"]
            or own["animation_internal_id"] != source_animation_id
            or own.get("animation_speed") != 1. or own.get("animation_clock_companion") is not None
            or not block-.0501 <= own["animation_elapsed_seconds"] <= block+.0001):
        return None
    x = foe["position_x"] - own["position_x"]
    z = foe["position_z"] - own["position_z"]
    distance = math.hypot(x, z)
    if not math.isfinite(distance) or distance < 1e-4:
        return None
    headings = []
    for actor, sign in ((own, 1), (foe, -1)):
        a, b = actor["facing_x"], actor["facing_z"]
        if not .5 < math.hypot(a, b) < 1.5:
            return None
        headings.append(math.atan2(sign*(a*z-b*x), sign*(a*x+b*z)))
    return (source_animation_id, foe["animation_internal_id"], distance,
            foe["animation_elapsed_seconds"], *headings)


def _family(anim):
    if anim in SHARED_HURT_LIFECYCLE_IDS:
        return "hurt"
    if anim in (27110, 27111, 27112, 27113):
        return "roll"
    return anim


def _support(x, y):
    # Source and opponent family are categorical. The compact kernel is zero
    # outside the local examples, so a close-range example has no distant tail.
    if x[0] != y[0] or _family(x[1]) != _family(y[1]):
        return 0.
    radius = ((x[2]-y[2])/1.15)**2 + ((x[3]-y[3])/.32)**2
    radius += sum((math.remainder(a-b, math.tau)/1.25)**2 for a, b in zip(x[4:], y[4:]))
    return max(0., 1.-radius) * (1. if x[1] == y[1] else .65)


def _digest(rows):
    data = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _check_record(record):
    if not isinstance(record, dict) or set(record) != {"game", "sample", "direction", "x"}:
        raise ValueError("unexpected guard demonstration fields")
    x = record["x"]
    if (not isinstance(x, (tuple, list)) or len(x) != 6 or not all(_finite(k) for k in x)
            or type(x[0]) is not int or x[0] not in BLOCK_PHASES
            or type(x[1]) is not int or x[1] < 0 or not 0 < x[2] < 1e4 or not 0 <= x[3] < 1e4
            or any(abs(a) > math.pi for a in x[4:])
            or type(record["game"]) is not int or record["game"] not in range(1, 25)
            or type(record["sample"]) is not int or record["sample"] < 0
            or type(record["direction"]) is not int or record["direction"] not in range(1, 9)):
        raise ValueError("invalid guard demonstration")
    return record["game"], record["sample"], record["direction"], tuple(x)


class GuardDirectionPolicy:
    """Nonparametric conditional imitation with a conservative W prior.

    A single verified game covers a smaller neighborhood with less weight.
    Aggregate the closest support per game rather than each frame.
    Sampling uses a private RNG, independent of the existing policy.
    """

    def __init__(self, *, seed=None):
        self._rng = random.Random(seed)
        self._examples = ()

    @classmethod
    def from_records(cls, records, *, seed=None):
        obj = cls(seed=seed)
        examples = tuple(_check_record(r) for r in records)
        if len({(game, sample) for game, sample, _, _ in examples}) != len(examples):
            raise ValueError("duplicate guard demonstration")
        obj._examples = examples
        return obj

    def export(self):
        records = [dict(game=g, sample=s, direction=d, x=list(x)) for g, s, d, x in self._examples]
        return dict(version=VERSION, records=records, sha256=_digest(records))

    @classmethod
    def load(cls, path, *, seed=None):
        data = json.loads(Path(path).read_bytes())
        if (not isinstance(data, dict) or set(data) != {"version", "records", "sha256"}
                or data["version"] != VERSION or not isinstance(data["records"], list)
                or data["sha256"] != _digest(data["records"])):
            raise ValueError("invalid guard direction artifact")
        return cls.from_records(data["records"], seed=seed)

    def distribution(self, x):
        if not self._examples or x is None:
            return FORWARD
        per_game = defaultdict(dict)
        for game, _, direction, demo in self._examples:
            support = _support(x, demo)
            if support > 0.:
                votes = per_game[direction]
                votes[game] = max(votes.get(game, 0.), support)
        # A single replay-verified match supports the exact animation only,
        # within half the ordinary radius. Its maximum mass is 1/45. No
        # evidence means zero, regardless of how many other directions exist.
        scores = [0.] * 9
        for d, votes in per_game.items():
            if d == 1 or len(votes) >= 2:
                scores[d] = sum(votes.values())
            else:
                scores[d] = max(0., next(iter(votes.values())) - .75)
        total = sum(scores)
        if total == scores[1]:
            return FORWARD
        p = [MAX_CHANGE * s / (2. + total) for s in scores]
        p[1] = 1. - sum(p[2:])
        return tuple(p)

    def probabilities(self, row, source_animation_id):
        return self.distribution(context(row, source_animation_id))

    def choose(self, row, source_animation_id):
        p = self.probabilities(row, source_animation_id)
        if p[1] == 1.:
            return 1, p
        return self._rng.choices(range(9), weights=p, k=1)[0], p
