"""Frozen, learned option for the measured post-roll Space release.

The training actor is unchanged. The option has an independent categorical
draw at most once per measured opportunity, recorded before the conditional
actor sample. It never fabricates the probability of an ordinary sprint-up.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import random
import time

from .roll_turn_sequence import RollTurnSequence, REAR_KEYS, WALK_IDS, RUN_ID
from .sprint_attack_gate import conditional_sprint_attack_blocked
from .tactic_confirmation import _clock

VERSION = "post_roll_learner_2233_v1"
VALIDATED = {3, 6}
BACK_ROLL = 27111


def entry_bucket(phase):
    # Recorded 0.4s phase can read 0.399998 after animation clock conversion.
    if .275 <= phase <= .35:
        return 0
    if .399 <= phase <= .47:
        return 1
    return None


def context(row):
    """Use only the current local view; opponent key or later HP is not a feature."""
    own, foe = row["slots"]
    t = row["read_ended"]
    a, b = _clock(own, t), _clock(foe, t)
    if not a or not b:
        return None
    d = math.hypot(own["position_x"] - foe["position_x"], own["position_z"] - foe["position_z"])
    if not 0 < d < 10000:
        return None
    return [a["animation_id"], a["elapsed_s"], b["animation_id"], b["elapsed_s"], d]


def similarity(x, y):
    if not x or x[0] != y[0] or x[2] != y[2]:
        return 0.
    radius = ((x[1]-y[1])/.115)**2 + ((x[3]-y[3])/.23)**2 + ((x[4]-y[4])/1.65)**2
    return max(0., 1.-radius)**2


def distribution(records, stage, x, allowed):
    # Kernel regression with a conservative prior on the unmodified policy.
    # Repeated frames from the same game must not multiply its weight.
    scores = {}
    for r in records:
        if r["stage"] != stage or r["action"] not in allowed:
            continue
        k = similarity(x, r["x"])
        if k > 0:
            key = (r["game"], r["action"])
            scores[key] = max(scores.get(key, 0.), k)
    total = 0.
    votes = {}
    for (_, action), mass in scores.items():
        votes[action] = votes.get(action, 0.) + mass
        total += mass
    prior = 4. if stage == "entry" else 2.
    return {a: v/(prior+total) for a, v in votes.items()}


class RollTurnOption:
    def __init__(self, records=(), *, seed=None):
        self.rng = random.Random(seed)
        self.records = tuple(records)
        seen = set()
        for r in records:
            x = r["x"]
            if (len(x) != 5 or not all(type(k) in (int,float) and math.isfinite(k) for k in x)
                    or type(x[0]) is not int or type(x[2]) is not int or x[1] < 0 or x[3] < 0 or x[4] <= 0
                    or type(r["game"]) is not int or not 1 <= r["game"] <= 24
                    or type(r["seq"]) is not int or type(r["action"]) is not int
                    or r["stage"] not in ("entry","choice")
                    or (r["stage"] == "entry" and (x[0] != BACK_ROLL or r["action"] not in VALIDATED))
                    or (r["stage"] == "choice" and (x[0] not in WALK_IDS or r["action"] not in (0,2)))
                    or (r["game"],r["seq"]) in seen):
                raise ValueError("invalid turn demonstration")
            seen.add((r["game"],r["seq"]))
        self.reset()

    @classmethod
    def load(cls, path, *, seed=None):
        data = json.loads(Path(path).read_bytes())
        if data.get("format") != VERSION or data.get("initial_mass") != 0 or not data["records"]:
            raise ValueError("wrong turn profile")
        return cls(data["records"], seed=seed)

    def reset(self):
        self.sequence = RollTurnSequence()
        self.source = self.cached = self.pending = self.roll = self.prev = None
        self.held_since = None
        self.tried = set()

    def _draw(self, backend, stage, x, allowed, mask):
        probs = distribution(self.records, stage, x, allowed)
        if not probs:
            return None
        u = self.rng.random()
        chosen = None
        c = 0.
        for act, p in sorted(probs.items()):
            c += p
            if u < c:
                chosen = act
                break
        backend.emit("post_roll_distribution", sample_id=self.source, stage=stage,
                     action=chosen, masses=probs, ordinary_mass=1.-sum(probs.values()),
                     draw=u, original_mask=mask.tolist(), trainable=False)
        return chosen

    def _pin(self, mask, d, sprint, tactic, *, release=False):
        used = (d, 9+sprint, 12+tactic)
        if not all(mask[j] for j in used):
            raise ValueError("option cannot open a closed action")
        m = mask.copy()
        m[:] = False
        for j in used:
            m[j] = True
        self.pending = (self.source, (d, sprint, tactic), release)
        return m

    def select(self, backend, mask):
        if not self.records:
            return mask
        source = backend.current.sample_id
        if source == self.source:
            if self.cached is None or not (self.cached[0] == mask).all():
                raise ValueError("inconsistent turn mask")
            return self.cached[1].copy()
        self.source, self.pending = source, None
        m = self._choose(backend, mask)
        self.cached = mask.copy(), m.copy()
        return m

    def _choose(self, backend, mask):
        manager = backend.full_tactic_manager
        row = manager.row
        opt = self.sequence
        if (not row or row.get("mode") != "combat" or row.get("external_gap") or row.get("missed_slots")
                or not manager.control_available or row["read_ended"] != backend.current.sampled_at
                or not row["input"].get("enabled") or getattr(backend, "_roll_input_commitment", None)
                or getattr(manager.guard_reset_option, "active", None) or not mask[9] or not mask[12]
                or manager.tracker.pending_tactic is not None or backend.tactic_confirmation.pending_tactic is not None):
            if opt.active:
                opt.abort("lost_control_or_commitment")
            self.prev = self.held_since = None
            return mask
        raw, foe = row["slots"]
        t, i = row["read_ended"], row["sequence"]
        rolling = raw.get("animation_internal_id") == BACK_ROLL
        now = time.perf_counter()
        if rolling and not opt.active:
            clock = _clock(raw, t)
            if clock is None:
                self.prev = self.held_since = None
                return mask
            phase = clock["elapsed_s"]
            stamp = clock["sample_ended"]-phase
            if self.roll is None or abs(stamp-self.roll) > .075:
                self.prev = self.held_since = None
                self.tried.clear()
                self.roll = stamp
            state = row["input"]
            held = "space" in state["held"]
            if (self.prev is None or i != self.prev[0]+1 or not 0 < t-self.prev[1] <= .075
                    or not held or state["pending"]):
                self.held_since = None
            elif self.prev[2] and self.held_since is None:
                self.held_since = t
            self.prev = (i, t, not held and not state["pending"])
        if mask[13]:
            if opt.active:
                opt.abort("roll_priority")
                backend.emit("post_roll_yield", sample_id=self.source, reason="roll_priority")
            return mask
        if opt.active:
            d = opt.direction
            if not mask[d]:
                opt.abort("direction_unavailable")
                return mask
            ready = raw["animation_internal_id"] in WALK_IDS
            result = opt.step(row, now=now, control_available=True, light_allowed=ready)
            if result.status == "aborted":
                backend.emit("post_roll_yield", sample_id=self.source, reason=result.reason)
                return mask
            if result.status == "choice":
                # Never hold movement hostage to the Light window. Both the
                # ordinary policy and the movement demonstration remain legal.
                allowed = {0}
                proof = manager.sprint_proof
                if (mask[14] and not proof["attackblocked"]
                        and not conditional_sprint_attack_blocked(proof, d, 0)):
                    allowed.add(2)
                a = self._draw(backend, "choice", context(row), allowed, mask)
                backend.emit("post_roll_walk_confirmed", sample_id=self.source, direction=d,
                             demonstrated_choice=a, light_allowed=2 in allowed)
                return self._pin(mask,d,0,a) if a is not None else mask
            release = result.action == (d,2,0)
            return self._pin(mask,d,0,0,release=release)

        if not rolling:
            self.prev = self.roll = self.held_since = None
            return mask
        if (state["pending"] or not raw.get("stamina_raw", 0)
                or raw["stamina_raw"] < 0 or not held and not mask[10]):
            return mask
        # One early and one late chance, at separately measured phases.
        bucket = entry_bucket(phase)
        if bucket is None or bucket in self.tried:
            return mask
        if held and (self.held_since is None or bucket == 1 or t-self.held_since > .22):
            return mask
        allowed = {d for d in VALIDATED if mask[d]}
        if not allowed:
            return mask
        self.tried.add(bucket)
        d = self._draw(backend, "entry", context(row), allowed, mask)
        if d is None:
            return mask
        result = opt.start(row,d,now=now,control_available=True,
                           can_press=bool(mask[10]),held_since=self.held_since)
        if result.status != "request":
            backend.emit("post_roll_yield", sample_id=self.source, reason=result.reason)
            return mask
        self.tried.update((0,1))
        backend.emit("post_roll_started", sample_id=self.source, direction=d, phase=phase,
                     reason=result.reason, held_since=self.held_since)
        return self._pin(mask,*result.action)

    def release_due(self, backend, sample, direction):
        pending, self.pending = self.pending, None
        if pending is None or not pending[2]:
            return False
        row = backend.full_tactic_manager.row
        d = self.sequence.direction
        runtime = backend.local.runtime.snapshot()
        if (pending != (sample.from_sample_id, tuple(sample.sampled_action), True)
                or sample.from_sample_id != self.source or self.sequence.phase != "braking"
                or direction != d or tuple(sample.sampled_action) != (d,0,0)
                or row["sequence"] != self.sequence._seq or row["slots"][0]["animation_internal_id"] != RUN_ID
                or not 0 <= time.perf_counter() - row["read_ended"] <= .075
                or not runtime.get("enabled") or runtime.get("pending") or runtime.get("fault_reason")
                or runtime.get("control_owner","policy") != "policy"
                or set(runtime["held"]) != REAR_KEYS[d] | {"space"}):
            self.sequence.abort("release_recheck_failed")
            backend.emit("post_roll_yield", sample_id=self.source, reason="release_recheck_failed")
            return False
        backend.emit("post_roll_release", sample_id=self.source, direction=d, trainable=False)
        return True

