"""Explicit local observation/history adapter, with no game or network effects.

Only selected observable fields enter the vector. Names, raw animation IDs,
run/scenario identifiers, scripts, random seeds and maintenance plans do not.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

from .frame_data import FrameData
from .timed_history import ACTUAL_TIME_HISTORY_V1, sampling_manifest, select_actual_history

KEYS = ("w", "a", "s", "d", "space", "mouse_left", "mouse_right", "shift", "e", "q")
TACTICS = ("none", "roll", "light", "heavy")
CANCEL_KINDS = ("Dodge", "RightAttack", "Block", "Move")


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def clip(value, scale=1.0) -> float:
    return max(-1.0, min(1.0, float(value) / scale)) if finite(value) else 0.0


@dataclass(frozen=True)
class HistoryConfig:
    short_seconds: float = 1.5
    short_period_s: float = 0.05
    long_seconds: float = 5.0
    long_period_s: float = 0.25
    max_gap_s: float = 0.15
    max_age_s: float = 0.1
    phase_restart_drop_s: float = 0.025
    attack_slots: int = 3
    iframe_slots: int = 2
    control_period_s: float = .05
    short_sampling_version: str | None = None

    def __post_init__(self):
        for name in ("short_seconds", "short_period_s", "long_seconds", "long_period_s", "max_gap_s", "max_age_s"):
            if not finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.attack_slots < 1 or self.iframe_slots < 1:
            raise ValueError("window slot counts must be positive")
        if not finite(self.control_period_s) or not 0 < self.control_period_s <= .05:
            raise ValueError("control_period_s must be finite in (0, .05]")
        if self.short_sampling_version not in (None, ACTUAL_TIME_HISTORY_V1):
            raise ValueError("unknown short history sampling version")
        if self.short_sampling_version is None and self.control_period_s != .05:
            raise ValueError("a changed control period requires explicit history sampling semantics")
        if self.short_sampling_version is not None and (self.short_seconds != 1.5 or self.short_period_s != .05):
            raise ValueError("actual-time v1 preserves the 31-slot / 1.5s short history")


@dataclass(frozen=True)
class CandidateBinding:
    animation_id: int
    verified: bool = False
    source_animation_ids: tuple[int, ...] = ()
    context_independent: bool = False
    evidence: str = ""


@dataclass(frozen=True)
class ControlObservation:
    held_keys: frozenset[str] = frozenset()
    held_keys_observed: bool = False
    pending: frozenset[str] = frozenset()
    pending_observed: bool = False
    control_available: bool = False
    maintenance_active: bool = False
    # These are already executed/observed choices, never future requests.
    last_tactic: str | None = None
    last_action_age_s: float | None = None


@dataclass
class RuntimeObservation:
    timestamp: float
    valid: bool
    external_interrupt: bool
    history_reset_reason: str | None
    short: list[list[float]]
    long: list[list[float]]
    candidates: list[list[float]]
    diagnostics: dict

    def policy_vector(self) -> list[float]:
        return [value for group in (self.short, self.long, self.candidates) for row in group for value in row]


class ObservationRuntime:
    """One instance per local learner stream; call reset at each new round.

    `now` and sample timestamps must use the same local monotonic clock. Two
    machines' monotonic clocks and coordinate origins are never subtracted.
    Histories contain actual samples with age and mask, never repeated fill.
    """

    def __init__(self, frames: FrameData, config: HistoryConfig | None = None):
        self.frames = frames
        self.config = config or HistoryConfig()
        self.short_count = int(round(self.config.short_seconds / self.config.short_period_s)) + 1
        self.long_count = int(round(self.config.long_seconds / self.config.long_period_s)) + 1
        self.reset("initial")
        self.semantic_names = self._semantic({}, phase=0)[0]
        self.short_names: tuple[str, ...] = ()
        self.long_names: tuple[str, ...] = ()

    def schema_manifest(self) -> dict:
        """Store this beside a model; different fingerprints require migration."""
        if not self.short_names:
            raise RuntimeError("build one real observation before requesting the schema")
        config = asdict(self.config)
        if self.config.short_sampling_version is None:
            # Preserve old checkpoint manifests byte-for-byte by default.
            config.pop("control_period_s")
            config.pop("short_sampling_version")
        value = {"schema": "pvpbot2_observation_v2_internal_clock", "config": config,
                 "frame_catalog_sha256": self.frames.manifest["catalog"]["sha256"],
                 "short_shape": [self.short_count, len(self.short_names) + 2],
                 "long_shape": [self.long_count, len(self.long_names) + 2],
                 "candidate_shape": [3, len(self.semantic_names) + 1],
                 "short_names": ("sample_present", "age_fraction", *self.short_names),
                 "long_names": ("sample_present", "age_fraction", *self.long_names),
                 "candidate_names": ("mapping_valid", *self.semantic_names),
                 "candidate_order": TACTICS[1:]}
        if self.config.short_sampling_version is not None:
            value["history_sampling"] = sampling_manifest(control_period_s=self.config.control_period_s,
                period_s=self.config.short_period_s, horizon_s=self.config.short_seconds)
        value["sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return value

    def reset(self, reason="new_round"):
        self._short = deque(maxlen=None if self.config.short_sampling_version else self.short_count)
        self._long = deque(maxlen=self.long_count)
        self._last_time = None
        self._last_positions = None
        self._last_raw_stamps = None
        self._animation = {}
        self._reset_reason = reason

    def _semantic(self, desc: dict, *, phase: float | None):
        values = {}
        add = lambda name, value: values.__setitem__(name, float(value))
        add("animation_known", bool(desc.get("animation_known")))
        add("phase_known", bool(desc.get("phase_known")))
        add("phase_s_over_3", clip(phase, 3))
        for key in ("attacks_known", "iframes_known", "cancels_known", "action_poise_known"):
            add(key, bool(desc.get(key)))
        for kind, key, count in (("attack", "attack_windows", self.config.attack_slots),
                                  ("iframe", "iframes", self.config.iframe_slots),
                                  ("bullet_spawn", "bullet_spawn_windows", 2)):
            windows = sorted(desc.get(key, []), key=lambda w: (w["start_tae"], w["end_tae"]))
            add(kind + "_overflow", len(windows) > count)
            add(kind + "_count_over_32", clip(len(windows), 32))
            final_end = max((w["time_to_end"] for w in windows if finite(w.get("time_to_end"))), default=None)
            add(kind + "_final_end_over_10", clip(final_end, 10))
            for i in range(count):
                window = windows[i] if i < len(windows) else None
                add(f"{kind}{i}_present", window is not None)
                add(f"{kind}{i}_start_over_3", clip(window.get("time_to_start"), 3) if window else 0)
                add(f"{kind}{i}_end_over_3", clip(window.get("time_to_end"), 3) if window else 0)
                add(f"{kind}{i}_active", bool(window and window.get("active_now")))
                if kind == "iframe":
                    add(f"{kind}{i}_optional", bool(window and window.get("optional")))
        for kind in CANCEL_KINDS:
            for load in ("regular", "light_equip_load"):
                rows = [(row.get(load) or row.get("regular")) for row in desc.get("cancels", [])
                        if row["kind"] == kind and (row.get(load) or row.get("regular"))]
                current = [row for row in rows if row.get("active_now")]
                future = [row for row in rows if finite(row.get("time_to_start")) and row["time_to_start"] >= 0]
                next_row = current[0] if current else min(future, key=lambda row: row["time_to_start"], default=None)
                add(kind + "_" + load + "_known", bool(rows))
                add(kind + "_" + load + "_open", bool(current))
                add(kind + "_" + load + "_time_over_3", clip(next_row.get("time_to_start"), 3) if next_row else 0)
        add("bullet_previous_spawn_observed", bool(desc.get("bullet_spawn_history")))
        for mode in ("hyperarmour", "superarmour"):
            add(mode + "_active", any(row["mode"] == mode and row.get("active_now") for row in desc.get("action_poise", [])))
        return tuple(values), list(values.values())

    def _actor(self, raw: dict, slot: int, now: float):
        features = {}
        raw_valid = raw.get("valid") is True
        stamp = raw.get("sample_ended")
        age = now - stamp if finite(stamp) else None
        fresh = age is not None and -0.005 <= age <= self.config.max_age_s
        reliable = raw_valid and fresh
        features["valid"] = float(reliable)
        features["age_over_1"] = clip(age)
        hp, max_hp = raw.get("hp"), raw.get("max_hp")
        hp_valid = reliable and finite(hp) and finite(max_hp) and max_hp > 0 and 0 <= hp <= max_hp
        features["hp_valid"] = float(hp_valid)
        features["hp_fraction"] = hp / max_hp if hp_valid else 0.0
        features["max_hp_over_5000"] = clip(max_hp, 5000) if hp_valid else 0.0
        stamina, maximum = raw.get("stamina_raw"), raw.get("max_stamina")
        stamina_valid = reliable and finite(stamina) and finite(maximum) and maximum > 0 and 0 <= stamina <= maximum
        features["stamina_raw_valid"] = float(stamina_valid)
        features["stamina_raw_fraction"] = stamina / maximum if stamina_valid else 0.0
        features["max_stamina_over_250"] = clip(maximum, 250) if stamina_valid else 0.0
        # A plausible wrapped remote value does not establish physical stamina.
        features["stamina_debt_ambiguity"] = float(slot != 0)
        features["lock_observed"] = float(raw.get("lock_target_observed") is True)
        features["locked"] = float(raw.get("locked") is True and raw.get("lock_target_observed") is True)
        for prefix in ("fire_spear_buff", "roll_iframe_effect", "endure_effect"):
            observed = reliable and raw.get(prefix + "_observed") is True
            features[prefix + "_known"] = float(observed)
            remaining = raw.get(prefix + "_remaining")
            features[prefix + "_remaining_over_60"] = clip(remaining, 60) if observed else 0.0
            if prefix != "fire_spear_buff":
                features[prefix + "_present"] = float(observed and raw.get(prefix + "_present") is True)
        identifier = raw.get("animation_internal_id")
        elapsed, duration = raw.get("animation_elapsed_seconds"), raw.get("animation_duration_seconds")
        id_valid = isinstance(identifier, int) and not isinstance(identifier, bool) and 0 <= identifier < 10**9
        matched = id_valid and identifier in (raw.get("animation_a"), raw.get("animation_b"))
        clock_known = (reliable and raw.get("animation_clock_observed") is True and id_valid
                       and finite(elapsed) and elapsed >= 0)
        # This phase belongs to the already observed internal TimeAct stream.
        # Public A/B can follow its onset by >100ms; keep their agreement as an
        # independent feature rather than discarding a verified internal clock.
        phase_valid = clock_known and finite(duration) and duration > elapsed
        previous = self._animation.get(slot)
        restarted = bool(clock_known and previous and identifier == previous[0]
                         and elapsed + self.config.phase_restart_drop_s < previous[1])
        changed = bool(clock_known and (previous is None or identifier != previous[0] or restarted))
        if clock_known:
            self._animation[slot] = (identifier, elapsed)
        else:
            self._animation.pop(slot, None)
        phase = elapsed if phase_valid else None
        description = self.frames.describe(identifier if id_valid else -1, phase)
        names, semantic = self._semantic(description, phase=phase)
        features.update(zip(("frame_" + name for name in names), semantic))
        features["animation_changed"] = float(changed)
        features["same_id_restarted"] = float(restarted)
        features["public_clock_match"] = float(matched)
        features["animation_speed_known"] = float(reliable and finite(raw.get("animation_speed")))
        features["animation_speed_over_3"] = clip(raw.get("animation_speed"), 3) if reliable else 0.0
        return features, {"raw_animation_id": identifier, "phase_valid": bool(phase_valid),
                          "raw_stamina": stamina, "legacy_corrected_stamina_not_used": raw.get("stamina"),
                          "stamina_raw_range_valid": bool(stamina_valid), "stamina_debt_state_known": slot == 0,
                          "frame_data": description}, bool(hp_valid)

    def _geometry(self, raws: list[dict], now: float, valid: bool):
        result = dict.fromkeys(("position_valid", "distance_over_20", "forward_over_20", "right_over_20", "height_over_5",
                               "facing_valid", "self_toward_enemy", "enemy_toward_self", "velocity_valid",
                               "relative_forward_speed_over_15", "relative_right_speed_over_15", "self_speed_over_15"), 0.0)
        positions = [tuple(raw.get("position_" + key) for key in ("x", "y", "z")) for raw in raws]
        position_valid = valid and all(finite(v) for p in positions for v in p)
        if not position_valid:
            self._last_positions = None
            return result
        dx, dy, dz = (positions[1][i] - positions[0][i] for i in range(3))
        distance = math.hypot(dx, dz)
        result.update(position_valid=1.0, distance_over_20=clip(distance, 20), height_over_5=clip(dy, 5))
        faces = [tuple(raw.get("facing_" + key) for key in ("x", "z")) for raw in raws]
        face_valid = all(finite(v) for p in faces for v in p) and all(math.hypot(*p) > 0.1 for p in faces)
        if face_valid:
            faces = [(x / math.hypot(x, z), z / math.hypot(x, z)) for x, z in faces]
            fx, fz = faces[0]
            result.update(facing_valid=1.0, forward_over_20=clip(dx * fx + dz * fz, 20),
                          right_over_20=clip(-dx * fz + dz * fx, 20),
                          self_toward_enemy=(dx * fx + dz * fz) / distance if distance else 0.0,
                          enemy_toward_self=(-dx * faces[1][0] - dz * faces[1][1]) / distance if distance else 0.0)
            if self._last_positions is not None:
                last_time, last = self._last_positions
                dt = now - last_time
                if 0 < dt <= self.config.max_gap_s:
                    sx, sz = (positions[0][i] - last[0][i] for i in (0, 2))
                    ex, ez = (positions[1][i] - last[1][i] for i in (0, 2))
                    vx, vz = (ex - sx) / dt, (ez - sz) / dt
                    result.update(velocity_valid=1.0, relative_forward_speed_over_15=clip(vx * fx + vz * fz, 15),
                                  relative_right_speed_over_15=clip(-vx * fz + vz * fx, 15),
                                  self_speed_over_15=clip(math.hypot(sx, sz) / dt, 15))
        self._last_positions = (now, positions)
        return result

    @staticmethod
    def _raws(snapshots):
        if isinstance(snapshots, Mapping):
            snapshots = [snapshots.get(0, {}), snapshots.get(1, {})]
        if len(snapshots) != 2:
            raise ValueError("supply exactly local self slot 0 and opponent slot 1")
        return [item.to_dict() if hasattr(item, "to_dict") else dict(item) for item in snapshots]

    def _history(self, queue, now, count, width, horizon):
        rows = [[1.0, clip(now - stamp, horizon), *values] for stamp, values in queue if now - stamp <= horizon + 1e-6]
        return [[0.0] * (width + 2) for _ in range(count - len(rows))] + rows

    def _short_history(self, now, width):
        if self.config.short_sampling_version is None:
            return self._history(self._short, now, self.short_count, width, self.config.short_seconds)
        offsets = [i for i, name in enumerate(self.short_names)
                   if name.endswith(("animation_changed", "same_id_restarted"))]
        rows = select_actual_history(self._short, now=now, count=self.short_count,
            period_s=self.config.short_period_s, horizon_s=self.config.short_seconds, event_offsets=offsets)
        return [[0.] * (width + 2) if row is None else
                [1., clip(now-row[0], self.config.short_seconds), *row[1]] for row in rows]

    def build(self, snapshots, *, now: float, control: ControlObservation | None = None,
              candidates: Mapping[str, CandidateBinding | Sequence[CandidateBinding]] | None = None) -> RuntimeObservation:
        if not finite(now):
            raise ValueError("now must be a finite local monotonic timestamp")
        if self._last_time is not None and now <= self._last_time:
            raise ValueError("non-increasing sample time; never duplicate an old frame")
        if self._last_time is not None and now - self._last_time > self.config.max_gap_s:
            self.reset("observation_gap")
        raws = self._raws(snapshots)
        stamps = tuple(raw.get("sample_ended") for raw in raws)
        repeated = bool(self.config.short_sampling_version and self._last_raw_stamps is not None
            and all(finite(stamp) for stamp in stamps)
            and any(stamp <= old for stamp, old in zip(stamps, self._last_raw_stamps)))
        control_observed = control is not None
        control = control or ControlObservation()
        actor_features, diagnostics, valid = [], [], []
        for slot, raw in enumerate(raws):
            features, diag, reliable = self._actor(raw, slot, now)
            actor_features.append(features)
            diagnostics.append(diag)
            valid.append(reliable)
        joint_valid = all(valid) and not repeated
        if not joint_valid:
            self.reset("repeated_raw_sample" if repeated else "invalid_observation")
        geometry = self._geometry(raws, now, joint_valid)
        combined = {f"{role}_{name}": value for role, row in zip(("self", "enemy"), actor_features) for name, value in row.items()}
        combined.update(geometry)
        combined.update(control_state_observed=float(control_observed),
                        control_available=float(control.control_available), maintenance_active=float(control.maintenance_active),
                        held_keys_observed=float(control.held_keys_observed), pending_observed=float(control.pending_observed))
        combined.update({"held_" + key: float(control.held_keys_observed and key in control.held_keys) for key in KEYS})
        combined.update({"pending_" + key: float(control.pending_observed and key in control.pending) for key in TACTICS[1:]})
        combined.update({"last_tactic_" + key: float(control.last_tactic == key) for key in TACTICS})
        combined["last_action_age_known"] = float(finite(control.last_action_age_s))
        combined["last_action_age_over_3"] = clip(control.last_action_age_s, 3)
        long = {name: value for name, value in combined.items() if name in geometry or any(
                name.endswith(suffix) for suffix in ("hp_valid", "hp_fraction", "stamina_raw_valid", "stamina_raw_fraction", "stamina_debt_ambiguity"))}
        self.short_names, self.long_names = tuple(combined), tuple(long)
        if joint_valid:
            self._short.append((now, list(combined.values())))
            self._last_raw_stamps = stamps
            if self.config.short_sampling_version:
                while self._short and now-self._short[0][0] > self.config.short_seconds + 1e-6:
                    self._short.popleft()
            if not self._long or now - self._long[-1][0] >= self.config.long_period_s - 1e-6:
                self._long.append((now, list(long.values())))
        candidate_rows, candidate_diagnostics = [], {}
        source_id = raws[0].get("animation_internal_id")
        for name in TACTICS[1:]:
            options = (candidates or {}).get(name, ())
            options = [options] if isinstance(options, CandidateBinding) else options
            binding = next((row for row in options if row.verified and row.evidence and joint_valid
                            and (row.context_independent or source_id in row.source_animation_ids)), None)
            desc = self.frames.describe(binding.animation_id, 0) if binding else {}
            candidate_rows.append([float(binding is not None), *self._semantic(desc, phase=0 if binding else None)[1]])
            candidate_diagnostics[name] = {"mapping_valid": binding is not None, "binding": binding, "frame_data": desc}
        reset_reason = self._reset_reason
        self._reset_reason = None
        self._last_time = now
        return RuntimeObservation(now, joint_valid, not joint_valid or reset_reason == "observation_gap", reset_reason,
            self._short_history(now, len(combined)),
            self._history(self._long, now, self.long_count, len(long), self.config.long_seconds), candidate_rows,
            {"actors": diagnostics, "candidates": candidate_diagnostics, "local_read_only": True,
             "short_feature_names": ("sample_present", "age_fraction", *self.short_names),
             "long_feature_names": ("sample_present", "age_fraction", *self.long_names),
             "candidate_feature_names": ("mapping_valid", *self.semantic_names)})
