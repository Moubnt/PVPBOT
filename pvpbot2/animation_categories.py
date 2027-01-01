"""Frozen animation identities and an append-only actual-observation history.

The float32 tail is transport: category indices must only enter an embedding
lookup. No ID magnitude, inferred animation, or opponent schedule is a feature.
Importing this module performs no file, game, input, or network operation.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral

import gymnasium as gym
import numpy as np

from .observation_runtime import HistoryConfig, finite
from .timed_history import sampling_manifest, select_actual_history

SCHEMA = "pvpbot2_observation_v6_animation_categories"
PREFIX_DIMENSION = 7930
HISTORY_COUNT = 31
HISTORY_SECONDS = 1.5
PERIOD_SECONDS = .05
PAD_TOKEN, UNKNOWN_TOKEN, INVALID_TOKEN = 0, 1, 2
CHANNELS = ("animation_a", "animation_b", "animation_internal_id")
ROLES = ("self", "enemy")
CANDIDATE_ORDER = ("roll", "light", "heavy")
ROW_NAMES = ("sample_present", "age_fraction", *(
    name for role in ROLES for channel in CHANNELS
    for name in (f"{role}_{channel}_token", f"{role}_{channel}_valid")),
    "self_internal_restarted", "enemy_internal_restarted")
APPENDED_NAMES = tuple(f"animation_history_{row:02d}_{name}"
                       for row in range(HISTORY_COUNT) for name in ROW_NAMES) + tuple(
    name for candidate in CANDIDATE_ORDER
    for name in (f"animation_candidate_{candidate}_token", f"animation_candidate_{candidate}_valid")) + (
    "self_running_attack_direction_guard",)
TAIL_DIMENSION = len(APPENDED_NAMES)
TOKEN_OFFSETS = tuple(i for i, name in enumerate(APPENDED_NAMES) if name.endswith("_token"))
NUMERIC_OFFSETS = tuple(i for i in range(TAIL_DIMENSION) if i not in TOKEN_OFFSETS)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _valid_id(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value < 10**9


@dataclass(frozen=True)
class AnimationVocabulary:
    """Exact dictionary, fixed for the entire checkpoint lineage; no hashing.

    ``observed_ids`` supplied to ``from_frames`` must be collected from reliable
    local raw observations. Their source is saved as caller-owned provenance.
    A newly seen identity maps to UNKNOWN until an explicit model migration.
    """
    identities: tuple[int, ...]
    source: dict

    def __post_init__(self):
        if (not self.identities or any(not _valid_id(i) for i in self.identities)
                or tuple(sorted(set(self.identities))) != self.identities):
            raise ValueError("animation vocabulary must contain sorted unique valid identities")
        if len(self.identities) + 3 >= 2**24:
            raise ValueError("category indices must be exactly representable by float32 transport")
        object.__setattr__(self, "_lookup", {int(identity): token + 3
                                          for token, identity in enumerate(self.identities)})

    @classmethod
    def from_frames(cls, frames, observed_ids=(), *, observed_source=None):
        if frames.version != "1.17":
            raise ValueError("categorical baseline requires the verified local 1.17 catalog")
        observed = tuple(observed_ids)
        if any(not _valid_id(identity) for identity in observed):
            raise ValueError("observed animation identities must be valid integers")
        table = {int(entry.identity.model_id) for entry in frames.catalog.entries.values()}
        return cls(tuple(sorted(table | set(map(int, observed)))), {
            "frame_version": frames.version,
            "frame_catalog_sha256": frames.manifest["catalog"]["sha256"],
            "table_identity_count": len(table),
            "additional_observed_ids": sorted(set(map(int, observed)) - table),
            "observed_source": deepcopy(observed_source),
        })

    @classmethod
    def from_manifest(cls, manifest):
        if not isinstance(manifest, dict):
            raise ValueError("categorical vocabulary manifest required")
        result = cls(tuple(manifest.get("identities", ())), deepcopy(manifest.get("source", {})))
        if result.manifest() != manifest:
            raise ValueError("animation vocabulary manifest or fingerprint mismatch")
        return result

    @property
    def size(self):
        return len(self.identities) + 3

    def token(self, identity, *, valid=True):
        if not valid or not _valid_id(identity):
            return INVALID_TOKEN
        return self._lookup.get(int(identity), UNKNOWN_TOKEN)

    def manifest(self):
        value = {"schema": "exact_animation_vocabulary_v1", "identities": list(self.identities),
                 "reserved": {"padding": PAD_TOKEN, "unknown": UNKNOWN_TOKEN, "invalid": INVALID_TOKEN},
                 "size": self.size, "source": deepcopy(self.source)}
        return {**value, "sha256": _hash(value)}


def make_animation_category_schema(prefix_schema, vocabulary):
    # Delayed import avoids a torch/SB3 dependency in the live raw encoder.
    from .defense_semantic_policy import _schema_layout
    _, dimension, _ = _schema_layout(prefix_schema)
    if dimension != PREFIX_DIMENSION:
        raise ValueError("animation categories require the unchanged 7930 observation prefix")
    value = {"schema": SCHEMA, "prefix_schema": deepcopy(prefix_schema),
             "prefix_dimension": dimension, "flat_shape": [dimension + TAIL_DIMENSION],
             "appended_names": list(APPENDED_NAMES), "vocabulary": vocabulary.manifest(),
             "history_shape": [HISTORY_COUNT, len(ROW_NAMES)], "history_names": list(ROW_NAMES),
             "history_seconds": HISTORY_SECONDS, "target_period_s": PERIOD_SECONDS,
             "history_order": "oldest_to_newest_actual_samples_left_zero_padded",
             "candidate_order": list(CANDIDATE_ORDER),
             "token_offsets": list(TOKEN_OFFSETS), "numeric_offsets": list(NUMERIC_OFFSETS),
             "transport": "float32_exact_indices_embedding_lookup_only",
             "freshness": {"max_age_s": .1, "max_gap_s": .15,
                           "internal_restart_drop_s": .025,
                           "distinct_raw_sample_timestamps_required": True}}
    source = prefix_schema
    while isinstance(source.get("prefix_schema"), dict):
        source = source["prefix_schema"]
    if source.get("history_sampling") is not None:
        config = HistoryConfig(**source["config"])
        expected = sampling_manifest(control_period_s=config.control_period_s,
            period_s=config.short_period_s, horizon_s=config.short_seconds)
        if (source["history_sampling"] != expected or config.short_period_s != PERIOD_SECONDS
                or config.short_seconds != HISTORY_SECONDS):
            raise ValueError("categorical and structured history time sampling must match")
        value["control_period_s"] = config.control_period_s
        value["history_sampling"] = expected
        value["history_order"] = "oldest_to_newest_actual_time_bins_missing_zero_current_pinned"
        value["freshness"].update(max_age_s=config.max_age_s, max_gap_s=config.max_gap_s,
                                  internal_restart_drop_s=config.phase_restart_drop_s)
    return {**value, "sha256": _hash(value)}


def validate_animation_category_schema(schema):
    if not isinstance(schema, dict) or schema.get("schema") != SCHEMA:
        raise ValueError("animation category append schema required")
    vocabulary = AnimationVocabulary.from_manifest(schema.get("vocabulary"))
    if make_animation_category_schema(schema.get("prefix_schema"), vocabulary) != schema:
        raise ValueError("animation category schema or fingerprint mismatch")
    return vocabulary


def make_animation_category_normalization(old, vocabulary):
    if old.get("kind") != "fixed_observable_scaling" or old.get("action_dimensions") != [9, 3, 4]:
        raise ValueError("fixed observable normalization and [9,3,4] actions required")
    return {**deepcopy(old), "schema": make_animation_category_schema(old["schema"], vocabulary)}


def animation_category_observation_space(prefix_box, schema):
    vocabulary = validate_animation_category_schema(schema)
    if (not isinstance(prefix_box, gym.spaces.Box) or prefix_box.shape != (PREFIX_DIMENSION,)
            or prefix_box.dtype != np.float32):
        raise ValueError("requires the original float32 7930 Box")
    low, high = np.zeros(TAIL_DIMENSION, np.float32), np.ones(TAIL_DIMENSION, np.float32)
    high[list(TOKEN_OFFSETS)] = vocabulary.size - 1
    return gym.spaces.Box(np.concatenate((prefix_box.low, low)),
                          np.concatenate((prefix_box.high, high)), dtype=np.float32)


def reliable_animation_channels(raw, *, now, max_age_s=.1):
    """Independent A/B evidence; a failed A must never certify a zero-filled B."""
    stamp = raw.get("sample_ended")
    fresh = (raw.get("valid") is True and finite(stamp) and finite(now)
             and -.005 <= now - stamp <= max_age_s)
    errors = raw.get("read_errors") or {}
    result = {}
    for channel in CHANNELS:
        valid = (fresh and raw.get(channel + "_observed") is not False
                 and channel not in errors and _valid_id(raw.get(channel)))
        if channel == "animation_internal_id":
            elapsed, duration = raw.get("animation_elapsed_seconds"), raw.get("animation_duration_seconds")
            valid = (valid and raw.get("animation_clock_observed") is True
                     and "animation_clock" not in errors and finite(elapsed) and finite(duration)
                     and duration > 0 and 0 <= elapsed <= duration + .05)
        result[channel] = bool(valid)
    return bool(fresh), result


class AnimationCategoryEncoder:
    """Parallel history with optional versioned faster source observations.

    Pass the same two source actors and ``now`` used by ObservationRuntime.
    Reset at every round/interruption and pass its ``history_reset_reason``.
    Candidates must be the *current verified binding* IDs selected by that
    runtime, with its mapping_valid flags; no candidate inference occurs here.
    """
    def __init__(self, vocabulary, *, history_config=None):
        self.vocabulary = vocabulary
        self.config = history_config or HistoryConfig()
        if self.config.short_seconds != HISTORY_SECONDS or self.config.short_period_s != PERIOD_SECONDS:
            raise ValueError("animation categories require 31 slots at .05s over 1.5s")
        self.reset("initial")

    def reset(self, reason="new_round"):
        self._rows = deque(maxlen=None if self.config.short_sampling_version else HISTORY_COUNT)
        self._last_now = None
        self._last_stamps = None
        self._internal = {}
        self.last_diagnostics = {"reset_reason": reason}

    def encode(self, actors, *, now, candidate_ids=None, candidate_valid=None,
               reset_reason=None, self_running_attack_direction_guard=False):
        if not finite(now):
            raise ValueError("finite local observation time required")
        if reset_reason:
            self.reset(reset_reason)
        if self._last_now is not None and now <= self._last_now:
            raise ValueError("non-increasing time cannot duplicate an animation history sample")
        if self._last_now is not None and now - self._last_now > self.config.max_gap_s:
            self.reset("observation_gap")
        if isinstance(actors, dict):
            actors = [actors.get(0, {}), actors.get(1, {})]
        if len(actors) != 2:
            raise ValueError("exactly two local actor snapshots required")
        actors = [actor.to_dict() if hasattr(actor, "to_dict") else dict(actor) for actor in actors]
        reliable = [reliable_animation_channels(raw, now=now, max_age_s=self.config.max_age_s) for raw in actors]
        stamps = tuple(raw.get("sample_ended") for raw in actors)
        repeated = (self.config.short_sampling_version and reset_reason == "repeated_raw_sample" or
                    self._last_stamps is not None and all(fresh for fresh, _ in reliable)
                    and any(stamp <= previous for stamp, previous in zip(stamps, self._last_stamps)))
        valid_sample = (all(fresh for fresh, _ in reliable) and not repeated and not
                        (self.config.short_sampling_version and reset_reason == "invalid_observation"))
        if not valid_sample:
            self.reset("repeated_raw_sample" if repeated else "invalid_observation")
        else:
            row = [1., 0.]
            restarted = []
            for role, raw, (_, channels) in zip(ROLES, actors, reliable):
                for channel in CHANNELS:
                    valid = channels[channel]
                    row.extend((self.vocabulary.token(raw.get(channel), valid=valid), float(valid)))
                valid = channels["animation_internal_id"]
                identity, phase = raw.get("animation_internal_id"), raw.get("animation_elapsed_seconds")
                previous = self._internal.get(role)
                restarted.append(float(bool(valid and previous and identity == previous[0]
                                             and phase + self.config.phase_restart_drop_s < previous[1])))
                if valid:
                    self._internal[role] = (identity, phase)
                else:
                    self._internal.pop(role, None)
            row.extend(restarted)
            self._rows.append((now, row))
            if self.config.short_sampling_version:
                while self._rows and now-self._rows[0][0] > HISTORY_SECONDS + 1e-6:
                    self._rows.popleft()
            self._last_stamps = stamps
        self._last_now = now
        tail = np.zeros(TAIL_DIMENSION, dtype=np.float32)
        if self.config.short_sampling_version:
            rows = select_actual_history(self._rows, now=now, count=HISTORY_COUNT,
                period_s=PERIOD_SECONDS, horizon_s=HISTORY_SECONDS,
                event_offsets=(ROW_NAMES.index("self_internal_restarted"), ROW_NAMES.index("enemy_internal_restarted")))
        else:
            rows = [(stamp, row) for stamp, row in self._rows if now - stamp <= HISTORY_SECONDS + 1e-6]
        matrix = tail[:HISTORY_COUNT * len(ROW_NAMES)].reshape(HISTORY_COUNT, len(ROW_NAMES))
        for index, source in enumerate(rows, start=HISTORY_COUNT - len(rows)):
            if source is None:
                continue
            stamp, row = source
            matrix[index] = row
            matrix[index, 1] = max(0., min(1., (now - stamp) / HISTORY_SECONDS))
        candidate_ids = candidate_ids or {}
        candidate_valid = candidate_valid or {}
        offset = HISTORY_COUNT * len(ROW_NAMES)
        for index, name in enumerate(CANDIDATE_ORDER):
            identity = candidate_ids.get(name)
            valid = valid_sample and candidate_valid.get(name) is True and _valid_id(identity)
            tail[offset + 2 * index:offset + 2 * index + 2] = (
                self.vocabulary.token(identity, valid=valid), float(valid))
        tail[-1] = float(valid_sample and self_running_attack_direction_guard is True)
        self.last_diagnostics.update(sample_valid=valid_sample, sample_count=sum(row is not None for row in rows),
                                     repeated_raw_sample=repeated,
                                     unknown_token_count=int(np.count_nonzero(tail[list(TOKEN_OFFSETS)] == UNKNOWN_TOKEN)))
        return tail
