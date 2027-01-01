"""Local, version-bound frame-table semantics; no game control or networking.

The archived first-project parser is reused for identities and raw intervals.
Its tactical prediction helpers are deliberately not called by this adapter.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data/frame_data"
TAE_HZ = 30.0


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_parser(path: Path):
    name = "pvpbot2_legacy_frame_parser_" + _digest(path)[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class FrameData:
    """A verified downloaded snapshot, independent of live mod compatibility.

    `phase_seconds` is the observable internal animation clock, not wall-clock
    time since a key press. A/B reconciliation and same-ID restarts belong in
    the observation adapter; this class never guesses them.
    """

    def __init__(self, *, root: Path, manifest: dict, parser: Any, catalog: Any,
                 raw_entries: dict, weapons: list):
        self.root = root
        self.manifest = manifest
        self.parser = parser
        self.catalog = catalog
        self.raw_entries = raw_entries
        self.weapons = weapons
        self.version = str(manifest["version"])

    @classmethod
    def load(cls, data_root: str | Path = DEFAULT_DATA_ROOT, version: str = "1.17") -> "FrameData":
        base = Path(data_root)
        root = base / version
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["version"] != version:
            raise ValueError("frame data version mismatch")
        catalog_meta = manifest["catalog"]
        catalog_path = root / catalog_meta["file"]
        if _digest(catalog_path) != catalog_meta["sha256"]:
            raise ValueError("frame catalog hash mismatch")
        for record in manifest["sources"]:
            if _digest(root / record["file"]) != record["sha256"]:
                raise ValueError(f"frame data source hash mismatch: {record['file']}")
        parser_record = next(item for item in manifest["legacy_reuse"]
                             if item["file"] == "legacy/frame_data.py")
        parser_path = base / parser_record["file"]
        if _digest(parser_path) != parser_record["sha256"]:
            raise ValueError("reused frame parser hash mismatch")
        parser = _load_parser(parser_path)
        catalog = parser.FrameDataCatalog.from_compact_json(catalog_path)
        if catalog.version != version:
            raise ValueError("catalog version mismatch")
        return cls(root=root, manifest=manifest, parser=parser, catalog=catalog,
                   raw_entries=json.loads((root / "animations.json").read_bytes()),
                   weapons=json.loads((root / "EquipParamWeapon.json").read_bytes()))

    def table_id(self, animation_id: int | str) -> str:
        if isinstance(animation_id, str) and animation_id.startswith("a"):
            return self.parser.AnimationIdentity.from_frame_table_id(animation_id).frame_table_id
        if int(animation_id) < 0:
            raise ValueError("negative memory IDs are invalid, not animation aliases")
        return self.parser.AnimationIdentity.from_model_id(int(animation_id)).frame_table_id

    def lookup(self, animation_id: int | str):
        """Return the reused parser's AnimationFrameData or None for unknown IDs."""
        try:
            return self.catalog.entries.get(self.table_id(animation_id))
        except (TypeError, ValueError):
            return None

    def find_weapons(self, text: str) -> list[dict]:
        query = text.casefold()
        return [{"id": row["Row ID"], "name": row.get("Row Name"),
                 "weapon_type": row.get("wepType")}
                for row in self.weapons if query in str(row.get("Row Name", "")).casefold()]

    @staticmethod
    def _window(interval, phase: float | None, **extra) -> dict:
        return {"start_tae": interval.start, "end_tae": interval.end,
                "start_seconds": interval.start / TAE_HZ,
                "end_seconds": interval.end / TAE_HZ,
                "time_to_start": None if phase is None else interval.start / TAE_HZ - phase,
                "time_to_end": None if phase is None else interval.end / TAE_HZ - phase,
                "active_now": None if phase is None else interval.contains(phase * TAE_HZ),
                **extra}

    def describe(self, animation_id: int | str, phase_seconds: float | None = None) -> dict:
        """Describe all current/future windows with explicit missingness.

        Missing tracks are unknown, not certified empty. Past bullet creation
        remains in `bullet_spawn_history`; neither ending a spawn window nor
        changing animation proves that an emitted projectile has disappeared.
        """
        animation = self.lookup(animation_id)
        phase_valid = (phase_seconds is not None and math.isfinite(float(phase_seconds))
                       and float(phase_seconds) >= 0)
        phase = float(phase_seconds) if phase_valid else None
        result = {"version": self.version, "animation_known": animation is not None,
                  "phase_known": phase_valid, "phase_seconds": phase,
                  "game_mod_match": self.manifest["game_mod_match"],
                  "attacks_known": False, "iframes_known": False, "cancels_known": False,
                  "action_poise_known": False,
                  "attack_windows": [], "bullet_spawn_windows": [], "bullet_spawn_history": [],
                  "iframes": [], "cancels": [], "action_poise": [], "other_event_windows": [],
                  "persistent_effect_state_known": False}
        if animation is None:
            return result
        raw = self.raw_entries[animation.identity.frame_table_id]
        events = raw.get("events") or {}
        result.update({"table_id": animation.identity.frame_table_id, "name": animation.name,
                       "labels": list(animation.labels), "categories": list(animation.categories),
                       "weapon_ids": list(animation.weapon_ids),
                       "attacks_known": "activeFrames" in events,
                       "iframes_known": "iframes" in events,
                       "action_poise_known": "hyperArmour" in events,
                       "cancels_known": "cancels" in events})
        remaining = lambda interval: phase is None or interval.end / TAE_HZ > phase
        for window in animation.active_frames:
            described = self._window(window.interval, phase, kind=window.kind,
                                     poise_damage_known=window.poise_damage_known,
                                     poise_damage_min=window.poise_damage_min if window.poise_damage_known else None,
                                     poise_damage_max=window.poise_damage_max if window.poise_damage_known else None)
            if window.kind.casefold() == "attack" and remaining(window.interval):
                result["attack_windows"].append(described)
            elif window.kind.casefold() == "bullet":
                described["lifetime_is_spawn_window"] = False
                described["parameters"] = (None if window.bullet_profile is None
                                             else asdict(window.bullet_profile))
                if remaining(window.interval):
                    result["bullet_spawn_windows"].append(described)
                if phase is not None and window.interval.start / TAE_HZ <= phase:
                    result["bullet_spawn_history"].append(described)
            elif remaining(window.interval):
                result["other_event_windows"].append(described)
        for index, interval in enumerate(animation.iframes):
            if remaining(interval):
                result["iframes"].append(self._window(interval, phase,
                    optional=index in animation.optional_iframe_indices))
        for cancel in animation.cancels:
            result["cancels"].append({"kind": cancel.kind,
                "regular": None if cancel.regular is None else self._window(cancel.regular, phase),
                "light_equip_load": None if cancel.light_equip_load is None
                                     else self._window(cancel.light_equip_load, phase)})
        for poise in animation.action_poise_windows:
            if remaining(poise.interval):
                result["action_poise"].append(self._window(poise.interval, phase, mode=poise.mode,
                    profile=None if poise.profile is None else asdict(poise.profile)))
        return result
