from __future__ import annotations

import argparse
import gzip
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping
from urllib.error import URLError
import urllib.request


DEFAULT_VERSION = "1.14.1"
DEFAULT_BASE_URL = "https://er-frame-data.nyasu.business/generated"
SCHEMA = "pvpbot_v5_frame_catalog_v5"


def source_url(version: str) -> str:
    return f"{DEFAULT_BASE_URL}/{version}/animations.json"


def attack_source_url(version: str) -> str:
    return f"{DEFAULT_BASE_URL}/{version}/attacks.json"


def toughness_source_url(version: str) -> str:
    return f"{DEFAULT_BASE_URL}/{version}/ToughnessParam.json"


def weapon_source_url(version: str) -> str:
    return f"{DEFAULT_BASE_URL}/{version}/EquipParamWeapon.json"


def bullet_source_url(version: str) -> str:
    return f"{DEFAULT_BASE_URL}/{version}/Bullet.json"


def compact_animation_entry(
    entry: Mapping[str, Any],
    *,
    attacks: Mapping[str, Any] | None = None,
    toughness: Mapping[int, Mapping[str, Any]] | None = None,
    bullets: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    events = entry.get("events") or {}
    if not isinstance(events, Mapping):
        raise ValueError("animation events must be an object")
    compact_events = {
        key: events[key]
        for key in ("iframes", "optionalIframes", "cancels")
        if key in events
    }
    if "activeFrames" in events:
        compact_events["activeFrames"] = [
            _compact_active_frame(item, attacks=attacks, bullets=bullets)
            for item in events["activeFrames"]
        ]
    if "hyperArmour" in events:
        compact_events["hyperArmour"] = [
            _compact_hyper_armour(item, toughness=toughness)
            for item in events["hyperArmour"]
        ]
    return {
        "name": str(entry.get("name") or ""),
        "labels": list(entry.get("labels") or ()),
        "categories": list(entry.get("categories") or ()),
        "users": [
            {
                "name": str(item.get("name") or ""),
                "id": int(item["id"]),
                "type": "Weapon",
            }
            for item in (entry.get("users") or ())
            if isinstance(item, Mapping)
            and item.get("type") == "Weapon"
            and item.get("id") is not None
        ],
        "events": compact_events,
    }


def build_catalog_payload(
    *,
    version: str,
    url: str,
    raw_source: bytes,
    attacks_url: str | None = None,
    raw_attacks_source: bytes | None = None,
    toughness_url: str | None = None,
    raw_toughness_source: bytes | None = None,
    weapons_url: str | None = None,
    raw_weapons_source: bytes | None = None,
    bullets_url: str | None = None,
    raw_bullets_source: bytes | None = None,
) -> dict[str, Any]:
    source = json.loads(raw_source)
    if not isinstance(source, Mapping):
        raise ValueError("frame-table animation payload must be an object")
    attacks: Mapping[str, Any] | None = None
    if raw_attacks_source is not None:
        parsed_attacks = json.loads(raw_attacks_source)
        if not isinstance(parsed_attacks, Mapping):
            raise ValueError("frame-table attacks payload must be an object")
        attacks = parsed_attacks
    toughness: dict[int, Mapping[str, Any]] | None = None
    if raw_toughness_source is not None:
        parsed_toughness = json.loads(raw_toughness_source)
        if not isinstance(parsed_toughness, list):
            raise ValueError("frame-table toughness payload must be a list")
        toughness = {}
        for row in parsed_toughness:
            if not isinstance(row, Mapping) or row.get("Row ID") is None:
                raise ValueError("toughness row must contain a Row ID")
            toughness[int(row["Row ID"])] = row
    weapon_poise: dict[str, dict[str, Any]] = {}
    if raw_weapons_source is not None:
        parsed_weapons = json.loads(raw_weapons_source)
        if not isinstance(parsed_weapons, list):
            raise ValueError("frame-table weapon payload must be a list")
        for row in parsed_weapons:
            if not isinstance(row, Mapping) or row.get("Row ID") is None:
                raise ValueError("weapon row must contain a Row ID")
            correction = row.get("toughnessCorrectRate")
            if correction is None:
                continue
            weapon_poise[str(int(row["Row ID"]))] = {
                "name": str(row.get("Row Name") or ""),
                "innatePoise": float(correction) * 1000.0,
                "weaponType": (
                    None if row.get("wepType") is None else int(row["wepType"])
                ),
            }
    bullets: dict[int, Mapping[str, Any]] | None = None
    if raw_bullets_source is not None:
        parsed_bullets = json.loads(raw_bullets_source)
        if not isinstance(parsed_bullets, list):
            raise ValueError("frame-table Bullet payload must be a list")
        bullets = {}
        for row in parsed_bullets:
            if not isinstance(row, Mapping) or row.get("Row ID") is None:
                raise ValueError("Bullet row must contain a Row ID")
            bullets[int(row["Row ID"])] = row
    entries: dict[str, Any] = {}
    for key in sorted(str(item) for item in source):
        entry = source[key]
        if not isinstance(entry, Mapping):
            raise ValueError(f"animation {key} must be an object")
        declared_version = str(entry.get("version") or "")
        if declared_version and declared_version != version:
            raise ValueError(
                f"animation {key} declares version {declared_version}, expected {version}"
            )
        entries[key] = compact_animation_entry(
            entry,
            attacks=attacks,
            toughness=toughness,
            bullets=bullets,
        )
    return {
        "schema": SCHEMA,
        "version": version,
        "source_url": url,
        "source_sha256": hashlib.sha256(raw_source).hexdigest().upper(),
        "attacks_source_url": attacks_url,
        "attacks_source_sha256": (
            None
            if raw_attacks_source is None
            else hashlib.sha256(raw_attacks_source).hexdigest().upper()
        ),
        "toughness_source_url": toughness_url,
        "toughness_source_sha256": (
            None
            if raw_toughness_source is None
            else hashlib.sha256(raw_toughness_source).hexdigest().upper()
        ),
        "weapons_source_url": weapons_url,
        "weapons_source_sha256": (
            None
            if raw_weapons_source is None
            else hashlib.sha256(raw_weapons_source).hexdigest().upper()
        ),
        "bullets_source_url": bullets_url,
        "bullets_source_sha256": (
            None
            if raw_bullets_source is None
            else hashlib.sha256(raw_bullets_source).hexdigest().upper()
        ),
        "weapon_poise": weapon_poise,
        "entries": entries,
    }


def _compact_active_frame(
    item: object,
    *,
    attacks: Mapping[str, Any] | None,
    bullets: Mapping[int, Mapping[str, Any]] | None,
) -> object:
    if not isinstance(item, Mapping):
        raise ValueError("active-frame item must be an object")
    compact = dict(item)
    params = item.get("params") or {}
    keys = (
        tuple(str(value) for value in params.get("AtkParamID", ()))
        if isinstance(params, Mapping)
        else ()
    )
    if not keys:
        return compact
    records = [] if attacks is None else [attacks[key] for key in keys if key in attacks]
    numeric_records = [value for value in records if isinstance(value, Mapping)]
    poise = [
        float(value["poiseDamageFlat"])
        for value in numeric_records
        if value.get("poiseDamageFlat") is not None
    ]
    damage_levels = [
        int(value["damageLevel"])
        for value in numeric_records
        if value.get("damageLevel") is not None
    ]
    compact["attackData"] = {
        "sourceKeys": list(keys),
        "allSourceKeysResolved": bool(attacks is not None and len(records) == len(keys)),
        "poiseDamageFlatMin": min(poise) if poise else None,
        "poiseDamageFlatMax": max(poise) if poise else None,
        "damageLevels": sorted(set(damage_levels)),
    }
    if str(item.get("type") or "").casefold() == "bullet":
        bullet_ids = sorted(
            {
                int(refs["bulletId"])
                for value in numeric_records
                if isinstance((refs := value.get("refs")), Mapping)
                and refs.get("bulletId") is not None
            }
        )
        bullet_rows = (
            []
            if bullets is None
            else [bullets[identifier] for identifier in bullet_ids if identifier in bullets]
        )
        compact["bulletData"] = _compact_bullet_rows(
            bullet_ids,
            bullet_rows,
            source_available=bullets is not None,
        )
    return compact


def _compact_bullet_rows(
    bullet_ids: list[int],
    rows: list[Mapping[str, Any]],
    *,
    source_available: bool,
) -> dict[str, Any]:
    """Retain trajectory priors without pretending they are live hitboxes."""

    def numeric_range(key: str) -> tuple[float | None, float | None]:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return (min(values), max(values)) if values else (None, None)

    child_ids = sorted(
        {
            int(value)
            for row in rows
            for key in ("HitBulletID", "intervalCreateBulletId")
            if (value := row.get(key)) is not None and int(value) >= 0
        }
    )
    life_min, life_max = numeric_range("life")
    distance_min, distance_max = numeric_range("dist")
    initial_speed_min, initial_speed_max = numeric_range("initVellocity")
    max_speed_min, max_speed_max = numeric_range("maxVellocity")
    radius_min, radius_max = numeric_range("hitRadius")
    count_min, count_max = numeric_range("numShoot")
    homing_min, homing_max = numeric_range("homingAngle")
    return {
        "sourceIds": bullet_ids,
        "allSourceIdsResolved": bool(
            source_available and bullet_ids and len(rows) == len(bullet_ids)
        ),
        "lifeMin": life_min,
        "lifeMax": life_max,
        "distanceMin": distance_min,
        "distanceMax": distance_max,
        "initialSpeedMin": initial_speed_min,
        "initialSpeedMax": initial_speed_max,
        "maxSpeedMin": max_speed_min,
        "maxSpeedMax": max_speed_max,
        "hitRadiusMin": radius_min,
        "hitRadiusMax": radius_max,
        "countMin": count_min,
        "countMax": count_max,
        "homingAngleMin": homing_min,
        "homingAngleMax": homing_max,
        "followTypes": sorted(
            {int(row["FollowType"]) for row in rows if row.get("FollowType") is not None}
        ),
        "childBulletIds": child_ids,
    }


def _compact_hyper_armour(
    item: object,
    *,
    toughness: Mapping[int, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Retain one authoritative action-poise event without inventing a total.

    The site exposes two different event forms under the same raw track:
    ``super: true`` means infinite-poise SuperArmour; an integer ``id`` means
    ordinary HyperArmour governed by one ToughnessParam row.  The row fields
    are retained independently because the complete effective-poise formula
    also depends on the equipped weapon and must not be guessed here.
    """

    if not isinstance(item, Mapping):
        raise ValueError("hyper-armour item must be an object")
    compact: dict[str, Any] = {"range": list(item.get("range") or ())}
    if item.get("super") is True:
        compact["super"] = True
        return compact
    if item.get("id") is None:
        raise ValueError("hyper-armour item is neither SuperArmour nor parameterized")
    identifier = int(item["id"])
    compact["id"] = identifier
    row = None if toughness is None else toughness.get(identifier)
    compact["toughnessData"] = {
        "resolved": row is not None,
        "correctionRate": None if row is None else row.get("correctionRate"),
        "minToughness": None if row is None else row.get("minToughness"),
        "ignoreMultiplierForMinimumToughness": (
            None
            if row is None
            else row.get("isNonEffectiveCorrectionForMin")
        ),
        "armourContributionMultiplier": (
            None if row is None else row.get("proCorrectionRate")
        ),
        "incomingPoiseDamageMultiplier": None if row is None else row.get("unk1"),
        "incomingDamageMultiplier": (
            None if row is None else row.get("finalDamageRate")
        ),
        "spEffectId": None if row is None else row.get("spEffectId"),
    }
    return compact


def write_catalog(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        if path.suffix.casefold() == ".gz":
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
                compressed.write(encoded)
        else:
            stream.write(encoded)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the hash-bound offline Elden Ring frame catalog for V5."
    )
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--url", default=None)
    parser.add_argument("--animations-file", type=Path, default=None)
    parser.add_argument("--attacks-url", default=None)
    parser.add_argument("--attacks-file", type=Path, default=None)
    parser.add_argument("--toughness-url", default=None)
    parser.add_argument("--toughness-file", type=Path, default=None)
    parser.add_argument("--weapons-url", default=None)
    parser.add_argument("--weapons-file", type=Path, default=None)
    parser.add_argument("--bullets-url", default=None)
    parser.add_argument("--bullets-file", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/v5/frame_data_1.14.1_bullet_v5.json.gz"),
    )
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    url = str(args.url or source_url(str(args.version)))
    raw_source = _read_source(
        url,
        local_path=args.animations_file,
        timeout_seconds=float(args.timeout_seconds),
    )
    attacks_url = str(args.attacks_url or attack_source_url(str(args.version)))
    raw_attacks_source = _read_source(
        attacks_url,
        local_path=args.attacks_file,
        timeout_seconds=float(args.timeout_seconds),
    )
    toughness_url = str(args.toughness_url or toughness_source_url(str(args.version)))
    raw_toughness_source = _read_source(
        toughness_url,
        local_path=args.toughness_file,
        timeout_seconds=float(args.timeout_seconds),
    )
    weapons_url = str(args.weapons_url or weapon_source_url(str(args.version)))
    raw_weapons_source = _read_source(
        weapons_url,
        local_path=args.weapons_file,
        timeout_seconds=float(args.timeout_seconds),
    )
    bullets_url = str(args.bullets_url or bullet_source_url(str(args.version)))
    raw_bullets_source = _read_source(
        bullets_url,
        local_path=args.bullets_file,
        timeout_seconds=float(args.timeout_seconds),
    )
    payload = build_catalog_payload(
        version=str(args.version),
        url=url,
        raw_source=raw_source,
        attacks_url=attacks_url,
        raw_attacks_source=raw_attacks_source,
        toughness_url=toughness_url,
        raw_toughness_source=raw_toughness_source,
        weapons_url=weapons_url,
        raw_weapons_source=raw_weapons_source,
        bullets_url=bullets_url,
        raw_bullets_source=raw_bullets_source,
    )
    write_catalog(Path(args.output), payload)
    print(
        json.dumps(
            {
                "output": str(Path(args.output).resolve()),
                "version": payload["version"],
                "source_sha256": payload["source_sha256"],
                "entries": len(payload["entries"]),
                "bytes": Path(args.output).stat().st_size,
            },
            ensure_ascii=False,
        )
    )
    return 0


def _read_source(
    url: str,
    *,
    local_path: Path | None,
    timeout_seconds: float,
) -> bytes:
    if local_path is not None:
        return Path(local_path).read_bytes()
    last_error: BaseException | None = None
    for attempt in range(4):
        request = urllib.request.Request(url, headers={"User-Agent": "PVPbot-V5/1"})
        try:
            with urllib.request.urlopen(
                request, timeout=float(timeout_seconds)
            ) as response:
                return response.read()
        except (IncompleteRead, TimeoutError, URLError, OSError) as error:
            last_error = error
            if attempt >= 3:
                break
            time.sleep(float(attempt + 1))
    raise RuntimeError(f"failed to read complete frame-data source {url}") from last_error


if __name__ == "__main__":
    raise SystemExit(main())
