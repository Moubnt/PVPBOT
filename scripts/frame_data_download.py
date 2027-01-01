"""Download the site's declared 1.17 snapshot without changing game state.

Uses stdlib only. Raw response bytes and source hashes are retained. Re-running
with --offline verifies and rebuilds the existing snapshot without networking.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import gzip
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://er-frame-data.nyasu.business"
FILES = ("animations.json", "attacks.json", "EquipParamWeapon.json", "Bullet.json",
         "ToughnessParam.json", "SwordArtsParam.json", "armaments.json")


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def fetch(url: str) -> tuple[bytes, dict]:
    request = urllib.request.Request(url, headers={"User-Agent": "PVPBOT2-frame-data/1.0",
                                                   "Accept-Encoding": "gzip"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                chunks = []
                while chunk := response.read(128 * 1024):
                    chunks.append(chunk)
                raw = b"".join(chunks)
                encoding = response.headers.get("Content-Encoding")
                if encoding == "gzip":
                    raw = gzip.decompress(raw)
                return raw, {"url": url, "final_url": response.url, "sha256": sha256(raw),
                             "bytes": len(raw), "http_content_encoding": encoding,
                             "etag": response.headers.get("ETag"),
                             "last_modified": response.headers.get("Last-Modified")}
        except (OSError, EOFError):
            if attempt == 2:
                raise
            time.sleep(1)


def write_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_bytes(raw)
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="1.17")
    parser.add_argument("--output", type=Path, default=ROOT / "data/frame_data")
    parser.add_argument("--legacy-root", type=Path, default=ROOT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"\d+(?:\.\d+)+", args.version):
        parser.error("version must be numeric dotted notation")
    base = args.output.resolve()
    dest = base / args.version
    manifest_path = dest / "manifest.json"
    if args.offline:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for record in manifest["sources"]:
            if sha256((dest / record["file"]).read_bytes()) != record["sha256"]:
                raise ValueError(f"source hash mismatch: {record['file']}")
    else:
        index, index_meta = fetch(SITE + "/")
        script_path = re.search(rb'<script[^>]+src="([^"]+\.js)"', index).group(1).decode()
        js, js_meta = fetch(SITE + script_path)
        declared = re.search(rb'CURRENT="([0-9.]+)"', js)
        if declared is None or declared.group(1).decode() != args.version:
            raise ValueError("requested version is not the site's declared CURRENT version")
        sources = []
        for filename, raw, meta in (("site_index.html", index, index_meta),
                                    ("site_bundle.js", js, js_meta)):
            write_bytes(dest / filename, raw)
            sources.append({**meta, "file": filename})
        urls = [f"{SITE}/generated/{args.version}/{filename}" for filename in FILES]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(fetch, url): filename for filename, url in zip(FILES, urls)}
            for future in as_completed(futures):
                filename = futures[future]
                raw, meta = future.result()
                json.loads(raw)  # reject HTML or partial responses before storing
                write_bytes(dest / filename, raw)
                sources.append({**meta, "file": filename})
                print(f"downloaded {filename}: {len(raw)} bytes", flush=True)
        sources.sort(key=lambda item: item["file"])
        manifest = {"schema": "pvpbot2_frame_snapshot_v1", "version": args.version,
                    "site_declared_current": declared.group(1).decode(),
                    "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                    "sources": sources, "game_mod_match": "not_yet_verified",
                    "tae_hz": 30, "interval_semantics": "start_inclusive_end_exclusive",
                    "notes": ["Dataset version does not prove the live mod uses identical timings.",
                              "Bullet windows are creation windows, not projectile lifetimes."]}
    legacy = base / "legacy"
    legacy.mkdir(parents=True, exist_ok=True)
    copies = {"frame_data.py": args.legacy_root / "pvpbot/v5/frame_data.py",
              "build_v5_frame_catalog.py": args.legacy_root / "scripts/build_v5_frame_catalog.py"}
    legacy_meta = []
    for filename, origin in copies.items():
        target = legacy / filename
        if not target.exists():
            if args.offline:
                raise FileNotFoundError(target)
            write_bytes(target, origin.read_bytes())
        if args.offline:
            expected = next(row["sha256"] for row in manifest["legacy_reuse"]
                            if row["file"] == "legacy/" + filename)
            if sha256(target.read_bytes()) != expected:
                raise ValueError(f"legacy parser/builder hash mismatch: {filename}")
        legacy_meta.append({"file": str(target.relative_to(base)).replace("\\", "/"),
                            "origin": str(origin), "sha256": sha256(target.read_bytes())})
    spec = importlib.util.spec_from_file_location("_frame_data_builder", legacy / "build_v5_frame_catalog.py")
    builder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = builder
    spec.loader.exec_module(builder)
    url = f"{SITE}/generated/{args.version}"
    payload = builder.build_catalog_payload(
        version=args.version, url=f"{url}/animations.json", raw_source=(dest / "animations.json").read_bytes(),
        attacks_url=f"{url}/attacks.json", raw_attacks_source=(dest / "attacks.json").read_bytes(),
        toughness_url=f"{url}/ToughnessParam.json", raw_toughness_source=(dest / "ToughnessParam.json").read_bytes(),
        weapons_url=f"{url}/EquipParamWeapon.json", raw_weapons_source=(dest / "EquipParamWeapon.json").read_bytes(),
        bullets_url=f"{url}/Bullet.json", raw_bullets_source=(dest / "Bullet.json").read_bytes())
    catalog_path = dest / "catalog.json.gz"
    # The old writer embeds a temporary filename in the gzip header. Serialize
    # its unchanged payload here so an offline rebuild is byte-reproducible.
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    write_bytes(catalog_path, gzip.compress(encoded, mtime=0))
    manifest["legacy_reuse"] = legacy_meta
    manifest["catalog"] = {"file": catalog_path.name, "sha256": sha256(catalog_path.read_bytes()),
                           "animation_count": len(payload["entries"])}
    write_bytes(manifest_path, (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps({"manifest": str(manifest_path), "catalog": manifest["catalog"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
