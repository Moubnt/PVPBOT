"""Prepare the panel's three local runtime files from an exact 1.17 snapshot.

The CLI is offline. Only fetch_install(), called by the consenting UI action,
may request the five pinned JSON inputs. No game data is read or submitted.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
import time
import zlib

HERE = Path(__file__).resolve().parent
VERSION = "1.17"
ORIGIN = "https://er-frame-data.nyasu.business/"
INPUTS = {
    "animations.json": (18916111, "02d6fe03f9530989db61b585197c009aa492d4c53685a2898b7fca89850111b6"),
    "attacks.json": (12828676, "e05d77d060ba68da2718d302b03c58a9860ec90a6e7a0368c5433353955d2db6"),
    "ToughnessParam.json": (14870, "7b7a40e681afa16614c63eb4c2280f8ff5d92cea6afedf44aa7a527d55d0a925"),
    "EquipParamWeapon.json": (16731646, "14badeeca93b91b46ef2adc688ffec30f7ace2f809b6e0d234e8cadfa1925fb5"),
    "Bullet.json": (35070352, "233978503a87c742ed5788011f68e0eb9cbb13468909ec6ccd2d7ffa42b18403"),
}
OUTPUTS = {
    "catalog.json.gz": (885551, "9b9fb9cfe69a639518a23796405cefe6202eaeac32d239eefd68f982f856c638"),
    "events.json": (656660, "0daa6368941fb8402dc6edbf80ab074e156852a1ecd51432ac95a009f24baf28"),
    "manifest.json": (623, "af11ac18a0c62a755d7b04b7ac3e9f218a49b986f54215b87c5a8cad8355bb3b"),
}
BUILDER = "ecb8e2ee631d207e581b9a2997b601978188af2ea04ed34f1e2bf53ee513352e"
PARSER = "5e5fbbec0e8df84af4f9eaf9161b576e84d29538a814e128b31b42633f89cd3c"


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _linked(path):
    return path.is_symlink() or path.is_junction()


def _read(path, size, digest):
    if _linked(path) or not path.is_file():
        raise ValueError(f"找不到本地文件 {path.name}，请核对所选目录。")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or _hash(data) != digest:
        raise ValueError(f"{path.name} 与 V2254 / V2255 要求的 1.17 快照不一致。")
    return data


def _base(root):
    root = Path(root).resolve(strict=True)
    base = root / "data" / "frame_data"
    legacy = base / "legacy"
    if any(_linked(p) or not p.is_dir() for p in (base.parent, base, legacy)):
        raise ValueError("请先完整解压代打包。")
    _read(legacy / "frame_data.py", 50308, PARSER)
    return base


def _files(directory):
    if _linked(directory) or not directory.is_dir():
        raise ValueError("本机尚无可用的 1.17 帧表，请先离线导入。")
    for name, spec in OUTPUTS.items():
        _read(directory / name, *spec)
    return directory


def verify(root=HERE):
    """Verify all consumer files without querying the game or changing disk."""
    return _files(_base(root) / VERSION)


def _json(obj, *, sort=False):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=sort,
                      separators=(",", ":")).encode("utf-8")


def _build(inputs, base):
    # Only the pinned project builder can run. Never import from the chosen folder.
    builder = base / "legacy" / "build_v5_frame_catalog.py"
    _read(builder, 17670, BUILDER)
    convert = runpy.run_path(str(builder))["build_catalog_payload"]
    url = ORIGIN + "generated/" + VERSION + "/"
    catalog = convert(
        version=VERSION, url=url + "animations.json", raw_source=inputs["animations.json"],
        attacks_url=url + "attacks.json", raw_attacks_source=inputs["attacks.json"],
        toughness_url=url + "ToughnessParam.json", raw_toughness_source=inputs["ToughnessParam.json"],
        weapons_url=url + "EquipParamWeapon.json", raw_weapons_source=inputs["EquipParamWeapon.json"],
        bullets_url=url + "Bullet.json", raw_bullets_source=inputs["Bullet.json"],
    )
    packed = gzip.compress(_json(catalog, sort=True), compresslevel=9, mtime=0)
    count = len(catalog["entries"])
    # Keep original event-presence semantics and ordering, including empty tracks.
    tracks = ("activeFrames", "iframes", "hyperArmour", "cancels")
    events = _json({key: {"events": [t for t in tracks if t in (item.get("events") or {})]}
                    for key, item in json.loads(inputs["animations.json"]).items()})
    manifest = _json({
        "schema": "pvpbot2_frame_snapshot_v1", "version": VERSION,
        "catalog": {"file": "catalog.json.gz", "sha256": _hash(packed), "animation_count": count},
        "game_mod_match": "not_yet_verified", "tae_hz": 30,
        "interval_semantics": "start_inclusive_end_exclusive",
        "legacy_reuse": [{"file": "legacy/frame_data.py", "sha256": PARSER}],
        "sources": [{"file": "events.json", "sha256": _hash(events)}],
        "attribution": "Elden Ring Frame Data Explorer 1.17 • " + ORIGIN,
    })
    return {"catalog.json.gz": packed, "events.json": events, "manifest.json": manifest}


def _existing(base):
    dest = base / VERSION
    if _linked(dest) or dest.exists():
        try:
            return _files(dest)
        except ValueError as exc:
            raise ValueError("现有 1.17 目录未通过校验，已保留。请在全新解压的代打包中导入。") from exc
    return None


def install(source, root=HERE):
    """Validate inputs before conversion. Atomically publish a new folder only."""
    base = _base(root)
    existing = _existing(base)
    if existing:
        return existing
    folder = Path(source).resolve(strict=True)
    inputs = {name: _read(folder / name, *spec) for name, spec in INPUTS.items()}
    return _publish(inputs, base)


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("已取消准备帧表。")


def _publish(inputs, base, cancelled=None):
    dest = base / VERSION
    _check_cancel(cancelled)
    result = _build(inputs, base)
    _check_cancel(cancelled)
    with tempfile.TemporaryDirectory(dir=base, prefix=".prepare-") as temp:
        stage = Path(temp) / VERSION
        stage.mkdir()
        for name in OUTPUTS:
            (stage / name).write_bytes(result[name])
        _files(stage)
        _check_cancel(cancelled)
        if _linked(dest) or dest.exists():
            return _files(dest)
        stage.rename(dest)
    return dest


def _download(connection, name, progress, cancelled):
    size, digest = INPUTS[name]
    deadline = time.monotonic() + 240
    _check_cancel(cancelled)
    connection.request("GET", f"/generated/{VERSION}/{name}", headers={
        "Accept": "application/json", "Accept-Encoding": "gzip", "User-Agent": "PVPBOT/2254"})
    with connection.getresponse() as response:
        # http.client does not follow redirects. Bound both wire and decoded sizes.
        if response.status != 200:
            raise ValueError(f"帧表站点返回 HTTP {response.status}，请稍后重试或离线导入。")
        length = response.getheader("Content-Length")
        encoding = response.getheader("Content-Encoding", "identity").lower()
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
        limit = size + 65536 if decoder else size
        if (encoding not in ("identity", "gzip") or
                (length is not None and (not length.isdecimal() or int(length) > limit
                                         or (not decoder and int(length) != size)))):
            raise ValueError(f"{name} 的长度或编码与要求不符。")
        data = bytearray()
        wire = 0
        tick = time.monotonic()
        while True:
            _check_cancel(cancelled)
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("帧表下载超时")
            chunk = response.read1(min(65536, limit + 1 - wire))
            if not chunk:
                break
            wire += len(chunk)
            if wire > limit:
                raise ValueError(f"{name} 超出下载大小上限。")
            data.extend(decoder.decompress(chunk, size + 1 - len(data)) if decoder else chunk)
            if len(data) > size:
                raise ValueError(f"{name} 超出文件大小上限。")
            if now - tick >= 0.4:
                progress(len(data))
                tick = now
        if decoder and (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail):
            raise ValueError(f"{name} 压缩数据不完整或包含额外内容。")
    if len(data) != size or _hash(data) != digest:
        raise ValueError(f"{name} 与 V2254 / V2255 要求的 1.17 快照不一致。")
    return bytes(data)


def fetch_install(root=HERE, progress=None, cancelled=None):
    """Called only after the user opts in to the noncommercial online setup."""
    _check_cancel(cancelled)
    base = _base(root)
    existing = _existing(base)
    if existing:
        return existing
    _read(base / "legacy" / "build_v5_frame_catalog.py", 17670, BUILDER)
    import http.client
    import ssl

    notify = progress if progress is not None else lambda text: None
    context = ssl.create_default_context()
    connection = http.client.HTTPSConnection("er-frame-data.nyasu.business", timeout=12, context=context)
    total = sum(size for size, _ in INPUTS.values())
    inputs = {}
    done = 0
    try:
        for idx, name in enumerate(INPUTS, 1):
            def update(count):
                notify(f"首次准备帧表，正在下载第 {idx}/{len(INPUTS)} 份数据，已完成 {(done+count)*100//total}%。")

            update(0)
            try:
                inputs[name] = _download(connection, name, update, cancelled)
            except InterruptedError:
                raise
            except (OSError, http.client.HTTPException, zlib.error) as exc:
                _check_cancel(cancelled)
                raise RuntimeError("帧表下载未完成，请检查网络后重试或使用离线导入。") from exc
            done += len(inputs[name])
    finally:
        connection.close()
    _check_cancel(cancelled)
    notify("五份数据均已核验，正在本机生成帧表。")
    return _publish(inputs, base, cancelled)


def main():
    import ui_language as ui
    ui.init(HERE)
    parser = argparse.ArgumentParser(description=ui.T("V2254 / V2255 本地帧表导入，不联网。"))
    parser.add_argument("source", nargs="?", type=Path, help=ui.T("已合法取得的 1.17 原始 JSON 目录"))
    parser.add_argument("--verify", action="store_true", help=ui.T("仅检查现有帧表"))
    args = parser.parse_args()
    if args.verify and args.source:
        parser.error(ui.T("校验现有帧表时无需提供原始目录。"))
    try:
        if args.verify:
            verify()
        else:
            if args.source is None:
                from tkinter import Tk, filedialog
                print(ui.T("请选取有权使用的本地 1.17 数据目录，需包含以下五份文件。"), flush=True)
                print("、".join(INPUTS), flush=True)
                window = Tk()
                try:
                    window.withdraw()
                    selected = filedialog.askdirectory(
                        parent=window, title=ui.T("选择已合法取得的 1.17 原始数据目录"), mustexist=True)
                finally:
                    window.destroy()
                if not selected:
                    print(ui.T("已取消，没有导入。"))
                    return 0
                args.source = Path(selected)
            print(ui.T("正在本机核验并生成帧表，请稍候。"), flush=True)
            install(args.source)
        print(ui.T("V2254 / V2255 帧表校验通过，可以启动代打面板。"))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(ui.T(f"帧表准备失败。{exc}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
