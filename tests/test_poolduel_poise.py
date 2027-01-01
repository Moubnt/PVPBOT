"""Independent, offline checks for the calibrated poise fields only."""
import csv
from decimal import Decimal
from io import StringIO
import json
from pathlib import Path
import struct

import pytest

from mods.PoolDuel import pvp_calibration as poise


ROOT = Path(__file__).resolve().parents[1]
SHEETS = ROOT / "runs/maintenance/local_player2223/all_poise"
PARAMS = SHEETS / "base/regulation-bin"
FRAMES = ROOT / "data/frame_data/1.17"
SWORD = "Cleanrot Knight's Sword"
# Attack ID -> (weapon MV, fixed projectile value, nominal PvP poise damage).
FLAME = {
    600000190: (225, 0, 243),
    600000191: (100, 0, 108),
    600000192: (0, 6, 162),
    600000195: (540, 0, 583.2),
    600000196: (100, 0, 108),
    600000197: (0, 6, 162),
}
ZERO_ROWS = {
    500460, 500470, 500480, 500500, 500505, 500510, 500515, 500516,
    500520, 500530, 500540, 500550, 500560, 500561, 500590, 500591,
}


def table(name, width):
    raw = (PARAMS / (name + ".param")).read_bytes()
    count, = struct.unpack_from("<H", raw, 10)
    first, = struct.unpack_from("<Q", raw, 48)
    end, = struct.unpack_from("<Q", raw, 16)
    assert first == 64 + count * 24 and end == first + count * width
    # Use the original table stride, independently of the production offset lookup.
    ids = [struct.unpack_from("<i", raw, 64 + 24 * i)[0] for i in range(count)]
    assert len(set(ids)) == count
    return raw, {key: first + width * i for i, key in enumerate(ids)}


def sheet(gid):
    with (SHEETS / f"h{gid}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def sword(gid):
    header, *data = sheet(gid)
    row, = [line for line in data if line[1] == SWORD]
    return header, row


@pytest.fixture(scope="module")
def calibrated():
    out, audit = poise.calibrate(PARAMS, SHEETS)
    indexed = {r["id"]: r for r in audit}
    assert len(indexed) == len(audit) == 115
    return out, indexed


def sword_hits():
    """Match sheet titles to 1.17 animation events, preserving multi-hit order."""
    animations = json.loads((FRAMES / "animations.json").read_bytes())
    attacks = json.loads((FRAMES / "attacks.json").read_bytes())
    hit_map = {}
    for key, anim in animations.items():
        if not key.startswith("a027_"):
            continue
        title = anim["name"].replace("Offhand L1", "Offhand R1").removesuffix(" Release")
        # Context-specific critical references can resolve to the same attack.
        ids = [attacks[ref]["refs"]["atkParamId"]
               for window in anim["events"].get("activeFrames", [])
               for ref in window["params"].get("AtkParamID", [])]
        if ids:
            hit_map[title] = list(dict.fromkeys(ids))
    # Only the actual strike in a failed backstab has nonzero poise.
    hit_map["BS Whiff"] = hit_map["Backstab Whiff"][-1:]
    hit_map["Backstab (Small PvE)"] = hit_map["Backstab (Ground Stab, PvE)"]
    hit_map["Riposte (Large PvE)"] = hit_map["1h Weak-Point Riposte"][:1]
    # These entries have no directly named, single-hit frame reference.
    hit_map["Riposte (Small PvE)"] = [500540]
    hit_map["Mounted R2"] = [500632]
    hit_map["Mounted R2 Charging"] = [500630]
    hit_map["Mounted Charged R2"] = [500635]
    hit_map["Mounted Charged L2"] = hit_map["Mounted L2 Charging"][1:]
    hit_map["Mounted L2 Charging"] = hit_map["Mounted L2 Charging"][:1]
    return hit_map


def test_71_sword_columns_including_all_82_ordered_hits(calibrated):
    _, audit = calibrated
    names, values = sword(419422255)
    mv_names, mvs = sword(1213023409)
    level_names, levels = sword(2048788227)
    assert names == level_names and names[2:] == mv_names[3:]
    assert mvs[2] == "4"
    direct = {rid: row["sheet"] for rid, row in audit.items()
              if row["sheet"] and "column" in row["sheet"] and "alias" not in row["sheet"]}
    groups = sword_hits()
    used = set()
    seen = set()
    for col, (name, value) in enumerate(zip(names, values, strict=True), start=1):
        if col < 3 or not value.strip():
            continue
        used.add(col)
        hits = zip(groups[name], value.split("+"), mvs[col].split("+"),
                   levels[col-1].split("+"), strict=True)
        for order, (rid, amount, mv, level) in enumerate(hits, start=1):
            assert rid not in seen
            seen.add(rid)
            hit = direct[rid]
            assert (hit["column"], hit["hit"], hit["name"]) == (col, order, name)
            assert hit["mv"] == audit[rid]["motion"] == float(mv)
            assert hit["nominal"] == audit[rid]["nominal"] == float(amount)
            assert hit["level"] == float(level)
    assert len(used) == 71 and used == set(range(3, 77)) - {58, 59, 64}
    assert len(seen) == 82 and seen == set(direct)


def test_every_encoded_field_and_all_unrelated_bytes(calibrated):
    out, audit = calibrated
    src, atk = table("AtkParam_Pc", 456)
    rates, rpos = table("FinalDamageRateParam", 28)
    expected = bytearray(src)
    assert set(audit) == {i for i in atk if 500000 <= i < 501000} | set(FLAME)
    zeros = set()
    touched = {132: set(), 432: set()}
    for rid, info in audit.items():
        pos = atk[rid]
        rate_id, = struct.unpack_from("<i", src, pos + 440)
        rate, = struct.unpack_from("<f", rates, rpos[rate_id] + 24)
        mv, = struct.unpack_from("<f", src, pos + 432)
        fixed, = struct.unpack_from("<f", src, pos + 132)
        assert not (mv and fixed)
        scale = Decimal(f"{rate:.6f}")
        assert (info["motion"], info["fixed"], info["saRate"]) == (mv, fixed, float(scale))
        nominal = (Decimal(mv) * Decimal(".4") + Decimal(fixed) * 10) * scale
        assert info["nominal"] == float(nominal)
        assert info["cut75"] == float(nominal * Decimal(".75"))
        if not mv and not fixed:
            zeros.add(rid)
            assert info["field"] is None
            assert out[pos:pos+456] == src[pos:pos+456]
            continue
        field = 132 if fixed else 432
        assert info["field"] == field
        touched[field].add(rid)
        struct.pack_into("<f", expected, pos + field, float(Decimal(fixed or mv) * scale))
        assert out[pos+field:pos+field+4] != src[pos+field:pos+field+4]
    assert zeros == ZERO_ROWS
    assert touched[132] == {600000192, 600000197}
    assert len(touched[432]) == 97
    # This also checks padding, names, row headers, other weapon families, HP
    # fields and every other byte of this PARAM. No regulation archive hash.
    assert len(out) == len(src)
    assert out == bytes(expected)


def test_known_regular_sword_and_guard_counter_values(calibrated):
    _, audit = calibrated
    expected = {
        500000: 104, 500010: 54, 500200: 135.2, 500210: 70.2,
        500305: 858, 500320: 135.2, 500325: 228.8, 500330: 135.2,
        500350: 176.8, 500360: 578.5, 500380: 858, 500400: 104,
        500805: 108.48, 500800: 27.12, 500890: 130, 500650: 66, 500750: 66,
    }
    assert {i: audit[i]["nominal"] for i in expected} == expected
    assert [audit[i]["cut75"] for i in (500200, 500210)] == [101.4, 52.65]
    aliases = [r for r in audit.values() if r["sheet"] and "alias" in r["sheet"]]
    assert len(aliases) == 14
    for r in aliases:
        base = audit[500000 + r["sheet"]["alias"]]
        assert r["nominal"] == base["nominal"] and r["motion"] == base["motion"]


@pytest.mark.parametrize("rid", FLAME)
def test_flame_spear_melee_projectile_charged_and_missing_fp(calibrated, rid):
    out, audit = calibrated
    _, atk = table("AtkParam_Pc", 456)
    mv, fixed, amount = FLAME[rid]
    hit = audit[rid]
    assert hit["sheet"]["name"].startswith("Flame Spear")
    assert (hit["motion"], hit["fixed"], hit["saRate"], hit["nominal"]) == (mv, fixed, 2.7, amount)
    encoded_mv, = struct.unpack_from("<f", out, atk[rid] + 432)
    encoded_fixed, = struct.unpack_from("<f", out, atk[rid] + 132)
    assert encoded_mv == pytest.approx(mv * 2.7)
    assert encoded_fixed == pytest.approx(fixed * 2.7)
    assert encoded_mv * .4 + encoded_fixed * 10 == pytest.approx(amount)


@pytest.mark.parametrize("target", [
    "AtkParam_Pc", "FinalDamageRateParam", "EquipParamWeapon", "SpEffectParam", "already_scaled",
])
def test_rejects_modified_or_already_calibrated_table(calibrated, monkeypatch, target):
    path = PARAMS / (("AtkParam_Pc" if target == "already_scaled" else target) + ".param")
    if target == "already_scaled":
        data = calibrated[0]
    else:
        src = path.read_bytes()
        data = src[:-1] + bytes([src[-1] ^ 1])
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: data if p == path else original(p))
    with pytest.raises(ValueError):
        poise.calibrate(PARAMS, SHEETS)


@pytest.mark.parametrize("gid,old,new", [
    (419422255, "108.48 + 27.12", "27.12 + 108.48"),
    (419422255, "27.12 + 108.48 + 108.48", "27.12 + 108.48"),
    (362983777, "600000192", "600000198"),
])
def test_rejects_swapped_or_missing_sheet_hits(monkeypatch, gid, old, new):
    # Alter a single field in memory. No scratch files or edits to the sources.
    path = SHEETS / f"h{gid}.csv"
    rows = sheet(gid)
    row = next(line for line in rows if line[1] == SWORD) if gid == 419422255 else next(
        line for line in rows if line[2] == old)
    row[row.index(old)] = new
    contents = StringIO()
    csv.writer(contents).writerows(rows)
    original = Path.open

    def open_sheet(p, *args, **kwargs):
        if p == path:
            return StringIO(contents.getvalue())
        return original(p, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_sheet)
    with pytest.raises(ValueError):
        poise.calibrate(PARAMS, SHEETS)
