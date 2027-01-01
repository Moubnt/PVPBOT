"""No live game access. Verify rotation, isolated reset and deployment guards."""
from pathlib import Path
import importlib
from types import SimpleNamespace
import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "mods/PoolDuel"))
    return importlib.import_module("local")


def test_turn_dead_zone_and_opposite_sides(module):
    actor = dict(position_x=0, position_z=0, facing_x=0, facing_z=1)
    def face(x, z):
        return module.facing_command([actor, dict(position_x=x,position_z=z)])
    assert not face(0,2)
    assert not face(.1,0)
    assert face(1,0) == module.ROTATE | module.FAST
    assert face(-1,0) == module.ROTATE | module.NEGATIVE | module.FAST
    assert face(.2,1) == module.ROTATE
    with pytest.raises(RuntimeError):
        face(float("nan"),1)


def test_only_inactive_avatar_gets_one_reset(module,monkeypatch):
    m = module
    a = object.__new__(m.LocalDuel)
    a.host = 0x1200
    entity,modules,hpdata,poise=0x8700,0x9900,0x11100,0x12200
    ptr={entity+m.CHR_MODULE_CONTAINER_OFFSET:modules,modules:hpdata,
         modules+m.TOUGHNESS_MODULE_OFFSET:poise,poise+8:entity,
         a.host+m.CHR_MODULE_CONTAINER_OFFSET:0x3300}
    address=poise+m.CURRENT_TOUGHNESS_OFFSET
    vals={poise+0x18:7.9,address:2.635,hpdata+0x138:2612}
    a.pm=SimpleNamespace(read_float=vals.__getitem__,read_int=vals.__getitem__)
    a.channel=5
    a.q=ptr.__getitem__
    marks={lo for lo,hi in m.KEYS}
    a.markers=lambda:marks
    a.verify=lambda:entity
    a._open_channel=lambda:None
    a._last_hp=None
    a._reset_until=0
    writes=[]
    monkeypatch.setattr(m.pymem.memory,'write_float',lambda *args:writes.append(args))
    assert not a.pair_reset()
    a._observe_reset(0)
    low,high=m.INPUT_KEYS[6]
    marks.remove(low)
    marks.add(high)
    assert not a.pair_reset()
    marks.remove(high)
    marks.add(low)
    vals[hpdata+0x138]=2611
    assert not a.pair_reset()
    vals[hpdata+0x138]=2612
    ptr[poise+8]=a.host
    with pytest.raises(RuntimeError):
        a.pair_reset()
    ptr[poise+8]=entity
    assert not writes
    assert a.pair_reset()
    assert not a.pair_reset()
    assert writes==[(5,address,7.9)]


def test_player_options_missing_and_cycle(module):
    a=object.__new__(module.LocalDuel)
    a.host=0x1600
    a.verify=lambda:None
    data={a.host+0x178:0x1800,0x1808:0}
    a.q=a.u=data.__getitem__
    assert a.player_options() is None
    data.update({0x1808:0x3100,0x3108:46000000,0x3130:0x3300,0x3308:46000200,0x3330:0})
    assert a.player_options()==(True,True)
    data[0x3330]=0x3100
    assert a.player_options() is None


def test_overlay_integrity(module, tmp_path,monkeypatch):
    import json
    lab=importlib.import_module("lab")
    monkeypatch.setattr(lab,"ROOT",tmp_path)
    monkeypatch.setattr(lab,"WORK",tmp_path/"sources")
    monkeypatch.setattr(lab,"__file__",str(tmp_path/'lab.py'))
    src=lab.WORK/"verified"
    src.mkdir(parents=True)
    meta={}
    for n in range(4):
        f=src/f"sample{n}"
        f.write_bytes(bytes([n]))
        meta[f.name]=["verified",lab.digest(f)]
    (tmp_path/"overlay.json").write_text(json.dumps(meta))
    p=lab.installed_files()
    assert len(list(p.iterdir()))==4
    (p/"extra").write_bytes(b"unexpected")
    with pytest.raises(RuntimeError):lab.installed_files()
    (p/"extra").unlink()
    (p/"sample0").write_bytes(b"wrong")
    with pytest.raises(RuntimeError):lab.installed_files()
    assert (p/"sample0").read_bytes()==b"wrong"