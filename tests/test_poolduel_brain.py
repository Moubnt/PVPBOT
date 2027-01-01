"""Exercise the offline mod protocol against private memory only."""
from contextlib import contextmanager
import ctypes
import itertools
import json
import mmap
import os
import struct
import sys
import time

import pytest

from mods.PoolDuel import brain as b


def memory(tick=1234, flags=47):
    data = bytearray(4096)
    struct.pack_into("<4IQ2I", data, 0, 2, 0xD0E12223, 101, flags, tick, 0, 0)
    for i, off in enumerate((32, 288)):
        struct.pack_into("<I6i5f4i", data, off, 20+i, 900+i, 1000, 12, 15, 60, 80,
                         2.5*i, -2.56, -9., 60., 100., 1, i+1, 123, 456)
        struct.pack_into("<iff", data, off+64, 10000000+i, .2, .8)
        struct.pack_into("<iff", data, off+172, 42, 1., 2.)
        struct.pack_into("<Ifff", data, off+184, 20 if i else 0, -1 if i else 1, 0, 1)
    return data


class Mod(b.Bridge):
    """A fake mod records and acknowledges packets without executing them."""
    def __init__(self):
        super().__init__(memory(), lambda: 1234)
        self.packets = []

    def send(self, *args, **kwargs):
        seq, number = super().send(*args, **kwargs)
        self.packets.append(struct.unpack_from("<4IQ4I", self.buffer, 1024))
        struct.pack_into("<II", self.buffer, 24, number, seq)
        return seq, number


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named file mapping")
def test_existing_mapping_only_and_readonly_status():
    pid = os.getpid()  # this pytest process, never a game PID
    tick = ctypes.WinDLL("kernel32").GetTickCount64
    tick.restype = ctypes.c_uint64
    with mmap.mmap(-1, 4096, tagname=f"Local\\PoolDuelV1_{pid}") as mod:
        mod[:] = memory(tick=tick())
        with b.open_pool(pid) as bridge:
            assert bridge.read()["agent"]["entity"] == 21
            assert bridge.buffer.readonly
        assert not any(mod[1024:])
        with b.open_pool(pid, write=True) as bridge:
            bridge.read()
            bridge.send(3)
            assert struct.unpack_from("<4I", mod, 1024) == (2, b.MAGIC, 101, 3)
    with pytest.raises(b.BridgeError):
        with b.open_pool(pid, write=True):
            pytest.fail("opened a nonexistent host")


@pytest.mark.parametrize("offset,value", [(0, 0), (0, 3), (4, 123), (16, 0), (16, 900), (16, 1235)])
def test_bad_or_stale_header_prevents_any_command(offset, value):
    mod = Mod()
    struct.pack_into("<I", mod.buffer, offset, value)
    with pytest.raises(b.BridgeError):
        mod.read(timeout=0)
    with pytest.raises(b.BridgeError):
        mod.send(3)
    assert not any(mod.buffer[1024:])


def test_layout_source_order_and_live_agent_coordinates():
    mod = Mod()
    frame = mod.read()
    assert frame["frame"] == 101 and frame["flags"] == 47
    assert frame["agent"]["animations"][9] == (42, 1., 2.)
    assert frame["human"]["chara_init"] == 456
    bot, player = b.model_slots(frame)
    assert (bot["slot"], bot["local_id"], bot["hp"], bot["position_x"]) == (0, 21, 901, 2.5)
    assert (player["slot"], player["local_id"], player["hp"], player["position_x"]) == (1, 20, 900, 0.)
    assert bot["lock_target_handle"] == 20 and not player["lock_target_observed"]
    assert bot["animation_internal_id"] == 10000001 and bot["animation_speed"] == 1.
    frame["agent"]["animations"][0] = (17, float("nan"), 9.)
    assert not b.model_slots(frame)[0]["animation_clock_observed"]


@pytest.mark.parametrize("change", ["same", "dead", "unbound", "hidden", "other", "not_started",
                                    "world", "missing", "bad_target"])
def test_pulse_never_targets_a_player_or_unbound_actor(change):
    mod = Mod()
    if change == "same":
        struct.pack_into("<I", mod.buffer, 288, 20)
    elif change == "dead":
        struct.pack_into("<i", mod.buffer, 292, 0)
    elif change == "bad_target":
        struct.pack_into("<I", mod.buffer, 288+184, 333)
    else:
        bit = dict(unbound=32, hidden=4, other=16, not_started=8, world=1, missing=2)[change]
        struct.pack_into("<I", mod.buffer, 12, 47 ^ bit)
    with pytest.raises(b.BridgeError):
        b.pulse(mod, "light", lambda *a, **kw: None)
    assert mod.packets == []


def test_unique_commands_and_zero_padding_do_not_corrupt_observation():
    data = memory()
    mod = b.Bridge(data, lambda:1234)
    old = bytes(data[:1024])
    mod.read()
    for i, code in enumerate([3, 0, 0, 4], 1):
        seq, number = mod.send(code)
        assert seq == 2*i and number == (2 if i == 4 else 1)
        assert struct.unpack_from("<4IQ4I", data, 1024) == (
            seq, b.MAGIC, 101, code, 1234, 0, 0, number, 0)
    assert bytes(data[:1024]) == old and not any(data[1064:])
    with pytest.raises(b.BridgeError):
        mod.wait_ack(timeout=0)


def test_foreign_writer_supersedes_model_and_cannot_be_overwritten():
    data = memory()
    a = b.Bridge(data, lambda:1234)
    other = b.Bridge(data, lambda:1234)
    a.read()
    a.send(held=16)
    other.read()
    other.send(4)
    with pytest.raises(b.BridgeError):
        a.send(held=1)
    assert struct.unpack_from("<I", data, 1036)[0] == 4


@pytest.mark.parametrize("key,mask", [("light", 32), ("guard", 128)])
def test_pulse_has_one_down_then_delivers_keyup(key, mask):
    mod = Mod()
    b.pulse(mod, key, lambda *a, **kw: None)
    assert mod.packets[0][5:7] == (mask, mask)
    assert all(p[6] == 0 for p in mod.packets[1:])
    assert mod.packets[-1][5:7] == (0, 0)


def test_pulse_releases_on_early_exit():
    mod = Mod()
    def interrupt(*args, **kw):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        b.pulse(mod, "light", interrupt)
    assert mod.packets[-1][5:7] == (0, 0)


def test_short_space_roll_and_tap_between_frame_updates():
    edges = b.Edges()
    edges("light", True, 1.)
    edges("light", False, 1.03)
    edges("space", True, 1.04)
    assert edges.take() == (16, 48)
    edges("space", False, 1.1)
    assert edges.take() == (0, 2048)
    assert edges.take() == (0, 0)
    edges("space", True, 2.)
    edges("space", False, 2.45)
    assert edges.take() == (0, 16)


def test_command_line_ack_and_status_are_distinct(monkeypatch, capsys):
    mod = Mod()
    @contextmanager
    def open_mock(pid, write):
        assert pid == 42
        yield mod
    monkeypatch.setattr(b, "open_pool", open_mock)
    assert b.main(["--pid", "42", "--command", "status"]) == 0
    assert mod.packets == []
    assert b.main(["--pid", "42", "--command", "show"]) == 0
    assert mod.packets[-1][3] == 1
    assert [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()] == [
        "status", "command_sent", "command_read"]


def test_model_failure_pauses_and_clears_pending_keys():
    mod = Mod()
    class Broken:
        stopped = False

        def start(self, slots):
            assert slots[0]["local_id"] == 21

        def observe(self, slots):
            raise ValueError("failure")

        def stop(self):
            self.stopped = True

    agent = Broken()
    with pytest.raises(ValueError, match="failure"):
        b.run_model(mod, agent, b.Edges(), 1., lambda *a, **kw: None)
    assert agent.stopped
    assert mod.packets[-1][3:7] == (4, 1234, 0, 0)


def test_v2223_uses_only_the_fields_in_the_mod_packet(monkeypatch):
    """Replay archived real positions/clocks through the reduced V1 wire schema."""
    from pvpbot2 import duel_assist, input_runtime
    from pvpbot2.virtual_duelist import VirtualDuelist
    path = b.ROOT / "runs/live/human86_retest_a2223/learner/samples.jsonl"
    if not path.is_file() or not (duel_assist.BUNDLE / "model.zip").is_file():
        pytest.skip("requires local V2223 and private replay")

    def forbidden(*a, **kw):
        pytest.fail("attempted to control a real input device")

    monkeypatch.setattr(input_runtime, "WindowsControlMutex", forbidden)
    monkeypatch.setattr(input_runtime.LegacyInputBackend, "from_toml", forbidden)
    with path.open(encoding="utf8") as stream:
        rows = list(itertools.islice((r["slots"] for r in map(json.loads, stream)
                                      if r["mode"] == "combat"), 24))
    mod = Mod()
    edges = b.Edges()
    model = VirtualDuelist(edges)
    try:
        origin = time.perf_counter()
        for i, pair in enumerate(rows):
            time.sleep(max(0., origin + i / 30 - time.perf_counter()))
            struct.pack_into("<I", mod.buffer, 8, 100 + i)
            for offset, actor in zip((288, 32), pair):
                data = [actor.get(k) or 0 for k in b.FIELDS]
                data[0] = 21 if offset == 288 else 20  # mod-local fixture entity
                b.ACTOR.pack_into(mod.buffer, offset, *data)
                b.ANIM.pack_into(mod.buffer, offset+64, actor["animation_internal_id"] or 0,
                                 actor["animation_elapsed_seconds"] or 0.,
                                 actor["animation_duration_seconds"] or 0.)
                b.EXTRA.pack_into(mod.buffer, offset+184, 20 if offset == 288 else 0,
                                  actor["facing_x"], actor["facing_z"], actor["animation_speed"])
            slots = b.model_slots(mod.read())
            if not i:
                model.start(slots, seed=2223)
            assert model.observe(slots)
            mod.send(0, *edges.take())
    finally:
        model.stop()
    assert len(mod.packets) == 24 and not model.held
    assert any(p[6] for p in mod.packets)
    assert edges.take()[0] == 0
