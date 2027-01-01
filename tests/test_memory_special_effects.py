"""Current-list membership tests using the production reader and mocked memory."""
from collections import Counter
from types import SimpleNamespace

import pytest

from pvpbot.memory import elden_ring as memory


FIRE = memory.FIRE_SPEAR_BUFF_EFFECT_ID
ROLL = memory.ROLL_IFRAME_EFFECT_ID
ENDURE = memory.ENDURE_POISE_BUFF_EFFECT_ID
ABSENT = (True, False, 0.0, 0.0)
UNKNOWN = (False, False, 0.0, 0.0)


class Heap:
    character = 0x1000
    component = 0x4000

    def __init__(self):
        self.identity = 7
        self.head = 0
        self.nodes = {}
        self.calls = Counter()
        self.fail_head = False

    def node(self, address, effect, remaining=0.0, duration=0.0, following=0):
        self.nodes[address] = dict(
            id=effect, remaining=remaining, duration=duration, next=following
        )
        return address

    def read_ulonglong(self, address):
        if address == self.character + 8:
            return self.identity
        if address == self.character + memory.SPECIAL_EFFECT_COMPONENT_OFFSET:
            return self.component
        if address == self.component + memory.SPECIAL_EFFECT_LIST_HEAD_OFFSET:
            self.calls["head"] += 1
            if self.fail_head:
                raise OSError("mock head unreadable")
            return self.head
        self.calls["next"] += 1
        return self.nodes[address - memory.SPECIAL_EFFECT_NEXT_OFFSET]["next"]

    def read_int(self, address):
        self.calls["id"] += 1
        return self.nodes[address - memory.SPECIAL_EFFECT_ID_OFFSET]["id"]

    def read_float(self, address):
        self.calls["float"] += 1
        if address - memory.SPECIAL_EFFECT_REMAINING_OFFSET in self.nodes:
            return self.nodes[address - memory.SPECIAL_EFFECT_REMAINING_OFFSET]["remaining"]
        return self.nodes[address - memory.SPECIAL_EFFECT_DURATION_OFFSET]["duration"]


@pytest.fixture
def clock(monkeypatch):
    value = SimpleNamespace(now=10.0)
    monkeypatch.setattr(memory.time, "perf_counter", lambda: value.now)
    return value


def make_reader():
    reader = memory.EldenRingMemoryReader.__new__(memory.EldenRingMemoryReader)
    heap = Heap()
    reader.pm = heap
    reader.read_slot_character_pointer = lambda slot: heap.character
    for name in (
        "_slot_identities", "_stamina_debt_active", "_stamina_last_value",
        "_special_effect_entry_cache", "_special_effect_absent_checked_at",
    ):
        setattr(reader, name, {})
    return reader, heap


def read(reader, *effects, errors=None):
    return reader.read_slot_special_effects(0, effects, read_errors=errors)


@pytest.mark.parametrize("effect,remaining,duration", [(FIRE, 25.599, 40.0), (ROLL, 0.0, 0.0)])
def test_detached_node_with_unchanged_id_and_timers_is_absent_immediately(clock, effect, remaining, duration):
    reader, heap = make_reader()
    old = heap.node(0x10000, effect, remaining, duration)
    heap.head = old
    assert read(reader, effect)[effect] == (True, True, remaining, duration)
    heap.head = 0
    clock.now += 0.001
    assert read(reader, effect)[effect] == ABSENT
    assert heap.nodes[old]["id"] == effect  # Old allocation is still readable.
    assert heap.nodes[old]["remaining"] == remaining
    assert (0, effect) not in reader._special_effect_entry_cache
    assert heap.calls["head"] == 2


def test_same_id_new_node_replaces_old_node_and_timer_without_ttl(clock):
    reader, heap = make_reader()
    old = heap.node(0x10000, FIRE, 25.599, 40.0)
    heap.head = old
    read(reader, FIRE)
    new = heap.node(0x20000, FIRE, 39.9, 40.0)
    heap.head = new
    assert read(reader, FIRE)[FIRE] == (True, True, 39.9, 40.0)
    assert reader._special_effect_entry_cache[(0, FIRE)] == new
    assert heap.nodes[old]["remaining"] == 25.599
    assert heap.calls["head"] == 2


def test_new_effect_is_seen_immediately_after_observed_absence(clock):
    reader, heap = make_reader()
    assert read(reader, FIRE)[FIRE] == ABSENT
    heap.head = heap.node(0x10000, FIRE, 40.0, 40.0)
    # Even at the exact same wall-clock value, absence is freshly checked.
    assert read(reader, FIRE)[FIRE] == (True, True, 40.0, 40.0)
    assert (0, FIRE) not in reader._special_effect_absent_checked_at
    assert heap.calls["head"] == 2


def test_all_requested_effects_share_one_current_scan_on_every_call(clock):
    reader, heap = make_reader()
    roll = heap.node(0x20000, ROLL)
    fire = heap.node(0x10000, FIRE, 39.9, 40.0, following=roll)
    heap.head = fire
    for remaining in (39.9, 39.8, 39.7):
        heap.nodes[fire]["remaining"] = remaining
        result = read(reader, FIRE, ROLL, ENDURE, FIRE)
        assert result == {
            FIRE: (True, True, remaining, 40.0),
            ROLL: (True, True, 0.0, 0.0),
            ENDURE: ABSENT,
        }
    assert heap.calls["head"] == 3
    assert heap.calls["id"] == 6
    assert heap.calls["next"] == 6


@pytest.mark.parametrize("kind", ["identity", "character"])
def test_actor_change_clears_all_old_slot_results_but_preserves_other_slots(clock, kind):
    reader, heap = make_reader()
    heap.head = heap.node(0x10000, FIRE, 25.599, 40.0)
    read(reader, FIRE, ROLL)
    reader._special_effect_entry_cache[(0, ENDURE)] = 0x80000
    reader._special_effect_entry_cache[(1, FIRE)] = 0x90000
    reader._special_effect_absent_checked_at[(1, ROLL)] = 1.0
    heap.head = 0
    if kind == "identity":
        heap.identity += 1
    else:
        heap.character = 0x2000
    assert read(reader, FIRE)[FIRE] == ABSENT
    assert reader._special_effect_entry_cache == {(1, FIRE): 0x90000}
    assert (0, ROLL) not in reader._special_effect_absent_checked_at
    assert reader._special_effect_absent_checked_at[(1, ROLL)] == 1.0


def test_unavailable_actor_is_unknown_and_invalidates_old_slot_results(clock):
    reader, heap = make_reader()
    heap.head = heap.node(0x10000, FIRE, 25.599, 40.0)
    read(reader, FIRE)

    def unavailable(slot):
        raise OSError("actor unavailable")

    reader.read_slot_character_pointer = unavailable
    errors = {}
    assert read(reader, FIRE, ROLL, errors=errors) == {FIRE: UNKNOWN, ROLL: UNKNOWN}
    assert not reader._special_effect_entry_cache
    assert not reader._special_effect_absent_checked_at
    assert set(errors) == {f"special_effect_{FIRE}", f"special_effect_{ROLL}"}


@pytest.mark.parametrize("fault", ["cycle", "read", "limit"])
def test_incomplete_scan_does_not_reuse_cached_presence_or_claim_absence(clock, fault):
    reader, heap = make_reader()
    heap.head = heap.node(0x10000, FIRE, 25.599, 40.0)
    read(reader, FIRE)
    if fault == "read":
        heap.fail_head = True
    elif fault == "cycle":
        heap.head = heap.node(0x20000, 999, following=0x20000)
    else:
        addresses = [0x20000 + i * 0x100 for i in range(memory.SPECIAL_EFFECT_MAX_ENTRIES + 1)]
        for address, following in zip(addresses, addresses[1:]):
            heap.node(address, 999, following=following)
        heap.node(addresses[-1], 999)
        heap.head = addresses[0]
    errors = {}
    assert read(reader, FIRE, errors=errors)[FIRE] == UNKNOWN
    assert f"special_effect_{FIRE}" in errors
    assert not reader._special_effect_entry_cache
    assert not reader._special_effect_absent_checked_at
    assert read(reader, FIRE)[FIRE] == UNKNOWN
    assert heap.calls["head"] == 3


def test_effect_found_before_cycle_remains_observed_but_other_effect_unknown(clock):
    reader, heap = make_reader()
    heap.head = heap.node(0x10000, ROLL, following=0x10000)
    errors = {}
    assert read(reader, ROLL, FIRE, errors=errors) == {
        ROLL: (True, True, 0.0, 0.0), FIRE: UNKNOWN,
    }
    assert set(errors) == {f"special_effect_{FIRE}"}


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_current_node_nonfinite_timer_is_unknown_and_not_cached(clock, invalid):
    reader, heap = make_reader()
    heap.head = heap.node(0x10000, FIRE, 25.599, 40.0)
    read(reader, FIRE)
    heap.nodes[heap.head]["remaining"] = invalid
    assert read(reader, FIRE)[FIRE] == UNKNOWN
    assert not reader._special_effect_entry_cache
    assert not reader._special_effect_absent_checked_at


def test_empty_request_does_not_read_memory():
    reader, heap = make_reader()
    reader.read_slot_character_pointer = lambda slot: pytest.fail("unexpected read")
    assert read(reader) == {}
    assert not heap.calls
