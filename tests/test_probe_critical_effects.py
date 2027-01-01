"""Pure mock memory only; never enumerate processes, load GPU, or send inputs."""
import json
import struct
import pytest
from scripts import probe_critical_effects as probe


class Memory:
    def __init__(self, ids=(350502, 1661)):
        self.pm = self
        self.reads = []
        self.closed = False
        self.probe_version = {'fake_only': True}
        self.ids = ids
        self.character = 0x20000
        self.component = 0x30000
        self.identity = 42
        self.cycle = False
        self.fail = False
        self.change_second = False
        self.node_reads = 0
        self.invalid_owner = False
        self.invalid_timer = False
        self.close_fails = False
        self.shift_identity = False
        self.identity_reads = 0

    def read_slot_character_pointer(self, slot):
        return self.character + slot * 0x1000

    def read_ulonglong(self, address):
        if address in (0x20008, 0x21008):
            self.identity_reads += 1
            return self.identity + int(self.shift_identity and self.identity_reads > 1)
        if address in (0x20178, 0x21178):
            return self.component + (address - 0x20178)
        if address in (0x30008, 0x31008):
            return 0x50000 if self.ids else 0
        if address in (0x30010, 0x31010):
            return self.character + (address - 0x30010) + int(self.invalid_owner)*8
        raise AssertionError(f'unexpected pointer read {address:x}')

    def read_bytes(self, address, size):
        self.reads.append((address, size))
        if self.fail:
            raise OSError('mock read failure')
        index, offset = divmod(address - 0x50000, 0x100)
        if offset == 0:
            self.node_reads += 1
            raw = bytearray(0x40)
            effect = self.ids[index]
            if self.change_second and self.node_reads > len(self.ids):
                effect += 1
            struct.pack_into('<Qi', raw, 0, 0x90000, effect)
            following = 0x50000 + (index + 1) * 0x100 if index + 1 < len(self.ids) else 0
            if self.cycle and index == len(self.ids)-1:
                following = 0x50000
            struct.pack_into('<QQ', raw, 0x30, following, 0 if index == 0 else address-0x100)
            assert size == 0x40
            return bytes(raw)
        if offset == 0x40:
            assert size == 16
            return struct.pack('<4f', -1, -2, float('nan') if self.invalid_timer else 1, 0)
        raise AssertionError(f'unexpected bytes read {address:x}')

    def close(self):
        self.closed = True
        if self.close_fails:
            raise OSError('mock close failure')


class FakeClock:
    def __init__(self): self.now = 0.0
    def __call__(self): return self.now
    def sleep(self, value): self.now += value


def test_default_never_attaches(monkeypatch, capsys):
    monkeypatch.setattr(probe, 'make_reader', lambda: pytest.fail('no attachment'))
    assert probe.main([]) == 0
    assert json.loads(capsys.readouterr().out)['process_attached'] is False


@pytest.mark.parametrize('value', ['nan', 'inf', '-1', '61'])
def test_invalid_duration_never_attaches(value, monkeypatch):
    monkeypatch.setattr(probe, 'make_reader', lambda: pytest.fail('no attachment'))
    with pytest.raises(SystemExit): probe.main([f'--seconds={value}'])


def test_two_full_walks_preserve_negative_raw_and_duplicate_instances():
    reader = Memory(ids=(350502, 350502, 99999))
    row = probe.read_slot(reader, 0)
    assert row['valid'] and row['complete_traversal'] and row['complete_for_local_absence']
    assert reader.node_reads == 6  # includes unrequested tail even when every requested hit is already known
    hit = row['targets']['350502']
    assert hit['present'] and len(hit['occurrences']) == 4
    assert hit['occurrences'][0]['lifetime']['removal_timer']['value'] == -1
    assert hit['occurrences'][0]['lifetime']['unknown_removal_timer']['value'] == -2
    assert row['targets']['20382302']['present'] is False
    assert not row['cache_used']


def test_empty_null_head_is_fresh_absence_and_null_component_is_unknown():
    row = probe.read_slot(Memory(ids=()), 0)
    assert row['valid'] and all(t['present'] is False for t in row['targets'].values())
    reader = Memory(ids=())
    reader.component = 0
    row = probe.read_slot(reader, 0)
    assert not row['valid'] and all(t['present'] is None for t in row['targets'].values())


@pytest.mark.parametrize('problem', ['cycle', 'fail', 'invalid_owner', 'change_second', 'shift_identity'])
def test_structural_failure_never_invents_absence(problem):
    reader = Memory()
    setattr(reader, problem, True)
    row = probe.read_slot(reader, 0)
    assert not row['valid'] and not row['complete_for_local_absence']
    assert all(t['present'] is None for t in row['targets'].values())


def test_cap_before_null_and_expired_deadline_are_unknown():
    for options in ({'max_nodes': 1}, {'deadline': -1}):
        row = probe.read_slot(Memory(), 0, **options)
        assert not row['complete_traversal'] and not row['valid']


def test_nonfinite_lifetime_preserves_bits_without_json_nan():
    reader = Memory()
    reader.invalid_timer = True
    row = probe.read_slot(reader, 0)
    assert not row['valid'] and row['complete_traversal']
    node = row['targets']['350502']['occurrences'][0]
    assert node['lifetime']['duration']['value'] is None
    assert node['lifetime']['duration']['raw_hex']
    json.dumps(row, allow_nan=False)


def test_both_slots_local_reads_and_shutdown(tmp_path):
    reader, clock = Memory(), FakeClock()
    result = probe.run_probe(seconds=.11, output=tmp_path, reader_factory=lambda: reader,
                             clock=clock, sleeper=clock.sleep)
    assert result['status'] == 'read_completed' and result['samples'] == 3
    assert result['handle_closed'] and reader.closed
    raw = [json.loads(s) for s in (tmp_path/'raw.jsonl').read_text().splitlines()]
    assert [s['slot'] for s in raw[0]['slots']] == [0, 1]
    assert raw[0]['both_slots_atomic'] is False


def test_read_failure_still_closes_handle_and_close_failure_not_hidden(tmp_path):
    reader, clock = Memory(), FakeClock()
    reader.fail = True
    result = probe.run_probe(seconds=.01, output=tmp_path/'read', reader_factory=lambda: reader,
                             clock=clock, sleeper=clock.sleep)
    assert result['status'] == 'read_completed_no_valid_sample' and reader.closed
    reader, clock = Memory(), FakeClock()
    reader.close_fails = True
    result = probe.run_probe(seconds=.01, output=tmp_path/'close', reader_factory=lambda: reader,
                             clock=clock, sleeper=clock.sleep)
    assert result['status'] == 'close_failed' and result['handle_closed'] is False


def test_keyboard_interrupt_closes_handle_and_preserves_metadata(tmp_path):
    reader, clock = Memory(), FakeClock()
    def interrupt(_): raise KeyboardInterrupt
    result = probe.run_probe(seconds=.2, output=tmp_path, reader_factory=lambda: reader,
                             clock=clock, sleeper=interrupt)
    assert result['status'] == 'interrupted' and reader.closed


def test_existing_output_cannot_be_overwritten_or_attach(tmp_path):
    (tmp_path/'raw.jsonl').write_text('original')
    with pytest.raises(FileExistsError):
        probe.run_probe(seconds=.1, output=tmp_path, reader_factory=lambda: pytest.fail('must not attach'))
    assert (tmp_path/'raw.jsonl').read_text() == 'original'


def test_positive_duration_requires_output_before_attach(monkeypatch):
    monkeypatch.setattr(probe, 'make_reader', lambda: pytest.fail('must not attach'))
    with pytest.raises(SystemExit): probe.main(['--seconds=1'])


def test_constructor_failure_is_not_reported_as_successful_close(tmp_path):
    def fail(): raise OSError('mock constructor closed its own partial handle')
    result = probe.run_probe(seconds=1, output=tmp_path, reader_factory=fail)
    assert result['status'] == 'read_failed' and result['samples'] == 0
    assert result['process_attached'] is False and result['handle_closed'] is None
    assert json.loads((tmp_path/'metadata.json').read_text())['error'].startswith('OSError')


def test_invalid_slot_or_node_limit_never_reads():
    reader = Memory()
    for slot, limit in ((2, 128), (0, 0), (0, 129)):
        with pytest.raises(ValueError): probe.read_slot(reader, slot, max_nodes=limit)
    assert not reader.reads and reader.identity_reads == 0
