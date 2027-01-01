"""No devices: a focus-delayed publication is not a new probe baseline."""
from copy import deepcopy

from scripts.p0_worker import probe_baseline_reasons


def row(start=10.01,end=10.011,*,gap=False):
    return dict(monotonic=start,read_ended=end,external_gap=gap,
                slots=[dict(valid=True,read_started=start),dict(valid=True,read_started=start+.0004)])


def test_focus_delayed_publication_is_rejected_despite_being_fresh():
    # Real incident: seq11 read ends before focus finishes; snapshot publishes
    # it later. Its own preceding interval is normal, so gap alone misses this.
    value=row(20096.724825,20096.7254515)
    assert probe_baseline_reasons(value,focus_completed_at=20096.775,now=20096.78)==[
        'read_started_before_focus_completed_or_unknown']


def test_post_focus_gap_is_rejected_then_next_continuous_row_is_accepted():
    assert probe_baseline_reasons(row(gap=True),focus_completed_at=10,now=10.02)==[
        'external_observation_gap_or_unknown']
    assert probe_baseline_reasons(row(10.06,10.061),focus_completed_at=10,now=10.065)==[]


def test_uses_real_start_fields_and_rejects_missing_or_older_slot_start():
    value=row()
    assert 'read_started' not in value
    assert probe_baseline_reasons(value,focus_completed_at=10,now=10.02)==[]
    for at in (None,9.99):
        mixed=deepcopy(value);mixed['slots'][1]['read_started']=at
        assert 'read_started_before_focus_completed_or_unknown' in probe_baseline_reasons(
            mixed,focus_completed_at=10,now=10.02)


def test_stale_and_invalid_pair_still_rejected():
    value=row();value['slots'][1]['valid']=False
    assert probe_baseline_reasons(value,focus_completed_at=10,now=10.2)==[
        'invalid_pair','stale_or_invalid_observation_time']
