"""051 a1137/a1139: natural landing must not confirm another Heavy request."""
import json
from pathlib import Path
import pytest
from pvpbot2.frame_data import FrameData
from pvpbot2.full_tactic_contract import FullTacticTracker, evaluate_gates
from tests.test_full_tactic_contract import slot, inputs


@pytest.fixture(scope='module')
def frames():
    return FrameData.load()


@pytest.mark.parametrize('air',(27033230,27033240,27033250))
def test_air_heavy_unknown_rightattack_does_not_permit_a_second_heavy(frames,air):
    proof=evaluate_gates(frames,slot(air,.016667),100.,inputs(('heavy',)))
    for name in ('heavy_tap','heavy_hold'):
        assert not proof['actions'][name]['allowed']
        assert proof['actions'][name]['status']=='unknown'
        assert proof['actions'][name]['original_reason']=='cancel_track_unknown_preserve_existing_mask'
    assert proof['actions']['heavy_release']['allowed']
    # No blanket prohibition of other actions/unknown sources is introduced.
    assert proof['actions']['light']['allowed']
    assert proof['actions']['light']['status']=='unknown'


@pytest.mark.parametrize('jump',(10202000,10202021,10202030))
def test_initial_jump_still_opens_heavy_at_known_cancel_lead(frames,jump):
    proof=evaluate_gates(frames,slot(jump,1/6),100.,inputs())
    assert proof['actions']['heavy_tap']['allowed']
    assert proof['actions']['heavy_tap']['reason']=='cancel_window_within_request_lead'


@pytest.mark.parametrize('identity,start',[(27033270,37/30),(27033271,19/30)])
def test_known_landing_and_recovery_attack_cancel_windows_are_preserved(frames,identity,start):
    early=evaluate_gates(frames,slot(identity,start-.1),100.,inputs())
    allowed=evaluate_gates(frames,slot(identity,start-.04),100.,inputs())
    assert not early['actions']['heavy_tap']['allowed']
    assert allowed['actions']['heavy_tap']['allowed']


def test_other_unknown_sources_and_known_air_override_are_unchanged(frames):
    unknown=evaluate_gates(frames,slot(99999999,.01),100.,inputs())
    assert unknown['actions']['heavy_tap']['allowed']
    class KnownWindow:
        def describe(self,*args):return frames.describe(27032000,0.)
    # If actual frame data establishes a cancel window, the finite unknown rule
    # must not turn into a permanent ban on this identity.
    known=evaluate_gates(KnownWindow(),slot(27033240,17/30),100.,inputs())
    assert known['actions']['heavy_tap']['allowed']
    assert known['actions']['heavy_tap']['status']=='applicable'


def tracker():
    return FullTacticTracker({3:{'family':[27033230,27033240,27033250,27033270,27033271,27032500]},
                             4:{'family':[27033230,27033240,27033250,27033270,27033271,27032500]}},
                            hurt_animation_ids=[5001],timeout_s=2.)


@pytest.mark.parametrize('air',(27033230,27033240,27033250))
@pytest.mark.parametrize('tactic',(3,4))
def test_natural_landing_recovery_does_not_confirm_second_tap_or_hold(air,tactic):
    t=tracker();t.submit('extra',tactic,slot(air,.02,at=10.),10.)
    landing=t.observe(slot(27033270,.54,at=10.55),10.55,inputs())
    recovery=t.observe(slot(27033271,.02,at=10.60),10.60,inputs())
    assert [e['event'] for e in landing+recovery]==['full_tactic_natural_successor_ignored']*2
    assert t.pending_tactic==tactic
    timed=t.observe(slot(27033271,1.43,at=12.01),12.01,inputs())
    assert timed[-1]['event']=='full_tactic_timeout'
    assert not t.snapshot()['pending']


def test_real_051_endpoints_initial_heavy_confirmed_only_once(frames):
    # Exact recorded source/confirmation clocks, action IDs and submission times.
    evidence=json.loads((Path(__file__).parent/'fixtures/jump_heavy051_double_request.json').read_text(encoding='utf-8'))
    def actual(clock,phase_key):
        return slot(clock['animation_id'],clock[phase_key],at=clock['sample_ended'],duration=clock['duration_s'])
    t=tracker();first=evidence['initial'];second=evidence['duplicate']
    t.submit(first['action_id'],3,actual(first['source_clock'],'phase_s'),first['source_at'],submitted_at=first['submitted_at'])
    confirmed=t.observe(actual(first['result_clock'],'elapsed_s'),first['observed_at'],inputs())
    assert len(confirmed)==1 and confirmed[0]['event']=='attack_animation_confirmed'
    source=actual(second['source_clock'],'phase_s')
    assert not evaluate_gates(frames,source,second['source_at'],inputs())['actions']['heavy_tap']['allowed']
    # Defense in depth: direct caller injection of the formerly legal request
    # must still not turn the first attack's successor into a second success.
    t.submit(second['action_id'],3,source,second['source_at'],submitted_at=second['submitted_at'])
    ignored=t.observe(actual(second['result_clock'],'elapsed_s'),second['observed_at'],inputs())
    assert [e['event'] for e in ignored]==['full_tactic_natural_successor_ignored']
    assert t.pending_tactic==3


def test_hurt_unknown_clock_and_independent_new_animation_remain_distinct():
    t=tracker();t.submit('extra',3,slot(27033240,.02,at=10.),10.)
    bad=slot(27033270,.5,at=10.5);bad['animation_clock_observed']=False
    assert t.observe(bad,10.5,inputs())==[]
    hurt=t.observe(slot(5001,.01,at=10.55),10.55,inputs())
    assert hurt[-1]['event']=='full_tactic_interrupted'
    t=tracker();t.submit('extra',3,slot(27033240,.02,at=10.),10.)
    t.observe(slot(27033270,.5,at=10.5),10.5,inputs())
    genuine=t.observe(slot(27032500,.01,at=10.6),10.6,inputs())
    assert genuine[-1]['event']=='attack_animation_confirmed'
    assert t.observe(slot(27032500,.06,at=10.65),10.65,inputs())==[]


def test_same_id_restart_is_not_suppressed_as_natural_successor():
    t=tracker();t.submit('new-instance',3,slot(27033240,.5,at=10.),10.)
    events=t.observe(slot(27033240,.01,at=10.05),10.05,inputs())
    assert events[-1]['event']=='attack_animation_confirmed'
    assert events[-1]['onset_kind']=='same_id_phase_restart'


def test_landing_source_to_recovery_is_not_a_new_heavy():
    t=tracker();t.submit('landing-input',3,slot(27033270,.54,at=10.),10.)
    events=t.observe(slot(27033271,.01,at=10.05),10.05,inputs())
    assert events[-1]['event']=='full_tactic_natural_successor_ignored'
    assert t.snapshot()['pending']
