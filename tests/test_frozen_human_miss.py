"""Device-free late-decision tests using the real D ledger and fake controllers."""
import sys
import json
from types import SimpleNamespace
from threading import Condition, Event
from unittest.mock import patch

import numpy as np
import pytest

from pvpbot2.boundary_ppo import ExternalInterruption
from pvpbot2.frame_data import FrameData
from pvpbot2.live_io import LiveSampler
from scripts.train_live import frozen_human_handoff_enabled
from scripts.desk.frozen_human_host_values import _verified_misses, _exclude_miss
from tests import test_full_pvp_env as fx
from tests.test_sampler_timing import FakeReader


def test_only_explicit_frozen_human_play():
    args = dict(mode='evaluate', stage='D_pvp', opponent_styles=['human335_v1'],
                eval_policies=['model'], live_human_ppo=False)
    env = {'PVPBOT2_HUMAN_SAMPLE_HANDOFF':'1'}
    assert frozen_human_handoff_enabled(SimpleNamespace(**args), env)
    assert not frozen_human_handoff_enabled(SimpleNamespace(**args), {})
    for change in (dict(mode='train'), dict(live_human_ppo=True), dict(stage='A_roll'),
                   dict(opponent_styles=['frozen_model']), dict(eval_policies=['model','random'])):
        assert not frozen_human_handoff_enabled(SimpleNamespace(**(args | change)), env)


def test_primary_cutoff_precedes_publication(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'pvpbot.memory.elden_ring',
                        SimpleNamespace(EldenRingMemoryReader=lambda **kwargs: FakeReader()))
    monkeypatch.setenv('PVPBOT2_HUMAN_SAMPLE_HANDOFF','1')
    hold, release = Event(), Event()
    def snapshot():
        if sampler.rows == 1:
            hold.set()
            assert release.wait(2.)
        return {}
    sampler = LiveSampler(tmp_path/'learner', hp_micro=False, input_snapshot=snapshot)
    assert sampler.human_handoff and not sampler.track_human_dispatch
    sampler.track_human_dispatch = True
    try:
        first = sampler.start()
        assert hold.wait(1.) and sampler.latest['sequence']==first['sequence']==0
        seq, ended, checked = sampler.human_dispatch_cutoff(0)
        assert seq==1 and first['read_ended']<ended<=checked
        release.set()
        next_row = sampler.wait_next(0)
        assert next_row['sequence']==seq and next_row['read_ended']==ended
    finally:
        release.set()
        sampler.close()


@pytest.fixture(scope='module')
def frames():
    return FrameData.load()


@pytest.fixture
def make(frames):
    harness = fx.FullPVPTests()
    harness.frames = frames
    def create(source):
        b = harness.backend(source, opponent_styles=('human335_v1',))
        b.opponent_style = 'human335_v1'
        b.ledger.frozen_human_handoff = b.frozen_human_handoff = True
        sampler = b.local.sampler = LiveSampler.__new__(LiveSampler)
        sampler.condition = Condition()
        sampler.stop_event = Event()
        sampler.human_handoff = True
        sampler.error = None
        sampler.latest = source[0]
        return b
    yield create
    harness.doCleanups()


def advance(b, source, *, late=True, action=(0,0,2), offset=.0047, checked=.007):
    sampler = b.local.sampler
    index = b.local.row['sequence']
    sampler.rows = index + int(late)
    sampler.latest = source[index]  # serialization / HP interval still pending
    ts = source[sampler.rows]['read_ended']
    mask = b.action_masks()
    b.record_policy_sample(np.array(action), -.7, .1, mask, 'frozen', ts + offset)
    with patch('pvpbot2.live_io.time', SimpleNamespace(perf_counter=lambda:ts)):
        sampler._finish_human_read()
    with patch('pvpbot2.live_io.time', SimpleNamespace(perf_counter=lambda:ts+checked)):
        return b.step(np.array(action))


@pytest.mark.parametrize('third_late', [False, True])
def test_pair_of_minor_misses_on_30hz_human_recording(make,third_late):
    # The two actual intervals immediately before the 2nd human bout stopped.
    from scripts.desk.frozen_human_host_values import _check_miss_pair
    from pvpbot2.trajectory import short_miss_pair
    times = [.011, .0446113, .0779503] + [.0779503+i/30 for i in range(1,13)]
    build = fx.sample
    with patch.object(fx, 'sample', lambda hist,at,prev,number:
                      build(hist,times[number],times[number-1] if number else None,number=number)):
        source=fx.rows({4:(82,14),12:(82,9)},enemy_death=None)
    b=make(source)
    b.ledger.allow_short_miss_pair=True
    advance(b,source,offset=.0006962,checked=.0022696)
    advance(b,source,offset=.0003332,checked=.0012468)
    assert not b.local.runtime.submissions and not b.ledger.closed and b.active
    assert b.episode_stats['damage_taken']==18 and b.episode_stats['damage_dealt']==5
    first,second=b.ledger.transitions
    assert not first.trainable and not second.trainable and first.reward==pytest.approx(-.18)
    assert second.reward==pytest.approx(.05)
    assert not short_miss_pair(first.frozen_human_miss,second.frozen_human_miss,0.,.081)
    from dataclasses import replace
    slow=replace(second.frozen_human_miss,checked_at=second.after.sampled_at+.0041)
    assert not short_miss_pair(first.frozen_human_miss,slow,0.,.066)
    config={'frozen_human_handoff':dict(consecutive_misses_allowed=2,short_miss_pair=dict(max_late_s=.004,max_span_s=.080))}
    _check_miss_pair(config,first.to_dict(),second.to_dict())
    if third_late:
        with pytest.raises(ExternalInterruption,match='consecutive_frozen_human_miss'):
            advance(b,source,offset=.0003,checked=.001)
        assert b.ledger.closed and not b.local.runtime.submissions
    else:
        advance(b,source,late=False,action=(0,0,0))
        assert len(b.local.runtime.submissions)==1 and b.ledger.transitions[-1].trainable


@pytest.mark.parametrize('offset', [.0007, .0047, .0057, -.001])
def test_cancel_before_dispatch_preserves_hp_and_next_action(make,offset):
    source = fx.rows({5:(75,14),15:(75,9)}, enemy_death=None)
    b = make(source)
    result = advance(b,source,offset=offset)
    missed = b.ledger.transitions[-1]
    assert missed.action.sampled_at == source[1]['read_ended'] + offset
    assert missed.action.sampled_action == (0,0,2) and missed.action.log_probability == -.7
    assert not missed.trainable and missed.interruption_reason is None and not missed.truncated
    assert result.info['frozen_human_miss'] and missed.to_dict()['frozen_human_miss']['actual_request_submitted'] is False
    assert missed.hp_events[0].scope=='combat' and result.reward==pytest.approx(-.25)
    assert not b.local.runtime.submissions and not b.ledger.closed and b.active
    assert b.episode_stats['light_requests']==0
    assert b.current.sampled_at==source[1]['read_ended']
    second = advance(b,source,late=False,action=(0,0,0))
    assert second.reward==pytest.approx(.05)
    assert b.ledger.transitions[-1].trainable and 'frozen_human_miss' not in b.ledger.transitions[-1].to_dict()
    assert len(b.local.runtime.submissions)==1 and b.local.runtime.submissions[0].tactic==0
    assert b.local.strict_reads==[True,True] and b.episode_stats['damage_taken']==25
    assert b.episode_stats['damage_dealt']==5 and b.episode_stats['frozen_human_misses']==1
    advance(b,source)
    assert b.episode_stats['frozen_human_misses']==2 and len(b.local.runtime.submissions)==1


def test_stale_roll_is_not_a_request(make):
    source = fx.rows(enemy_death=None)
    b = make(source)
    from dataclasses import replace
    b.ledger.reward_config = replace(b.ledger.reward_config,roll_request_cost=.01)
    assert advance(b,source,action=(0,0,1)).reward==0
    assert b._roll_input_commitment is None and not b.local.runtime.submissions
    assert not b.episode_stats['roll_requests']


def test_stale_choice_on_death_still_finishes_original_life_once(make):
    source = fx.rows({5:(100,0),6:(100,100),15:(60,80)})
    b = make(source)
    first = advance(b,source)
    assert not first.terminated and first.reward==pytest.approx(.14)
    assert b.ledger.draining and not b.local.runtime.submissions
    b.partner.written()
    harness = fx.FullPVPTests()
    assert harness.step(b).reward == pytest.approx(-.4)
    for _ in range(3):
        assert not harness.step(b).terminated
    b.partner.publish(b.current.sampled_at-.001)
    result = harness.step(b)
    if not result.terminated:
        result = harness.step(b)
    assert result.terminated and result.info['outcome']=='win'
    assert len(b.episodes)==1 and b.episodes[0]['final_receipt_id']
    assert b.episodes[0]['damage_taken']==40 and b.episodes[0]['damage_dealt']==14
    assert b.episodes[0]['frozen_human_misses']==1 and b.episodes[0]['steps']==len(b.ledger.transitions)
    assert not b.local.runtime.submissions


def test_two_consecutive_misses_stop(make):
    source = fx.rows(enemy_death=None)
    b = make(source)
    advance(b,source)
    with pytest.raises(ExternalInterruption,match='consecutive_frozen_human_miss'):
        advance(b,source)
    assert not b.local.runtime.submissions and b.local.stop_reason and b.ledger.closed
    assert not b.episodes and b.ledger.transitions[-1].reward is None


def test_unsubmitted_proposals_excluded_from_offline_host_view(make,tmp_path):
    source = fx.rows(enemy_death=None)
    b = make(source)
    advance(b,source)
    record = b.ledger.transitions[-1].to_dict()
    record = json.loads(json.dumps(record))
    aid = record['action']['action_id']
    config = dict(frozen_human_handoff=dict(version='drop_unsubmitted_adjacent_v1'),
                  arguments=dict(mode='evaluate', stage='D_pvp', opponent_styles=['human335_v1'],
                                 eval_policies=['model'],live_human_ppo=False))
    (tmp_path/'learner').mkdir()
    events = [e for e in b.events if e['event']=='frozen_human_missed_decision']
    assert len(events)==1
    (tmp_path/'events.jsonl').write_text(json.dumps(events[0])+'\n',encoding='utf8')
    inputs = tmp_path/'learner/input_events.jsonl'
    inputs.write_text('',encoding='utf8')
    notices = _verified_misses(tmp_path,config,[b.episode_stats],{})
    assert _exclude_miss(record,notices,.075) and not notices
    with pytest.raises(ValueError,match='unverified transition'):
        _exclude_miss(record,notices,.075)
    with pytest.raises(ValueError,match='dispatch evidence'):
        _verified_misses(tmp_path,config,[b.episode_stats],{aid:()})
    inputs.write_text(json.dumps(dict(event='action_sampled',request=dict(request_id=aid)))+'\n',
                      encoding='utf8')
    with pytest.raises(ValueError,match='input queue'):
        _verified_misses(tmp_path,config,[b.episode_stats],{})


@pytest.mark.parametrize('fault',['gap','sequence','micro','runtime','stop','mode','wrong_proof'])
def test_no_recovery_from_other_faults(make,fault):
    source = fx.rows(enemy_death=None)
    b = make(source)
    if fault=='gap':
        source[1]['external_gap']=True
    if fault=='sequence':
        source[1]['sequence']+=1
    if fault=='micro':
        source[1]['hp_micro']['complete']=False
    if fault=='runtime':
        b.local.sampler.error='sample_failed'
    if fault=='stop':
        b.local.sampler.stop_event.set()
    if fault=='mode':
        b.opponent_style='pressure'
    if fault=='wrong_proof':
        b.ledger.frozen_human_handoff=False
    with pytest.raises((ExternalInterruption,RuntimeError)):
        advance(b,source)
    assert not b.local.runtime.submissions and b.local.stop_reason and not b.episodes


def _v2_config():
    from pvpbot2.trajectory import HUMAN_DROP_V2, human_drop_v2_limits
    return dict(frozen_human_handoff=dict(version=HUMAN_DROP_V2, mode='frozen_human_evaluation',
                missed_decision_trainable=False, replay_expired_action=False, consecutive_misses_allowed=2,
                short_miss_pair=human_drop_v2_limits()),
                arguments=dict(mode='evaluate', stage='D_pvp', opponent_styles=['human335_v1'],
                               eval_policies=['model'], live_human_ppo=False, control_period_seconds=1/30))


def _v2226_source():
    # Trial 3 of human2226_normal_a2226, seq 5006, 5007, 5008. Rebase to
    # fixture time while keeping the original read and decision intervals.
    times = [.011 + (x - 1721992.8085175) for x in (1721992.8085175,1721992.8508409,1721992.8823952)]
    times += [times[-1]+i/30 for i in range(1,13)]
    build = fx.sample
    with patch.object(fx, 'sample', lambda hist,at,prev,number:
                      build(hist,times[number],times[number-1] if number else None,number=number)):
        return fx.rows({5:(82,14),13:(82,9)},enemy_death=None)


@pytest.mark.parametrize('fault', ['ok','third','legacy','bad_hp','gap','stop','too_late','over_span'])
def test_v2226_two_expired_proposals_recover_30hz_only(make, tmp_path, fault):
    from scripts.desk.frozen_human_host_values import _check_miss_pair
    source = _v2226_source()
    b = make(source)
    b.ledger.max_gap_s = .05
    b.ledger.allow_short_miss_pair = True
    b.ledger.frozen_human_pair_v2 = fault != 'legacy'
    advance(b,source,action=(4,0,0),offset=.0039934,checked=.0074385)
    if fault == 'bad_hp':
        source[2]['hp_micro']['complete'] = False
    if fault == 'gap':
        source[2]['external_gap'] = True
    if fault == 'stop':
        b.local.sampler.stop_event.set()
    def second():
        checked = {'too_late':.034,'over_span':.0262}.get(fault,.0194703)
        return advance(b,source,action=(0,0,0),offset=.0172915,checked=checked)
    if fault not in ('ok','third'):
        with pytest.raises((ExternalInterruption,RuntimeError)):
            second()
        assert b.local.stop_reason and not b.local.runtime.submissions
        return
    second()
    assert b.active and not b.ledger.closed and not b.local.runtime.submissions
    assert b.episode_stats['damage_taken']==18 and b.episode_stats['damage_dealt']==5
    first,second_t=b.ledger.transitions
    assert not first.trainable and not second_t.trainable
    assert b.current.sampled_at == source[2]['read_ended']
    if fault == 'third':
        with pytest.raises(ExternalInterruption,match='consecutive_frozen_human_miss'):
            advance(b,source,offset=.0002,checked=.001)
        assert b.ledger.closed and not b.local.runtime.submissions and b.local.stop_reason
        return
    a,c=json.loads(json.dumps([first.to_dict(),second_t.to_dict()]))
    config=_v2_config()
    _check_miss_pair(config,a,c)
    (tmp_path/'learner').mkdir()
    (tmp_path/'learner/input_events.jsonl').write_text('',encoding='utf8')
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in b.events
        if e['event']=='frozen_human_missed_decision'),encoding='utf8')
    notices=_verified_misses(tmp_path,config,[b.episode_stats],{})
    assert all(_exclude_miss(x,notices,.05) for x in (a,c)) and not notices
    for bad in (dict(control_period_seconds=.05),dict(mode='train'),dict(live_human_ppo=True),
                dict(opponent_styles=['frozen_model'])):
        with pytest.raises(ValueError):
            _check_miss_pair(dict(config,arguments=config['arguments']|bad),a,c)
    legacy=dict(version='drop_unsubmitted_adjacent_v1',consecutive_misses_allowed=2,
                short_miss_pair={'max_late_s':.004,'max_span_s':.080})
    with pytest.raises(ValueError):
        _check_miss_pair(dict(frozen_human_handoff=legacy),a,c)
    advance(b,source,late=False,action=(0,0,0))
    assert len(b.local.runtime.submissions)==1 and b.ledger.transitions[-1].trainable
