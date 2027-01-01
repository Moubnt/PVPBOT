import pytest

from pvpbot2.hp_micro import HPHistory


def row(at,self_hp=100,enemy_hp=100,*,sequence=None,enemy_id=22,enemy_max=100,valid=True):
    return dict(at=at,sequence=int(at*10000) if sequence is None else sequence,slots=[
        dict(hp=self_hp,max_hp=100,identity=11,valid=True,read_at=at),
        dict(hp=enemy_hp,max_hp=enemy_max,identity=enemy_id,valid=valid,read_at=at)])


def history(*rows):
    result=HPHistory()
    for value in rows:result.append(value)
    return result


def test_zero_then_mod_heal_are_distinct_actual_events():
    ledger=history(row(1),row(1.005,enemy_hp=0),row(1.010),row(1.015))
    result=ledger.interval(1,1.012)
    assert result['complete']
    assert [(e['old'],e['new'],e['kind']) for e in result['events']]==[(100,0,'damage'),(0,100,'healing')]
    assert result['zero_hp_observed_actors']==['enemy']
    assert result['start']['enemy']['hp']==result['end']['enemy']['hp']==100


def test_same_hp_does_not_invent_unobserved_zero():
    result=history(row(1),row(1.005),row(1.010)).interval(1,1.007)
    assert result['complete'] and result['events']==[] and result['zero_hp_observed_actors']==[]


def test_events_are_half_open_and_next_start_equals_previous_end():
    ledger=history(row(1),row(1.005,enemy_hp=70),row(1.010,enemy_hp=30),row(1.015,enemy_hp=30))
    a=ledger.interval(1,1.005);b=ledger.interval(1.005,1.012)
    assert a['complete'] and b['complete']
    assert [e['new'] for e in a['events']]==[70]
    assert [e['new'] for e in b['events']]==[30]
    assert a['end']==b['start']
    assert a['events'][0]['event_seq']!=b['events'][0]['event_seq']


def test_invalid_read_and_identity_max_change_never_become_damage():
    for changed in (row(1.005,enemy_hp=0,valid=False),row(1.005,enemy_hp=0,enemy_id=33),
                    row(1.005,enemy_hp=0,enemy_max=200)):
        result=history(row(1),changed,row(1.010)).interval(1,1.007)
        assert not result['complete'] and not result['events'] and result['invalid_ranges']


def test_gap_is_incomplete_and_diagnostic_event_not_reliable():
    result=history(row(1),row(1.030,enemy_hp=0),row(1.035)).interval(1,1.032)
    assert not result['complete'] and result['max_gap_s']>.02
    assert not result['events'][0]['reliable_interval']


def test_first_baseline_retains_end_but_no_past_events():
    result=history(row(1),row(1.005,enemy_hp=70),row(1.010,enemy_hp=70)).interval(None,1.007)
    assert not result['complete'] and result['end']['self']['valid']
    assert result['events']==[]


def test_watermark_prevents_unpublished_boundary_event_loss():
    ledger=history(row(1),row(1.005,enemy_hp=70))
    result=ledger.interval(1,1.007)
    assert not result['complete'] and 'publication_watermark_not_past_control_end' in result['reasons']
    ledger.append(row(1.010,enemy_hp=30))
    result=ledger.interval(1,1.007)
    assert result['complete'] and [e['new'] for e in result['events']]==[70]


def test_dual_actor_same_batch_has_distinct_event_ids_and_order():
    result=history(row(1),row(1.005,self_hp=50,enemy_hp=70),row(1.010)).interval(1,1.007)
    a,b=result['events']
    assert a['at']==b['at'] and a['actor']=='self' and b['actor']=='enemy'
    assert a['event_seq']<b['event_seq']


def test_backwards_micro_time_rejected():
    ledger=history(row(1))
    with pytest.raises(ValueError):ledger.append(row(1))
