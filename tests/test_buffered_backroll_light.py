from pvpbot2.backroll_light import BackrollLight,BufferedLightConfirmation,SOURCE,TARGET,VERSION
from pvpbot2.observation_runtime import ControlObservation


def frame(t,body,phase=.35):
    return dict(slots=[dict(local_id=4,hp=100,valid=True,animation_clock_observed=True,animation_clock_status='observed',
        sample_ended=t,animation_speed=1.,animation_internal_id=body,animation_elapsed_seconds=phase,animation_duration_seconds=2.)],
        read_ended=t,external_gap=False)


def test_current_life_setup_and_all_reachable_movement_pairs_required():
    buffer=BackrollLight.__new__(BackrollLight);buffer.reset();buffer.evidence=['evidence.json'];buffer.version=VERSION
    buffer.ranges={(('s','space'),direction,0):(.33,.37,.36) for direction in (0,3,6,7)}
    control=ControlObservation(held_keys=frozenset(('s','space')),held_keys_observed=True,control_available=True,
                               pending_observed=True)
    window={'reason':'cancel_window_too_early'}
    buffer.observe(frame(1.,SOURCE),control,'one',window);assert buffer.proof is None
    for n,body in enumerate((884040001,27032000,SOURCE),2):buffer.observe(frame(float(n),body),control,'one',window)
    mask=[i in (0,3,6,7,9,12,14) for i in range(28)]
    assert buffer.binding().animation_id==TARGET and buffer.covers_mask(mask)
    mask[11]=True
    assert not buffer.covers_mask(mask)
    buffer.observe(frame(6.,SOURCE),control,'two',window);assert buffer.proof is None


def test_buffered_timeout_only_applies_to_this_source_and_hurt_interrupts_immediately():
    tracker=BufferedLightConfirmation({TARGET},{SOURCE},{5000},timeout_s=.25)
    tracker.buffered_source=dict(sampled_at=1.,confirmation_timeout_s=.43)
    start=tracker.submit('roll-counter',2,frame(1.,SOURCE)['slots'][0],1.,1.01,TARGET)
    assert start['deadline_at']==1.44 and tracker.timeout_s==.25
    assert tracker.observe(frame(1.29,SOURCE,.62)['slots'][0],1.29)==[]
    hit,=tracker.observe(frame(1.31,5000,.01)['slots'][0],1.31)
    assert hit['status']=='interrupted_before_confirmation'
    normal=tracker.submit('standing',2,frame(2.,10000000)['slots'][0],2.,2.,None)
    assert normal['deadline_at']==2.25
