import copy
import json
from pathlib import Path
import pytest

from test_roll_timing_gate import slot, source, fake_frames, frames, NOW
from pvpbot2.roll_timing_gate import (
    RemoteBulletGate, evaluate_roll_timing, REMOTE_IFRAME_OVERLAP_VERSION,
    LONG_ATTACK_CONTACT_VERSION,
)


def config(**extra):
    return dict(remote_bullet_timing_version=REMOTE_IFRAME_OVERLAP_VERSION,
        remote_bullet_coverages=[dict(animation_id=2, post_spawn_coverage_s=.3)], **extra)


def prediction(now, start, end):
    return dict(source_at=now, predicted_mandatory_iframe_guarantee_bounds=[
        dict(guaranteed_start_at=start, guaranteed_end_at=end)])

@pytest.mark.parametrize('animation,frame_range',[(711040000,(22,24)),(742040000,(21,22))])
def test_duel328_default_projectiles_use_damage_windows(frames,animation,frame_range):
    root=Path(__file__).resolve().parents[1]
    plan=json.loads((root/'runs/training_tracks/duel328/plan.json').read_text(encoding='utf-8-sig'))
    # The archived plan also works in a relocated checkout.
    rel=plan['roll_timing_configuration'].replace('\\','/').split('/runs/',1)[1]
    cfg=json.loads((root/'runs'/rel).read_text(encoding='utf-8-sig'))
    assert {row['animation_id']:row['post_spawn_coverage_s'] for row in cfg['remote_bullet_coverages']}=={
        884040000:.3,884040001:.3}
    row=source(slot(10000000,.1),slot(animation,.1,duration=3.))
    result=evaluate_roll_timing(frames,row,NOW,cfg)
    target,=result['target_bullet_windows']
    assert target['timing_semantics']=='default_nearby_spawn_window_proxy'
    assert (target['start_seconds']*30,target['end_seconds']*30)==pytest.approx(frame_range)


def test_remote_overlap_user_example_survives_animation_end_and_expires():
    table = fake_frames(attacks=(), bullets=((.2, .21),))
    gate = RemoteBulletGate(config())
    row = source(slot(1, .1), slot(2, .2))
    gate.observe(table, row, NOW, timing_proof=prediction(NOW, 100.2, 100.633))
    later = source(slot(1, .1, stamp=100.2), slot(1, .1, stamp=100.2))
    result = gate.observe(table, later, 100.2, timing_proof=prediction(100.2, 100.2, 100.633))
    assert result['allowed']
    assert result['target_windows'][0]['end_at'] == pytest.approx(100.3)
    assert result['target_windows'][0]['overlap_intervals'] == [dict(start_at=100.2, end_at=100.3)]
    expired = source(slot(1, .1, stamp=100.3), slot(1, .1, stamp=100.3))
    assert not gate.observe(table, expired, 100.3,
        timing_proof=prediction(100.3, 100.3, 100.733))['allowed']


def test_predicted_future_spawn_does_not_persist_when_attack_is_interrupted():
    table = fake_frames(attacks=(), bullets=((.2, .21),))
    gate = RemoteBulletGate(config())
    row = source(slot(1, .1), slot(2, .1))
    first = gate.observe(table, row, NOW, timing_proof=prediction(NOW, 100.12, 100.4))
    assert first['allowed']
    assert not first['new_observed_spawn_events']
    hurt = source(slot(1, .1, stamp=100.04), slot(1, .1, stamp=100.04))
    assert not gate.observe(table, hurt, 100.04,
        timing_proof=prediction(100.04, 100.12, 100.4))['allowed']


def test_remote_permission_requires_current_self_roll_prediction_and_real_overlap():
    table = fake_frames(attacks=(), bullets=((.2, .21),))
    row = source(slot(1, .1), slot(2, .2))
    for proof in [dict(source_at=NOW), prediction(NOW, 100.5, 100.9), prediction(NOW-.01, 100.2, 100.4)]:
        assert not RemoteBulletGate(config()).observe(table, row, NOW, timing_proof=proof)['allowed']
    gap = copy.deepcopy(row); gap['external_gap'] = True
    assert not RemoteBulletGate(config()).observe(table, gap, NOW,
        timing_proof=prediction(NOW, 100.2, 100.4))['allowed']


def test_remote_reset_removes_emitted_receipts():
    table = fake_frames(attacks=(), bullets=((.2, .21),))
    gate = RemoteBulletGate(config())
    gate.observe(table, source(slot(1, .1), slot(2, .2)), NOW,
                 timing_proof=prediction(NOW, 100.2, 100.4))
    gate.reset()
    assert not gate.observe(table, source(slot(1, .1), slot(1, .1)), NOW,
        timing_proof=prediction(NOW, 100.2, 100.4))['allowed']


@pytest.mark.parametrize('animation', [27033230, 27033240, 27033250])
def test_long_jump_heavy_admits_iframe_contained_inside_the_long_attack(frames, animation):
    row = source(slot(10000000, .1), slot(animation, .45, duration=1.))
    assert not evaluate_roll_timing(frames, row, NOW)['allowed']
    proof = evaluate_roll_timing(frames, row, NOW,
        dict(long_attack_contact_version=LONG_ATTACK_CONTACT_VERSION))
    assert proof['allowed']
    assert proof['target_attack_windows'][0]['remaining_active_hitbox_risk']
    assert proof['target_attack_windows'][0]['whole_segment_coverage'] is False
    row['slots'][1] = slot(animation, .8, duration=1.)
    assert not evaluate_roll_timing(frames, row, NOW,
        dict(long_attack_contact_version=LONG_ATTACK_CONTACT_VERSION))['allowed']


def test_near_projectile_uses_same_long_damage_containment_rule():
    table = fake_frames(attacks=(), bullets=((.2, .7),))
    row = source(slot(1, 0.), slot(2, 0.))
    proof = evaluate_roll_timing(table, row, NOW,
        dict(long_attack_contact_version=LONG_ATTACK_CONTACT_VERSION))
    assert not proof['allowed']
    assert proof['target_bullet_windows'][0]['timing_semantics'] == LONG_ATTACK_CONTACT_VERSION
    row['slots'][1]=slot(2,.15)
    assert evaluate_roll_timing(table,row,NOW,dict(long_attack_contact_version=LONG_ATTACK_CONTACT_VERSION))['allowed']


@pytest.mark.parametrize('fp,animation,skill,drink', [(2,10000000,False,True),
    (9,10020210,False,True),(10,10000000,True,False),(11,10020110,True,False),
    (2,27032000,False,False),(2,10028000,False,False)])
def test_FP10_neutral_rule(fp,animation,skill,drink):
    from pvpbot2.fp_resource import resource_gate
    row=source(slot(animation,.1),slot(2,.1))
    row['slots'][0].update(fp=fp,max_fp=78,read_errors={})
    result=resource_gate(row)
    assert result['observed']
    assert result['skill_allowed']==skill
    assert result['flask_allowed']==drink


def test_unknown_FP_does_not_admit_skill_or_flask():
    from pvpbot2.fp_resource import resource_gate
    row=source(slot(10000000,.1),slot(2,.1))
    row['slots'][0].update(fp=2,max_fp=78,read_errors={'fp':'failed'})
    result=resource_gate(row)
    assert not result['skill_allowed'] and not result['flask_allowed']


def test_blue_flask_chord_and_hurt_cleanup():
    from test_input_runtime import FakeBackend,FakeLock,until
    from pvpbot2.input_runtime import InputRuntime,ActionRequest
    import time
    backend=FakeBackend()
    runtime=InputRuntime(backend,exclusive_lock=FakeLock(),full_tactics=True,
                         resource_tactics=True,heartbeat_timeout_s=.5)
    try:
        runtime.start()
        runtime.submit(ActionRequest('drink',tactic=15))
        until(lambda:any(e[0]=='press' and e[1]=='item4' for e in backend.events))
        until(lambda:runtime._blue_flask_request_id is None)
        keys=[e[:2] for e in backend.events if e[1] in ('e','item4')]
        press_e=keys.index(('press','e'));press_4=keys.index(('press','item4'))
        assert press_e<press_4<keys.index(('release','item4'),press_4)<keys.index(('release','e'),press_e)
        assert not backend.held and not runtime.snapshot()['pending']
        runtime.submit(ActionRequest('interrupted',tactic=15))
        runtime.interrupt_tactics('hurt',observed_at=time.perf_counter())
        time.sleep(.06)
        assert not backend.held and not runtime.snapshot()['pending']
        assert runtime._blue_flask_request_id is None
    finally:runtime.close()
    assert not backend.held

def test_stop_transition_cancels_only_owned_drink_chord_without_late_repress():
    from test_input_runtime import FakeBackend,FakeLock,until
    from pvpbot2.input_runtime import InputRuntime,ActionRequest
    import time
    b=FakeBackend();r=InputRuntime(b,exclusive_lock=FakeLock(),full_tactics=True,
        resource_tactics=True,heartbeat_timeout_s=.5)
    try:
        r.start();r.submit(ActionRequest('drink-stop',direction=1,sprint=1,tactic=15))
        until(lambda:'e' in b.held)
        r.cancel_blue_flask('wrong-owner',reason='test')
        assert r._blue_flask_request_id=='drink-stop'
        r.cancel_blue_flask('drink-stop',reason='observed_stop')
        time.sleep(.06)
        assert r._blue_flask_request_id is None
        assert 'e' not in b.held and 'item4' not in b.held
        assert 'w' in b.held and 'space' in b.held
        assert not r.snapshot()['pending']
    finally:r.close()


def test_flame_spear_keeps_melee_and_remote_as_independent_routes(frames):
    cfg = config(); cfg['remote_bullet_coverages'][0]['animation_id'] = 884040001
    row = source(slot(10000000, .1), slot(884040001, .1, duration=1.))
    melee = evaluate_roll_timing(frames, row, NOW, cfg)
    assert melee['target_attack_windows'] and melee['deferred_remote_bullet_spawn_windows']
    remote = RemoteBulletGate(cfg).observe(frames, row, NOW, timing_proof=melee)
    assert remote['allowed']


@pytest.mark.parametrize('own', [10000000, 10020210])
@pytest.mark.parametrize('enemy', [884040000, 884040001])
def test_training_flame_spear_projectile_alone_allows_roll_after_release(frames, own, enemy):
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root/'runs/training_tracks/duel328/plan.json').read_text(encoding='utf-8-sig'))
    rel = plan['roll_timing_configuration'].replace('\\','/').split('/runs/',1)[1]
    cfg = json.loads((root/'runs'/rel).read_text(encoding='utf-8-sig'))
    gate = RemoteBulletGate(cfg)
    spawn, = frames.describe(enemy, None)['bullet_spawn_windows']
    for dt, animation, phase, expected in [
            (0., enemy, spawn['start_seconds']+.003, True),
            (.06, 10000000, .1, True),
            (.31, 10000000, .35, False)]:
        now = 100.+dt
        row = source(slot(own, .25+dt, stamp=now), slot(animation, phase, stamp=now, duration=4.))
        row['read_ended'] = now
        melee = evaluate_roll_timing(frames, row, now, cfg)
        remote = gate.observe(frames, row, now, timing_proof=melee)
        assert not melee['allowed']
        assert remote['allowed'] is expected
        assert len(remote['new_observed_spawn_events']) == int(dt == 0.)
