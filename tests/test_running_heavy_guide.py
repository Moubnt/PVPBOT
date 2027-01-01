"""Regression checks for the two advisory running R2 questions."""
from copy import deepcopy

import pytest

from pvpbot2.running_heavy_guide import BACK, IDLE, RUN, RUN_H, RunningHeavyGuide


def scene(a=BACK, d=2.674, f=0., k=0, x=0.):
    def body(anim, at, face):
        return dict(id=anim, f=f, x=at, z=-8., fx=face, fz=0., y=-2.562,
                    actor=face, hp=1000, lock=True, valid=True)
    return dict(me=body(RUN, x, 1), foe=body(a, x+d, -1), mode='combat',
                t=k/30, h=k, gap=False, held=['w', 'space'])


@pytest.fixture
def g():
    return RunningHeavyGuide()


def test_historical_catch_includes_turn_warning(g):
    # practice_eda004edbe2e_r001__4 h5115. Replay geometry along +X only.
    row = scene(d=2.01442, f=.5)
    row['held'].append('a')
    report = g.catch([row], 0)
    assert report['advisory'] and report['ready'] and report['attack'] == RUN_H == 27032210
    now = report['plans'][0]
    assert now['request_phase'] == .5 and now['start_phase'] == 2.
    assert now['feasible'] and now['across_lags']
    assert 'turn' in now['nominal']['flags']
    assert now['nominal']['overlap'] == 2.
    assert [(p['f'], p['foe_f']) for p in now['nominal']['checks']] == [(16, 18), (17, 19)]


def test_warm_catch_range_and_latency(g):
    plans = g.catch([scene()], 0)['plans']
    assert plans[0]['request'] == 0 and plans[0]['across_lags']
    assert plans[1]['feasible'] and not plans[1]['across_lags']
    for d in (3.52, 4.18):
        far = g.catch([scene(d=d)], 0)['plans']
        assert far and all(p['feasible'] is False for p in far)


def test_catch_excludes_cancel_and_expired_active_frames(g):
    def plans(f):
        return g.catch([scene(d=2.01442, f=f)], 0)['plans']
    assert plans(2.)[0]['nominal']['overlap'] == .5
    late = plans(2.5)[0]
    assert not late['nominal']['checks'] and not late['feasible']
    assert late['variants'][0]['overlap'] == .5
    assert plans(3.) == []
    for plan in plans(0.):
        for variant in plan['variants']:
            for check in variant['checks']:
                assert 16 <= check['f'] < 19
                assert 16.5 <= check['foe_f'] < check['foe_f'] + check['span'] <= 20.


def test_no_cold_start_or_unconfirmed_forward_run(g):
    row = scene()
    row['me']['id'] = IDLE
    row['held'] = []
    cold = g.catch([row], 0)
    assert not cold['ready'] and not cold['plans'] and cold['reason'] == 'cold_start'
    for change in (dict(held=['w']), dict(held=['space']), dict(held=['w', 's', 'space']),
                   dict(pending=True), dict(stop_light_pending=True),
                   dict(stop_light_commitment=True), dict(guard_reset_light=True)):
        report = g.catch([dict(scene(), **change)], 0)
        assert not report['ready'] and not report['plans']
        assert g.opener([dict(scene(IDLE), **change)], 0) is None


@pytest.mark.parametrize('query, anim', [('catch', BACK), ('opener', IDLE)])
def test_valid_prefix_only_and_no_mutation(g, query, anim):
    ask = getattr(g, query)
    obs = [scene(anim, d=2.674 if anim == BACK else 5.)]
    original = deepcopy(obs)
    expected = ask(obs, 0)
    assert expected and expected['advisory'] and obs == original
    # A suffix access fails even if its value would not affect the decision.
    assert ask(obs + [object()], 0) == expected
    for key in ('gap', 'commit'):
        assert ask([dict(obs[0], **{key: True})], 0) is None
    for side, key, value in (('me', 'lock', False), ('foe', 'f', float('nan')),
                             ('me', 'hp', 0), ('foe', 'valid', False)):
        bad = deepcopy(obs)
        bad[0][side][key] = value
        assert ask(bad, 0) is None
    assert ask([scene(27110)], 0) is None
    assert ask([scene(RUN_H)], 0) is None


def test_advance_from_request_does_not_double_count_input_delay(g):
    report = g.opener([scene(IDLE, 6.)], 0, motion='stay')
    samples = report['variants'][1]['samples']
    assert [(p['f'], p['t']) for p in samples] == [(16, 17.5), (17, 18.5), (18, 19.5)]
    assert [p['margin'] for p in samples] == pytest.approx([-.3392, .1597, .6493], abs=.001)
    assert report['out_of_range'] is False
    edge = g.opener([scene(IDLE, 6.65)], 0, motion='stay')
    assert edge['sensitive'] and edge['margin'] == pytest.approx(4.232 + 2.4173 - 6.65, abs=.001)


def test_retreat_startup_and_reaction(g):
    obs = [scene(IDLE, 4.4)]
    instant = g.opener(obs, 0, reaction_ms=0)
    hot = g.opener(obs, 0, reaction_ms=150)
    cold = g.opener(obs, 0, reaction_ms=150, motion='cold')
    assert instant['out_of_range'] is True and hot['out_of_range'] is False
    assert [r['variants'][1]['samples'][-1]['back_m'] for r in (instant, hot, cold)] == (
        pytest.approx([2.727, 1.865, 1.373], abs=.002))
    assert g.opener([scene(IDLE, 5.)], 0)['out_of_range'] is True
    assert g.opener([scene(IDLE, 5.)], 0, motion='cold')['out_of_range'] is False


def test_running_away_has_no_second_reaction_delay(g):
    # Historical retreat speed 0.1915 m/TAE frame, aligned with the attack axis.
    obs = [scene(RUN, 3.09137 - .1915*(3-k), k=k) for k in range(4)]
    now = g.opener(obs, 3, reaction_ms=0)
    delayed = g.opener(obs + [object()], 3, reaction_ms=150)
    assert now['already_retreating'] and now['variants'] == delayed['variants']
    # Fast motion with a short history starts at calibrated sprint age F9.
    expected = (1.3861 - .9914) + (19.5 - 2)*.1915
    assert now['variants'][1]['samples'][-1]['back_m'] == pytest.approx(expected, abs=.002)


def test_wall_and_heading_uncertainty(g):
    blocked = g.opener([scene(IDLE, 5., x=4.)], 0)
    assert 'wall' in blocked['flags'] and blocked['out_of_range'] is False
    assert blocked['variants'][1]['samples'][-1]['back_m'] == pytest.approx(.34)
    obs = [scene(RUN, 5., k=k) for k in range(2)]
    obs[0]['foe']['z'] -= .1
    side = g.opener(obs, 1)
    assert 'changing_heading' in side['flags'] and side['out_of_range'] is None


def test_passing_through_body_does_not_prove_escape(g):
    close = g.opener([scene(IDLE, 3.)], 0, motion='stay')
    assert 'body_contact' in close['flags'] and close['margin'] < 0
    assert close['out_of_range'] is None
    plan = g.catch([scene(d=.7)], 0)['plans'][0]
    assert 'body_contact' in plan['nominal']['flags'] and plan['nominal']['margin'] < 0
    assert plan['feasible'] is None


def test_reject_bad_latencies_and_unknown_routes(g):
    for lag in (-1., 5., float('nan')):
        with pytest.raises(ValueError):
            g.catch([scene()], 0, lags=(lag,))
    for change in (dict(reaction_ms=-1), dict(reaction_ms=501), dict(motion='jump')):
        with pytest.raises(ValueError):
            g.opener([scene(IDLE)], 0, **change)
