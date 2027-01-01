"""Distance-scoped stochastic rests: not low-stamina invulnerability or a timer leak."""
import json
import pytest
from pvpbot2.frozen_opponents import FrozenOpponent,STATIONARY_LIGHT_ROLL_DISTANCE_STAMINA_STYLE as STYLE,NONE
from tests.test_frozen_opponents import FakeFrames,slots,runtime
from tests.test_game_worker_reactive import Harness

def actor(seed):
    a=FrozenOpponent(STYLE,FakeFrames());a.reset(seed,0.);return a
def current(t,d=4.2,stamina=10.):
    s=slots(t,distance=d);s[0].update(stamina_raw=stamina,max_stamina=100.);return s
def state(a):return a.private_metadata()['stationary_light_roll']['stamina_recovery']
def resting():
    for seed in range(50):
        a=actor(seed)
        if a.act(current(.05),.05,runtime())==NONE:return a
    raise AssertionError('no seeded rest')

def test_only_far_rests_and_randomly_leaves_openings():
    choices=[]
    for seed in range(100):
        a=actor(seed);choices.append(a.act(current(.05),.05,runtime())==NONE)
        for d in [.1,2.5,4.]:
            b=actor(seed);assert b.act(current(.05,d,0.),.05,runtime()) in [(0,0,2),(1,0,1)]
            assert state(b)['recovery_count']==0
    assert 20<sum(choices)<70

def test_no_redraw_each_frame_after_skip():
    for seed in range(50):
        a=actor(seed);a.act(current(.05),.05,runtime())
        if state(a)['far_skips']:
            for t in [.1,.2,.3,.4,.5]:a.act(current(t),t,runtime())
            assert state(a)['far_choices']==1 and state(a)['recovery_count']==0
            return
    raise AssertionError('no skip seed')

@pytest.mark.parametrize('reason',['approached','observed_recovery','bounded_rest'])
def test_rest_ends_by_observation_approach_or_cap(reason):
    a=resting();s=state(a);target=s['target_fraction'];assert .55<=target<=.85
    assert a.act(current(.2),.2,runtime())==NONE
    t=3.1 if reason=='bounded_rest' else .3
    d=4. if reason=='approached' else 4.2
    hp=target*100 if reason=='observed_recovery' else 10.
    assert a.act(current(t,d,hp),t,runtime()) in [(0,0,2),(1,0,1)]
    assert state(a)['recovery_history'][-1]['end_reason']==reason

def test_worker_registration_stop_release_and_private_state():
    from scripts.train_live import parser
    from scripts.game_worker import REACTIVE_STYLES
    from pvpbot2.full_pvp_env import STYLES
    assert STYLE in STYLES and STYLE in REACTIVE_STYLES
    assert parser().parse_args(['--opponent-styles',STYLE]).opponent_styles==[STYLE]
    h=Harness();assert h.start(STYLE)
    h.tick(distance=4.2,mutate=lambda row:row['slots'][0].update(stamina_raw=10.,max_stamina=100.))
    assert 'next_far_choice_at' not in json.dumps(h.core.status({}))
    assert 'target_fraction' not in json.dumps(h.core.status({}))
    assert h.core.handle_command(h.command(3,'stop',round_id=1))
    assert not h.runtime.enabled and not h.runtime.held
    assert any('stamina_finished' in row.get('event','') for row in h.private)
