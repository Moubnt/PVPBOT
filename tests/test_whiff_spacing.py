import pytest

from scripts.desk import whiff_spacing as w
from scripts.desk.tactical_review import qualifies_for_spacing_trial
from scripts.desk.tactical_review import counts


def test_cancel_or_immediate_roll_poke_alone_does_not_nominate_distance_control():
    assert qualifies_for_spacing_trial(w.OBSERVED)
    assert qualifies_for_spacing_trial(w.RUN_ANTICIPATED)
    assert not qualifies_for_spacing_trial('后滚拉开再回刺')
    assert not qualifies_for_spacing_trial('滚攻防御取消接轻击净命中')


def test_completed_even_numbered_games_are_independent_tactical_evidence():
    games=[dict(start=0,end=10,cases=[dict(kind=w.OBSERVED)] if i in (3,5) else []) for i in range(6)]
    score=counts(dict(games=games),w.OBSERVED)
    assert score['independent_games']==2 and score['sampled_games']==0


@pytest.mark.parametrize('button,animation,status',[
    (35,w.FIRST_LIGHT,w.OBSERVED), (26,w.FIRST_LIGHT,w.ANTICIPATED),
    (4,w.FIRST_LIGHT,'对手新起手前已请求进攻'), (26,27032300,'先出现其他攻击或缺少普通第一刀确认')])
def test_wait_for_a_new_swing_then_first_light(button,animation,status):
    clock=lambda anim,sec:dict(observed=True,internal_id=anim,elapsed_s=sec)
    ts=[];points={};events=[]
    start=10;onset=button+2;hit=onset+14
    for i in range(85):
        at=i/30
        f=dict(sampled_at=at,sample_id=i,valid=True,external_gap=False,
               self_animation_clock=clock(animation,(i-onset)/30) if i>=onset else clock(0,at),
               enemy_animation_clock=clock(27032200,(i-start)/30) if i>=start else clock(0,at))
        ts.append(dict(before=f,action=dict(sampled_action=[0,0,2 if i==button else 0],action_id=i)))
        points[i]=((2 if i==0 else 4.,0),(0,0))
    events=[dict(actor='enemy',interval_start=hit/30+.001,interval_end=hit/30+.02,amount=100)]
    confirmed={(onset/30,animation):dict(action_id=button,source_at=button/30,submitted_at=button/30+.002)}
    def inspect():return w.inspect(ts,points,[(0,2,'后滚')],events,confirmed)[0]['status']
    def swing():return w.swing_hits([r['before'] for r in ts],points,events,confirmed)
    assert inspect()==status
    if status in (w.OBSERVED,w.ANTICIPATED):
        assert swing()[0]['pressed_after_miss']==(status==w.OBSERVED)
        events.append(dict(actor='enemy',interval_start=hit/30+.021,interval_end=hit/30+.027,amount=1))
        hits=swing()
        assert len(hits)==1 and hits[0]['damage']==101 and hits[0]['damage_edges']==2
        events.pop()
        events.append(dict(actor='self',interval_start=hit/30+.1,interval_end=hit/30+.12,amount=150))
        assert not swing() and inspect()=='回刺时换血'
        events.pop()
        ts[29]['before']['external_gap']=True
        assert not swing() and inspect()=='观察中断'
    else:assert not swing()
