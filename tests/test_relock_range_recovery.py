"""Pure fake-time range recovery; no game, devices or network."""
from copy import deepcopy

import pytest

from pvpbot2.relock_range_recovery import recover_relock_range


class World:
    def __init__(self, distance=30., rates=None):
        self.now=10.;self.distance=distance;self.held=None
        self.rates={'w':4.,'a':0.,'s':-4.,'d':0.} if rates is None else rates
        self.presses=[];self.events=[];self.focuses=[];self.reads=[];self.proof={}
        self.cancelled=False;self.mutation=lambda world,slots:None
        self.after_wait=lambda world:None
    def read_pair(self):
        def slot(identity,x):
            return dict(valid=True,hp=100,max_hp=100,local_id=identity,position_x=x,position_z=0.,
                sample_ended=self.now,animation_clock_observed=True,animation_clock_status='observed',
                animation_internal_id=10000000,animation_a=10000000,animation_b=10000000,
                animation_elapsed_seconds=.1,animation_duration_seconds=3.,read_errors={})
        slots=[slot(7,0.),slot(8,self.distance)]
        slots[0].update(lock_target_observed=True,locked=False,lock_target_handle=None)
        self.mutation(self,slots)
        self.reads.append((self.now,deepcopy(slots)))
        return slots
    def press(self,key):
        self.check()
        assert self.held is None and key in 'wasd'
        self.held=key;self.presses.append((self.now,key))
    def release(self):self.held=None
    def check(self):
        if self.cancelled:raise RuntimeError('job_cancelled')
    def wait(self,seconds):
        assert seconds>=0
        if self.held:self.distance-=self.rates.get(self.held,0.)*seconds
        self.now+=seconds
        self.after_wait(self)
        return self.cancelled
    def run(self,**kwargs):
        return recover_relock_range(read_pair=self.read_pair,press_direction=self.press,
            release_inputs=self.release,wait=self.wait,check_cancelled=self.check,
            clock=lambda:self.now,deadline=kwargs.pop('deadline',30.),proof=self.proof,
            prepare_input=lambda:self.focuses.append(self.now),event=self.events.append,**kwargs)


def test_far_actual_lost_pair_walks_only_to_target_and_uses_independent_budget():
    w=World();result=w.run()
    assert result['entered'] and result['status']=='complete'
    assert result['last_distance_m']<=6.5 and result['movement']['used_s']<=8
    assert result['movement']['steps']<=32 and w.focuses==[10.]
    assert {key for _,key in w.presses}=={'w'} and w.held is None
    assert result['position_or_hp_reset'] is False and result['sampler_rows_created']==0
    assert all(s['hp']==100 for _,slots in w.reads for s in slots)
    assert all(p['completed_at']-p['started_at']<=.25+1e-9 for p in result['probes'])


@pytest.mark.parametrize('case',['near','boundary','correct_lock','wrong_target','unknown_lock','unknown_position'])
def test_original_near_or_not_actual_lost_path_has_no_range_input_or_focus(case):
    w=World(7 if case=='boundary' else 6.787858767792593 if case=='near' else 30)
    def mutate(world,slots):
        if case=='correct_lock':slots[0].update(locked=True,lock_target_handle=8)
        elif case=='wrong_target':slots[0].update(locked=True,lock_target_handle=9)
        elif case=='unknown_lock':slots[0]['lock_target_observed']=False
        elif case=='unknown_position':slots[0]['position_x']=None
    w.mutation=mutate
    assert w.run()['status']=='skipped'
    assert not w.presses and not w.focuses


def test_probe_switches_direction_only_after_actual_distance_fails_to_improve():
    w=World(rates={'w':0.,'a':-1.,'s':4.,'d':0.})
    w.run()
    assert [key for _,key in w.presses[:3]]==['w','a','s']
    assert all(key=='s' for _,key in w.presses[2:])
    assert w.proof['last_distance_m']<=6.5


def test_four_seconds_without_actual_improvement_stops_without_scanner_or_extra_keys():
    w=World(rates={})
    with pytest.raises(TimeoutError,match='no_progress'):w.run()
    assert w.proof['movement']['used_s']<=4.025
    assert w.proof['movement']['steps']<=17 and w.held is None
    assert w.proof['status']=='failed'


def test_eight_second_range_budget_cannot_be_restarted_by_slow_progress():
    w=World(80.,rates={'w':1.})
    with pytest.raises(TimeoutError,match='movement_budget'):w.run()
    assert w.proof['movement']['used_s']<=8+1e-9
    assert w.proof['movement']['requested_s']<=8+1e-9
    assert w.proof['movement']['steps']<=32 and w.held is None


@pytest.mark.parametrize('fault',['death','internal_death','identity','position','stale','lock_unknown'])
def test_new_unreliable_pair_aborts_a_probe_and_releases_without_followup_press(fault):
    w=World()
    def mutate(world,slots):
        if world.now<10.1:return
        if fault=='death':slots[1]['hp']=0
        elif fault=='internal_death':slots[0]['animation_internal_id']=60502
        elif fault=='identity':slots[1]['local_id']=9
        elif fault=='position':slots[0]['position_x']=float('nan')
        elif fault=='stale':slots[1]['sample_ended']-=.1
        elif fault=='lock_unknown':slots[0]['lock_target_observed']=False
    w.mutation=mutate
    with pytest.raises(RuntimeError):w.run()
    assert len(w.presses)==1 and w.held is None
    assert w.proof['movement']['used_s']<=.125+1e-9


def test_clock_unknown_releases_then_waits_for_real_guard_clear():
    w=World()
    def mutate(world,slots):
        if 10.1<=world.now<10.4:
            slots[0].update(animation_clock_observed=False,animation_internal_id=None,
                animation_elapsed_seconds=None,animation_duration_seconds=None)
    w.mutation=mutate
    original_wait=w.wait
    def wait(seconds):
        if 10.13<=w.now<10.4:assert w.held is None
        return original_wait(seconds)
    w.wait=wait
    w.run()
    assert len(w.proof['guard_waits'])==1
    assert w.presses[1][0]>=10.4 and w.proof['last_distance_m']<=6.5


def test_permanently_unknown_clock_has_no_range_key_and_bounded_wait():
    w=World()
    w.mutation=lambda world,slots:slots[1].update(animation_clock_observed=False)
    with pytest.raises(TimeoutError,match='no_progress'):w.run()
    assert not w.presses and not w.focuses and w.now<=14.025


def test_original_total_deadline_is_not_restarted_for_range_work():
    w=World(80.,rates={'w':1.})
    with pytest.raises(TimeoutError,match='total_deadline'):w.run(deadline=10.4)
    assert w.now<=10.4+1e-9 and w.held is None
    assert len(w.presses)<=2


def test_cancel_preempts_current_hold_and_prevents_late_followup():
    w=World()
    def cancel(world):
        if world.now>=10.1:world.cancelled=True
    w.after_wait=cancel
    with pytest.raises(RuntimeError,match='cancelled'):w.run()
    assert len(w.presses)==1 and w.held is None


def test_legacy_synchronous_pair_without_stamps_uses_measured_read_interval_only():
    w=World()
    w.mutation=lambda world,slots:[s.pop('sample_ended') for s in slots]
    w.run()
    assert w.proof['sampler_rows_created']==0
    assert w.proof['freshness_basis']=='existing_slot_stamp_or_measured_synchronous_pair_read_start'


def test_initial_pair_identity_is_bound_before_focus_and_cannot_change_during_focus():
    w=World()
    def prepare():w.mutation=lambda world,slots:slots[1].update(local_id=9)
    with pytest.raises(RuntimeError,match='identity_changed'):
        recover_relock_range(read_pair=w.read_pair,press_direction=w.press,release_inputs=w.release,
            wait=w.wait,check_cancelled=w.check,clock=lambda:w.now,deadline=30.,
            prepare_input=prepare,proof=w.proof)
    assert not w.presses and w.held is None


@pytest.mark.parametrize('distance',[9.7221112606082,8.000001,7.7156743410800726,7.000001])
def test_036_lost_lock_distance_enters_feedback_and_stops_at_relock_range_not_3m(distance):
    w=World(distance)
    result=w.run()
    assert result['version']=='lost-lock-only-range7-to6p5-walk-probes-v3'
    assert result['entered'] and result['status']=='complete'
    assert result['distance_initial_m']==distance
    assert result['trigger_distance_m']==7. and result['target_distance_m']==6.5
    assert 6.4-1e-9 <= result['last_distance_m'] <= 6.5
    assert result['movement']['used_s']<=8 and result['deadline']==30.
    assert result['sampler_rows_created']==0 and not result['position_or_hp_reset']
    assert w.held is None


def test_correct_lock_observed_during_new_near_range_probe_releases_immediately():
    w=World(9.7221112606082)
    def mutate(world,slots):
        if world.now>=10.1:slots[0].update(locked=True,lock_target_handle=8)
    w.mutation=mutate
    result=w.run()
    assert result['reason']=='correct_lock_restored' and result['last_distance_m']>6.5
    assert len(w.presses)==1 and w.held is None
