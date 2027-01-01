"""No game input. Validate opt-in arbitration on the native three action axes."""
import numpy as np
from types import SimpleNamespace as NS
import pytest
from tests.test_roll_turn_sequence import frame
import pvpbot2.roll_turn_option as rt
from pvpbot2.sprint_attack_gate import VERSION

def rig(monkeypatch,d=3,choice=2):
    m=NS(control_available=True,guard_reset_option=None,tracker=NS(pending_tactic=None),
         sprint_proof=dict(attackblocked=False,version=VERSION))
    events=[]
    b=NS(full_tactic_manager=m,tactic_confirmation=NS(pending_tactic=None),
         local=NS(runtime=NS(snapshot=lambda:m.row['input'])),emit=lambda event,**kw:events.append((event,kw)))
    def tick(i,**kw):
        r=m.row=frame(i,d,**kw)
        r.update(mode='combat')
        a,e=r['slots'];a['stamina_raw']=50
        e.update(animation_clock_observed=True,animation_internal_id=27032000,
                 animation_elapsed_seconds=.3,animation_duration_seconds=1.2)
        b.current=NS(sample_id=str(i),sampled_at=r['read_ended'])
        base=np.ones(28,dtype=bool);base[13]=False
        if i and i<=16:
            base[10:12]=False
        return base
    monkeypatch.setattr(rt.time,'perf_counter',lambda:b.current.sampled_at+.002)
    examples=[]
    for i,kind,act in [(0,'entry',d),(18,'choice',choice)]:
        tick(i)
        examples.append(dict(seq=i,stage=kind,game=2,x=rt.context(m.row),action=act))
    op=rt.RollTurnOption(examples,seed=2)
    op.rng=NS(random=lambda:0.)
    return b,op,tick,events

def sample(b,d):
    return NS(from_sample_id=b.current.sample_id,sampled_action=(d,0,0))

@pytest.mark.parametrize('d',[3,6])
@pytest.mark.parametrize('choice',[0,2])
def test_route(monkeypatch,d,choice):
    b,op,tick,events=rig(monkeypatch,d,choice)
    for i in range(19):
        base=tick(i)
        mask=op.select(b,base)
        assert np.flatnonzero(mask).tolist()==[d,10 if i==0 else 9,12+(choice if i==18 else 0)]
        assert np.array_equal(op.select(b,base),mask)
        assert mask.sum()==3 and (mask<=base).all()
        assert op.release_due(b,sample(b,d),d)==(i==15)
        assert not op.release_due(b,sample(b,d),d)
    assert len([k for k,v in events if k=='post_roll_started'])==1
    assert len([k for k,v in events if k=='post_roll_release'])==1
    assert op.sequence.phase=='choice'
    base=tick(19)
    assert np.array_equal(op.select(b,base),base)

def test_default_zero_and_absent_rear(monkeypatch):
    b,op,tick,events=rig(monkeypatch)
    m=tick(0)
    assert rt.RollTurnOption().select(b,m) is m
    m[3]=False
    assert op.select(b,m) is m and not events

@pytest.mark.parametrize('i',[0,7,15,16,18])
def test_real_roll_and_interruption_take_priority(i,monkeypatch):
    b,op,tick,events=rig(monkeypatch)
    for j in range(i):op.select(b,tick(j))
    m=tick(i);m[13]=True
    assert op.select(b,m) is m and not op.sequence.active
    assert not op.release_due(b,sample(b,3),3)

@pytest.mark.parametrize('reason',['changed','disabled','pending','miss','owner','key'])
def test_release_recheck(reason,monkeypatch):
    b,op,tick,events=rig(monkeypatch)
    for j in range(16):op.select(b,tick(j))
    s=sample(b,3);input_=b.full_tactic_manager.row['input']
    if reason=='changed':s.from_sample_id='old'
    if reason=='disabled':input_['enabled']=False
    if reason=='pending':input_['pending']={'space':True}
    if reason=='miss':op.reset()
    if reason=='owner':input_['control_owner']='maintenance'
    if reason=='key':input_['held']=['s']
    assert not op.release_due(b,s,3)
    assert not op.sequence.active

def test_light_illegal_never_locks_next_movement(monkeypatch):
    b,op,tick,_=rig(monkeypatch)
    for j in range(18):op.select(b,tick(j))
    m=tick(18);m[14]=False
    assert op.select(b,m) is m
    assert op.sequence.phase=='choice'

def test_existing_space_needs_a_fresh_roll_proof(monkeypatch):
    b,op,tick,_=rig(monkeypatch)
    base=tick(0,space=True)
    assert op.select(b,base) is base
    assert not op.sequence.active


@pytest.mark.parametrize('d,initial',[(3,'sd'),(6,'a'),(6,'')])
@pytest.mark.parametrize('choice',[0,2])
def test_existing_space_this_roll_preserves_choice(d,initial,choice,monkeypatch):
    b,op,tick,events=rig(monkeypatch,d,choice)
    # Keep Space through the direction change. The original sprint gate is
    # closed until the turn animation authorizes its own release.
    for i in range(-5,19):
        m=tick(i,space=(-5<i<=15))
        if i<=0:
            b.full_tactic_manager.row['input']['held']=list(initial)+(['space'] if i>-5 else [])
            if i<0:
                m[:9]=False
                m[0]=True
            m[10:12]=False
        mask=op.select(b,m)
        if i<0:
            assert np.array_equal(m,mask)
            continue
        assert np.flatnonzero(mask).tolist()==[d,9,12+(choice if i==18 else 0)]
        assert op.release_due(b,sample(b,d),d)==(i==15)
    assert [v['reason'] for e,v in events if e=='post_roll_started']==['reuse_sprint']
    assert op.sequence.phase=='choice'


@pytest.mark.parametrize('phase,bucket',[
    (.31666544,0),(.39999839,1),(.40129066,1),(.43333,1),(.4667969,1),(.471,None)])
def test_aligned_entry_phases(phase,bucket):
    assert rt.entry_bucket(phase)==bucket

def test_context_only_no_future_or_location_leak(monkeypatch):
    b,op,tick,_=rig(monkeypatch)
    base=tick(0)
    b.full_tactic_manager.row['slots'][1]['animation_internal_id']=27032010
    assert op.select(b,base) is base and not op.sequence.active

def test_no_transition_after_missed_read(monkeypatch):
    b,op,tick,_=rig(monkeypatch)
    op.select(b,tick(0));base=tick(2)
    assert op.select(b,base) is base
    assert not op.sequence.active

