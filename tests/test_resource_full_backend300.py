import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from pvpbot2.full_opponent_backend import FullOpponentBackend
from pvpbot2.frame_coverage_opponent import FrameCoverageOpponent
from pvpbot2.input_runtime import InputRuntime
from test_input_runtime import FakeBackend,FakeLock
from tests.test_full_pvp_env import rows,own_action_row
from pvpbot2.frozen_model_opponent import LifecycleObservation

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def adapter(tmp_path):
    manifest=json.loads((ROOT/'runs/frozen_opponents/full_v836_resource302v16/manifest.json').read_text(encoding='utf-8'))
    a=FullOpponentBackend(ROOT,tmp_path,manifest,coverage=FrameCoverageOpponent(manifest['coverage_catalog']))
    runtime=InputRuntime(FakeBackend(),exclusive_lock=FakeLock(),full_tactics=True,resource_tactics=True)
    a.bind(runtime,lambda e:None);a.reset('resource_test',seed=3,identities=(11,12),equipment=None)
    return a

def observe(a,fp=2,anim=10000000,phase=.1):
    row=own_action_row(rows(enemy_death=None,count=1)[0],anim,phase)
    if a.current is not None:
        row['read_ended']=a.current.sampled_at+1/30
        row['sequence']=a.backend.local.row['sequence']+1
        for slot in row['slots']:slot['sample_ended']=row['read_ended']
    row['slots'][0].update(fp=fp,max_fp=78)
    row['input']=a.runtime.snapshot();row['input']['enabled']=True
    a.observe(row,round_id='resource_test',lifecycle=LifecycleObservation(row['read_ended']))
    return row

def test_low_FP_adds_learned_flask_and_blocks_skill_without_blocking_light(adapter):
    a=adapter;observe(a);mask=a.backend.action_masks()
    assert mask.shape==(28,) and mask[27] and not mask[18] and not mask[19]
    assert mask[14]  # attacking remains a choice
    assert a.coverage.choose(a.backend,mask,now=a.current.sampled_at)==(0,0,15)
    assert a.backend.observation_space.shape==(8822,)

def test_disabled_start_and_maintenance_keep_resource_mask_shape(adapter):
    a=adapter;row=observe(a)
    a.backend.local.row['input']['enabled']=False
    mask=a.backend.action_masks()
    assert mask.shape==(28,) and np.flatnonzero(mask).tolist()==[0,9,12]

@pytest.mark.parametrize('fp,anim,drink,skill',[(10,10000000,False,True),(21,10000000,False,True),
    (2,27032000,False,False),(2,50110,False,False),(2,50111,False,False)])
def test_admission_and_drink_animation_do_not_open_early_cancels(adapter,fp,anim,drink,skill):
    a=adapter;observe(a,fp,anim);mask=a.backend.action_masks()
    assert mask[27]==drink and mask[18]==skill
    if anim in (50110,50111):
        assert a.backend._scope_reason(anim) is None
        assert not mask[14] and not mask[13]

def test_flask_start_confirms_request_then_end_uses_own_cancel_window(adapter):
    a=adapter;row=observe(a)
    m=a.backend.full_tactic_manager
    m.submit(SimpleNamespace(sampled_action=(0,0,15),action_id='drink',actual_mask=a.backend.action_masks()),row['read_ended'])
    assert m.flask_pending is not None
    observe(a,2,50110,.1)
    assert m.flask_pending is None
    observe(a,78,50112,.22)
    assert a.backend.action_masks()[14]
    assert not a.backend.action_masks()[27]


def test_actual_invalid_item_use_is_not_misreported_as_no_animation(adapter):
    a=adapter;row=observe(a)
    m=a.backend.full_tactic_manager
    m.submit(SimpleNamespace(sampled_action=(0,0,15),action_id='drink_invalid',
             actual_mask=a.backend.action_masks()),row['read_ended'])
    with pytest.raises(RuntimeError,match='blue_flask_game_invalid_use_check_item_slot_and_charges'):
        observe(a,2,50050,.1)

@pytest.mark.parametrize('animation',[10026020,10026030,10026250])
def test_observed_stop_turn_interrupts_drink_without_false_success_or_auto_retry(adapter,animation):
    a=adapter;row=observe(a,2,10020210)
    m=a.backend.full_tactic_manager;events=[]
    a.backend.emit=lambda event,**kw:events.append(dict(event=event,**kw))
    m.submit(SimpleNamespace(sampled_action=(0,0,15),action_id='drink_stop',
             actual_mask=a.backend.action_masks()),row['read_ended'])
    observe(a,2,animation,0.)
    assert m.flask_pending is None
    e=[e for e in events if e['event']=='blue_flask_confirmation'][-1]
    assert e['status'] in ('interrupted_by_observed_locomotion_transition','interrupted')
    assert e['fp']==2 and e['reward_for_refill']==0
    assert not any(e.get('status')=='animation_confirmed' for e in events)


def test_resource_clock_scope_integrates_real_endpoints_without_filling_missing_phase(adapter):
    import copy
    from pvpbot2.resource_clock_scope import EVIDENCE
    data=json.loads((ROOT/EVIDENCE).read_text())
    for original in data['records']:
        r=copy.deepcopy(original)
        method,reason=adapter.backend._clock_scope_resolution(r,r['after'])
        assert method.startswith('resource300_') and reason is None
        assert all(x['slot']['animation_internal_id'] is None for x in r['missing'])

