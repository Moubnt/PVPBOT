import numpy as np
import pytest
import torch
from pvpbot2.guard_reset_exploration import WHIFF_MIX_VERSION, validate_guard_reset_exploration
from pvpbot2.guard_reset_option import GuardResetOption, CADENCE_VERSION
from pvpbot2.guard_reset_execution import BLOCK_PHASES
from tests.test_guard_exploration330 import source, observations, single_cpu_thread
from tests.test_guard_reset_exploration289 import prepare
from tests.test_full_tactics_manager import manager, frames
from tests.test_guard_reset_option289 import prepare as prepare_option

CFG = dict(version=WHIFF_MIX_VERSION, entry_bonus=2., light_attack_mix=.5,
           roll_attack_mix=1/3, running_heavy_attack_mix=.98)


def test_current_attack_allows_whiff_but_not_invalid_source(source):
    prepare(source); p,x=observations(source.policy.full_tactic_schema)
    b=x[:,:p.rows*p.width].reshape(6,p.rows,p.width)
    b[:,:,p.indices['enemy_hp_fraction']]=1  # no HP drops anywhere
    expected=torch.tensor([.5,1/3,.98,.98,.98,0])
    torch.testing.assert_close(p.mixture(x,CFG),expected)
    for i in range(6):torch.testing.assert_close(p.mixture(x[i:i+1],CFG),expected[i:i+1])
    if torch.cuda.is_available():torch.testing.assert_close(p.mixture(x.cuda(),CFG).cpu(),expected)
    b[:,-1,p.indices['self_frame_phase_known']]=0
    assert not p.mixture(x,CFG).any()
    assert validate_guard_reset_exploration(CFG)==CFG
    with pytest.raises(ValueError):validate_guard_reset_exploration({**CFG,'light_hit_mix':.5})


@pytest.mark.parametrize('ident',list(BLOCK_PHASES))
def test_last_sample_before_Block_is_no_longer_lost(manager,ident):
    row=prepare_option(manager,ident)
    old=manager.guard_reset_option
    new=GuardResetOption(manager,version=CADENCE_VERSION)
    own=row['slots'][0];b=BLOCK_PHASES[ident]
    own['animation_elapsed_seconds']=b-1/60
    assert not old.entry()['allowed'] and new.entry()['allowed']
    manager.gates['actions']['guard_hold']['allowed']=False
    assert not new.entry()['allowed']
    manager.gates['actions']['guard_hold']['allowed']=True
    own['animation_elapsed_seconds']=b+.001
    assert not new.entry()['allowed']
    own['animation_elapsed_seconds']=b-1/60
    row['input']['pending']={'light':'other'}
    assert not new.entry()['allowed']


def test_v5_policy_keeps_sampling_replay_mask_and_saved_contract(source,tmp_path):
    from pvpbot2.guard_reset_exploration import prepare_guard_reset_exploration
    from sb3_contrib import MaskablePPO
    prepare(source);p,x=observations(source.policy.full_tactic_schema)
    prepare_guard_reset_exploration(source,CFG,migrate=True)
    masks=np.zeros((6,27),bool);masks[:,[0,1,9,12,13,22]]=True;masks[3,22]=False
    a,v,lp=source.policy(x,action_masks=masks)
    v2,lp2,h=source.policy.evaluate_actions(x,a,action_masks=masks)
    torch.testing.assert_close(lp,lp2);torch.testing.assert_close(v,v2)
    assert a[3,2]!=10
    source.save(tmp_path/'v5');loaded=MaskablePPO.load(tmp_path/'v5',device='cpu')
    assert loaded.policy.guard_reset_exploration==CFG
    _,lp3,h3=loaded.policy.evaluate_actions(x,a,action_masks=masks)
    torch.testing.assert_close(lp,lp3);torch.testing.assert_close(h,h3)
