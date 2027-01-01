from types import SimpleNamespace
import numpy as np
import pytest
from pvpbot2.guard_reset_option import GuardResetOption, OUTCOME_VERSION, INTENT_VERSION
from tests.test_guard_reset332 import prepare, frames, manager
from tests.test_guard_exploration330 import source, observations, single_cpu_thread
from tests.test_guard_reset_exploration289 import prepare as prepare_policy


def phase(r,f):
    slot=r['slots'][0]
    delta=f/30-slot['animation_elapsed_seconds']
    r['read_ended']+=delta
    slot['sample_ended']+=delta
    slot['animation_elapsed_seconds']=f/30


def choice(t):
    return SimpleNamespace(action_id='late',sampled_action=(1,1,t),
        log_probability=-.7,actual_mask=np.ones(28,bool))


@pytest.mark.parametrize('version,early',[(INTENT_VERSION,True),(OUTCOME_VERSION,False)])
def test_after_active_frames_only_for_experimental_running_heavy(manager,version,early):
    r,_,sent,_=prepare(manager,27032210)
    o=manager.guard_reset_option=GuardResetOption(manager,version=version)
    for f in (6,16,18.5,21.5):
        phase(r,f)
        assert o.entry()['allowed']==early
    phase(r,22)
    assert o.entry()['allowed']
    manager.gates['actions']['guard_hold']['allowed']=False
    o.begin(choice(10))
    assert not o.prefix_due() and not sent
    assert set(np.flatnonzero(o.mask(np.ones(28,bool))[12:]))=={0,1}
    phase(r,32.5)
    assert not o.prefix_due()
    manager.gates['actions']['guard_hold']['allowed']=True
    assert o.prefix_due()


def test_no_repeat_draw_or_forced_continuation_after_declining(manager):
    r,_,sent,_=prepare(manager,27032210)
    o=manager.guard_reset_option=GuardResetOption(manager,version=OUTCOME_VERSION)
    phase(r,22)
    o.selected(choice(0))
    phase(r,27)
    assert not o.entry()['allowed'] and o.active is None and not sent


@pytest.mark.parametrize('aid',[27032000,27032010,27032300])
def test_no_retiming_of_other_attacks(manager,aid):
    r,o,_,_=prepare(manager,aid)
    assert o.entry()['allowed']
    assert GuardResetOption(manager,version=OUTCOME_VERSION).entry()['allowed']


def test_legacy_bonus_is_removed_only_for_r2(source,tmp_path):
    import torch
    from sb3_contrib import MaskablePPO
    from pvpbot2.guard_reset_exploration import (validate_guard_reset_exploration,
        prepare_guard_reset_exploration, OUTCOME_MIX_VERSION, WHIFF_MIX_VERSION,
        boost_guard_reset_logits)
    cfg=dict(version=OUTCOME_MIX_VERSION,entry_bonus=2.,light_attack_mix=0.,
             roll_attack_mix=1/3,running_heavy_attack_mix=0.)
    old=dict(cfg,version=WHIFF_MIX_VERSION,running_heavy_attack_mix=.98)
    with pytest.raises(ValueError):
        validate_guard_reset_exploration(dict(cfg,running_heavy_attack_mix=.98))
    prepare_policy(source)
    prior,x=observations(source.policy.full_tactic_schema)
    is_heavy=prior.running_heavy_source(x)
    assert is_heavy[2:5].all() and not is_heavy[:2].any()
    a=prior.mixture(x,cfg)
    b=prior.mixture(x,old)
    torch.testing.assert_close(a[:2],b[:2])
    assert not a[2:5].any() and b[2:5].min()>.97
    logits=torch.zeros((6,27))
    result=boost_guard_reset_logits(logits,cfg,running_heavy_source=is_heavy)
    torch.testing.assert_close(result[~is_heavy],boost_guard_reset_logits(logits,old)[~is_heavy])
    assert not result[is_heavy].any()
    prepare_guard_reset_exploration(source,cfg,migrate=True)
    masks=np.zeros((6,27),bool)
    masks[:,[0,1,9,12,13,22]]=True
    masks[3,22]=False
    action,value,logp=source.policy(x,action_masks=masks)
    assert action[3,2]!=10
    v2,p2,ent=source.policy.evaluate_actions(x,action,action_masks=masks)
    torch.testing.assert_close(p2,logp)
    torch.testing.assert_close(value,v2)
    source.save(tmp_path/'experiment')
    fresh=MaskablePPO.load(tmp_path/'experiment',device='cpu')
    _,p3,e3=fresh.policy.evaluate_actions(x,action,action_masks=masks)
    torch.testing.assert_close(logp,p3)
    torch.testing.assert_close(ent,e3)
