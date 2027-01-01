"""Temporary refresh restriction intersects real admission, never key release."""
from copy import deepcopy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from pvpbot2.full_tactics import FullTactics, SKILL_BUFF_REFRESH_GATE_VERSION
from tests.test_full_tactics_manager import manager, frames, row
from tests.test_sprint_attack_distribution import _schema


@pytest.mark.parametrize('remaining,blocked', [(0.,False),(4.999,False),(5.,True),(60.,True)])
def test_threshold_only_intersects_new_skill_and_keeps_release(manager,remaining,blocked):
    r=row(held=('skill',));r['slots'][0].update(fire_spear_buff_observed=True,
                                             fire_spear_buff_remaining=remaining)
    manager.observe(r,control_available=True)
    before=manager.mask(np.ones(16,dtype=bool))
    manager.skill_buff_refresh_gate_version=SKILL_BUFF_REFRESH_GATE_VERSION
    after=manager.mask(np.ones(16,dtype=bool))
    assert after[18]==(before[18] and not blocked)
    assert after[19]==(before[19] and not blocked)
    assert after[20]  # SkillRelease stays possible while the actual key is held.
    np.testing.assert_array_equal(np.delete(before,[18,19]),np.delete(after,[18,19]))
    assert manager.skill_buff_refresh_gate()['blocked']==blocked


@pytest.mark.parametrize('defect',['unobserved','stale','nan','negative','boolean','gap','invalid'])
def test_unknown_is_not_a_confirmed_zero_and_never_opens_skill(manager,defect):
    r=row();own=r['slots'][0]
    own.update(fire_spear_buff_observed=True,fire_spear_buff_remaining=0.)
    if defect=='unobserved':own['fire_spear_buff_observed']=False
    if defect=='stale':own['sample_ended']-=1.
    if defect=='nan':own['fire_spear_buff_remaining']=float('nan')
    if defect=='negative':own['fire_spear_buff_remaining']=-1.
    if defect=='boolean':own['fire_spear_buff_remaining']=False
    if defect=='gap':r['external_gap']=True
    if defect=='invalid':own['valid']=False
    manager.row=r;manager.skill_buff_refresh_gate_version=SKILL_BUFF_REFRESH_GATE_VERSION
    proof=manager.skill_buff_refresh_gate()
    assert proof['blocked'] and not proof['observed'] and proof['reason']=='buff_unknown'


def test_refresh_reopens_without_reset_but_does_not_bypass_existing_gate(manager):
    manager.skill_buff_refresh_gate_version=SKILL_BUFF_REFRESH_GATE_VERSION
    for remaining in (6.,4.):
        r=row();r['slots'][0].update(fire_spear_buff_observed=True,fire_spear_buff_remaining=remaining)
        manager.observe(r,control_available=True)
        assert manager.mask(np.ones(16,dtype=bool))[18]==(remaining<5.)
    manager.gates['actions']['skill_tap']['allowed']=False
    assert not manager.mask(np.ones(16,dtype=bool))[18]


def test_version_validation_preserves_observation_and_checkpoint_shape(manager):
    cfg=deepcopy(manager.config);cfg['skill_buff_refresh_gate_version']=SKILL_BUFF_REFRESH_GATE_VERSION
    backend=SimpleNamespace(**vars(manager.backend))
    backend.schema=_schema();backend.observation_space=gym.spaces.Box(-1,1,(8433,),dtype=np.float32)
    gated=FullTactics(backend,cfg)
    assert gated.backend.schema==manager.backend.schema
    assert gated.backend.observation_space.shape==manager.backend.observation_space.shape
    assert gated.public_configuration()['skill_buff_refresh_gate_version']==SKILL_BUFF_REFRESH_GATE_VERSION
    cfg['skill_buff_refresh_gate_version']='unrecognized'
    with pytest.raises(ValueError,match='Skill buff refresh'):FullTactics(backend,cfg)
