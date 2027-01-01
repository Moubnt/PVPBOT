"""A can reuse the D 7926 policy layout while movement remains disabled."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pvpbot2.boundary_ppo import BoundaryFrame
from pvpbot2.frame_data import FrameData
from pvpbot2.lifecycle_observation_env import LifecycleObservationBackend
from pvpbot2.live_env import LiveBackend
from pvpbot2.full_pvp_env import FullPVPBackend


class FakeFrames:
    manifest={"catalog":{"sha256":"0"*64}}
    def describe(self,*args):
        return {}


@pytest.fixture(autouse=True)
def fake_frames(monkeypatch):
    monkeypatch.setattr(FrameData,"load",classmethod(lambda cls:FakeFrames()))


def test_a_7926_matches_d_schema_without_opening_movement(tmp_path,monkeypatch):
    a=LifecycleObservationBackend(tmp_path,tmp_path/"a","a",stage="A_roll",append_defense_cadence=True,
                                  roll_attack_animation_gate=False)
    d=FullPVPBackend(tmp_path,tmp_path/"d","d",control_profile="joint_defense",start_protocol="armed_commit_v2",
                     movement_decision_seconds=.25,sprint_decision_seconds=.6)
    assert a.observation_space.shape==d.observation_space.shape==(7926,)
    assert a.fixed_normalization()["schema"]==d.fixed_normalization()["schema"]
    before=np.linspace(-1,1,7918,dtype=np.float32)
    old=BoundaryFrame(before,"a:1","a",1.)
    monkeypatch.setattr(LiveBackend,"_frame",lambda *_:old)
    a.ledger.dead_latched=(True,False)
    a.active=True
    actual=a._frame({})
    np.testing.assert_array_equal(actual.observation[:7918],before)
    np.testing.assert_array_equal(actual.observation[7918:],[1,0,0,0,0,0,0,0])
    a.active=False
    np.testing.assert_array_equal(a._frame({}).observation[7918:],np.zeros(8))
    a.local=SimpleNamespace(row={"slots":[{"hp":100,"animation_a":10000000,"animation_b":10000000}]*2},
                            runtime=SimpleNamespace(snapshot=lambda:{"pending":{}}))
    mask=a.action_masks()
    np.testing.assert_array_equal(np.where(mask)[0],[0,9,12,13])


def test_default_a_suffix_unchanged_and_explicit_flag_required(tmp_path):
    a=LifecycleObservationBackend(tmp_path,tmp_path/"a","a",stage="A_roll")
    assert a.observation_space.shape==(7922,)
    assert a.fixed_normalization()["schema"]["flat_shape"]==[7922]
    with pytest.raises(ValueError,match="explicit boolean"):
        LifecycleObservationBackend(tmp_path,tmp_path/"b","b",append_defense_cadence=1)


def test_live_start_preserves_explicit_cost_with_fake_devices(tmp_path,monkeypatch):
    backend=LiveBackend(tmp_path,tmp_path/"a","a",stage="A_roll",roll_request_cost=.002)
    assert backend.ledger.reward_config.roll_request_cost==.002
    class FakeLocal:
        def __init__(self,*args,**kwargs):
            self.row=None
        def start(self):pass
        def stop(self,*args):pass
    class FakePartner:
        def __init__(self,*args,**kwargs):self.latest={}
        def start(self,**kwargs):pass
        def revoke_lease(self,*args):pass
    monkeypatch.setitem(sys.modules,"pvpbot2.local_game",SimpleNamespace(LocalGame=FakeLocal))
    monkeypatch.setitem(sys.modules,"pvpbot2.partner",SimpleNamespace(Partner=FakePartner))
    monkeypatch.setitem(sys.modules,"pvpbot2.game_semantics",SimpleNamespace(
        verify_game_semantics=lambda _: {"enabled":True,"mechanism_id":"test_only"}))
    backend.start()
    config=backend.ledger.reward_config
    assert config.roll_request_cost==.002 and config.verified_mod_terminal_settlement
    assert config.damage_dealt_weight==0 and config.mechanism_id=="test_only"
    assert backend.public_configuration()["reward"]["roll_request_cost"]==.002
