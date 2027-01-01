from types import SimpleNamespace

import numpy as np
import pytest

from pvpbot2.attack_animation_gate import observed_attack_animation
from pvpbot2.frame_data import FrameData
from pvpbot2.live_env import LiveBackend
from pvpbot2.roll_timing_gate import CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS


@pytest.fixture(scope="module")
def frames():
    return FrameData.load()


def enemy(identity=27032000, phase=0., **updates):
    row=dict(valid=True, animation_clock_observed=True,
             animation_a=10000000,
             animation_b=identity,
             animation_internal_id=identity, animation_elapsed_seconds=phase,
             sample_ended=10.)
    row.update(updates)
    return row


def test_real_table_opens_startup_and_recovery_but_not_idle_or_unknown(frames):
    for phase in (0., .2, 1.0):
        p=observed_attack_animation(frames,enemy(phase=phase),now=10.01)
        assert p['allowed'] and p['attack_windows']
    assert not observed_attack_animation(frames,enemy(10000000),now=10.01)['allowed']
    assert not observed_attack_animation(frames,enemy(987654321),now=10.01)['allowed']


def test_A_or_B_opens_immediately_even_when_internal_clock_is_unknown_or_lagging(frames):
    row=enemy();row.update(animation_clock_observed=False,animation_internal_id=10000000,
                          animation_elapsed_seconds=None)
    proof=observed_attack_animation(frames,row,now=10.01)
    assert proof['allowed'] and proof['matched_channels']==['animation_b']
    row.update(animation_a=27032000,animation_b=10000000)
    proof=observed_attack_animation(frames,row,now=10.01)
    assert proof['allowed'] and proof['matched_channels']==['animation_a']
    row.update(animation_a=10000000,animation_b=10000000,animation_internal_id=27032000)
    assert not observed_attack_animation(frames,row,now=10.01)['allowed']


def test_stale_unknown_B_close_and_bullet_proxy_membership_are_distinct(frames):
    assert not observed_attack_animation(frames,enemy(),now=10.2)['allowed']
    row=enemy();row['read_errors']={'animation_b':'read_failed'}
    assert not observed_attack_animation(frames,row,now=10.01)['allowed']
    class BulletOnly:
        def describe(self, identity, phase):
            assert phase is None
            return dict(animation_known=True,attacks_known=True,attack_windows=[],
                        bullet_spawn_windows=([dict(start_seconds=.3)] if identity==27032000 else []))
    proof=observed_attack_animation(BulletOnly(),enemy(),now=10.01)
    assert proof['allowed'] and proof['bullet_windows']
    assert proof['channels']['animation_b']['nearby_bullet_proxy_membership']
    assert proof['reason']=='known_nearby_bullet_proxy_animation_animation_b'


def test_real_bullet_only_table_entry_opens_as_close_range_proxy(frames):
    # Shield of Night's listed Bullet entry has no direct Attack window.
    proof=observed_attack_animation(frames,enemy(952040000),now=10.01)
    assert proof['allowed'] and not proof['attack_windows'] and proof['bullet_windows']
    assert proof['reason']=='known_nearby_bullet_proxy_animation_animation_b'


def test_unverified_remote_candidate_remains_a_default_nearby_bullet_proxy(frames):
    proof=observed_attack_animation(frames,enemy(CLAWS_OF_NIGHT_REMOTE_BULLET_CANDIDATE_ANIMATION_IDS[0]),now=10.01)
    assert proof['allowed'] and proof['bullet_windows']


def test_each_A_B_field_has_its_own_trustworthiness_proof(frames):
    row=enemy(animation_a=27032000, animation_b=10000000,
              read_errors={'animation_a':'read_failed'})
    proof=observed_attack_animation(frames,row,now=10.01)
    assert not proof['allowed']
    assert not proof['channels']['animation_a']['trusted']
    assert proof['channels']['animation_b']['trusted']
    row.update(animation_b=27032000)
    proof=observed_attack_animation(frames,row,now=10.01)
    assert proof['allowed'] and proof['matched_channels']==['animation_b']


def test_boolean_or_explicitly_unobserved_A_never_establishes_membership(frames):
    for updates in ({'animation_a':True, 'animation_b':10000000},
                    {'animation_a':27032000, 'animation_a_observed':False, 'animation_b':10000000}):
        proof=observed_attack_animation(frames,enemy(**updates),now=10.01)
        assert not proof['allowed']


def test_live_gate_defaults_to_the_hard_rule_and_supports_diagnostic_opt_out(tmp_path):
    assert LiveBackend(tmp_path,tmp_path/'default','default',stage='A_roll').roll_attack_animation_gate
    assert not LiveBackend(tmp_path,tmp_path/'diagnostic','diagnostic',stage='A_roll',
                           roll_attack_animation_gate=False).roll_attack_animation_gate


def test_mask_uses_source_observation_does_not_override_pending_or_none():
    b=object.__new__(LiveBackend)
    b.stage='A_roll';b.roll_attack_animation_gate=True
    b.local=SimpleNamespace(row={'slots':[{'hp':100,'animation_a':10000000,'animation_b':10000000}]*2},
                            runtime=SimpleNamespace(snapshot=lambda:dict(pending={})))
    b.roll_primitive=SimpleNamespace(snapshot=lambda:dict(deadline=None))
    b._roll_gate_evidence=dict(allowed=False)
    np.testing.assert_array_equal(np.where(b.action_masks())[0],[0,9,12])
    # A newer raw row cannot retroactively change the mask used for s_t.
    b.local.row['slots'][1]['animation_a']=27032000
    assert not b.action_masks()[13]
    b._roll_gate_evidence=dict(allowed=True)
    assert b.action_masks()[13]
    b.local.runtime.snapshot=lambda:dict(pending={'space':{}})
    assert not b.action_masks()[13] and b.action_masks()[12]
    b.local.runtime.snapshot=lambda:dict(pending={})
    b.roll_attack_animation_gate=False;b._roll_gate_evidence=dict(allowed=False)
    assert b.action_masks()[13]


def test_verified_internal_jump_opens_before_public_channels_and_exposes_window(frames):
    row=enemy(27033230, phase=0., animation_a=10202000, animation_b=10202000,
              animation_duration_seconds=1.5)
    proof=observed_attack_animation(frames,row,now=10.01)
    assert proof['allowed'] and proof['matched_channels']==['animation_internal_id']
    assert proof['attack_windows'][0]['start_seconds']==.5
    for update in (dict(animation_clock_observed=False),
                   dict(animation_duration_seconds=None),
                   dict(animation_elapsed_seconds=float('nan')),
                   dict(animation_elapsed_seconds=2.),
                   dict(read_errors={'animation_clock':'unstable'})):
        assert not observed_attack_animation(frames,dict(row,**update),now=10.01)['allowed']
    assert not observed_attack_animation(frames,row,now=10.2)['allowed']
