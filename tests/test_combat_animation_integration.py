from copy import deepcopy

import numpy as np

from pvpbot2.animation_categories import AnimationVocabulary, APPENDED_NAMES, PREFIX_DIMENSION
from pvpbot2.frame_data import FrameData


def test_categories_preserve_frame_prefix_and_running_source_masks():
    from tests.test_full_pvp_env import FullPVPTests, rows, own_action_row
    fixture = FullPVPTests(methodName='runTest')
    fixture.frames = FrameData.load()
    vocabulary = AnimationVocabulary.from_frames(fixture.frames, observed_ids=[10020210, 10000000])
    source = rows(enemy_death=None, count=10)
    source[0] = own_action_row(source[0], 10020210, .3)
    source[0]['input']['held'] = ['s', 'space']
    kwargs = dict(control_profile='mobile_defense_light', start_protocol='armed_commit_v2', movement_decision_seconds=.15,
                  sprint_decision_seconds=1.4, append_light_wait_observation=True)
    try:
        old = fixture.backend(deepcopy(source), **kwargs)
        new = fixture.backend(deepcopy(source), **kwargs,
            animation_vocabulary=vocabulary.manifest(), sprint_attack_direction_gate=True)
        np.testing.assert_array_equal(new.current.observation[:7930], old.current.observation)
        assert new.observation_space.contains(new.current.observation)
        assert new._sprint_attack_proof['observedrunning']
        assert new._sprint_attack_proof['attackblocked']
        assert not new.action_masks()[14:16].any()
        flag = PREFIX_DIMENSION + APPENDED_NAMES.index('self_running_attack_direction_guard')
        assert new.current.observation[flag] == 1
        # Forward actual state reopens the BASE attack mask, with sampled
        # direction further restricted by the policy's joint distribution.
        second = own_action_row(source[1], 10020210, .35)
        second['input']['held'] = ['w', 'space']
        new.local.row = second
        new.current = new._frame(second)
        assert not new._sprint_attack_proof['attackblocked']
        assert new.action_masks()[14]
        # None stays an ordinary, immediately available decision.
        assert new.action_masks()[12]
        new._clear_round_state()
        assert not new.animation_category_encoder._rows
    finally:
        fixture.doCleanups()


def test_actual_three_row_holes_pass_only_after_existing_endpoint_quality_checks():
    import json
    from pathlib import Path
    from tests.test_full_pvp_env import FullPVPTests
    from pvpbot2.light_chain_clock_scope import ACTUAL_RECORDS, EVIDENCE_SHA256
    fixture = FullPVPTests(methodName='runTest')
    fixture.frames = FrameData.load()
    evidence = json.loads((Path(__file__).resolve().parents[1] / ACTUAL_RECORDS).read_text(encoding='utf-8'))
    try:
        backend = fixture.backend()
        for item in evidence['records']:
            hole = deepcopy(item)
            method, reason = backend._clock_scope_resolution(hole, hole['after'])
            assert method is not None and reason is None
            assert hole['additional_scope_evidence_sha256'] == EVIDENCE_SHA256
            assert all(row['slot']['animation_elapsed_seconds'] is None for row in hole['missing'])
            changed = deepcopy(item)
            changed['after']['slot']['animation_elapsed_seconds'] = None
            assert backend._clock_scope_resolution(changed, changed['after'])[0] is None
    finally:
        fixture.doCleanups()
