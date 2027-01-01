from copy import deepcopy

import numpy as np
import pytest

from pvpbot2.animation_categories import (
    AnimationCategoryEncoder, AnimationVocabulary, CANDIDATE_ORDER, HISTORY_COUNT, INVALID_TOKEN,
    PAD_TOKEN, PREFIX_DIMENSION, ROW_NAMES, SCHEMA, TAIL_DIMENSION, TOKEN_OFFSETS, UNKNOWN_TOKEN,
    animation_category_observation_space, make_animation_category_schema, validate_animation_category_schema,
)


def raw(now, identity=10000000, **changes):
    return {"valid": True, "sample_ended": now, "animation_a": identity, "animation_b": identity,
            "animation_a_observed": True, "animation_b_observed": True,
            "animation_internal_id": identity, "animation_clock_observed": True,
            "animation_elapsed_seconds": .2, "animation_duration_seconds": 1., **changes}


def vocabulary():
    return AnimationVocabulary((10000000, 10002000, 27030000), {"source": "test_reliable_raw"})


def matrix(tail):
    return tail[:HISTORY_COUNT * len(ROW_NAMES)].reshape(HISTORY_COUNT, len(ROW_NAMES))


def test_exact_dictionary_unknown_invalid_padding_and_fingerprint():
    vocab = vocabulary()
    assert vocab.token(10000000) == 3
    assert vocab.token(888888888) == UNKNOWN_TOKEN
    assert vocab.token(10000000, valid=False) == INVALID_TOKEN
    assert vocab.token(-1) == INVALID_TOKEN
    assert vocab.token(True) == INVALID_TOKEN
    assert PAD_TOKEN not in [vocab.token(i) for i in vocab.identities]
    assert AnimationVocabulary.from_manifest(vocab.manifest()).manifest() == vocab.manifest()
    corrupt = vocab.manifest()
    corrupt["identities"].reverse()
    with pytest.raises(ValueError):
        AnimationVocabulary.from_manifest(corrupt)


def test_actual_chronological_31_row_history_age_and_reset():
    encoder = AnimationCategoryEncoder(vocabulary())
    for tick in range(31):
        now = 10 + tick * .05
        own = 10000000 if tick % 2 == 0 else 10002000
        tail = encoder.encode([raw(now, own), raw(now)], now=now)
    rows = matrix(tail)
    np.testing.assert_array_equal(rows[:, 0], np.ones(31))
    np.testing.assert_allclose(rows[:, 1], np.arange(30, -1, -1) / 30, atol=1e-7)
    np.testing.assert_array_equal(rows[:, 2], [3 if i % 2 == 0 else 4 for i in range(31)])
    assert tail.shape == (TAIL_DIMENSION,) and tail.dtype == np.float32
    encoder.reset("new_round")
    tail = encoder.encode([raw(20), raw(20)], now=20)
    assert np.count_nonzero(matrix(tail)[:, 0]) == 1
    assert not matrix(tail)[:-1].any()


def test_clock_failure_does_not_invent_internal_id_or_destroy_reliable_A_B():
    encoder = AnimationCategoryEncoder(vocabulary())
    own = raw(1, animation_clock_observed=False)
    enemy = raw(1, 888888888, animation_a_observed=False,
                read_errors={"animation_b": "unreadable"})
    tail = encoder.encode([own, enemy], now=1)
    row = dict(zip(ROW_NAMES, matrix(tail)[-1]))
    assert row["self_animation_a_token"] == 3 and row["self_animation_b_token"] == 3
    assert row["self_animation_internal_id_token"] == INVALID_TOKEN
    assert row["self_animation_internal_id_valid"] == 0
    assert row["enemy_animation_a_token"] == row["enemy_animation_b_token"] == INVALID_TOKEN
    assert row["enemy_animation_internal_id_token"] == UNKNOWN_TOKEN
    assert row["enemy_animation_internal_id_valid"] == 1
    tail = encoder.encode([raw(1.05), raw(1.05, animation_b_observed=False)], now=1.05)
    assert matrix(tail)[-1, ROW_NAMES.index("enemy_animation_b_valid")] == 0


def test_same_identity_restart_retains_token_and_sets_observed_restart():
    encoder = AnimationCategoryEncoder(vocabulary())
    encoder.encode([raw(1, animation_elapsed_seconds=.8), raw(1)], now=1)
    row = matrix(encoder.encode([raw(1.05, animation_elapsed_seconds=.01), raw(1.05)], now=1.05))[-1]
    assert row[ROW_NAMES.index("self_internal_restarted")] == 1
    assert row[ROW_NAMES.index("self_animation_internal_id_token")] == 3


def test_stale_repeated_and_large_gap_never_manufacture_rows():
    encoder = AnimationCategoryEncoder(vocabulary())
    encoder.encode([raw(1), raw(1)], now=1)
    repeated = encoder.encode([raw(1), raw(1)], now=1.05)
    assert not matrix(repeated).any()
    assert encoder.last_diagnostics["reset_reason"] == "repeated_raw_sample"
    encoder.encode([raw(1.10), raw(1.10)], now=1.10)
    stale = encoder.encode([raw(1.10), raw(1.10)], now=1.25)
    assert not matrix(stale).any()
    after_gap = encoder.encode([raw(2), raw(2)], now=2)
    assert np.count_nonzero(matrix(after_gap)[:, 0]) == 1
    with pytest.raises(ValueError, match="non-increasing"):
        encoder.encode([raw(2), raw(2)], now=2)


def test_candidate_ids_only_when_current_binding_verified_and_guard_is_boolean():
    encoder = AnimationCategoryEncoder(vocabulary())
    tail = encoder.encode([raw(1), raw(1)], now=1,
                          candidate_ids={"roll": 10000000, "light": 27030000, "heavy": 888888888},
                          candidate_valid={"roll": False, "light": True, "heavy": True},
                          self_running_attack_direction_guard=True)
    np.testing.assert_array_equal(tail[-7:], [INVALID_TOKEN, 0, 5, 1, UNKNOWN_TOKEN, 1, 1])
    tail = encoder.encode([raw(2, valid=False), raw(2)], now=2,
                          candidate_ids={"light": 27030000}, candidate_valid={"light": True},
                          self_running_attack_direction_guard=True)
    assert tail[-1] == 0 and tail[-4] == 0


def test_real_catalog_union_keeps_non_table_locomotion_distinct():
    from pvpbot2.frame_data import FrameData
    frames = FrameData.load()
    vocab = AnimationVocabulary.from_frames(frames, observed_ids=[10002000, 10000000, 10002000],
                                            observed_source="test reliable locomotion")
    assert vocab.token(10000000) > INVALID_TOKEN
    assert vocab.token(10002000) > INVALID_TOKEN
    assert vocab.token(10000000) != vocab.token(10002000)
    assert vocab.manifest() == AnimationVocabulary.from_frames(
        frames, observed_ids=[10000000, 10002000], observed_source="test reliable locomotion").manifest()
