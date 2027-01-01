"""Real timestamp semantics; no game/node/control or model update."""
from copy import deepcopy

import numpy as np
import pytest

from pvpbot2.animation_categories import (AnimationCategoryEncoder, AnimationVocabulary,
    HISTORY_COUNT, ROW_NAMES, make_animation_category_schema, validate_animation_category_schema)
from pvpbot2.live_io import LiveSampler
from pvpbot2.observation_runtime import HistoryConfig, ObservationRuntime
from pvpbot2.sprint_turn_guard import SprintTurnGuard
from pvpbot2.timed_history import ACTUAL_TIME_HISTORY_V1, select_actual_history


class Frames:
    manifest = {"catalog": {"sha256": "offline_history_test"}}
    def describe(self, *_):
        return {}


def raw(now, *, phase=.5, **extra):
    return dict(valid=True, sample_ended=now, hp=100, max_hp=100,
        stamina_raw=80, max_stamina=100, position_x=now, position_y=0, position_z=1,
        facing_x=1, facing_z=0, animation_a=10000000, animation_b=10000000,
        animation_internal_id=10000000, animation_clock_observed=True,
        animation_elapsed_seconds=phase, animation_duration_seconds=2., **extra)


def setup(period=1/60, **config_changes):
    config = HistoryConfig(control_period_s=period, short_sampling_version=ACTUAL_TIME_HISTORY_V1,
                           **config_changes)
    return (ObservationRuntime(Frames(), config),
            AnimationCategoryEncoder(AnimationVocabulary((10000000,), {}), history_config=config))


def category_matrix(tail):
    return tail[:HISTORY_COUNT*len(ROW_NAMES)].reshape(HISTORY_COUNT, len(ROW_NAMES))


def build(runtime, encoder, now, *, phase=.5, actors=None):
    actors = actors or [raw(now, phase=phase), raw(now)]
    observation = runtime.build(actors, now=now)
    tail = encoder.encode(actors, now=now, reset_reason=observation.history_reset_reason)
    return observation, category_matrix(tail)


def test_sixty_hz_keeps_current_and_full_short_long_horizons_aligned():
    runtime, encoder = setup(max_gap_s=.025)
    for tick in range(301):
        now = 10 + tick/60
        observation, categories = build(runtime, encoder, now)
    short = np.asarray(observation.short)
    assert short.shape[0] == 31 and len(observation.long) == 21
    np.testing.assert_array_equal(short[:, 0], np.ones(31))
    np.testing.assert_allclose(short[:, 1], np.arange(30, -1, -1)/30, atol=1e-7)
    np.testing.assert_allclose(categories[:, :2], short[:, :2], atol=1e-7)
    assert observation.long[0][1] == pytest.approx(1.)
    assert short[-1, 1] == 0
    assert len(runtime._short) == 91  # Actual high-frequency samples retained, not replicated.


def test_irregular_timestamps_align_both_histories_and_keep_latest_sample():
    runtime, encoder = setup(max_gap_s=.025)
    now = 2.
    for index in range(120):
        now += (.015, .017, .018, .016)[index % 4]
        observation, categories = build(runtime, encoder, now)
    short = np.asarray(observation.short)
    np.testing.assert_allclose(categories[:, :2], short[:, :2], atol=1e-7)
    selected_times = now - short[short[:, 0] == 1, 1] * 1.5
    assert len(set(selected_times)) == len(selected_times)
    assert selected_times[-1] == now
    assert now-selected_times[0] >= 1.475
    assert all(any(abs(t-real[0]) < 1e-9 for real in runtime._short) for t in selected_times)


def test_restart_between_selected_samples_survives_both_encoders():
    runtime, encoder = setup()
    for tick in range(10):
        observation, categories = build(runtime, encoder, 1+tick/60, phase=.8 if tick < 4 else .01)
    short_index = observation.diagnostics['short_feature_names'].index('self_same_id_restarted')
    selected_row = observation.short[-3]
    assert 1+9/60-selected_row[1]*1.5 == pytest.approx(1.05)
    assert selected_row[short_index] == 1
    assert categories[-3, ROW_NAMES.index('self_internal_restarted')] == 1


def test_missing_age_bins_are_absent_never_repeated_or_interpolated():
    source = [(1., [1]), (1.02, [2]), (1.15, [3])]
    selected = select_actual_history(source, now=1.15, count=31, period_s=.05, horizon_s=1.5)
    present = [row for row in selected if row is not None]
    assert present == [(1., [1]), (1.15, [3])]
    assert selected[-2] is None and selected[-3] is None


def test_gap_is_external_boundary_and_repeated_raw_timestamps_do_not_become_samples():
    runtime, encoder = setup(max_gap_s=.025)
    build(runtime, encoder, 1.)
    observation, categories = build(runtime, encoder, 1.1)
    assert observation.external_interrupt and observation.history_reset_reason == 'observation_gap'
    assert sum(row[0] for row in observation.short) == 1 and sum(categories[:, 0]) == 1
    repeated, categories = build(runtime, encoder, 1.11, actors=[raw(1.1), raw(1.1)])
    assert repeated.external_interrupt and repeated.history_reset_reason == 'repeated_raw_sample'
    assert not np.asarray(repeated.short).any() and not categories.any()


def test_default_fifty_ms_outputs_unchanged_and_manifest_is_explicit_only_on_opt_in():
    old_runtime = ObservationRuntime(Frames())
    old_encoder = AnimationCategoryEncoder(AnimationVocabulary((10000000,), {}))
    runtime, encoder = setup(.05)
    for tick in range(105):
        now = 1 + tick*.05
        phase = .8 if tick % 4 else .01
        old, old_categories = build(old_runtime, old_encoder, now, phase=phase)
        actual, categories = build(runtime, encoder, now, phase=phase)
        assert actual.policy_vector() == old.policy_vector()
        np.testing.assert_array_equal(categories, old_categories)
    legacy = old_runtime.schema_manifest()
    assert 'history_sampling' not in legacy
    assert 'control_period_s' not in legacy['config']
    assert 'short_sampling_version' not in legacy['config']
    updated = runtime.schema_manifest()
    assert updated['sha256'] != legacy['sha256']
    assert updated['history_sampling']['version'] == ACTUAL_TIME_HISTORY_V1


def test_category_schema_records_and_validates_same_actual_time_rule():
    runtime, _ = setup(max_gap_s=.025)
    runtime.build([{}, {}], now=0)
    prefix = runtime.schema_manifest()
    dimension = 7918
    for name in ('life', 'cadence', 'wait'):
        prefix = dict(prefix_schema=prefix, prefix_dimension=dimension, flat_shape=[dimension+4],
                      appended_names=[f'{name}_{i}' for i in range(4)])
        dimension += 4
    schema = make_animation_category_schema(prefix, AnimationVocabulary((10000000,), {}))
    validate_animation_category_schema(schema)
    assert schema['control_period_s'] == 1/60 and schema['target_period_s'] == .05
    assert schema['freshness']['max_gap_s'] == .025
    changed = deepcopy(schema)
    changed['control_period_s'] = .05
    with pytest.raises(ValueError, match='fingerprint'):
        validate_animation_category_schema(changed)


def test_sixty_hz_neutral_samples_still_require_150ms_to_allow_reversal():
    guard = SprintTurnGuard(enabled=True)  # Keep measured 50ms logical tick.
    guard.observe('s0', 1., dict(enabled=True, held=['s', 'space'], pending={}), control_available=True)
    for tick in range(1, 9):
        guard.observe(f'n{tick}', 1+tick/60, dict(enabled=True, held=['space'], pending={}), control_available=True)
        assert not guard.mask(np.ones(16, dtype=bool))[1]
    guard.observe('n9', 1.15, dict(enabled=True, held=['space'], pending={}), control_available=True)
    assert guard.mask(np.ones(16, dtype=bool))[1]


def test_sampler_defaults_and_new_gap_are_explicit_without_starting_devices(tmp_path):
    legacy = LiveSampler(tmp_path/'legacy', hp_micro=False)
    fast = LiveSampler(tmp_path/'fast', period_s=1/60, hp_micro=False)
    assert (legacy.period_s, legacy.max_gap_s) == (.05, .075)
    assert fast.max_gap_s == pytest.approx(.025)
    assert fast.diagnostics_snapshot()['control_period_s'] == 1/60
    assert fast.thread is None and legacy.thread is None
    with pytest.raises(ValueError):
        LiveSampler(tmp_path/'bad', period_s=float('nan'), hp_micro=False)
    with pytest.raises(ValueError):
        HistoryConfig(control_period_s=1/60)
