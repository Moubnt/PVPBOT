"""Pure rows/fake actor; no real owner, network, input runtime or GPU."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pvpbot2.frame_data import FrameData
from pvpbot2.frozen_actor_numpy import json_sha, masked_distribution, choose_actions
from pvpbot2.frozen_model_opponent import (EquipmentBinding, FrozenModelOpponent,
    FrozenOpponentInputError, LifecycleObservation)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def resources():
    frames = FrameData.load(ROOT/'data/frame_data')
    manifest = json.loads((ROOT/'runs/analysis/frozen_actor_numpy_001/actor/manifest.json').read_text(encoding='utf-8'))
    return frames, manifest['normalization']


class FakeActor:
    def __init__(self, norm):
        self.normalization_sha256 = json_sha(norm)
        self.manifest = {'source': {'policy_version': 23}}
        self.desired = (0, 0, 1)

    def predict(self, observation, masks, *, rng, deterministic):
        logits = np.zeros(16, np.float32)
        for offset, action in zip((0, 9, 12), self.desired): logits[offset+action] = 10
        probs, logs = masked_distribution(logits, masks)
        action, logp = choose_actions(probs, logs, deterministic=True)
        return {'action': action, 'log_prob': logp, 'raw_logits': logits, 'probabilities': probs}


def row(at=1., sequence=10):
    slots = []
    for i in (0, 1):
        slots.append(dict(slot=i, local_id=11+i, valid=True, sample_ended=at-.0001,
            hp=100, max_hp=100, stamina_raw=-8 if i == 1 else 148, max_stamina=148,
            animation_a=10000000, animation_b=10000000, animation_internal_id=10000000,
            animation_elapsed_seconds=.5, animation_duration_seconds=3., animation_speed=1.,
            animation_clock_observed=True, animation_clock_status='observed',
            position_x=float(i), position_y=0., position_z=0., facing_x=1. if i == 0 else -1., facing_z=0.))
    return dict(sequence=sequence, read_ended=at, slots=slots, external_gap=False,
                input=dict(enabled=True, fault_reason=None, held=[], pending={}))


@pytest.fixture
def opponent(resources):
    frames, norm = resources
    obj = FrozenModelOpponent(FakeActor(norm), frames, normalization=norm)
    obj.reset('round1', seed=17, identities=(11, 12), equipment=EquipmentBinding('f27', 'a'*64, True))
    return obj


def observe(obj, sample, **kwargs):
    return obj.observe(sample, round_id=obj.round_id, configuration_id='f27', equipment_still_verified=True,
                       lifecycle=kwargs.pop('lifecycle', LifecycleObservation(sample['read_ended'])), **kwargs)


def test_import_without_training_or_device_modules():
    code = ('import sys; import pvpbot2.frozen_model_opponent; '
            'assert "torch" not in sys.modules; assert "gymnasium" not in sys.modules; '
            'assert "pymem" not in sys.modules; assert "pvpbot2.input_runtime" not in sys.modules')
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=15)
    assert done.returncode == 0, done.stderr


def test_none_forward_hold_raw_action_and_later_release(opponent):
    first = row(); observe(opponent, first)
    chosen = opponent.decide(runtime_state=first['input'], now=1.002, deterministic=True)
    result = opponent.prepare_execution(chosen, submitted_at=1.004, runtime_state=first['input'])
    assert chosen.sampled_action == (0, 0, 1) and result['request']['direction'] == 1
    assert opponent.last_action_at == 1.002 and opponent.last_tactic == 'roll'
    later = row(1.05, 11); later['input']['held'] = ['w']
    built = observe(opponent, later)
    chosen = opponent.decide(runtime_state=later['input'], now=1.052, deterministic=True)
    assert not chosen.actual_mask[13] and chosen.sampled_action == (0, 0, 0)
    result = opponent.prepare_execution(chosen, submitted_at=1.054, runtime_state=later['input'])
    assert result['request']['direction'] == 1
    assert opponent.last_tactic == 'roll' and opponent.last_action_at == 1.002
    later = row(1.10, 12); observe(opponent, later)
    opponent.actor.desired = (0, 0, 0)
    chosen = opponent.decide(runtime_state=later['input'], now=1.106, deterministic=True)
    result = opponent.prepare_execution(chosen, submitted_at=1.108, runtime_state=later['input'])
    assert result['request']['direction'] == 0 and result['primitive']['expired']
    assert built.vector.shape == (7922,) and not built.vector.flags.writeable


def test_latest_runtime_mask_is_distinct_from_row_snapshot(opponent):
    first = row(); observe(opponent, first)
    newest = deepcopy(first['input']); newest['pending'] = {'space': {}, 'light': {}}
    mask = opponent.action_masks(runtime_state=newest, now=1.002)
    assert mask[:9].all() and not mask[13] and not mask[14]
    assert mask[9] and not mask[10:12].any() and not mask[15]


def test_new_explicit_direction_cancels_old_forward_primitive(opponent):
    first = row(); observe(opponent, first)
    chosen = opponent.decide(runtime_state=first['input'], now=1.002)
    opponent.prepare_execution(chosen, submitted_at=1.004, runtime_state=first['input'])
    next_row = row(1.05,11); observe(opponent,next_row)
    opponent.actor.desired = (3,0,0)
    chosen = opponent.decide(runtime_state=next_row['input'], now=1.052)
    result = opponent.prepare_execution(chosen, submitted_at=1.054, runtime_state=next_row['input'])
    assert result['request']['direction'] == 3 and result['primitive']['cancelled_by_direction']


@pytest.mark.parametrize('kind', ['disabled', 'maintenance', 'death'])
def test_unavailable_control_never_returns_combat_request(opponent, kind):
    first = row()
    lifecycle = LifecycleObservation(1.)
    if kind == 'disabled': first['input']['enabled'] = False
    if kind == 'maintenance': lifecycle = LifecycleObservation(1., maintenance_active=True)
    if kind == 'death': lifecycle = LifecycleObservation(1., (False,True), True, 1.)
    frame = observe(opponent, first, lifecycle=lifecycle)
    decision = opponent.decide(runtime_state=first['input'], now=1.001)
    result = opponent.prepare_execution(decision, submitted_at=1.002, runtime_state=first['input'])
    assert decision.sampled_action == (0,0,0) and sum(decision.actual_mask) == 3
    assert result['request'] is None and result['release_required']
    assert not frame.combat_available


def test_handoff_after_sampling_preserves_original_label_and_probability(opponent):
    first = row(); observe(opponent, first)
    decision = opponent.decide(runtime_state=first['input'], now=1.001)
    result = opponent.prepare_execution(decision, submitted_at=1.002, runtime_state=first['input'], blocked=True)
    assert decision.sampled_action == (0,0,1) and result['decision'] is decision
    assert result['request'] is None and result['cancelled'] and opponent.last_tactic is None


@pytest.mark.parametrize('failure', ['identity', 'stale', 'gap', 'bad_shape', 'equipment', 'death_without_lifecycle'])
def test_invalid_observations_fail_round_without_history_filling(opponent, failure):
    first = row(); observe(opponent, first)
    second = row(1.05,11)
    if failure == 'identity': second['slots'][0]['local_id'] = None
    if failure == 'stale': second['slots'][1]['sample_ended'] = .8
    if failure == 'gap': second['sequence'] += 1
    if failure == 'bad_shape': second['slots'].pop()
    if failure == 'death_without_lifecycle': second['slots'][1]['animation_internal_id'] = 60502
    with pytest.raises(FrozenOpponentInputError):
        opponent.observe(second,round_id='round1',configuration_id='f27',equipment_still_verified=failure!='equipment',
                         lifecycle=LifecycleObservation(1.05))
    assert opponent.failed
    with pytest.raises(FrozenOpponentInputError): observe(opponent,row(1.10,12))


def test_reset_clears_history_last_action_rng_and_primitive(opponent):
    first = row(); observe(opponent, first)
    d = opponent.decide(runtime_state=first['input'],now=1.001)
    opponent.prepare_execution(d,submitted_at=1.002,runtime_state=first['input'])
    opponent.rng.random(10)
    with pytest.raises(FrozenOpponentInputError):
        opponent.reset('round1',seed=17,identities=(11,12),equipment=EquipmentBinding('f27','a'*64,True))
    opponent.reset('round2',seed=17,identities=(11,12),equipment=EquipmentBinding('f27','a'*64,True))
    assert opponent.last_tactic is None and opponent.roll_primitive.snapshot()['deadline'] is None
    assert opponent.rng.random() == np.random.default_rng(17).random()
    frame = observe(opponent,row(2.,20))
    width = len(opponent.observer.short_names)+2
    assert np.count_nonzero(frame.vector[:30*width]) == 0


def test_replayed_or_expired_submission_refused(opponent):
    first=row(); observe(opponent,first)
    d=opponent.decide(runtime_state=first['input'],now=1.001)
    opponent.prepare_execution(d,submitted_at=1.002,runtime_state=first['input'])
    with pytest.raises(FrozenOpponentInputError):
        opponent.prepare_execution(d,submitted_at=1.003,runtime_state=first['input'])


@pytest.mark.parametrize('kind', ['b_only', 'unobserved_internal', 'expired_phase', 'failed_clock'])
def test_non_authoritative_death_channel_does_not_create_lifecycle(opponent, kind):
    sample = row()
    slot = sample['slots'][1]
    if kind == 'b_only':
        slot['animation_b'] = 60502
    else:
        slot['animation_internal_id'] = 60502
        if kind == 'unobserved_internal': slot['animation_clock_observed'] = False
        if kind == 'expired_phase': slot['animation_elapsed_seconds'] = slot['animation_duration_seconds']
        if kind == 'failed_clock': slot['animation_clock_status'] = 'unavailable'
    built = observe(opponent, sample)
    assert built.combat_available and built.lifecycle.dead_latched == (False,False)
    assert not built.vector[-4:].any()


@pytest.mark.parametrize('kind', ['a', 'reliable_internal', 'hp_zero'])
def test_authoritative_death_still_requires_lifecycle_drain(opponent, kind):
    sample = row()
    slot = sample['slots'][1]
    if kind == 'a': slot['animation_a'] = 60502
    if kind == 'reliable_internal': slot['animation_internal_id'] = 60502
    if kind == 'hp_zero': slot['hp'] = 0
    with pytest.raises(FrozenOpponentInputError, match='owning lifecycle'):
        observe(opponent, sample)
