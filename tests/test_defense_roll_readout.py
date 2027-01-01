"""Independent direct Roll branch checks; no live policy wiring or optimizer steps."""
from copy import deepcopy
import io
import json
from types import SimpleNamespace

import pytest
import torch

from pvpbot2.defense_roll_readout import DirectDefenseRollReadout, FEATURE_SPECS, selection_from_schema
from pvpbot2.observation_runtime import ObservationRuntime


@pytest.fixture(autouse=True)
def cpu_single_thread():
    torch.set_num_threads(1)


@pytest.fixture
def schema():
    class Frames:
        manifest = {'catalog': {'sha256': 'synthetic-layout-only'}}
        def describe(self, *args):
            return {}
    runtime = ObservationRuntime(Frames())
    runtime.build([{}, {}], now=1.)
    base = json.loads(json.dumps(runtime.schema_manifest()))
    dimension = sum(torch.tensor(base[name]).prod().item()
                    for name in ('short_shape', 'long_shape', 'candidate_shape'))
    return dict(prefix_schema=base, prefix_dimension=dimension,
                appended_names=['unrelated_current_marker'], flat_shape=[dimension+1])


def inputs(module, batch=4, dtype=torch.float32):
    return torch.linspace(-.5, .5, batch*module.observation_dimension, dtype=dtype).reshape(batch, -1)


def feature_slot(name):
    return [n for n, _ in FEATURE_SPECS].index(name)


def test_names_resolve_actual_producer_layout_and_scaling(schema):
    m = DirectDefenseRollReadout(schema)
    base = schema['prefix_schema']
    offset = (base['short_shape'][0]-1)*base['short_shape'][1]
    assert m.selection['indices'] == [offset+base['short_names'].index(name) for name, _ in FEATURE_SPECS]
    assert len(FEATURE_SPECS) == 32
    assert sum(p.numel() for p in m.parameters()) == 545
    x = torch.zeros(1, m.observation_dimension)
    values = {'position_valid': 1., 'distance_over_20': 6./20,
              'relative_forward_speed_over_15': -5./15, 'enemy_frame_phase_s_over_3': .6/3,
              'enemy_frame_attack0_start_over_3': -.1/3,
              'enemy_frame_attack0_end_over_3': .4/3, 'enemy_frame_attack_count_over_32': 2./32}
    for name, value in values.items():
        x[0, m.selection['indices'][feature_slot(name)]] = value
    selected = m.selected_features(x)[0]
    assert selected[feature_slot('distance_over_20')] == pytest.approx(1.2)
    assert selected[feature_slot('relative_forward_speed_over_15')] == pytest.approx(-1.)
    assert selected[feature_slot('enemy_frame_phase_s_over_3')] == pytest.approx(.2)
    assert selected[feature_slot('enemy_frame_attack0_start_over_3')] == pytest.approx(-.1/3)
    assert selected[feature_slot('enemy_frame_attack0_end_over_3')] == pytest.approx(.4/3)
    assert selected[feature_slot('enemy_frame_attack_count_over_32')] == pytest.approx(.5)


def test_zero_output_addition_preserves_source_logits_and_probabilities_exact(schema):
    m = DirectDefenseRollReadout(schema)
    x = inputs(m)
    original = x.clone()
    delta = m(x)
    assert delta.shape == (4, 1) and torch.equal(delta, torch.zeros_like(delta))
    logits = torch.linspace(-3, 3, 4*27).reshape(4, 27)
    augmented = logits.clone()
    augmented[:, 13:14] += delta
    assert torch.equal(logits, augmented) and torch.equal(original, x)
    for start, stop in ((0, 9), (9, 12), (12, 27)):
        assert torch.equal(logits[:, start:stop].softmax(1), augmented[:, start:stop].softmax(1))
    with torch.no_grad():
        m.net[-1].bias.fill_(.7)
    augmented = logits.clone()
    augmented[:, 13:14] += m(x)
    others = [i for i in range(27) if i != 13]
    assert torch.equal(logits[:, others], augmented[:, others])
    assert not torch.equal(logits[:, 13], augmented[:, 13])


def test_zero_final_layer_has_learning_signal_then_distance_phase_window_backward(schema):
    m = DirectDefenseRollReadout(schema)
    m(inputs(m)).sum().backward()
    assert torch.count_nonzero(m.net[-1].weight.grad) > 0
    assert torch.count_nonzero(m.net[-1].bias.grad) > 0
    # At zero output weights, trunk gradients correctly begin at zero. Probe
    # later reachability with fixed synthetic weights, without training/step.
    assert torch.count_nonzero(m.net[0].weight.grad) == 0
    m.zero_grad(set_to_none=True)
    chosen = ['distance_over_20', 'enemy_frame_phase_s_over_3', 'enemy_frame_attack0_end_over_3']
    with torch.no_grad():
        m.net[0].weight.zero_(); m.net[0].bias.zero_()
        for i, name in enumerate(chosen):
            m.net[0].weight[i, feature_slot(name)] = .25
        m.net[-1].weight.fill_(.2)
    x = inputs(m).requires_grad_()
    m(x).sum().backward()
    for name in chosen:
        assert torch.all(x.grad[:, m.selection['indices'][feature_slot(name)]] > 0)
    assert torch.count_nonzero(m.net[0].weight.grad) > 0
    other = sorted(set(range(m.observation_dimension))-set(m.selection['indices']))
    assert torch.count_nonzero(x.grad[:, other]) == 0


def test_ignores_older_history_and_unselected_tail_but_keeps_validity_flags(schema):
    m = DirectDefenseRollReadout(schema)
    x = inputs(m)
    other = sorted(set(range(m.observation_dimension))-set(m.selection['indices']))
    changed = x.clone(); changed[:, other] = float('nan')
    assert torch.equal(m.selected_features(x), m.selected_features(changed))
    assert torch.equal(m(x), m(changed))
    x = torch.zeros(2, m.observation_dimension)
    valid = m.selection['indices'][feature_slot('position_valid')]
    x[1, valid] = 1
    selected = m.selected_features(x)
    assert selected[0, feature_slot('position_valid')] == 0
    assert selected[1, feature_slot('position_valid')] == 1
    assert selected[0, feature_slot('distance_over_20')] == selected[1, feature_slot('distance_over_20')] == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_state_dict_roundtrip_buffers_dtype_device_and_finite_nonzero_output(schema, dtype):
    m = DirectDefenseRollReadout(schema).to(device='cpu', dtype=dtype)
    with torch.no_grad():
        m.net[-1].weight.fill_(.07)
        m.net[-1].bias.fill_(.03)
    x = inputs(m, dtype=dtype)
    expected = m(x)
    stream = io.BytesIO(); torch.save(m.state_dict(), stream); stream.seek(0)
    state = torch.load(stream, weights_only=True)
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    restored = DirectDefenseRollReadout(schema, dtype=dtype, device='cpu')
    restored.load_state_dict(state)
    assert torch.equal(restored(x), expected)
    assert restored.selection == m.selection
    assert restored.feature_indices.dtype == torch.long
    assert restored.feature_multipliers.dtype == dtype
    assert all(v.device.type == 'cpu' for v in (*restored.parameters(), *restored.buffers()))


@pytest.mark.parametrize('corrupt', ['index', 'multiplier', 'metadata', 'missing_metadata'])
def test_rejects_saved_index_scale_or_contract_corruption_even_non_strict(schema, corrupt):
    m = DirectDefenseRollReadout(schema)
    state = deepcopy(m.state_dict())
    if corrupt == 'index':
        state['feature_indices'][0] += 1
    elif corrupt == 'multiplier':
        state['feature_multipliers'][0] += 1
    elif corrupt == 'metadata':
        state['contract_fingerprint'][0] ^= 1
    else:
        del state['contract_fingerprint']
    before = m.net[0].weight.detach().clone()
    state['net.0.weight'].add_(1)
    with pytest.raises(RuntimeError, match='Direct Roll readout'):
        m.load_state_dict(state, strict=False)
    assert torch.equal(before, m.net[0].weight)


def test_same_dimension_reordered_schema_cannot_load_silent_wrong_indices(schema):
    source = DirectDefenseRollReadout(schema)
    reordered = deepcopy(schema)
    names = reordered['prefix_schema']['short_names']
    a, b = names.index('distance_over_20'), names.index('forward_over_20')
    names[a], names[b] = names[b], names[a]
    changed = DirectDefenseRollReadout(reordered)
    assert changed.observation_dimension == source.observation_dimension
    with pytest.raises(RuntimeError, match='named schema'):
        changed.load_state_dict(source.state_dict())


@pytest.mark.parametrize('malformed', ['missing_field', 'duplicate_name', 'prefix_dimension', 'flat_shape'])
def test_rejects_missing_or_malformed_named_schema(schema, malformed):
    schema = deepcopy(schema)
    if malformed == 'missing_field':
        names = schema['prefix_schema']['short_names']
        names[names.index('distance_over_20')] = 'unrelated_distance'
    elif malformed == 'duplicate_name':
        schema['prefix_schema']['short_names'][1] = schema['prefix_schema']['short_names'][0]
    elif malformed == 'prefix_dimension':
        schema['prefix_dimension'] += 1
    else:
        schema['flat_shape'][0] += 1
    with pytest.raises(ValueError):
        selection_from_schema(schema)


@pytest.mark.parametrize('bad_input', ['rank', 'width', 'integer', 'nan', 'inf'])
def test_rejects_bad_selected_observations(schema, bad_input):
    m = DirectDefenseRollReadout(schema)
    x = inputs(m)
    if bad_input == 'rank': x = x[0]
    elif bad_input == 'width': x = x[:, :-1]
    elif bad_input == 'integer': x = x.long()
    else: x[0, m.feature_indices[0]] = float(bad_input)
    with pytest.raises(ValueError): m(x)


@pytest.mark.parametrize('size', [0, 65, True, 1.5])
def test_rejects_invalid_hidden_size(schema, size):
    with pytest.raises(ValueError): DirectDefenseRollReadout(schema, hidden_size=size)


def test_nested_module_state_dict_preserves_selection_contract(schema):
    parent = torch.nn.ModuleDict({'roll': DirectDefenseRollReadout(schema)})
    other = torch.nn.ModuleDict({'roll': DirectDefenseRollReadout(schema)})
    other.load_state_dict(parent.state_dict())
    assert other['roll'].selection == parent['roll'].selection
    state = deepcopy(parent.state_dict()); state['roll.feature_indices'][0] += 1
    with pytest.raises(RuntimeError, match='named schema'): other.load_state_dict(state)


def test_existing_parameter_hashing_accepts_tensor_only_state_dict(schema):
    from pvpbot2.model_migration import parameter_hashes
    m = DirectDefenseRollReadout(schema)
    result = parameter_hashes(SimpleNamespace(policy=m))
    assert result.keys() == m.state_dict().keys()
    assert m.contract_fingerprint.dtype == torch.uint8
    config = m.get_config(); config['selection']['indices'][0] += 1
    assert config != m.get_config()  # manifests cannot mutate the saved layout
