"""Deployment selection must not change clone learning lineage or pending phases."""
import pytest
from scripts import run_duel_selfplay as duel


def test_clone_variants_preserve_training_checkpoint_and_fixed_carried_opponent(monkeypatch):
    calls = []

    def export(source, destination, template):
        calls.append((source, destination.name, template))
        return str(destination / 'bundle.json')

    monkeypatch.setattr(duel, 'export_bundle', export)
    plan = dict(human_clone={'deployment_variant_schedule': ['pre_bc', 'post_bc']},
        anchor_bundle='template', configuration='main_cfg', roll_timing_configuration='roll',
        handoff='handoff', attack_whiff_cost_hp=80, updates={'main_clone': 4})
    ledger = dict(main_checkpoint='main1235', clone_checkpoint='clone_after_BC',
        main_PPO_updates=160, clone_PPO_updates=8, clone_BC_Adam_updates=722)
    ledger.update(duel.export_clone_deployments(plan, 'clone_PPO_saved', ledger['clone_checkpoint'], 27))
    assert ledger['clone_checkpoint'] == 'clone_after_BC'
    assert ledger['clone_bundle_variant'] == 'pre_bc'
    assert set(ledger['clone_deployment_variants']) == {'pre_bc', 'post_bc'}
    assert [x[0] for x in calls] == ['clone_after_BC', 'clone_PPO_saved']
    assert (ledger['main_PPO_updates'], ledger['clone_PPO_updates'], ledger['clone_BC_Adam_updates']) == (160, 8, 722)
    ledger['remaining_updates'] = {'main_clone': 1}
    _, role, command = duel.phase_command(plan, ledger, 'main_clone', 28, 3000)
    assert role == 'main'
    assert command[command.index('--source') + 1] == 'main1235'
    assert command[command.index('--opponent-update-counts') + 1] == '1'
    assert command[command.index('--frozen-opponent-bundle') + 1] == ledger['clone_deployment_variants']['pre_bc']
    # c028 only carries main training; the next clone phase is c029. Outer-cycle
    # parity must not cause pre-BC to be selected twice.
    next_export = duel.export_clone_deployments(plan, 'next_PPO', 'next_BC', 29,
        previous_variant=ledger['clone_bundle_variant'], previous_cycle=ledger['clone_bundle_cycle'])
    assert next_export['clone_bundle_variant'] == 'post_bc'
    assert next_export['clone_bundle'] != ledger['clone_bundle']
    repeated = duel.export_clone_deployments(plan, 'next_PPO', 'next_BC', 29,
        previous_variant=next_export['clone_bundle_variant'], previous_cycle=next_export['clone_bundle_cycle'])
    assert repeated == next_export
    later = duel.export_clone_deployments(plan, 'later_PPO', 'later_BC', 32,
        previous_variant=repeated['clone_bundle_variant'], previous_cycle=repeated['clone_bundle_cycle'])
    assert later['clone_bundle_variant'] == 'pre_bc'


def test_existing_plan_keeps_postbc_only(monkeypatch):
    sources = []
    monkeypatch.setattr(duel, 'export_bundle', lambda s, d, t: sources.append(s) or str(d))
    result = duel.export_clone_deployments({'human_clone': {}, 'anchor_bundle': 'anchor'}, 'PPO', 'BC', 27)
    assert result['clone_bundle_variant'] == 'post_bc'
    assert sources == ['BC']


@pytest.mark.parametrize('schedule', [[], ['unknown'], ['pre_bc', 'pre_bc'], 'pre_bc'])
def test_invalid_schedule_rejected_before_export(monkeypatch, schedule):
    def unexpected(*args):
        pytest.fail('export attempted before validating schedule')
    monkeypatch.setattr(duel, 'export_bundle', unexpected)
    with pytest.raises(ValueError):
        duel.export_clone_deployments({'human_clone': {'deployment_variant_schedule': schedule}}, 'PPO', 'BC', 27)


@pytest.mark.parametrize('variant,cycle', [
    ('pre_bc', None), (None, 27), ('unknown', 27), ('pre_bc', True),
    ('pre_bc', 30), ('pre_bc', 0),
])
def test_invalid_previous_selection_rejected_before_export(monkeypatch, variant, cycle):
    def unexpected(*args):
        pytest.fail('export attempted before validating previous selection')

    monkeypatch.setattr(duel, 'export_bundle', unexpected)
    with pytest.raises(ValueError):
        duel.export_clone_deployments({'human_clone': {}}, 'PPO', 'BC', 29,
            previous_variant=variant, previous_cycle=cycle)
