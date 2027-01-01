"""Tiny synthetic BC fixture; no game dataset, GPU or PPO optimization."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pvpbot2.checkpoint import load_checkpoint, save_checkpoint
from pvpbot2.full_tactic_policy import make_full_tactic_schema, migrate_full_tactic_policy
from pvpbot2.model_migration import optimizer_state_hashes, parameter_hashes
from pvpbot2.policy_training_scope import FRAME_TIMING_FEATURE_FREEZE
from test_full_tactic_policy import source, ENABLED_HEAVY_SOURCE


SCRIPT = Path(__file__).resolve().parents[1] / "runs/analysis/full_tactics_001/initialize_from_demonstrations.py"
spec = importlib.util.spec_from_file_location("full_tactic_demo_initializer", SCRIPT)
initializer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(initializer)


@pytest.fixture(autouse=True)
def cpu_fixture(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def demonstration(source, tmp_path, *, mask_guard=True):
    schema = make_full_tactic_schema(source.policy.animation_category_schema,
        ["self_w_held_100ms", "self_guard_reset_attack_ready", "guard_observed"])
    obs = np.zeros((4, schema["flat_shape"][0]), np.float32)
    obs[:, -1] = 1.
    actions = np.tile(np.array([0, 0, 10], np.int64), (4, 1))
    masks = np.ones((4, 27), bool)
    masks[:, 22] = mask_guard
    directory = tmp_path / "synthetic-demonstration"
    directory.mkdir()
    np.savez(directory / "dataset.npz", obs=obs, actions=actions, masks=masks)
    manifest = {"schema": schema, "source_evidence": "synthetic_fixture_not_game_evidence",
                "demonstration_not_ppo": True, "trusted_labels": True,
                "dataset_sha256": initializer.sha(directory / "dataset.npz")}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_synthetic_BC_preserves_legacy_parameters_Adam_source_and_PPO_counters(source, tmp_path):
    source.boundary_policy_version = 176
    source.frozen_policy_parameter_names = FRAME_TIMING_FEATURE_FREEZE
    normalization = {"kind": "fixed_observable_scaling", "stage": "D_pvp", "action_dimensions": [9, 3, 4],
                     "schema": deepcopy(source.policy.animation_category_schema)}
    original = save_checkpoint(source, tmp_path / "source", manifest={"policy_version": 176, 'source_action_semantics': ENABLED_HEAVY_SOURCE},
                               fixed_normalization=normalization)
    original_files = initializer.files(original)
    old_parameters, old_adam = parameter_hashes(source), optimizer_state_hashes(source)
    dataset = demonstration(source, tmp_path)
    output = tmp_path / "initialized"
    result = initializer.initialize(original, dataset, output, epochs=24, batch_size=4,
                                    learning_rate=.03, device="cpu")
    restored, metadata, extra = load_checkpoint(output, env=None, device="cpu",
                                                generators={"scenario": np.random.default_rng(0)})
    assert initializer.files(original) == original_files
    assert all(parameter_hashes(restored)[name] == digest for name, digest in old_parameters.items())
    assert all(optimizer_state_hashes(restored)["state"][name] == state for name, state in old_adam["state"].items())
    assert restored.num_timesteps == source.num_timesteps and restored._n_updates == source._n_updates
    assert restored.boundary_policy_version == metadata["manifest"]["policy_version"] == 177
    assert tuple(restored.frozen_policy_parameter_names) == FRAME_TIMING_FEATURE_FREEZE
    assert all(parameter.requires_grad == (name not in FRAME_TIMING_FEATURE_FREEZE)
               for name, parameter in restored.policy.named_parameters())
    report = metadata["manifest"]["full_tactic_demonstration_initialization"]
    assert report["demonstration_optimizer_updates"] == 24
    assert report["real_game_samples_added"] == 0 and not report["runtime_forced_combo_installed"]
    assert report["final_fit"]["mean_negative_joint_log_probability"] < report["initial_fit"]["mean_negative_joint_log_probability"]
    assert report["old_parameters_Adam_and_critic_values_preserved"]
    assert extra["policy_version"] == 177 and result["verification"]["parameter_and_Adam_roundtrip_exact"]
    assert metadata["normalization"]["config"]["action_dimensions"] == [9, 3, 15]
    with pytest.raises(FileExistsError):
        initializer.initialize(original, dataset, output, epochs=24, device="cpu")


def test_bad_labels_and_archive_hash_are_rejected_before_optimizer(source, tmp_path):
    dataset = demonstration(source, tmp_path, mask_guard=False)
    with pytest.raises(ValueError, match="recorded marginal mask"):
        initializer.read_dataset(dataset)
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["dataset_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        initializer.read_dataset(dataset)


def test_cli_requires_gpu_and_no_help_side_effects(capsys):
    with pytest.raises(SystemExit) as done:
        initializer.main(["--help"])
    help_text=capsys.readouterr().out
    assert done.value.code == 0 and "--source-checkpoint" in help_text
    assert '--train-legacy-action-head' in help_text
    with pytest.raises(RuntimeError, match="requires CUDA"):
        initializer.main(["--source-checkpoint", "unused", "--dataset", "unused", "--output", "unused"])


def test_joint_gate_rejects_marginally_legal_running_attack_before_BC(source, tmp_path):
    from pvpbot2.sprint_attack_distribution import sprint_attack_observation_layout
    source.boundary_policy_version = 176
    normalization = {"kind": "fixed_observable_scaling", "stage": "D_pvp", "action_dimensions": [9, 3, 4],
                     "schema": deepcopy(source.policy.animation_category_schema)}
    original = save_checkpoint(source, tmp_path / "source", manifest={"policy_version": 176, 'source_action_semantics': ENABLED_HEAVY_SOURCE},
                               fixed_normalization=normalization)
    dataset = demonstration(source, tmp_path)
    with np.load(dataset / "dataset.npz") as data:
        obs, actions, masks = data["obs"], data["actions"], data["masks"]
    layout = sprint_attack_observation_layout(source.policy.animation_category_schema)
    obs[:, layout["indices"]["running_flag"]] = 1.
    actions[:, 2] = 2  # None direction + actual running + no W100ms: illegal conditional action.
    np.savez(dataset / "dataset.npz", obs=obs, actions=actions, masks=masks)
    path = dataset / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["dataset_sha256"] = initializer.sha(dataset / "dataset.npz")
    path.write_text(json.dumps(manifest))
    before = initializer.files(original)
    with pytest.raises(ValueError, match="joint sprint/direction"):
        initializer.initialize(original, dataset, tmp_path / "rejected", epochs=24, device="cpu")
    assert initializer.files(original) == before
    assert not (tmp_path / "rejected").exists()


def test_balanced_tactic_weights_have_equal_label_mass_and_unit_mean():
    labels=np.array([[1,1,0]]+[[1,1,10]]*3,np.int64)
    counts,weights=initializer.tactic_weights(labels,True)
    assert counts[0]==1 and counts[10]==3
    np.testing.assert_allclose(weights,[2.,2/3,2/3,2/3])
    assert weights.mean()==pytest.approx(1.)
    assert weights[labels[:,2]==0].sum()==pytest.approx(weights[labels[:,2]==10].sum())


def test_full_v178_BC_preserves_real_progress_and_anchor_reduces_movement_drift(source,tmp_path):
    dataset=demonstration(source,tmp_path)
    path=dataset/'manifest.json';demo_manifest=json.loads(path.read_text())
    schema=demo_manifest['schema']
    migration=migrate_full_tactic_policy(source,observation_schema=schema,source_action_semantics=ENABLED_HEAVY_SOURCE)
    # Simulate an existing trained full policy and Adam state without collecting
    # any rollout. These counters are fixture values, not actual PPO evidence.
    with torch.no_grad():
        generator=torch.Generator().manual_seed(321)
        source.policy.action_net.weight[:12].copy_(torch.randn(source.policy.action_net.weight[:12].shape,generator=generator)*.5)
        source.policy.mlp_extractor.full_tactic_policy[-1].bias.fill_(.1)
        source.policy.mlp_extractor.full_tactic_value[-1].bias.fill_(.2)
    sum(p.square().sum() for p in source.policy.parameters()).backward()
    source.policy.optimizer.step();source.policy.optimizer.zero_grad(set_to_none=True)
    source.boundary_policy_version=178
    source.num_timesteps=12345;source._n_updates=19;source._episode_num=23
    normalization={'kind':'fixed_observable_scaling','stage':'D_pvp','action_dimensions':[9,3,15],'schema':schema}
    original=save_checkpoint(source,tmp_path/'source-full',manifest={'policy_version':178,'full_tactic_migration':migration},
                             fixed_normalization=normalization)
    source_files=initializer.files(original)
    old_parameters=parameter_hashes(source);old_adam=optimizer_state_hashes(source)
    with np.load(dataset/'dataset.npz') as data:
        obs,actions,masks=data['obs'],data['actions'],data['masks']
    actions[:,:2]=[1,1];actions[0,2]=0
    np.savez(dataset/'dataset.npz',obs=obs,actions=actions,masks=masks)
    demo_manifest['dataset_sha256']=initializer.sha(dataset/'dataset.npz');path.write_text(json.dumps(demo_manifest))
    anchors=tmp_path/'anchors';anchors.mkdir()
    np.savez(anchors/'anchor.npz',obs=obs,masks=masks)
    (anchors/'manifest.json').write_text(json.dumps({'schema':schema,'source_evidence':'synthetic_fixture_not_live_data',
        'anchor_not_ppo':True,'fixed_real_observations':True,'dataset_sha256':initializer.sha(anchors/'anchor.npz')}))
    results={}
    for name,coefficient in (('free',0.),('anchored',50.)):
        results[name]=initializer.initialize(original,dataset,tmp_path/name,epochs=24,batch_size=4,
            learning_rate=.01,seed=740321,device='cpu',balance_tactics=True,
            anchor_dataset=anchors/'anchor.npz',anchor_coefficient=coefficient)
    restored,metadata,_=load_checkpoint(tmp_path/'anchored',env=None,device='cpu',
        model_class=initializer.BoundaryMaskablePPO,generators={'scenario':np.random.default_rng(0)})
    report=metadata['manifest']['full_tactic_demonstration_initialization'];trained=set(report['training_parameters'])
    assert restored.boundary_policy_version==179
    assert (restored.num_timesteps,restored._n_updates,restored._episode_num)==(12345,19,23)
    assert initializer.files(original)==source_files
    assert report['architecture_transition']=='existing_full_policy_no_migration' and report['migration'] is None
    assert metadata['manifest']['full_tactic_migration']==migration
    assert report['existing_full_actor_Adam_continued'] and report['source_parameter_names_changed']
    assert set(report['source_parameter_names_changed'])<=trained
    final_parameters=parameter_hashes(restored);final_adam=optimizer_state_hashes(restored)
    assert all(final_parameters[name]==value for name,value in old_parameters.items() if name not in trained)
    assert all(final_adam['state'][name]==value for name,value in old_adam['state'].items() if name not in trained)
    for name in trained:
        parameter=dict(restored.policy.named_parameters())[name]
        assert restored.policy.optimizer.state[parameter]['step'].item()==25  # source Adam step + 24 BC steps
    assert all(p.requires_grad for p in restored.policy.parameters())
    assert not restored._batch_ready and restored.rollout_buffer.pos==0
    assert results['anchored']['verification']['parameter_and_Adam_roundtrip_exact']
    assert report['loss_history'][0]['mean_weighted_joint_NLL']==pytest.approx(report['initial_fit']['mean_weighted_negative_joint_log_probability'])
    assert report['final_fit']['mean_weighted_negative_joint_log_probability']<report['initial_fit']['mean_weighted_negative_joint_log_probability']
    free=results['free']['anchor_movement_drift']['mean_movement_JS_nats']
    anchored=results['anchored']['anchor_movement_drift']['mean_movement_JS_nats']
    assert anchored<free*.8,(anchored,free)
    assert report['movement_anchor']['reference_probabilities_sha256']
    for epoch in report['loss_history']:
        assert epoch['mean_total_objective']==pytest.approx(epoch['mean_weighted_joint_NLL']+50*epoch['mean_anchor_movement_KL'],rel=1e-6)


def test_anchor_requires_real_provenance_and_saved_schema(source,tmp_path):
    dataset=demonstration(source,tmp_path);manifest=json.loads((dataset/'manifest.json').read_text())
    with pytest.raises(ValueError,match='Anchors require exact schema'):
        initializer.read_anchors(dataset,manifest['schema'])


def test_legacy_three_anchor_ignores_extreme_Heavy_and_new_action_mass():
    from pvpbot2.sprint_attack_distribution import SprintAttackDistribution
    support=torch.ones((2,27,3),dtype=torch.bool)
    support[:,::3,2]=False
    teacher_logits=torch.zeros((2,16))
    teacher_logits[:,12:15]=torch.tensor([1.,-.5,.2])
    def distribution(logits):
        dims=(9,3,4) if logits.shape[1]==16 else (9,3,15)
        d=SprintAttackDistribution(dims).proba_distribution(logits)
        d.apply_masking(torch.ones_like(logits,dtype=torch.bool))
        return d
    original=initializer._legacy_three_log_probabilities(distribution(teacher_logits),support)
    teacher_logits[:,15]=10000.
    torch.testing.assert_close(initializer._legacy_three_log_probabilities(distribution(teacher_logits),support),original,rtol=0,atol=0)
    student_logits=torch.cat((teacher_logits,torch.full((2,11),-10.)),dim=1)
    student_logits[:,15]=-10.;student_logits[:,14]=1.8
    student_logits.requires_grad_()
    d=distribution(student_logits)
    low_mass=d.distributions[2].probs[:,4:].sum(1)
    before=initializer._legacy_three_log_probabilities(d,support)
    with torch.no_grad():student_logits[:,16:]=10000.
    d=distribution(student_logits)
    assert torch.all(d.distributions[2].probs[:,4:].sum(1)>low_mass+.9)
    torch.testing.assert_close(initializer._legacy_three_log_probabilities(d,support),before,rtol=0,atol=0)
    reference={'support':support,'log_probability':original.detach(),'probability':original.exp()*support,
        'pair_weight':torch.full((2,27),1/27),
        'movement':torch.cat((torch.full((2,9),1/9),torch.full((2,3),1/3)),1)}
    loss=initializer._legacy_anchor_divergence(reference,d)['legacy_tactic_kl'].mean()
    assert loss>0
    loss.backward()
    assert torch.count_nonzero(student_logits.grad[:,12:15])>0
    assert torch.count_nonzero(student_logits.grad[:,15:])==0
    assert torch.count_nonzero(student_logits.grad[:,:12])==0


@pytest.mark.parametrize('train_legacy_action_head',[False,True])
def test_legacy_teacher_anchor_preserves_latest_PPO_and_reference_and_improves_real_choice_fit(
        source,tmp_path,train_legacy_action_head):
    dataset=demonstration(source,tmp_path)
    manifest_path=dataset/'manifest.json';demo=json.loads(manifest_path.read_text());schema=demo['schema']
    with torch.no_grad():
        generator=torch.Generator().manual_seed(901)
        source.policy.action_net.weight.copy_(torch.randn(source.policy.action_net.weight.shape,generator=generator)*.5)
        source.policy.action_net.bias[12]=1.;source.policy.action_net.bias[14]=-.5
        source.policy.action_net.bias[15]=10000.  # Never include untrained Heavy in teacher target.
    source.boundary_policy_version=176
    teacher=save_checkpoint(source,tmp_path/'teacher176',manifest={'policy_version':176},
        fixed_normalization={'kind':'fixed_observable_scaling','stage':'D_pvp',
            'action_dimensions':[9,3,4],'schema':source.policy.animation_category_schema})
    teacher_files=initializer.files(teacher)
    migration=migrate_full_tactic_policy(source,observation_schema=schema,source_action_semantics=ENABLED_HEAVY_SOURCE)
    with torch.no_grad():
        source.policy.action_net.bias[15]=-2.
        source.policy.mlp_extractor.full_tactic_policy[-1].bias.fill_(.8)
    sum(p.square().sum() for p in source.policy.parameters()).backward()
    source.policy.optimizer.step();source.policy.optimizer.zero_grad(set_to_none=True)
    source.boundary_policy_version=183;source.num_timesteps=601234;source._n_updates=724;source._episode_num=987
    latest=save_checkpoint(source,tmp_path/'latest183',manifest={'policy_version':183,'full_tactic_migration':migration},
        fixed_normalization={'kind':'fixed_observable_scaling','stage':'D_pvp','action_dimensions':[9,3,15],'schema':schema})
    latest_files=initializer.files(latest)
    old_params,old_adam=parameter_hashes(source),optimizer_state_hashes(source)
    with np.load(dataset/'dataset.npz') as data:
        obs,actions,masks=data['obs'],data['actions'],data['masks']
    actions[:,:2]=[1,1];masks[:,13]=False
    np.savez(dataset/'dataset.npz',obs=obs,actions=actions,masks=masks)
    demo['dataset_sha256']=initializer.sha(dataset/'dataset.npz');manifest_path.write_text(json.dumps(demo))
    anchors=tmp_path/'legacy-anchors';anchors.mkdir()
    np.savez(anchors/'anchor.npz',obs=obs,masks=masks)
    (anchors/'manifest.json').write_text(json.dumps({'schema':schema,'source_evidence':'synthetic_fixture_not_live_data',
        'anchor_not_ppo':True,'fixed_real_observations':True,'dataset_sha256':initializer.sha(anchors/'anchor.npz')}))
    results={}
    for name,coefficient in [('free_legacy',0.),('anchored_legacy',50.)]:
        results[name]=initializer.initialize(latest,dataset,tmp_path/name,epochs=24,batch_size=4,
            learning_rate=.01,device='cpu',anchor_dataset=anchors/'anchor.npz',
            anchor_coefficient=coefficient,legacy_reference_checkpoint=teacher,
            train_legacy_action_head=train_legacy_action_head)
    anchored=results['anchored_legacy'];free=results['free_legacy']
    assert anchored['legacy_anchor_final_fit']['mean_objective_KL']<free['legacy_anchor_final_fit']['mean_objective_KL']*.8
    assert anchored['legacy_anchor_final_fit']['mean_objective_KL']<anchored['legacy_anchor_initial_fit']['mean_objective_KL']
    restored,metadata,_=load_checkpoint(tmp_path/'anchored_legacy',env=None,device='cpu',
        model_class=initializer.BoundaryMaskablePPO,generators={'scenario':np.random.default_rng(0)})
    report=metadata['manifest']['full_tactic_demonstration_initialization'];trained=set(report['training_parameters'])
    assert restored.boundary_policy_version==184
    assert (restored.num_timesteps,restored._n_updates,restored._episode_num)==(601234,724,987)
    assert initializer.files(teacher)==teacher_files and initializer.files(latest)==latest_files
    new_params,new_adam=parameter_hashes(restored),optimizer_state_hashes(restored)
    assert all(new_params[k]==v for k,v in old_params.items() if k not in trained)
    assert all(new_adam['state'][k]==v for k,v in old_adam['state'].items() if k not in trained)
    assert new_adam['groups']==old_adam['groups']
    assert report['train_legacy_action_head'] is train_legacy_action_head
    assert report['old_parameters_Adam_and_critic_values_preserved'] is (not train_legacy_action_head)
    assert report['old_actor_weights_preserved_but_actor_outputs_may_change_via_new_residual'] is (not train_legacy_action_head)
    assert report['protected_parameters_Adam_and_critic_values_preserved']
    assert report['critic_values_exact'] and report['sampling_and_scenario_RNG_unchanged']
    assert anchored['verification']['sampling_and_scenario_RNG_roundtrip_exact']
    head_names={'action_net.weight','action_net.bias'}
    if train_legacy_action_head:
        assert len(trained)==8 and head_names<=trained
        assert set(report['legacy_action_head_scope']['authorized_parameter_names'])==head_names
        assert head_names<=set(report['source_parameter_names_changed'])
        assert head_names<=set(report['source_Adam_state_names_changed'])
        # The option actually changes the original direction and sprint rows,
        # rather than silently continuing only the new tail residual.
        for start,stop in ((0,9),(9,12)):
            assert torch.count_nonzero(restored.policy.action_net.weight[start:stop]-source.policy.action_net.weight[start:stop])>0
            assert torch.count_nonzero(restored.policy.action_net.bias[start:stop]-source.policy.action_net.bias[start:stop])>0
        for name in head_names:
            old_parameter=dict(source.policy.named_parameters())[name]
            new_parameter=dict(restored.policy.named_parameters())[name]
            assert restored.policy.optimizer.state[new_parameter]['step'].item()==(
                source.policy.optimizer.state[old_parameter]['step'].item()+24)
        assert anchored['legacy_anchor_final_fit']['legacy_tactic_kl']['mean']<free['legacy_anchor_final_fit']['legacy_tactic_kl']['mean']
    else:
        assert len(trained)==6 and not head_names&trained
        assert all(new_params[name]==old_params[name] for name in head_names)
        assert report['legacy_action_head_scope']['authorized_parameter_names']==[]
    assert all(p.requires_grad for p in restored.policy.parameters()) and not restored.frozen_policy_parameter_names
    assert not restored._batch_ready and restored.rollout_buffer.pos==0
    assert report['legacy_choice_anchor']['reference']['teacher_and_targets_unchanged']
    assert report['legacy_choice_anchor']['reference']['target_actions']==['none','roll','light']
    assert not report['legacy_choice_anchor']['reference']['new_tactic_total_mass_targeted']
    assert anchored['verification']['parameter_and_Adam_roundtrip_exact']
    for epoch in report['loss_history']:
        expected=(2*epoch['mean_anchor_movement_KL']+epoch['mean_anchor_legacy_tactic_KL'])/3
        assert epoch['mean_anchor_objective_KL']==pytest.approx(expected,rel=1e-6)
        assert epoch['mean_total_objective']==pytest.approx(epoch['mean_weighted_joint_NLL']+50*expected,rel=1e-6)


def test_legacy_reference_requires_explicit_anchor_before_loading():
    with pytest.raises(ValueError,match='requires explicit fixed real anchors'):
        initializer.initialize('unused','unused','unused',legacy_reference_checkpoint='unused',device='cpu')
