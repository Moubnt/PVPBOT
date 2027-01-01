"""Teacher contract and real CLI validation; never starts devices or allocates CUDA."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / 'runs/analysis/full_tactics_001/collect_combat_guard_demonstrations.py'
SPEC = spec_from_file_location('combat_guard_collector_test', PATH)
m = module_from_spec(SPEC)
sys.modules[SPEC.name] = m
SPEC.loader.exec_module(m)


def proof(**changes):
    from pvpbot2.sprint_attack_gate import FULL_TACTIC_VERSION
    return dict(version=FULL_TACTIC_VERSION, attackblocked=False,
        observedrunning=False, observedlocomotion=False, observedsprintheld=True,
        observedstandingneutral=True, w_held_100ms=False, guard_reset_attack_ready=True, **changes)


def mask(*tactics):
    result = np.zeros(27, bool)
    result[[0, 9, 10, 12]] = True
    result[[12+t for t in tactics]] = True
    return result


def row(seq, identity=27032000, phase=.1, **changes):
    at = 100.+seq*.05
    slot = dict(valid=True, animation_clock_observed=True, animation_internal_id=identity,
        animation_elapsed_seconds=phase, animation_duration_seconds=2., animation_speed=1.,
        sample_ended=at, local_id=11, hp=100, max_hp=100)
    return dict(sequence=seq, read_ended=at, external_gap=False,
        slots=[slot, dict(slot, local_id=12, animation_internal_id=10000000)],
        input=dict(enabled=True, held=['space'], pending={}),
        hp_micro=dict(complete=True, events=[]), **changes)


def confirmation(action, identity, *, guard=False):
    return dict(event='full_tactic_confirmation' if guard else 'tactic_confirmation', record=dict(
        event='physical_request_confirmed' if guard else 'tactic_confirmed', action_id=action,
        status='physical_request_confirmed' if guard else 'confirmed', expected_match=True,
        source_clock_reliable=True, result_clock=dict(animation_id=identity, phase_s=.05)))


def sample(action_id, seq, tactic):
    return SimpleNamespace(action_id=action_id, from_sample_id=f'trial:{seq}',
                           sampled_action=(0, 0, tactic), sampled_at=100.+seq*.05+.002)


def observe(t, r, events=()):
    t.observe(r, events, model_steps=20, guard_ids={10019000}, hurt_ids={5000,5001,60502, 10019500})


def started():
    t = m.GuardTeacher()
    observe(t, row(0, 10000000))
    t.submitted(sample('model_Light', 0, 2), 0, 'historical_model', .5)
    observe(t, row(1), [confirmation('model_Light', 27032000)])
    assert t.attempt is not None
    return t


def test_wait_is_one_tick_then_guard_uses_actual_mask_not_Light_permission():
    t = started()
    manager = SimpleNamespace(sprint_proof=proof())
    a, reason = t.decide(row(1), mask(2), manager, row_index=1)
    assert a[2] == 0
    t.submitted(sample('wait', 1, 0), 1, 'scripted_teacher', .5)
    observe(t, row(2, phase=.15))
    a, reason = t.decide(row(2), mask(2, 10), manager, row_index=2)
    assert a[2] == 10 and reason == 'guard_hold_at_current_Block_cancel'


def test_success_requires_actual_chain_first_hit_counter_and_observed_mutual_damage():
    t = started(); manager = SimpleNamespace(sprint_proof=proof(),attack_ids={27032000})
    t.decide(row(1), mask(2), manager, row_index=1)
    t.submitted(sample('wait', 1, 0), 1, 'scripted_teacher', .5)
    first=row(2,phase=.15);first['slots'][1]['animation_internal_id']=5001
    first['hp_micro']['events']=[dict(actor='enemy',kind='damage',old=100,new=80,at=100.09)]
    observe(t,first); t.submitted(sample('guard', 2, 10), 2, 'scripted_teacher', .5)
    counter=row(3,10019000);counter['slots'][1]['animation_internal_id']=27032000
    observe(t,counter,[confirmation('guard',10019000,guard=True)])
    action, _ = t.decide(row(3, 10019000), mask(2), manager, row_index=3)
    assert action[2] == 2
    t.submitted(sample('final', 3, 2), 3, 'scripted_teacher', .5)
    observe(t, row(4, phase=.05), [confirmation('final', 27032000)])
    assert not t.finished
    for seq in range(5, 17):
        r=row(seq,phase=.05+(seq-4)*.05)
        if seq==8:r['hp_micro']['events']=[dict(actor='self',kind='damage',old=100,new=80,at=100.4)]
        if seq==9:r['hp_micro']['events']=[dict(actor='enemy',kind='damage',old=80,new=60,at=100.435)]
        observe(t,r)
    assert t.finished[0]['status'] == 'success'
    assert t.finished[0]['trade_label']=='mutual_damage_in_observed_second_light_context'
    assert t.finished[0]['final_attack_window_completed']
    assert t.finished[0]['teacher_indices'] == [1, 2, 3]
    assert 0 not in t.finished[0]['teacher_indices']  # model context not expert


@pytest.mark.parametrize('failure', ['hurt', 'gap', 'hp_missing', 'identity', 'clock_missing'])
def test_bad_chain_keeps_failure_and_produces_no_success(failure):
    t = started(); r = row(2)
    if failure == 'hurt': r['slots'][0]['animation_internal_id'] = 10019500
    if failure == 'gap': r['sequence'] = 3
    if failure == 'hp_missing': r['hp_micro']['complete'] = False
    if failure == 'identity': r['slots'][1]['local_id'] = 13
    if failure == 'clock_missing': r['slots'][0]['animation_clock_observed'] = False
    observe(t, r)
    assert t.attempt is None and t.finished[0]['status'] == 'failed'


def test_unconfirmed_guard_does_not_admit_Light_even_if_mask_allows_it():
    t = started(); t.submitted(sample('guard', 1, 10), 1, 'scripted_teacher', .5)
    observe(t, row(2, 10019000))
    action, _ = t.decide(row(2), mask(2), SimpleNamespace(sprint_proof=proof()), row_index=2)
    assert action[2] == 0
    t.close('no_confirmation')
    assert t.finished[0]['status'] == 'failed'


def sampled_reset_manager(source):
    return SimpleNamespace(sprint_proof=proof(),
        config={'sampled_guard_reset_version':'sampled_light_preserves_guard_reset_v1'},
        sampled_guard_reset_source=lambda **kw: source)


def test_current_reset_source_allows_independent_light_before_guard_receipt():
    t=started();t.submitted(sample('guard',1,10),1,'scripted_teacher',.5)
    r=row(2);r['input']['held']=['w','space','guard']
    observe(t,r)
    masks=mask(2);masks[1]=True
    source={'guard_request_id':'guard','sequence':2}
    action,reason=t.decide(r,masks,sampled_reset_manager(source),row_index=2)
    assert action==(1,0,2) and reason=='independent_Light_on_current_verified_reset_source'
    assert 'guard_confirmed_at' not in t.attempt
    t.submitted(sample('final',2,2),2,'scripted_teacher',.5)
    observe(t,row(3,10019000),[confirmation('guard',10019000,guard=True)])
    assert t.attempt['stage']=='final_light_requested'
    action,_=t.decide(r,masks,sampled_reset_manager(source),row_index=3)
    assert action[2]==0  # no duplicate Light on the late receipt
    observe(t,row(4,5001))
    assert t.finished[0]['failure']=='self_interrupted_by_hurt_or_death'


@pytest.mark.parametrize('failure',['missing_source','wrong_request','closed_light','missing_space'])
def test_preselected_light_requires_current_proof_actual_keys_and_mask(failure):
    t=started();t.submitted(sample('guard',1,10),1,'scripted_teacher',.5)
    r=row(2);r['input']['held']=['w','space','guard']
    masks=mask(2);masks[1]=True
    source={'guard_request_id':'guard','sequence':2}
    if failure=='missing_source':source=None
    if failure=='wrong_request':source['guard_request_id']='other'
    if failure=='closed_light':masks[14]=False
    if failure=='missing_space':r['input']['held'].remove('space')
    action,_=t.decide(r,masks,sampled_reset_manager(source),row_index=2)
    assert action[2]==0 and 'guard_confirmed_at' not in t.attempt


def test_reset_prepares_actual_forward_keys_with_a_separate_legal_decision():
    t=started();masks=mask(10);masks[1]=True
    action,reason=t.decide(row(1),masks,sampled_reset_manager(None),row_index=1)
    assert action==(1,0,0) and 'prepare_W_Space' in reason
    r=row(2);r['input']['held']=['w','space']
    action,_=t.decide(r,masks,sampled_reset_manager(None),row_index=2)
    assert action==(1,0,10)


def test_missing_guard_receipt_cannot_be_certified_from_light_and_damage_alone():
    t,_=final_light_started()
    a=t.attempt
    a['damage_events'].extend(dict(actor=actor,kind='damage',old=100,new=75,at=100.245)
                              for actor in ('self','enemy'))
    del a['guard_confirmed_at']
    t._finish_tail(a,101.)
    assert t.finished[0]['status']=='failed'
    assert t.finished[0]['guard_to_light_request_s'] is None


def test_w100ms_joint_gate_cannot_be_bypassed_by_marginal_mask():
    p = proof(); p.update(observedrunning=True, observedstandingneutral=False)
    masks = mask(2); masks[1] = True
    assert m.choose_legal(2, masks, p, {'space'}, require_space=True) is None
    p['w_held_100ms'] = True
    assert m.choose_legal(2, masks, p, {'space'}, require_space=True) == (1, 0, 2)


def test_guard_needs_actual_space_or_jointly_legal_hold_request():
    masks = mask(10); masks[10] = False
    assert m.choose_legal(10, masks, proof(), set(), require_space=True) is None
    assert m.choose_legal(10, masks, proof(), {'space'}, require_space=True) == (0, 0, 10)
    masks[10] = True
    assert m.choose_legal(10, masks, proof(), set(), require_space=True) is None
    masks[1] = True
    assert m.choose_legal(10, masks, proof(), set(), require_space=True) == (1, 1, 10)


def test_guard_confirmation_without_physical_space_fails_even_after_hold_request():
    t=started(); t.submitted(sample('guard',1,10),1,'scripted_teacher',.5)
    current=row(2,10019000); current['input']['held']=['guard']
    observe(t,current,[confirmation('guard',10019000,guard=True)])
    assert t.attempt is None
    assert t.finished[0]['failure']=='guard_confirmed_without_actual_space'


def test_reset_light_waits_for_observed_space_each_source_not_an_intended_hold():
    t=started(); t.submitted(sample('guard',1,10),1,'scripted_teacher',.5)
    observe(t,row(2,10019000),[confirmation('guard',10019000,guard=True)])
    current=row(3,10019000); current['input']['held']=['guard']
    masks=mask(2); masks[1]=True
    action,reason=t.decide(current,masks,SimpleNamespace(sprint_proof=proof()),row_index=3)
    assert action==(1,1,0) and 'prepare_actual_space' in reason
    current['input']['held']=['guard','space','w']
    action,reason=t.decide(current,masks,SimpleNamespace(sprint_proof=proof()),row_index=4)
    assert action[2]==2 and t.attempt['final_light_source_held_keys']==['guard','space','w']


def test_new_hold_requires_legal_W_and_sprint_and_never_bypasses_running_attack_gate():
    masks=mask(2,10); masks[1]=True
    p=proof(); p.update(observedrunning=True,observedstandingneutral=False)
    assert m.choose_legal(2,masks,p,set(),require_space=True) is None
    assert m.choose_legal(10,masks,p,set(),require_space=True)==(1,1,10)
    masks[10]=False
    assert m.choose_legal(10,masks,p,set(),require_space=True) is None


def test_model_R1_without_actual_confirmation_never_starts_teacher():
    t = m.GuardTeacher(); observe(t, row(0))
    t.submitted(sample('model_Light', 0, 2), 0, 'historical_model', .5)
    observe(t, row(1))
    assert t.attempt is None


def final_light_started(*,first_hit=True,enemy_hurt=True,counter=True):
    t=started(); manager=SimpleNamespace(sprint_proof=proof(),attack_ids={27032000})
    t.decide(row(1),mask(2),manager,row_index=1)
    t.submitted(sample('wait',1,0),1,'scripted_teacher',.5)
    first=row(2)
    if enemy_hurt:first['slots'][1]['animation_internal_id']=5001
    if first_hit:first['hp_micro']['events']=[dict(actor='enemy',kind='damage',old=100,new=80,at=100.09)]
    observe(t,first)
    t.submitted(sample('guard',2,10),2,'scripted_teacher',.5)
    r=row(3,10019000)
    if counter:r['slots'][1]['animation_internal_id']=27032000
    observe(t,r,[confirmation('guard',10019000,guard=True)])
    t.submitted(sample('final',3,2),3,'scripted_teacher',.5)
    observe(t,row(4,phase=.05),[confirmation('final',27032000)])
    return t,manager


@pytest.mark.parametrize('dealt',[True,False])
def test_final_light_hurt_retains_damage_35ms_later_without_new_attack_or_BC_None(dealt):
    t,manager=final_light_started()
    hit=row(5,5001,phase=.01)
    hit['hp_micro']['events']=[dict(actor='self',kind='damage',old=100,new=70,at=100.245)]
    observe(t,hit)
    assert t.attempt['stage']=='final_HP_tail' and not t.finished
    assert t.attempt['mechanical_chain_observed']
    assert not t.attempt['final_attack_window_completed']
    deadline=t.attempt['tail_deadline_at']
    for seq in (5,6,7,8):
        if seq>5:
            r=row(seq,5001,phase=.01+(seq-5)*.05)
            if seq==6 and dealt:
                r['hp_micro']['events']=[dict(actor='enemy',kind='damage',old=80,new=55,at=100.280)]
            observe(t,r)
        if t.attempt is not None:
            assert t.attempt['tail_deadline_at']==deadline  # repeated hurt cannot extend
            action,reason=t.decide(row(seq,5001),mask(2,6,10),manager,row_index=seq)
            assert action[2]==0 and reason=='diagnostic_HP_tail_None_not_BC_expert'
            t.submitted(sample(f'tail{seq}',seq,0),seq,'scripted_teacher',.5)
    result=t.finished[0]
    assert result['final_light_context_damage']=={'self':30,'enemy':25 if dealt else 0}
    assert result['status']==('success' if dealt else 'failed')
    assert result['trade_label']==('mutual_damage_in_observed_second_light_context' if dealt else 'self_damage_only')
    assert result['teacher_indices']==[1,2,3]
    assert result['settlement_indices']==[5,6,7]


@pytest.mark.parametrize('missing',['first_hit','enemy_hurt','counter'])
def test_mutual_second_context_without_required_first_chain_is_not_success(missing):
    kwargs={missing:False}; t,_=final_light_started(**kwargs)
    hit=row(5,5001,phase=.01)
    hit['hp_micro']['events']=[dict(actor=a,kind='damage',old=100,new=75,at=100.245)
                               for a in ('self','enemy')]
    observe(t,hit)
    for seq in (6,7,8):observe(t,row(seq,5001,phase=.01+(seq-5)*.05))
    result=t.finished[0]
    assert result['mechanical_chain_observed'] and result['status']=='failed'
    assert result['trade_label']=='mutual_damage_in_observed_second_light_context'


def test_done_observation_records_final_damage_without_needing_enabled_inputs():
    t,_=final_light_started()
    terminal=row(5,60502,phase=.01)
    terminal['input']['enabled']=False
    terminal['slots'][0]['hp']=0
    terminal['hp_micro']['events']=[dict(actor=a,kind='damage',old=100,new=0,at=100.245)
                                    for a in ('self','enemy')]
    t.observe(terminal,(),model_steps=20,guard_ids={10019000},hurt_ids={5001,60502},terminal=True)
    assert t.attempt is None
    result=t.finished[0]
    assert result['status']=='success' and result['HP_tail_end']=='environment_done'
    assert result['final_light_context_damage']=={'self':100,'enemy':100}


def test_missing_terminal_interval_retains_last_HP_edge_but_cannot_make_success():
    t,_=final_light_started()
    terminal=row(9,60502,phase=.01)
    event=dict(actor='self',kind='damage',old=100,new=0,at=100.445)
    terminal['hp_micro']['events']=[event]
    t.observe(terminal,(),model_steps=20,guard_ids={10019000},hurt_ids={5001,60502},terminal=True)
    result=t.finished[0]
    assert result['status']=='failed' and result['trade_label']=='unknown_incomplete_chain'
    assert result['last_edge_only_damage_unknown_chain_coverage']==[event]


@pytest.mark.parametrize('failure',['clock','HP','identity','disabled'])
def test_tail_cannot_turn_discontinuous_observation_into_success(failure):
    t,_=final_light_started();observe(t,row(5,5001))
    r=row(6,5001)
    if failure=='clock':r['slots'][0]['animation_clock_observed']=False
    if failure=='HP':r['hp_micro']['complete']=False
    if failure=='identity':r['slots'][0]['local_id']=99
    if failure=='disabled':r['input']['enabled']=False
    observe(t,r)
    assert t.finished[0]['status']=='failed'
    assert t.finished[0]['trade_label']=='unknown_incomplete_chain'


def test_import_does_not_replace_production_evaluation():
    from scripts.train_live import evaluate_frozen
    assert evaluate_frozen.__module__ == 'scripts.train_live'
    assert evaluate_frozen.__name__ == 'evaluate_frozen'


def teacher_launcher():
    spec = spec_from_file_location('combat_guard_launcher_test', PATH.with_name('run_teacher.py'))
    launcher = module_from_spec(spec)
    spec.loader.exec_module(launcher)
    return launcher


def test_launcher_strips_both_template_horizon_forms_and_keeps_unowned_options():
    launcher = teacher_launcher()
    assert launcher.forward_training_arguments(['--defense-seconds', '40', '--seed', '9',
        '--eval-trial-seconds=10', '--defense-seconds=17', '--skip-initial-evaluation']) == ['--seed', '9']


def test_launcher_does_not_apply_training_overrides_during_teacher_evaluation():
    launcher = teacher_launcher()
    assert launcher.forward_training_arguments(['--learning-rate', '3e-5', '--gamma=.9995',
        '--entropy-coef', '.005', '--entropy-coef=.01',
        '--attack-whiff-cost-hp', '20', '--guard-break-cost-hp', '1500']) == [
        '--attack-whiff-cost-hp', '20', '--guard-break-cost-hp', '1500']


@pytest.mark.parametrize('option', ['--defense-seconds', '--defense-seconds=10',
                                    '--eval-trial-seconds', '--eval-trial-seconds=10'])
def test_collector_owns_D_horizon_and_rejects_forwarded_override(tmp_path, option):
    with pytest.raises(ValueError, match='Collector owns'):
        m.main(['--source', str(tmp_path), option] + ([] if '=' in option else ['10']))


def test_real_D_CLI_uses_defense_horizon_and_passes_pre_cuda_validation(tmp_path, monkeypatch):
    """Exercise the previously failing production validator, not the fake Env."""
    import json
    from scripts import train_live
    from pvpbot2 import evaluation_horizon
    launcher = teacher_launcher()
    root = PATH.parents[3]
    template = json.loads((root/'runs/jobs/full_tactics_combat_continuation_train_008/job.json').read_text(
        encoding='utf-8'))['arguments'][1:]
    forwarded = launcher.forward_training_arguments(template)
    assert all(a.split('=')[0] not in ('--defense-seconds', '--eval-trial-seconds') for a in forwarded)
    source = tmp_path/'source'; source.mkdir()
    (source/'manifest.json').write_text('{}', encoding='utf-8')
    output = tmp_path/'not_started'
    calls = []
    original_main, original_validate = train_live._main, evaluation_horizon.validate_eval_trial_seconds
    original_eval = train_live.evaluate_frozen
    def checked_main(args, **kwargs):
        assert args.stage == 'D_pvp' and args.defense_seconds == 25.
        assert args.eval_trial_seconds is None and args.mode == 'evaluate'
        assert args.eval_episodes == 3 and args.eval_inference_device == 'cpu'
        return original_main(args, **kwargs)
    def checked_horizon(stage, seconds, attack_delay_max):
        original_validate(stage, seconds, attack_delay_max)
        calls.append((stage, seconds))
    class PreCUDAReached(Exception): pass
    def stop_before_cuda(): raise PreCUDAReached('validated; no CUDA or devices started')
    monkeypatch.setattr(train_live, '_main', checked_main)
    monkeypatch.setattr(evaluation_horizon, 'validate_eval_trial_seconds', checked_horizon)
    monkeypatch.setattr(train_live, 'require_cuda', stop_before_cuda)
    with pytest.raises(PreCUDAReached):
        m.main(['--source', str(source), '--output', str(output), '--demo-trial-seconds', '25', *forwarded])
    assert calls == [('D_pvp', None)]
    assert train_live.evaluate_frozen is original_eval and not output.exists()
    assert (source/'manifest.json').read_text() == '{}'
    # The previously injected A-only option is still correctly rejected.
    with pytest.raises(ValueError, match='only allowed for A_roll'):
        original_validate('D_pvp', 25., 1.)


@pytest.mark.parametrize('interrupt', [False, True])
def test_collect_saves_actual_source_rows_and_restores_rng_without_optimizer(tmp_path, monkeypatch, interrupt):
    import torch
    from pvpbot2 import checkpoint, evaluation_horizon, frozen_inference
    from pvpbot2.boundary_ppo import ExternalInterruption
    calls = []
    monkeypatch.setattr(checkpoint, 'capture_rng_state', lambda extra: 'saved_rng')
    monkeypatch.setattr(checkpoint, 'restore_rng_state', lambda state, extra: calls.append(('restore_rng', state)))
    class Horizon:
        def __init__(self, *a): pass
        def activate(self): calls.append('activate')
        def restore(self): calls.append('restore_horizon')
    monkeypatch.setattr(evaluation_horizon, 'EvaluationHorizon', Horizon)
    class Policy:
        def __call__(self, obs, **kwargs):
            assert obs.device.type == 'cpu'
            return torch.tensor([[0, 0, 0]]), torch.tensor([.3]), torch.tensor([-.2])
    monkeypatch.setattr(frozen_inference, 'frozen_evaluation_policy',
                        lambda *a, **kw: (Policy(), torch.device('cpu')))
    model = SimpleNamespace(_n_updates=7, num_timesteps=44, boundary_policy_version=9)
    manager = SimpleNamespace(guard_ids={10019000}, tracker=SimpleNamespace(hurt_ids={60502}),
        sprint_proof=proof(), effective_slot={}, gates={'actions': {'guard_hold': {}, 'light': {}}})
    backend = SimpleNamespace(active=False, full_tactic_manager=manager,
        opponent_styles=('stationary_light_roll_v1',), events=[], output=tmp_path,
        rng=np.random.default_rng(9), schema={'flat_shape': [4]},
        observation_space=SimpleNamespace(shape=(4,)), local=SimpleNamespace(row=None), episodes=[],
        frames=SimpleNamespace(describe=lambda identity: {'attack_windows': [{'end_seconds': .5}]}))
    backend.emit = lambda event, **kw: backend.events.append(dict(event=event, **kw))
    class Env:
        waiting_for_begin = True
        def __init__(self): self.trial = -1
        def set_row(self, seq):
            self.seq = seq
            backend.local.row = row(seq, 10000000)
            self.latest_frame = SimpleNamespace(sample_id=f'{backend.episode_id}:{seq}',
                sampled_at=backend.local.row['read_ended'])
            manager.effective_slot = backend.local.row['slots'][0]
        def begin_next_episode(self, version):
            self.trial += 1
            backend.episode_id = f'fake:{self.trial}'
            self.set_row(0)
            return np.full((1, 4), self.trial, np.float32)
        def action_masks(self): return mask(2)[None, :]
        def clock(self): return self.latest_frame.sampled_at + .001
        def step(self, action):
            if interrupt: raise ExternalInterruption('simulated_real_gap')
            self.set_row(self.seq+1)
            done = self.seq == 2
            if done: backend.episodes.append({'damage_dealt': 0, 'damage_taken': 0})
            return np.full((1, 4), self.trial+self.seq, np.float32), [0.], [done], [{}]
        def stop(self, reason): calls.append(('paired_stop', reason))
    env = Env()
    def record(action, logp, value, current_mask, version, at):
        backend.sample = SimpleNamespace(sampled_action=tuple(action), action_id=f'a:{env.trial}:{env.seq}',
            from_sample_id=env.latest_frame.sample_id, sampled_at=at)
    backend.record_policy_sample = record
    args = dict(limits=m.Limits(), source=tmp_path/'source', kinds=['model'], episodes=2,
                seed=8, stop_file=tmp_path/'STOP', eval_trial_seconds=5)
    if interrupt:
        with pytest.raises(ExternalInterruption, match='simulated_real_gap'):
            m.collect(model, env, backend, **args)
    else:
        results = m.collect(model, env, backend, **args)
        assert results[0]['episodes'] == 2 and results[0]['policy_kind'] == 'scripted_demonstration'
    assert model._n_updates == 7 and model.num_timesteps == 44
    assert ('restore_rng', 'saved_rng') in calls and 'restore_horizon' in calls
    if interrupt: assert any(isinstance(x, tuple) and x[0] == 'paired_stop' for x in calls)
    archive = tmp_path/'combat_guard_demonstrations'
    data = np.load(archive/'all_source_samples.npz')
    assert data['obs'].dtype == np.float32 and data['actions'].dtype == np.int64
    assert data['masks'].dtype == np.bool_
    assert len(data['obs']) == (1 if interrupt else 4)
    np.testing.assert_array_equal(data['obs'][0], np.zeros(4, np.float32))
    import json
    records = json.loads((archive/'source_samples.json').read_text())
    assert all(r['role'] == 'historical_model' for r in records)
    assert records[0]['source_at'] == 100. and records[0]['sampled_at'] == 100.001
    manifest = json.loads((archive/'successful_teacher_candidates/manifest.json').read_text())
    assert not manifest['trusted_labels'] and manifest['accepted_source_indices'] == []
