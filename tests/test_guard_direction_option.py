"""Directional Guard prefixes with recorded clocks and fake requests only."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pvpbot2.full_pvp_env import FullPVPBackend
from pvpbot2.full_tactics import SAMPLED_GUARD_RESET_VERSION
from pvpbot2.attack_facing_gate import GUARD_ORIGIN_VERSION
from pvpbot2.guard_reset_execution import BLOCK_PHASES, DIRECTIONAL_VERSION, OPTION_VERSION, observation
from pvpbot2.guard_reset_option import GuardResetOption
from pvpbot2.input_runtime import ActionRequest, DIRECTIONS
from pvpbot2.roll_primitive import FixedForwardRollPrimitive
from tests.test_full_tactics_manager import manager, frames
from tests.test_guard_pending2227 import setup_reset
from tests.test_guard_reset332 import prepare


def ready(m, direction, animation=27032000):
    row, opt, sent, _ = prepare(m, animation)
    m.config['sampled_guard_reset_version'] = SAMPLED_GUARD_RESET_VERSION
    row['slots'][0]['local_id'] = 47
    execution = NS(allow_directional=False, wait=None)
    m.backend.local.runtime._guard_reset_execution = execution
    calls = []

    def choose(current, source):
        calls.append((current['sequence'], source))
        return direction, [0.] + [1/8]*8

    if direction is not None:
        opt.enable_direction_policy(NS(choose=choose))
    assert execution.allow_directional == (direction is not None)
    opt.begin(NS(action_id='intent', sampled_action=(3, 0, 10), log_probability=-.7))
    assert not opt.prefix_due() and not opt.advance_accepted_prefix(row['read_ended'])
    assert not sent and not calls
    delta = BLOCK_PHASES[animation]-1/60-.2
    row['sequence'] += 15
    row['read_ended'] += delta
    row['slots'][0]['sample_ended'] += delta
    row['slots'][0]['animation_elapsed_seconds'] += delta
    m.gates['actions']['guard_hold']['allowed'] = True
    opt.observe(row, True)
    assert opt.prefix_due() and not calls
    return row, opt, sent, calls


@pytest.mark.parametrize('animation', list(BLOCK_PHASES))
@pytest.mark.parametrize('direction', range(1, 9))
def test_only_draw_at_dispatch_and_preserve_direction_until_light(manager, animation, direction):
    row, opt, sent, calls = ready(manager, direction, animation)
    original = np.ones(28, bool)
    before = opt.mask(original)
    assert np.flatnonzero(before).tolist() == [0, 9, 12, 13] and not calls
    current = NS(action_id='current', sampled_action=(0, 0, 0), log_probability=-.1)
    assert opt.dispatch_prefix(current, row['read_ended']+.001)
    assert not opt.dispatch_prefix(current, row['read_ended']+.002)
    assert calls == [(row['sequence'], animation)]
    guard, = sent
    assert guard.direction == manager.backend.cadence.direction == direction
    assert (guard.request_id, guard.sprint, guard.tactic, guard.sampled_log_prob) == ('intent', 1, 10, -.7)
    event, = [e for e in manager.backend.events if e['event']=='guard_reset_intent_dispatched']
    assert event['current_sampled_action'] == current.sampled_action
    assert event['state']['guard_direction'] == direction
    assert event['state']['guard_direction_sequence'] == row['sequence']
    assert event['state']['guard_direction_probabilities'] == [0.] + [1/8]*8
    assert np.flatnonzero(opt.mask(original)).tolist() == [direction, 9, 12, 13]
    other = direction % 8 + 1
    row['input'].update(held=[*DIRECTIONS[other], 'space', 'guard'], held_tactics={'guard':'intent'})
    assert opt.light_source() is None
    row['input']['held'] = [*DIRECTIONS[direction], 'space', 'guard']
    assert np.flatnonzero(opt.mask(original)).tolist() == [direction, 9, 13, 14]
    assert manager.sampled_guard_reset_source(NS(sampled_action=(other, 0, 2))) is None
    sample = NS(action_id='light', sampled_action=(direction, 0, 2))
    source = manager.sampled_guard_reset_source(sample)
    assert source['direction'] == direction and source['version'] == DIRECTIONAL_VERSION
    assert source['source_animation_id'] == animation
    ActionRequest('light', direction=direction, tactic=2, guard_reset_light_source=source).validate()
    opt.selected(sample)
    assert np.flatnonzero(opt.mask(original)).tolist() == [direction, 9, 12, 13]
    assert original.all() and len(calls) == 1
    opt.receipt(dict(status='completed', request_id='light', source=dict(source, direction=other)))
    assert opt.active is not None
    opt.receipt(dict(status='completed', request_id='light', source=source))
    assert opt.active is None and opt.last_result['status']=='completed'


def test_default_preserves_forward_contract(manager):
    row, opt, sent, calls = ready(manager, None)
    assert opt.direction_policy is None and opt.advance_accepted_prefix(row['read_ended']+.001)
    assert not calls and sent[0].direction==1 and 'guard_direction' not in opt.active
    row['input'].update(held=['w','space','guard'], held_tactics={'guard':'intent'})
    source = opt.light_source()
    assert source['version']==OPTION_VERSION and 'direction' not in source


@pytest.mark.parametrize('d', range(1,9))
@pytest.mark.parametrize('body', ['run','move_cancel'])
def test_running_heading_gate_cannot_leave_a_committed_pair_without_an_action(manager,d,body):
    row,opt,sent,calls=ready(manager,d,27032300)
    assert opt.advance_accepted_prefix(row['read_ended']+.001)
    row['input'].update(held=[*DIRECTIONS[d],'space','guard'],held_tactics={'guard':'intent'})
    # The original frame may still show a running body or a Move window.
    # Preserve the independent direction gate, including when Roll is closed.
    proof=manager.sprint_proof
    proof.update(version=GUARD_ORIGIN_VERSION, observedrunning=body=='run',
                 move_cancel_ready=body=='move_cancel', guard_reset_attack_ready=body=='run',
                 observedsprintheld=True, observedjump=False, attackblocked=False,
                 facing={'valid':True,'rule':{'jumping_degrees':20.},'angle_degrees':0.,
                         'cosine_float32':1.,'jumping_aligned':True})
    original=np.ones(28,bool)
    original[13]=False
    assert np.flatnonzero(opt.mask(original)).tolist()==[d,9,14 if d in (1,5,8) else 12]
    original[13]=True
    assert opt.mask(original)[13]
    proof.update(observedrunning=False,guard_reset_attack_ready=True)
    assert np.flatnonzero(opt.mask(original)).tolist()==[d,9,13,14]
    assert len(calls)==len(sent)==1


@pytest.mark.parametrize('d', [1, 3, 6, 7])
def test_backend_logs_and_submits_actual_direction_without_relabelling(manager, monkeypatch, d):
    row, opt, sent, calls = ready(manager, d)
    b = manager.backend
    b.active = b.attacks_enabled = b.full_tactics = True
    b.mobility_mode = b.sprint_guarded_neutral_roll = b._tail_active = False
    b._poll_start_commit = b._remote_notice = b._human_missed_decision = lambda: None
    b._can_control_in_tail = b._free_stop_light_direction_ready = lambda: False
    b.episode_stats = dict(controllable_steps=0, controllable_tactic_decisions=0)
    b.full_tactic_manager = manager
    b._learner_recovery = b._roll_input_commitment = b._start_barrier = None
    b.movement_feedback = b.tactic_confirmation = None
    b.far_forward_gate = NS(proof=lambda: {})
    b.local.row = row
    b.local.runtime.snapshot = lambda: row['input']
    b.roll_primitive = FixedForwardRollPrimitive()
    monkeypatch.setattr('pvpbot2.full_pvp_env.time', NS(perf_counter=lambda:row['read_ended']+.001))

    def submit(action_id, action):
        b.sample = NS(action_id=action_id, sampled_action=action, sampled_at=row['read_ended'],
                      actual_mask=opt.mask(np.ones(28, bool)), log_probability=-.2)
        FullPVPBackend.submit_sampled_action(b, action)
        event = [e for e in b.events if e['event']=='actuator_decision'][-1]
        assert event['sampled_action'] == action and event['log_probability'] == -.2
        return event

    event = submit('maintenance', (0,0,0))
    assert event['physical_action']==(d,1,10)
    assert event['execution_direction_source']=='guard_reset_direction_policy'
    row['input'].update(held=[*DIRECTIONS[d], 'space','guard'], held_tactics={'guard':'intent'})
    row['sequence'] += 1
    event = submit('light', (d,0,2))
    assert event['physical_action']==(d,0,2)
    assert [r.direction for r in sent]==[d,d] and len(calls)==1
    assert sent[1].guard_reset_light_source['direction']==d
    assert sent[1].guard_reset_light_source['guard_request_id']=='intent'
    assert opt.active['light_request_id']=='light'


def test_opt_in_only_before_a_deferred_reset_and_with_local_runtime(manager):
    with pytest.raises(ValueError):
        GuardResetOption(manager).enable_direction_policy(NS(choose=lambda *_:None))
    row, opt, sent, calls = ready(manager, 2)
    with pytest.raises(RuntimeError):
        opt.enable_direction_policy(opt.direction_policy)
    manager.backend.local.runtime._guard_reset_execution.allow_directional = False
    with pytest.raises(RuntimeError):
        opt.advance_accepted_prefix(row['read_ended'])
    assert not calls and not sent


@pytest.mark.parametrize('d,p', [
    (0,[1.]+[0.]*8), (9,[0.]+[1/8]*8), (True,[0.]+[1/8]*8),
    (2,[1/9]*9), (2,[0.]+[.1]*8), (2,[0.]+[1/8]*7), (2,[0.,1.]+[0.]*7),
    (2,[0.,-.1,.6,.5]+[0.]*5), (2,[0.,float('nan')]+[1/7]*7),
])
def test_invalid_choice_cannot_issue_guard(manager, d, p):
    row, opt, sent, _ = ready(manager, 4)
    opt.direction_policy.choose = lambda *_: (d,p)
    with pytest.raises(ValueError):
        opt.advance_accepted_prefix(row['read_ended'])
    assert not sent and not opt.active['guard_dispatched']


@pytest.mark.parametrize('dispatched', [False,True])
def test_legal_roll_keeps_priority_and_never_redraws(manager, dispatched):
    row, opt, sent, calls = ready(manager, 7)
    if dispatched:
        assert opt.advance_accepted_prefix(row['read_ended']+.001)
    sample = NS(action_id='r', sampled_action=(manager.backend.cadence.direction,0,1))
    assert not opt.dispatch_prefix(sample, row['read_ended']+.002)
    opt.selected(sample)
    assert len(calls)==len(sent)==int(dispatched) and opt.active is None
    assert opt.last_result['reason']=='policy_selected_legal_Roll'


@pytest.mark.parametrize('defect', [None, 'raw', 'owner', 'direction', 'version', 'disabled'])
def test_execution_proof_binds_direction_owner_and_observed_keys(defect):
    backend, manager, row, receipt, events = setup_reset(2232)
    runtime = backend.local.runtime
    runtime._guard_reset_execution = NS(allow_directional=defect!='disabled')
    opt = manager.guard_reset_option
    opt.direction_policy = NS(choose=None)
    opt.active['guard_direction'] = 6
    source = receipt['source']
    source.update(version=DIRECTIONAL_VERSION, direction=6)
    raw = receipt['guard_receipt']['observed_row']
    raw['input']['held'] = ['guard','space','light','a','s']
    receipt['guard_receipt'] = observation(raw, raw['read_ended'], True, finite_option=True, direction=6)
    if defect=='raw':
        receipt['guard_receipt']['observed_row']['input']['held'] = ['guard','space','w']
    if defect=='owner':opt.active['guard_direction'] = 7
    if defect=='direction':source['direction'] = 7
    if defect=='version':
        source.update(version=OPTION_VERSION)
        source.pop('direction')
    backend._observe_guard_reset_execution(row, manager)
    assert (manager.tracker.pending_tactic is None)==(defect is None)
    assert sum(name=='full_tactic_confirmation' for name,_ in events)==int(defect is None)
