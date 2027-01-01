"""Finite alternating full-PPO learners for the small-thrust mirror matchup.

Only one learner runs on the GPU at a time. Peer deployments are immutable.
Main and adversary have separate recovery pointers, optimizer/RNG and counters.
Imports neither connect to the peer nor start game control.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/analysis/full_tactics_001/spacing163'
sys.path[:0] = [str(ROOT), str(BASE), str(ROOT / 'scripts')]
PLAN = ROOT / 'runs/training_tracks/duel328/plan.json'
LEDGER = ROOT / 'runs/training_tracks/duel328/progress.json'
PHASES = ('adversary', 'main_anchor', 'main_adversary', 'main_rule')


def phase_sequence(plan):
    if plan.get('human_clone'):
        return ('clone', 'main_anchor', 'main_clone')
    return PHASES if plan.get('rule_opponent') else PHASES[:3]


def learner_role(phase):
    return phase if phase in ('clone', 'adversary') else 'main'


def refresh_clone(plan, ledger, checkpoint, cycle):
    """One separately counted BC refresh after real PPO, never replayed as PPO."""
    import run_long265 as ctl
    from train_human_clone import train
    if reason := ctl.stop_reason(ROOT):
        raise ctl.UserPause(reason)
    cfg = plan['human_clone']
    output = ROOT / 'runs/training_tracks/human336' / f'c{cycle:03d}_BC_refresh'
    expected = sha(Path(checkpoint) / 'manifest.json')
    if output.exists():
        report = read(output / 'BC_report.json')
        if report['source_manifest_sha256'] != expected:
            raise ValueError('BC refresh source mismatch; preserve prior result')
        ctl.verify_checkpoint(output)
    else:
        report = train(Path(checkpoint), Path(cfg['dataset']), output,
                       epochs=cfg['refresh_epochs'], lr=cfg['refresh_learning_rate'],
                       seed=936336 + cycle, event_weight=cfg['event_weight'])
    if report['new_PPO'] != 0 or not report['native_counters_unchanged']:
        raise ValueError('BC changed native PPO counters')
    key = str(output)
    history = ledger.setdefault('clone_BC_history', [])
    if not any(row['checkpoint'] == key for row in history):
        history.append(dict(checkpoint=key,source=checkpoint,
                            BC_Adam_updates=report['saved_BC_Adam_updates'],new_PPO=0))
        ledger['clone_BC_Adam_updates'] += report['saved_BC_Adam_updates']
    ledger['clone_checkpoint'] = key
    write(LEDGER, ledger)
    role_state = read(cfg['state'])
    role_state.update(latest_recoverable_candidate=key,source_checkpoint=key,
        candidate_policy_version=read(output/'manifest.json')['manifest']['policy_version'],
        human_clone_PPO_updates=ledger['clone_PPO_updates'],
        human_clone_BC_Adam_updates=ledger['clone_BC_Adam_updates'],
        last_BC_report=str(output/'BC_report.json'))
    write(cfg['state'], role_state)
    if reason := ctl.stop_reason(ROOT):
        raise ctl.UserPause(reason)
    return key


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_bundle(source, destination, template, *, paired_hp=None):
    from export_full_frozen_opponent import export
    from pvpbot2.frozen_model_assets import preflight_bundle
    source, destination = Path(source), Path(destination)
    expected = sha(source / 'manifest.json')
    period = 1/30 if paired_hp else .1
    if paired_hp and (len(paired_hp)!=2 or paired_hp[0]!=paired_hp[1] or paired_hp[0]<=0):
        raise ValueError('双侧采样需要相同的血量上限')
    if not destination.exists():
        export(source, destination, expected_sha256=expected, decision_period_s=period)
        if paired_hp:
            from pvpbot2.paired_rollout import SCHEMA
            actor=read(destination/'manifest.json')
            actor.update(paired_sampling=SCHEMA, paired_max_hp=paired_hp,
                         paired_reward=read(source/'manifest.json')['manifest']['actual_live_configuration']['combat_reward'])
            write(destination/'manifest.json',actor)
        base = read(template)
        equipment = ROOT / base['equipment_path']
        shutil.copyfile(equipment, destination / 'equipment.json')
        base.update(manifest_path=(destination / 'manifest.json').relative_to(ROOT).as_posix(),
                    manifest_sha256=sha(destination / 'manifest.json'),
                    equipment_path=(destination / 'equipment.json').relative_to(ROOT).as_posix(),
                    equipment_sha256=sha(destination / 'equipment.json'))
        write(destination / 'bundle.json', base)
    manifest = read(destination / 'manifest.json')
    if manifest['source']['checkpoint_manifest_sha256'] != expected:
        raise ValueError('immutable opponent source changed')
    if (manifest['decision_period_s'] != period or manifest['learning'] is not False
            or manifest.get('paired_max_hp') != paired_hp):
        raise ValueError('unexpected peer decision/learning contract')
    preflight_bundle(ROOT, read(destination / 'bundle.json'))
    return str(destination / 'bundle.json')


def export_clone_deployments(plan, ppo_checkpoint, refreshed_checkpoint, cycle, *,
                             previous_variant=None, previous_cycle=None):
    """Freeze both styles when requested; training still resumes the BC checkpoint.

    Selection advances after a completed clone phase, not a carried main phase.
    Repeating an already recorded export keeps its selection unchanged.
    """
    schedule = plan['human_clone'].get('deployment_variant_schedule', ['post_bc'])
    if (not isinstance(schedule, list) or not 1 <= len(schedule) <= 2
            or any(name not in ('pre_bc', 'post_bc') for name in schedule)
            or len(set(schedule)) != len(schedule)
            or type(cycle) is not int or cycle < 1):
        raise ValueError('invalid clone deployment variant schedule')
    if ((previous_variant is None) != (previous_cycle is None)
            or (previous_variant is not None and (
                previous_variant not in ('pre_bc', 'post_bc')
                or type(previous_cycle) is not int or not 1 <= previous_cycle <= cycle))):
        raise ValueError('invalid previous clone deployment selection')
    if previous_variant in schedule:
        advance = 0 if previous_cycle == cycle else 1
        selected = schedule[(schedule.index(previous_variant) + advance) % len(schedule)]
    else:
        # Preserve the original initial selection for a plan with no history.
        selected = schedule[(cycle - 1) % len(schedule)]
    variants = {'post_bc': export_bundle(refreshed_checkpoint,
        ROOT / 'runs/frozen_opponents' / f'human336_clone_c{cycle:03d}', plan['anchor_bundle'])}
    if 'pre_bc' in schedule:
        variants['pre_bc'] = export_bundle(ppo_checkpoint,
            ROOT / 'runs/frozen_opponents' / f'human337_clone_c{cycle:03d}_preBC', plan['anchor_bundle'])
    return dict(clone_deployment_variants=variants, clone_bundle=variants[selected],
                clone_bundle_variant=selected, clone_bundle_cycle=cycle)


def phase_command(plan, ledger, phase, cycle, remaining):
    whiff = plan['attack_whiff_cost_hp']
    if isinstance(whiff, bool) or not isinstance(whiff, (int, float)) or not 0 <= whiff <= 200:
        raise ValueError('invalid explicit whiff cost in duel plan')
    count = ledger.get('remaining_updates', {}).get(phase, plan['updates'][phase])
    if type(count) is not int or not 0 < count <= plan['updates'][phase]:
        raise ValueError('invalid uncompleted phase update debt')
    role = learner_role(phase)
    source = ledger[role + '_checkpoint']
    if phase in ('adversary', 'clone'):
        bundle = ledger['main_target_bundle']
    elif phase == 'main_anchor':
        pool = plan.get('anchor_pool', [plan['anchor_bundle']])
        if not isinstance(pool,list) or not pool or len(pool)>3 or len(set(pool))!=len(pool):
            raise ValueError('invalid immutable frozen opponent pool')
        # Pick once for this whole segment; its before/after exam keeps identity.
        bundle = pool[(cycle-1) % len(pool)]
        carried = ledger.get('main_anchor_resume_opponent')
        if carried is not None:
            if 'main_anchor' not in ledger.get('remaining_updates', {}):
                raise ValueError('carried anchor requires explicit remaining update debt')
            bundle = carried['bundle']
            retained = pool + plan.get('anchor_pool_retired', [])
            if bundle not in retained or sha(Path(bundle)) != carried['sha256']:
                raise ValueError('carried immutable anchor changed or is not a retained pool member')
    elif phase == 'main_adversary':
        bundle = ledger['adversary_bundle']
        if not bundle:
            raise ValueError('independent opponent has not completed PPO/export')
    elif phase == 'main_clone':
        bundle = ledger['clone_bundle']
        if not bundle:
            raise ValueError('human clone has not completed validation/export')
    elif phase == 'main_rule':
        rule = plan['rule_opponent']
        if rule['style'] != 'passive_retreat4_v1':
            raise ValueError('unknown duel rule opponent')
        bundle = rule['bundle']
    else:
        raise ValueError('unknown duel phase')
    style = 'passive_retreat4_v1' if phase == 'main_rule' else 'frozen_model'
    prefix = f'spacing328_c{cycle:03d}_{phase}'
    args = [sys.executable, '-X', 'utf8', str(BASE / 'run_long265.py'),
            '--prefix', prefix, '--source', source, '--configuration',
            plan['human_clone']['configuration'] if role=='clone' else plan['configuration'],
            '--roll-timing-config', plan['roll_timing_configuration'],
            '--seed', str(828000 + cycle * 10 + (PHASES + ('clone','main_clone')).index(phase)),
            '--opponent-rotation', style, '--opponent-update-counts',
            str(count), '--no-opponent-opening-flame-spear',
            '--frozen-opponent-bundle', bundle, '--segments', '1',
            '--evaluation-episodes', '6', '--defense-seconds', '180',
            '--max-round-seconds', '240', '--max-wall-seconds', str(max(300, int(remaining))),
            '--max-faults', '8', '--environment-retry', '--attack-whiff-cost-hp', str(whiff),
            '--handoff', plan['handoff']]
    if role == 'clone':
        args += ['--human-clone-contract']
    return prefix, role, args


def settle_phase(ledger, phase, result):
    """Idempotent per-chain accounting; never assigns an adversary to main."""
    key = result['chain']
    role = learner_role(phase)
    existing = next((h for h in ledger['history'] if h['chain']==key), None)
    before = existing['completed_batches'] if existing else 0
    if existing and (existing['role']!=role or result['completed_batches']<before):
        raise ValueError('phase accounting regressed or changed learner identity')
    ledger[role + '_checkpoint'] = result['checkpoint']
    ledger[role + '_PPO_updates'] += result['completed_batches'] - before
    if existing:
        existing.update(phase=phase,role=role,**result)
    else:
        ledger['accounted_chains'].append(key)
        ledger['history'].append(dict(phase=phase, role=role, **result))


def main():
    import run_long265 as ctl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    plan, ledger = read(PLAN), read(LEDGER)
    if not args.launch:
        print(json.dumps(ledger, ensure_ascii=False, indent=2))
        return
    if read(ROOT / 'runs/当前状态.json').get('automatic_training_hold'):
        raise RuntimeError('automatic training held for human recording; read current handoff')
    # One OS-held lock across all phases, even though each child has its own lock.
    ctl.acquire_supervisor_lock(ROOT, 'spacing328_duel_outer')
    if reason := ctl.stop_reason(ROOT):
        raise ctl.UserPause(reason)
    if ledger['status'] not in ('prepared', 'completed_cycle', 'completed_time_limit'):
        raise RuntimeError('prior cycle needs reconciliation before new admission')
    ctl.assert_no_local_controller()
    cycle = ledger['cycle'] + 1
    retention = plan.get('raw_log_retention')
    if retention:
        ctl.authenticated_peer()
        from retain_training_logs import maintain
        inventory = ROOT/'runs/storage_retention'/f'cycle{cycle:03d}_{time.time_ns()}.json'
        maintain(ROOT,cycle,inventory,keep_cycles=retention['keep_cycles'],apply=True,
                 include_detailed=retention.get('include_detailed',False))
    directory = ROOT / 'runs/jobs' / f'spacing328_duel_cycle{cycle:03d}'
    if directory.exists():
        raise RuntimeError('cycle already exists')
    directory.mkdir(parents=True)
    ledger.update(cycle=cycle, status='running', pid=os.getpid(), started_at=time.time(),
                  directory=str(directory), current_phase=None, child_pid=None)
    for stale_key in ('finished_at', 'error', 'child_still_alive_requires_paired_stop'):
        ledger.pop(stale_key, None)
    write(LEDGER, ledger)
    def public(**fields):
        fields.setdefault('selfplay_coordinator_pid', os.getpid())
        ctl.old.update_state(selfplay_progress=str(LEDGER),
                             training_curriculum='small_thrust_mirror_selfplay328', **fields)
    public(integration_in_progress=False, coordinator_running=True, selfplay_status='running',
           requires_explicit_user_resume=False, latest_handoff=plan['handoff'])
    deadline = time.time() + plan['admission_seconds']
    child = None
    try:
        phases = phase_sequence(plan)
        for _ in phases:
            phase = ledger['next_phase']
            if reason := ctl.stop_reason(ROOT):
                raise ctl.UserPause(reason)
            if time.time() > deadline - 300:
                ledger['status'] = 'completed_time_limit'
                break
            ctl.assert_no_local_controller()
            previous = read(ROOT / 'runs/当前状态.json').get('run')
            if previous:
                ctl.assert_local_release(Path(previous))
            ctl.authenticated_peer()
            if phase in ('adversary', 'clone'):
                ledger['main_target_bundle'] = export_bundle(
                    ledger['main_checkpoint'], ROOT / 'runs/frozen_opponents' / f'duel328_main_target_c{cycle:03d}',
                    plan['anchor_bundle'])
            prefix, role, command = phase_command(plan, ledger, phase, cycle, deadline-time.time())
            chain = ROOT / 'runs/jobs' / (prefix + '_chain')
            ledger.update(current_phase=phase, current_chain=str(chain / 'progress.json'),
                          updated_at=time.time())
            write(LEDGER, ledger)
            environment = os.environ.copy()
            environment['PVPBOT2_TRAINER_PRIORITY'] = plan.get('trainer_process_priority', 'normal')
            if role == 'adversary':
                environment['PVPBOT_TRAINING_TRACK_STATE'] = plan['adversary_state']
            elif role == 'clone':
                environment['PVPBOT_TRAINING_TRACK_STATE'] = plan['human_clone']['state']
            else:
                environment.pop('PVPBOT_TRAINING_TRACK_STATE', None)
            public(active_training_role=role, selfplay_phase=phase,
                   selfplay_role_state=environment.get('PVPBOT_TRAINING_TRACK_STATE',str(ROOT/'runs/当前状态.json')),
                   long_chain_progress=str(chain/'progress.json'), long_chain_completion=str(chain/'completion.json'),
                   status='duel328_' + phase + '_starting', live_training_running=True,
                   frozen_opponent_bundle=command[command.index('--frozen-opponent-bundle')+1],
                   latest_recoverable_candidate=ledger['main_checkpoint'])
            write(directory / (phase + '_launch.json'), dict(arguments=command, role=role, source=ledger[role+'_checkpoint']))
            with (directory / (phase + '.log')).open('w', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                         stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                ledger['child_pid'] = child.pid
                write(LEDGER, ledger)
                while child.poll() is None:
                    # Child owns stop/release. Parent does not kill or restart an input owner.
                    if ctl.stop_reason(ROOT):
                        (ROOT / 'runs/STOP').touch(exist_ok=True)
                    time.sleep(2)
            if not (chain/'completion.json').is_file():
                raise RuntimeError('child missing completion; inspect before continuing')
            result = read(chain/'completion.json')
            checkpoint = result['latest_recoverable_candidate']
            proof = ctl.verify_checkpoint(Path(checkpoint))
            if result.get('current_run'):
                ctl.assert_local_release(Path(result['current_run']))
                ctl.authenticated_peer(Path(result['current_run']))
            settle_phase(ledger, phase, dict(chain=str(chain/'progress.json'), checkpoint=checkpoint,
                         completed_batches=result['completed_batches'], status=result['status'],
                         policy_version=proof['policy_version']))
            write(LEDGER, ledger)
            main_version = read(Path(ledger['main_checkpoint']) / 'manifest.json')['manifest']['policy_version']
            peer_version = read(Path(ledger['adversary_checkpoint']) / 'manifest.json')['manifest']['policy_version']
            public(main_PPO_updates=ledger['main_PPO_updates'],
                   main_mirror_PPO_updates=ledger['main_PPO_updates'],
                   main_selfplay_PPO_updates=ledger['main_PPO_updates'],
                   candidate_policy_version=main_version,
                   latest_training_policy_version=main_version,
                   latest_recoverable_candidate=ledger['main_checkpoint'],
                   independent_opponent_checkpoint=ledger['adversary_checkpoint'],
                   independent_opponent_candidate_version=peer_version,
                   independent_opponent_PPO_updates=ledger['adversary_PPO_updates'])
            if result['status'] == 'paused':
                raise ctl.UserPause(result.get('reason', 'child_user_stop'))
            if result['status'] != 'completed_all_segments' or result.get('pending_evaluation'):
                raise RuntimeError('phase not fully completed; retain checkpoint and reconcile')
            if phase == 'clone':
                expected = ledger.get('remaining_updates', {}).get(phase, plan['updates'][phase])
                if result['completed_batches'] != expected:
                    raise RuntimeError('incomplete human clone PPO segment')
                ppo_checkpoint = checkpoint
                checkpoint = refresh_clone(plan, ledger, checkpoint, cycle)
                ledger.update(export_clone_deployments(plan, ppo_checkpoint, checkpoint, cycle,
                    previous_variant=ledger.get('clone_bundle_variant'),
                    previous_cycle=ledger.get('clone_bundle_cycle')))
                write(LEDGER, ledger)
                public(human_clone_checkpoint=checkpoint,human_clone_bundle=ledger['clone_bundle'],
                    human_clone_PPO_updates=ledger['clone_PPO_updates'],
                    human_clone_BC_Adam_updates=ledger['clone_BC_Adam_updates'],
                    human_clone_deployment_variant=ledger['clone_bundle_variant'],
                    human_clone_deployment_variants=ledger['clone_deployment_variants'])
            if phase == 'adversary':
                if result['completed_batches'] != ledger.get('remaining_updates', {}).get(phase, plan['updates'][phase]):
                    raise RuntimeError('no complete adversary update')
                ledger['adversary_bundle'] = export_bundle(checkpoint,
                    ROOT / 'runs/frozen_opponents' / f'duel328_adversary_c{cycle:03d}', plan['anchor_bundle'])
                ledger['adversary_deployment_scope'] = 'training_candidate_100ms; not certified stronger; no best-usage promotion'
                public(independent_opponent_bundle=ledger['adversary_bundle'],
                       independent_opponent_checkpoint=checkpoint,
                       independent_opponent_PPO_updates=ledger['adversary_PPO_updates'])
            ledger.get('remaining_updates', {}).pop(phase, None)
            if phase == 'main_anchor':
                ledger.pop('main_anchor_resume_opponent', None)
            ledger['next_phase'] = phases[(phases.index(phase)+1) % len(phases)]
            ledger['child_pid'] = None
            write(LEDGER, ledger)
            if ledger['next_phase'] == phases[0]:
                ledger['status'] = 'completed_cycle'
                break
        else:
            ledger['status'] = 'completed_cycle'
    except ctl.UserPause as exc:
        ledger.update(status='paused', error=str(exc))
        public(requires_explicit_user_resume=True)
    except Exception as exc:
        ledger.update(status='needs_review', error=f'{type(exc).__name__}: {exc}')
        if child is not None and child.poll() is None:
            # A parent bookkeeping failure must not leave an unmonitored battle.
            (ROOT / 'runs/STOP').touch(exist_ok=True)
            try:
                child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                ledger['child_still_alive_requires_paired_stop'] = child.pid
    finally:
        ledger.update(finished_at=time.time(), pid=None)
        write(LEDGER, ledger)
        write(directory/'completion.json', ledger)
        child_alive=child is not None and child.poll() is None
        public(selfplay_status=ledger['status'], status='duel328_'+ledger['status'],
               coordinator_running=child_alive, live_training_running=child_alive, live_evaluation_running=False,
               selfplay_coordinator_pid=None, active_training_role=None,
               latest_recoverable_candidate=ledger['main_checkpoint'],
               source_checkpoint=ledger['main_checkpoint'],
               independent_opponent_checkpoint=ledger['adversary_checkpoint'],
               independent_opponent_PPO_updates=ledger['adversary_PPO_updates'],
               human_clone_checkpoint=ledger.get('clone_checkpoint'),
               human_clone_PPO_updates=ledger.get('clone_PPO_updates',0),
               human_clone_BC_Adam_updates=ledger.get('clone_BC_Adam_updates',0),
               next_live_job='review_then_run_duel_selfplay_launch' if ledger['status'].startswith('completed') else 'inspect_duel328_before_resume')


if __name__ == '__main__':
    main()
