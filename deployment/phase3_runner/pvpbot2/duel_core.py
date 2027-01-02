"""One locally armed frozen learner. No trainer, peer control or restart actions."""
from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from .duel_local import LocalGame
from .duel_target import DuelTargetError
from .live_io import LiveSampler


class _BorrowedReader:
    """DuelTarget already owns and has configured the reader for all possible slots."""
    def configure_policy_signal_slots(self, *args): pass
    def configure_action_modifier_signal_slots(self, *args): pass
    def configure_roll_iframe_signal_slots(self, *args): pass
    def close(self): pass


class DuelSampler(LiveSampler):
    reader_factory = _BorrowedReader

    def __init__(self, local, target, *, live):
        self.local, self.target, self.live = local, target, live
        self.initial_slot = target.source_slot
        self.failure = None
        super().__init__(local.output, period_s=local.control_period_s, max_gap_s=1.5*local.control_period_s,
                         input_snapshot=local._input_snapshot, hp_micro=live, hp_micro_source='process',
                         execution_pending=local._guard_execution_pending,
                         execution_observer=local._observe_guard_execution,
                         execution_failure=local._guard_execution_failed)
        self.human_handoff = self.track_human_dispatch = True
        self.mode = 'death_draining'
        if live and self.initial_slot != 1:
            self.hp_micro._popen_factory = self._worker

    def _worker(self, command, **kwargs):
        return subprocess.Popen([*command, '--source-slot', str(self.initial_slot)], **kwargs)

    def primary_reader(self, reader, started):
        return self._checked(started)

    def _read_slots(self, reader):
        return self._checked(None)

    def _checked(self, started):
        try:
            self.local.guard.check()
            if started is None:
                result = self.target.read_execution()
            elif self.live:
                result = self.target.read_primary(started)
            else:
                result = (self.target.read(), None)
            if self.target.source_slot != self.initial_slot:
                raise DuelTargetError('duel_pair_changed_during_read')
            return result
        except BaseException as exc:
            self.failure = exc
            raise


def observed_finish(primary, samples, stopped_at):
    """Use only paired, same-identity zero-HP evidence around the final live read."""
    if primary is None:
        return None
    start = primary['read_ended']
    last = primary['slots']
    if len(last) != 2 or stopped_at < start or stopped_at-start > .15:
        return None
    hp = None
    previous = None
    for row in samples:
        if row['at'] < start - .020 or row['at'] > min(stopped_at+.020, start+.15):
            continue
        slots = row['slots']
        if (len(slots) != 2 or previous is not None and
                (row['sequence'] != previous['sequence']+1 or not 0 < row['at']-previous['at'] <= .020)):
            return None
        pair = []
        for index, (current, original) in enumerate(zip(slots, last)):
            if (not current['valid'] or current['slot'] != index
                    or current['identity'] != original['local_id'] or not original['local_id']
                    or current['max_hp'] != original['max_hp']
                    or type(current['hp']) is not int or not 0 <= current['hp'] <= original['max_hp']):
                return None
            pair.append(current['hp'])
        # A private room can refill the defeated character before the next
        # decision. A later heal cannot erase a zero already read from this pair.
        if any(n > earlier for n, earlier in zip(pair, hp if hp is not None else [s['hp'] for s in last])):
            return hp
        if 0 in pair and row['at'] >= start:
            if previous is None and row['at']-start > .020:
                return None
            hp = pair
        previous = row
    return hp


class FrozenDuel:
    """Use the frozen learner's own submission, ledger and next-frame boundary."""
    def __init__(self, actor, runtime, guard, target, stats, live, base):
        self.actor, self.b, self.stats = actor, actor.backend, stats
        self.guard, self.target, self.runtime = guard, target, runtime
        self.folder = tempfile.TemporaryDirectory(prefix='duel-', dir=base)
        self.output = Path(self.folder.name)
        self.local = None
        self.journals = False
        self.saved = {}
        self.live = live
        self.stop_event = self.final_hp = None

    def _halt(self, reason):
        self.runtime.request_stop(reason)

    def _end(self, reason):
        from .duel_assist import Stopped
        raise Stopped('duel_actor_invalid_or_dead' if reason == 'local_original_death' else reason)

    def _locked(self, row):
        from .full_pvp_env import own_lock_reason
        if own_lock_reason(row['slots']) is not None:
            raise DuelTargetError('duel_not_locked')

    def setup(self):
        from .trajectory import HUMAN_DROP_PERIOD
        from .boundary_ppo import DeferredBoundaryVecEnv
        b = self.b
        self.saved = {key: (key in vars(b), vars(b).get(key)) for key in (
            'emit', 'output', 'local', 'partner', 'ledger', 'stop', '_observe_learner_lock',
            '_begin_drain', 'events', '_event_writer', '_event_enqueue_at', '_event_enqueue_sequence',
            '_journal_cleanup_errors', 'frozen_human_handoff', 'allow_short_miss_pair',
            'frozen_human_pair_v2', 'opponent_style', 'training_opponent_index')}
        b.output = self.output
        b.events, b._journal_cleanup_errors = [], []
        b._event_enqueue_at, b._event_enqueue_sequence = -float('inf'), 0
        b._event_writer = None
        vars(b).pop('emit', None)
        b.opponent_style = 'human335_v1'
        b.training_opponent_index = None
        b.frozen_human_handoff = True
        b.frozen_human_pair_v2 = b.allow_short_miss_pair = abs(self.actor.period_s-HUMAN_DROP_PERIOD) < 1e-8
        b._new_ledger()
        self.env = DeferredBoundaryVecEnv(b, clock=time.perf_counter, max_observation_age_s=.075,
                                           max_step_gap_s=max(.05, 2*self.actor.period_s))
        path = self.output/'learner'
        path.mkdir()
        self.local = b.local = LocalGame(path, self.runtime, self.guard, self.actor.period_s)
        b.partner = SimpleNamespace(check=self.guard.check)
        b._observe_learner_lock, b._begin_drain, b.stop = self._locked, self._end, self._halt
        sampler = self.local.sampler = DuelSampler(self.local, self.target, live=self.live)
        self.stop_event = sampler.stop_event
        self.local.start_input_event_journal()
        b.start_live_journals()
        self.journals = True
        self.stats['engine'] = 'frozen_learner'
        if sampler.hp_micro:
            sampler.hp_micro.start()
        self.guard.check()
        self.target.verify()

    def close(self):
        try:
            if self.local:
                self.local.stopped.set()
                try:
                    if hasattr(self.local, 'sampler'):
                        sampler = self.local.sampler
                        stopped_at = time.perf_counter()
                        sampler.close()
                        if sampler.hp_micro and self.stats.get('stopped') in (
                                'duel_actor_invalid_or_dead', 'duel_not_locked', 'duel_lock_unknown_or_changed'):
                            self.final_hp = observed_finish(
                                sampler.latest, sampler.hp_micro.history.rows, stopped_at)
                        self.stats['execution_probes'] = dict(
                            reads=sampler.execution_rows, deadline_skips=sampler.execution_deadline_skips,
                            overruns=sampler.execution_deadline_overruns, initial_read_count=min(2, sampler.rows))
                finally:
                    self.local.events.close()
        finally:
            try:
                if self.journals:
                    result = self.b._close_live_journals()
                    if result['errors']:
                        self.stats['journal_error'] = True
            finally:
                for key, (exists, value) in self.saved.items():
                    if exists:
                        setattr(self.b, key, value)
                    else:
                        vars(self.b).pop(key, None)
                self.folder.cleanup()

    def _start(self):
        import threading
        b, sampler = self.b, self.local.sampler
        self.runtime.pause_policy('initial_observation')
        sampler.thread = threading.Thread(target=sampler._run, name='fixed_game_sampler', daemon=True)
        sampler.thread.start()
        row = b._tick(strict=True)
        b.observer.reset('fresh_D_round')
        b.first_at = row['read_ended']
        b.deadline = b.first_at + b.max_round_seconds
        b.ledger.begin_episode(b._combat_frame(row), policy_version=b.policy_version)
        b._observe_coverage(row)
        b.current = self.env.latest_frame = b._frame(row)
        self.env.waiting_for_begin = False
        return b.current.observation[None, :]

    def _sample(self, observation):
        from .boundary_ppo import prepare_forced_none_sampling, verify_forced_none_sampling
        import torch
        env, b = self.env, self.b
        masks = env.action_masks()
        forced = prepare_forced_none_sampling(b, masks[0], decision_committed_at=env.clock())
        with torch.inference_mode():
            acts, values, logs = self.actor.policy(torch.as_tensor(observation, device='cpu'),
                                                   deterministic=False, action_masks=masks)
            action = acts.cpu().numpy()[0]
            logp = float(logs[0].item())
        value, mask = float(values[0].item()), masks[0].copy()
        completed = env.clock()
        verify_forced_none_sampling(b, forced, action=action, log_probability=logp,
                                    mask=mask, inference_completed_at=completed)
        b.record_policy_sample(action=action, log_probability=logp, value_estimate=value,
                               mask=mask, policy_version=b.policy_version,
                               sampled_at=forced['decision_committed_at'] if forced is not None else env.clock())
        if forced is not None:
            b.emit_forced_none_sampling(forced, inference_completed_at=completed)
        return action

    def _project(self, row, decision, recorder, timing, elapsed, sampled):
        from .duel_assist import collect
        stats = self.stats
        events, self.local.pending_audit = self.local.pending_audit, []
        if self.local.row is row:
            events.extend(self.runtime.drain_audit())
        if row['input']['enabled']:
            seq = stats['frames']
            stats['frames'] += 1
            slots = row['slots']
            hp = [s['hp'] for s in slots]
            stats.setdefault('initial_hp', hp)
            stats.update(last_hp=hp, slot=slots[1].get('source_slot', self.local.sampler.initial_slot))
            interval = row['interval_s']
            stats['max_interval_ms'] = max(stats.get('max_interval_ms', 0), round(1000*(interval or 0), 3))
            submitted = next((e['monotonic'] for e in events if e['event']=='action_sampled'
                              and e['request']['request_id']==decision.action_id), None)
            if submitted is not None:
                stats['submissions'] += 1
            missed = getattr(self.b, '_frozen_human_miss', None) is not None
            if missed:
                stats['late_cancelled'] = stats.get('late_cancelled', 0) + 1
            jitter = bool(row.get('frozen_human_jitter'))
            if jitter:
                stats['history_restarts'] = stats.get('history_restarts', 0) + 1
            timing.measure(elapsed, (submitted or sampled)-row['monotonic'], interval, missed=missed)
            if recorder:
                event = SimpleNamespace(decision_id=decision.action_id, sampled_action=decision.sampled_action,
                                        actual_mask=decision.actual_mask, log_probability=decision.log_probability,
                                        sampled_at=decision.sampled_at)
                recorder.frame(dict(row, sequence=seq), event, submitted, stats['slot'], jitter)
        collect(self.runtime, stats, recorder, items=events)

    def run(self, check, report, timing, recorder):
        from .duel_assist import Stopped
        from .boundary_ppo import ExternalInterruption
        try:
            observation = self._start()
            while True:
                self.guard.check()
                if check and check():
                    raise Stopped('实测结束')
                row = self.local.row
                seq = row['sequence']
                if (seq < 2) != (not row['input']['enabled']) or (seq < 2 and row['input']['held']):
                    raise Stopped('执行观察已过期，已停止')
                if seq == 1:
                    self.target.verify()
                    self.guard.check()
                    self.runtime.resume_policy(verified_arm=True)
                    self.local.sampler.mode = 'combat'
                started = time.perf_counter()
                action = self._sample(observation)
                decision = self.b.sample
                sampled = time.perf_counter()
                try:
                    self.env.step_async(action[None, :])
                    observation, _, done, _ = self.env.step_wait()
                finally:
                    self._project(row, decision, recorder, timing, sampled-started, sampled)
                if done[0]:
                    raise Stopped('实测结束')
                if seq >= 2 and (seq-2) % 10 == 0:
                    a, b = self.stats['last_hp']
                    report("active", f"正在接管　我方 {a} HP　对方 {b} HP\n按 F10 立即交还控制。")
        except BaseException as exc:
            if self.local.sampler.failure:
                raise self.local.sampler.failure from exc
            if isinstance(exc, ExternalInterruption):
                self.stats['interruption'] = str(exc)[:150]
                raise Stopped('观察时间不连续') from exc
            raise
