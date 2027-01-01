"""One frozen mirror batch. The worker never trains, and only returns closed bouts."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import threading
import time

import numpy as np

from .trajectory import SampledAction

SCHEMA = "mirror_paired_ppo_v1"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def packet_name(receipt):
    return 'paired_' + hashlib.sha256(receipt.encode()).hexdigest()[:24] + '.npz'


def current_collector(worker):
    resources = worker.frozen_model_resources
    actor = getattr(resources, "current", None)
    return getattr(getattr(actor, "adapter", None), "paired", None)


class PeerBout:
    """Observations are the exact inputs to the local actor, never reversed host features."""
    def __init__(self, adapter):
        self.adapter = adapter
        b = adapter.backend
        self.source = adapter.actor.manifest
        cfg = self.source['paired_reward']
        b.game_semantics = dict(enabled=cfg['verified_mod_terminal_settlement'], mechanism_id=cfg['mechanism_id'])
        b._new_ledger()
        b.ledger.output = None
        if (digest(asdict(b.ledger.reward_config)) != digest(cfg)
                or b.frame_wait_cost_per_second or b.rolling_roll_request_cost):
            raise ValueError("paired reward configuration differs from exported checkpoint")
        self.pending = None
        self.finished = False
        self.error = None
        self.rows = []
        self.damage = [0, 0]  # taken, dealt

    def capture(self, row, obs, sample):
        if self.finished or self.error:
            return
        try:
            b = self.adapter.backend
            if self.pending is not None:
                raise ValueError('duplicate peer sample')
            if not self.rows:
                frame = b._combat_frame(row)
                b.ledger.begin_episode(frame, policy_version=b.policy_version)
                self.initial = [s['hp'] for s in row['slots']]
                self.maxima = [s['max_hp'] for s in row['slots']]
            from .combat_preference_context import from_row
            self.pending = (row['sequence'], obs.copy(), sample, from_row(row, b.ledger.current))
        except Exception as exc:
            self.error = 'capture: ' + repr(exc)

    def advance(self, row):
        if self.finished or self.error or self.pending is None:
            return
        try:
            from .combat_preference_context import from_row
            b = self.adapter.backend
            index, obs, sample, before = self.pending
            if row['sequence'] != index + 1:
                raise ValueError('missing peer transition')
            after = b._combat_frame(row)
            before_at = b.ledger.current.sampled_at
            ctx = dict(before=before, after=from_row(row, after), frames=b.frames,
                       confirmed_lights=tuple(b._combat_pref_confirmations))
            ctx.update(b.full_tactic_manager.preference_context())
            edge = b.ledger.record(sample, after, combat_preference_context=ctx)
            b._combat_pref_confirmations.clear()
            b.full_tactic_manager.clear_preference_confirmations()
            if not edge.trainable or edge.terminated or edge.truncated:
                raise ValueError(edge.interruption_reason or 'unexpected independent boundary')
            for event in edge.hp_events:
                if event.scope == 'combat' and event.kind == 'damage':
                    self.damage[int(event.actor == 'enemy')] += event.amount
            self.rows.append((index, obs, sample.sampled_action, sample.actual_mask,
                              sample.log_probability, edge.reward, sample.value_estimate))
            self.pending = None
        except Exception as exc:
            self.error = 'transition: ' + repr(exc)
            if str(exc) in ('action_outside_observed_interval', 'observation_gap'):
                self.invalid_timing = dict(reason=str(exc),sequence=int(row['sequence']),
                    input_to_sample_ms=round((sample.sampled_at-before_at)*1000,3),
                    interval_ms=round((row['read_ended']-before_at)*1000,3))

    def quiet(self, row, worker):
        # The actual worker disabled the actor. No invented physical requests.
        if self.finished or self.error or self.pending is not None or not self.rows:
            return
        try:
            disabled = self.adapter.control_unavailable_seq == row['sequence']
            if not (disabled or (worker.phase=='death_draining' and not row['input']['enabled'])
                    or worker.maintenance_active or worker.lock_recovery):
                raise ValueError(f"unexplained missing action at {row['sequence']} phase {worker.phase}")
            b = self.adapter.backend
            b._tail_active = worker.phase in ('death_draining', 'draining')
            b._learner_recovery = {} if worker.maintenance_active or worker.lock_recovery else None
            if b.local.row is not row:
                b.local.row = row
                b.current = b._frame(row)
            dims = tuple(map(int, b.action_space.nvec))
            mask = np.zeros(sum(dims), bool)
            mask[np.cumsum((0, *dims[:-1]))] = True
            sample = SampledAction(b.current.sample_id + ':quiet', b.current.sample_id,
                                   row['read_ended'], (0, 0, 0), 0., mask, b.policy_version,
                                   action_dimensions=dims)
            self.capture(row, b.current.observation, sample)
        except Exception as exc:
            self.error = 'disabled input: ' + repr(exc)

    def close(self, worker):
        # The host owns terminal adjudication. No local early win, no synthetic drain proof.
        if self.finished:
            return
        self.finished = True
        b = self.adapter.backend
        receipt = worker.final_receipt_id
        if not self.error and (not self.rows or b.ledger._pending_terminal_hp
                or b.ledger.current.sample_id != b._combat_frame(worker.latest).sample_id):
            self.error = 'unsettled peer HP or receipt observation'
        meta = dict(schema=SCHEMA, receipt=receipt, run=worker.run_id, round=worker.round_id,
                    episode=self.adapter.round_id, source=self.source['source'],
                    error=self.error, terminal=worker.terminal['kind'],
                    initial=getattr(self,'initial',None), maxima=getattr(self,'maxima',None),
                    dead=list(b.ledger.dead_latched), damage=self.damage,
                    reward=digest(asdict(b.ledger.reward_config)), count=len(self.rows))
        if hasattr(self,'invalid_timing'):
            meta['invalid_timing']=self.invalid_timing
        dest = Path(b.root) / 'runs' / worker.run_id / 'partner' / packet_name(receipt)
        rows = self.rows
        def write():
            arrays = {}
            if rows and not meta['error']:
                seq, obs, actions, masks, logp, rewards, values = zip(*rows)
                arrays = dict(seq=np.asarray(seq), obs=np.asarray(obs, np.float32),
                              actions=np.asarray(actions, np.int64), masks=np.asarray(masks, bool),
                              logp=np.asarray(logp, np.float32), rewards=np.asarray(rewards, np.float32),
                              values=np.asarray(values, np.float32))
            tmp = dest.with_suffix('.part')
            with tmp.open('wb') as f:
                np.savez_compressed(f, meta=json.dumps(meta), **arrays)
            tmp.replace(dest)
        threading.Thread(target=write, name='closed_peer_bout', daemon=True).start()


def receive(b, transition, receipt):
    """At a paired quiet boundary only. The transfer is never on the decision path."""
    from pvpbot.remote.client import rpc, RemoteError
    import base64, io
    name = packet_name(receipt)
    peer = b.partner
    until = time.monotonic() + 10
    while True:
        peer.check()
        try:
            result = rpc(peer.host, peer.config, 'read_file', {'path':peer.folder+'/'+name}, timeout_s=8)
            break
        except RemoteError as ex:
            if time.monotonic() >= until or name not in str(ex):
                raise
            time.sleep(.12)
    data = base64.b64decode(result['content_b64'], validate=True)
    if hashlib.sha256(data).hexdigest() != result['sha256']:
        raise ValueError('peer packet corrupt')
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta']))
        if (meta['schema'] != SCHEMA or meta['run'] != b.run_id or meta['receipt'] != receipt
                or meta['round'] != peer.round or meta['episode'] != f'{b.run_id}:opponent:{peer.round}'
                or meta['source'] != b.paired_manifest['source']
                or meta['reward'] != digest(asdict(b.ledger.reward_config))):
            raise ValueError('peer packet identity, version, or reward mismatch')
        # Reject the whole late perspective. No time clipping, invented no-op or
        # splice across the gap. The independent host has its own verified receipt.
        if (meta['terminal']!=transition.boundary_kind or not transition.terminated
                or transition.truncated or meta['maxima']!=b.paired_manifest['paired_max_hp']):
            raise ValueError('invalid peer boundary or health configuration')
        def reject(reason):
            meta.update(rejected=True, reject_reason=reason, discarded_prefix=meta['count'], count=0,
                        sha256=result['sha256'],host_episode=b.episode_stats['episode_id'])
            b.paired_bouts.append((meta,None))
            return meta
        if meta['error']:
            return reject(meta['error'])
        if meta['terminal']!='death':
            return reject('no matched death receipt')
        arr = {k:archive[k] for k in archive.files if k != 'meta'}
    stats = b.episode_stats
    mismatch = (meta['dead'] != list(reversed(transition.dead_latched))
                or meta['initial'] != stats['initial_hp'][::-1]
                or meta['damage'] != [stats['damage_dealt'], stats['damage_taken']])
    if mismatch:
        return reject('peer settlement mismatch')
    cfg = b.ledger.reward_config
    bonus = {'loss':cfg.win_bonus, 'win':cfg.loss_bonus,
             'simultaneous_death':cfg.simultaneous_death_bonus}[transition.outcome]
    arr['rewards'][-1] += bonus
    meta.update(terminal_bonus=bonus, sha256=result['sha256'], host_episode=stats['episode_id'])
    b.paired_bouts.append((meta, arr))
    return meta


def expand_bouts(bouts, policy, device, version):
    """Verify peer probabilities and values under the unchanged policy before GAE."""
    import torch
    result, seen = [], set()
    for meta, arr in bouts:
        n = meta['count']
        if arr is None and meta.get('rejected') and meta.get('reject_reason') and not n:
            if meta['receipt'] in seen or meta['source']['policy_version']!=version:
                raise ValueError('invalid rejected receipt')
            seen.add(meta['receipt'])
            continue
        if (meta['receipt'] in seen or n < 2 or meta['source']['policy_version'] != version
                or not (np.diff(arr['seq']) == 1).all() or any(len(v) != n for v in arr.values())
                or any(not np.isfinite(v).all() for k,v in arr.items() if k != 'values')):
            raise ValueError('invalid peer rollout continuity or version')
        seen.add(meta['receipt'])
        values = arr['values']
        quiet = np.isnan(values)
        if (np.any(arr['actions'][quiet]) or np.any(arr['masks'][quiet].sum(axis=1) != 3)
                or not (~quiet).any()):
            raise ValueError('peer quiet control is not a unique no-op')
        worst = 0.
        with torch.no_grad():
            for lo in range(0,n,128):
                sl = slice(lo,lo+128)
                obs = torch.as_tensor(arr['obs'][sl], device=device)
                acts = torch.as_tensor(arr['actions'][sl], device=device)
                val, lp, _ = policy.evaluate_actions(obs, acts, action_masks=arr['masks'][sl])
                lp = lp.cpu().numpy().reshape(-1)
                val = val.cpu().numpy().reshape(-1)
                worst = max(worst, float(np.abs(arr['logp'][sl] - lp).max()))
                live = ~quiet[sl]
                if (not np.isfinite(lp).all() or not np.isfinite(val).all() or worst > 1e-4
                        or not np.allclose(val[live], values[sl][live], rtol=1e-4, atol=1e-4)):
                    raise ValueError(f'peer old policy differs, max logp error {worst}')
                values[sl] = np.where(live, values[sl], val)
        meta.update(forced_none=int(quiet.sum()), max_logp_error=worst,
                    rows_with_choices=int(np.count_nonzero(arr['masks'].sum(axis=1)>3)),
                    reward_sum=float(arr['rewards'].sum()))
        for i in range(n):
            r = i+1
            result.append(dict(obs=arr['obs'][i:r], action=arr['actions'][i:r],
                reward=arr['rewards'][i:r], raw_reward=arr['rewards'][i:r],
                episode_start=np.asarray([i==0]), value=values[i:r],
                log_prob=arr['logp'][i:r], mask=arr['masks'][i:r]))
    if not result:
        raise ValueError('no complete peer bouts for joint optimization')
    return result


class OptimizerCoverage:
    """Count actual Adam minibatches, excluding a final KL-rejected minibatch."""
    def __init__(self, buffer, host):
        self.host = host
        self.counts = np.zeros(buffer.buffer_size, np.int32)
        self.pending = None
        self.original = buffer._get_samples
        buffer._get_samples = self.sample

    def sample(self, indices, *args, **kwargs):
        self.pending = np.asarray(indices).copy()
        return self.original(indices, *args, **kwargs)

    def stepped(self):
        if self.pending is None:
            raise RuntimeError('missing native minibatch indices')
        np.add.at(self.counts, self.pending, 1)
        self.pending = None

    def report(self):
        return {role:dict(unique=int(np.count_nonzero(a)), presentations=int(a.sum()))
                for role,a in [('host',self.counts[:self.host]), ('peer',self.counts[self.host:])]}
