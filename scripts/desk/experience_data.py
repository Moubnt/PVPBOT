"""Offline, local-view exchange outcomes. Never a PPO rollout or a cloning loss.

Only terminal receipts from training combat are admitted. Targets use the
observer's own monotonic clock, not the other computer's future observations.
"""
from __future__ import annotations

import argparse
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / 'runs/analysis/mirror_ab_1218'
PRACTICE = ('practice_20ea8f028f21_r001', 'practice_1d460ecd5768_r001')
WINDOWS = (.5, 1., 2.)
DIMS = (9, 3, 16)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def lines(path):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def targets(rows, expected, *, windows=WINDOWS):
    """Generate dealt/taken normalized damage for every local tick.

    A short last window is usable only with matching total damage and death
    witnessed by the actor. Mod refills never count as negative damage.
    """
    times=np.asarray([r['read_ended'] for r in rows],np.float64)
    seq=np.asarray([r['sequence'] for r in rows],np.int64)
    require(len(rows)>1 and (np.diff(times)>0).all() and (np.diff(seq)>0).all(),
            'non-monotone local clock or sequence')
    hp=[s['max_hp'] for s in rows[0]['slots']]
    ids=[s['local_id'] for s in rows[0]['slots']]
    require(len(hp)==2 and min(hp)>0 and len(set(ids))==2,'invalid health limits or identity')
    events=[]
    gaps=np.zeros(len(rows),np.int64)
    gaps[1:]=(np.diff(seq)!=1)|(np.diff(times)>.05)
    dead=None
    seen=set()
    for i,r in enumerate(rows):
        if [s['max_hp'] for s in r['slots']]!=hp or [s['local_id'] for s in r['slots']]!=ids:
            raise ValueError('identity or maximum changed during local exchange')
        m=r.get('hp_micro') or {}
        if r.get('external_gap') or not all(s.get('valid') for s in r['slots']) or not m.get('complete'):
            gaps[i]=1
        if i:
            for e in m.get('events',[]):
                if e.get('kind')!='damage':
                    continue
                actor={'self':0,'enemy':1}.get(e.get('actor'))
                key=(m.get('stream_id'),e['event_seq'])
                if (actor is None or not e['reliable_interval'] or key in seen or
                        e['identity']!=ids[actor] or e['max_hp']!=hp[actor] or
                        not times[i-1]<e['at']<=times[i] or not 0<=e['new']<e['old']<=hp[actor]):
                    gaps[i]=1
                    continue
                seen.add(key)
                events.append((e['at'],actor,e['old']-e['new']))
        if any(s['hp']<=0 or s.get('animation_internal_id') in (60502,10060502)
               for s in r['slots']):
            dead=i
            break
    end=dead if dead is not None else len(rows)-1
    events.sort()
    stamps=np.asarray([e[0] for e in events])
    acc=np.zeros((len(events)+1,2),np.float64)
    for j,(_,actor,value) in enumerate(events,1):
        acc[j,1-actor]=value
    acc=np.cumsum(acc,axis=0)
    settled=dead is not None and np.array_equal(acc[-1],expected)
    totals=acc[-1].astype(int).tolist()
    acc/=hp[::-1]
    horizons=times[:,None]+np.asarray(windows)
    stop=np.minimum(horizons,times[end])
    boundary=np.searchsorted(times,stop,side='left')
    missing=np.cumsum(gaps)
    valid=((horizons<=times[end])|settled)&(missing[boundary]==missing[:,None])
    valid&=(np.arange(len(rows))<end)[:,None] & (gaps[:,None]==0)
    gain=acc[np.searchsorted(stamps,stop,side='right')]-acc[np.searchsorted(stamps,times,side='right')][:,None]
    gain[~valid]=0
    return gain.astype('f'),valid,dict(totals=totals,expected=expected,terminal_verified=bool(settled),
                                      gaps=int(gaps[:end+1].sum()),hp=hp)


def check_arrays(obs,actions,masks):
    n=len(obs)
    require(obs.shape==(n,8822) and actions.shape==(n,3) and masks.shape==(n,28),
            'unexpected feature or action contract')
    require(np.isfinite(obs).all() and masks.dtype==bool and actions.dtype.kind in 'iu','bad label dtype')
    for k,(start,size) in enumerate(zip((0,9,12),DIMS)):
        a=actions[:,k]
        require(((a>=0)&(a<size)).all() and masks[np.arange(n),start+a].all(),
                'action outside sampled support')


class Experience:
    def __init__(self):
        self.groups=[]
        self.audit=[]
        self.games={}

    def add(self, ep, rows, *, seq, obs, actions, masks, request, origin, side, human, validation):
        ident=ep['episode_id']
        require(ep['terminal'] and not ep['truncated'] and ep['boundary_kind']=='death' and
                ep['final_receipt_id'].startswith(ident+':'),'no closed death receipt')
        check_arrays(obs,actions,masks)
        require(len(seq)==len(obs)==len(request)==len(origin) and len(set(request))==len(seq)
                and all(request) and all(origin) and np.all(np.diff(seq)>0),
                'missing, repeated or unsorted request provenance')
        game=self.games.setdefault(ident,len(self.games))
        require(all(g['game_id']!=game or (g['side']!=side and g['validation']==validation)
                    for g in self.audit),'duplicate view or whole-game split violation')
        expected=[ep['damage_dealt'],ep['damage_taken']][::1-2*side]
        g,v,stats=targets(rows,expected)
        by_seq={x['sequence']:i for i,x in enumerate(rows)}
        loc=np.array([by_seq[int(s)] for s in seq])
        require(len(np.unique(loc))==len(seq),'duplicate sample sequence')
        use=(masks.sum(axis=1)>3)&v[loc].any(axis=1)
        n=int(use.sum())
        require(n>0,'no usable choices')
        self.groups.append(dict(obs=obs[use],actions=actions[use],masks=masks[use],damage=g[loc[use]],
            valid=v[loc[use]],hp=np.tile(np.asarray(stats['hp'],np.int32),(n,1)),game_id=np.full(n,game,np.int64),
            side=np.full(n,side,np.int8),human=np.full(n,human,bool),validation=np.full(n,validation,bool),
            sequence=seq[use],request_id=np.asarray(request)[use],origin=np.asarray(origin)[use]))
        self.audit.append(dict(game_id=game,episode=ident,side=side,validation=validation,human=human,
                               choices=n,source_rows=len(seq),**stats))

    def save(self,output):
        data={k:np.concatenate([g[k] for g in self.groups]) for k in self.groups[0]}
        output.parent.mkdir(parents=True,exist_ok=True)
        tmp=output.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(f,**data)
        tmp.replace(output)
        report=dict(schema='pvpbot2_exchange_risk_v1',rows=len(data['obs']),games=len(self.games),
                    validation_games=len(np.unique(data['game_id'][data['validation']])),
                    windows_seconds=WINDOWS,damage_columns=['dealt_fraction','taken_fraction'],
                    hp_columns=['own_maximum','enemy_maximum'],actor_targets=False,ppo_replay=False,
                    samples_by_game=self.audit,sha256=sha(output))
        output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(output.name,report['rows'],report['games'],report['sha256'],flush=True)


def human_data(out,run,folder):
    raw=run/'human_partner'
    summary=read(run/'run_summary.json')
    receipt=read(raw/'collection.json')
    episodes=list(lines(run/'episodes.jsonl'))
    require(receipt['run_id']==summary['run_id'] and receipt['raw_data_verified']
            and summary['status']=='stopped_after_bounded_run' and not summary['evaluations'],
            'not a completed training capture')
    grouped=defaultdict(list)
    for row in lines(raw/'samples.jsonl'):
        inp=row['input']
        if inp.get('control_owner')=='human' and inp.get('human_capture_phase')=='human_combat':
            grouped[inp['human_round']].append(row)
    require(set(grouped)==set(range(1,len(episodes)+1)),'mismatched human rounds')
    source={str(raw/file):sha(raw/file) for file in ('samples.jsonl','human_inputs.jsonl')}
    for split in ('train','validation'):
        p=folder/split
        m=read(p/'manifest.json')
        require(m['trusted_labels'] and m['no_future_features'] and sha(p/'dataset.npz')==m['dataset_sha256']
                and all(m['source_evidence'][k]==digest for k,digest in source.items()),'invalid human sources')
        labels=read(p/'source_rows.json')
        with np.load(p/'dataset.npz',allow_pickle=False) as saved:
            obs,actions,masks=(saved[key] for key in ('obs','actions','masks'))
        require(np.array_equal(actions,[x['action'] for x in labels]),'mismatched human requests')
        for num in sorted({r['round'] for r in labels}):
            selected=[i for i,x in enumerate(labels) if x['round']==num]
            rows=grouped[num]
            by_seq={r['sequence']:r for r in rows}
            req=[];origin=[];seq=[]
            for i in selected:
                label=labels[i]
                s=label['sequence']; seq.append(s)
                require(label['source_observation_end']==by_seq[s]['read_ended'],'human source clock mismatch')
                proof=label.get('proof')
                if label['action'][2]:
                    event=proof['event']
                    require(not event.get('injected') and event['phase']=='human_combat' and event['round']==num
                            and 0<=event['at']-by_seq[s]['read_ended']<=.05,'unverified physical input')
                    req.append(f"{summary['run_id']}:human:{num}:{s}:{event['os_ms']}")
                    origin.append('physical_edge')
                else:
                    req.append(f"{summary['run_id']}:human:{num}:{s}")
                    origin.append('observed_movement_or_wait')
            out.add(episodes[num-1],rows,seq=np.array(seq),obs=obs[selected],actions=actions[selected],
                    masks=masks[selected],request=req,origin=origin,side=1,human=True,
                    validation=split=='validation')


def mechanical(out,base):
    spec=read(base/'host.json')
    run=Path(spec['run'])
    episodes=[x for x in lines(run/'episodes.jsonl') if x.get('peer_rollout')]
    require(episodes and read(run/'run_summary.json')['run_id']==spec['id'],'no matching training episodes')
    partner=base/'partner'
    peer_labels={x['observation_sequence']:x for x in lines(partner/'opponent_private.jsonl')
        if x.get('event')=='frozen_model_decision' and x.get('decision_origin')=='frozen_policy'
        and not x.get('cancelled') and x['run_id']==spec['id']}
    peer_rows={r['sequence']:r for r in lines(partner/'samples.jsonl')}
    host_rows={r['sequence']:r for r in lines(run/'learner/samples.jsonl')}
    ids={x['episode_id'] for x in episodes}
    ledger=defaultdict(list)
    for line in lines(run/'transitions.jsonl'):
        if line['event']=='transition' and line['before']['episode_id'] in ids:
            ledger[line['before']['episode_id']].append(line)
    # Closed time series are inputs for auxiliary outcome verification only.
    # Never recover PPO rewards, values or advantages from the diagnostic prefix.
    paths=list((run/'interruptions').glob('*/trusted_prefix.npz'))
    require(len(paths)==1,'ambiguous host observation archive')
    with np.load(paths[0],allow_pickle=False) as z:
        host_obs=z['obs'][:,0]
        host_action=z['action'][:,0]
        host_mask=z['mask'][:,0]
        starts=np.flatnonzero(z['episode_start'])
    archive=read(paths[0].parent/'interruption.json')
    require(len(host_obs)==archive['trusted_transitions']==len(archive['transitions']),
            'interruption ledger length mismatch')
    for i,ep in enumerate(episodes):
        meta=ep['peer_rollout'];ident=ep['episode_id']
        validation=i==len(episodes)-1
        require(ident.startswith(spec['id']+':') and meta['host_episode']==ident and
                meta['receipt']==ep['final_receipt_id'] and not meta['error'],'incorrect packet identity')
        packet=partner/('paired_'+hashlib.sha256(meta['receipt'].encode()).hexdigest()[:24]+'.npz')
        require(sha(packet)==meta['sha256'],'peer packet hash mismatch')
        with np.load(packet,allow_pickle=False) as z:
            seq,obs,acts,masks=(z[k] for k in ('seq','obs','actions','masks'))
            proof=json.loads(str(z['meta']))
        require(proof['receipt']==meta['receipt'] and proof['run']==spec['id'] and proof['source']==meta['source']
                and len(seq)==meta['count'] and proof['damage']==[ep['damage_dealt'],ep['damage_taken']],
                'unmatched peer data')
        keep=np.flatnonzero(masks.sum(axis=1)>3)
        request=[]
        for j in keep:
            d=peer_labels[seq[j]]
            require(d['round_id']==meta['round'] and d['policy_version']==ep['policy_version']
                    and d['observation_sha256']==hashlib.sha256(obs[j].tobytes()).hexdigest()
                    and d['actual_mask']==masks[j].tolist() and d['sampled_action']==acts[j].tolist()
                    and d['request']['action_id']==d['decision_id'],'unverified frozen action')
            request.append(d['decision_id'])
        frames=[r for k,r in peer_rows.items() if seq[0]<=k<=seq[-1]+1]
        out.add(ep,frames,seq=seq[keep],obs=obs[keep],actions=acts[keep],masks=masks[keep],
                request=request,origin=['frozen_decision']*len(keep),side=1,human=False,validation=validation)
        ts=ledger[ident]
        require(len(ts)==ep['steps'] and ts[-1]['terminated'] and all(t['trainable'] for t in ts)
                and starts[i]+len(ts)<=len(host_obs) and (i+1>=len(starts) or starts[i+1]==starts[i]+len(ts)),
                'bad host episode boundary')
        seq=np.array([int(t['before']['sample_id'].split(':')[-1]) for t in ts])
        requests=[t['action'] for t in ts]
        span=slice(starts[i],starts[i]+len(ts))
        require(np.array_equal(host_action[span],[a['sampled_action'] for a in requests])
                and np.array_equal(host_mask[span],[a['actual_mask'] for a in requests])
                and all(r['sample_id']==t['after']['sample_id'] and r['episode_id']==ident
                        and r['sampled_at']==t['after']['sampled_at']
                        for r,t in zip(archive['transitions'][span],ts)),
                'host observation archive differs from decision ledger')
        require(all(t['action']['from_sample_id']==t['before']['sample_id'] and
                    t['action']['policy_version']==ep['policy_version'] for t in ts),'foreign host action')
        frames=[r for k,r in host_rows.items() if seq[0]<=k<=seq[-1]+1]
        out.add(ep,frames, seq=seq,obs=host_obs[starts[i]:starts[i]+len(ts)],
                actions=np.array([a['sampled_action'] for a in requests]),
                masks=np.array([a['actual_mask'] for a in requests]),request=[a['action_id'] for a in requests],
                origin=['host_decision']*len(ts),side=0,human=False,validation=validation)


def build(output):
    out=Experience()
    for name in PRACTICE:
        run=ROOT/'runs/live'/name
        data=run/'demo_labels'
        if not data.exists():
            data=HOME/'data'/name/'human'
        human_data(out,run,data)
    for spec in sorted((HOME/'raw').glob('*/host.json')):
        if any((spec.parent/'partner').glob('paired_*.npz')):
            mechanical(out,spec.parent)
    out.save(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HOME/'data/experience.npz')
    build(parser.parse_args().out)
