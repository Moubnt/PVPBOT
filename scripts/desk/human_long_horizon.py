"""Recalculate 1/2/4-second human-practice exchanges on CPU, without fitting a policy.

Consume an existing reviewed joint run. Its original masks, split, episode
receipts and animation censor windows are mandatory. No game, RPC or CUDA.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/analysis/human_replay_1220/long"
DEFAULT = ROOT / "runs/analysis/overnight_1219/joint"
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.desk import experience_data as data
from scripts.desk.experience_data import read, lines, require, sha
from scripts.desk.outcome_estimates import dataset, save

WINDOWS = (1., 2., 4.)
ALL = (.5, *WINDOWS)
WIDTHS = np.asarray([.55, .85, 1.30], np.float32)


def targets(rows, expected):
    require(tuple(data.WINDOWS) == ALL[:3], 'review the new source target contract')
    return data.targets(rows, expected, windows=ALL)


def allowed(rows, starts, incidents):
    """Extend the audited forbidden-action intervals to four seconds."""
    clock = np.array([r['read_ended'] for r in rows])
    index = {r['sequence']:i for i,r in enumerate(rows)}
    bad = np.zeros(len(rows), bool)
    unsafe = bad.copy()
    for item in incidents:
        i,j = index[item['first_sequence']], index[item['last_sequence']]
        require(i <= j and item['start']==clock[i] and item['end']==clock[j], 'incident drift')
        bad[i:j+1] = True
        if item.get('redundant_during_committed_swing'):
            # Ignore repeated mouse presses only while the already committed
            # attack is unchanged. These ticks are never eligible decisions.
            a = rows[i]['slots'][0]['animation_internal_id']
            while i <= j:
                own = rows[i]['slots'][0]
                if own.get('animation_internal_id')!=a or not own.get('animation_clock_observed'):
                    break
                i += 1
        unsafe[i:j+1] = True
    end = np.searchsorted(clock,clock[starts,None]+ALL,side='right')
    prefix = np.r_[0,np.cumsum(unsafe)]
    return (prefix[end]==prefix[starts,None]) & ~bad[starts,None]


def group_samples(run, episodes, side):
    if side == 1:
        raw = run/'human_partner/samples.jsonl'
        manifest = read(run/'human_archive/manifest.json')
        require(manifest['complete'] and sha(raw)==next(
            f['sha256'] for f in manifest['files'] if f['path']=='samples.jsonl'),
            'partner source digest changed')
        groups = defaultdict(list)
        for row in lines(raw):
            state = row['input']
            if state.get('control_owner')=='human' and state.get('human_capture_phase')=='human_combat':
                groups[state['human_round']].append(row)
        require(set(groups)==set(range(1,len(episodes)+1)), 'incomplete human rounds')
        for num in range(1,len(episodes)+1):
            yield groups.pop(num)
        return
    samples = lines(run/'learner/samples.jsonl')
    for ep in episodes:
        group = []
        for row in samples:
            if row['read_ended'] >= ep['started_at']:
                group.append(row)
            if row['read_ended'] >= ep['ended_at']:
                break
        require(group and group[0]['read_ended']==ep['started_at'] and
                group[-1]['read_ended']==ep['ended_at'], 'missing host boundaries')
        yield group


def convert(src, destination, proof):
    meta = read(src.with_suffix('.json'))
    run = Path(meta['run'])
    audit = read(src.parent/'audit.json')
    require(sha(src)==meta['sha256']==audit['clean'] and proof['archive']==str(src)
            and proof['audit']==sha(src.parent/'audit.json') and audit['parent']==sha(Path(meta['source_pair']))
            and tuple(meta['windows_seconds'])==ALL[:3], 'unverified legal cache')
    with np.load(src,allow_pickle=False) as z:
        d = {k:z[k] for k in z.files}
    data.check_arrays(d['obs'],d['actions'],d['masks'])
    episodes = list(lines(run/'episodes.jsonl'))
    require(meta['games']==len(episodes) and len(episodes)*2==len(meta['samples_by_game'])
            and np.array_equal(d['human'],d['side']==1), 'missing paired data')
    groups = {(g['game_id'],g['side']):g for g in meta['samples_by_game']}
    incidents = defaultdict(list)
    for event in audit['incidents']:
        incidents[event['round']].append(event)
    covered = np.zeros(len(d['valid']),bool)
    kept = np.zeros(len(covered),bool)
    for side in (0,1):
        for gid,(ep,rows) in enumerate(zip(episodes,group_samples(run,episodes,side),strict=True)):
            g = groups[gid,side]
            ix = np.flatnonzero((d['game_id']==gid)&(d['side']==side))
            expected = [ep['damage_dealt'],ep['damage_taken']][::1-2*side]
            require(len(ix)==g['choices'] and len(ix)>0 and ep['terminal'] and not ep['truncated']
                    and ep['boundary_kind']=='death' and ep['episode_id']==g['episode']
                    and ep['final_receipt_id'].startswith(ep['episode_id']+':')
                    and ep['opponent_style']=='human335_v1' and g['expected']==expected
                    and g['validation']==(len(episodes)>1 and gid==len(episodes)-1)
                    and (d['validation'][ix]==g['validation']).all(), 'split or receipt mismatch')
            index = {r['sequence']:i for i,r in enumerate(rows)}
            starts = np.array([index[int(s)] for s in d['sequence'][ix]])
            damage,valid,info = targets(rows,expected)
            require(all(info[k]==g[k] for k in info) and (d['hp'][ix]==info['hp']).all()
                    and info['hp']==groups[gid,1-side]['hp'][::-1], 'observer receipt mismatch')
            ok = valid[starts]
            if side:
                ok &= allowed(rows,starts,incidents[gid+1])
            y = damage[starts]
            y[~ok] = 0
            require(np.array_equal(ok[:,:3],d['valid'][ix]) and
                    np.array_equal(y[:,:3],d['damage'][ix]), 'short horizon parity failed')
            require(not np.any(ok[:,1:] & ~ok[:,:-1]), 'non-nested outcome masks')
            covered[ix] = True
            kept[ix] = ok[:,1]
            d['valid'][ix] = ok[:,1:]
            d['damage'][ix] = y[:,1:]
            end = next((r['read_ended'] for r in rows if any(
                s['hp']<=0 or s.get('animation_internal_id') in (60502,10060502)
                for s in r['slots'])),rows[-1]['read_ended'])
            times = np.asarray([rows[s]['read_ended'] for s in starts])
            full = ok[:,3] & (times+4 <= end)
            require(info['terminal_verified'] or np.array_equal(full,ok[:,3]), 'missing tail')
            g.update(original_choices=len(ix),choices=int(ok[:,1].sum()),
                     valid_counts=ok.sum(0).tolist(),full_4s=int(full.sum()))
    require(covered.all(), 'unknown source rows')
    destination.mkdir(parents=True,exist_ok=True)
    path = destination/'clean.npz'
    np.savez_compressed(path,**{k:v[kept] for k,v in d.items()})
    meta.update(windows_seconds=list(WINDOWS),original_clean=str(src),original_sha256=meta['sha256'],
                rows=int(kept.sum()),sha256=sha(path),windows_for_valid_counts=list(ALL))
    save(path.with_suffix('.json'),meta)
    proposals = src.parent/'proposals.npz'
    require(sha(proposals)==audit['proposals_sha'],'preference cache changed')
    with np.load(proposals,allow_pickle=False) as p:
        require(not any(groups[int(g),1]['validation'] for g in p['games']), 'validation proposal')
    shutil.copyfile(proposals,destination/'proposals.npz')
    save(destination/'audit.json',dict(source_audit=str(src.parent/'audit.json'),sha=proof['audit'],
         clean=meta['sha256'],proposals_sha=audit['proposals_sha'],proposals=audit['proposals'],
         proposal_indices='original pair archive only',preference_horizons_unchanged=True))
    return path,meta,np.where(kept,kept.cumsum()-1,-1)


def materialize(joint,work):
    selection = read(joint/'candidate.json')
    paths = list(map(Path,read(joint/'legal_inputs.json')['paths']))
    choices = read(joint/'host_choices.json')
    require(sha(joint/'host_choices.npz')==choices['sha256'], 'host choice cache changed')
    pairs, logs = [], []
    for src,proof,host in zip(paths,selection['filtered_sources'],choices['sources'],strict=True):
        path,meta,remap = convert(src,work/'batches'/src.parents[2].name,proof)
        require(host['sha']==meta['original_sha256'] and host['run']==src.parents[2].name,
                'unlinked host preferences')
        for item in host['decisions']:
            new_index = int(remap[item['index']])
            require(new_index>=0,'host preference no longer has a 1s measurement')
            item.update(original_index=item['index'],index=new_index)
        with np.load(path,allow_pickle=False) as z:
            ix = np.asarray([i['index'] for i in host['decisions']],int)
            require(not z['validation'][ix].any() and not z['human'][ix].any() and
                    z['sequence'][ix].tolist()==[i['sequence'] for i in host['decisions']],
                    'invalid retained host preference')
        host.update(sha=meta['sha256'])
        pairs.append(str(path))
        logs.extend(meta['samples_by_game'])
        print(path.parent.name,meta['games'],meta['rows'],flush=True)
    choices['preference_horizons_unchanged'] = True
    shutil.copyfile(joint/'host_choices.npz',work/'host_choices.npz')
    save(work/'host_choices.json',choices)
    save(work/'legal_inputs.json',dict(paths=pairs,windows_seconds=list(WINDOWS)))
    compiled = {}
    for side,role in enumerate(('host','human')):
        for held,split in ((False,'train'),(True,'validation')):
            items = [g for g in logs if g['side']==side and g['validation']==held]
            compiled[f'{role}_{split}'] = dict(games=len(items),
                views_with_4s=sum(g['valid_counts'][3]>0 for g in items),
                windows=np.sum([g['valid_counts'] for g in items],0).tolist(),
                full_4s=sum(g['full_4s'] for g in items),
                terminal_verified=sum(g['terminal_verified'] for g in items))
    save(work/'coverage.json',dict(views=compiled,windows_seconds=list(ALL),joint=str(joint),
         input_sha=sha(joint/'candidate.json'),parity_rows=sum(g['original_choices'] for g in logs),
         samples_by_game=logs,ppo_replays=0,policy_updates=0))
    print(compiled,flush=True)


def estimate(d):
    """Same Gaussian aggregation and shrinkage as outcome_estimates.prepare, on CPU."""
    x = np.asarray(d['x'],np.float64)
    train = ~d['validation']
    groups,cls = d['game_id'],d['cls']
    require(not set(groups[train]) & set(groups[~train]),'cross-role holdout leakage')
    valid = d['valid'] & train[:,None]
    n = len(x)
    sums = np.zeros((len(WIDTHS),n,11,len(WINDOWS)),np.float64)
    gains = np.zeros_like(sums)
    squares = np.zeros_like(sums)
    norm = (x*x).sum(1)
    for action in range(11):
        src = np.flatnonzero(train & (cls==action))
        if not len(src):
            continue
        labels = np.column_stack([valid[src],valid[src]*d['y'][src]])
        values = x[src].T.copy()
        for start in range(0,n,256):
            at = slice(start,start+256)
            dist = norm[at,None]+norm[src]-2*(x[at] @ values)
            np.maximum(dist,0,out=dist)
            dist[groups[at,None]==groups[src]] = np.inf
            for k,width in enumerate(WIDTHS):
                weights = np.exp((-.5/float(width)**2)*dist)
                buf = weights@labels
                sums[k,at,action] = buf[:,:3]
                gains[k,at,action] = buf[:,3:]
                squares[k,at,action] = (weights*weights)@labels[:,:3]
    # Check all three horizons against direct sums, including same-fight
    # exclusion across both sides and exclusion of every validation bout.
    checks = 0
    for i in np.linspace(0,n-1,min(n,12),dtype=int):
        same = (groups!=groups[i]) & (cls==cls[i])
        for k,width in enumerate(WIDTHS):
            w = np.exp(-.5*((x-x[i])**2).sum(1)/float(width)**2)[:,None]*same[:,None]*valid
            for tensor,expected in ((sums,w),(gains,w*d['y']),(squares,w**2)):
                np.testing.assert_allclose(tensor[k,i,cls[i]],expected.sum(0),rtol=1e-8,atol=1e-10)
                checks += 1
    support = sums**2/np.maximum(squares,1e-12)
    avg = gains.sum(2,keepdims=True)/np.maximum(sums.sum(2,keepdims=True),1e-9)
    residual = gains/np.maximum(sums,1e-9)-avg
    confidence = (support/(support+24.))*(sums/(sums+1.5))
    q = (residual*confidence).mean(0)
    return q,confidence.mean(0),avg.mean(0)[:,0],checks


def metrics(d,q,confidence,base):
    """Report per-row errors and give each valid held-out fight equal weight."""
    ix = np.arange(len(d['x']))
    estimate = base+q[ix,d['cls']]
    support = confidence[ix,d['cls']]
    result = {}
    for role,mask in [('all',d['validation']),('host',d['validation'] & (d['side']==0)),
                      ('human',d['validation'] & (d['side']==1))]:
        rows = []
        for k,h in enumerate(WINDOWS):
            take = mask & d['valid'][:,k]
            games = d['game_id'][take]
            row = dict(horizon_s=h,valid_rows=len(games),games=len(set(games)),
                       supported_rows=int((support[take,k]>=.07).sum()))
            for kind,arr in [('state',base),('state_action',estimate)]:
                err = (arr[take,k]-d['y'][take,k])**2
                row[kind] = float(err.mean()) if len(games) else None
                row[kind+'_equal_game'] = (float(np.mean([err[games==g].mean() for g in set(games)]))
                                           if len(games) else None)
            rows.append(row)
        result[role] = rows
    return result


def finish(joint,work):
    meta = read(work/'coverage.json')
    paths = list(map(Path,read(work/'legal_inputs.json')['paths']))
    proof = read(joint/'candidate.json')
    source = Path(proof['source'])/'manifest.json'
    require(meta['input_sha']==sha(joint/'candidate.json') and sha(source)==proof['parent_sha']
            and all(tuple(read(p.with_suffix('.json'))['windows_seconds'])==WINDOWS for p in paths),
            'wrong source or horizon')
    d = dataset(paths,read(source)['normalization']['config']['schema'])
    train = ~d['validation']
    for view in (train,~train):
        require(set(d['side'][view])=={0,1} and len(set(d['game_id'][view]))>0, 'missing held-out role')
    inputs = work/'features.npz'
    np.savez_compressed(inputs,x=d['x'],groups=d['game_id'].astype('i'),actions=d['cls'],y=d['y'],
                        valid=(d['valid']&train[:,None]).astype('f'),widths=WIDTHS)
    q,confidence,base,checks = estimate(d)
    for a in (q,confidence,base):
        require(np.isfinite(a).all(), 'non-finite aggregate')
    np.savez_compressed(work/'returns.npz',q=q.astype('f'),confidence=confidence.astype('f'))
    held = metrics(d,q,confidence,base)
    report = dict(job=dict(method='CPU leave-one-fight-out RBF',input=sha(inputs),
                           code_sha=sha(Path(__file__)),hardware='cpu'),
                  sources=d['proof'],train_rows=int(train.sum()),holdout_rows=int((~train).sum()),
                  training_roles=dict(Counter(d['origin'][train].tolist())),
                  train_games=len(set(d['game_id'][train])),validation_games=len(set(d['game_id'][~train])),
                  heldout_mse={k:[r[k] for r in held['all']] for k in ('state','state_action')},
                  heldout_by_role=held,cpu_crosschecks=checks,training_horizons_s=list(WINDOWS),
                  no_rewards_replayed=True,policy_updates=0,preference_horizons_unchanged=True,
                  coverage_sha=sha(work/'coverage.json'),estimates_sha256=sha(work/'returns.npz'))
    save(work/'returns.json',report)
    print(held,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--joint',type=Path,default=DEFAULT)
    parser.add_argument('--work',type=Path,default=OUT)
    parser.add_argument('--estimates-only',action='store_true')
    args = parser.parse_args()
    joint,work = args.joint.resolve(),args.work.resolve()
    require(work.is_relative_to(OUT.resolve()),'output must stay under long/')
    if not args.estimates_only:
        require(not (work/'coverage.json').exists(),'already computed, choose a new --work')
        materialize(joint,work)
    finish(joint,work)
