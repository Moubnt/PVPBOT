"""Outcome estimates from local observations. No replay of old PPO transitions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pvpbot2.training_desk import read,save

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_state(obs,masks,hp,human,slow,schema):
    while schema.get('prefix_schema'):
        schema=schema['prefix_schema']
    first=(schema['short_shape'][0]-1)*schema['short_shape'][1]
    def f(name):
        return obs[:,first+schema['short_names'].index(name)]
    state=[np.minimum(f('distance_over_20')*20,8.)/1.25,
           np.clip(f('relative_forward_speed_over_15')*2.0,-1,1),
           np.clip(f('relative_right_speed_over_15')*1.3,-1,1),f('self_speed_over_15')*1.4,
           f('self_toward_enemy')*.5,f('enemy_toward_self')*.5,f('held_space')*.75]
    for k in ['self_','enemy_']:
        state.extend([f(k+'hp_fraction')*.55, f(k+'stamina_raw_fraction')*.8,
            f(k+'frame_attack0_present')*.8, np.clip(f(k+'frame_attack0_start_over_3')*5.,-1,1),
            np.clip(f(k+'frame_attack0_end_over_3')*5.,-1,1), f(k+'frame_attack0_active')*.65,
            f(k+'frame_Dodge_regular_open')*.6, f(k+'frame_RightAttack_regular_open')*.65,
            f(k+'frame_bullet_spawn0_present')*.6])
    state.extend([masks[:,13]*.8,masks[:,14]*.8,masks[:,15]*.6,(masks[:,:9].sum(1)>1)*.5,
        np.log(hp[:,0]/hp[:,1])*7.,human*.9,slow*.75])
    return np.ascontiguousarray(np.column_stack(state),np.float32)


def action_classes(a,running):
    # Preserve all tactic classes when updating the actor. Group similar choices
    # only for estimating the observed payoff, never for changing a sampled label.
    direction,sprint,tactic=np.moveaxis(a,-1,0)
    motion=np.array([0,1,2,3,2,1,3,3,1])[direction]
    run=(sprint==1)|((sprint==0)&running)
    movement=motion+3*(run&(motion!=0))
    return np.select([tactic==0,tactic==1,tactic==2,np.isin(tactic,[3,4])],
                     [movement,7,8,9],default=10).astype(np.int32)


def transfer_support(d):
    """Decide which return horizons are informative, leaving the HP ledger intact.

    With the higher-HP human sparring setup, a positive fraction after taking
    damage could come from stats alone. Exclude that horizon, without turning
    it into a fake zero or excluding a separately observed clean shorter hit.
    Missing mouse edges cannot establish an intentional decision to wait.
    """
    advantage = d['human'].astype(bool) & (d['side'] == 1) & (d['hp'][:, 0] > d['hp'][:, 1])
    no_edge = (advantage & (d['origin'] == 'observed_movement_or_wait')
               & (d['actions'][:, 0] == 0) & (d['actions'][:, 2] == 0))
    dealt, taken = d['damage'][:, :, 0], d['damage'][:, :, 1]
    uncertain = advantage[:, None] & (taken > 0) & (dealt > taken)
    valid = d['valid'].astype(bool, copy=True)
    report = dict(higher_hp_human_rows=int(advantage.sum()),
                  unconfirmed_stationary_rows=int(no_edge.sum()),
                  excluded_positive_exchange_horizons=int(
                      (valid & uncertain & ~no_edge[:, None]).sum()))
    valid[no_edge] = False
    valid[uncertain] = False
    return valid, report


def dataset(paths,schema):
    parts, proof, ids, views=[],[],{},set()
    for path in paths:
        meta=read(path.with_suffix('.json'))
        if sha(path)!=meta['sha256'] or meta['damage_columns']!=['dealt_fraction','taken_fraction']:
            raise ValueError('experience integrity check failed')
        with np.load(path,allow_pickle=False) as src:
            d={k:src[k] for k in ('game_id','obs','actions','masks','human','origin','hp','validation','damage','valid','side')}
        # The two machines can export their views independently. Group by the
        # original, globally unique episode, not by the order of the files.
        global_ids=np.full(len(d['game_id']),-1,np.int64)
        for item in meta['samples_by_game']:
            name=item['episode']
            key=(name,item['side'])
            rows=(d['game_id']==item['game_id'])&(d['side']==item['side'])
            if key in views or (global_ids[rows]!=-1).any() or rows.sum()!=item['choices']:
                raise ValueError('duplicate or incomplete view')
            if not (d['validation'][rows]==item['validation']).all():
                raise ValueError('validation assignment changed')
            views.add(key)
            global_ids[rows]=ids.setdefault(name,len(ids))
        if (global_ids<0).any():raise ValueError('unattributed rows')
        d['game_id']=global_ids
        parts.append(d)
        proof.append(dict(path=str(path),sha=meta['sha256']))
    d={k:np.concatenate([x[k] for x in parts]) for k in parts[0]}
    if set(d['game_id'][d['validation']]) & set(d['game_id'][~d['validation']]):
        raise ValueError('holdout perspectives cannot overlap')
    d['valid'], support_audit = transfer_support(d)
    kept = d['valid'].any(axis=1)
    if not kept.all():
        d = {k: a[kept] for k, a in d.items()}
    if len(d['obs'])>10000:
        # Keep the empirical distribution within each fight, cap repeated rows.
        keys=d['game_id']*2+d['side']
        slots=np.unique(keys)
        order=np.random.default_rng(21019).permutation(len(keys))
        rank=np.empty(len(keys),int)
        for s in slots:
            indices=order[keys[order]==s]
            rank[indices]=np.arange(len(indices))
        ix=np.sort(np.lexsort((order,rank))[:10000])
        d={k:a[ix] for k,a in d.items()}
    x=encode_state(d['obs'],d['masks'],d['hp'],d['human'],d['origin']=='recorded_frozen_decision',schema)
    d['x']=x
    d['cls']=action_classes(d['actions'],x[:,6]>0)
    d['y']=d['damage'][:,:,0]-d['damage'][:,:,1]
    d['proof']=proof
    d['transfer_support']=support_audit
    if not np.isfinite(x).all() or not np.isfinite(d['y']).all():
        raise ValueError('invalid learner features')
    return d


def remote_fit(folder):
    from pvpbot2.partner import Partner
    from pvpbot.remote.client import push_file,rpc,pull_file
    peer=Partner(ROOT,'outcome_calc')
    def call(name,**kw):
        return rpc(peer.host,peer.config,name,kw,timeout_s=12)
    for script in ['scripts/desk/experience_kernel.py','scripts/desk/experience_worker.py']:
        push_file(ROOT,peer.host,peer.config,ROOT/script)
    for item in ['rbf.ptx','inputs.npz']:
        push_file(ROOT,peer.host,peer.config,folder/item)
    proc=call('start_process',script=script,args=[folder.name],operation_id='outcome_'+uuid4().hex[:14],control_lease_ttl_s=0)
    for _ in range(80):
        status=call('processes',process_id=proc['process_id'])['processes'][0]
        if not status['running']:break
        time.sleep(1)
    if status.get('exit_code')!=0:
        raise RuntimeError(call('tail_file',path=proc['log_path'],bytes=1000)['text'])
    for name in ['receipt.json','outputs.npz']:
        pull_file(ROOT,peer.host,peer.config,(folder/name).relative_to(ROOT).as_posix(),folder/name)


def prepare(d,work,ptx,*,local_only=False):
    work.mkdir(parents=True,exist_ok=True)
    inp=work/'features.npz'
    widths=np.asarray([.55,.85,1.3],np.float32)
    arrays=dict(x=d['x'],groups=d['game_id'].astype(np.int32),actions=d['cls'],y=d['y'],
        valid=(d['valid']&~d['validation'][:,None]).astype(np.float32),widths=widths)
    np.savez_compressed(inp,**arrays)
    ident=hashlib.sha256((sha(inp)+sha(ptx)).encode()).hexdigest()[:16]
    folder=ROOT/'runs/outcome_gpu'/ident
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(inp,folder/'inputs.npz')
    shutil.copyfile(ptx,folder/'rbf.ptx')
    if not (folder/'outputs.npz').is_file():
        if local_only:
            import subprocess
            subprocess.run([sys.executable,'-B',str(ROOT/'scripts/desk/experience_worker.py'),ident],
                           cwd=ROOT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        else:
            remote_fit(folder)
    receipt=read(folder/'receipt.json')
    if (receipt['input']!=sha(inp) or receipt['job']!=ident or receipt['kernel']!=sha(ptx)
            or sha(folder/'outputs.npz')!=receipt['output']):
        raise ValueError('wrong GPU job')
    with np.load(folder/'outputs.npz',allow_pickle=False) as z:
        sums, gains, squares=[z[k] for k in ['sum_w','sum_y','sum_w2']]
    # Compare a stratified subset of the remote result against a separate CPU sum.
    for i in np.linspace(0,len(d['x'])-1,9,dtype=int):
        ds=np.square(d['x'].astype(np.float64)-d['x'][i]).sum(1)
        for j,width in enumerate(widths):
            same=(d['game_id']!=d['game_id'][i]) & (d['cls']==d['cls'][i])
            weight=np.exp(-.5*ds[:,None]/width**2)*arrays['valid']*same[:,None]
            for a,b in [(sums,weight),(gains,weight*d['y']),(squares,weight**2)]:
                np.testing.assert_allclose(a[j,i,d['cls'][i]],b.sum(0),rtol=.0002,atol=.0001)
    # Average geometrically different neighborhoods. Shrink thinly covered
    # action groups to their local position average instead of extrapolating.
    support=sums**2/np.maximum(squares,1e-12)
    avg=gains.sum(2,keepdims=True)/np.maximum(sums.sum(2,keepdims=True),1e-9)
    residual=gains/np.maximum(sums,1.e-9)-avg
    confidence=(support/(support+24.))*(sums/(sums+1.5))
    kq=(residual*confidence).mean(axis=0)
    # Unlike a hit predictor these returns include the next exchanges and costs of exposure.
    native=d['cls']
    index=np.arange(len(native))
    train=(~d['validation'])
    def scores(sample):
        ref=avg.mean(axis=0)[:,0]
        predicted=ref+kq[index,native]
        ok=d['valid']&sample[:,None]
        return {key:[float(np.mean((val[ok[:,i],i]-d['y'][ok[:,i],i])**2))
                     for i in range(3)] for key,val in [('state',ref),('state_action',predicted)]}
    report=dict(job=receipt,sources=d['proof'],transfer_support=d.get('transfer_support',{}),
        train_rows=int(train.sum()),holdout_rows=int((~train).sum()),
        training_roles=dict(Counter(d['origin'][train].tolist())),train_games=len(set(d['game_id'][train])),
        validation_games=len(set(d['game_id'][~train])),heldout_mse=scores(~train),
        cpu_crosschecks=81,training_horizons_s=[.5,1.,2.],no_rewards_replayed=True)
    np.savez_compressed(work/'returns.npz',q=kq,confidence=confidence.mean(axis=0))
    report['estimates_sha256']=sha(work/'returns.npz')
    save(work/'returns.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--ptx',type=Path,required=True)
    p.add_argument('data',type=Path,nargs='+')
    a=p.parse_args()
    schema=read(a.source/'manifest.json')['normalization']['config']['schema']
    prepare(dataset([v.resolve() for v in a.data],schema),a.work.resolve(),a.ptx.resolve())
