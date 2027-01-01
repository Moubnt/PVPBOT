"""Offline outcome comparisons for observed legal combat choices, using whole-game splits."""
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.desk.experience_data import read, sha, require
from scripts.desk.human_legality import filter_human
from pvpbot2.training_desk import save


def proposals(run,d,audit):
    from scripts.desk.human_jump_evidence import jumps
    from scripts.desk.animation_choices import evidence, higher_hp
    events,hits=evidence(run,d,audit)
    jump_rows=[]
    swings={(e['round'],e['first_sequence']):e for e in hits
            if e['eligible'] and e['kind']=='jumping_light' and e['net']>0
            and (not higher_hp(e) or (e.get('clean_score') and not e['taken'] and e['dealt']>0))}
    for row in jumps(run,d,audit['incidents']):
        i=int(row['index'])
        swing=swings.pop((row['round'],row['attack_sequence']),None)
        if (not swing or d['validation'][i] or d['actions'][i,2]!=12 or row['net']<=0
                or swing['dealt']!=row['damage']):
            continue
        require(d['side'][i]==1 and d['human'][i] and d['masks'][i,24]
                and int(d['game_id'][i])+1==row['round'] and d['sequence'][i]==row['sequence'],
                'jump proposal is not a legal human takeoff')
        row.update(start_distance_m=swing['start_distance_m'],
                   active_distances_m=swing['active_distances_m'],net=min(row['net'],swing['net']))
        jump_rows.append(row)
        events.append(dict(index=i,game_id=int(d['game_id'][i]),kind="running_takeoff",
            action=d['actions'][i].tolist(),net=float(row['net']),sequence=int(d['sequence'][i]),
            anchor=row['attack_sequence'],animation=swing['animation'],counterfactual=False))
    return events,jump_rows


def clean(raw):
    run=raw.parent.parent
    meta=read(raw.with_suffix('.json'))
    require(meta['sha256']==sha(raw) and Path(meta['run'])==run,'unsupported outcome archive')
    # The cache is versioned by the actual filter and proposal code.
    from scripts.desk import human_legality, human_jump_evidence, air_options, human_outcome_data
    from scripts.desk import animation_choices, animation_exchanges, audit_recovery
    impl=[sha(Path(x)) for x in (human_legality.__file__,human_jump_evidence.__file__,__file__,
                                 air_options.__file__,human_outcome_data.__file__,animation_choices.__file__,
                                 animation_exchanges.__file__,audit_recovery.__file__,
                                 Path(__file__).parents[1]/'build_human_clone_dataset.py')]
    cache=raw.parent/('legal_'+''.join(x[:6] for x in impl))
    path=cache/'clean.npz'
    if (cache/'audit.json').exists():
        old=read(cache/'audit.json')
        require(old['parent']==meta['sha256'] and old['code']==impl and
                old['proposals_sha']==sha(cache/'proposals.npz') and old['clean']==sha(path),
                'outcome filter source changed')
        return path
    cache.mkdir(exist_ok=True)
    with np.load(raw,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    audit=filter_human(run,d)
    ev,jump=proposals(run,d,audit)
    ids=np.asarray([x['index'] for x in ev],dtype=int)
    assert not np.any(d['validation'][ids])
    actions=np.asarray([x['action'] for x in ev],np.int64).reshape(-1,3)
    require(all(d['masks'][idx,action+np.array([0,9,12])].all()
                for idx,action in zip(ids,actions)), 'inadmissible animation proposal')
    obs,masks,groups=d['obs'][ids],d['masks'][ids],d['game_id'][ids]
    options=air_options.observe_options(run,jump)
    for hit in jump:
        i=int(hit['index'])
        seq=hit['light_sequence']
        if seq not in options or d['validation'][i] or hit['net']<=0:continue
        state,mask,action=options[seq]
        require(hit['sequence']==d['sequence'][i]<seq<hit['attack_sequence']
                and mask[np.array(action)+[0,9,12]].all(),'invalid airborne proposal')
        ev.append(dict(kind='available_air_light',sequence=int(seq),game_id=int(d['game_id'][i]),
                       action=action,net=hit['net'],anchor=int(hit['attack_sequence']),
                       counterfactual=True,executed=False))
        obs=np.vstack([obs,state])
        masks=np.vstack([masks,mask])
        actions=np.vstack([actions,action])
        groups=np.append(groups,d['game_id'][i])
    np.savez_compressed(cache/'proposals.npz',obs=obs,actions=actions,
        anchors=np.asarray([x['anchor'] for x in ev],dtype=np.int64),
        masks=masks,net=np.asarray([x['net'] for x in ev],dtype=np.float32),
        kinds=np.asarray([x['kind'] for x in ev],dtype='U32'),games=groups)
    ok=d['valid'].any(1)
    require(ok[d['side']==0].all(),'lost an original PPO choice')
    np.savez_compressed(path,**{k:v[ok] for k,v in d.items()})
    for row in meta['samples_by_game']:
        row['choices']=int((ok&(d['game_id']==row['game_id'])&(d['side']==row['side'])).sum())
    meta.update(source_pair=str(raw),rows=int(ok.sum()),sha256=sha(path))
    save(path.with_suffix('.json'),meta)
    audit.update(parent=sha(raw),clean=sha(path),code=impl,proposals=ev,jump_sequences=jump,
        proposals_sha=sha(cache/'proposals.npz'),counts=dict(Counter(x['kind'] for x in ev)))
    save(cache/'audit.json',audit)
    return path


def prepare_views(paths,work):
    cleaned=[clean(p) for p in paths if p.name=='pair.npz' and p.parent.name=='outcome_fit']
    require(cleaned,'no paired practice data')
    save(work/'legal_inputs.json',dict(paths=list(map(str,cleaned)),legacy_files_excluded=len(paths)-len(cleaned)))
    return cleaned


def _earlier_movement(batch, path, folder):
    """Replace a preparation within the same scored swing, never duplicate it."""
    from pathlib import Path
    digest = sha(path)
    file = Path(folder)/(digest+'.npz')
    proof = read(file.with_suffix('.json'))
    require(proof['source']==digest, 'unbound movement source')
    if not proof['rows']:
        require(not file.exists(), 'unexpected movement data')
        return 0
    require(sha(file)==proof['sha'], 'movement evidence changed')
    used=set()
    with np.load(file, allow_pickle=False) as early:
        require(all(len(early[k])==len(proof['rows']) for k in batch), 'incomplete movement evidence')
        for j,rec in enumerate(proof['rows']):
            key=(rec['game_id'], rec['anchor'])
            matches=np.flatnonzero((batch['games']==key[0]) & (batch['anchors']==key[1]) &
                                   (batch['kinds']==rec['source']))
            require(len(matches)==1 and key not in used, 'ambiguous movement lead')
            i=int(matches[0])
            direction,sp,tactic=early['actions'][j]
            expected={'prepare_out':(3,6,7),'prepare_in':(1,5,8),'prepare_side':(2,4)}
            require(rec['source'] in {'walk_in','run_in','walk_out','run_out','walk_side','run_side'}
                    and rec['kind']=='prepare_'+rec['source'].split('_')[1]
                    and early['kinds'][j]==rec['kind'] and direction in expected[rec['kind']]
                    and sp in (0,1) and tactic==0 and early['masks'][j,[direction,9+sp,12]].all()
                    and early['actions'][j].tolist()==rec['action']
                    and rec['sequence'] < rec['previous'] < rec['anchor']
                    and early['games'][j]==key[0] and early['anchors'][j]==key[1]
                    and np.isfinite(early['obs'][j]).all()
                    and 0 < early['net'][j] <= batch['net'][i]+1e-7, 'invalid movement lead')
            for k in batch:
                batch[k][i]=early[k][j]
            used.add(key)
    return len(used)


def ranking(policy,paths,device,*,movement_dir=None):
    """Offer an action supported by actual net gain against current legal alternatives.

    No training on unscored key presses. No restrictions on execution. The
    reference action can have arbitrarily low sampling probability.
    """
    import torch
    samples=[]
    replaced=0
    for path in paths:
        info=read(path.parent/'audit.json')
        f=path.parent/'proposals.npz'
        require(sha(f)==info['proposals_sha'],'changed legal proposals')
        with np.load(f,allow_pickle=False) as z:
            if len(z['net']):
                batch={k:z[k] for k in z.files}
                if 'anchors' not in batch:
                    batch['anchors']=np.asarray([e['anchor'] for e in info['proposals']])
                if movement_dir is not None:
                    replaced+=_earlier_movement(batch,path,movement_dir)
                batch['archive']=np.full(len(batch['net']),len(samples),dtype=np.int64)
                samples.append(batch)
    if not samples:return None
    arrays={k:np.concatenate([d[k] for d in samples],axis=0) for k in samples[0]}
    obs=torch.tensor(arrays['obs'],device=device)
    mask=arrays['masks']
    prop=torch.tensor(arrays['actions'],device=device)
    with torch.no_grad():
        ref=policy.get_distribution(obs,action_masks=mask)
        lp=ref.log_prob(prop)
        other=torch.stack([ref.sample() for _ in range(8)])
        log_alt=torch.stack([ref.log_prob(x) for x in other])
        good=(torch.isfinite(lp)&(lp>-30.)&(lp<-.001)&torch.isfinite(log_alt).all(0))
    if not bool(good.any()):return None
    # Bound the influence of a single high-damage exchange and repeated commands.
    net=torch.as_tensor(arrays['net'],device=device).clamp(0,.15)
    groups=list(zip(arrays['archive'],arrays['games'],arrays['anchors']))
    count=Counter(g for g,valid in zip(groups,good.cpu().tolist()) if valid)
    share=torch.as_tensor([1./max(1,count[g]) for g in groups],device=device,dtype=net.dtype)
    # An approach and the swing it enabled share one exchange's influence.
    weight=net*good*share
    weight=weight/weight.sum().clamp_min(1.e-8)
    old=lp-log_alt.mean(0)
    def value():
        cur=policy.get_distribution(obs,action_masks=mask)
        changed=cur.log_prob(prop)-torch.stack([cur.log_prob(x) for x in other]).mean(0)-old
        change=changed[good]
        return (change*weight[good]).sum(),change.abs().max()
    proof=dict(offered=len(obs),accepted=int(good.sum()),active_by_type=dict(Counter(
        arrays['kinds'][good.cpu().numpy()].tolist())),method='animation_exchange_preference_v2',
        human_preference_pairs=int(good.sum()),distinct_scored_swings=len(count),imitation_loss=False,
        evaluation='development',safety='actual masks plus joint distribution support, no actor labels in PPO')
    if movement_dir is not None:
        require(replaced>0,'no eligible earlier movement')
        proof['earlier_movement_replacements']=replaced
        proof['earlier_movement_dir']=str(movement_dir)
        proof['earlier_movement_receipts']=[sha(movement_dir/(sha(p)+'.json')) for p in paths]
    return value,proof
