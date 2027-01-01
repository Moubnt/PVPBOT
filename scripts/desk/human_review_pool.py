"""Replay measured outcomes only. This is never a PPO rollout or a clone dataset."""
from pathlib import Path

from scripts.desk.experience_data import read, require, sha
from pvpbot2.training_desk import save


def review_sources(path, recent, work, root):
    path=Path(path).resolve(strict=True)
    root=Path(root).resolve()
    require(path.is_relative_to(root/'runs'), 'review list outside runs')
    spec=read(path)
    require(spec['format']==1 and len(spec['max_hp'])==2,'unknown review format')
    groups={}
    views=set()
    selected=[]
    report=[]
    for role,items in [('history',spec['history']),('fresh',spec['fresh']),
                       ('live',[dict(path=str(f),sha=sha(f)) for f in recent])]:
        for item in items:
            data=Path(item['path']).resolve(strict=True)
            require(data.is_relative_to(root/'runs/live') and data.name=='pair.npz'
                    and data.parent.name=='outcome_fit','wrong input directory')
            meta=read(data.with_suffix('.json'))
            require(meta['sha256']==item['sha']==sha(data) and not meta['actor_targets']
                    and not meta['ppo_replay'] and meta['windows_seconds']==[.5,1.,2.]
                    and Path(meta['run']).resolve()==data.parent.parent,'replay data changed')
            episodes=set()
            for row in meta['samples_by_game']:
                ep=row['episode']
                side=row['side']
                # Experience masks individual horizons crossing an unsettled
                # terminal. Earlier complete intervals remain valid.
                require(side in (0,1) and (ep,side) not in views
                        and isinstance(row['terminal_verified'],bool)
                        and row['hp']==spec['max_hp'][::1 if side==0 else -1]
                        and row['human']==(side==1),'duplicate, unverified or incompatible replay')
                require(groups.setdefault(ep,row['validation'])==row['validation'],'split leakage')
                views.add((ep,side))
                episodes.add(ep)
            require(len(episodes)==meta['games'] and len(episodes)>0,'missing entire fights')
            selected.append(data)
            report.append(dict(group=role,path=str(data),sha=item['sha'],games=len(episodes),
                               masked_end_views=sum(not r['terminal_verified'] for r in meta['samples_by_game']),
                               validation=sum(groups[e] for e in episodes)))
    require(len(recent)>0 and selected[-1]==recent[-1].resolve(),'missing latest batch')
    save(work/'review_sources.json',dict(inputs=report,views=len(views),games=len(groups),
         validation=sum(groups.values()),ppo_replays=0,imitation_labels=0))
    return selected


def add_exam_returns(manifest, paths, root):
    """The frozen host only has partial features. Admit it to the return fit alone."""
    import numpy as np
    extra=read(manifest).get('exam_returns')
    if not extra:
        return paths
    f=Path(extra['path']).resolve(strict=True)
    require(f.is_relative_to(Path(root).resolve()/'runs'),'exam views outside runs')
    meta=read(f.with_suffix('.json'))
    require(meta['sha256']==extra['sha']==sha(f) and not meta['actor_targets']
            and not meta['ppo_replay'] and meta['windows_seconds']==[.5,1.,2.],
            'wrong frozen return source')
    rows=[r for p in paths for r in read(p.with_suffix('.json'))['samples_by_game']]
    existing={r['episode'] for r in rows if r['side']==0}
    mates={(r['episode'],tuple(r['hp'][::-1]),r['validation']) for r in rows
           if r['side']==1 and r['human'] and r['episode'] not in existing}
    seen=set()
    for row in meta['samples_by_game']:
        require(row['side']==0 and not row['human'] and not row.get('actor_input',False)
                and row['episode'] not in seen
                and (row['episode'],tuple(row['hp']),row['validation']) in mates,
                'unmatched opponent for frozen host')
        seen.add(row['episode'])
    require(len(seen)==meta['games'] and bool(seen),'invalid frozen game count')
    with np.load(f,allow_pickle=False) as data:
        require(len(data['side'])>0 and (data['side']==0).all() and not data['human'].any()
                and (data['origin']=='human_exam_host').all(),'frozen rows cannot query actor')
    return [*paths,f]
