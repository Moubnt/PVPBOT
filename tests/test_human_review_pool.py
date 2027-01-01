import numpy as np
import pytest

from pvpbot2.training_desk import save
from scripts.desk.human_review_pool import add_exam_returns, review_sources, sha, read


def sample(root, name, sides=(0,1), **changes):
    run=root/'runs/live'/name
    path=run/'outcome_fit/pair.npz'
    path.parent.mkdir(parents=True)
    np.savez(path,side=sides,human=np.array(sides)==1,origin=['human_exam_host']*len(sides))
    rows=[dict(episode=name,side=s,human=bool(s),validation=False,
               hp=[2612,2887][::1 if not s else -1],terminal_verified=True) for s in sides]
    meta=dict(run=str(run),sha256=sha(path),actor_targets=False,ppo_replay=False,
              windows_seconds=[.5,1.,2.],samples_by_game=rows,games=1)
    meta.update(changes)
    save(path.with_suffix('.json'),meta)
    return path


def entry(path):
    return dict(path=str(path),sha=sha(path))


def test_sources_keep_partial_frozen_rows_out_of_preferences(tmp_path):
    prior=sample(tmp_path,'prior')
    fresh=sample(tmp_path,'frozen',(1,))
    extra=sample(tmp_path,'separate',(0,))
    latest=sample(tmp_path,'latest')
    meta=read(extra.with_suffix('.json'))
    row=meta['samples_by_game'][0]
    row['episode']='frozen'
    save(extra.with_suffix('.json'),meta)
    manifest=tmp_path/'runs/replay.json'
    spec=dict(format=1,history=[entry(prior)],fresh=[entry(fresh)],max_hp=[2612,2887],
              exam_returns=entry(extra))
    save(manifest,spec)
    inputs=review_sources(manifest,[latest],tmp_path,tmp_path)
    assert inputs==[prior,fresh,latest]
    assert add_exam_returns(manifest,inputs,tmp_path)==[*inputs,extra]
    assert len(inputs)==3
    assert read(tmp_path/'review_sources.json')['views']==5
    for game,split in [('prior',False),('unknown',False),('frozen',True)]:
        row.update(episode=game,validation=split)
        save(extra.with_suffix('.json'),meta)
        with pytest.raises(ValueError,match='unmatched'):
            add_exam_returns(manifest,inputs,tmp_path)
    with pytest.raises(ValueError,match='duplicate'):
        review_sources(manifest,[prior],tmp_path,tmp_path)
    with fresh.open('ab') as f:
        f.write(b'x')
    with pytest.raises(ValueError,match='changed'):
        review_sources(manifest,[latest],tmp_path,tmp_path)


@pytest.mark.parametrize('changes',[dict(ppo_replay=True),dict(actor_targets=True),
                                    dict(windows_seconds=[1.,2.,4.])])
def test_wrong_role_or_horizon_rejected(tmp_path,changes):
    run=sample(tmp_path,'run',**changes)
    manifest=tmp_path/'runs/replay.json'
    save(manifest,dict(format=1,history=[],fresh=[],max_hp=[2612,2887]))
    with pytest.raises(ValueError,match='changed'):
        review_sources(manifest,[run],tmp_path,tmp_path)
