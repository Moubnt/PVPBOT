"""Holdout separation and bounded auxiliary policy comparisons."""
import json
import numpy as np
import pytest
from scripts.desk import outcome_estimates as oe
from scripts.desk.outcome_candidate import supported_advantages


def test_earlier_movement_replaces_one_scored_choice_and_obeys_legality(tmp_path):
    from scripts.desk.human_transfer import _earlier_movement, sha
    source=tmp_path/'source'
    source.write_bytes(b'one-human-game')
    digest=sha(source)
    file=tmp_path/(digest+'.npz')
    base=dict(actions=np.array([[3,1,0]]),obs=np.array([[0.]]),
              games=np.array([9]),anchors=np.array([105]),kinds=np.array(['run_out'],dtype='U20'),
              net=np.array([.17]),masks=np.ones((1,16),dtype=bool))
    earlier=dict(base,kinds=np.array(['prepare_out']),net=np.array([.11]),obs=np.array([[1.]]))
    def replace(batch, **changes):
        np.savez(file,**{**earlier,**changes})
        rec=dict(game_id=9,anchor=105,source='run_out',kind='prepare_out',action=[3,1,0],sequence=91,previous=99)
        file.with_suffix('.json').write_text(json.dumps(dict(source=digest,sha=sha(file),rows=[rec])))
        return _earlier_movement(batch,source,tmp_path)
    masked=base['masks'].copy()
    masked[0,3]=False
    with pytest.raises(ValueError,match='invalid movement lead'):
        replace(base,masks=masked)
    with pytest.raises(ValueError,match='invalid movement lead'):
        replace(base,net=np.array([.3]))
    assert replace(base)==1
    assert base['kinds'].tolist()==['prepare_out']
    assert base['obs'].tolist()==[[1.]]
    assert base['net'].tolist()==[.11]
    with pytest.raises(ValueError,match='ambiguous movement lead'):
        replace(base)


def test_balance_archive_scales_without_touching_accumulated_grad():
    import torch
    from scripts.desk.outcome_candidate import balance_exchange_sources
    w = torch.nn.Parameter(torch.tensor([0., 0.]))
    w.grad = torch.tensor([1., 2.])
    saved = w.grad.clone()
    result = balance_exchange_sources([w], lambda: (w[0]*2, None), lambda: (w[1]*8, None))
    assert result['host_weight'] == pytest.approx(.8)
    assert result['human_weight'] == pytest.approx(.2)
    softer = balance_exchange_sources([w], lambda: (w[0]*2, None), lambda: (w[1]*8, None), .5)
    assert softer['host_weight'] == pytest.approx(2/3)
    assert torch.equal(w.grad, saved)
    with pytest.raises(ValueError):
        balance_exchange_sources([w], lambda: (w[0]*0, None), lambda: (w[1]*8, None))


def test_contested_choices_and_out_of_support_actions_do_not_move():
    q1=np.zeros((2,11,3))
    q2=q1.copy()
    q1[:,[0,1,2,3],:]=np.array([3.,1.,-2.,-1.])[None,:,None]
    q2[:,[0,1,2,3],:]=np.array([4.,-1.,-3.,-2.])[None,:,None]
    c=np.ones_like(q1)
    c[:,3,:]=.01
    acts=np.tile([0,1,2,3,10],(2,1))
    out=supported_advantages(q1,q2,c,acts)
    np.testing.assert_allclose(out.sum(1),0,atol=1e-8)
    assert np.all(out[:,0]>0) and np.all(out[:,2]<0)
    assert (out[:,[1,3,4]]==0).all()
    assert (supported_advantages(q1,-q1,c,acts)==0).all()
    assert (supported_advantages(q1,q1,c,np.zeros_like(acts))==0).all()


def test_motion_classes_preserve_meaning():
    actions=np.array([[0,0,0],[1,1,0],[3,1,0],[7,0,0],[5,2,0],[0,0,1],
                      [0,0,2],[0,0,3],[0,0,4],[0,0,6]])
    out=oe.action_classes(actions,np.ones(len(actions),bool))
    assert out.tolist()==[0,4,6,6,1,7,8,9,9,10]


def test_preference_and_estimated_exchange_scales_are_separate():
    import torch
    from scripts.desk.outcome_candidate import mix_preferences
    w=torch.nn.Parameter(torch.tensor([0.,0.]))
    w.grad=torch.tensor([2.,0.])
    before=w.detach().clone()
    preference=torch.tensor([30.,-40.])
    proof=mix_preferences([w],lambda:((w*preference).sum(),None))
    assert proof['gradient_cosine']==pytest.approx(-.6)
    assert proof['relative_scale']==pytest.approx(.04)
    assert torch.equal(before,w.detach())
    assert w.grad[0]>0 and (w.grad*preference).sum()<0


def test_no_gain_if_preference_unavailable():
    import torch
    from scripts.desk.outcome_candidate import mix_preferences
    w=torch.nn.Parameter(torch.tensor([0.]))
    w.grad=torch.ones_like(w)
    with pytest.raises(ValueError,match='no admissible'):
        mix_preferences([w],lambda:(0.*w.sum(),None))


def sample(folder,side,validation):
    name=folder/f'{side}_{validation}.npz'
    game=side+50
    np.savez(name,game_id=[game],obs=np.zeros((1,10)),actions=np.zeros((1,3),int),
             masks=np.ones((1,28)),human=np.zeros(1,bool),origin=['frozen_decision'],
             hp=[[2612,2887]],validation=[validation],damage=np.zeros((1,3,2)),
             valid=np.ones((1,3),bool),side=[side])
    meta=dict(sha256=oe.sha(name),damage_columns=['dealt_fraction','taken_fraction'],
              samples_by_game=[dict(game_id=game,choices=1,episode='same_game',side=side,validation=validation)])
    name.with_suffix('.json').write_text(json.dumps(meta))
    return name


def test_two_local_exports_share_exactly_one_game(tmp_path,monkeypatch):
    monkeypatch.setattr(oe,'encode_state',lambda obs,*a:obs)
    p=sample(tmp_path,0,False)
    q=sample(tmp_path,1,False)
    assert oe.dataset([p,q],{})['game_id'].tolist()==[0,0]
    with pytest.raises(ValueError,match='duplicate'):
        oe.dataset([p,p],{})
    with pytest.raises(ValueError,match='holdout'):
        oe.dataset([p,sample(tmp_path,1,True)],{})
    with p.open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='integrity'):
        oe.dataset([p,q],{})


def test_outcome_archive_reverses_damage_and_health_only_for_matching_games():
    from scripts.desk.experience_archive import crosscheck
    x=dict(side=0,episode='real',hp=[2612,2887],expected=[510,352],totals=[510,352],terminal_verified=True,validation=True)
    y=dict(x,side=1,expected=[352,510],totals=[352,510],hp=[2887,2612])
    record=lambda row:dict(samples_by_game=[row])
    assert crosscheck(record(x),record(y))==0
    assert crosscheck(record(x),record(dict(y,terminal_verified=False,totals=[352,509])))==1
    for change in [dict(episode='other'),dict(hp=x['hp']),dict(expected=x['expected']),
                   dict(validation=False),dict(side=0),dict(totals=[352,509])]:
        with pytest.raises(ValueError):
            crosscheck(record(x),record(dict(y,**change)))
