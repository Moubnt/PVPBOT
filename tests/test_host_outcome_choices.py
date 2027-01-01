import numpy as np
from scripts.desk.host_outcome_choices import select


def batch():
    mask=np.ones((4,28),bool)
    mask[0,13]=False
    return dict(side=np.array([0,0,0,1]),human=np.array([False,False,False,True]),
        origin=np.array(['host_decision']*3+['physical_edge']),game_id=np.arange(4),
        validation=np.array([False,False,True,False]),sequence=np.arange(4)+5,
        actions=np.array([[0,0,2]]*4),masks=mask,hp=np.array([[2612,2887]]*4),
        damage=np.array([[[0.,.1]]*3,[[.1,0.]]*3,[[0.,.1]]*3,[[0.,.1]]*3]),
        valid=np.ones((4,3),bool))


def threat(r=1):
    return dict(valid=True,round=r,first_sequence=r+3,host_attack_sequences=[r+4],
                roll_chosen_sequences=[],kind='attacked_no_roll_window_hit',damage=330,
                damage_dealt=0)


def test_never_assigns_a_roll_to_a_lost_attack():
    items=select(batch(),[],[threat(r) for r in range(1,5)])
    assert len(items)==1 and items[0]['net']<0 and items[0]['action']==[0,0,2]
    assert not items[0]['roll_open']


def test_one_attack_is_counted_once_even_against_a_running_heavy():
    e=dict(round=1,first_sequence=7,decision_sequence=5,kind='startup_interrupted',
           valid=True,net=-.1)
    successful=dict(e,round=2,decision_sequence=6,kind='clean_hit',net=.11)
    items=select(batch(),[e,successful],[threat()])
    assert [x['kind'] for x in items]==['startup_interrupted','clean_hit']
    assert items[0]['net']<0<items[1]['net']


def test_reversed_exchange_forced_actions_and_unreliable_events_are_excluded():
    d=batch()
    d['damage'][0,2]=[.2,.1]
    assert not select(d,[],[threat()])
    d=batch()
    d['masks'][0,12:]=False
    d['masks'][0,14]=True
    assert not select(d,[],[threat()])
    assert not select(batch(),[],[dict(threat(),valid=False)])
    assert not select(batch(),[],[dict(threat(),damage=0)])


def test_old_host_choices_do_not_hide_newly_verified_hits(tmp_path, monkeypatch):
    import json
    from scripts.desk import host_outcome_choices as hc

    data = batch()
    data['obs'] = np.zeros((4, 2), np.float32)
    path = tmp_path / 'evidence.npz'
    np.savez(path, **data)
    path.with_suffix('.json').write_text(json.dumps({'run': 'match'}), encoding='utf8')
    cache = tmp_path / 'cache'
    cache.mkdir()
    legacy = cache / (hc.sha(path) + '.json')
    legacy.write_text('{"decisions":[]}', encoding='utf8')
    called = []
    def risks(run):
        called.append(run)
        return [dict(round=2, first_sequence=7, decision_sequence=6,
                     kind='clean_hit', valid=True, net=.11)]
    monkeypatch.setattr(hc, 'risks', risks)
    monkeypatch.setattr(hc, 'threats', lambda run: [])
    for revision in ('first', 'first', 'revised'):
        monkeypatch.setattr(hc, '_selection_revision', lambda: revision)
        hc.build([path], tmp_path, cache=cache)
        report = hc.read(tmp_path / 'host_choices.json')['sources'][0]
        assert report['selector'] == revision
        assert report['decisions'][0]['net'] > 0
    assert len(called) == 2
    assert hc.read(legacy) == {'decisions': []}
