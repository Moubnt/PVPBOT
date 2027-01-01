"""Synthetic local-clock tests. No game, node or saved practice data required."""
import json
import numpy as np
import pytest

from scripts.desk.human_legality import _audit_round, _crosses, _edges, _valid_source, filter_human, sha


def row(i, animation=10020210):
    t=i/32
    slots=[dict(animation_clock_observed=True,animation_elapsed_seconds=t,
                animation_internal_id=animation,local_id=j+1,valid=True,hp=100,max_hp=100,
                facing_x=1.,facing_z=0.,position_x=float(j),position_y=0.,position_z=0.,
                sample_ended=t) for j in range(2)]
    return dict(sequence=i,read_ended=t,slots=slots,input=dict(
        human_round=1,human_capture_phase='human_combat',control_owner='human'))


def key(i,vk,down=True):
    return dict(round=1,at=i/32+.001,phase='human_combat',kind='keyboard',message=256 if down else 257,
                vk=vk,injected=False)


def test_horizons_stop_at_disallowed_action_not_after_it():
    times=np.arange(100)/32
    bad=np.zeros(len(times),bool)
    bad[32]=True
    assert _crosses(times,bad,np.array([0,16,32,33])).tolist()==[
        [False,True,True],[True,True,True],[True,True,True],[False,False,False]]


@pytest.mark.parametrize('anim,source,direction,valid',[
    (27033050,10202030,3,True), (27033050,10020210,1,False),
    (27032200,10020210,5,True), (27032200,10020210,3,False),
    (27032210,10020210,8,True), (27032500,10020210,1,False)])
def test_jump_and_forward_run_sources(anim,source,direction,valid):
    m=np.ones(28,bool)
    tactic=3 if anim in (27032210,27032500) else 2
    assert bool(_valid_source(row(1,source),[direction,0,tactic],m,anim))==valid
    m[12+tactic]=False
    assert not _valid_source(row(1,source),[direction,0,tactic],m,anim)


def test_misdirected_jump():
    r=row(1,10202030)
    r['slots'][0]['facing_x']=-1.
    assert not _valid_source(r,[1,0,2],np.ones(28,bool),27033050)


def test_failed_roll_and_legal_backrun():
    rows=[row(i,27111 if 10<=i<17 else 10020210) for i in range(30)]
    press=key(7,32)
    edges=_edges([key(0,32),key(3,32,False),press,key(8,32,False)])[1]
    proof=dict(actual_animation=27111,confirmation_sequence=10,event=press)
    label=dict(action=[3,0,1],proof=proof,source_observation_end=7/32)
    mask=np.ones(28,bool)
    bad=_audit_round(rows,edges,{7:(label,mask)})[2]
    assert not bad.any()
    mask[13]=False
    bad=_audit_round(rows,edges,{7:(label,mask)})[2]
    assert bad[7:17].all() and not bad[:7].any() and not bad[17:].any()


def test_unsupported_press_interrupted_without_animation():
    rows=[row(i) for i in range(20)]
    events=[key(3,37),key(4,37),key(6,37,False),key(8,39),key(9,39,False)]
    details=[]
    bad=_audit_round(rows,_edges(events)[1],{},details)[2]
    assert np.flatnonzero(bad).tolist()==[3,4,5,6,8,9]
    assert [d['physical_at'] for d in details]==[events[0]['at'],events[3]['at']]


def test_realistic_pair_keeps_host_side_and_censors_standing_heavy(tmp_path):
    def write(rel,x):
        p=tmp_path/rel
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_text(json.dumps(x) if p.suffix=='.json' else ''.join(
            json.dumps(q)+'\n' for q in x),encoding='utf8')
    write('outcome_fit/pair.json',dict(rows=3,windows_seconds=[.5,1,2],
        samples_by_game=[dict(game_id=0,episode='r:D_pvp:1',side=1,choices=2)]))
    write('human_partner/samples.jsonl',[row(i,27032500 if 26<=i<=40 else 10020210)
                                       for i in range(125)])
    write('human_partner/human_inputs.jsonl',[key(24,37),key(27,37,False)])
    labels=[dict(round=1,sequence=i,source_observation_end=i/32,action=[3,0,0]) for i in [0,41]]
    write('outcome_labels/train/source_rows.json',labels)
    masks=np.ones((3,28),bool)
    actions=np.array([[3,0,0]]*3)
    npz=tmp_path/'outcome_labels/train/dataset.npz'
    np.savez(npz,masks=masks[1:],actions=actions[1:])
    write('outcome_labels/train/manifest.json',dict(dataset_sha256=sha(npz)))
    arrays=dict(valid=np.ones((3,3),bool),damage=np.ones((3,3,2)),masks=masks,actions=actions,
                side=np.array([0,1,1]),human=np.array([False,True,True]),
                game_id=np.zeros(3,int),sequence=np.array([0,0,41]))
    result=filter_human(tmp_path,arrays)
    assert result['rejected']['standing_heavy']==1
    assert arrays['valid'].tolist()==[[True]*3,[True,False,False],[True]*3]
    assert np.all(arrays['damage'][1,1:]==0)
    assert np.all(arrays['damage'][[0,2]]==1)
