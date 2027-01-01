from copy import deepcopy
import numpy as np
import pytest
from pvpbot2.coverage_learning import initial_policy,validate_policy,sample,update


def test_context_and_actual_behavior_probability():
    p=initial_policy(['light','heavy']);r=np.random.default_rng(5)
    a=sample(p,'heavy',4.1,r)
    assert a['context']==[1,1] and a['probabilities']==pytest.approx([.75,.125,.125])
    assert a['log_probability']==pytest.approx(np.log(a['probabilities'][a['variant']]))
    assert sample(p,'light',2.,r)['context']==[0,0]
    assert sample(p,'light',5.,r)['context']==[0,2]


def test_rejects_exams_and_duplicate_episodes_before_update():
    p=initial_policy(['light']);c=sample(p,'light',4.,np.random.default_rng(0))
    es=[dict(episode_id=str(i),mode='train',complete=True,boundary_kind='death',opponent_hp_return=.1,choices=[c]) for i in range(12)]
    es[0]['mode']='evaluate'
    with pytest.raises(ValueError,match='invalid/exam'):update(p,es)
    es[0]['mode']='train';es[0]['episode_id']='1'
    with pytest.raises(ValueError,match='duplicate'):update(p,es)


def test_coverage_preparation_preserves_mask_and_balanced_move_plans():
    from types import SimpleNamespace
    from pvpbot2.frame_coverage_opponent import FrameCoverageOpponent
    catalog=dict(plans=[dict(name='first',kind='chain',targets=[123]),dict(name='second',kind='chain',targets=[124])],animation_catalog={})
    policy=initial_policy(['first','second'])
    policy['logits']=np.tile([-100,100,-100],(2,3,1)).tolist()
    c=FrameCoverageOpponent(catalog,policy);events=[];c.reset(seed=4,round_id='r1',emit=events.append)
    c.manager=SimpleNamespace(effective_slot=dict(animation_internal_id=1),idle_ids={1},sprint_proof={})
    c.row=dict(input=dict(held=[]),read_ended=1.)
    b=SimpleNamespace(_distance=lambda row:5.)
    mask=np.zeros(28,dtype=bool);mask[[0,1,9,10,12]]=True
    direction,sprint,tactic=c.choose(b,mask,now=1.)
    assert (direction,sprint,tactic)==(1,1,0)
    mask[1]=False
    assert c.choose(b,mask,now=1.1)==(0,0,0)
    assert len([e for e in events if e['event']=='coverage_learning_choice'])==1
    # Least-attempted plan balancing remains independent of policy preferences.
    first=c.plan['name'];c._finish('test');c.current_distance=5.;c._choose_plan(3.)
    assert c.plan['name']!=first


def test_gpu_updates_only_supported_choices_with_real_return():
    import torch
    if not torch.cuda.is_available():pytest.skip('GPU not available')
    p=initial_policy(['light','heavy']);es=[]
    for i in range(12):
        c=sample(p,'light',4.,np.random.default_rng(i));c['variant']=1 if i%2 else 2
        c['log_probability']=float(np.log(c['probabilities'][c['variant']]))
        es.append(dict(episode_id=str(i),mode='train',complete=True,boundary_kind='death',opponent_hp_return=1. if i%2 else -1.,choices=[c]))
    old=deepcopy(p);n,opt,proof=update(p,es)
    assert p==old and n['version']==1 and proof['optimizer_steps']==1
    assert n['logits'][0][1][1]>p['logits'][0][1][1]
    assert n['logits'][0][1][2]<p['logits'][0][1][2]
    assert n['logits'][1]==p['logits'][1] or np.allclose(n['logits'][1],p['logits'][1])
    es[0]['choices'][0]['probabilities']=[.3,.3,.4]
    with pytest.raises(ValueError,match='behavior probabilities'):update(p,es)


@pytest.mark.parametrize('terminal_split', [False, True])
def test_collection_uses_complete_training_receipts_and_mirrored_damage(tmp_path, terminal_split):
    from scripts.coverage_learning_update import collect,write
    import json
    def jl(name,items):
        p=tmp_path/name;p.write_text(''.join(json.dumps(x)+'\n' for x in items));return p
    p=initial_policy(['light']);manifest={'coverage_learning':p}
    write(tmp_path/'run_summary.json',dict(training_batches=[dict(rollout=dict(optimizer_completed=True),recent_collector_events=[dict(event='collection_begin',at=10),dict(event='collection_closed_at_boundary',at=25)])]))
    episodes=[dict(episode_id='train',opponent_style='frame_coverage_v1',final_receipt_id='ok',boundary_kind='death',started_at=11,ended_at=20,damage_taken=30,damage_dealt=60),dict(episode_id='exam',opponent_style='frame_coverage_v1',final_receipt_id='ok2',boundary_kind='death',started_at=30,ended_at=40,damage_taken=0,damage_dealt=100)]
    jl('episodes.jsonl',episodes)
    jl('events.jsonl',[dict(event='start_commit_dispatched',start_barrier=dict(trial_id=e['episode_id'],peer_arm_proof=dict(run_id='run',round_id=i+1))) for i,e in enumerate(episodes)])
    choice=sample(p,'light',4.,np.random.default_rng(3))
    private=jl('private.jsonl',[dict(event='coverage_learning_choice',round_id='run:opponent:'+str(i),**choice) for i in (1,2)])
    hp=[dict(kind='damage',scope='combat',actor='self',amount=30,max_hp=100,event_sequence=1,interval_end=15),dict(kind='damage',scope='combat',actor='enemy',amount=60,max_hp=200,event_sequence=2,interval_end=16),dict(kind='healing',scope='combat',actor='self',amount=40,max_hp=100,event_sequence=3,interval_end=17)]
    if terminal_split:
        hp[1].update(amount=59,source='hp_micro',interval_start=15)
        terminal=dict(hp[1],amount=1,source='terminal_settlement',interval_start=16,
                      proof={'settlement_id':'train:stream:2:enemy:pending'})
        hp.extend([terminal,deepcopy(terminal)])
    jl('transitions.jsonl',[dict(event='transition',before=dict(episode_id='train'),trainable=True,hp_events=hp)])
    d=collect(tmp_path,private,manifest)
    assert len(d['episodes'])==1 and d['episodes'][0]['episode_id']=='train'
    assert d['episodes'][0]['opponent_hp_return']==pytest.approx(0.)
    if terminal_split:
        hp.append(dict(terminal,amount=2))
        jl('transitions.jsonl',[dict(event='transition',before=dict(episode_id='train'),trainable=True,hp_events=hp)])
        with pytest.raises(ValueError,match='conflicting coverage HP event receipt'):
            collect(tmp_path,private,manifest)
