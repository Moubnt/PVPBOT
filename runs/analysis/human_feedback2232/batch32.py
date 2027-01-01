"""Full native reward timelines for both observers. No hit/whiff selection. All I/O offline."""
from source32 import *
from returns26 import estimate
import health_check as hc
from project32 import convert
from inspect32 import games,anim,tool
from collections import defaultdict
import math
OUT=T/'batches'
def free(m):return (m[:,:9].sum(1)>1)|(m[:,9:12].sum(1)>1)|(m[:,12:].sum(1)>1)
def bonus(ep):return dict(win=1,loss=-1,simultaneous_death=0)[ep['outcome']]
def batch(v,i,who,seq,x,a,m,j,rb,lp=None,kind=None,mass=None):
    assert len(j)>0 and np.all(np.diff(j)>0) and np.all(np.diff(seq)>0)
    a=a.astype('int64');m=m.astype(bool)
    assert x.shape==(len(j),8822) and a.shape==(len(j),3) and m.shape==(len(j),28)
    assert (m[np.arange(len(a))[:,None],a+np.array([0,9,12])]).all()
    assert free(m).all() and not (a[:,2]==12).any()
    assert np.isfinite(x).all() and len(rb.advantages)==len(seq)
    path=OUT/f'{tag(v)}_{i}_{who}.npz'
    data=dict(x=x,a=a,m=m,seq=seq,j=j,v=rb.values[:,0],r=rb.rewards[:,0],adv=rb.advantages[:,0],ret=rb.returns[:,0])
    data.update(partial=np.zeros(len(j),int) if kind is None else kind,mass=np.zeros(len(j)) if mass is None else mass)
    if lp is not None:data.update(logged_lp=lp)
    np.savez_compressed(path,**data)
    return dict(name=path.name,sha=sha(path),side=who,steps=len(seq),n=len(a),tactics=dict(Counter(map(int,a[:,2]))),
                nonzero=int(np.count_nonzero(rb.rewards)),total=float(np.sum(rb.rewards,dtype=float)))
def host(v,i,ep,tt,pars,idx):
    assert len(tt)==ep['steps'] and tt[-1]['outcome']==ep['outcome'] and tt[-1]['terminated'] and not tt[-1]['terminal_hp_incomplete']
    assert not any(t['terminated'] for t in tt[:-1])
    for k,t in enumerate(tt):
        assert t['before']['episode_id']==ep['episode_id']==t['after']['episode_id']
        assert t['trainable'] and not t['truncated'] and not t['interruption_reason']
        assert t['before']['sample_id']==t['action']['from_sample_id']
        assert not k or tt[k-1]['after']['sample_id']==t['before']['sample_id']
        assert t['action']['policy_version']==BASE and t['action']['sampled_action'][2]!=12
    costs=sum(ep[k+'_cost_total'] for k in ('turn_stumble','roll_request','rolling_roll_request','frame_wait','guard_break','combat_preference'))
    hp=(ep['damage_dealt']-ep['damage_taken'])/2612
    expected=hp+bonus(ep)+ep['damage_reward_shaping_adjustment_total']-costs
    assert abs(math.fsum(y['reward'] for y in tt)-expected)<1e-6
    rb=estimate(ep,tt,pars)
    act=[t['action']for t in tt]
    seq=np.array([int(t['from_sample_id'].split(':')[-1])for t in act])
    path=T/'replay'/tag(v)/f'g{i}.npz'
    proof=idx['games'][i-1]
    assert proof['digest']==sha(path) and proof['episode']==ep['episode_id']
    with np.load(path,allow_pickle=False)as z:
        x,a,m=[z[k] for k in ('x','a','m')]
        j=np.searchsorted(seq,z['seq'])
        assert np.array_equal(seq[j],z['seq'])and np.array_equal(np.array([t['sampled_action']for t in act])[j],a)
        assert np.array_equal(np.array([t['actual_mask']for t in act])[j],m)
        keep=free(m)&~z['approx']
        result=batch(v,i,'host',seq,x[keep],a[keep],m[keep],j[keep],rb,np.array([act[k]['log_probability'] for k in j[keep]]),mass=z['mass'][keep])
        result.update(journal=idx['data']['transitions.jsonl'],raw=proof['digest'],adjustment=ep['damage_reward_shaping_adjustment_total'],costs=costs,exact=int((~z['approx']).sum()))
        return result

AIR={10202000,10202010,10202011,10202020,10202021,10202030,27033030,27033040,27033050,27033070,27033071,
     27033230,27033240,27033250,27033270,27033271}
def keep_player(meta,samples,bad,uncertain,buffer):
    seq=meta['sequence']; row=samples[seq]; a=meta['action']
    assert meta['source_observation_end']==row['read_ended']and row['input']['human_round']==meta['round']
    if seq in bad:return 'cadence_or_gap'
    if seq in uncertain:return 'unresolved_space'
    if anim(row) in AIR or row['slots'][0].get('jump_lower_body_iframe_action_flag'):return 'airborne'
    if a[2]==0:return 'awaiting_animation' if seq in buffer else None
    pf=meta['proof'];ev=pf['event']
    assert ev['injected']is False and 0<=ev['at']-row['read_ended']<=.05
    assert ev['round']==meta['round']and ev['phase']=='human_combat'
    if a[2]==11:
        assert 'guard'in meta['physical_held'] and ev['message']==517
        return None
    onset=pf['confirmation_sequence']
    if onset is None or onset not in samples:return 'unconfirmed'
    assert samples[onset]['read_ended']>=ev['at'] and onset>seq
    assert anim(samples[onset])==pf['actual_animation']
    if pf['actual_animation'] in AIR:return 'jump_attack'
    expected={1:tool.ROLL,2:tool.LIGHT,3:{27032210},6:tool.FAMILIES['skill']}
    if anim(samples[onset]) not in expected.get(a[2],set()):return 'unmapped'
    if any(k not in samples or samples[k].get('external_gap')for k in range(seq,onset+1)):return 'confirmation_gap'
    if any(anim(samples[k])in AIR for k in range(seq,onset+1)):return 'airborne'
    return None
def peer(v,i,ep,history,rr,edges,pars,part,bad,uncertain):
    me=hc.tally(history['self'],ep['outcome']!='loss')
    them=hc.tally(history['enemy'],ep['outcome']!='win')
    assert me['damage']==ep['damage_dealt'] and them['damage']==ep['damage_taken']
    assert len(rr)>0 and all(r['input']['human_input_events_are_authoritative'] for r in rr)
    first=rr[0]['sequence']; end=max([rr[-1]['sequence']]+[x[0] for x in me['events']+them['events']])
    # Each delta belongs to the transition ending at its local observation.
    seq=np.arange(first,end,dtype=int)
    r=np.zeros(len(seq),float)
    events=[]
    for side,ledger,sign in [('own',me,-1),('opponent',them,1)]:
        hits=[(s,u-w,'observed')for s,u,w in ledger['events']if u>w]
        if ledger.get('terminal_adjustment'):hits.append((ledger['respawn_at'],ledger['terminal_adjustment'],'terminal_balance'))
        assert sum(d for _,d,_ in hits)==ledger['damage']
        for step,damage,source in hits:
            assert first<step<=end
            r[step-first-1]+=sign*damage/2612
            events.append([step,side,damage,source])
    r[-1]-=bonus(ep)
    assert abs(r.sum()-((them['damage']-me['damage'])/2612-bonus(ep)))<1e-6
    physical=T/'physical'/tag(v)
    with np.load(physical/f'value{i}.npz') as f:
        val=np.zeros(len(seq),float);val[f['seq']-first]=f['value']
        assert np.all(np.diff(f['seq'])>0) and min(f['seq'])>=first and max(f['seq'])<end
        covered=set(f['seq'])
    # Full Monte Carlo player returns. The actor critic is used only as the baseline
    # at the exact state, never for bootstrapping a missing peer observation.
    rb=estimate(ep,[dict(reward=y,action=dict(value_estimate=z))for y,z in zip(r,val,strict=True)],dict(pars,gae_lambda=1.))
    samples={x['sequence']:x for x in rr}
    with patch.dict(tool.FAMILIES,{'heavy':tool.HEAVY|{27033240},'light':tool.LIGHT|{27033030,27033040,27033050}}):
        _,pfs,_=tool.labels_for(rr,edges)
    buf=set()
    for k,pf in pfs.items():
        conf=pf.get('confirmation_sequence')
        if conf:buf.update(range(rr[k]['sequence']+1,conf))
    labels,x,a,m=part
    take=[];xx=[];exclude=Counter();proofs=[]
    for z,meta in enumerate(labels):
        if meta['round']!=i:continue
        q=meta['sequence']
        assert q in covered and a[z].tolist()==meta['action'] and not m[z,24]
        why=keep_player(meta,samples,bad,uncertain,buf)
        if why is None and not free(m[z:z+1])[0]:why='no_choice'
        if why:exclude[why]+=1;continue
        xx.append(z);take.append(q-first)
        if meta['proof']:
            pf=meta['proof'];proofs.append([q,meta['action'],tool.physical_edge(pf['event'])[0],pf['actual_animation'],pf['confirmation_sequence']])
    ns,xh,ah,mh,partial,summary=convert(i,labels,x,a,m,xx,covered)
    result=batch(v,i,'human',seq,xh,ah,mh,ns-first,rb,kind=partial)
    result.update(mapping=summary,projection=sha(T/'projection'/f'{i}.json'))
    result.update(original_actions=proofs,excluded=dict(exclude),damage=events,enemy_recovery=them['recovery'],own_recovery=me['recovery'])
    return result

def build():
    OUT.mkdir(exist_ok=True)
    assert __debug__
    m,_,_=get()
    pars=dict(gamma=m.gamma,gae_lambda=m.gae_lambda);comp=None
    del m
    reports=[];sources={}
    for v in VERSIONS:
        log,eps=trial(v)
        physical=T/'physical'/tag(v)
        idx=read(T/'replay'/tag(v)/'index.json')
        assert idx['source']==bind.actor(BASE)[1] and all(sha(log/k)==d for k,d in idx['data'].items())
        rec=read(physical/'receipt.json')
        assert rec['actor']==BASE and all(sha(ROOT/k)==d for k,d in rec['files'].items())
        sources[str(v)]=dict(profile=idx['source'],code=idx['code'],files=idx['data'],physical=sha(physical/'receipt.json'))
        raw=hc.extract(log/'human_partner/samples.jsonl','opponent')
        tt=defaultdict(list)
        for r in rows(log/'transitions.jsonl'):
            if r['event']=='episode_baseline':
                if comp is None:comp=r['reward_config']
                assert comp==r['reward_config']
            if r['event']=='transition' and r['before']['episode_id']in {e['episode_id']for e in eps}:tt[r['before']['episode_id']].append(r)
        assert len(tt)==len(eps)==len(raw)
        audit=read(physical/'audit.json')
        errs=read(physical/'bad.json')
        bad={k+j for k,msg in errs for j in range(17)}
        for x in audit['excluded']:
            if x['reason'].startswith(('ExternalInterruption','ValueError','AttributeError','RuntimeError')):bad.update(range(x['sequence'],x['sequence']+17))
        uncertain={x['sequence']for x in audit['excluded']if x['reason']=='ambiguous_Space_not_confirmed_Roll'}
        full={}
        for split in ('train','validation'):
            d=physical/split
            with np.load(d/'dataset.npz',allow_pickle=False)as z:
                full[split]=[read(d/'source_rows.json'),z['obs'],z['actions'],z['masks'].astype(bool)]
        with patch.dict(tool.KEYS,{'vk_37':'heavy','vk_39':'skill'}):
            for i,rr,edges in games(log):
                if i>len(eps):assert v==1 and i==4;continue
                ep=eps[i-1];eid=ep['episode_id']
                a=host(v,i,ep,tt[eid],pars,idx)
                b=peer(v,i,ep,raw[i-1],rr,edges,pars,full['train' if i<len(eps) else 'validation'],bad,uncertain)
                reports.append(dict(group=tag(v),episode=eid,version=BASE,local=i,result=ep['outcome'],dealt=int(ep['damage_dealt']),taken=int(ep['damage_taken']),host=a,human=b))
                print(v,i,a['n'],b['n'],b['tactics'],flush=True)
        del full,tt
    assert len({r['episode']for r in reports})==12
    write(T/'batch.json',dict(sources=sources,episodes=reports,config=comp,settings=pars,player_lambda=1.,mapper=sha(T/'project32.py'),evidence=sha(T/'evidence.json'),builder=sha(__file__),estimator=sha(C/'returns26.py')))
if __name__=='__main__':build()
