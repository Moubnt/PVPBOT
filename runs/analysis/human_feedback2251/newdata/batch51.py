"""Build twelve paired offline episodes. No optimizer, PPO update, game or RPC.

Human side delegates to the archived V2231 functions without a projection.
The host rows use ground actions only and keep the real behavior probabilities.
"""
from data51 import *
from collections import Counter,defaultdict
import math
from runs.analysis.human_feedback2231 import branch, jump_policy as jp

OUT=HERE/'batches'


def emit(v,i,who,seq,x,a,m,j,rb,lp=None,*,mass=None,prior=None):
    a=a.astype('int64')
    m=m.astype(bool)
    assert len(j)>0 and np.all(np.diff(j)>0) and np.all(np.diff(seq)>0)
    assert x.shape==(len(j),8822) and a.shape==(len(j),3) and m.shape==(len(j),28)
    assert m[np.arange(len(a))[:,None],a+np.array([0,9,12])].all()
    assert not (a[:,2]==12).any() and np.isfinite(x).all() and len(rb.advantages)==len(seq)
    mass=np.zeros(len(j)) if mass is None else mass
    prior=mass if prior is None else prior
    assert np.all((mass>=0)&(mass<1)) and np.all((prior>=0)&(prior<1))
    assert np.array_equal(m[:,24],mass>0)
    ground=m.copy()
    ground[:,24]=False
    assert batch.free(ground).all()
    path=OUT/f'{tag(v)}_{i}_{who}.npz'
    data=dict(x=x,a=a,m=m,seq=seq,j=j,v=rb.values[:,0],r=rb.rewards[:,0],
              adv=rb.advantages[:,0],ret=rb.returns[:,0],
              partial=np.zeros(len(j),np.int64),mass=mass,parent_mass=prior)
    if lp is not None:
        assert who=='host' and np.isfinite(lp).all() and len(lp)==len(j)
        data.update(logged_lp=lp)
    assert who=='host' or (lp is None and not np.any(mass))
    np.savez_compressed(path,**data)
    return dict(name=path.name,sha=sha(path),side=who,steps=len(seq),n=len(a),
               tactics=dict(Counter(map(int,a[:,2]))),nonzero=int(np.count_nonzero(rb.rewards)),
               total=float(np.sum(rb.rewards,dtype=float)), partial=0,
               mixed=int(np.count_nonzero(mass)),parent_mixed=int(np.count_nonzero(prior)))


def prior_check(v,log):
    assert v==BASE
    air=set()
    for r in rows(log/'learner/samples.jsonl'):
        u=r['slots'][0]
        if u.get('animation_internal_id') in batch.AIR or u.get('jump_lower_body_iframe_action_flag'):
            air.add(r['sequence'])
    # Preserve the whole jump in the return trajectory. The two ticks after
    # accepting jump and before the first airborne observation cannot be
    # labelled as independent ground locomotion demonstrations.
    intent={int(x['before']['sample_id'].rsplit(':',1)[1]) for x in rows(log/'transitions.jsonl')
            if x['event']=='transition' and x['action']['sampled_action'][2]==12}
    waiting=set()
    for n in intent:
        onset=next(f for f in range(n,n+10) if f in air)
        waiting.update(range(n+1,onset))
    # Landing animation can overlap the first apparent ground frames.
    landing={r['sequence']for r in rows(log/'learner/samples.jsonl') if r['slots'][0].get('animation_internal_id')==10202126}
    waiting.update(n for n in landing if any(0<=n-u<45 for u in intent))
    assert all(any(0<=y-n<10 for y in air)for n in intent)
    replay=read(HERE/'replay'/tag(v)/'turn_replay.json')
    # In V2250 the separate, frozen post-roll adapter did take over twice.
    # Audit every stage and remove the pinned actions. A walk confirmation
    # without a demonstrated choice restores the ordinary policy immediately.
    aa,bb=replay['archive'],replay['replay']
    assert len(aa)==len(bb)==8
    for a,b in zip(aa,bb,strict=True):
        for k in ('sample_id','event','direction','stage','action','draw','original_mask','demonstrated_choice','light_allowed'):
            assert a.get(k)==b.get(k),(a,b)
    for start in (0,4):
        seq=aa[start:start+4]
        assert [e['event'] for e in seq]==['post_roll_distribution','post_roll_started','post_roll_release','post_roll_walk_confirmed']
        assert len({e['sample_id'].rsplit(':',1)[0] for e in seq})==1
        entry,press,release,end=[int(e['sample_id'].rsplit(':',1)[1]) for e in seq]
        assert entry==press<release<end and seq[0]['stage']=='entry'
        assert all(e['direction']==seq[0]['action'] for e in seq[1:])
        assert seq[3]['demonstrated_choice'] is None
        waiting.update(range(entry,end))
    return {},waiting,air


def host(v,i,ep,tt,pars,idx,folder,mix):
    assert len(tt)==ep['steps'] and tt[-1]['outcome']==ep['outcome'] and tt[-1]['terminated']
    assert not tt[-1]['terminal_hp_incomplete'] and not any(t['terminated'] for t in tt[:-1])
    for k,t in enumerate(tt):
        assert t['before']['episode_id']==ep['episode_id']==t['after']['episode_id']
        assert t['trainable'] and not t['truncated'] and not t['interruption_reason']
        assert t['before']['sample_id']==t['action']['from_sample_id']
        assert not k or tt[k-1]['after']['sample_id']==t['before']['sample_id']
        assert t['action']['policy_version']==v
    costs=sum(ep[k+'_cost_total'] for k in (
        'turn_stumble','roll_request','rolling_roll_request','frame_wait','guard_break','combat_preference'))
    hp=(ep['damage_dealt']-ep['damage_taken'])/2612
    expected=hp+batch.bonus(ep)+ep['damage_reward_shaping_adjustment_total']-costs
    assert abs(math.fsum(y['reward'] for y in tt)-expected)<1e-6
    rb=batch.estimate(ep,tt,pars)
    act=[t['action'] for t in tt]
    seq=np.array([int(t['from_sample_id'].split(':')[-1]) for t in act])
    path=folder/f'g{i}.npz'
    proof=idx['games'][i-1]
    assert proof['digest']==sha(path) and proof['episode']==ep['episode_id']
    assert proof['audit']==sha(folder/f'g{i}.json')
    inherited,uncertain,air=mix
    with np.load(path,allow_pickle=False)as z:
        x,a,m=z['x'],z['a'],z['m']
        n=z['seq']
        j=np.searchsorted(seq,n)
        assert np.array_equal(seq[j],n) and np.array_equal(np.array([t['sampled_action'] for t in act])[j],a)
        assert np.array_equal(np.array([t['actual_mask'] for t in act])[j],m)
        ground=m.copy()
        ground[:,24]=False
        aerial=np.isin(n,list(air))|(a[:,2]==12)
        if 'aerial' in z:
            aerial|=z['aerial']
        keep=batch.free(ground)&~z['approx']&~aerial&~np.isin(n,list(uncertain))
        mass=z['mass']
        prior=mass
        result=emit(v,i,'host',seq,x[keep],a[keep],m[keep],j[keep],rb,
                    np.array([act[k]['log_probability'] for k in j[keep]]),
                    mass=mass[keep],prior=prior[keep])
        result.update(journal=idx['data']['transitions.jsonl'],raw=proof['digest'],
            adjustment=ep['damage_reward_shaping_adjustment_total'],costs=costs,
            exact=int((~z['approx']).sum()),aerial_omitted=int(aerial.sum()),
            jump_selected=sum(t['sampled_action'][2]==12 for t in act),
            verified=proof['verified'],verification_exclusions=proof['counts'])
        return result


def load_physical(folder):
    audit=read(folder/'audit.json')
    errs=read(folder/'bad.json')
    bad={k+j for k,msg in errs for j in range(17)}
    for x in audit['excluded']:
        if x['reason'].startswith(('ExternalInterruption','ValueError','AttributeError','RuntimeError')):
            bad.update(range(x['sequence'],x['sequence']+17))
    uncertain={x['sequence'] for x in audit['excluded'] if x['reason']=='ambiguous_Space_not_confirmed_Roll'}
    # Keep V2231 key mappings intact. Exclude samples with no observable
    # animation on the player side, including a missing landing animation.
    source=T.parents[1]/'live'/(f'human_restart_v{BASE}_'+tag(BASE))/'human_partner/samples.jsonl'
    bad.update(r['sequence'] for r in rows(source) if r['slots'][0].get('animation_internal_id') is None)
    full={}
    for split in ('train','validation'):
        d=folder/split
        with np.load(d/'dataset.npz',allow_pickle=False)as z:
            full[split]=[read(d/'source_rows.json'),z['obs'],z['actions'],z['masks'].astype(bool)]
    return full,bad,uncertain


def check_peer(record,part,ep):
    labels,x,a,m=part
    byseq={q['sequence']:j for j,q in enumerate(labels)}
    with np.load(OUT/record['name'],allow_pickle=False)as z:
        seq=z['seq'][z['j']]
        ix=np.array([byseq[q] for q in seq])
        assert np.array_equal(x[ix],z['x']) and np.array_equal(a[ix],z['a'])
        assert np.array_equal(m[ix],z['m']) and not z['partial'].any()
        assert 'logged_lp' not in z and not z['mass'].any()
        assert not np.isin(z['a'][:,2],[10,12]).any()
        assert abs(z['r'].sum(dtype=float)-((ep['damage_taken']-ep['damage_dealt'])/2612-batch.bonus(ep)))<1e-5
        record['legacy_verified_rows']=len(ix)
    assert sum(d for s,who,d,kind in record['damage'] if who=='own')==ep['damage_dealt']
    assert sum(d for s,who,d,kind in record['damage'] if who=='opponent')==ep['damage_taken']



def isolate_post_terminal(raw,tt,log):
    """Reject additional damage on a respawned character; validate peer ledger separately."""
    extra=[(eid,t['before']['sample_id'],x) for eid,group in tt.items() for t in group
           for x in t['hp_events'] if x['kind']=='damage' and x['scope']=='post_terminal']
    assert not extra,extra
    return []

def ledger(record,ep,ts):
    path=OUT/record['name']
    with np.load(path,allow_pickle=False) as f: box=dict(f)
    seq=box['seq']
    if record['side']=='host':
        assert len(seq)==len(ts)
        hits=[]
        for i,t in enumerate(ts):
            assert int(t['before']['sample_id'].split(':')[-1])==seq[i]
            for h in t['hp_events']:
                if h['kind']=='damage' and h['scope']=='combat':
                    assert h['actor'] in ('self','enemy')
                    hits.append([int(t['after']['sample_id'].split(':')[-1]),
                                 'own' if h['actor']=='self' else 'opponent',h['amount'],h['source']])
        record['damage']=hits
        dealt,taken=ep['damage_dealt'],ep['damage_taken']
    else:
        hits=record['damage']
        dealt,taken=ep['damage_taken'],ep['damage_dealt']
    assert sum(d for _,side,d,_ in hits if side=='opponent')==dealt
    assert sum(d for _,side,d,_ in hits if side=='own')==taken
    net=np.zeros(len(seq),np.int64)
    for step,side,damage,source in hits:
        j=int(np.searchsorted(seq,step))-1
        assert 0<=j<len(seq) and damage==int(damage) and damage>0
        if record['side']=='human':assert seq[j]+1==step
        else:assert int(ts[j]['after']['sample_id'].split(':')[-1])==step
        net[j]+=int(damage) if side=='opponent' else -int(damage)
    assert net.sum()==dealt-taken
    if record['side']=='human':
        rewards=net.astype(float)/2612
        rewards[-1]-=batch.bonus(ep)
        assert np.allclose(box['r'],rewards,atol=1e-6,rtol=0)
    np.savez_compressed(path,net_hp=net,**box)
    record['sha']=sha(path)
    record['net_hp']=int(net.sum())

def build():
    OUT.mkdir(exist_ok=True)
    proof=attestation()
    model,_,_=get()
    pars=dict(gamma=model.gamma,gae_lambda=model.gae_lambda)
    del model
    reports=[]
    v=BASE
    log,eps=trial(v)
    physical=HERE/'physical'/tag(v)
    folder=HERE/'replay'/tag(v)
    import time
    end_time=time.monotonic()+900
    while not ((folder/'index.json').exists() and (physical/'receipt.json').exists()):
        assert time.monotonic()<end_time
        time.sleep(1.)
    idx=read(folder/'index.json')
    assert idx['source']==bind.actor(v)[1] and all(sha(log/k)==d for k,d in idx['data'].items())
    assert idx['decoder']==sha(src.s.replay.__file__) and idx['code']==sha(HERE/'host51.py')
    rec=read(physical/'receipt.json')
    assert rec['actor']==BASE and all(sha(ROOT/k)==d for k,d in rec['files'].items())
    mix=prior_check(v,log)
    source=dict(version=v,profile=idx['source'],code=idx['code'],files=idx['data'],signature=idx['signature'],
                physical=sha(physical/'receipt.json'),replay=sha(folder/'index.json'),adapter=idx['adapter'],
                calibration_excluded=sorted(mix[1]),block=PART,run=log.name,
                trial={k:sha(T.parent/'human_restart/human'/tag(v)/k) for k in ('plan.json','result.json','release.json')})
    raw=batch.hc.extract(log/'human_partner/samples.jsonl','opponent')
    tt=defaultdict(list)
    comp=None
    for r in rows(log/'transitions.jsonl'):
        if r['event']=='episode_baseline':
            if comp is None:comp=r['reward_config']
            assert comp==r['reward_config']
        elif r['event']=='transition':
            tt[r['before']['episode_id']].append(r)
    assert len(tt)==len(raw)==len(eps)==12
    pinned={int(rec['action']['from_sample_id'].rsplit(':',1)[1]):rec['action'] for group in tt.values() for rec in group}
    for n in mix[1]:
        assert n in pinned and sum(pinned[n]['actual_mask'])==3 and abs(pinned[n]['log_probability'])<1e-6
    source['post_terminal_excluded']=isolate_post_terminal(raw,tt,log)
    full,bad,uncertain=load_physical(physical)
    with (patch.dict(batch.tool.KEYS,{'vk_37':'heavy','vk_39':'skill'}),
          patch.object(batch,'tag',tag),patch.object(batch,'T',HERE),
          patch.object(batch,'batch',emit)):
        for i,rr,edges in batch.games(log):
            ep=eps[i-1]
            eid=ep['episode_id']
            a=host(v,i,ep,tt[eid],pars,idx,folder,mix)
            part=full['train' if i<len(eps) else 'validation']
            b=batch.peer(v,i,ep,raw[i-1],rr,edges,pars,part,bad,uncertain)
            check_peer(b,part,ep)
            for d in (a,b):ledger(d,ep,tt[eid])
            reports.append(dict(group=tag(v),episode=eid,version=v,local=i,block=PART,
                round_id=i,result=ep['outcome'],dealt=int(ep['damage_dealt']),
                taken=int(ep['damage_taken']),host=a,human=b))
            print(v,i,a['n'],b['n'],b['tactics'],flush=True)
    assert len(reports)==len({e['episode'] for e in reports})==12 and proof==attestation()
    write(HERE/f'raw{PART}.json',dict(source=source,episodes=reports,config=comp,settings=pars,
            player_lambda=1.,builder=sha(__file__),estimator=sha(src.C/'returns26.py'),
            physical_program=proof,base_version=2250,source_check=sha(HERE/'data51.py'),
            old_ppo_replays=0,training=False,projection=False,manual_examples=False))

if __name__=='__main__':
    build()
