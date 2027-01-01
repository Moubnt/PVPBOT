"""Return estimation on full, unrepeated human duels. No live I/O, no PPO replay.
The recorded value function is unchanged across actors; use it as baseline only.
"""
from feed_check import *
from stable_baselines3.common.buffers import RolloutBuffer
from gymnasium import spaces
import torch,zipfile,math
from collections import defaultdict
TRAIN=C/'episodes'
REV=read(C/'plan_revision.json')
def groups():
    for tag in REV['training_sources']:
        if tag==TAG:yield tag,C,2224,source(tag)
        else:yield tag,M,2225,fed_source(tag)
def settings():
    params=[]
    for v in [2224,2225]:
        with zipfile.ZipFile(bind.actor(v)[0]/'model.zip')as z:
            m=json.loads(z.read('data'))
            params.append({k:m[k] for k in ('gamma','gae_lambda')})
    need(params[0]==params[1],'incompatible rewards')
    return params[0]
def estimate(ep,tt,pars):
    n=len(tt)
    # The SB3 buffer only supplies the native return estimator. Neither
    # artificial observations nor rollout buffer actions are passed to training.
    rb=RolloutBuffer(n,spaces.Box(-1,1,(1,),dtype=np.float32),spaces.Discrete(1),device='cpu',n_envs=1,**pars)
    rb.episode_starts[0]=1
    rb.rewards[:,0]=np.array([r['reward']for r in tt],np.float32)
    rb.values[:,0]=np.array([r['action']['value_estimate']for r in tt],np.float32)
    rb.compute_returns_and_advantage(last_values=torch.zeros(1),dones=np.ones(1,bool))
    need(np.isfinite(rb.advantages).all() and np.isfinite(rb.returns).all(),'bad GAE')
    return rb
def make():
    TRAIN.mkdir(exist_ok=True)
    allg=[];checked=set();comp=None
    pars=settings()
    for tag,root,v,(run,eps) in groups():
        accepted={e['episode_id']:i for i,e in enumerate(eps,1)if e['terminal']}
        idx=read(root/'replay'/tag/'index.json')
        path=run/'transitions.jsonl'
        need(idx['data']['transitions.jsonl']==sha(path) and idx['source']==bind.actor(v)[1],'journal version mismatch')
        batches=defaultdict(list);config={}
        for r in rows(path):
            if r['event']=='episode_baseline':
                eid=r['frame']['episode_id'];config[eid]=r['reward_config']
                continue
            if r['event']!='transition':continue
            eid=r['before']['episode_id']
            if eid not in accepted:continue
            batches[eid].append(r)
        need(set(batches)==set(accepted),'missing or duplicated game')
        for eid,i in accepted.items():
            tt=batches[eid];ep=eps[i-1];g=len(allg);cfg=config[eid]
            if comp is None:comp=cfg
            need(cfg==comp and len(tt)==ep['steps'] and tt[-1]['outcome']==ep['outcome'] and
                 tt[-1]['terminated'] and not tt[-1]['terminal_hp_incomplete'] and not any(r['terminated']for r in tt[:-1]),'bad terminal')
            need(eid not in checked,'duplicate source')
            checked.add(eid)
            a=[r['action']for r in tt]
            for t,r in enumerate(tt):
                before=r['before'];after=r['after']
                gap=r.get('frozen_human_miss') or {}
                if not r['trainable']:
                    need(gap.get('actual_request_submitted') is False and not r['reward'] and
                         before['valid'] and after['valid'] and not before['external_gap'] and not after['external_gap'],
                         'unobserved or nonzero gap')
                need(not r['truncated'] and not r['interruption_reason'] and
                  a[t]['policy_version']==v and eid==after['episode_id'] and before['sample_id']==a[t]['from_sample_id'] and
                  (t==0 or tt[t-1]['after']['sample_id']==before['sample_id']) and
                  r['transition_id']==eid+':'+str(sum(e['steps'] for e in eps[:i-1])+t) and not a[t]['actual_mask'][24] and a[t]['sampled_action'][2]!=12,'broken rollout '+str((i,t)))
            hp=(ep['damage_dealt']-ep['damage_taken'])/2612
            bonus={'win':1,'loss':-1,'simultaneous_death':0}[ep['outcome']]
            costs=sum(ep[k+'_cost_total']for k in ('turn_stumble','roll_request','rolling_roll_request','frame_wait','guard_break','combat_preference'))
            expected=hp+bonus+ep['damage_reward_shaping_adjustment_total']-costs
            real=math.fsum(r['reward']for r in tt)
            need(abs(expected-real)<1.e-6,'reward mismatch '+str((tag,i,expected,real)))
            rb=estimate(ep,tt,pars)
            seq=np.array([int(y['from_sample_id'].split(':')[-1])for y in a])
            need(len(np.unique(seq))==len(tt) and (np.diff(seq)>0).all(),'duplicate state')
            src=root/'replay'/tag/f'g{i}.npz'
            proof=idx['games'][i-1]
            need(proof['complete'] and proof['digest']==sha(src) and proof['episode']==eid,'different reconstruction')
            A=np.array([y['sampled_action']for y in a]);MASK=np.array([y['actual_mask']for y in a],bool)
            with np.load(src,allow_pickle=False) as z:
                j=np.searchsorted(seq,z['seq'])
                need(all(tt[pos]['trainable'] for pos in j),'no skipped choice can receive a gradient')
                need(np.array_equal(seq[j],z['seq']) and np.array_equal(A[j],z['a']) and np.array_equal(MASK[j],z['m']),'incorrect transition mapping')
                trusted=~z['approx']
                free=(z['m'][:,:9].sum(1)>1)|(z['m'][:,9:12].sum(1)>1)|(z['m'][:,12:].sum(1)>1)
            out=TRAIN/f'episode_{g+1:02}.npz'
            np.savez_compressed(out,seq=seq,reward=rb.rewards[:,0],v=rb.values[:,0],ret=rb.returns[:,0],adv=rb.advantages[:,0],
                logged_lp=np.array([y['log_probability']for y in a]),a=A,m=MASK,backref=j,trusted=trusted,choice=free)
            data=dict(group=tag,local=i,version=v,episode=eid,steps=len(tt),nonzero=int(np.count_nonzero(rb.rewards)),
                      terminal_bonus=bonus,damage=hp*2612,cost=costs,shaping=ep['damage_reward_shaping_adjustment_total'],
                      reward=real,verified=int(trusted.sum()),voluntary=int((trusted&free).sum()),
                      selected=str(out.relative_to(ROOT)),sha=sha(out),source=sha(src),journal=idx['data']['transitions.jsonl'])
            allg.append(data);print(tag,i,'reward',round(real,3),'free',data['voluntary'],'steps',len(tt),flush=True)
    need(len(allg)==12 and Counter(x['version']for x in allg)=={2224:6,2225:6},'counts')
    (TRAIN/'index.json').write_text(json.dumps(dict(sets=allg,settings=pars,rewards=comp,script=sha(__file__),plan=sha(C/'plan_revision.json')),indent=1,allow_nan=False),encoding='utf8')
    print('Totals',{k:sum(d[k] for d in allg)for k in ('steps','voluntary','verified','nonzero')})
if __name__=='__main__':make()
