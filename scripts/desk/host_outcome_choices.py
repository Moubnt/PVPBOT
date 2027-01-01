"""Offline exchange comparisons for the host, never a second PPO rollout."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from scripts.desk.experience_data import read,require,sha
from scripts.desk.host_recovery_risk import risks
from scripts.desk.host_running_threats import threats
from pvpbot2.training_desk import save


def effective(d,i,immediate):
    """Actual exchange and later HP must agree. No reward for merely rolling."""
    if not np.isfinite(immediate) or immediate==0 or not d['valid'][i,1]:
        return 0.
    future=d['damage'][i,:,0]-d['damage'][i,:,1]
    # Only use a loss as negative evidence if it wasn't profitable to trade.
    if immediate*future[1]<=0 or (d['valid'][i,2] and immediate*future[2]<0):
        return 0.
    return float(np.sign(immediate)*min(abs(immediate),abs(future[1]),.15))


def select(d,attacks,heavy):
    idx={(int(d['game_id'][i])+1,int(d['sequence'][i])):int(i)
         for i in np.flatnonzero(~d['human'] & (d['side']==0) & ~d['validation']
                                 & (d['origin']=='host_decision'))}
    incidents={}
    for e in heavy:
        if not e['valid']:
            continue
        for s in e['host_attack_sequences']+e['roll_chosen_sequences']:
            incidents[e['round'],s]=e
    out={}
    def offer(r,seq,anchor,kind,instant,threat):
        i=idx.get((r,seq))
        if i is None or i in out or d['masks'][i,12:].sum()<2:
            return
        action=d['actions'][i].tolist()
        if action[2] not in (1,2,3) or not d['masks'][i,12+action[2]]:
            return
        net=effective(d,i,instant)
        if net==0:
            return
        out[i]=dict(index=i,round=r,sequence=seq,anchor=anchor,kind=kind,net=net,action=action,
                    immediate=float(instant),roll_open=bool(d['masks'][i,13]),
                    running_heavy=threat is not None,threat=threat['kind'] if threat else None)
    for e in attacks:
        if not e['valid'] or e['decision_sequence'] is None or e['net'] is None:
            continue
        key=e['round'],e['decision_sequence']
        offer(*key,e['first_sequence'],e['kind'],e['net'],incidents.get(key))
    for (r,seq),e in incidents.items():
        i=idx.get((r,seq))
        if i is None or i in out or len(e['host_attack_sequences']+e['roll_chosen_sequences'])!=1:
            continue
        # When our response got interrupted, there may be no confirmed swing.
        # Use only an observed loss to the running attack after an actual choice.
        # A successful roll alone earns no reward. PPO still sees the entire bout.
        if e['damage']<=0 or e['damage_dealt']>0 or d['actions'][i,2] not in (2,3):
            continue
        offer(r,seq,e['first_sequence'],'running_heavy_exposure',
              -e['damage']/float(d['hp'][i,0]),e)
    return list(out.values())


def _selection_revision():
    """Keep cached decisions tied to the code which interpreted their outcomes."""
    files = ('host_outcome_choices.py', 'host_recovery_risk.py', 'host_running_threats.py',
             'animation_exchanges.py', 'audit_recovery.py')
    folder = Path(__file__).resolve().parent
    return hashlib.sha256(''.join(sha(folder / name) for name in files).encode('ascii')).hexdigest()


def build(paths,work,*,cache=None):
    revision = _selection_revision()
    batches=[]
    reports=[]
    for path in paths:
        run=Path(read(path.with_suffix('.json'))['run'])
        with np.load(path,allow_pickle=False) as z:
            d={k:z[k] for k in z.files}
        digest=sha(path)
        receipt=cache/(digest+'_'+revision+'.json') if cache else None
        if receipt and receipt.exists():
            report=read(receipt)
            require(report['sha']==digest and report['run']==run.name and report.get('selector')==revision,
                    'stale host exchange cache')
            rows=report['decisions']
        else:
            if (d['side']==0).any():
                a=risks(run)
                h=threats(run)
                rows=select(d,a,h)
            else:
                a,h,rows=[],[],[]
            report=dict(run=run.name,sha=digest,selector=revision,decisions=rows,
                        attack_counts=dict(Counter(e['kind'] for e in a if e['valid'])),
                        heavy_counts=dict(Counter(e['kind'] for e in h)))
            if receipt:save(receipt,report)
        reports.append(report)
        ids=np.asarray([e['index'] for e in rows],dtype=int)
        if not len(ids):
            continue
        require(all(d['sequence'][i]==row['sequence'] and d['actions'][i].tolist()==row['action']
                    for i,row in zip(ids,rows)),'host exchange/action mismatch')
        require(not d['validation'][ids].any() and not d['human'][ids].any(),'host split changed')
        batches.append(dict(obs=d['obs'][ids],actions=d['actions'][ids],masks=d['masks'][ids],
                            net=np.asarray([e['net'] for e in rows],np.float32),
                            heavy=np.asarray([e['running_heavy'] for e in rows],bool),
                            kinds=np.asarray([e['kind'] for e in rows],dtype='U32')))
    require(bool(batches),'no verified host exchanges')
    out=work/'host_choices.npz'
    np.savez_compressed(out,**{k:np.concatenate([b[k] for b in batches]) for k in batches[0]})
    save(out.with_suffix('.json'),dict(sources=reports,sha256=sha(out),ppo_replays=0))


def ranking(policy,work,paths,device):
    """Compare the actual tactic to its other legal options with unchanged movement."""
    import torch
    f=work/'host_choices.npz'
    info=read(f.with_suffix('.json'))
    require(sha(f)==info['sha256'] and [e['sha'] for e in info['sources']]==[sha(p) for p in paths],
            'changed host choices')
    with np.load(f,allow_pickle=False) as z:
        obs=torch.as_tensor(z['obs'],device=device)
        act=torch.as_tensor(z['actions'],device=device)
        masks=z['masks']
        reward=torch.as_tensor(z['net'],device=device)
        kinds=z['kinds']
        heavy=z['heavy']
    choices=[torch.cat((act[:,:2],torch.full_like(act[:,2:],t)),1) for t in range(16)]
    def logs():
        cur=policy.get_distribution(obs,action_masks=masks)
        return torch.stack([cur.log_prob(a) for a in choices],dim=1)
    with torch.no_grad():
        original=logs()
        own=original.gather(1,act[:,2:]).flatten()
        other=torch.as_tensor(masks[:,12:],device=device)&(original>-30)
        other.scatter_(1,act[:,2:],False)
        good=other.any(1)&torch.isfinite(own)&(own>-30)&(reward!=0)
        require(bool(good.any()),'no supported alternative tactic')
        alt=original.masked_fill(~other,-1.e8).softmax(1)
        weight=reward[good]/reward[good].abs().sum()
    def value():
        delta=logs()-original
        move=delta.gather(1,act[:,2:]).flatten()-(delta*alt).sum(1)
        return (move[good]*weight).sum(),move[good].abs().max()
    chosen=good.cpu().numpy()
    return value,dict(chosen=int(good.sum()),wins=int((reward[good]>0).sum()),
        losses=int((reward[good]<0).sum()),by_type=dict(Counter(kinds[chosen].tolist())),
        running_heavy=int(heavy[chosen].sum()),roll_open=int(masks[chosen,13].sum()),
        method='observed_host_exchange_sign_with_one_second_check',sha=sha(f))
