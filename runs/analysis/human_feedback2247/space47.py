"""Offline training of an existing light readout. Never changes masks or runtime rules."""
from train47 import *
from check31 import joint
import csv
from collections import Counter,defaultdict
FEATURE=T/'space.npz'
def evidence():
    runtime()
    net=src.get(BASE)[0].policy
    model=net.spacing_light_readout
    print('cfg',net.light_choice_exploration,flush=True)
    buf=defaultdict(list); inputs={}; pool=read(T/'pool.json')
    hook=model.net.register_forward_pre_hook(lambda module,x:buf['features'].append(x[0].detach().numpy().copy()))
    for tagid,origin in pool['sources'].items():
        c=T.parent/origin['batch'];assert sha(c)==origin['batch_sha']
        for e in read(c)['episodes']:
            if e['group']!=tagid:continue
            path=c.parent/'batches'/e['host']['name']
            assert sha(path)==e['host']['sha']
            inputs[e['episode']]=e['host']['sha']
            with np.load(path,allow_pickle=False)as z:
                a=z['a']; m=z['m'].astype(bool);m[:,24]=False
                keep=m[:,12]&(m[:,14]|m[:,13])&~z['partial'].astype(bool)&(a[:,2]!=12)
                j=z['j'][keep]; rr=z['r'];seq=z['seq'][j]
                x=torch.from_numpy(z['x'][keep]);a=torch.from_numpy(a[keep]);m=m[keep]
                assert len(x)
                # Full recorded ground actions and continuous native rewards.
                ret=estimate(e,[dict(reward=float(y),action=dict(value_estimate=0.))for y in rr],dict(gamma=LOCAL_GAMMA,gae_lambda=1.))
                buf['value'].append(ret.returns[j,0].copy())
                buf['act'].append(a.numpy());buf['seq'].append(seq)
                for k,v in [('game',e['local']),('version',e['version'])]:buf[k].append(np.full(len(j),v))
                with torch.no_grad():
                    q=net.get_distribution(x,action_masks=m);b=q.base
                    dr,sp=a[:,0],a[:,1]
                    p=b._tactic_for(dr,sp).probs
                    stop=b._special(dr,sp)
                    token=x.index_select(1,model.token_indices)
                    buf['tok'].append(token.long().numpy());buf['stop'].append(stop.numpy())
                    buf['legal'].append(m[:,12:])
                    # Compare Wait/Light odds at the recorded controls. Do not infer counterfactual HP.
                    light=p[:,2].double();wait=p[:,0].double()
                    buf['p'].append(torch.stack([light,wait,p[:,1]],1).numpy())
                    buf['off'].append(b._special_light_offset(b.punish_opportunity,torch.float32).numpy())
                    conf=net.light_choice_exploration or {}
                    temp=torch.ones_like(light)
                    if conf.get('scope')=='all_light_readouts_v1':
                        temp.fill_(conf['temperature'])
                        if 'followup'in conf:temp[net._followup_light_rows]=conf['followup']['temperature']
                    buf['temp'].append(temp.numpy())
                    buf['raw_pre'].append((b._tactic_logits[:,2]-b._tactic_logits[:,0]).numpy())
                    buf['roll_pre'].append((b._tactic_logits[:,1]-b._tactic_logits[:,0]).numpy())
                    buf['pre'].append((b._tactic_logits[:,2]-b._tactic_logits[:,0]+stop.float()*b._special_light_offset(b.punish_opportunity,torch.float32)).numpy())
                    buf['logit'].append((light.clamp_min(1.e-22).log()-wait.clamp_min(1.e-22).log()).numpy())
                    buf['base'].append(model.net.forward(torch.from_numpy(buf['features'][-1])).flatten().numpy())
            if e['local']==12:print(tagid,sum(map(len,buf['seq'])),flush=True)
    hook.remove()
    arrays={k:np.concatenate(a)for k,a in buf.items()}
    assert len(set(map(len,arrays.values())))==1 and len(inputs)==192
    assert np.isfinite(arrays['features']).all()
    np.savez_compressed(FEATURE,**arrays)
    write(T/'space.json',dict(inputs=inputs,source=sha(T/'pool.json'),code=sha(__file__),data=sha(FEATURE),cfg=net.light_choice_exploration))
if __name__=='__main__':evidence()

