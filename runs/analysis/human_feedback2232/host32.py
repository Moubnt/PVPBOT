"""Reproduce each submitted action under the actual V2231b stochastic mixture."""
from source32 import *
from types import SimpleNamespace
def run():
    pin(4);log,eps=trial()
    fp=T/'replay'/tag();fp.mkdir(exist_ok=True,parents=True)
    traces=read(T/'trials.json')['mixed']
    files=['configuration.json','episodes.jsonl','transitions.jsonl','events.jsonl','profile_restart.json','learner/samples.jsonl','learner/input_events.jsonl','human_partner/collection.json','human_partner/samples.jsonl','human_partner/human_inputs.jsonl']
    rec=dict(data={f:sha(log/f) for f in files},source=SPEC['checkpoint_sha256'],signature=SPEC['signature'],adapter=SPEC['adapter_manifest'],games=[],code=sha(__file__),decoder=sha(s.replay.__file__))
    rep=s.replay;groups=rep.host_actions(log,eps);clock=[0.]
    model,desc,_=get();pi=model.policy
    journal=rep.Journal(log/'events.jsonl')
    stream=iter(rows(log/'learner/samples.jsonl'))
    seen=set();eligible=set()
    with patch.object(rep.FullPVPBackend,'start',rep.forbid),patch.object(rep.LocalGame,'start',rep.forbid),patch.object(rep.Partner,'__init__',rep.forbid),patch('pvpbot2.full_pvp_env.time',SimpleNamespace(perf_counter=lambda:clock[0])):
        backend=rep.make_backend(journal,'unbound',desc)
        branch.attach(backend,SPEC);adapter=backend.jump_policy_v2231b
        native=backend.action_masks
        def verify():
            m=native();sid=backend.current.sample_id
            if adapter.last is not None:
                key,mask,mode,alpha=adapter.last
                assert sid==key and np.array_equal(m,mask)and traces[sid]['action']==[0,0,mode] and abs(traces[sid]['mass']-alpha)<1e-8
                seen.add(sid)
            return m
        backend.action_masks=verify
        for i,(eid,group) in enumerate(groups.items(),1):
            assert eid==eps[i-1]['episode_id']
            pre=[a for a in group if a['action_id'] in journal.exec]
            weights=np.array([traces.get(a['from_sample_id'],{}).get('mass',0.) for a in pre],dtype=float)
            assert all(a['policy_version']==BASE and a['sampled_action'][2]!=12 and bool(a['actual_mask'][24])==(w>0) for a,w in zip(pre,weights))
            # No actual jump or aerial requests in these logs. Preserve (1-alpha) on all ground actions.
            ptr=0
            def dist(x,action_masks):
                nonlocal ptr
                m=action_masks.copy();p=weights[ptr:ptr+len(x)]
                ptr+=len(x)
                assert np.array_equal(m[:,24],p>0)
                m[:,24]=False
                law=pi.get_distribution(x,action_masks=m)
                return SimpleNamespace(log_prob=lambda act:law.log_prob(act)+torch.tensor(np.log1p(-p),dtype=x.dtype))
            data,audit=rep.episode(backend,clock,journal,SimpleNamespace(get_distribution=dist,predict_values=pi.predict_values),stream,group,'host')
            assert ptr==len(pre) and audit['verified']>0
            data['approx']=np.zeros(len(data['seq']),bool)
            by={a['n']:w for a,w in zip(pre,weights)}
            data['mass']=np.array([by[k]for k in data['seq']],float)
            eligible.update(eid+':'+str(k)for k in data['seq']if by[k])
            f=fp/f'g{i}.npz'
            np.savez_compressed(f,**data)
            audit['digest']=sha(f)
            write(fp/f'g{i}.json',audit)
            rec['games'].append(dict(local=i,episode=eid,digest=sha(f),audit=sha(fp/f'g{i}.json'),counts=audit['counts'],verified=audit['verified'],total=len(group)))
            print(i,len(group),audit['verified'],audit['counts'],flush=True)
    assert seen==set(traces)
    rec.update(verified_branch=sorted(seen),kept_branch=sorted(eligible))
    write(fp/'index.json',rec)
if __name__=='__main__':run()
