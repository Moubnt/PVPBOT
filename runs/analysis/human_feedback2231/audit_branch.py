"""Run the B extension through real archived observation and decision pipelines.
The archived action and prior mask are preserved after inspecting each opportunity.
No simulated button goes to a device and no trial is recorded as live.
"""
from player31 import *
from runs.analysis.human_feedback2231.jump_policy import Adapter, context
from pvpbot2.boundary_ppo import infer_masked_boundary_policy
import math,os
D=T/'jump'
def audit(v,side):
    run,eps,name=origin(v);out=D/'audit'/side/name
    if out.exists():out.rename(out.with_name(name+'_'+str(__import__('time').time_ns())))
    out.parent.mkdir(exist_ok=True,parents=True)
    ck=H/'v2231/checkpoint';model,desc,_=n.load_checkpoint(ck,env=None,model_class=n.BoundaryMaskablePPO,device='cpu',restore_rng=False)
    assert model.boundary_policy_version==2231
    pi=model.policy;pi.set_training_mode(False)
    torch.manual_seed(29)
    cf=read(D/'weights.json'); assert cf['parent']==sha(ck/'manifest.json')
    samples=[];observed=Counter();testrows=[];errors=[]
    def attach(b):
        a=Adapter(b,cf);wrapper=b.action_masks
        def masks():
            m=wrapper()
            t=b.full_tactic_manager;row=t.row
            observed['all']+=1
            if row and row['mode']=='combat' and row['slots'][1].get('animation_internal_id')not in tool.ROLL:observed['not_rolling']+=1
            if row and row['mode']=='combat':
                src=t.gates['actions']['jump'];key=row['sequence']
                if src.get('reason')=='v2231b_observed_stationary_preinput':observed['calibrated']+=1
                if a.last:
                    f=context(row);tok,saved,mode,w=a.last
                    assert b.current.sample_id==tok and b.current.sampled_at==row['read_ended']
                    assert np.array_equal(saved,m)and m[0] and m[9] and m[12+mode] and w>0
                    observed['jump'if mode==12 else 'heavy']+=1
                    if mode==12:assert f[2]in (27110,27111,27112,27113) and src['allowed']
                    if mode==3:assert f[0]==10202000 and m[15]and not m[24]
                    item=dict(seq=key,f=f,probability=w,mode=mode,source=src['reason'])
                    samples.append(item)
                    testrows.append((key,b.current.observation.copy(),m.copy(),mode,w))
                else:assert not m[24]
            # Replay only the original behavior policy after auditing the proposed choice.
            m[24]=False
            return m
        b.action_masks=masks
    if side=='host':
        rep=s.replay;before=rep.rows
        def closed(p):
            for t in before(p):
                if Path(p).name=='transitions.jsonl' and t.get('event')=='transition' and t['before']['episode_id']not in {e['episode_id']for e in eps}:
                    assert v==1 and t['before']['episode_id'].endswith(':4');continue
                yield t
        actor=BASE if v in VERSIONS else v
        path,dig,_=bind.actor(actor)
        with patch.object(s,'V',actor),patch.object(s,'BASE',path),patch.object(s,'DIGEST',dig),patch.object(rep,'rows',closed),patch.object(s.jump_only,'attach',attach):
            s.replay_rows(run,eps,out,name)
    else:
        folder=run/'human_partner';lines=tool.lines
        def source(p):
            rr=lines(p)
            if v!=1:return rr
            return [r for r in rr if (r.get('input')or{}).get('human_round',0)!=4 and r.get('round')!=4]
        cls=tool.FullPVPBackend;init=cls.__init__
        import functools
        @functools.wraps(init)
        def start(b,*args,**kwargs):
            init(b,*args,**kwargs);attach(b)
        with patch.object(tool,'lines',source),patch.object(cls,'__init__',start),patch.dict(tool.KEYS,{'vk_37':'heavy','vk_39':'skill'}),patch.dict(tool.FAMILIES,
                {'light':tool.LIGHT|{27033030,27033040,27033050},'heavy':tool.HEAVY|{27033240},
                 'jump':tool.FAMILIES['jump']|{10202011,10202020,10202021}}):
            tool.build(ck,folder,out,closed_rounds=list(range(1,len(eps)+1)),actor_perspective=True)
        for split in ('train','validation'):
            assert sha(out/split/'dataset.npz')==sha(T/'physical'/name/split/'dataset.npz')
    if testrows:
        np.savez_compressed(out/'outcomes.npz',seq=[x[0]for x in testrows],obs=np.stack([x[1]for x in testrows]),mask=np.stack([x[2]for x in testrows]),mode=[x[3]for x in testrows],weight=[x[4]for x in testrows])
    summary=dict(side=side,name=name,stats=dict(observed),eligible=samples,source=sha(ROOT/'runs/analysis/human_feedback2231/jump_policy.py'),fit=sha(D/'weights.json'))
    write(out/'probes.json',summary)
    print('checks',name,side,observed)
if __name__=='__main__':
    torch.set_num_threads(1)
    for it in sys.argv[1:]:
        side,v=it.split('-');v=int(v)
        psutil.Process().cpu_affinity([{1:0,2:2,2229:4,2227:6}[v]+(8 if side=='human'else 0)])
        audit(v,side)
