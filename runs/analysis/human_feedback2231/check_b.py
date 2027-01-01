"""Real frozen CPU copy, archived decisions, independently recomputed probabilities, no game I/O."""
from contexts import *
sys.path.insert(0,str(ROOT))
from runs.analysis.human_restart import human,binding
from runs.analysis.human_feedback2231.branch import checked,EXPECTED_B
from runs.analysis.human_feedback2231.jump_policy import Adapter,mix,probability
from scripts.train_live import validate_frozen_release2225
from pvpbot2.checkpoint import load_checkpoint
from pvpbot2.boundary_ppo import BoundaryMaskablePPO,infer_masked_boundary_policy
from pvpbot2.frozen_inference import frozen_evaluation_policy
from pvpbot2.frozen_human_drain import FrozenHumanBackend
from types import SimpleNamespace
from unittest.mock import patch
import torch,os,hashlib,time
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def validate():
    args=SimpleNamespace(version=2231,episodes=12,live=False,jump_branch=True)
    spec=human.offline(args);assert spec['branch']=='V2231b' and not spec['jump_only'] and not spec['learning']
    ck=binding.actor(2231)[0]
    prev=binding.identity(2231,True)
    assert prev['jump_only'] and prev['weights_sha256']==spec['weights_sha256'] and prev['signature']!=spec['signature']
    args.live=True;args.tag='next_v2231b_01'
    assert human.source(args)==(ck,spec)
    cfg=read(ROOT/'runs/live/human_restart_v2230_next_v2230_02/configuration.json')['arguments']
    flags=SimpleNamespace(**dict(cfg,resume=ck,root=ROOT,eval_episodes=12,validate_only=True))
    env=human.environment(spec,[0,0,human.d.probe.rule.FLOOR,human.d.probe.rule.HALF,.46],[0,0])
    assert binding.validate(flags,False,True,None,env)==spec
    for invalid in [dict(PVPBOT2_RESTART_JUMP_VARIANT=''),dict(PVPBOT2_RESTART_MASK=prev['signature']),dict(PVPBOT2_RESTART_VERSION='2230')]:
        try:binding.validate(flags,False,True,None,dict(env,**invalid))
        except ValueError:pass
        else:raise AssertionError('bad identity accepted')
    with patch.dict(os.environ,env,clear=True):
        model,meta,extra=load_checkpoint(ck,env=None,model_class=BoundaryMaskablePPO,device='cpu',restore_rng=False)
        validate_frozen_release2225(model,meta,meta['normalization']['config'],meta['manifest']['full_tactics_configuration']['config'],flags)
        be=FrozenHumanBackend.__new__(FrozenHumanBackend)
        be.frozen_human_handoff=be.frozen_human_pair_v2=be.allow_short_miss_pair=True
        be.full_tactic_manager=SimpleNamespace(mask=None)
        binding.install(spec,model,be,meta)
        assert isinstance(be.jump_policy_v2231b,Adapter) and be.human_restart_profile==spec
        pi,_=frozen_evaluation_policy(model,device='cpu',deterministic=False,allow_stochastic_cpu=True)
        assert pi is not model.policy
        pi.frozen_human_native_roll=True
    return spec,pi,be
def compare(pi,x,masks,mode,w):
    m=masks.copy();m[:,24]=False
    rng=torch.get_rng_state()
    ref=infer_masked_boundary_policy(pi,x,action_masks=m,deterministic=False)
    torch.set_rng_state(rng)
    zero=mix(pi,x,masks,False,mode,0.)
    assert all(torch.equal(a,b) for a,b in zip(zero,ref)) and zero[0][0,2]!=12
    base=pi.get_distribution(x,action_masks=m)
    target=torch.tensor([[0,0,mode]])
    before=base.log_prob(target).exp().item() if mode==3 else 0.
    prob=(1-w)*before+w
    seen=0;worst=0;ns=[]
    for i in range(16):
        t=time.perf_counter()
        a,v,l=mix(pi,x,masks,False,mode,w)
        ns.append(1000*(time.perf_counter()-t))
        assert torch.isfinite(l).all() and (masks[0,a[0].numpy()+np.array([0,9,12])]).all()
        yes=bool(torch.equal(a,target));seen+=yes
        b=0. if a[0,2].item()==12 else pi.get_distribution(x,action_masks=m).log_prob(a).exp().item()
        expected=(1-w)*b+w*yes
        assert expected>0 and abs(l.exp().item()-expected)<2e-5,(a,l,expected)
        assert torch.allclose(v.reshape(-1),ref[1].reshape(-1),atol=1e-5,rtol=1e-5)
        worst=max(worst,abs(l.exp().item()-expected))
    return dict(before=before,after=prob,n=16,seen=seen,err=worst,ms=ns)
@torch.inference_mode()
def run():
    torch.set_num_threads(1);torch.manual_seed(2231)
    with torch.inference_mode(False):spec,pi,be=validate()
    _,weights=checked()
    frames=read(D/'contexts.json')
    roll={27110,27111,27112,27113}
    lookup={(f[0],f[2],f[3]):f for f in frames}
    res=[];totals={};cuts=[]
    for side in ('human','host'):
        stats=Counter();groups=0
        for probe in sorted((D/'audit'/side).glob('*/probes.json')):
            a=read(probe);name=a['name'];groups+=1
            stats.update(a['stats'])
            assert a['source']==sha(T/'jump_policy.py') and a['fit']==spec['jump_weights_sha256']
            if not a['eligible']:continue
            z=np.load(probe.parent/'outcomes.npz')
            assert len(a['eligible'])==len(z['seq'])
            for i,r in enumerate(a['eligible']):
                seq=r['seq'];mode=r['mode'];w=r['probability']
                obs=torch.from_numpy(z['obs'][i:i+1]);m=z['mask'][i:i+1].astype(bool)
                assert seq==z['seq'][i]and w==z['weight'][i]and mode==z['mode'][i]
                assert probability(weights['jump'if mode==12 else'heavy'],r['f'])==w
                if mode==12:assert r['f'][2]in roll and m[0,24]
                t=lookup[(name,side,seq)]
                after=next((lookup[name,side,k][4][2]for k in range(seq+1,seq+20)if (name,side,k)in lookup and lookup[name,side,k][1]==t[1]and lookup[name,side,k][4][2] not in roll),None)
                q=compare(pi,obs,m,mode,w)
                cuts.extend(q.pop('ms'))
                res.append(dict(side=side,group=name,local=t[1],seq=seq,mode=mode,alpha=w,following=after,**q))
        assert groups==4
        totals[side]=dict(stats)
    assert sum(z['seen']for z in res if z['mode']==12)>0 and sum(z['seen']for z in res if z['mode']==3)>0
    assert all(not z['mode']==12 or z['before']==0 for z in res)
    transitions=[]
    for row in res:
        if row['mode']!=12:continue
        if not transitions or transitions[-1]['side']!=row['side'] or transitions[-1]['group']!=row['group'] or row['seq']-transitions[-1]['end']>6:
            transitions.append(dict(side=row['side'],group=row['group'],local=row['local'],start=row['seq'],end=row['seq'],p=0.,following=row['following']))
        x=transitions[-1];x['end']=row['seq'];x['p']=1-(1-x['p'])*(1-row['after'])
    for side in ('host','human'):
        for target in [True,False]:
            xs=[x for x in transitions if x['side']==side and (x['following']==27032300)==target]
            print(side,'subsequent rolling attack',target,len(xs),[round(x['p'],3)for x in xs])
    report=dict(profile=spec,initial_jump_probability=0.,BASE_equals_zero_on_all_probes=True,live_tests=0,hash=EXPECTED_B,
                by_role=totals,windows=transitions,windows_note='Fixed history conditional probability, no counterfactual continuation or damage asserted.',
                samples=sum(r['n']for r in res),max_prob_error=max(r['err']for r in res),timing_ms=np.quantile(cuts,[.5,.95,1]).tolist(),checks=res,
                script=sha(Path(__file__)),launcher=sha(H/'human.py'),binding=sha(H/'binding.py'),train_live=sha(ROOT/'scripts/train_live.py'))
    save(T/'preflight_b.json',report)
    print('verified',totals,report['samples'],report['max_prob_error'],report['timing_ms'])
if __name__=='__main__':run()
