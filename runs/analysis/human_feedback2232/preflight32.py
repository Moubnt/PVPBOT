"""Load V2232 with the next trial flags and a fresh native read. No room query or physical input."""
from pathlib import Path
import sys,json,os
import numpy as np,torch,hashlib
from types import SimpleNamespace
from unittest.mock import patch
T=Path(__file__).resolve().parent
ROOT=T.parents[2]
sys.path.insert(0,str(ROOT))
from runs.analysis.human_restart import human, binding as b
from runs.analysis.human_feedback2232 import registry32 as registry
from scripts.train_live import validate_frozen_release2225
from pvpbot2.checkpoint import load_checkpoint
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'runs/analysis/full_tactics_001/spacing163')]
import run_long265 as ctl
def test():
    torch.set_num_threads(1)
    assert __debug__
    ck,digest,_=b.actor(2232)
    assert digest==registry.EXPECTED
    offline=SimpleNamespace(version=2232,episodes=12,live=False)
    spec=human.offline(offline)
    assert not spec['learning'] and not spec['jump_only'] and spec['branch']=='V2232'
    args=SimpleNamespace(version=2232,episodes=12,live=True,tag='next_v2232_01')
    assert human.source(args)==(ck,spec)
    cfg=b.read(ROOT/'runs/live/human_restart_v2229_next_v2229_01/configuration.json')['arguments']
    flags=SimpleNamespace(**dict(cfg,resume=ck,root=ROOT,eval_episodes=12,validate_only=True))
    env=human.environment(spec,[0,0,human.d.probe.rule.FLOOR,human.d.probe.rule.HALF,.46],[0,0])
    assert b.validate(flags,False,True,None,env)==spec
    with patch.dict(os.environ,env,clear=True):
        model,meta,extra=load_checkpoint(ck,env=None,model_class=BoundaryMaskablePPO,device='cpu',restore_rng=True,generators={'scenario':np.random.default_rng(0)})
        assert registry.verified_model(model,meta['manifest'])
        norm=meta['normalization']['config']
        validate_frozen_release2225(model,meta,norm,meta['manifest']['full_tactics_configuration']['config'],flags)
        assert model.boundary_policy_version==extra['policy_version']==2232
        assert b.policy_type(2232)==model.policy_class
    info=ctl.verify_checkpoint(ck)
    assert info['policy_version']==2232 and info['manifest_sha256']==digest
    state=T/'update'/'state.pt'
    assert b.sha(state)==b.read(ck.parent/'data.json')['offline_state_sha']
    content=torch.load(state,weights_only=True,map_location='cpu')
    assert all(torch.equal(p,content['policy'][k])for k,p in model.policy.state_dict().items())
    data=b.read(T/'batch.json')['episodes']
    count=0
    with torch.no_grad():
        for ep in data:
            for side in ('host','human'):
                with np.load(T/'batches'/ep[side]['name'])as f:
                    x=f['x'][::17];m=f['m'][::17];m[:,24]=False # core only, separate learned mixture checks
                for deterministic in (False,True):
                    a,_=model.predict(x,action_masks=m,deterministic=deterministic)
                    assert m[np.arange(len(x))[:,None],a.astype('int64')+np.array([0,9,12])].all() and not (a[:,2]==12).any()
                    count+=len(x)
    receipt=dict(version=2232,profile=spec,loaded=True,actor_equals_fit=True,mode='offline preparation only',
                 trials_started=0,expected_episodes=12,eligibility_checks=count,training_enabled=False,
                 manifest_sha=digest,script=b.sha(Path(__file__)),registry=b.sha(Path(registry.__file__)),launcher=b.sha(Path(human.__file__)),
                 binding=b.sha(Path(b.__file__)),train_live=b.sha(ROOT/'scripts/train_live.py'))
    print('verified',count,digest,flush=True)
    (T/'preflight.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
if __name__=='__main__':test()
