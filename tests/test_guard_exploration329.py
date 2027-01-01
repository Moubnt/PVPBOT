import numpy as np
import torch
from sb3_contrib import MaskablePPO
from tests.test_guard_reset_exploration289 import source, prepare, single_cpu_thread
from tests.test_exploration303 import hit_observations
from pvpbot2.guard_reset_exploration import SOURCE_VERSION,prepare_guard_reset_exploration,boost_guard_reset_logits
from pvpbot2.model_migration import parameter_hashes,optimizer_state_hashes

CFG=dict(version=SOURCE_VERSION,entry_bonus=2.,light1_bonus=3.,running_heavy_hit_bonus=8.)

def test_source_bonus_replays_masks_cpu_gpu_and_checkpoint(source,tmp_path):
    prepare(source);p,x=hit_observations(source.policy.full_tactic_schema)
    cat=x[:,p.cat_start:p.cat_start+p.rows*p.cat_width].reshape(-1,p.rows,p.cat_width)
    cat[1:3,-1,p.cat_indices['self_animation_internal_id_token']]=p.light1_token
    light=p.light1_context(x);heavy=p.context(x)
    assert light.tolist()==[False,True,True,False,False,False]
    for i in range(len(x)):assert torch.equal(p.light1_context(x[i:i+1]),light[i:i+1])
    if torch.cuda.is_available():assert torch.equal(p.light1_context(x.cuda()).cpu(),light)
    out=boost_guard_reset_logits(torch.zeros(6,27),CFG,heavy,light)
    torch.testing.assert_close(out[:,22],torch.tensor([10.,5.,5.,2.,2.,2.]))
    params,adam=parameter_hashes(source),optimizer_state_hashes(source)
    prepare_guard_reset_exploration(source,CFG,migrate=True)
    mask=np.zeros((6,27),bool);mask[:,[0,9,12,13,22]]=True;mask[1,22]=False
    a,v,lp=source.policy(x,action_masks=mask)
    ev,elp,h=source.policy.evaluate_actions(x,a,action_masks=mask)
    torch.testing.assert_close(v,ev);torch.testing.assert_close(lp,elp)
    assert source.policy.get_distribution(x,action_masks=mask).distributions[2].probs[1,10]==0
    source.save(tmp_path/'new');loaded=MaskablePPO.load(tmp_path/'new',device='cpu')
    _,rlp,rh=loaded.policy.evaluate_actions(x,a,action_masks=mask)
    torch.testing.assert_close(lp,rlp);torch.testing.assert_close(h,rh)
    assert parameter_hashes(loaded)==params and optimizer_state_hashes(loaded)==adam
