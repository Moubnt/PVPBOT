"""Offline V2249 registration, evaluator attachment and masked action checks."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.dont_write_bytecode=True
T=Path(__file__).resolve().parent
ROOT=T.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from runs.analysis.human_restart import human, binding as b
from runs.analysis.human_feedback2231 import branch, jump_policy
from runs.analysis.human_feedback2249 import registry49 as registry
from runs.analysis.human_feedback2249.package49 import validate_or_install
from scripts.train_live import validate_frozen_release2225
from pvpbot2.checkpoint import load_checkpoint
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.frozen_human_drain import FrozenHumanBackend
from pvpbot2.guard_direction_policy import GuardDirectionPolicy
from pvpbot2.guard_reset_option import GuardResetOption
from pvpbot2.guard_reset_execution import GuardResetExecution


def attach_offline(spec, model, metadata, *, deferred):
    """Never instantiate LocalGame, open a device, or call the actual backend start."""
    from pvpbot2.roll_turn_option import RollTurnOption
    fake=FrozenHumanBackend.__new__(FrozenHumanBackend)
    fake.run_id='preflight-2249'
    fake.frozen_human_handoff=fake.frozen_human_pair_v2=fake.allow_short_miss_pair=True
    fake.local=None
    fake.action_masks=lambda:np.ones(28,dtype=bool)
    manager=SimpleNamespace(backend=fake,mask=lambda legacy:legacy,
                            sampled_guard_reset_source=lambda *a,**k:None,row=None)
    fake.full_tactic_manager=manager
    config=metadata['manifest']['full_tactics_configuration']['config']
    from pvpbot2.guard_reset_exploration import ResetMixPrior
    manager.config=config
    manager.guard_mix_prior=ResetMixPrior(model.policy.full_tactic_schema)
    option=GuardResetOption(manager,version=config['guard_reset_option_version'])
    manager.guard_reset_option=option
    dummy=SimpleNamespace()
    execution=GuardResetExecution(dummy)
    dummy._guard_reset_execution=execution
    marker=object()
    def bind_dummy():
        assert fake.local is None
        fake.local=SimpleNamespace(runtime=dummy)
        return marker
    def no_io(*args,**kw):
        raise AssertionError('unexpected call to device cleanup')
    fake.start=bind_dummy
    fake.stop=fake.close=no_io
    if not deferred:
        bind_dummy()
    b.install(spec,model,fake,metadata)
    if deferred:
        assert not execution.allow_directional and option.direction_policy is None
        assert fake.__dict__['start']() is marker
    assert execution.allow_directional and type(option.direction_policy) is GuardDirectionPolicy
    assert option.direction_policy.export()==b.read(registry.FOLDER/'guard.json')
    assert type(fake.roll_turn_option) is RollTurnOption
    assert list(fake.roll_turn_option.records)==b.read(registry.FOLDER/'turn.json')['records']
    assert type(fake.jump_policy_v2231b) is jump_policy.Adapter
    assert fake.jump_policy_v2231b.payload==branch.checked()[1]
    assert fake.human_restart_profile==spec and fake.human_animation_audit_only
    assert manager.guard_mix_prior is model.policy._guard_mix_prior
    assert manager.guard_mix_prior is registry.sync_replay(model,metadata,fake)
    mask=fake.action_masks()
    assert not mask[24] and mask.sum()==27
    try:
        b.install(spec,model,fake,metadata)
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate installation accepted')


@torch.no_grad()
def masked_checks(model,episodes):
    counts=dict(host=0,human=0)
    for ep in episodes:
        for side in counts:
            if side not in ep:continue
            with np.load(T/'batches'/ep[side]['name'],allow_pickle=False) as f:
                x,m=f['x'],f['m']
            assert len(x)==len(m)==ep[side]['n'] and m.shape[1]==28
            # V2231b adds jumps via the separate adapter after the ground head.
            m[:,24]=False
            for start in range(0,len(x),256):
                features=x[start:start+256]
                mask=m[start:start+256]
                for deterministic in (False,True):
                    a,_=model.predict(features,action_masks=mask,deterministic=deterministic)
                    idx=a.astype(np.int64)+np.array([0,9,12])
                    assert mask[np.arange(len(features))[:,None],idx].all()
                    assert not (a[:,2]==12).any()
                counts[side]+=len(features)
    return counts


def test(write=False):
    if not __debug__:
        raise RuntimeError('run without -O')
    torch.set_num_threads(1)
    torch.manual_seed(2249)
    package=validate_or_install()
    assert package['installed']
    for name in ('guard','jump','turn'):
        assert b.sha(registry.FOLDER/(name+'.json'))==b.sha(registry.prev.FOLDER/(name+'.json'))
    ck,digest,_=b.actor(2249)
    assert digest==registry.EXPECTED
    spec=human.offline(SimpleNamespace(version=2249,episodes=12,live=False))
    assert not spec['learning'] and not spec['jump_only'] and spec['branch']=='V2249'
    assert spec['variant']=='v2249_paired'
    assert human.trial_receipt(2249)['manifest_sha256']==digest
    cfg=b.read(human.d.LAST_HUMAN/'configuration.json')['arguments']
    flags=SimpleNamespace(**dict(cfg,resume=ck,root=ROOT,eval_episodes=12,validate_only=True))
    env=human.environment(spec,[0,0,human.d.probe.rule.FLOOR,human.d.probe.rule.HALF,.46],[0,0])
    assert b.validate(flags,False,True,None,env)==spec
    for branch_id in ('V2237','V2238','V2239','V2240','V2241','V2242','V2243','V2244','V2245','V2246','V2247','V2248'):
        try:
            b.validate(flags,False,True,None,dict(env,PVPBOT2_RESTART_JUMP_VARIANT=branch_id))
        except ValueError as exc:
            assert 'wrong V2249 profile' in str(exc)
        else:
            raise AssertionError('V2249 accepted '+branch_id+' descriptor')
    with patch.dict(os.environ,env,clear=True):
        model,meta,extra=load_checkpoint(ck,env=None,model_class=BoundaryMaskablePPO,
                                         device='cpu',restore_rng=False)
        assert registry.verified_model(model,meta['manifest'])
        norm=meta['normalization']['config']
        validate_frozen_release2225(model,meta,norm,meta['manifest']['full_tactics_configuration']['config'],flags)
        assert model.boundary_policy_version==extra['policy_version']==2249
        assert b.policy_type(2249)==model.policy_class
        for deferred in (True,False):
            attach_offline(spec,model,meta,deferred=deferred)
    from runs.analysis.human_feedback2249 import source49
    from runs.analysis.human_feedback2248.probe_mix48 import audit as audit_prior
    calibration=registry.read_calibration(registry.FOLDER,meta['manifest'])
    aux=meta['manifest']['auxiliary_trial']
    assert spec['calibration48_sha']==package['calibration48_sha']==aux['calibration48_sha']
    assert spec['calibration48_code']==package['calibration48_code']==aux['calibration48_code']
    assert b.sha(T/'source49.py')==package['replay_loader_sha']
    assert spec['calibration48_sha']==b.sha(registry.prev.FOLDER/'checkpoint'/registry.CALIBRATION)
    assert spec['calibration48_code']==b.sha(registry.CALIBRATION_CODE)
    mix=audit_prior(model,calibration)
    replay,replayed,_=source49.get(2249)
    assert replayed['manifest']==meta['manifest'] and replay is not model
    assert audit_prior(replay,calibration)==mix
    del replay,replayed
    state=torch.load(T/'trial01/state.pt',weights_only=True,map_location='cpu')
    tensors=model.policy.state_dict()
    assert tensors.keys()==state['policy'].keys()
    assert all(torch.equal(p,state['policy'][k]) for k,p in tensors.items())
    payload=b.read(ck.parent/'data.json')
    assert payload['source_version']==2248 and payload['source_sha']==b.actor(2248)[1]==registry.PARENT
    assert payload['paired_inputs']['next_v2248_01']['profile']==registry.PARENT
    assert payload['paired_inputs']['next_v2247_01']['profile']==registry.DATA_2247==b.actor(2247)[1]
    assert payload['paired_inputs']['next_v2246_01']['profile']==registry.DATA_2246==b.actor(2246)[1]
    assert payload['paired_inputs']['next_v2245_01']['profile']==registry.DATA_2245==b.actor(2245)[1]
    assert payload['paired_inputs']['next_v2244_01']['profile']==registry.DATA_2244==b.actor(2244)[1]
    assert payload['paired_inputs']['next_v2243_01']['profile']==registry.DATA_2243==b.actor(2243)[1]
    assert payload['paired_inputs']['next_v2242_01']['profile']==registry.DATA_2242==b.actor(2242)[1]
    assert payload['paired_inputs']['next_v2241_01']['profile']==registry.DATA_2241==b.actor(2241)[1]
    assert payload['paired_inputs']['next_v2240_01']['profile']==registry.DATA_2240==b.actor(2240)[1]
    assert payload['paired_inputs']['next_v2239_01']['profile']==registry.DATA_2239==b.actor(2239)[1]
    assert payload['paired_inputs']['next_v2237_01']['profile']==registry.DATA_2237==b.actor(2237)[1]
    assert payload['paired_inputs']['next_v2238_01']['profile']==registry.DATA_2238==b.actor(2238)[1]
    local_names=state.get('local_names',[])
    selection=b.read(T/'selection.json')
    assert all(b.sha(T/k)==v for k,v in selection['helpers'].items())
    assert registry.check_selection(payload['fit'])
    assert payload['fit']['local_trainer']==selection['trainer']
    assert payload['fit']['local_code']==selection['calibration_code']==b.sha(T/selection['trainer'])
    assert payload['fit']['local_kind']==selection['calibration']
    assert payload['fit']['local_steps']==selection['epochs']>0
    assert local_names==[k for k,_ in model.policy.named_parameters() if k.startswith('spacing_light_readout.net.')]
    assert len(local_names)==4 and not set(local_names).intersection(state['names'])
    assert len(state['local_adam']['state'])==len(local_names)
    assert all(int(row['step'])==payload['fit']['local_steps'] for row in state['local_adam']['state'].values())
    roll_names=state['roll_names']
    assert roll_names==[k for k,_ in model.policy.named_parameters() if k.startswith('defense_roll_readout.net.')]
    assert len(roll_names)==4 and not set(roll_names).intersection(state['names']+local_names)
    assert len(state['roll_adam']['state'])==len(roll_names)
    assert all(int(row['step'])==payload['fit']['roll_steps'] for row in state['roll_adam']['state'].values())
    assert payload['fit']['roll_code']==b.sha(T/'roll49.py') and payload['fit']['roll_evidence']==b.sha(T/'window.json')
    counts=masked_checks(model,payload['episodes'])
    assert counts==meta['manifest']['auxiliary_trial']['training_stats']['samples']
    receipt=dict(version=2249,profile=spec,loaded=True,actor_equals_fit=True,mode='offline preparation only',
                 trials_started=0,expected_episodes=12,eligibility_checks=2*sum(counts.values()),
                 unique_rows=counts,training_enabled=False,package=package,immediate_attachment=True,
                 deferred_attachment=True,unchanged_jump=True,unchanged_turn=True,unchanged_guard=True,
                 reset_calibration_inherited=True,reset_calibration=mix,reset_audit_synchronized=True,replay_loader_verified=True,
                 calibrated_reset_sha=spec['calibration48_sha'],calibrated_reset_code=spec['calibration48_code'],
                 parent_descriptor_rejected=True,prior_trial_descriptor_rejected=True,duplicate_rejected=True,
                 roll_calibration_parameters=len(roll_names),light_calibration_parameters=len(local_names),light_calibration_games=payload['fit'].get('local_games',0),
                 manifest_sha=digest,script=b.sha(Path(__file__)),registry=b.sha(Path(registry.__file__)),
                 launcher=b.sha(Path(human.__file__)),binding=b.sha(Path(b.__file__)),
                 train_live=b.sha(ROOT/'scripts/train_live.py'))
    if write:
        (T/'preflight.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt,indent=2),flush=True)
    return receipt


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='save preflight.json')
    test(parser.parse_args().write)
