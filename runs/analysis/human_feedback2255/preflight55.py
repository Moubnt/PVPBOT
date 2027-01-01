"""Offline V2255 registration, evaluator attachment and masked action checks."""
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
from runs.analysis.human_feedback2255 import registry55 as registry
from runs.analysis.human_feedback2255.package55 import validate_or_install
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
    fake.run_id='preflight-2255'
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
            with np.load(registry.batch_folder(ep['group'])/ep[side]['name'],allow_pickle=False) as f:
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
    from runs.analysis.human_feedback2249.build.offline49 import offline_only
    offline_only()
    torch.manual_seed(2255)
    package=validate_or_install()
    assert package['installed']
    for name in ('guard','jump','turn'):
        assert b.sha(registry.FOLDER/(name+'.json'))==b.sha(registry.prev.FOLDER/(name+'.json'))
    ck,digest,_=b.actor(2255)
    assert digest==registry.EXPECTED
    spec=human.offline(SimpleNamespace(version=2255,episodes=6,live=False))
    assert not spec['learning'] and not spec['jump_only'] and spec['branch']=='V2255'
    assert spec['variant']=='v2255_paired'
    assert human.trial_receipt(2255)['manifest_sha256']==digest
    cfg=b.read(human.d.LAST_HUMAN/'configuration.json')['arguments']
    flags=SimpleNamespace(**dict(cfg,resume=ck,root=ROOT,eval_episodes=6,validate_only=True))
    env=human.environment(spec,[0,0,human.d.probe.rule.FLOOR,human.d.probe.rule.HALF,.46],[0,0])
    assert b.validate(flags,False,True,None,env)==spec
    for branch_id in ('V2237','V2238','V2239','V2240','V2241','V2242','V2243','V2244','V2245','V2246','V2247','V2248','V2249','V2250','V2251','V2252','V2253','V2254'):
        try:
            b.validate(flags,False,True,None,dict(env,PVPBOT2_RESTART_JUMP_VARIANT=branch_id))
        except ValueError as exc:
            assert 'wrong V2255 profile' in str(exc)
        else:
            raise AssertionError('V2255 accepted '+branch_id+' descriptor')
    with patch.dict(os.environ,env,clear=True):
        model,meta,extra=load_checkpoint(ck,env=None,model_class=BoundaryMaskablePPO,
                                         device='cpu',restore_rng=False)
        assert registry.verified_model(model,meta['manifest'])
        norm=meta['normalization']['config']
        validate_frozen_release2225(model,meta,norm,meta['manifest']['full_tactics_configuration']['config'],flags)
        assert model.boundary_policy_version==extra['policy_version']==2255
        assert b.policy_type(2255)==model.policy_class
        for deferred in (True,False):
            attach_offline(spec,model,meta,deferred=deferred)
    from runs.analysis.human_feedback2255 import source55
    from runs.analysis.human_feedback2248.probe_mix48 import audit as audit_prior
    calibration=registry.read_calibration(registry.FOLDER,meta['manifest'])
    aux=meta['manifest']['auxiliary_trial']
    assert spec['calibration48_sha']==package['calibration48_sha']==aux['calibration48_sha']
    assert spec['calibration48_code']==package['calibration48_code']==aux['calibration48_code']
    assert b.sha(T/'source55.py')==package['replay_loader_sha']
    assert spec['calibration48_sha']==b.sha(T/'trial01'/registry.CALIBRATION)==b.sha(registry.prev.FOLDER/'checkpoint'/registry.CALIBRATION)
    assert spec['calibration48_code']==b.sha(registry.CALIBRATION_CODE)
    mix=audit_prior(model,calibration)
    replay,replayed,_=source55.get(2255)
    assert replayed['manifest']==meta['manifest'] and replay is not model
    assert audit_prior(replay,calibration)==mix
    del replay,replayed
    state=torch.load(T/'trial01/state.pt',weights_only=True,map_location='cpu')
    tensors=model.policy.state_dict()
    assert tensors.keys()==state['policy'].keys()
    assert all(torch.equal(p,state['policy'][k]) for k,p in tensors.items())
    payload=b.read(ck.parent/'data.json')
    assert payload['source_version']==2254 and payload['source_sha']==b.actor(2254)[1]==registry.PARENT
    assert registry.prev.EXPECTED==registry.PARENT and registry.PARENT!=registry.DATA_2252
    assert all(b.sha(registry.FOLDER/(name+'.json'))==b.sha(registry.prev.FOLDER/(name+'.json')) for name in ('turn','guard','jump'))
    assert registry.refresh_receipt()==b.read(registry.FOLDER/'components.json')['refresh']
    assert registry.valid_results(payload['episodes'],payload['paired_inputs'])
    assert registry.valid_roster(payload['episodes'],payload['paired_inputs'])
    assert registry.valid_parameters(payload['fit']) and registry.check_selection(payload['fit'])
    assert set(state['names'])==registry.CORE_PARAMETERS
    assert bool(state.get('spacing_adam'))==payload['fit']['spacing_fit']
    assert not payload['fit']['spacing_fit'] and not state.get('spacing_adam')
    counts=masked_checks(model,payload['episodes'])
    assert counts==meta['manifest']['auxiliary_trial']['training_stats']['samples']
    receipt=dict(version=2255,profile=spec,loaded=True,actor_equals_fit=True,mode='offline preparation only',
                 trials_started=0,expected_episodes=6,eligibility_checks=2*sum(counts.values()),
                 unique_rows=counts,training_enabled=False,package=package,immediate_attachment=True,
                 deferred_attachment=True,unchanged_jump=True,unchanged_turn=spec['turn_sha256']==b.sha(registry.prev.FOLDER/'turn.json'),unchanged_guard=spec['guard_sha256']==b.sha(registry.prev.FOLDER/'guard.json'),
                 reset_calibration_inherited=True,reset_coefficients_equivalent=True,reset_calibration=mix,reset_audit_synchronized=True,replay_loader_verified=True,
                 calibrated_reset_sha=spec['calibration48_sha'],calibrated_reset_code=spec['calibration48_code'],
                 parent_descriptor_rejected=True,prior_trial_descriptor_rejected=True,duplicate_rejected=True,
                 roll_calibration_parameters=0,light_calibration_parameters=0,light_calibration_games=payload['fit'].get('spacing_games',0),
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
