"""Verify and store only the offline native checkpoint under trial01/sealed.

The registered live package, optional movement modules and publication decisions
are separate. No model registration, network access or game actions here.
"""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4
import os
import pickle
import shutil

from fit49 import (
    BASE, V, TRAIN, T, OLD, H, ROLES, GAMES, src, params, optimizer_state_hashes,
    lineage, parent_check, read, write, sha, torch, np, bind, validate_card, runtime,
)
from check49 import load_update
from credit49 import trainable, RECIPES
from pvpbot2.neutral_light_readout import verified_model as verified_heads

DEST = TRAIN / 'sealed'
UNCHANGED = ('frame_data', 'fixed_normalization', 'policy_training_scope', 'full_tactics_configuration',
             'arguments', 'policy_class', 'running_heavy_readout', 'neutral_light_readout')


def verify_model(obj, meta, parent, digest):
    assert obj.boundary_policy_version == meta['policy_version'] == V
    assert all(meta[k] == parent[k] for k in UNCHANGED)
    assert meta['human_restart_parent_sha256'] == meta['auxiliary_trial']['parent_sha'] == digest
    assert meta['auxiliary_trial']['source_weights_version'] == BASE
    assert verified_heads(obj, read(H / 'v2229/checkpoint/manifest.json')['manifest'])


def seal():
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '':
        os.environ.pop('CUDA_VISIBLE_DEVICES')
    # The parent stores the real CUDA RNG as well. Fitting and all model loads
    # use CPU. Do not claim a restored RNG if its device is missing.
    assert __debug__ and torch.cuda.device_count() == 1
    runtime()
    assert not DEST.exists()
    base, digest, sig = bind.actor(BASE)
    parent = lineage()
    card = read(T / 'batch.json')
    mapper = validate_card(card)
    fit = read(TRAIN / 'fit.json')
    drift = read(TRAIN / 'drift.json')
    state = load_update()
    assert drift['fit'] == sha(TRAIN / 'fit.json') and drift['script'] == sha(T / 'check49.py')
    assert drift['joint'] == sha(OLD / 'check31.py')
    for side in ROLES:
        stats = drift['result'][side]
        assert stats['fixed_jump'] and stats['same_values'] and stats['unchanged_support']
        assert stats['n'] == fit['samples'][side] == sum(e[side]['n'] for e in card['episodes'] if side in e)
    gen = {'scenario': np.random.default_rng(0)}
    obj, desc, extra = src.get(BASE, generators=gen)
    assert parent_check(obj, desc['manifest'])
    before = optimizer_state_hashes(obj)
    rng = src.n.capture_rng_state(gen)
    original_rng = pickle.loads((base / 'rng.pkl').read_bytes())
    assert src.s.collect.fit.equal(original_rng, rng)
    from fit49 import config
    config(fit['setting'])
    local_names=[k for k,_ in obj.policy.named_parameters() if k.startswith('spacing_light_readout.net.')]
    assert state['local_names']==local_names and len(local_names)==4
    assert fit['local_code']==sha(T/fit['local_trainer']) and fit['local_evidence']==sha(T/'space.json')
    assert fit['local_refit_equal'] and fit['local_games']==216
    roll_names=[k for k,_ in obj.policy.named_parameters() if k.startswith('defense_roll_readout.net.')]
    assert len(roll_names)==4 and roll_names==state['roll_names']
    assert fit['roll_refit_equal'] and fit['roll_code']==sha(T/'roll49.py') and fit['roll_evidence']==sha(T/'window.json')
    roll=torch.optim.Adam(obj.policy.defense_roll_readout.net.parameters(),lr=.012)
    roll.load_state_dict(state['roll_adam'])
    assert len(roll.state)==len(roll_names)
    for param,row in roll.state.items():
        assert int(row['step'])==fit['roll_steps']
        for key in ('exp_avg','exp_avg_sq'):
            assert row[key].shape==param.shape and torch.isfinite(row[key]).all()
    eligible = trainable(obj.policy,fit['setting']) if fit['setting'] in RECIPES else params(obj.policy)
    changed = []
    for key, old in obj.policy.state_dict().items():
        current = state['policy'][key]
        if not torch.equal(current, old):
            assert (key in eligible or key in local_names or key in roll_names) and torch.isfinite(current).all()
            changed.append(key)
    assert changed and changed == fit['parameters'] and list(eligible) == state['names']
    obj.policy.load_state_dict(state['policy'], strict=True)
    opt = torch.optim.Adam(eligible.values(), lr=fit['rate'], eps=1e-5)
    opt.load_state_dict(state['adam'])
    assert opt.state and all(int(r['step']) == fit['steps'] and torch.isfinite(r['exp_avg']).all()
                             and torch.isfinite(r['exp_avg_sq']).all() for r in opt.state.values())
    local=torch.optim.Adam(obj.policy.spacing_light_readout.net.parameters(),lr=.008)
    local.load_state_dict(state['local_adam'])
    assert len(local.state)==len(local_names)
    for param,row in local.state.items():
        assert int(row['step'])==fit['local_steps']
        for key in ('exp_avg','exp_avg_sq'):
            assert row[key].shape==param.shape and torch.isfinite(row[key]).all()
    obj.boundary_policy_version = V
    extra['policy_version'] = V
    stage = TRAIN / ('.sealing-' + uuid4().hex)
    stage.mkdir()
    jump = parent['jump_weights_sha256']
    shutil.copyfile(H / 'v2231b/weights.json', stage / 'jump.json')
    assert jump == sha(stage / 'jump.json') == fit['jump_weights_sha256']
    from runs.analysis.human_feedback2248.calibration48 import attach
    cal=read(TRAIN/'calibration48.json')
    assert fit['calibration48_sha']==sha(TRAIN/'calibration48.json') and fit['calibration48_code']==sha(T/'../human_feedback2248/calibration48.py')
    assert cal==fit['calibration48']
    info = dict(parent_profile=parent, jump_files={k: sha(OLD / k) for k in
                ('contexts.py', 'jump_policy.py', 'fit_jump.py')},
                jump_weights_sha256=jump, jump_branch_frozen=True, physical_mapper=mapper,
                mapping_projected=False, source_sha=digest, source_version=BASE, policy_version=V,
                human_only=True, machine_training=False, automatic_promotion=False,
                extra_labels=0, extra_rules=0, training_algorithm=fit['method'],
                episodes=card['episodes'], fit=fit, distribution_check=drift, paired_inputs=card['sources'],
                settings=card['settings'], reward=card['config'], offline_state=str(TRAIN / 'state.pt'),
                offline_state_sha=fit['state'], rule_signature=sig, build=sha(__file__))
    write(stage / 'data.json', info)
    aux = dict(calibration48_sha=fit['calibration48_sha'],calibration48_code=fit['calibration48_code'],method=fit['method'], data=str(DEST / 'data.json'), data_sha256=sha(stage / 'data.json'),
               parent_sha=digest, source_weights_version=BASE, adapter=sig,
               training_stats=dict(samples=fit['samples'], games=GAMES, steps=fit['steps'], paired=True,
                                   offline_state_sha=fit['state']),
               new_ppo_updates=0, old_ppo_replays=0, automatic_promotion=False, weights_changed=changed)
    meta = deepcopy(desc['manifest'])
    meta.update(jump_weights_sha256=jump, inherited_adapter=parent['components_sha256'],
                policy_id='human_restart_v2249', policy_version=V, status='requires_frozen_human_validation',
                resume_from=str(base), human_restart_parent_sha256=digest, auxiliary_trial=aux)
    meta['ground30'].update(original=str(base), sha=digest, version=BASE, weights_unchanged=False,
                            automatic_promotion=False)
    verify_model(obj, meta, desc['manifest'], digest)
    src.n.restore_rng_state(rng, gen)
    checkpoint = stage / 'checkpoint'
    src.n.save_checkpoint(obj, checkpoint, manifest=meta, extra_state=extra, generators=gen,
                          fixed_normalization=desc['normalization']['config'])
    shutil.copyfile(TRAIN/'calibration48.json',checkpoint/'calibration48.json')
    loaded, verified, restored = src.n.load_checkpoint(
        checkpoint, env=None, model_class=src.n.BoundaryMaskablePPO, device='cpu', restore_rng=False)
    assert restored['policy_version'] == V and restored['restart_requires_new_episode']
    assert not restored['optimizer_tainted']
    attach(loaded.policy,read(checkpoint/'calibration48.json'))
    verify_model(loaded, verified['manifest'], desc['manifest'], digest)
    assert optimizer_state_hashes(loaded) == before == optimizer_state_hashes(obj)
    assert src.s.collect.fit.equal(original_rng, pickle.loads((checkpoint / 'rng.pkl').read_bytes()))
    assert verified['normalization'] == desc['normalization']
    for k, val in loaded.policy.state_dict().items():
        assert torch.equal(val, state['policy'][k])
    receipt = dict(version=V, jump_sha=jump, inherited_adapter=parent['components_sha256'],
                   path=str(DEST / 'checkpoint'), sha=sha(checkpoint / 'manifest.json'), parent=digest,
                   adapter=sig, native_checkpoint=True, weights_checked=True, rng_checked=True,
                   optimizer_checked=True, requires_frozen_validation=True, automatic_promotion=False,
                   scope='human_only', readout=meta['running_heavy_readout']['version'],
                   neutral_readout=meta['neutral_light_readout']['version'])
    write(stage / 'ready.json', receipt)
    assert stage.resolve().parent == DEST.resolve().parent == TRAIN.resolve() and not DEST.exists()
    stage.rename(DEST)
    print('offline checkpoint verified', receipt['sha'], flush=True)


if __name__ == '__main__':
    seal()
