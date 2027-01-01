"""Fuse a closed host PPO update with that batch's masked physical demonstrations."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_human_clone_dataset import build, read, sha
from train_human_clone import dataset
from pvpbot2.boundary_ppo import BoundaryMaskablePPO
from pvpbot2.checkpoint import load_checkpoint, save_checkpoint, capture_rng_state, restore_rng_state
from pvpbot2.model_migration import parameter_hashes, optimizer_state_hashes


def check_source(run, source):
    summary = read(run/'run_summary.json')
    folder = run/'human_partner'
    receipt = read(folder/'collection.json')
    peer = read(folder/'human_capture_result.json')
    bouts = [json.loads(line) for line in (run/'episodes.jsonl').read_text(encoding='utf8').splitlines()]
    version = read(source/'manifest.json')['manifest']['policy_version']
    if (not receipt['raw_data_verified'] or not receipt['paired_release']['peer_processes_quiet']
            or receipt['run_id'] != summary['run_id'] or peer['journal_error']
            or peer['human_side'] != 'partner' or peer['automated_combat_requests_allowed']
            or peer['PPO_updates'] or peer['rounds'] != len(bouts) or not bouts
            or summary['status'] != 'stopped_after_bounded_run' or summary['evaluations']
            or len(summary['training_batches']) != 1 or Path(summary['latest_recoverable_candidate']) != source
            or source.parent != run/'candidates'
            or read(source/'manifest.json')['manifest']['run_id'] != summary['run_id']):
        raise ValueError('unmatched human capture or incomplete host update')
    batch = summary['training_batches'][0]
    ids = []
    for i, bout in enumerate(bouts, 1):
        if (bout['episode_id'] != f"{summary['run_id']}:D_pvp:{i}" or bout['policy_version'] != version-1
                or not bout['terminal'] or bout['truncated'] or bout['opponent_style'] != 'human335_v1'
                or not bout['final_receipt_id']):
            raise ValueError('missing human round receipt')
        ids.append(i)
    if (sum(b['steps'] for b in bouts) != batch['sampled_steps'] or not batch['rollout']['optimizer_completed']
            or batch['policy_version'] != version):
        raise ValueError('unmatched PPO steps')
    with (folder/'human_inputs.jsonl').open('rb') as f:
        if sum(1 for _ in f) != peer['input_events']:
            raise ValueError('input journal incomplete')
    return ids, batch['sampled_steps']


def learn(run, source, data, out):
    torch.set_num_threads(1)
    ids, host_steps = check_source(run, source)
    if not data.exists():
        build(source, run/'human_partner', data, closed_rounds=ids)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gen = {'scenario':np.random.default_rng(0)}
    model, meta, extra = load_checkpoint(source, env=None, model_class=BoundaryMaskablePPO,
                                         generators=gen, device=device)
    rng = capture_rng_state(gen)
    normal = meta['normalization']['config']
    digest = sha(source/'manifest.json')
    sets, hashes = {}, {}
    for split in (['train','validation'] if len(ids)>1 else ['train']):
        arrays, proof = dataset(data/split,normal)
        rounds = {r['round'] for r in read(data/split/'source_rows.json')}
        expected = set(ids[:-1] or ids) if split=='train' else {ids[-1]}
        paths = [source/'manifest.json', run/'human_partner/samples.jsonl', run/'human_partner/human_inputs.jsonl']
        if (rounds != expected or proof['source_evidence'] != {str(p):sha(p) for p in paths}
                or proof['validation_rounds'] != (ids[-1:] if len(ids)>1 else [])):
            raise ValueError('human labels must match the exact branch, inputs and whole-game split')
        sets[split] = [torch.as_tensor(a, device=device) for a in arrays]
        hashes[split] = proof['dataset_sha256']
    policy = model.policy
    policy.set_training_mode(False)
    params = dict(policy.named_parameters())
    flags = {k:v.requires_grad for k,v in params.items()}
    actor = [k for k in params if flags[k] and 'value' not in k and 'animation_embedding' not in k]
    before = parameter_hashes(model)
    adam = optimizer_state_hashes(model)
    for k,p in params.items():
        p.requires_grad_(k in actor)
    # One small auxiliary pass. Never feed human actions into PPO likelihood ratios.
    # A new optimizer keeps the PPO momentum and its counters independent.
    rate = 2e-6 * min(1., 15 / ((len(sets['train'][0])+127)//128))
    opt = torch.optim.Adam([params[k] for k in actor], lr=rate, eps=1e-5)
    def logp(batch):
        obs,actions,masks = batch
        return policy.get_distribution(obs,action_masks=masks).log_prob(actions)
    @torch.no_grad()
    def score():
        return {name:torch.cat([logp([a[i:i+128] for a in xs]) for i in range(0,len(xs[0]),128)])
                for name,xs in sets.items()}
    old = score()
    steps = 0
    train = sets['train']
    order = np.random.default_rng(1218).permutation(len(train[0]))
    for i in range(0,len(order),128):
        batch = [a[order[i:i+128]] for a in train]
        loss = -logp(batch).mean()
        if not torch.isfinite(loss) or loss.item() > 1e4:
            raise ValueError('unusable demonstration likelihood')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([params[k] for k in actor],.5,error_if_nonfinite=True)
        opt.step()
        steps += 1
    opt.zero_grad(set_to_none=True)
    for k,p in params.items():
        p.requires_grad_(flags[k])
    new = score()
    after = parameter_hashes(model)
    changed = {k for k in before if before[k]!=after[k]}
    if not changed or not changed.issubset(actor) or adam!=optimizer_state_hashes(model):
        raise ValueError('unexpected critic or PPO optimizer change')
    metrics = {}
    for key,values in new.items():
        delta = values-old[key]
        metrics[key]=dict(rows=len(values),nll_before=float(-old[key].mean()),
                          nll_after=float(-values.mean()),mean_abs_logp_change=float(delta.abs().mean()))
        if not torch.isfinite(delta).all() or delta.abs().mean().item()>.05:
            raise ValueError('demonstration update too large')
    if metrics['train']['nll_after']>=metrics['train']['nll_before']:
        raise ValueError('demonstration loss did not improve')
    report = dict(method='host_ppo_then_masked_human_imitation_v1', run=run.name,
        ppo_checkpoint=str(source), ppo_sha256=digest, ppo_steps=host_steps, demo_rows=len(order),
        train_games=ids[:-1] or ids, validation_games=ids[-1:] if len(ids)>1 else [],
        dataset_sha256=hashes, actor_steps=steps, lr=rate, critic_unchanged=True, ppo_adam_unchanged=True,
        tactics=dict(Counter(train[1][:,2].cpu().tolist())),metrics=metrics, automatic_promotion=False,
        script_sha256=sha(Path(__file__)), replay_sha256=sha(ROOT/'scripts/build_human_clone_dataset.py'))
    model.boundary_policy_version += 1
    v = model.boundary_policy_version
    if isinstance(extra,dict):
        extra['policy_version']=v
    manifest = dict(meta['manifest'], policy_id=f'main_human_joint_v{v}', policy_version=v,
                    human_practice_update=report, status='human_joint_candidate', learning_role='main')
    restore_rng_state(rng,gen)
    save_checkpoint(model,out,manifest=manifest,extra_state=extra,fixed_normalization=normal,generators=gen)
    check,_,_ = load_checkpoint(out,env=None,model_class=BoundaryMaskablePPO,restore_rng=False)
    if (parameter_hashes(check)!=after or optimizer_state_hashes(check)!=adam
            or check.num_timesteps!=meta['num_timesteps'] or check._n_updates!=meta['n_updates']
            or sha(source/'manifest.json')!=digest):
        raise ValueError('joint checkpoint failed reload verification')
    (out/'human_update.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('run','source','data','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    a=parser.parse_args()
    learn(a.run.resolve(),a.source.resolve(),a.data.resolve(),a.out.resolve())
