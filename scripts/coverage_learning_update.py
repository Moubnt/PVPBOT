"""Boundary-only collection/update of the coverage positioning policy.

Complete learner training episodes provide the mirrored, validated HP return.
Evaluation episodes never enter this dataset. A candidate is exported without
deploying it; comparison/adoption is a separate boundary operation.
"""
import argparse,hashlib,json,sys,shutil
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pvpbot2.coverage_learning import update


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
def lines(p):
    with Path(p).open(encoding='utf8') as f:
        for line in f:
            if line.strip():yield json.loads(line)


def collect(run,private,manifest):
    summary=read(run/'run_summary.json')
    windows=[]
    for b in summary.get('training_batches',[]):
        if not b.get('rollout',{}).get('optimizer_completed'):continue
        events=b['recent_collector_events']
        begin=next(e['at'] for e in events if e['event']=='collection_begin')
        end=next(e['at'] for e in events if e['event']=='collection_closed_at_boundary')
        windows.append((begin,end))
    episodes={e['episode_id']:e for e in lines(run/'episodes.jsonl') if
        e.get('opponent_style')=='frame_coverage_v1' and e.get('final_receipt_id') and
        e.get('boundary_kind') in ('death','time_limit') and
        any(lo<=e['started_at']<e['ended_at']<=hi for lo,hi in windows)}
    # Join using the actual arm acknowledgement, not assumptions about rounds.
    round_to_episode={}
    for e in lines(run/'events.jsonl'):
        if e.get('event')=='start_commit_dispatched':
            b=e['start_barrier'];ep=b['trial_id'];peer=b['peer_arm_proof']
            if ep in episodes:round_to_episode[f"{peer['run_id']}:opponent:{peer['round_id']}"]=ep
    choices=defaultdict(list)
    for e in lines(private):
        if e.get('event')=='coverage_learning_choice' and e.get('round_id') in round_to_episode:
            choices[round_to_episode[e['round_id']]].append(e)
    damage=defaultdict(lambda:dict(self=0.,enemy=0.,self_normalized=0.,enemy_normalized=0.))
    seen={};invalid=set()
    for t in lines(run/'transitions.jsonl'):
        if t.get('event')!='transition':continue
        ep=t['before']['episode_id']
        if ep not in episodes:continue
        if not t.get('trainable',False):invalid.add(ep)
        for h in t.get('hp_events',[]):
            if h['kind']!='damage' or h['scope']!='combat':continue
            # A micro HP edge and its verified original-life terminal settlement
            # can share the same sequence/time. They are distinct damage events.
            # Keep exact duplicate receipts idempotent; reject conflicting ones.
            key=(ep,h['actor'],h.get('identity'),h.get('source'),
                 h['event_sequence'],h.get('interval_start'),h['interval_end'],
                 (h.get('proof') or {}).get('settlement_id'))
            if key in seen:
                if seen[key] != h:
                    raise ValueError('conflicting coverage HP event receipt')
                continue
            seen[key]=h;damage[ep][h['actor']]+=h['amount']
            damage[ep][h['actor']+'_normalized']+=h['amount']/h['max_hp']
    result=[]
    expected=hashlib.sha256(json.dumps(manifest['coverage_learning'],sort_keys=True).encode()).hexdigest()
    for ep,e in episodes.items():
        if ep in invalid or not choices[ep]:continue
        d=damage[ep]
        if abs(d['self']-e['damage_taken'])>1e-6 or abs(d['enemy']-e['damage_dealt'])>1e-6:
            raise ValueError('coverage HP audit does not match complete episode')
        result.append(dict(episode_id=ep,mode='train',complete=True,boundary_kind=e['boundary_kind'],
            opponent_hp_return=d['self_normalized']-d['enemy_normalized'],choices=choices[ep],
            coverage_policy_sha256=expected,source_run=str(run),damage=d))
    return dict(episodes=result,training_windows=windows,excluded_untrusted_episodes=sorted(invalid),
        evaluation_used=False,policy_version=manifest['coverage_learning']['version'])


def harvest(run,destination):
    """Read-only post-stop export. Does not start or acquire either controller."""
    destination=Path(destination)
    if (destination/'dataset.json').exists():return read(destination/'dataset.json')
    job=read(ROOT/'runs/jobs'/run.name/'job.json');args=job['arguments']
    if '--frozen-opponent-bundle' not in args:return None
    bundle=read(args[args.index('--frozen-opponent-bundle')+1]);mp=ROOT/bundle['manifest_path'];manifest=read(mp)
    if 'coverage_learning' not in manifest:return None
    summary=read(run/'run_summary.json')
    if not any(e.get('opponent_style')=='frame_coverage_v1' for e in lines(run/'episodes.jsonl')):return None
    from pvpbot.remote.protocol import load_link_config
    from pvpbot.remote.client import pull_file
    peer=read(ROOT/'configs/local/dual_machine_peer.json');config=load_link_config(ROOT)
    pull_file(ROOT,peer['host'],config,f"runs/{summary['run_id']}/partner/opponent_private.jsonl",destination/'opponent_private.jsonl')
    result=collect(run,destination/'opponent_private.jsonl',manifest)
    result.update(bundle_path=args[args.index('--frozen-opponent-bundle')+1],
        private_log_sha256=hashlib.sha256((destination/'opponent_private.jsonl').read_bytes()).hexdigest())
    write(destination/'dataset.json',result)
    return result


def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='mode',required=True)
    c=sp.add_parser('collect');c.add_argument('--run',type=Path,required=True);c.add_argument('--private',type=Path,required=True);c.add_argument('--bundle',type=Path,required=True);c.add_argument('--output',type=Path,required=True)
    u=sp.add_parser('update');u.add_argument('--bundle',type=Path,required=True);u.add_argument('--datasets',type=Path,nargs='+',required=True);u.add_argument('--completed-main-chains',type=Path,nargs='+',required=True);u.add_argument('--output',type=Path,required=True);u.add_argument('--optimizer',type=Path)
    a=p.parse_args();bundle=read(a.bundle);mp=ROOT/bundle['manifest_path'];manifest=read(mp)
    if hashlib.sha256(mp.read_bytes()).hexdigest()!=bundle['manifest_sha256']:raise ValueError('bundle hash')
    if a.mode=='collect':
        result=collect(a.run,a.private,manifest);write(a.output,result);print(dict(episodes=len(result['episodes']),output=str(a.output)));return
    chains=[read(x) for x in a.completed_main_chains]
    if len(set(map(lambda x:str(x.resolve()),a.completed_main_chains)))<4 or any(
        c['status'] not in ('completed_all_segments','completed_time_limit') or
        c.get('completed_batches',0)<5 or c.get('active_attempt') is not None or c.get('pending_attempt') is not None
        for c in chains):raise ValueError('four completed distinct main chains with at least five updates each required')
    if not a.output.resolve().is_relative_to(ROOT/'runs'):raise ValueError('candidate outside project runs')
    if a.output.exists():raise ValueError('candidate destination exists')
    episodes=[e for f in a.datasets for e in read(f)['episodes']]
    permitted_runs={str(Path(t['run']).resolve()) for c in chains for t in c.get('attempts',[])}
    if any(str(Path(e['source_run']).resolve()) not in permitted_runs for e in episodes):raise ValueError('dataset outside recorded main chains')
    expected=hashlib.sha256(json.dumps(manifest['coverage_learning'],sort_keys=True).encode()).hexdigest()
    if any(e['coverage_policy_sha256']!=expected for e in episodes):raise ValueError('mixed coverage behavior versions')
    import torch
    opt=None
    if a.optimizer:
        saved=torch.load(a.optimizer,map_location='cuda',weights_only=False)
        if saved['coverage_policy']!=manifest['coverage_learning']:raise ValueError('coverage optimizer/policy mismatch')
        opt=saved['optimizer']
    elif manifest['coverage_learning']['version']!=0:
        raise ValueError('continuing coverage policy requires its saved optimizer')
    new,opt,proof=update(manifest['coverage_learning'],episodes,optimizer_state=opt)
    a.output.mkdir(parents=True)
    for name in ('model.zip','equipment.json'):shutil.copyfile(mp.parent/name,a.output/name)
    manifest['coverage_learning']=new;write(a.output/'manifest.json',manifest)
    bundle.update(manifest_path=(a.output/'manifest.json').resolve().relative_to(ROOT).as_posix(),manifest_sha256=hashlib.sha256((a.output/'manifest.json').read_bytes()).hexdigest(),equipment_path=(a.output/'equipment.json').resolve().relative_to(ROOT).as_posix())
    write(a.output/'bundle.json',bundle)
    torch.save(dict(optimizer=opt,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),coverage_policy=new,source_datasets=list(map(str,a.datasets)),chains=list(map(str,a.completed_main_chains))),a.output/'coverage_optimizer.pt')
    proof.update(frozen892_weights_unchanged=True,source_model_sha256=manifest['weights_sha256'],adopted=False,requires_same_learner_coverage_and_HP_comparison=True)
    write(a.output/'update_proof.json',proof);print(json.dumps(proof))


if __name__=='__main__':main()
