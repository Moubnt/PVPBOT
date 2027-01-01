"""Comparable frozen exam panels, independent of wall-clock time and per-frame reward."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def exam_outcome(game):
    raw=game.get('outcome')
    if (raw is None and game.get('boundary_kind')=='time_limit' and game.get('terminal') is True
            and game.get('episode_id') and str(game.get('drain_proof_id','')).startswith(game['episode_id']+':drain_complete:')
            and len(game.get('final_hp') or [])==2 and all(hp>0 for hp in game['final_hp'])):
        return 'timeout'
    return raw


def fractional_exchange(games, hp_field):
    """Net fractions removed per bout, using the two separate health pools."""
    net = []
    for game in games:
        hp = game.get(hp_field)
        dealt,taken=game.get('damage_dealt'),game.get('damage_taken')
        if (not isinstance(hp, (tuple, list)) or len(hp) != 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in hp)
                or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (dealt,taken))):
            return None
        net.append(dealt / hp[1] - taken / hp[0])
    return mean(net) if net else None

def frozen_pair_summary(batch, configuration, *, seed=None):
    pair=configuration['training_only_opponent_pair']
    peers=[configuration['frozen_model_opponent']['manifest_sha256'], pair['alternate']['manifest_sha256']]
    records={sha:dict(version=version,sha=sha,steps=0,outcomes=Counter())
             for sha,version in zip(peers,pair['versions'],strict=True)}
    bouts=batch['frozen_opponent_bouts']
    if pair.get('selection') == 'paired_training_only':
        detail=batch['rollout']['paired']
        games=detail['episodes']
        total=detail['host_steps'] + detail['peer_steps']
        if (not games or len(games)!=len(bouts) or total!=batch['sampled_steps']
                or len({g['receipt'] for g in games})!=len(games)
                or len({x['episode_id'] for x in bouts})!=len(bouts)
                or sum(g['count'] for g in games)!=detail['peer_steps']
                or sum(x['steps'] for x in bouts)!=detail['host_steps']
                or pair['versions'][1]!=batch['policy_version']-1
                or any(not 0 < detail['optimizer_coverage'][k]['unique'] <= detail[k+'_steps']
                       for k in ('host','peer'))
                or any(x['opponent_arm_verified_sha']!=peers[1] or x['opponent_model_manifest_sha256']!=peers[1]
                       or x['policy_version']!=pair['versions'][1] or not x['terminal'] or x['truncated']
                       or x['episode_id']!=g['host_episode'] or g['source']['policy_version']!=x['policy_version']
                       for x,g in zip(bouts,games))):
            raise ValueError('双侧采样的对局、更新步数或版本不一致')
        return dict(paired=True,version=pair['versions'][1],games=len(games),
                    rejected_peer_bouts=sum(int(not g['count']) for g in games),
                    host_steps=detail['host_steps'],peer_steps=detail['peer_steps'],
                    optimizer_coverage=detail['optimizer_coverage'],both_sampled=True)
    # train_live alternates the starting seat by seed AND one-based batch.
    # Older logs may lack the seed. Still validate every peer's arm receipt.
    if not bouts or (seed is not None and
            bouts[0]['opponent_model_manifest_sha256'] != peers[(seed+batch['batch']) % 2]):
        raise ValueError('混合采样首场陪练与训练种子指定的顺序不符')
    previous=None
    ids=set()
    for bout in bouts:
        peer=bout['opponent_model_manifest_sha256']
        if (peer not in records or peer!=bout['opponent_arm_verified_sha'] or peer==previous
                or bout['episode_id'] in ids or bout['policy_version']!=batch['policy_version']-1
                or not (bout['terminal'] or bout['truncated']) or bout['steps']<=0):
            raise ValueError('混合采样对局边界、策略或陪练身份不符')
        previous=peer
        ids.add(bout['episode_id'])
        records[peer]['steps']+=bout['steps']
        records[peer]['outcomes'][bout['outcome']]+=1
    if (len(records)!=2 or sum(x['steps'] for x in records.values())!=batch['sampled_steps']
            or bouts[-1]['episode_id']!=batch['rollout']['terminal_sample_id'].rsplit(':',1)[0]):
        raise ValueError('混合采样场数与原生 PPO 更新不符')
    return dict(opponents=list(records.values()),both_sampled=all(x['steps'] for x in records.values()))


def training_throughput(completion,version):
    """Count only the closed batch the native optimizer consumed for this version."""
    elapsed=completion['finished_at']-completion['started_at']
    if elapsed<=0:
        return None
    steps=[]
    pair=None
    for run in {Path(item['run']) for item in completion['attempts']}:
        summary=run/'run_summary.json'
        if not summary.is_file():
            continue
        native = load(summary)
        for batch in native.get('training_batches',[]):
            rollout=batch.get('rollout') or {}
            if (batch.get('policy_version')==version and rollout.get('optimizer_completed') is True
                    and rollout.get('status')=='complete_boundary'
                    and batch.get('sampled_steps')==rollout.get('actual_steps')
                    and type(batch.get('sampled_steps')) is int and batch['sampled_steps']>0):
                steps.append(batch['sampled_steps'])
                if 'frozen_opponent_bouts' in batch:
                    checkpoint = Path(native['latest_recoverable_candidate'])
                    if checkpoint.parent != run/'candidates':
                        raise ValueError('混合采样的检查点不属于本次运行')
                    manifest = load(checkpoint/'manifest.json')['manifest']
                    actual = manifest['actual_live_configuration']
                    launch = load(run/'configuration.json')
                    if (manifest['run_id'] != native['run_id'] or manifest['policy_version'] != version
                            or actual['frozen_model_opponent'] != launch['frozen_model_opponent']):
                        raise ValueError('混合采样的检查点、模型版本或主陪练与本次运行不符')
                    pair = frozen_pair_summary(batch, actual, seed=launch.get('arguments',{}).get('seed'))
    # A training desk round has exactly one update. Incomplete legacy evidence
    # cannot establish its effective throughput.
    if len(steps)!=1:
        return None
    result=dict(basis='optimized_closed_batch',chain_seconds=elapsed,ppo_steps=steps[0],
                ppo_steps_per_hour=3600*steps[0]/elapsed,retries=completion.get('total_faults',0))
    if pair is not None:
        result['training_pair']=pair
    return result

def panels(exam,config,role):
    frozen=config.get('frozen_model_opponent') or {}
    args=config.get('arguments',{})
    from .desk_mirror import PRACTICE,practice_identity
    styles=args.get('opponent_styles',[])
    practice=styles[0] if len(styles)==1 and styles[0] in PRACTICE and not frozen else None
    protocol=[role,frozen.get('manifest_sha256'),frozen.get('equipment_sha256'),
              (config.get('full_tactics_configuration') or {}).get('sha256'),
              args.get('control_period_seconds'),config.get('code_sha256'),args.get('roll_timing_config'),
              args.get('roll_request_cost'),args.get('attack_whiff_cost_hp'),frozen.get('deterministic')]
    if practice:
        protocol[1:3]=[practice_identity(practice,config['code_sha256']),practice]
    if any(x is None for x in protocol[:5]):return
    for result in exam.get('results',[]):
        rows=result.get('rows',[])
        if result.get('policy_kind')!='model' or len(rows)<6:continue
        if len({r.get('episode_id') for r in rows})!=len(rows):continue
        stats=[r['actual_metrics'] for r in rows]
        if practice:
            if any(x.get('opponent_style')!=practice or x.get('opponent_model_manifest_sha256') for x in stats):continue
        elif any(x.get('opponent_model_manifest_sha256')!=frozen['manifest_sha256'] for x in stats):continue
        outcomes=Counter(exam_outcome(x) for x in stats)
        if not set(outcomes)<=set(('win','loss','draw','timeout','simultaneous_death','mutual_death')):continue
        key=hashlib.sha256(json.dumps(protocol+[result['evaluation_trial_seconds'],result.get('decision')],
                                     sort_keys=True).encode()).hexdigest()
        yield dict(protocol=key,opponent_sha=protocol[1],version=exam['policy_version'],role=role,games=len(rows),outcomes=dict(outcomes),
                   win_rate=outcomes['win']/len(rows),mean_raw_hp=mean(x['damage_dealt']-x['damage_taken'] for x in stats),
                   mean_opening_hp_fraction_net=fractional_exchange(stats,'initial_hp'))

def declining(old,new):
    return (old['protocol']==new['protocol'] and old['win_rate']-new['win_rate']>=.30
            and new['mean_raw_hp']<old['mean_raw_hp'])

class ExamWatch:
    def __init__(self,root,state):
        self.root=root
        self.state=state
        self.configs={}
    def scan(self,ledger,notify):
        from .training_desk import save
        chain=ledger.get('current_chain')
        if not chain or not Path(chain).is_file():return
        current=load(Path(chain)).get('current_run')
        if not current:return
        run=Path(current).resolve()
        if not run.is_relative_to((self.root/'runs/live').resolve()):return
        cfg=run/'configuration.json'
        if not cfg.exists():return
        for path in sorted((run/'evaluations').glob('*.json'),key=lambda p:p.stat().st_mtime_ns):
            mark=self.state/'exam_receipts'/run.name/path.name
            if mark.exists():continue
            if run not in self.configs:self.configs[run]=load(cfg)
            role='clone' if ledger.get('current_phase')=='clone' else 'main'
            for row in panels(load(path),self.configs[run],role):
                prev=self.state/'exam_baseline'/(row['protocol']+'.json')
                old=load(prev) if prev.exists() else None
                alarm=old is not None and declining(old,row)
                notify(dict(event='冻结考卷下降' if alarm else '冻结考卷',current=row,previous=old,source=str(path)))
                save(prev,row)
            save(mark,{'source':str(path)})
