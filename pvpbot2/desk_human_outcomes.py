"""Paired human practice blocks. The desk owns the input mutex throughout."""
from pathlib import Path
import json
from statistics import mean
from . import training_desk as d
from .desk_clone import run_script


def compare(host, dual):
    """Match the number of completed fights, not the number of frames."""
    n = min(len(host), len(dual))
    if not n:
        raise ValueError("没有可比的真人实战")
    def score(rows):
        rows = rows[:n]
        return dict(wins=sum(g["outcome"]=="win" for g in rows),
                    losses=sum(g["outcome"]=="loss" for g in rows),
                    net=mean(g["net"] for g in rows))
    a,b = score(host),score(dual)
    # Conservative choice of the next training parent, never a promotion.
    use_dual = (n>=3 and b["wins"]>=a["wins"] and b["losses"]<=a["losses"]
                and b["net"]>a["net"])
    return dict(count_each=n,host=a,dual=b,selected="dual" if use_dual else "host")


def games(run,hp):
    rows=[json.loads(line) for line in (run/'episodes.jsonl').read_text(encoding='utf8').splitlines()]
    if not rows or any(x['opponent_style']!='human335_v1' or not x['terminal']
                       or x['truncated'] or x['boundary_kind']!='death' for x in rows):
        raise ValueError("本组缺少可信的真人终局")
    return [dict(id=x['episode_id'],outcome=x['outcome'],
                 net=x['damage_dealt']/hp[1]-x['damage_taken']/hp[0]) for x in rows]


def checked(record):
    info=d.legacy().verify_checkpoint(Path(record["checkpoint"]))
    if info["manifest_sha256"]!=record["manifest_sha256"] or info["policy_version"]!=record["version"]:
        raise ValueError("人工分支指纹不符")
    return info


def next_candidate(parent,run,work):
    evidence=d.read(work/'candidate.json')
    trial=Path(evidence['checkpoint'])
    if trial!=run/'outcome_candidate' or evidence['parent_sha']!=parent['manifest_sha256']:
        raise ValueError("辅助策略父版本不符")
    proof=d.read(trial/'manifest.json')['manifest']['auxiliary_trial']
    if (any(evidence.get(k)!=v for k,v in proof.items())
            or not proof['critic_preserved'] or not proof['ppo_adam_preserved']
            or proof['human_action_targets'] or proof['new_ppo_updates'] or proof['old_ppo_replays']
            or proof['supported_contexts']<40 or proof['line_search'][-1]['empirical_kl']>=.003
            or proof['estimator']['training_roles'].get('physical_edge',0)<=0):
        raise ValueError("辅助调整核验失败")
    result=dict(parent,checkpoint=str(trial),manifest_sha256=evidence["sha"],version=parent["version"]+1,
                ppo_checkpoint=parent['checkpoint'],ppo_sha=parent['manifest_sha256'],
                supported_contexts=proof['supported_contexts'],outcome_status='candidate',
                automatic_promotion=False)
    a,b=checked(parent),checked(result)
    if (a['n_updates'],a['num_timesteps'])!=(b['n_updates'],b['num_timesteps']):
        raise ValueError("辅助调整改变了 PPO 步数")
    return result


class Series:
    def __init__(self,co,folder,update):
        self.co=co
        self.folder=folder
        self.update=update
        self.data=[]
        self.pairs=[]
        self.trial=None
        self.pending=[]
        self.sources={}
        self.training_parent=None

    def _offline(self,script,args,run):
        self.co.guard()
        run_script(self.co,script,args,run/'outcomes.log',offline=True)
        self.co.guard()

    def archive(self,record):
        run=Path(record['run'])
        self.update(phase='回收双端实战记录')
        if not (run/'human_partner/collection.json').exists():
            self._offline('collect_human_capture.py',[run],run)
        self.update(phase='对齐真人与主机动作')
        self._fit(record,archive=True)
        data=run/'outcome_fit/pair.npz'
        meta=d.read(data.with_suffix('.json'))
        if (meta['games']!=record['games'] or meta['host_steps']!=record['steps']
                or any(row['hp']!=self.co.expected_max_hp[::1 if row['side']==0 else -1]
                       for row in meta['samples_by_game'])):
            raise ValueError('双侧经验与实战分组不一致')
        self.data.append(data)
        record.update(outcome_status='archived',paired_file=str(data))

    def _fit(self,record,*,archive=False):
        run=Path(record['run'])
        args=[run,'--source',record['parent'],'--parent',record['checkpoint']]
        if archive:
            args.append('--archive-only')
        else:
            paths=self.data[-4:]
            prior=[p for p in paths if p.parent.parent!=run]
            info=[d.read(p.with_suffix('.json')) for p in paths]
            replay=getattr(self.co,'practice_replay',None)
            if replay:
                args+=['--replay-manifest',replay]
            elif sum(x['games']-x['validation_games'] for x in info)<6:
                prior.extend(self.co.practice_support)
            args+=['--prior',*prior]
        self._offline('desk/fit_human_outcomes.py',args,run)

    def after(self,record):
        """Return the exact checkpoint that will face the human in the next block."""
        self.archive(record)
        if self.pending:
            arm=self.pending.pop(0)
            bound=self.sources[arm]
            if (record['parent']!=bound['checkpoint']
                    or record['parent_sha256']!=bound['manifest_sha256']):
                raise ValueError('对照批次用错了起点')
            self.trial['played'][arm]=dict(record=record.copy(),
                games=games(Path(record['run']),self.co.expected_max_hp))
            if self.pending:
                return self.save(self.sources[self.pending[0]])
            arms=self.trial['played']
            decision=compare(arms['host']['games'],arms['dual']['games'])
            self.trial['decision']=decision
            self.pairs.append(self.trial)
            record=arms[decision['selected']]['record']
            self.trial=None
            self.update(last_outcome_comparison=decision)
        self.training_parent=record.copy()
        if self.co.boundary_stop():
            return self.save(record)
        self.update(phase='双机计算换血收益')
        self._fit(record)
        run=Path(record['run'])
        work=run/'outcome_fit'
        if (work/'deferred.json').exists():
            self.update(outcome_deferred=d.read(work/'deferred.json'))
            return self.save(record)
        dual=next_candidate(record,run,work)
        self.sources=dict(host=record.copy(),dual=dual)
        self.pending=['dual','host'] if len(self.pairs)%2==0 else ['host','dual']
        self.trial=dict(order=self.pending.copy(),sources=self.sources,played={})
        return self.save(self.sources[self.pending[0]])

    def save(self,nxt):
        self.co.guard()
        checked(nxt)
        d.save(self.folder/'outcome_series.json',
               dict(pairs=self.pairs,current=self.trial,next=nxt,files=list(map(str,self.data)),
                    training_parent=self.training_parent,automatic_promotion=False))
        d.save(self.folder/'next_practice.json',dict(checkpoint=nxt['checkpoint'],
               manifest_sha256=nxt['manifest_sha256'],version=nxt['version'],
               pending_arms=self.pending,automatic_promotion=False))
        self.update(comparisons=len(self.pairs),next_model=nxt['version'],
                    next_arm=self.pending[0] if self.pending else 'host',
                    next_sha=nxt['manifest_sha256'])
        return nxt
