"""Read-only, CPU-only observed attack-chain and reactive-roll report.

--case LABEL LEARNER_ROOT PEER_ROOT EPISODES may be repeated. EPISODES accepts
comma-separated integers or inclusive ranges. Only closed evaluation bouts are
used; these bouts need not be independent lives. No network or game imports.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pvpbot2.reactive_roll_metric import MetricConfig, analyze_files


def episode_numbers(text):
    result=set()
    for token in text.split(','):
        ends=token.split('-')
        if len(ends)==1:result.add(int(token))
        elif len(ends)==2:result.update(range(int(ends[0]),int(ends[1])+1))
        else:raise ValueError('invalid episode expression')
    if not result or min(result)<1:raise ValueError('positive nonempty episode numbers required')
    return sorted(result)


def report_text(results,config):
    lines=['看滚主指标使用确认数 / 全部已观察攻击链下界。分母存在覆盖与阶段归并歧义，实际完整总数上界未知；未知不能解读为失败，零确认也不能解读为真实看滚能力为零。',
        '',f'公开操作定义：敌先起手、策略已见该起手后实际提交请求、随后实际新滚；滚前可靠距离 ≤ {config.threat_distance_m:g} m、敌朝向余弦 ≥ {config.threat_facing_cosine:g}；实际攻击窗与非可选无敌窗重叠，或观察到我方滚动向外位移 ≥ {config.minimum_displacement_m:g} m 后离开距离阈值；连续真实 HP 随访 {config.outcome_seconds:g} s 无承伤。该几何代理不宣称反事实必命中。',
        '', '| 组 | 确认 / 攻击链下界 | 未知分类 | 实际 Light 请求 | 非确认顺序无伤候选 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in results:
        m=r['main'];lines.append(f"| {r['label']} | {m['confirmed_reactive_successes']} / {m['observed_unique_attack_chains_lower_bound']} | {m['unknown_classification_count']} | {m['logged_light_attempts_not_actual_attacks']} | {r['diagnostic_nonconfirmed_candidates']['count']} |")
    lines.extend(['','后请求与新滚之间尚无已核验的通用游戏预输入消费界；当前必须从完整 reset 起核对所有可能造成保护滚的 Space 请求均来自观察同一敌起手之后，才能排除预先按键。多个均在敌后的请求不要求唯一 owner；前一个已观察滚不能擅自清除较早请求。这使确认分子极保守。表中最后一列仅证明敌起手在前、后实际滚与后请求存在、攻击观察完整且整个随访窗无伤；不排除缓存或其他无伤原因，不能加进主分子。',
        '', '旧滚仅处于 recovery 不算预先滚保护；必须实际覆盖敌攻击窗才列预先滚。位移后距离变远不直接算原地挥空。同一连续零伤窗包含另一攻击仍保留无伤证据；多威胁窗有真实伤害时保留伤害，并把该次归属分为未知。背刺/挥空保留在分母中；直接可见的 Whiff→Backstab 阶段进展按可能的一条链计下界，同时保留一至两条的歧义。按键时间桶只作输入诊断，不用来确定同链或唯一输入归属。',
        '', '各组详细桶与覆盖：'])
    for r in results:
        m=r['main'];lines.extend(['',f"- {r['label']}，闭合片段 {r['episode_numbers']}：{json.dumps(r['buckets'],ensure_ascii=False)}。已观察链下界 {m['observed_unique_attack_chains_lower_bound']}；至下个按键前未出现新攻击阶段的输入 {m['unconfirmed_light_input_attempts']}。仅就已观察阶段的可能归并范围为 {m['visible_stage_chain_count_range']}；完整实际攻击总数上界未知。"])
        lines.append(f"  双端同 trial_id 的已观察动画身份有序列表一致：{sum(x['identity_lists_match'] for x in r['rounds'])}/{len(r['rounds'])}；双方时钟未直接相减。")
        aux=r['auxiliary_full_time']
        lines.append(f"  仅作辅助：完整时间 {aux['seconds']:.3f} s，承伤 {aux['damage_taken']:.0f} HP，{aux['hp_per_second']:.3f} HP/s；严格新滚下界 {aux['actual_new_roll_lower_bound']} 次，{aux['actual_roll_rate_lower_bound']:.3f} 次/s；完整生命 {aux['complete_lives']} 条。未扣除背刺、失锁或恢复耗时；实际 execution 条件及完整生命边界见 JSON。")
    lines.extend(['','以已闭合局次/片段为统计单位，不把同局每帧视为独立样本；是否覆盖完整生命按实际边界记录区分。这些均为已用过的开发证据，不据此宣布专项毕业或稳定改善。HP/s 不作为看滚主判据。',
        '', '逐攻击 chain_id、实际键日志、起手区间、HP 事件/转移引用、未知原因与源 SHA256 在各组 JSON；运行参数和代码 SHA256 在 summary.json。未改奖励、策略输入或控制任何设备。'])
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',nargs=4,action='append',required=True,metavar=('LABEL','LEARNER','PEER','EPISODES'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile',choices=('A_v1','DF_v2','DF_v3'),default='A_v1',
                        help='A_v1/DF_v2 preserve old outputs; DF_v3 separates local evidence and partial observed-list association')
    parser.add_argument('--bout-roll-support',action='store_true',
                        help='optional independent learner roll/Space/clock-coverage summary; no classifier or denominator changes')
    parser.add_argument('--threat-distance',type=float,default=1.65)
    parser.add_argument('--facing-cosine',type=float,default=.5)
    parser.add_argument('--outcome-seconds',type=float,default=2.)
    parser.add_argument('--minimum-displacement',type=float,default=.25)
    args=parser.parse_args(argv)
    config=MetricConfig(args.threat_distance,args.facing_cosine,args.outcome_seconds,args.minimum_displacement)
    labels=[c[0] for c in args.case]
    if len(labels)!=len(set(labels)) or any(not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label) for label in labels):
        parser.error('case labels must be unique safe filenames')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output directory must be new or empty; prior evidence is never overwritten')
    # Import/load the verified local snapshot only on explicit command execution.
    from pvpbot2.frame_data import FrameData
    frames=FrameData.load()
    args.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for label,learner,peer,episodes in args.case:
        result=analyze_files(learner,peer,episode_numbers(episodes),label=label,frames=frames,config=config,profile=args.profile,
                             include_bout_roll_support=args.bout_roll_support)
        result['frame_manifest']=frames.manifest
        (args.output/f'{label}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        results.append(result)
        print(json.dumps({'case':label,'main':result['main'],'candidates':result['diagnostic_nonconfirmed_candidates']['count'],'buckets':result['buckets']},ensure_ascii=False),flush=True)
    root=Path(__file__).resolve().parents[1]
    files=[Path(__file__).resolve(),root/'pvpbot2/reactive_roll_metric.py',root/'scripts/analyze_roll_trials.py',root/'pvpbot2/frame_data.py']
    summary={'schema':f'reactive_roll_metric_report_{args.profile}' if args.profile.startswith('DF_') else 'reactive_roll_metric_report_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'config':results[0]['config'],'cases':[{k:r[k] for k in ('label','episode_numbers','main','buckets','diagnostic_nonconfirmed_candidates','auxiliary_full_time','execution_conditions_from_events','source_sha256')} for r in results],
        'code_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        'frame_manifest_sha256':hashlib.sha256((frames.root/'manifest.json').read_bytes()).hexdigest()}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    text=report_text(results,config)
    if args.profile in ('DF_v2','DF_v3'):
        text=f'显式 {args.profile}：按同局双端最终收据覆盖原生命尾段；补已核 rolling R1 27032300 和方向滚 27110/11/12/13，每种滚查自身无敌窗。仅可见、已覆盖动作链计入下界，未覆盖动作/时钟另列未知；不是全部真实攻击的完整普查。\n\n'+text
    if args.profile=='DF_v3':
        summary['local_evidence_cases']=[dict(label=r['label'],local_evidence_buckets=r['local_evidence_buckets'],association_buckets=r['association_buckets']) for r in results]
        (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        text+='\nDF_v3 本机事实与对应状态分别保留；首条左截不抹去其他本机事实。局部候选对应、重复 ID 或缺口不会自动增加确认数；原完整对应确认门保留。\n'
        for r in results:
            text+=f"\n{r['label']} 本机事实：{json.dumps(r['local_evidence_buckets'],ensure_ascii=False)}；对应：{json.dumps(r['association_buckets'],ensure_ascii=False)}。\n"
    if args.bout_roll_support:
        summary['bout_roll_support_cases']=[dict(label=r['label'],**r['bout_roll_support']) for r in results]
        (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        text+='\n可选整局滚观察诊断（不改变正式成功/分母/配对）：\n'
        for r in results:
            b=r['bout_roll_support']['totals']
            text+=f"\n{r['label']}：实际新滚观察下界 {b['observed_roll_onsets_lower_bound']}，Space按下记录 {b['physical_Space_press_count']}；{b['bouts_without_observed_roll_support']} 局没有读到滚动画或其他滚状态支持，这些局含 {b['peer_chains_in_bouts_without_observed_roll_support']} 条陪练已观察攻击链。不是这些攻击已证明失败；未知覆盖仍保留。\n"
            for bout in r['bout_roll_support']['rounds']:
                coverage=bout['own_clock_coverage']
                text+=f"  {bout['episode_id']}：未知本机时钟行 {coverage['unknown_sequences']}；控制孔 {len(coverage['control_gap_windows'])}；滚左截/时钟重入 {len(bout['roll_clock_censored_entries'])}。完整未知窗及输入引用在 JSON；不填相位、不推断绝对零滚或清空缓存。\n"
    (args.output/'报告.md').write_text(text,encoding='utf-8')


if __name__=='__main__':main()
