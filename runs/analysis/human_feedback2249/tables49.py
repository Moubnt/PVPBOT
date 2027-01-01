"""Side by side grouped development data. Never use as live results."""
from pathlib import Path
import json
T=Path(__file__).resolve().parent
def read(p):return json.loads((T/p).read_bytes())
def main():
    docs=['# V2249 分组开发对照','',
          '分数为记录动作概率变化与实际回报的对应程度，按局等权。区间按十二局一组、整版重采样。分数与区间均不代表新对局的胜率。同一批记录参与了方案选择，不能当成独立盲测。','',
          '跑轻防守一栏检查历史上已经选滚的来招，抓滚与滚攻栏检查历史选择，三栏单位均为按局平均的概率变化百分点。它们有助于判断哪些习惯可能受影响，不能据此推算漏滚或命中率。更宽的首次可滚窗口另存于 opener_review.json。','']
    for stage,heading in (('robust','主干'),('joint','轻击与翻滚组合')):
        data=read(f'stability_{stage}.json')['results']
        docs.extend(['## '+heading,'','| 方案 | 总分 | 版本重采样区间 | 前六 | 后六 | 近三版 | 最新版 | 跑轻防守 | 成功抓滚 | 有收益滚攻 | 亏损滚攻 |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for k,r in sorted(data.items(),key=lambda kv:-kv[1]['mean']):
            dx=r['diagnostic']
            lo,hi=r['ci_by_version']
            row=[k,f"{r['mean']:.3f}",f'{lo:.3f} 至 {hi:.3f}']+[f"{r[t]:.3f}" for t in ['first','last','recent','latest']]+[f"{dx[t]:+.2f}" for t in ['rush_roll','roll_catch','good_rolling','bad_rolling']]
            docs.append('| '+' | '.join(row)+' |')
        docs.append('')
    docs.extend(['## 复核入口','',
       '主干比较包括不同时间范围的奖惩、重复局面的权重、近期局权重及旧版部分权重初始化。anchor 与 legacy 分别以 V2241 对指定可训练层贡献 18% 和 100% 初值，其余模块保留 V2248。legacy 并非原版 V2241 的实战成绩。','',
       '两阶段分别比较 8 个主干和选中主干的 14 种组合。各阶段分折训练，每组留出的对局都使用另一组拟合。训练最终候选时重新用全量合格数据拟合，并核对完整拟合的轻击、翻滚权重。','',
       '明细见 [主干](stability_robust.json)、[组合](stability_joint.json)、[同局面选择](screen.json)、[分折训练依据](cross.json) 和 [数据与验收](数据与验收.md)。'])
    (T/'开发对照.md').write_text('\n'.join(docs)+'\n',encoding='utf8')
if __name__=='__main__':main()
