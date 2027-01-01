import sys
from pathlib import Path
import csv,json
from collections import Counter
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]/'v2253_trial01_recap'/'diagnose'
sys.dont_write_bytecode = True
sys.path.insert(0,str(P))
from frames53 import A,T,block,opts,short,LIVE

def rows(p,name):
    with (p/f'{name}.csv').open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))

def process():
    for batch,p in [(1,P),(2,OUT)]:
        path=LIVE/f'human_restart_v2253_next_v2253_{batch:02d}'
        times={}
        with (path/'transitions.jsonl').open('rb') as fp:
            for s in fp:
                tr=json.loads(s)
                if tr.get('action'):
                    times[int(tr['before']['sample_id'].split(':')[-1])] = (tr['before']['sampled_at'],tr['action']['sampled_at'])
        threats=[x for x in rows(p,'threats') if x['attack']=='跳重']
        attacks=rows(p,'attacks')
        for j,e,g,hsh in block(1,path,2253,6):
            ks={f['k']:k for k,f in enumerate(g)}
            for th in threats:
                if int(th['game'])!=j:continue
                i=ks[int(th['onset'])]
                stop=ks[int(th['through'])]
                b=i
                while b>0 and (10202000<=(g[b-1]['ids'][1] or 0)<10202200): b-=1
                self_at=lambda k:short(g[k]['ids'][0])
                assert b<i and g[b]['ids'][1] in (10202000,10202030)
                assert g[i]['ids'][1] in (27033230,27033250)
                base=times[g[b]['k']][0]
                def obs(k):return round((times[g[k]['k']][0]-base)*1000,1)
                def req(k):return round((times[g[k]['k']][1]-base)*1000,1)
                def act(k):
                    a=g[k]
                    confirmed=next((x for x in attacks if x['decision']==str(a['k'])),None)
                    return dict(sample=a['k'],ms=req(k),from_obs_ms=obs(k),d=a['d'],action=T[a['x']],
                              type=confirmed['attack'] if confirmed else '',launch=confirmed['onset'] if confirmed else '',
                              dealt_by_this_attack=int(confirmed['hp']) if confirmed else 0,mask=opts(a),
                              voluntary=len(a['m'])>1)
                # Don't include decisions on the recovery or when the model has already committed to roll.
                cut=stop
                while cut>i and g[cut]['ids'][1] in (27033271,):cut-=1
                if th['selected']:cut=min(ks[int(th['selected'].split()[0])],cut)
                attack=lambda k:g[k]['x'] in (2,3,4,6,7)
                previous=next((k for k in range(b-1,-1,-1) if attack(k) and len(g[k]['m'])>1),None)
                # Only count a pre-takeoff choice as still active if its corresponding animation is present.
                prior_active=None
                if g[b]['ids'][0] in A:
                    fk=b
                    while fk>0 and g[fk-1]['ids'][0]==g[b]['ids'][0] and g[fk-1]['ph'][0]<=g[fk]['ph'][0]+.08:fk-=1
                    fo=next((x for x in attacks if x['onset']==str(g[fk]['k'])),None)
                    if fo and fo['decision']:prior_active=act(ks[int(fo['decision'])])
                early=[act(k)for k in range(b,i) if attack(k)]
                late=[act(k)for k in range(i,cut+1) if attack(k)]
                elastic=lambda xs:[x for x in xs if x['voluntary']]
                earlyfree,latefree=elastic(early),elastic(late)
                eligible=[k for k in range(i,stop+1) if 1 in g[k]['m']]
                assert ' '.join(str(g[k]['k']) for k in eligible)==th['eligible']
                assert not any(1 in g[k]['m'] for k in range(b,i))
                hurt=[(k,h,t) for k in range(i,stop+1) for side,h,t in g[k]['dmg'] if side==1]
                assert sum(h for k,h,t in hurt)==int(th['damage'])
                yield dict(batch=batch,game=j,jump=g[b]['k'],jump_dist=g[b]['d'],jump_id=g[b]['ids'][1],
                        jump_host=self_at(b),swing=g[i]['k'],swing_ms=obs(i),swing_dist=g[i]['d'],swing_id=g[i]['ids'][1],
                        swing_host=self_at(i),pre_active=prior_active,last_free_prior=act(previous) if previous!=None else None,
                        early=early,late=late,early_free=bool(earlyfree),late_free=bool(latefree),
                        early_attack_damage=sum(x['dealt_by_this_attack']for x in earlyfree),
                        turn_end=g[cut]['k'],eligible=th['eligible'],eligible_ms=[obs(k) for k in eligible],
                        status=th['roll'],selected=th['selected'],roll_ms=[req(ks[int(x)]) for x in th['selected'].split()],
                        confirmation=th['roll_status'],damage=int(th['damage']),hurt_at=[g[k]['k'] for k,h,t in hurt],
                        hurt_ms=[round((t-base)*1000,1) for k,h,t in hurt],
                        at_hit=[self_at(k) for k,h,t in hurt],technical=th['mech_reasons'],timing=th['timing_reasons'])

def stats(a):
    return dict(n=len(a),hits=sum(x['damage']>0 for x in a),taken=sum(x['damage'] for x in a),
                early_dealt=sum(x['early_attack_damage'] for x in a),roll=Counter(x['status']for x in a),
                roll_hit=Counter(x['status']for x in a if x['damage']),matches=len(set((x['batch'],x['game'])for x in a)))

def summarize(a):
    groups=dict(overall=stats(a))
    for d in (0,4,5,6,7):
        far=[x for x in a if x['jump_dist']>=d]
        groups[str(d)]=dict(all=stats(far),
            after_jump_before_swing=stats([x for x in far if x['early_free']]),
            after_swing=stats([x for x in far if x['late_free'] and not x['early_free']]),
            neither=stats([x for x in far if not(x['late_free'] or x['early_free'])]),
            other=stats([x for x in far if not x['early_free']]),
            below=stats([x for x in a if x['jump_dist']<d]))
    return groups

def write_report(entries):
    lines = """# V2253 两组真人试打的跳重复盘

按模型主机观察，真人 43 次跳重，造成 19 次承伤，共 6,717 点。第一组 6 次中 3，第二组 37 次中 16。第二组第 3、5、6 局各有 12 次，36 次来自同三局。

## 远跳时的抢攻

以首次观察起跳时双方水平距离至少 6 米为一组，20 次中 8 次承伤。其余 23 次中 11 次承伤。距离本身没有显示远处更容易命中。值得关注的是，起跳已经可见、跳重动画尚未出现时，模型是否主动选择攻击。

| 起跳时距离下限 | 这段时间内主动攻击且承伤 / 主动攻击 | 其余承伤 / 其余起跳 |
|---|---:|---:|
| 不限 | 10/12 | 9/31 |
| 5 米 | 5/6 | 6/25 |
| 6 米 | 5/5 | 3/15 |
| 7 米 | 3/3 | 0/7 |

6 米以上这 5 次出手后，直至扣血均未出现可选翻滚。模型有 3 次轻一各打出 266、吃 394，一次跑重挥空吃 348，末次双方仅剩模型 54、真人 151，模型轻一换到同归。按这些攻击匹配的扣血合计打出 949、承受 1,584。末次模型在起跳首次可见的同一采样决策，另外四次在之后采样决策。

其余 15 次均曾开放翻滚。12 次选滚，其中 11 次无伤，第 2 组第 3 局 4706 号起跳前模型已选轻一，可选滚时到扣血约 74 毫秒，模型选滚后在确认前被打断。另 3 次没有选滚，2 次受伤。其一在 3836 号起跳后曾连续 4 拍允许滚，其二在 10067 号起跳后有 1 拍允许滚且未滚，之后才选择轻一。

以上是事后分组，同一次攻击会进入多个距离下限的行。没有把 6 米定成安全线。对手可能根据模型出招再挑选空中动作。只统计确实进入跳重的案例，会遗漏起跳后被截停、没出刀或改用其他招式的情况。出手的局面、距离变化和剩余血量也不同，不能按这一组结果估算强制等待会多赢几局。

## 全部真人跳重

按组和局排列。每行以主机内部时钟首次读到起跳动画为 0 毫秒，后续时间为相对此时的毫秒数。距离单位为米，采样号以各组主机为准。起跳相位和实际动作可能早于主机首次可见时间。

- 第二列为主机起跳采样号，第三列为起跳和跳重首次可见时的水平距离。
- 仅在起跳时仍有攻击动画的情况下列出早先的出手。每次攻击的数值为模型完成决策的时间，星号表示当时仅允许该动作，未计为主动攻击。跳重起手后的出手只列至首次承伤、选滚或该招结束，跳重落地后的跟进不计。
- 可滚时点为对应掩码所用观察采样时间。选滚时间为模型采样动作时间。括号内注明被打断或滚动动画预期不符的记录。无伤可能来自位移、出招打断或挥空，未据此认定无敌帧避伤。
- 伤害按战斗期间模型实际扣血统计，用动画邻近关系定位来袭。决策时间不等于按键送达时间。未使用真人未来出招作模型当时已知的信息。

| 组-局 | 采样号 | 起跳 → 出刀 | 出刀时刻 | 起跳前攻击 | 起跳至出刀前攻击 | 出刀后攻击 | 可滚时点 | 选滚时点 | 承伤 |
|---|---:|---:|---:|---|---|---|---|---|---:|""".splitlines()
    def attack(a):
        if not a: return '—'
        return '、'.join(f"{x['type'] or x['action']}{x['ms']:+.0f}"+('' if x['voluntary'] else '*') for x in a)
    def ticks(a):
        return '、'.join(f'{v:.0f}' for v in a) or '—'
    for x in entries:
        note={'interrupted_before_confirmation':'（打断）','confirmed_family_expected_mismatch':'（同类动画不符预期）'}.get(x['confirmation'],'')
        lines.append(f"| {x['batch']}-{x['game']} | {x['jump']} | {x['jump_dist']:.3f} → {x['swing_dist']:.3f} | {x['swing_ms']:.0f} | {attack([x['pre_active']] if x['pre_active'] else [])} | {attack(x['early'])} | {attack(x['late'])} | {ticks(x['eligible_ms'])} | {ticks(x['roll_ms'])}{note} | {x['damage']} |")
    lines += ['', '[逐次明细](jump_cases.csv) · [分组与时间记录](jump_summary.json) · [离线脚本](jump.py)']
    (OUT/'jump_review.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    entries=list(process())
    assert len(entries)==43
    with (OUT/'jump_cases.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=entries[0]);wr.writeheader();wr.writerows(entries)
    result=dict(source='learner',batches={v:summarize([x for x in entries if x['batch']==v])for v in (1,2)},
                total=summarize(entries),cases=entries)
    (OUT/'jump_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    write_report(entries)

