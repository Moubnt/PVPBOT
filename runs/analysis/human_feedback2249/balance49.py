"""Matched decisions only. Diagnostics do not contribute labels."""
from slices49 import groups,read,T
import sys
sys.path.insert(0,str(T.parents[2]))
import numpy as np, json
def main():
    a=dict(np.load(T/'trial01/host_pairs.npz'))
    points=read(T/'defense/slices.json')
    keys={(int(v),int(s)):i for i,(v,s) in enumerate(zip(a['version'],a['seq']))}
    assert len(keys)==len(a['seq'])
    counts={}
    for v in (2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248):
        tags=groups(v).copy()
        if str(v) in points:
            for name,k in points[str(v)].items():tags.setdefault(name,k)
        for name,seq in tags.items():
            k=sorted(set(x for x in seq if x is not None))
            idx=np.array([keys[v,q]for q in k if (v,q)in keys],dtype='int64')
            counts[(v,name)]=dict(raw=len(k),idx=idx)
    rows={}
    for v in [2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248,0]:
        subset=([v] if v else [2237,2238,2239,2240,2241,2242,2243,2244,2245,2246,2247,2248])
        for label in sorted({k[1]for k in counts}):
            sets=[counts[ver,label]for ver in subset if(ver,label)in counts]
            if not sets:continue
            ix=np.concatenate([s['idx']for s in sets])
            if not ix.size:continue
            p=a['ta'][ix]; move=a['a'][ix,2]
            by={k:(p[:,:,n].mean(axis=0)*100.).tolist() for k,n in [('wait',0),('roll',1),('light',2),('heavy',3)]}
            by.update(recorded=(np.array([r[:,i]for r,i in zip(p,move)]).mean(axis=0)*100).tolist())
            rows.setdefault(str(v),{})[label]=dict(n=len(ix),raw=sum(s['raw']for s in sets),**by)
    w=read(T/'trial01/fit.json')
    md=['# V2249 同局面出招复核','','按 V2237、V2238、V2239、V2240、V2241、V2242、V2243、V2244、V2245、V2246、V2247、V2248 的真实局面，分别重算 V2248 和 V2249 的动作概率。各行可重叠，合并组按决策计。没有模拟改招后的血量。','',
        '|来源局面|抽查分类|有效 / 总数|原动作概率 %|翻滚 %|轻击 %|等待 %|','|---|---|---:|---:|---:|---:|---:|']
    for ver,table in rows.items():
        for label,r in sorted(table.items()):
            def f(k):return ' → '.join(f'{x:.2f}'for x in r[k])
            md.append(f"|{ver if ver!='0' else '合并'}|{label}|{r['n']} / {r['raw']}|{f('recorded')}|{f('roll')}|{f('light')}|{f('wait')}|")
    (T/'balance.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    (T/'balance.json').write_text(json.dumps(dict(source=w['state'],groups=rows),indent=2,allow_nan=False),encoding='utf8')
    for label in ['far_last','run_can','jump_attack','roll_catch','recovery','caught']:
        r=rows['0'].get(label)
        if r:print(label,r['n'],r['roll' if label in ('far_last','run_can') else 'recorded'])
if __name__=='__main__':main()
