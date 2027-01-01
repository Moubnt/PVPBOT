from runs.analysis.v2253_trial01_recap.diagnose import frames53 as f
from pathlib import Path
import json, csv, hashlib, sys
O=Path(__file__).resolve().parent
L=f.LIVE/'human_restart_v2254_next_v2254_01'
sys.dont_write_bytecode=True
def run():
    tables={k:[] for k in ('hits','threats','attacks','roll_choices')}
    incoming=[];scores=[]
    for n,e,g,sha in f.block(1,L,2254,6):
        assert sha==json.loads((O.parents[1]/'human_feedback2254/preflight.json').read_bytes())['manifest_sha']
        h,t,a,r=f.analyze(n,e,g)
        assert sum(i['damage'] for i in t)==e['damage_taken'] and sum(i['hp'] for i in a)==e['damage_dealt']
        scores.append([n,e['outcome'],e['damage_dealt'],e['damage_taken']])
        for k,rows in zip(tables,(h,t,a,r)):tables[k].extend(rows)
        where={x['k']:i for i,x in enumerate(g)}
        for x in t:
            if x['attack'] not in ('跑轻','跳重','滚攻'):continue
            i=where[x['onset']];j=i
            if x['attack']=='跳重':
                while j>0 and 10202000<=(g[j-1]['ids'][1] or 0)<10202200:j-=1
            incoming.append(dict(game=n,attack=x['attack'],start=g[j]['k'],onset=x['onset'],start_distance=g[j]['d'] if x['attack']!='跳重' or j!=i else None,onset_distance=x['distance'],hurt=x['damage'],roll=x['roll']))
    for name,rows in {**tables,'incoming':incoming}.items():
        if not rows:continue
        with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    def summary(data):
        return dict(attempts=len(data),hit=sum(bool(x['hurt'])for x in data),damage=sum(x['hurt']for x in data),
            by_roll={k:[len([x for x in data if x['roll']==k]),sum(bool(x['hurt'])for x in data if x['roll']==k)] for k in ('选滚','能滚未选','无可选滚')})
    result=dict(scores=scores,hash=sha)
    for k in ('跑轻','跳重','滚攻'):
        v=[x for x in incoming if x['attack']==k]
        result[k]={'all':summary(v),'first':summary([x for x in v if x['game']<4]),'last':summary([x for x in v if x['game']>3]),
          'far':summary([x for x in v if x['start_distance'] is not None and x['start_distance']>=6]),'missing':sum(x['start_distance'] is None for x in v)}
        print(k,result[k])
    (O/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':run()
