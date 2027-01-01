"""Closed comparison set of combat events, never policy inputs or training labels."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,hashlib
T=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def build():
    evidence={}
    def rows(p):
        evidence[p.relative_to(T.parent).as_posix()]=sha(p)
        with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    samples=defaultdict(list)
    for x in read(T/'recovery.json'):
        assert x['role'] in ('benefit','punished')
        samples[x['role']].append([x['group'],x['game'],x['seq']])
    evidence[(T/'recovery.json').relative_to(T.parent).as_posix()]=sha(T/'recovery.json')
    for v,b in [(2253,1),(2253,2),(2254,1)]:
        D=T.parent/f'v{v}_trial0{b}_recap/diagnose'
        tag=f'next_v{v}_0{b}'
        def use(key,g,n):
            if n:samples[key].append([tag,int(g),int(n)])
        source=D if v==2254 else T.parent/'v2253_trial02_recap/diagnose'
        swings=defaultdict(list)
        windows={}
        for e in rows(source/'incoming.csv'):
            if int(e.get('batch','1'))!=b:continue
            windows[int(e['game']),int(e['onset'])]=e
        for x in rows(D/'attacks.csv'):
            if not x['decision'] or '/' not in x['mask']:continue
            g=int(x['game']);s=int(x['decision'])
            swings[g].append((s,x))
            if int(x['hp'])>0:
                use('landed',g,s)
                if x['enemy_on_choice']=='翻滚' and x['attack'] in ('轻一','跑重'):use('roll_contact',g,s)
                if x['attack']=='轻一':use('landed_light',g,s)
        threats=rows(D/'threats.csv')
        for x in threats:
            g=int(x['game']);start=int(x['onset']);end=int(x['through']);hit=int(x['damage'])>0
            kind=x['attack']
            if kind not in ('跳重','跑轻','滚攻'):continue
            label={'跳重':'air','跑轻':'running','滚攻':'roll_attack'}[kind]
            if x['eligible']:use(label+'_roll_first',g,x['eligible'].split()[0])
            if x['selected'] and not hit:use(label+'_roll_good',g,x['selected'].split()[0])
            window=windows[g,start]
            if kind=='跳重':
                first=int(window['approach'] if v==2253 else window['start'])
                distance=float(window['approach_distance'] if v==2253 else window['start_distance'])
            else:
                first=start
                distance=float(x['distance'])
            cases=[(s,y) for s,y in swings[g] if first<=s<=end and y['attack'] in ('轻一','轻二','跑轻','跑重','滚攻','轻三') and
                 (s<start if kind=='跳重' else y['enemy_on_choice']==kind)]
            if cases:
                s,y=cases[0]
                use(label+'_active',g,s)
                if distance>=6.:use(label+'_far',g,s)
                if hit:use(label+'_hurt',g,s)
                if hit and not int(y['hp']):use(label+'_onesided',g,s)
    sets={k:sorted(map(list,set(map(tuple,v)))) for k,v in samples.items()}
    assert len(sets['benefit'])+len(sets['punished'])==35
    evidence[Path(__file__).resolve().relative_to(T.parent).as_posix()]=sha(__file__)
    out=dict(digests=evidence,sets=sets,counts={k:len(v)for k,v in sets.items()})
    print(out['counts'])
    (T/'cases.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':build()
