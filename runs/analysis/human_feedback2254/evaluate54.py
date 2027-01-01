"""Compare final weights and V2253 on identical observations, including both newest sets."""
from pathlib import Path
import csv,json,hashlib
from collections import Counter
import numpy as np
T=Path(__file__).resolve().parent
H=T.parent/'human_restart'
A=T/'trial01'
D=T.parent/'v2253_trial02_recap/diagnose'
def get(p):return json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def hostset(b):return (T.parent/f'v2253_trial0{b}_recap/diagnose')
def calc():
    with np.load(A/'host_pairs.npz',allow_pickle=False)as z:
        seq,group,game,action,mask,prob,tv,version=[z[k] for k in ('seq','group','game','a','m','ta','tv','version')]
    assert prob.shape==(len(seq),2,16) and np.max(abs(prob.sum(-1)-1))<2.e-5
    assert np.isfinite(prob).all() and np.array_equal(prob[:,0,12],prob[:,1,12])
    assert np.array_equal(prob[:,0]>0,prob[:,1]>0)
    choice=mask[:,12:].sum(1)>1
    old=version!=2253;fresh=~old
    ix={(s,int(g),int(j)):i for i,(s,g,j)in enumerate(zip(group,game,seq)) if fresh[i]}
    assert len(ix)==fresh.sum()==get(T/'newdata/validation.json')['retained']['host']
    with np.load(T.parent/'human_feedback2253/trial01/host_pairs.npz',allow_pickle=False)as z:
        for k,k2 in [('seq',seq),('group',group),('game',game),('version',version),('a',action),('m',mask)]:
            assert np.array_equal(z[k],k2[old])
        err=float(abs(z['ta'][:,1]-prob[old,0]).max())
        rr=get(T/'roundoff.json')
        assert rr['script']==sha(T/'roundoff54.py') and rr['model_state_equal']
        assert rr['old_sha']==sha(T.parent/'human_feedback2253/trial01/host_pairs.npz')
        assert rr['new_sha']==sha(A/'host_pairs.npz') and rr['n']==int(old.sum())
        assert rr['max_delta']==err
        assert rr['affected']==int((abs(z['ta'][:,1]-prob[old,0]).max(axis=1)>1e-5).sum())
        assert rr['by_threads']['3'][0]==0.0 and rr['by_threads']['4'][1]==0.0
        assert sum(r['off'] for r in rr['rows'])==rr['affected']
    def aggregate(out,value):
        if not len(value):return None
        delta=value[:,1]-value[:,0]
        out.update(n=len(value),baseline=float(value[:,0].mean()),updated=float(value[:,1].mean()),
            change_pp=float(100*delta.mean()),decreased=int((delta<-1e-7).sum()),
            increased=int((delta>1e-7).sum()))
        return out
    health={}
    for name,keep in [('all',np.ones(len(seq),bool)),('historical',old),('latest',fresh)]:
        health[name]={'mean_tv':float(tv[keep].mean()),'n':int(keep.sum())}
        for k,col in [('roll',1),('light',2),('heavy',3),('reset',10)]:
            health[name][k]=aggregate({},prob[keep&choice&mask[:,12+col],:,col])
    pools={};examples=[]
    def put(name,b,g,s,value='attack',hint=''):
        if not s:return
        k=(f'next_v2253_0{int(b)}',int(g),int(s))
        j=ix.get(k)
        row=dict(label=name,block=b,game=g,seq=s,observable=value,info=hint,kept=j is not None)
        pool=pools.setdefault(name,{})
        pool[k]=None
        if j is not None:
            v=(prob[j,:,2:4].sum(1) if value=='attack' else prob[j,:,1] if value=='roll' else prob[j,:,action[j,2]])
            pool[k]=v
            row.update(action=int(action[j,2]),before=float(v[0]),after=float(v[1]),change_pp=float(100*(v[1]-v[0])))
        examples.append(row)
    for e in rows(D/'incoming.csv'):
        b,g,k=e['batch'],e['game'],e['attack']
        onset=int(e['onset'])
        hint=f"{k} onset={onset} damage={e['damage']}"
        def add(suffix,key,value='attack'):
            for s in e[key].split():
                put(k+suffix,b,g,s,value,hint)
        add('初次可滚','first_roll_eligible','roll')
        add('实战选滚时','roll_selected','roll')
        add('交锋中的可滚决策','roll_eligible_all','roll')
        if int(e['damage']):
            add('挨打前已主动攻击','host_attack_decision')
        if k=='跳重':
            add('起跳到出刀间抢攻','active_attack_approach')
            if e['approach_distance'] and float(e['approach_distance'])>=6:add('远跳抢攻','active_attack_approach')
        if k=='跑轻':
            add('起手后抢攻','active_attack_first250')
            if float(e['onset_distance'])>=6:add('远距起手后抢攻','active_attack_first250')
    for b in (1,2):
        src=hostset(b)
        for e in rows(src/'attacks.csv'):
            k=e['attack'];g=e['game'];s=e['decision']
            if float(e['hp'])<=0 or not s:continue
            if str(e['mask']) in ('等','轻','重'):continue
            for lab in ('有效进攻',k+'实际命中'):
                put(lab,b,g,s,'chosen',k)
            if e['enemy_on_choice']=='翻滚' and k in ('轻一','跑重'):
                put('对手滚中选轻一或跑重并命中',b,g,s,'chosen',k)
    fields=['label','block','game','seq','observable','info','kept','action','before','after','change_pp']
    with (T/'choices.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(examples)
    detail={k:aggregate(dict(total=len(c)),np.array([v for v in c.values() if v is not None])) for k,c in pools.items()}
    s=get(T/'selection.json')
    out=dict(health=health,matched=detail,previous_error=err,roundoff_sha=sha(T/'roundoff.json'),selected=s['mode'],
        cv=get(T/'cross.json')['table'],input_sha=sha(D/'incoming.csv'),fit_sha=sha(A/'fit.json'),
        card_sha=sha(T/'batch.json'),weight_check=sha(A/'host_pairs.npz'),compare_script=sha(__file__),
        diagnostic='Actual historical states, latest duels included in final refit. Mean conditional choice rates, not win predictions.')
    (T/'comparison.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print('parent match',err,'actual',health['all'])
    for name,v in detail.items():
        if v:print(name,v['n'],v['total'],*(round(v[k]*100,3) for k in ('baseline','updated')))
if __name__=='__main__':calc()
