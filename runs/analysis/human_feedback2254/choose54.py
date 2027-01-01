"""Select using out-of-fold outcomes and replay. These are development scores."""
from pathlib import Path
import hashlib,json,time
import numpy as np
T=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wait(path):
    until=time.monotonic()+2700
    while not path.is_file():
        if any((T/f'{job}.err').exists() and 'Traceback' in (T/f'{job}.err').read_text(encoding='utf8',errors='replace')for job in ['cv','replay']):raise ValueError('worker failed')
        assert time.monotonic()<until
        time.sleep(3)
def rank():
    wait(T/'cv1.json')
    groups=[read(T/f'cv{i}.json') for i in (0,1)]
    for g in groups:
        assert g['code']==sha(T/'train54.py') and g['dataset']==sha(T/'batch.json') and g['base_code']==sha(T/'base54.py')
        assert g['reference']==sha(T/'reference.json')
    rows=sum([g['rows'] for g in groups],[])
    table={}
    rates={'context':1.4,'paired':1.18,'timing':1.16}
    for method in rates:
        path=T/f'held_{method}.json'
        wait(path)
        test=read(path)
        assert test['script']==sha(T/'replay54.py') and test['data']==sha(T/'batch.json')
        assert test['models']==[sha(T/f'cv{k}_{method}.pt')for k in [0,1]]
        ss=test['summary']['specific']
        source=[x for x in rows if x['mode']==method]
        host=[x for x in source if x['role']=='host']
        assert len(host)==198==len(set((x['group'],x['groupid'])for x in host))
        hist=[x for x in host if x['version']<2253]
        assert len(hist)==186
        def avg(data,k='score'):return float(np.mean([x[k] for x in data]))
        folds=[avg([x for x in hist if x['fold']==i])for i in (0,1)]
        versions=sorted(set(x['version'] for x in hist))
        blocks=[avg([x for x in hist if x['version']==v])for v in versions]
        halves=[avg([x for x in hist if (x['game']<=6)==half]) for half in (True,False)]
        latest=[x for x in host if x['version']==2253]
        # Core ranking dominated by independently replayed historical duels. The
        # source checkpoint has already seen older data. This is validation
        # of an incremental update, never an independent win-rate estimate.
        broad=.42*avg(hist)+.22*min(folds)+.18*min(halves)+.08*np.median(blocks)+.1*avg(latest)
        def diff(name,key='attack'):
            p,q=ss[name][key];return float(q-p)
        risk={'run':diff('跑轻_attack_before_hit'),'air':diff('跳重_jump_attack'),
              'roll':diff('滚攻_attack_before_hit'),'run_dodge':diff('跑轻_first_roll','roll'),
              'air_dodge':diff('跳重_first_roll','roll'),'offense':diff('all_landed','chosen')}
        # Restrict the influence of the three small diagnosis sets. The
        # purpose is to improve the likelihood of winning full exchanges.
        adjustment=.105*np.tanh(-(risk['run']+risk['air'])/.012)+.045*np.tanh((risk['run_dodge']+risk['air_dodge'])/.012)
        adjustment+=.04*np.tanh(-risk['roll']/.01)+.08*np.tanh(min(0.,risk['offense'])/.003)
        score=float(broad+adjustment)
        assert np.isfinite(score)
        item=dict(broad=float(broad),development=score,host=avg(host),history=avg(hist),latest=avg(latest),halves=halves,
            aux=avg([x for x in source if x['role']=='human']),folds=folds,
            temporal=avg(hist,'near'),advantage=avg(hist,'A'),drift=avg(host,'drift'),
            changes=risk,by_version=dict(zip(versions,blocks)),held_sha=sha(path),models=test['models'])
        table[method]=item
        print(method,round(score,5),folds,avg(hist),avg(latest),risk,flush=True)
    eligible={k:v['development']for k,v in table.items()if min(v['folds'])>0. and v['temporal']>0 and v['advantage']>0}
    assert eligible,'No method passed both historical folds. Review before fitting.'
    mode=max(eligible,key=eligible.get)
    cross=dict(mode=mode,steps=3,spacing=None,rate=1.8e-5*3*rates[mode],code=sha(T/'train54.py'),choose=sha(__file__),
        basis=[sha(T/f'cv{i}.json')for i in (0,1)],dataset=sha(T/'batch.json'),candidate_weights=table[mode]['models'],
        development_choices=eligible,table=table,rows=rows,
        evaluation='V2253 update, by version for previous 186 and by paired duel for latest 12. All used for development.')
    out=T/'cross.json'
    out.write_text(json.dumps(cross,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    (T/'cross.ready').write_text(sha(out))
    print('selected',mode,flush=True)
if __name__=='__main__':rank()
