"""Rank whole-duel development folds. The compact diagnostics have bounded influence."""
from pathlib import Path
import hashlib,json,time
import numpy as np
T=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wait(path):
    until=time.monotonic()+3000
    while not path.is_file():
        if any((T/f'{job}.err').is_file() and 'Traceback' in (T/f'{job}.err').read_text(encoding='utf8',errors='ignore')for job in ['cv','replay']):raise ValueError('worker failed')
        assert time.monotonic()<until
        time.sleep(2)
    time.sleep(1)
def rank():
    wait(T/'cv1.json')
    groups=[read(T/f'cv{i}.json') for i in (0,1)]
    for g in groups:
        assert g['code']==sha(T/'train55.py') and g['dataset']==sha(T/'batch.json') and g['base_code']==sha(T/'base55.py')
        assert g['reference']==sha(T/'reference.json')
    rows=sum([g['rows'] for g in groups],[])
    offsets=read(T/'offset.json')
    assert offsets['dataset']==sha(T/'batch.json') and offsets['reference']==sha(T/'reference.json') and offsets['code']==sha(T/'offset55.py')
    assert offsets['previous']==sha(T.parent/'human_feedback2254/reference.json')
    adj={(x['group'],x['local']):x for x in offsets['rows']}
    assert len(adj)==198
    table={}
    for method in ('full53','full54','elastic53','elastic54'):
        path=T/f'held_{method}.json'
        wait(path)
        test=read(path)
        assert test['script']==sha(T/'replay55.py') and test['data']==sha(T/'batch.json')
        assert test['models']==[sha(T/f'cv{k}_{method}.pt')for k in [0,1]]
        assert test['situations']==sha(T/'cases.json')
        ss=test['specific']
        source=[x for x in rows if x['mode']==method]
        host=[x for x in source if x['role']=='host']
        assert len(host)==204==len(set((x['group'],x['groupid'])for x in host))
        # Previous V2254 training already used 198 old duels, including all
        # 12 V2253 games. Compare improvements vs each start on those duels
        # to avoid rewarding data reuse. For the six V2254 games never seen
        # by either starting policy keep the common V2254 comparator.
        common=host
        host=[]
        for x in common:
            y=x.copy()
            if x['version']<2254:
                a=adj[x['group'],x['groupid']]
                assert (a['fold'],a['n'],a['version'])==(x['fold'],x['n'],x['version'])
                if method.endswith('53'):
                    for key in ['A','near','score']:y[key]-=a[key]
            host.append(y)
        hist=[x for x in host if x['version']<2253]
        assert len(hist)==186
        def avg(data,k='score'):return float(np.mean([x[k] for x in data]))
        folds=[avg([x for x in hist if x['fold']==i])for i in (0,1)]
        versions=sorted(set(x['version'] for x in hist))
        blocks=[avg([x for x in hist if x['version']==v])for v in versions]
        halves=[avg([x for x in hist if (x['game']<=6)==half]) for half in (True,False)]
        latest=[x for x in host if x['version']>=2253]
        day={str(v):avg([x for x in latest if x['version']==v]) for v in [2253,2254]}
        # Scores share the identical V2254 anchor. Historical sessions influenced
        # both candidates already, so they are a regression screen, not a test set.
        broad=.39*avg(hist)+.18*min(folds)+.13*min(halves)+.06*np.median(blocks)+.15*avg(latest)+.09*min(day.values())
        def diff(name,key='attack',scope='all'):
            p,q=ss[name][scope][key];return float(q-p)
        risk={'run':diff('running_hurt'),'air':diff('air_hurt'),
              'roll':diff('roll_attack_hurt'),'run_dodge':diff('running_roll_first','roll'),
              'air_dodge':diff('air_roll_first','roll'),'offense':diff('landed','chosen'),
              'caught':diff('punished','chosen'),'punish_foe':diff('benefit','chosen'),
              'catch_roll':diff('roll_contact','chosen')}
        # Small subsets matter for choosing an update, but never label actions.
        # Penalize shrinking every attack as much as a gain on targeted events.
        clip=np.tanh
        adjustment=.07*clip(-(risk['run']+risk['air'])/.018)+.065*clip((risk['run_dodge']+risk['air_dodge'])/.014)
        adjustment+=.055*clip((risk['punish_foe']-risk['caught'])/.009)+.045*clip(-risk['roll']/.009)
        adjustment+=.075*clip(min(0.,risk['offense'])/.004)+.04*clip(min(0.,risk['catch_roll'])/.005)
        score=float(broad+adjustment)
        assert np.isfinite(score)
        item=dict(common_host=avg(common),common_history=avg([x for x in common if x['version']<2253]),broad=float(broad),development=score,host=avg(host),history=avg(hist),latest=avg(latest),halves=halves,
            aux=avg([x for x in source if x['role']=='human']),folds=folds,latest_separate=day,
            temporal=avg(hist,'near'),advantage=avg(hist,'A'),drift=avg(host,'drift'),tv=test['mean_tv'],
            changes=risk,by_version=dict(zip(versions,blocks)),held_sha=sha(path),models=test['models'])
        table[method]=item
        print(method,round(score,5),folds,avg(hist),avg(latest),risk,flush=True)
    eligible={k:v['development'] for k,v in table.items() if min(v['folds'])>0. and v['temporal']>0 and v['advantage']>0}
    assert eligible,'No method passed both historical folds. Review before fitting.'
    mode=max(eligible,key=eligible.get)
    cross=dict(mode=mode,start=2253 if mode.endswith('53') else 2254,steps=3,spacing=None,rate=1.8e-5*3*1.23,code=sha(T/'train55.py'),choose=sha(__file__),
        basis=[sha(T/f'cv{i}.json')for i in (0,1)],dataset=sha(T/'batch.json'),candidate_weights=table[mode]['models'],
        development_choices=eligible,table=table,rows=rows,
        offset=sha(T/'offset.json'),evaluation='Common V2254 reference. Historical rows use the difference from each actual warm start. Complete validation holds by version for the older 186, by paired duel for the latest 18. All used for development.')
    out=T/'cross.json'
    out.write_text(json.dumps(cross,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    (T/'cross.ready').write_text(sha(out))
    print('selected',mode,flush=True)
if __name__=='__main__':rank()
