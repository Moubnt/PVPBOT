"""Check only immutable training/selection evidence before packaging; no mutable registry or runtime state."""
import json,hashlib
from pathlib import Path
T=Path(__file__).resolve().parent
D=T/'directions'
H=T.parent/'human_restart'
def get(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def freeze():
    base=H/'v2251'
    parent=sha(base/'checkpoint/manifest.json')
    fit=get(T/'trial01/fit.json')
    assert parent==fit['source'] and fit['parent']==2251 and fit['policy']==2253
    assert parent!=sha(H/'v2252/checkpoint/manifest.json')
    assert sha(base/'guard.json')==sha(H/'v2252/guard.json')
    lib=get(D/'guard.json');prior=get(base/'guard.json')
    assert lib['records'][:35]==prior['records'] and len(lib['records'])==40
    picked=get(D/'selection53.json')['selected']
    assert len({p['game'] for p in picked})==5
    records=get(D/'alignment53.json')
    assert len(records['evidence'])==502
    byid={(p['game'],p['sample']):p for p in records['evidence']}
    for row in picked:
        e=byid[row['game'],row['sample']]
        assert e['matched'] and e['verdict']=='confirmed' and e['animation']==27032210
        assert dict(e['record'],game=row['slot'])in lib['records'][35:]
        for k in ['exchange','fixed']:
            assert e[k]['complete'] and e[k]['dealt']>e[k]['taken']
    report=get(D/'report53.json')
    assert report['refit']['host']['changed']>0 and len(report['folds'])==5
    assert report['latest']['games']==6
    assert all(x['game'].split(':')[0]not in report['latest']['sessions']for x in report['latest']['selected'])
    data=get(D/'evidence53.json')
    for key,digest in data['scripts'].items():assert sha(D/key)==digest
    paths=[D/k for k in ('guard.json','selection53.json','alignment53.json','report53.json','host53.json','evidence53.json',*data['scripts'])]
    paths.extend(T/k for k in ('refresh53.py','guardcal.py','prehold53.py','review/index.json','review/reference.json','review/cases.csv','review/turns.csv','review/check.py','comprehensive/trace.csv','comprehensive/frames53.py','comprehensive/hits.csv','sensitivity53.py','sensitivity.json','newdata/health53.json','newdata/validation.json','newdata/mirror/verification.json','train53.py','replay53.py','base53.py','inputs53.py','choose53.py','fit53.py','selection.json','reference.json','cross.json','latest.json'))
    for p in list(T.glob('other_guard_*'))+list(T.glob('prehold_guard_*')):
        rel=get(p/'release.json')
        assert rel['inputs_quiet'] and not rel['os_keys'] and rel['inputs_disabled']
        paths.append(p/'release.json')
        if (p/'assessment.json').exists():
            v=get(p/'assessment.json')
            assert v['no_damage'] and v['released'] and v['checks'][0]['target']==27032000
            paths.extend([p/'assessment.json',p/'play.jsonl',p/'learner/input_events.jsonl',p/'learner/samples.jsonl'])
    out=dict(schema=1,base=parent,batch=sha(T/'batch.json'),groups=['next_v2252_01'],
        inputs=dict(guard=dict(previous=sha(base/'guard.json'),new=sha(D/'guard.json'),selection=picked,count=data['counts'],method='same guard layer family, source + ordinary light, checked keys and 60Hz movement; intermediate body IDs can differ'),
        turn=dict(state='frozen 2251',sha=sha(base/'turn.json')),jump=dict(state='frozen 2251',sha=sha(base/'jump.json')),
        reset=dict(state='frozen 2251',sha=sha(base/'checkpoint/calibration48.json')),mirror=get(T/'newdata/validation.json')),
        files={p.relative_to(T).as_posix():sha(p)for p in paths})
    path=T/'refresh.json'
    if path.exists():assert get(path)==out
    else:path.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print('validated',len(out['files']),sha(path))
if __name__=='__main__':freeze()
