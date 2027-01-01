"""Pre-package check. Reconcile the newest combat groups, including external option learners.
Do not load trainer, start clients or send input. Each record cites evidence for reusing
a version, fitting a replacement or rejecting it against its corresponding parent.
"""
from pathlib import Path
import hashlib, json,sys
T=Path(__file__).resolve().parent
sys.path.insert(0,str(T.parents[2]))
from runs.analysis.human_feedback2252 import registry52 as r
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def refresh():
    if not __debug__:raise ValueError('assertions required')
    batch=r.read(T/'batch.json')
    rows=batch['episodes']
    prev=r.read(r.prev.T/'batch.json')
    new=[e for e in rows if e['group'] not in prev['sources']]
    groups=list(dict.fromkeys(e['group']for e in new))
    assert groups==list(r.BLOCKS)
    assert [e['episode']for e in new]==r.trial_ids()
    assert r.valid_results(rows,batch['sources']) and r.valid_roster(rows,batch['sources'])
    files={}
    def track(p):
        files[p]=digest(T/p)
        return files[p]
    def data(p):
        track(p)
        return r.read(T/p)
    games=data('directions/games.json')
    signs=data('directions/selection.json')
    strict=data('directions/rescreen/original/summary.json')
    jump=data('audit/audit.json')
    latest=data('audit/jump_evidence.json')
    checks=data('mix/summary.json')
    mirror=data('newdata/mirror/verification.json')
    tags=[batch['sources'][k] for k in groups]
    assert all(tag['profile']==r.PARENT for tag in tags)
    assert strict['code']==track('directions/rebuild.py')
    assert strict['games']==signs['games']==sum(x['rounds']for x in games['sources'])
    for k,v in strict['hashes'].items():assert v==track('directions/rescreen/original/'+k)
    for k,v in signs['dependencies'].items():assert v==digest(r.ROOT/k)
    assert jump['evidence_sha256']==files['audit/jump_evidence.json']
    assert jump['jump_weights_sha256']==digest(r.prev.FOLDER/'jump.json')
    assert jump['v2251']['games']==len(new)
    assert checks['source']['v2251']==r.PARENT
    assert checks['source']['history']==r.ARCHIVE_SHA and checks['source']['latest']==batch['pool']
    for f in ('calibration48.json','calibration52.py'):assert checks['source'][f]==track('mix/'+f)
    for f in ('probe52.py','matched.npz','tests.json','duels.json'):track('mix/'+f)
    assert mirror['accepted']==sum(e.get('human',{}).get('n',0)for e in new)
    for k in ('guard','turn'):
        assert signs['selected'][k]['sha256']==track('directions/'+k+'.json')
        assert signs['selected'][k]['candidate_sha256']==track('directions/candidate_'+k+'.json')
    names=[]
    for group in groups:
        folder='human_restart_v'+str(r.BLOCKS[group][0])+'_'+group
        names.append(folder)
        g=next(x for x in games['sources']if x['path']==folder)
        je=next(x for x in latest if x['folder']==folder)
        assert g['run_id']==r.BLOCKS[group][1] and g['rounds']==je['games']==sum(e['group']==group for e in new)
        assert g['episodes']==je['episode_sha']==digest(r.ROOT/'runs/live'/folder/'episodes.jsonl')
        assert strict['sources'][folder]==track('directions/rescreen/'+folder+'.json')
        screened=data('directions/rescreen/'+folder+'.json')
        assert screened['meta']['raw']==g['raw'] and screened['meta']['episodes']==g['episodes']
        for file,sha in screened['code'].items():assert track('directions/'+file)==sha
        key='newdata/mirror/'+group+'_human_partner.json'
        assert mirror['inputs'][(T/key).relative_to(r.ROOT).as_posix()]==track(key)
    assert sorted(names)==strict['latest_runs']
    follow=data('audit/jump_follow/follow.json')
    track('audit/jump_follow/follow.py')
    decision=data('mix_choice.json')
    assert decision['state']==r.read(T/'trial01/fit.json')['state']
    assert decision['code']==track('mix_choice52.py')
    assert decision['selected']==data('trial01/calibration48.json')['running_heavy_attack_mix']==.98
    assert decision['prior']==files['mix/calibration48.json']
    assert track('experiment90/fit.json')==r.read(T/'trial01/fit.json')['initial_fit']
    track('probe_final52.py')
    track('select_prior52.py')
    required=dict(guard=signs['selected']['guard'],turn=signs['selected']['turn'],
        jump=dict(changed=False,**jump['v2251']),
        reset=dict(changed=False,explicitly_retested=True,matched=checks['matched_latest'],prior=files['trial01/calibration48.json'],options=[.90,.95,.98]),
        mirror=dict(verified=mirror['accepted'],reviewed=mirror['attempted']))
    track('refresh52.py')
    obj=dict(schema=1,base=r.PARENT,batch=digest(T/'batch.json'),groups=groups,inputs=required,files=files)
    f=T/'refresh.json'
    if f.exists():
        if obj!=r.read(f):raise ValueError('refresh receipt changed')
    else:
        if r._registered():raise ValueError('no generating receipts after registration')
        f.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print('Verified refresh',r.refresh_receipt())
if __name__=='__main__':refresh()
