"""Local-only index check, no input injection. Decode both independent recordings."""
from pathlib import Path
from collections import Counter
import json,math,bisect,statistics,cv2,psutil
T=Path(__file__).resolve().parent
L=T.parents[1]/'live'/'human_restart_v2247_next_v2247_01'
OUT=T/'review'
def load(p):
    return json.loads(p.read_bytes())
def rows(p):
    with p.open('rb') as r:
        for l in r: yield json.loads(l)
def inspect(side):
    host=side=='learner'
    folder=L/side
    idx=list(rows(folder/'video_index.jsonl'))
    v=cv2.VideoCapture(str(folder/'review.mp4'))
    assert v.isOpened()
    times=[q['capture_arrived_at'] for q in idx]
    assert times==sorted(times)
    wanted={}
    if host:
        grid=load(T/'defense/trace.json')
        grid['frames']=[r for r in grid['frames']if 1<=r['g']<=12]
        assert len(grid['frames'])==sum(e['steps'] for e in rows(L/'episodes.jsonl'))
        watch={21078,21090,21102,21141,21160,21249,21262,21277,22058,22090,22165,22230,22338,22351,22364}
        watch.update(x['s']for x in grid['frames'] if x['e']==27032200 and x['b'][2] in (1,2))
        anchor={(x['g'],x['n']) for x in grid['frames'] if x['s'] in watch}
        (OUT/'tags.json').write_text(json.dumps({x['s']:[x['g'],x['n']] for x in grid['frames'] if x['s'] in watch}))
        for x in grid['frames']:
            if (x['g'],x['n']) in anchor:
                for j in range(-1,3):
                    k=bisect.bisect_left(times,x['t'])+j
                    wanted[k]=(x['g'],x['n'])
    else:
        # Use the human end's own clock and the opponent animation to locate the rolling attack.
        seen=set()
        for r in rows(folder/'samples.jsonl'):
            if (r['input'].get('human_capture_phase')=='human_combat' and 1<=r['input'].get('human_round',0)<=12 and r['slots'][0].get('animation_internal_id') in [27032200,27033240,27032020,27032040] and (r['input']['human_round'],r['slots'][0]['animation_internal_id']) not in seen):
                seen.add((r['input']['human_round'],r['slots'][0]['animation_internal_id']))
                i=bisect.bisect_left(times,r['read_ended'])
                for j in range(i-2,i+3):
                    wanted[j]=(r['input'].get('human_round',0),r['sequence'])
    frame_stats=[]
    for i,q in enumerate(idx):
        ok,img=v.read()
        assert ok and q['video_frame']==i
        mean,sd=cv2.meanStdDev(cv2.cvtColor(img[::8,::8],cv2.COLOR_BGR2GRAY))
        frame_stats.append([i,q.get('capture_observation_sequence'),times[i],round(float(mean[0,0]),3),round(float(sd[0,0]),3)])
        if i in wanted:
            g,n=wanted[i]
            assert cv2.imwrite(str(OUT/f'{side}_g{g}_a{n}_f{i}.jpg'),img)
    assert not v.read()[0] and len(idx)==load(folder/'video_worker_result.json')['frames']
    v.release()
    (OUT/(side+'.json')).write_text(json.dumps(frame_stats))
    return dict(frames=len(idx),unique=len(set(q['capture_sequence'] for q in idx)),
                flat=sum(r[-1]<1 for r in frame_stats),
                median_dt=statistics.median(y-x for x,y in zip(times,times[1:])),selected=wanted)
if __name__=='__main__':
    psutil.Process().cpu_affinity([8,9,10,11])
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    out={}
    for part in (1,):
        L=L.with_name(L.name[:-1]+str(part))
        OUT=T/'review'/str(part)
        OUT.mkdir(exist_ok=True)
        out[part]={k:inspect(k)for k in ('learner','human_partner')}
    report={s:dict(frames=sum(d[s]['frames']for d in out.values()),flat=sum(d[s]['flat']for d in out.values()))for s in out[1]}
    print(report)
    report['parts']=out
    (T/'review'/'coverage.json').write_text(json.dumps(report,indent=2))
