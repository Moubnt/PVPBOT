"""Evaluate the first available decision per encounter, including undamaged ones."""
from evaluate54 import *
import sys
sys.path.insert(0,str(hostset(1)))
from frames53 import block, LIVE
from collections import defaultdict

def run():
    z=np.load(A/'host_pairs.npz',allow_pickle=False)
    index={(s,int(g),int(k)):i for i,(s,g,k) in enumerate(zip(z['group'],z['game'],z['seq'])) if '2253' in s}
    ta=z['ta'];mask=z['m'][:,12:];action=z['a'][:,2]
    incoming={(int(r['batch']),int(r['game']),int(r['onset'])):r for r in rows(D/'incoming.csv')}
    out=defaultdict(list);seen=set()
    for b in (1,2):
        threats=rows(hostset(b)/'threats.csv')
        stem=f'next_v2253_0{b}'
        for g,ep,frames,identity in block(1,LIVE/f'human_restart_v2253_{stem}',2253,6):
            assert identity==get(A/'fit.json')['source']
            byseq={x['k']:i for i,x in enumerate(frames)}
            for e in threats:
                if int(e['game'])!=g:continue
                start=int(e['onset']);tag=(b,g,start)
                assert tag not in seen
                seen.add(tag)
                end=int(e['through']);kind=e['attack'];hit=int(e['damage'])>0
                approach=incoming[tag] if tag in incoming else None
                jump=kind=='跳重'
                first=int(approach['approach']) if jump else start
                assert first<=start<=end
                span=frames[byseq[first]:byseq[end]+1]
                name=kind if kind in ('跑轻','跳重','轻一','跑重','滚攻') else '其他'
                far=(float(approach['approach_distance']) if jump else float(e['distance']))>=6.
                def first_label(label,frame):
                    row=dict(id=tag,hurt=hit,far=far)
                    if frame is not None:
                        k=frame['k']
                        row.update(seq=k,actual=frame['x'])
                        j=index.get((stem,g,k))
                        if j is not None:
                            assert action[j]==frame['x']
                            assert all(mask[j,r] for r in frame['m'] if r!=12)
                            v=ta[j]
                            row.update(wait=v[:,0].tolist(),attack=v[:,2:4].sum(1).tolist(),roll=v[:,1].tolist(),
                                       changed=int(v[0].argmax()!=v[1].argmax()))
                    out[name+'_'+label].append(row)
                earliest=next((f for f in span if 1 in f['m']),None)
                first_label('roll',earliest)
                prior=[]
                for f in span:
                    if 1 in f['m'] or f['t']-span[0]['t']>.25 or (jump and f['k']>=start):break
                    if 0 in f['m'] and (2 in f['m'] or 3 in f['m']):prior.append(f)
                    if f['x']!=0:break
                first_label('early',prior[0] if prior else None)
    def summary(items):
        chosen=[x for x in items if 'seq' in x]
        p=[x for x in chosen if 'attack' in x]
        o=dict(total=len(items),eligible=len(chosen),used=len(p),changed=sum(x['changed'] for x in p))
        if p:
            for k in ['wait','attack','roll']:
                y=np.array([x[k] for x in p])*100
                o[k]=list(y.mean(axis=0))+[float((y[:,1]-y[:,0]).mean())]
        return o
    def groups(items):
        return {k:summary([i for i in items if filt(i)])for k,filt in [('all',lambda i:True),('distant',lambda i:i['far']),
                       ('hit',lambda i:i['hurt']),('clean',lambda i:not i['hurt']),('set1',lambda i:i['id'][0]==1),('set2',lambda i:i['id'][0]==2)]}
    agg={k:groups(v) for k,v in out.items()}
    for k in sorted(agg):
        m=agg[k]['all']
        print(k,m['used'],m['eligible'],m['total'],'top',m['changed'],*(np.round(m[key],3) for key in ('attack','roll')if key in m),flush=True)
    (T/'exposure.json').write_text(json.dumps(dict(summary=agg,raw=out,policy_pairs=sha(A/'host_pairs.npz'),
                  frames_code=sha(hostset(1)/'frames53.py'),script=sha(__file__)),ensure_ascii=False,indent=1),encoding='utf8')
if __name__=='__main__':run()
