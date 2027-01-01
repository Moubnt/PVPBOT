"""Conservative physical support screen. Never replays keys or talks to either machine."""
from extract import *
from types import SimpleNamespace
from bisect import bisect_left
import statistics
KEY={1:'space',2:'light',3:'heavy',6:'skill'}
ATK={27032000:13,27032010:12,27032020:13,27032030:12,27032040:14,27032050:14,27032200:16,27032210:16,27032300:8,27032310:12,27032400:19,884040000:50}
ROLL={27110,27111,27112,27113}
FAM={1:ROLL,2:set(ATK)-{27032210,884040000},3:{27032210},6:{884040000}}
walk={10000000,10020110,10020111,10020112,10020113,10020210}
MOVE=frozenset('wasd')
CAUTION={'guard','f','jump','jump_f','skill','heavy','light'}
def rd(v,human):
    out=get(D/f"{v}_{'human_partner' if human else 'learner'}.json")
    return {r[0]:r for r in out['frames']},out['keys']
def batches(v,human):
    for ep in range(1,13):
        if v=='2247' and human and ep==5:continue
        p=bucket(v)/'batches'/f"{tag(v)}_{ep}_{'human'if human else 'host'}.npz"
        with np.load(p,allow_pickle=False)as f:
            actions=f['a'].tolist()
            indices=f['seq'][f['j']].tolist()
            assert len(indices)==len(actions)==len(set(indices))
            for n,a in zip(indices,actions):yield ep,n,tuple(a)
def source(v):
    q=bucket(v)/'build/physical'/tag(v)
    if v in TWO_PART:
        first=TWO_PART[v]
        m={}
        for part in [1,2]:
            for sp in (('train',) if v=='2248' and part==1 else ('train','validation')):
                for e in get(q.with_name(f'next_v{v}_0{part}')/sp/'source_rows.json'):
                    assert 1<=e['round']<=(first if part==1 else 12-first)
                    e['round']+=first*(part-1);e['sequence']+=1000000*(part-1)
                    # Physical confirmation points into the same local segment as the action.
                    # Leave proof.event fields local to preserve provenance of captured input.
                    if part==2 and e.get('proof') and e['proof'].get('confirmation_sequence') is not None:
                        assert 0<=e['proof']['confirmation_sequence']<1000000
                        e['proof']['confirmation_sequence']+=1000000
                    assert e['sequence'] not in m
                    m[e['sequence']]=e
        return m
    return {r['sequence']:r for p in ['train','validation']for r in get(q/p/'source_rows.json')}
def turns(f):
    return math.atan2(f[7],f[6])
def bearing(f):
    return math.atan2(f[9]-f[5],f[8]-f[4])
def diff(x,y):
    return abs((x-y+math.pi)%(2*math.pi)-math.pi)
def origin(fr,n,human):
    f=fr[n];b=bearing(f);u,v=math.cos(b),math.sin(b)
    def view(i):
        p=fr[i]
        dx,dz=p[4]-f[4],p[5]-f[5]
        yaw=turns(p)
        return (p[2],p[3],dx*u+dz*v,dz*u-dx*v,yaw-b,yaw-bearing(p),p[1]-f[1])
    return view
def make(fr,n,ep,a,human,meta,edges,ts,ver):
    if n not in fr:return 'missing'
    f=fr[n];held=set(f[10]);d,s,t=a
    if t not in (0,*KEY):return 'non_direct'
    if t==6:return 'multiphase_skill'
    if t==0:
        if f[2]not in walk-{10000000} or d==0:return 'not_free_locomotion'
        if s!=0:return 'sprint_transition'
    if not human and f[12]:return 'already_committed'
    if held&CAUTION:return 'held_action'
    # Combat sprint and roll use different space-key semantics.
    if human:
        assert meta['round']==ep and meta['action']==list(a) and meta['at']==f[1]
        if set(meta['physical_held'])!=held:return 'key_snapshot'
        if n+1 not in fr:return 'gap'
        es=edges[bisect_right(ts,f[1]):bisect_right(ts,fr[n+1][1])]
        if any(e[3]!=ep for e in es):return 'edge_round'
        after=held.copy()
        for e in es:
            if e[2]:after.add(e[1])
            else:after.discard(e[1])
        if t:
            pf=meta['proof']
            if not pf.get('confirmation_sequence'):return 'unconfirmed'
            press=pf['event']['at']
            if not any(e[0]==press and e[1]==KEY[t]and e[2]for e in es):return 'unverified_key'
            if any(e[1]=='guard' for e in es):return 'guard_edge'
        elif any(e[1] in CAUTION for e in es):return 'not_movement'
    else:
        if not meta:return 'not_dispatched'
        _,act,start,dispatch,held_after,es=meta
        assert act==list(a)
        if not 0<=start-f[1]<.05 or not 0<=dispatch-start<.05:return 'delayed_action'
        after=set(held_after)
        if t:
            presses=[e[0]for e in es if e[1]==KEY[t]and e[2]]
            if len(presses)!=1:return 'unverified_key'
            press=presses[0]
    if after & MOVE!=set(DIR[d]):return 'direction_changed'
    if t!=1 and ('space'in after)!= (s==1 or s==0 and 'space'in held):return 'space_mismatch'
    if t:
        if not 0<=press-f[1]<=.075:return 'press_latency'
        onset=None
        for i in range(n+1,n+21):
            if i not in fr:return 'onset_gap'
            r=fr[i];q=fr[i-1]
            if r[1]-press>.55:break
            if r[1]>=press and r[2]in FAM[t]and (r[2]!=q[2]or r[3]<q[3]-.01):
                onset=i;break
        if not onset:return 'no_target'
        target=fr[onset][2]
        if human and (onset!=pf['confirmation_sequence'] or target!=pf['actual_animation']):return 'onset_mismatch'
        if fr[onset][3]>.067:return 'late_target'
        if any(set(fr[k][10])&{'guard','jump','jump_f','f'}for k in range(n,onset+1)):return 'guard_or_jump'
        # Track the complete windup to the first attack window or through roll travel.
        goal=18/30 if t==1 else ATK[target]/30
        end=onset
        while fr[end][3]+.00001<goal:
            end+=1
            if end not in fr or end-onset>65:return 'incomplete_target'
            if fr[end][2]!=target or fr[end][3]<fr[end-1][3]-.01:return 'interrupted_target'
        if human:
            future=edges[bisect_right(ts,press):bisect_right(ts,fr[onset][1])]
            if any(e[2]and e[1]in CAUTION|{'space'}for e in future):return 'ambiguous_queue'
        latency=fr[onset][1]-press
    else:
        onset=n;target=None;end=n+4;latency=0.
        if f[2]not in walk|set(ATK)|ROLL and not 5000<=f[2]<6000:return 'other_state'
        if any(i not in fr for i in range(n,end+1)):return 'gap'
        if any(set(fr[k][10])&CAUTION or fr[k][12] for k in range(n,end+1)):return 'overlap_input'
        if any(fr[k][2]in set(ATK)|ROLL and (fr[k-1][2]!=fr[k][2]or fr[k-1][3]>fr[k][3]+.01)for k in range(n+1,end+1)):return 'new_action'
        if human and any(e[2]and e[1]in CAUTION for e in edges[bisect_right(ts,f[1]):bisect_right(ts,fr[end][1])]):return 'input_overlap'
        if any(set(fr[k][10])!=after for k in range(n+1,end+1)):return 'unstable_controls'
        if human and any(True for e in edges[bisect_right(ts,fr[n+1][1]):bisect_right(ts,fr[end][1])]):return 'unstable_controls'
        if not after.issubset(MOVE|{'space'}) or after-MOVE!=held-MOVE:return 'unusual_hold'
        if any(fr[k][2]not in walk-{10000000} for k in range(n,end+1)):return 'leaving_locomotion'
        if math.hypot(fr[end][4]-f[4],fr[end][5]-f[5])<.10:return 'stationary'
        yaw=bearing(f);dx,dz=fr[end][4]-f[4],fr[end][5]-f[5]
        want=math.atan2(int('a'in after)-int('d'in after),int('w'in after)-int('s'in after))
        # Locked forward is +longitudinal, left is positive yaw in x-z.
        if diff(math.atan2(dz,dx)-yaw,want)>math.radians(37):return 'unaligned_direction'
    if n-1 not in fr:return 'gap'
    for i in range(n-1,end+1):
        r=fr[i]
        if human and r[11]!=ep:return 'round'
        if i>n-1 and not .012<=r[1]-fr[i-1][1]<=.055:return 'cadence'
        if math.hypot(r[8]-r[4],r[9]-r[5])<.20 or abs(math.hypot(r[6],r[7])-1)>.02:return 'degenerate'
    view=origin(fr,n,human)
    path=[view(i)for i in range(n-1,end+1)]
    key=(a, f[2], 'space'in held if t!=1 else 'explicit_roll', target)
    if not t:key+=(tuple(r[0] for r in path),)
    return SimpleNamespace(v=ver,ep=ep,n=n,onset=onset,end=end,key=key,points=path,lat=latency,an=f[2],target=target,act=a)
def collect(v,human):
    fr,edges=rd(v,human)
    if human:
        M=source(v); ts=[e[0]for e in edges];assert ts==sorted(ts)
    else:M={e[0]:e for e in edges};ts=[]
    for ep,n,a in batches(v,human):
        r=make(fr,n,ep,a,human,M.get(n),edges,ts,v)
        yield r,ep,n,a
def pair(p,q):
    assert p.key==q.key and p.v!=q.v and q.v in REFERENCE_VERS
    # Compare each paired physical sample, with up to one tick of alignment
    # around transitions. Unmatched intervening animation IDs are excluded.
    A,B=p.points,q.points
    if abs(p.lat-q.lat)>.052 or abs(p.onset-p.n-q.onset+q.n)>1:return
    if abs(A[1][1]-B[1][1])>.072:return
    if p.target is None:pairs=zip(A,B)
    else:
        if abs(len(A)-len(B))>2:return
        def stages(X):
            return [x[0]for i,x in enumerate(X)if not i or X[i-1][0]!=x[0]]
        if stages(A)!=stages(B):return
        pairs=[]
        for x,y in ((A,B),(B,A)):
            for i,u in enumerate(x):
                choice=[v for v in y[max(0,i-2):i+3] if v[0]==u[0] and abs(v[6]-u[6])<=.056]
                if not choice:return
                pairs.append((u,min(choice,key=lambda v:abs(v[1]-u[1])+.45*abs(v[6]-u[6]))))
    phase=angle=distance=dt=0.
    for x,y in pairs:
        if x[0]!=y[0]:return
        ph=abs(x[1]-y[1]);clock=abs(x[6]-y[6]);ang=max(diff(x[4],y[4]),diff(x[5],y[5]));dist=math.hypot(x[2]-y[2],x[3]-y[3])
        if clock>.056 or ph>.072 or ang>math.radians(15) or dist>(.12 if p.target else .075):return
        phase=max(phase,ph);distance=max(distance,dist);angle=max(angle,ang);dt=max(dt,clock)
    return dict(max_deg=round(math.degrees(angle),3),max_m=round(distance,4),max_phase_s=round(phase,4),max_clock_s=round(dt,4),lag_delta_s=round(abs(p.lat-q.lat),4))
def run():
    assert __debug__
    bank=defaultdict(list);summary={};w={};evidence=[];reject={}
    for v in REFERENCE_VERS:
        ac=Counter()
        for x,ep,n,a in collect(v,False):
            if isinstance(x,str):continue
            bank[x.key].append(x);ac[a[2]]+=1
        print('bank',v,ac,flush=True)
    for v in VERS:
        ac=Counter();ok=Counter();why=Counter();k=tag(v);w[k]={str(i):[]for i in range(1,13)}
        reject[k]=[]
        for x,ep,n,a in collect(v,True):
            ac[a[2]]+=1
            def no(code):
                why[code]+=1;reject[k].append((ep,n,a,code))
            if isinstance(x,str):no(x);continue
            pool=[y for y in bank[x.key]if y.v!=v]
            if not pool:no('no_equivalent_action_state');continue
            candidates=[]
            for y in pool:
                result=pair(x,y)
                if result:
                    dist=result['max_m']/.075+result['max_deg']/15+result['max_phase_s']/.072+result['lag_delta_s']/.052
                    candidates.append((dist,y,result))
            if not candidates:no('motion_or_timing');continue
            dist,y,res=min(candidates,key=lambda r:r[0])
            ok[a[2]]+=1;w[k][str(ep)].append(n)
            evidence.append(dict(tag=k,game=ep,seq=n,action=list(a),source=x.an,target=x.target,onset=x.onset,end=x.end,model_version=y.v,model_game=y.ep,model_seq=y.n,model_onset=y.onset,model_end=y.end,eligible_matches=len(candidates),**res))
        summary[k]=dict(n=sum(ac.values()),accepted=sum(ok.values()),candidate=ac,accepted_by_tactic=ok,rejected=why)
        print(v,ac,ok,sum(ok.values()),why.most_common(6),flush=True)
    save(D/'summary.json',summary)
    with (D/'evidence.jsonl').open('w',encoding='utf8')as f:
        for e in evidence:f.write(json.dumps(e,separators=(',',':'))+'\n')
    save(D/'rejected.json',reject)
    assert set(w)==set(map(tag,VERS))
    for k,groups in w.items():
        assert set(groups)==set(map(str,range(1,13)))
        assert sum(map(len,groups.values()))==summary[k]['accepted']
        assert all(u==sorted(set(u))for u in groups.values())
    save(D/'whitelist.json',w)
if __name__=='__main__':run()

