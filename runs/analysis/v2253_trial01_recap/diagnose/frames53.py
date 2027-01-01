import json, math, statistics, csv
from pathlib import Path
from collections import Counter, defaultdict
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
LIVE=ROOT/'runs/live'
A={27032000:'轻一',27032010:'轻二',27032020:'轻三',27032030:'轻四',27032040:'轻五',
   27032200:'跑轻',27032210:'跑重',27032300:'滚攻',27032500:'重击',27032505:'重击',
   27033040:'左手跳击',27033050:'跳轻',27033070:'跳轻',27033071:'跳轻',27033230:'跳重',27033240:'跳重',27033250:'跳重',
   27033260:'跳重',27033270:'跳重',27033271:'跳重',884040000:'战技',884040001:'战技'}
ROLL={27110,27111,27112,27113}
T=['等','滚','轻','重','蓄重','松重','技','蓄技','松技','点防','重置','松防','跳','蹲','急避','蓝药']
def load(p):
    return json.loads(p.read_bytes())
def stream(p):
    with p.open('rb') as fp:
        for s in fp:
            if s.strip():yield json.loads(s)
def rows(p):
    with (p/'events.jsonl').open('rb') as fp:
        for s in fp:
            if s.startswith((b'{"event": "full_tactic_decision"',b'{"event": "roll_timing_decision"',b'{"event": "tactic_confirmation"',b'{"event": "full_tactic_confirmation"')):
                yield json.loads(s)
def short(j):
    if j==None:return '未知'
    if j in ROLL:return '翻滚'
    if j in A:return A[j]
    if 5000<=j<=5999:return '硬直'
    if j in (10020210,10020110,10020111,10020112,10020113,10020010,10020011,10020012,10020013,10000000):return '移动/站立'
    if j in (10019000,10019001,10019002,10019100):return '防御类'
    return str(j)
def save_csv(fn,rows):
    with (OUT/f'{fn}.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def block(b,p=LIVE/'human_restart_v2253_next_v2253_01',version=2253,n_games=6):
    cfg=load(p/'profile_restart.json')
    eps=list(stream(p/'episodes.jsonl'))
    assert len(eps)==n_games and all(e['terminal'] and not e['truncated'] and e['policy_version']==version for e in eps)
    assert not load(p/'run_summary.json')['training_batches']
    ev=defaultdict(dict)
    for x in rows(p):
        if x['event']=='full_tactic_decision':
            m=x['conditional_tactic_mask']
            ev[x['action_id']].update(legal=[i for i,v in enumerate(m) if v],mechanical=x['gates']['actions']['roll']['reason'])
        elif x['event']=='roll_timing_decision':
            f=x['proof'];ev[x['action_id']].update(why=f['reason'],visible=bool(f.get('allowed')))
        else:
            v=x['record']
            if v.get('tactic_name')=='roll':
                ev[v['action_id']].update(roll_confirm=v['status'])
            if v['status'] in ('confirmed','attack_animation_confirmed','confirmed_family_expected_mismatch'):
                ev[v['action_id']].update(confirm=v['result_clock']['animation_id'],at=v['observed_at'])
    ss=stream(p/'learner/samples.jsonl');q=next(ss)
    maps={e['episode_id']:[] for e in eps}
    for tr in stream(p/'transitions.jsonl'):
        a=tr.get('action')
        if not a:
            assert not tr.get('hp_events')
            continue
        assert a['policy_version']==version and a['from_sample_id']==tr['before']['sample_id']
        k=int(a['from_sample_id'].split(':')[-1]);g=maps[tr['before']['episode_id']]
        while q['sequence']<k:q=next(ss)
        assert q['sequence']==k and q['read_ended']==tr['before']['sampled_at']
        l,r=q['slots'][:2]
        u=ev[a['action_id']]
        assert u and (1 in u['legal'])==a['actual_mask'][13]
        x=a['sampled_action'][2];assert x in u['legal']
        if None in (l['animation_internal_id'],r['animation_internal_id']):
            print("unknown",k);assert l['animation_internal_id']!=None
        dmg=[(int(h['actor']=='self'),h['amount'],h['interval_end']) for h in tr['hp_events'] if h['kind']=='damage' and h['scope']=='combat']
        g.append(dict(k=k,t=q['monotonic'],x=x,m=u['legal'],why=u['why'],mech=u['mechanical'],viz=u['visible'],
            d=round(math.hypot(l['position_x']-r['position_x'],l['position_z']-r['position_z']),3),
            ids=(l['animation_internal_id'],r['animation_internal_id']),ph=(l['animation_elapsed_seconds'],r['animation_elapsed_seconds']),
            roll_confirm=u.get('roll_confirm',''),confirm=u.get('confirm'),at=u.get('at'),dmg=dmg))
    for n,e in enumerate(eps):
        assert sum(h for f in maps[e['episode_id']] for side,h,_ in f['dmg'] if side==1)==e['damage_taken']
        assert sum(h for f in maps[e['episode_id']] for side,h,_ in f['dmg'] if side==0)==e['damage_dealt']
        yield (1+n if b==1 else 10+n),e,maps[e['episode_id']],cfg['checkpoint_sha256']
def act(g,f):
    return f"{T[g[f]['x']]}@{g[f]['k']}"
def opts(f):
    return '/'.join(T[i] for i in f['m'])
def analyze(n,e,g):
    # Split observed attacks by combatant and animation, using the game's internal clock.
    # Jump-to-landing and weapon skill phases remain a single use.
    hits=[];output=[];assess=[];rc=[]
    for side in [0,1]:
        groups=[]
        for i,f in enumerate(g):
            aid=f['ids'][side]
            name=A.get(aid)
            if not name:continue
            if (groups and groups[-1]['end']==i-2 and g[i-1]['ids'][side]==None and 
                g[i-2]['ids'][side]==aid and 0<=f['ph'][side]-g[i-2]['ph'][side]<.1):
                # Same animation, continuous clock on both sides of one missing reading.
                groups[-1]['end']=i
                continue
            if groups and groups[-1]['end']==i-1 and name==groups[-1]['name'] and (name in ('跳重','跳轻','战技','重击') or f['ph'][side]>=g[i-1]['ph'][side]-.08):
                groups[-1]['end']=i
            else:groups.append(dict(start=i,end=i,name=name,matches=[]))
        for i,f in enumerate(g):
            for j,h,t in f['dmg']:
                if j!=side:continue
                prev=next((a for a in reversed(groups) if a['start']<=i),None)
                if prev and i>prev['end'] and short(f['ids'][side])!='硬直':
                    print('boundary',n,i,side,h,prev,[(x['k'],x['ids'],tuple(round(z or 0,3)for z in x['ph']))for x in g[i-2:i+2]],t-g[prev['end']]['t'])
                assert prev and (prev['end']>=i or (i==prev['end']+1 and t-g[i-1]['t']<.10) or (t-g[prev['end']]['t']<.2 and short(f['ids'][side])=='硬直')),(n,i,prev)
                prev['matches'].append((i,h,t))
        for num,a in enumerate(groups):
            lo,hi=a['start'],a['end'];z=g[lo];name=a['name'];damage=sum(y[1] for y in a['matches'])
            lim=a['matches'][0][0] if damage else hi
            subset=g[lo:lim+1]
            roll=[f for f in subset if 1 in f['m']]
            can=[f for f in subset if len(f['m'])>1]
            if side:
                rollsel=[f for f in roll if f['x']==1]
                flag=('选滚' if rollsel else '能滚未选') if roll else '无可选滚'
                output.append(dict(game=n,attack=name,onset=z['k'],through=g[lim]['k'],damage=damage,
                    roll=flag,eligible=' '.join(str(f['k']) for f in roll),selected=' '.join(str(f['k']) for f in rollsel),
                    roll_status=' '.join(f['roll_confirm'] for f in rollsel),first_mask=opts(roll[0]) if roll else '',last_nonforced=opts(can[-1]) if can else '',
                    last_nonforced_action=act(g,g.index(can[-1],lo)) if can else '',
                    any_visible=any(f['viz'] for f in subset),mech_reasons=dict(Counter(f['mech'] for f in subset)),
                    timing_reasons=dict(Counter(f['why'] for f in subset)),host_onset=short(z['ids'][0]),distance=z['d']))
                for i,h,t in a['matches']:
                    f=g[i];near=range(max(0,i-50),i+1)
                    prior=next((j for j in reversed(near) if g[j]['x'] and len(g[j]['m'])>1),None)
                    last=next((j for j in reversed(near) if len(g[j]['m'])>1),None)
                    swap=sum(amt for j in range(max(0,i-12),min(len(g),i+13)) for ss,amt,tt in g[j]['dmg'] if ss==0 and abs(tt-t)<=.30)
                    hits.append(dict(game=n,k=f['k'],hp=h,enemy_attack=name,enemy_from=z['k'],host_at_hit=short(f['ids'][0]),
                        host_phase=round(f['ph'][0],3),roll=flag,eligible=output[-1]['eligible'],selected=output[-1]['selected'],
                        prior_nonempty=act(g,prior) if prior!=None else '',last_free=act(g,last) if last!=None else '',
                        choices=opts(g[last]) if last!=None else '',at_hit_mask=opts(f),last_free_dist=g[last]['d'] if last!=None else '',
                        roll_status=output[-1]['roll_status'],near_dealt=swap,delay_ms=round(1000*(t-z['t'])),technical=output[-1]['mech_reasons'],timing=output[-1]['timing_reasons']))
            else:
                select=next((j for j in range(max(0,lo-24),min(len(g),lo+3)) if g[j]['confirm'] in A and A[g[j]['confirm']]==name and abs(g[j]['at']-z['t'])<.08),None)
                j=select;pkt=g[select] if select!=None else None
                nxt=groups[num+1]['start'] if num+1<len(groups) else len(g)
                stop=min(z['t']+1.0,g[nxt]['t'] if nxt<len(g) else float('inf'))
                suffered=sum(h for f in g[lo:nxt] for side,h,t in f['dmg'] if side==1 and z['t']<=t<stop)
                dodge=next((f['k'] for i,f in enumerate(g[lo:nxt],lo) if f['t']<z['t']+.7 and f['ids'][1] in ROLL and i>0 and g[i-1]['ids'][1] not in ROLL),None)
                assess.append(dict(game=n,attack=name,onset=z['k'],hp=damage,hp_at=' '.join(str(g[y[0]]['k']) for y in a['matches']),
                    decision=pkt['k'] if pkt else '',distance=pkt['d'] if pkt else '',mask=opts(pkt) if pkt else '',
                    enemy_on_choice=short(pkt['ids'][1]) if pkt else '',enemy_phase=round(pkt['ph'][1],3) if pkt and pkt['ph'][1]!=None else '',
                    enemy_new_roll_700ms_or_next=dodge or '',taken_by_next_or_1s=suffered,shift=round(z['d']-pkt['d'],2) if pkt else ''))
    for i,f in enumerate(g):
        if f['ids'][0] not in ROLL or (i and g[i-1]['ids'][0] in ROLL):continue
        j=i
        while j<len(g) and g[j]['ids'][0] in ROLL:j+=1
        begin=[x for x in range(i,j) if 2 in g[x]['m'] and len(g[x]['m'])>1]
        if not begin:continue
        pick=next((k for k in begin if g[k]['x']==2),None)
        launched=next((x for x in assess if x['attack']=='滚攻' and pick!=None and x['decision']==g[pick]['k']),None)
        first=g[begin[0]]
        follow=[f for f in g[begin[0]:] if f['t']<first['t']+1.]
        dealt=sum(h for f in follow for side,h,t in f['dmg'] if side==0 and t<first['t']+1.)
        taken=sum(h for f in follow for side,h,t in f['dmg'] if side==1 and t<first['t']+1.)
        def tail(length):
            return [sum(h for f in g[begin[0]:begin[0]+60] for s,h,t in f['dmg'] if s==side and first['t']<=t<first['t']+length) for side in [0,1]]
        assert tail(1.)==[dealt,taken]
        rc.append(dict(game=n,start=f['k'],first=first['k'],d=first['d'],d_delta=round(first['d']-g[max(0,begin[0]-3)]['d'],3),
            enemy=short(first['ids'][1]),phase=round(first['ph'][1],3) if first['ph'][1]!=None else '',options=opts(first),chose=T[first['x']],light=g[pick]['k'] if pick!=None else '',
            delta_ms=round((first['t']-g[max(0,begin[0]-3)]['t'])*1000,2),dealt1s=dealt,taken1s=taken,dealt075=tail(.75)[0],taken075=tail(.75)[1],dealt125=tail(1.25)[0],taken125=tail(1.25)[1],confirmed=bool(launched),dealt=launched['hp'] if launched else '',cost=launched['taken_by_next_or_1s'] if launched else ''))
    return hits,output,assess,rc
def main():
    trace=[]
    hashes=set();hits=[];threats=[];attacks=[];rolls=[];matches=[]
    for b in (1,):
        for n,e,g,hsh in block(b):
            hashes.add(hsh)
            for f in g:
                trace.append(dict(game=n,k=f['k'],ts=f['t'],self_id=f['ids'][0],self_s=f['ph'][0],enemy_id=f['ids'][1],
                    enemy_s=f['ph'][1],d=f['d'],action=T[f['x']],mask=opts(f),dodge_mechanical=f['mech'],dodge_timing=f['why'],
                    confirm=f['confirm'],roll_confirm=f['roll_confirm'],dealt=sum(v for s,v,_ in f['dmg'] if s==0),taken=sum(v for s,v,_ in f['dmg'] if s==1)))
            h,t,a,r=analyze(n,e,g)
            assert sum(f['hp'] for f in h)==e['damage_taken'] and sum(f['hp'] for f in a)==e['damage_dealt']
            print(n,len(g),len(h),len(a),sum(not x["decision"] for x in a))
            hits.extend(h);threats.extend(t);attacks.extend(a);rolls.extend(r)
            matches.append(dict(game=n,outcome=e['outcome'],dealt=e['damage_dealt'],taken=e['damage_taken'],steps=len(g),damage_rows=len(h),swings=len(a)))
    assert len(hashes)==1 and len(matches)==6
    assert sum(a['dealt'] for a in matches)==19587 and sum(a['taken'] for a in matches)==15802
    for name,l in [('trace',trace),('hits',hits),('threats',threats),('attacks',attacks),('roll_choices',rolls),('matches',matches)]:
        save_csv(name,l)

if __name__=="__main__": main()
