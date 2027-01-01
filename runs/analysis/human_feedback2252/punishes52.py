import sys,json,math,bisect,collections
from pathlib import Path
C=collections.Counter
def load(who,g):
 d=Path('runs/live/human_restart_v2251_next_v2251_0'+str(g))/who
 hum=who=='human_partner'
 keys=[]; times=[]; held=set(); start=None;up=None;dur=None
 for line in open(d/('human_inputs.jsonl' if hum else 'input_events.jsonl'),'rb'):
  e=json.loads(line)
  if hum:
   if e['phase']!='human_combat' or e['injected']:continue
   m=e['message']; key={513:'light',514:'light',516:'guard',517:'guard'}.get(m) or {87:'w',65:'a',83:'s',68:'d',32:'space'}.get(e.get('vk'));down=m in (256,513,516);t=e['at']
  else:
   if e.get('event')!='key_event':continue
   key=e['key'];down=e['operation']=='press';t=e['monotonic']
  if not key:continue
  if down:
   if key=='space' and key not in held:start=t
   held.add(key)
  else:
   if key=='space' and start is not None:up=t;dur=t-start;start=None
   held.discard(key)
  keys.append((t,key,down,set(held),t-start if start is not None else None,t-up if up else None,dur));times.append(t)
 rows=[];marks=[];prev=0;ph=0;rn=0;last=-100
 for line in open(d/'samples.jsonl','rb'):
  s=json.loads(line);i=s['input']
  if hum and i.get('human_capture_phase')!='human_combat' or not hum and s['mode']!='combat':continue
  a,b=s['slots'][:2];t=s['read_ended'];x=a.get('animation_internal_id');p=a.get('animation_elapsed_seconds')
  if t-last>2:rn+=1
  last=t
  if not a['valid'] or not b['valid'] or not a['locked']:continue
  dx=b['position_x']-a['position_x'];dz=b['position_z']-a['position_z']
  angle=abs(math.degrees(math.atan2(dx*a['facing_z']-dz*a['facing_x'],dx*a['facing_x']+dz*a['facing_z'])))
  h=set(i['human_os_held' if hum else 'held']);guard=(a.get('animation_clock_companion') or {}).get('animation_id') in (10019000,10019001,10019002) or x in (10019000,10019001,10019002)
  if x and p!=None:
   if x==27032000 and (x!=prev or p+.06<ph) and p<.13:marks.append(len(rows))
   prev=x;ph=p
  rows.append((t,angle,h,guard,x,a['position_x'],a['position_z'],dx,dz,rn if not hum else i['human_round'],s['sequence']))
 for n in marks:
  t=rows[n][0];win=[s for s in rows[max(0,n-28):n+1] if t-s[0]<.34]
  if t-win[0][0]<.22 or any(y[0]-x[0]>.075 for x,y in zip(win,win[1:])):continue
  peak=max(s[1] for s in win);back=any('s'in s[2] for s in win);k=keys[bisect.bisect_left(times,t-1.35):bisect.bisect_right(times,t+.008)]
  clicks=[r for r in k if r[1]=='light' and r[2] and t-r[0]<.54]
  if not clicks:continue
  c=clicks[-1];held=c[3]
  pre=[s for s in rows[max(0,n-75):n+1] if t-s[0]<1.3]
  guards=any(s[3] for s in pre if t-s[0]<.5);guardbutton=any('guard'in s[2] for s in pre) or any('guard'in e[3] for e in k)
  roll=any(s[4] and 27000<=s[4]<28000 for s in pre)
  stage='guardanim' if guards else 'guardkey' if guardbutton else 'noguard'
  kind='shortheld' if c[4]!=None and c[4]<1.4 else 'held' if c[4]!=None else 'shortrelease' if c[5]!=None and c[5]<.35 and c[6]<1.4 else 'released/other'
  hst=c[0]-(c[4] if c[4]!=None else ((c[5] or 0)+(c[6] or 0)))
  rollat=next((r[4] for r in reversed(pre) if r[0]<=hst),None)
  gi=next((r[0] for r in reversed(pre) if r[3] and t-r[0]<.5),None)
  src=next((r[4] for r in reversed(pre[:-1]) if r[4] and r[4] not in {10020110,10020111,10020112,10020113,10020210,10000000,10022100,10022101,10022102,10022103,10026020,10026030,10019000,10019001,10019002,10022200}),None)
  upkey=next((e[3] for e in reversed(k) if e[0]<=c[0] and e[1]=='space' and not e[2]),set())
  rear=''.join(sorted(upkey & set('wasd')))
  isreset=src in {27032000,27032010,27032300,27032210} and guards
  x0=next((r for r in reversed(pre) if r[0] <= c[0]-(c[5] or 0)-.065),win[0])
  _,_,_,_,_,px,pz,dx,dz,_,_ =x0
  m=max(-((s[5]-px)*dx+(s[6]-pz)*dz)/math.hypot(dx,dz) for s in win if s[0]>=x0[0])
  yield (peak,back,stage,roll,kind,(g-1)*6+rows[n][9],rows[n][-1],round(t-c[0],3),''.join(sorted(held)),round(c[4] or c[6] or 0,3),round(c[5] or 0,3),round(rows[n][1]),rollat,rear,isreset,round(m,2),src)
import statistics


import sys,json,math,collections
from pathlib import Path
sys.path[:0]=['runs/analysis/human2231','runs/analysis/guard_demo_2232']
import coach as co
allhits=[]
for ii in (1,2):
 p=Path('runs/live/human_restart_v2251_next_v2251_0'+str(ii))
 gs=co.timeline(p,list(co.rows(p/'episodes.jsonl')))
 co.locations(p,gs)
 pgs=co.peer_groups(p,len(gs))
 for gi,(g,pg) in enumerate(zip(gs,pgs),1+(ii-1)*6):
  co.align(g,pg)
  hs=co.segments_hit(g)
  for h in hs:
   if h['who'] or h['stage']!='recovery' or h['trade'] or h.get('ambiguous_trade'): continue
   f=g.frames[h['idx']]
   if any(y['who'] and h['seg'][0]!=None and y['seg'][0]==h['seg'][0] for y in hs):continue
   allhits.append((gi,h.get('peer_seq'),h['source_action'],h['victim_state'],int(h['hp']),f.seq,h['id']))


z=[x for i in (1,2)for x in load("human_partner",i)]
matches=[]
for gi,seq,src,vic,hp,sid,k in allhits:
 r=dict(game=gi, seq=seq, action=src, target=vic, hp=hp, host=sid, local_event_id=k)
 matches.append(r)
 if src!='light1' or seq is None:continue
 a=[x for x in z if x[5]==gi and 0<=seq-x[6]<27]
 if not a:continue
 x=a[-1]
 r.update(turned=bool(x[0]>90 and x[1]), peak_deg=round(x[0],2), back=x[1], stage=x[2],roll=x[3],kind=x[4],onset=x[6],key=x[8],prior=x[16],reset=bool(x[14]),back_distance=x[15])
out=dict(criterion="recovery, no simultaneous or ambiguous trade, no own damage on corresponding attack; user POV ordinary Light 1 onset within 26 samples; peak>90 and S in preceding 340ms. Descriptive only.",records=matches)
print(C(x["action"]for x in matches),C((r.get("stage"),r.get("reset")) for r in matches if r.get("turned")),flush=True)
(Path(__file__).resolve().parent/'punishes.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf8')
