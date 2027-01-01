"""Symmetric attack and exchange ledger for V2237. Evidence only, no actor labels."""
from frames import *
import gzip,statistics
from itertools import groupby
W,wt=au.catalog()
catalog=json.loads(gzip.decompress((D.parents[3]/'data/frame_data/1.17/catalog.json.gz').read_bytes()))['entries']
def dodge(anim):
 if anim is None:return None
 e=catalog.get(f'a{anim//1000000:03}_{anim%1000000:06}',{}).get('events',{})
 return next((c['range']['Regular'][0] for c in e.get('cancels',[]) if c['type']=='Dodge'and 'Regular'in c['range']),None)
def name(a):
 if a in au.LABELS:return au.LABELS[a]
 if a in au.FIRE:return 'flame'
 if a in range(27110,27114):return 'roll'
 if a and 5000<=a<6000:return 'hurt'
 if a and 27033200<=a<=27033279:return 'jump_heavy'
 if a and 27033000<=a<=27033079:return 'jump_light'
 if a in (27032500,27032505):return 'heavy'
 if a in (10020210,):return 'run'
 if a in range(10020110,10020114):return 'walk'
 if a in (10000000,):return 'idle'
 return str(a)
def shift(T,n,e):
 if n>e:return None
 x=[T.get(i)for i in range(n,e+1)]
 if any(not f or not f['ok'] or f['d']<.08 for f in x):return None
 a=b=0
 for u,v in zip(x,x[1:]):
  if v['t']-u['t']>.075:return None
  vec=[(x1-x0)/u['d'] for x0,x1 in zip(*u['xy'])]
  a+=sum((y-x)*j for x,y,j in zip(u['xy'][0],v['xy'][0],vec))
  b+=sum((x-y)*j for x,y,j in zip(u['xy'][1],v['xy'][1],vec))
 return [round(z,3) for z in (a,b)]
def segs(fs):
 seg={}
 prev=None
 for j,f in enumerate(fs):
  f['seg']=[None,None]
  for i,a in enumerate(f['a']):
   if a not in W and a not in au.ENDINGS:continue
   if not f['ok'] or f['p'][i]is None:continue
   last=prev and prev['seg'][i]
   k=prev['a'][i]if prev else None
   release=(k,a) in [(884040000,884040001),(27032500,27032505)] or k and (27033000<=k<=27033279)and a%100 in (70,71,72)
   same=k==a and prev['p'][i]!=None and prev['p'][i]-.45<=f['p'][i]
   # Persist a move's identity over one unknown sample if the two
   # known clocks advance continuously. Do not invent the missing phase.
   if not last and j>=2 and prev['ok'] and k is None:
    prior=fs[j-2]
    old=prior['seg'][i]
    if old and prior['n']+1==prev['n']==f['n']-1 and prior['a'][i]==a and prev['t']-prior['t']<.075 and 0<f['t']-prior['t']<.118 and 0<=f['p'][i]-prior['p'][i]<=5:
     last=old
     same=True
     seg[old].setdefault('clock_gaps',[]).append(prev['n'])
   if last and prev['n']+1==f['n'] and f['t']-prev['t']<.075 and (release or same):s=last
   else:
    s=str(i)+'-'+str(f['n'])
    seg[s]=dict(key=s,side=i,n=f['n'],name=name(a),distance=f['d'],opp=name(f['a'][1-i]),ph=f['p'][i],active=[],dealt=[],taken=[])
   f['seg'][i]=s
   o=seg[s];o['end']=f['n']
   if any(typ=='Attack'and lo<=f['p'][i]<hi for typ,lo,hi in W.get(a,[])):o['active'].append(f['n'])
  prev=f
 return seg
def stage(a,p):
 if a in au.ENDINGS:return 'recovery'
 if a not in W or p is None:return name(a)
 ranges=[k[1:]for k in W[a]if k[0]=='Attack']
 if not ranges or a in au.FIRE:return 'ambiguous'
 if p+1.5<min(lo for lo,hi in ranges):return 'windup'
 if p-.5>=max(hi for lo,hi in ranges):return 'recovery' if not dodge(a) or p<dodge(a)else 'after_dodge'
 return 'edge'
def attack_context(f,i):
 return dict(seq=f['n'],dist=f['d'],own=f['a'][i],opponent=f['a'][1-i],ph=f['p'][i],foe_ph=f['p'][1-i])
def group(g):
 T={f['n']:f for f in g['frames']}; P={f['n']:f for f in g['peer']};S=segs(g['frames'])
 peerS=segs(g['peer'])
 paired={};contacts=[]
 for x in g['hits']:
  if x['kind']!='damage':continue
  v=x['who'];a=1-v;n=x['n'];f=T[n];s=f['seg'][a];delay=0
  if s is None:
   for k in range(1,5):
    b=T.get(n-k)
    if not b:break
    old=b['seg'][a]
    if old is not None:
     if any(lo-1<=b['p'][a]<=hi+3 for typ,lo,hi in W.get(b['a'][a],[]) if typ=='Attack') and x['t']-b['t']<=.145:
      s=old;delay=k
     break
  # Collapse simultaneous HP components only when the move identity agrees.
  # Terminal correction closes the health floor, not a new swing.
  if s and s in paired and x['t']-paired[s]['t']<=.18:
   h=paired[s];h['parts'].append(n);h['hp']+=x['hp'];continue
  victim=f['seg'][v]
  h=dict(id=len(contacts)+1,ep=g['ep'],n=n,parts=[n],t=x['t'],side=a,hp=x['hp'],source=s,victim=victim,move=S[s]['name']if s else None,delay=delay,trade=None,
    context=attack_context(f,v),phase=stage(f['a'][v],f['p'][v]),victim_move=name(f['a'][v]),peer=x.get('peer'),hurt=any(name(T[k]['a'][v])=='hurt' for k in range(n,n+6)if k in T))
  if x.get('peer') and x['peer']-1 in P:
   z=P[x['peer']-1]
   h.update(peer_before=attack_context(z,a),peer_phase=stage(z['a'][a],z['p'][a]),peer_victim=name(z['a'][a]),peer_source=name(z['a'][v]))
  contacts.append(h)
  if s:S[s]['dealt'].append(h['id']);paired[s]=h
  if victim:S[victim]['taken'].append(h['id'])
 for i,h in enumerate(contacts):
  if h['trade']:continue
  for y in contacts[i+1:]:
   if y['t']-h['t']>.70:break
   if h['side']==y['side'] or y['trade']:continue
   if h['victim'] and h['victim']==y['source']:
    h['trade']=y['id'];y['trade']=h['id'];break
   if y['t']-h['t']<.12:h['close_pair']=y['id'];y['close_pair']=h['id']
 for h in contacts:
  z=h['phase']
  if h['trade']:z='trade'
  elif h.get('close_pair'):z='ambiguous_trade'
  elif z in ('windup','recovery','after_dodge','edge'):
   if z=='windup' and h['victim'] and not h['hurt'] and S[h['victim']]['active']:z='windup_continued'
  elif z in ('idle','walk','run'):z='mobile'
  h['kind']=z
  h['verified_recovery']=bool(z=='recovery' and h.get('peer_phase')=='recovery'and h['victim_move']==h['peer_victim'])
  h['verified_intercept']=bool(z=='windup' and h.get('peer_phase')=='windup' and h['victim_move']==h['peer_victim'])
  h['free_roll_seq']=[b['n']for b in g['frames']if h['n']-18<=b['n']<=h['n']and h['source']and b['seg'][1]==h['source']and 1 in b.get('legal',b['mask'])and b['trainable']]if h['side']==1 else []
 choices={}
 for f in g['frames']:
  if not f['action'] or not f['action'][2]:continue
  k=f['confirm'][1]if f.get('confirm')else None
  if k and k in T and f['action'][2]in (2,3,6) and T[k]['seg'][0] and f['confirm'][0] in ('confirmed','confirmed_family_expected_mismatch','attack_animation_confirmed'):
   choices[T[k]['seg'][0]]=f
 for s,o in S.items():
  i=o['side'];n=o['n'];p=choices.get(s)if not i else None
  if not i and o['name']=='flame' and p is None:
   first,release=T.get(n-2),T.get(n-1)
   if first and release and first['action'][2]==6 and release['action'][2]==8 and release.get('confirm',[])[:2]==['confirmed_by_release',n]:
    p=first
    o['release_seq']=n-1
    o['decision_link']='skill_tap_release_then_animation'
  if p and p['n']>n and o['name']=='jump_light':
   # A late confirmation saw a landing transition, not a fresh attack.
   # Preserve the original confirmation and report earliest actual input as inferred.
   o['late_confirm_seq']=p['n']
   prior=[f for f in g['frames'] if n-6<=f['n']<n and f['action'][2]==2]
   p=prior[-1] if prior else None
   o['decision_link']='inferred_air_light_unconfirmed'
  if p:
   orig=p.get('guard_origin',p['n']);q=T[orig]
   o.update(choice_seq=orig,request_seq=p['n'],choice=q['action'],d0=q['d'],legal=q.get('legal',q['mask']),guard=bool(p.get('guard_origin')),choice_foe=name(q['a'][1]),choice_foe_id=q['a'][1],choice_foe_ph=q['p'][1],choice_foe_attack=q['seg'][1],elapsed=round(T[n]['t']-q['t'],4))
   o.update(choice_own=name(q['a'][i]),choice_p=q['p'][i],choice_foe_stage=stage(q['a'][1],q['p'][1]),origin_confirmation=q.get('confirm'),choice_held=q.get('held'))
   assert q['n']<=n
  b=o.get('choice_seq',n)
  o.update(ep=g['ep'],motion=shift(T,b-8,b),to_active=shift(T,b,o['active'][0])if o['active'] else None,nearest=min((T[j]['d']for j in o['active']),default=None),enemy_inv=any(T[j]['inv'][1-i] for j in o['active']),target_roll=any(name(T[j]['a'][1-i])=='roll'for j in o['active']))
  deals=[contacts[j-1]for j in o['dealt']];took=[contacts[j-1]for j in o['taken']]
  o['given']=sum(h['hp']for h in deals);o['lost']=sum(h['hp']for h in took)
  o['kinds']=[h['kind'] for h in took]
  o['counter']=[h['kind']for h in deals]
  o['seen']=bool(p and any(h['source'] and o['choice_foe_attack']==h['source']for h in took))
  o['contact_during']=any(h['kind']=='trade'for h in took+deals)
  if o['contact_during']:result='trade'
  elif o['given'] and o['lost']:result='both'
  elif o['given']:result='hit'
  elif took:result=took[0]['kind']
  elif o['enemy_inv']:result='evaded'
  elif o['active']:result='unanswered'
  else:result='no_active'
  o['result']=result
 possibilities=[]
 for f in g['frames']:
  if not f.get('opportunity')or not f['trainable']or not f['action']:continue
  n=f['n'];enemy=f['seg'][1]or name(f['a'][1])
  if not possibilities or possibilities[-1]['enemy']!=enemy or n>possibilities[-1]['end']+1:
   possibilities.append(dict(ep=g['ep'],enemy=enemy,n=n,end=n,move=name(f['a'][1]),d=f['d'],legal_light=[],decision=[],motion=shift(T,n-8,n)))
  w=possibilities[-1];w['end']=n
  if 2 in f.get('legal',f['mask']):w['legal_light'].append(n)
  if f['action'][2]:w['decision'].append([n,f['action'][2]])
 for w in possibilities:
  n=w['n'];e=w['end']
  w['next']=[[f['n'],f['action'][2]] for f in g['frames'] if n<=f['n']<=e+16 and f['action']and f['action'][2]]
  w['incoming']=[h['n']for h in contacts if h['side']==1 and n<=h['n']<=e+16]
  w['outgoing']=[h['n']for h in contacts if h['side']==0 and n<=h['n']<=e+18]
  w['followup_approach']=shift(T,n,min(max(T),e+7))
 assert [sum(h['hp']for h in contacts if h['side']==i) for i in (0,1)]==[g['dealt'],g['taken']]
 return dict(ep=g['ep'],out=g['out'],delta=g['dealt']-g['taken'],contacts=contacts,attacks=list(S.values()),opportunities=possibilities)

