"""Rebuild a compact replay index from immutable human v2237 logs. Offline reads only."""
from pathlib import Path
import sys,math,json,hashlib
from collections import Counter,defaultdict
from difflib import SequenceMatcher
D=Path(__file__).resolve().parent
R=D.parents[2]/'live/human_restart_v2237_next_v2237_01'
sys.path.insert(0,str(D.parents[1]/'night79/losses'))
import audit as au
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
def rows(p):
 with p.open('rb')as f:
  for line in f:
   if line.strip():yield json.loads(line)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sn(k):return int(k.split(':')[-1])
def hp(zz):return [int(s['hp'])for s in zz]
def sample(r):
 ss=r['slots'];inp=r['input'];a,b=ss
 xy=[[s['position_x'],s['position_z']]for s in ss]
 return dict(n=r['sequence'],t=r['read_ended'],ok=not r['external_gap']and all(s['valid'] for s in ss),
   held=inp.get('human_os_held',inp.get('held')),hp=hp(ss),st=[s['stamina_raw']for s in ss],d=round(math.dist(*xy),4),xy=xy,
   a=[s['animation_internal_id']for s in ss],p=[round(s['animation_elapsed_seconds']*30,3)if s.get('animation_elapsed_seconds')!=None else None for s in ss],
   clock=[s.get('animation_clock_observed')for s in ss],speed=[s.get('animation_speed') for s in ss],
   inv=[s.get('roll_iframe_effect_present')for s in ss],turn=[[s.get('facing_x'),s.get('facing_z')]for s in ss])
def go(R, D, version):
 assert __debug__
 E=list(rows(R/'episodes.jsonl'));assert len(E)==6 and all(e['policy_version']==version and e['terminal']and not e['truncated'] for e in E)
 cfg=read(R/'configuration.json')
 win,digest=au.catalog();assert digest==cfg['frame_data']['catalog']['sha256']
 G=[dict(ep=i,steps=e['steps'],out=e['outcome'],dealt=e['damage_dealt'],taken=e['damage_taken'],start=e['started_at'],hits=[],frames=[],peer=[],edges=[])for i,e in enumerate(E,1)]
 T={};A={};S={}
 for x in rows(R/'transitions.jsonl'):
  if x['event']!='transition':continue
  b=x['before'];g=G[sn(b['episode_id'])-1];n=sn(b['sample_id']);a=x['action'];assert n not in T
  for e in x['hp_events']:
   if e['scope']!='combat':continue
   g['hits'].append(dict(who=int(e['actor']=='enemy'),kind=e['kind'],n=n,hp=e['amount'],t=e['interval_end'],start=e['interval_start'],source=e['source']))
  r=dict(n=n,source=b['sampled_at'],phase=x['round_phase'],action=a['sampled_action'] if a else None,mask=[i for i,v in enumerate(a['actual_mask'][12:]) if v] if a else [],
      trainable=bool(x['trainable']and not x.get('frozen_human_miss') and not x.get('frozen_human_jitter')),decision_id=a['action_id']if a else None)
  if a:A[a['action_id']]=r
  T[n]=r;g['frames'].append(r)
 for g in G:
  assert len(g['frames'])==g['steps']
  assert [sum(h['hp']for h in g['hits'] if h['kind']=='damage' and h['who']==s) for s in [0,1]]==[g['taken'],g['dealt']]
 for x in rows(R/'learner/samples.jsonl'):
  if x['sequence']not in T:continue
  r=T[x['sequence']];v=sample(x)
  assert abs(r['source']-v['t'])<.001
  r.update(v);S[v['t']]=v['n']
 for x in rows(R/'human_partner/samples.jsonl'):
  if x['mode']not in ('opponent','death_draining'):continue
  i=x['input']['human_round'];assert 1<=i<=6
  g=G[i-1];g['peer'].append(sample(x))
  for e in (x.get('hp_micro')or {}).get('events',[]):
   if e['kind']=='damage'and e['reliable_interval']:
    g['edges'].append(dict(who=int(e['actor']=='self'),hp=e['old']-e['new'],n=x['sequence']))
 for g in G:
  for s in [0,1]:
   ha=[h for h in g['hits'] if h['kind']=='damage' and h['who']==s];hb=[h for h in g['edges'] if h['who']==s]
   m=SequenceMatcher(None,[h['hp']for h in ha],[h['hp']for h in hb],autojunk=False)
   for ia,ib,k in m.get_matching_blocks():
    for j in range(k):ha[ia+j]['peer']=hb[ib+j]['n']
 events=Counter()
 with (R/'events.jsonl').open('rb')as f:
  for line in f:
   if not line.strip():continue
   tag=line.split(b'"',4)[3].decode('ascii');events[tag]+=1
   if tag in ('tactic_confirmation','full_tactic_confirmation'):
    h=json.loads(line)['record'];r=A.get(h['action_id'])
    if r is None or h['status']=='pending':continue
    clk=h.get('result_clock')or{}
    r['confirm']=[h['status'],S.get(h['observed_at']),clk.get('animation_id'),h.get('tactic_name')]
   elif tag=='full_tactic_decision':
    v=json.loads(line);r=A[v['action_id']];u=v.get('guard_reset_commitment')or{}
    cm=v.get('conditional_tactic_mask')
    if cm:r['legal']=[i for i,k in enumerate(cm)if k]
    if u.get('active')and u.get('guard_request_id'):r['guard_origin']=A[u['guard_request_id']]['n']
   elif tag=='guard_reset_intent_dispatched':
    v=json.loads(line);u=v['state'];r=A[u['guard_request_id']];r['guard_dispatch']=u.get('guard_direction',1)
   elif tag=='actuator_decision':
    v=json.loads(line);r=A.get(v['action_id'])
    if r is not None:r.update(physical=v.get('physical_action'),opportunity=v.get('punish_light_opportunity'))
   elif tag in ('frozen_human_missed_decision','frozen_human_isolated_jitter'):
    v=json.loads(line)
    if v.get('action_id')in A:A[v['action_id']]['trainable']=False
 assert all('t'in r for r in T.values())
 for g in G:
  print(g['ep'],len(g['frames']),len(g['peer']),len(g['hits']),sum(1 for h in g['hits']if 'peer'in h))
 print(events)
 write(D/'frame_index.json',G)
 write(D/'sources.json',dict(file_sha={q:sha(R/q)for q in ['events.jsonl','transitions.jsonl','episodes.jsonl','learner/samples.jsonl','human_partner/samples.jsonl','configuration.json']},catalog=digest,scripts={f.name:sha(f) for f in [Path(__file__),Path(au.__file__)]},events=events))


