from review import *
import csv,os
def process():
 cases=[];chosen=[];details=[]
 for tag,v in [('next_v2253_01',2253),('next_v2253_02',2253),('next_v2254_01',2254)]:
    out=D/tag;out.mkdir(exist_ok=True)
    level=D.parents[2]/'live'/('human_restart_v'+str(v)+'_'+tag)
    if not (out/'frame_index.json').exists():go(level,out,v)
    games=read(out/'frame_index.json')
    for g in games:
        g1=group(g);g1['tag']=tag;details.append(g1)
        m={a['key']:a for a in g1['attacks']}
        T={f['n']:f for f in g['frames']}
        for h in g1['contacts']:
            if h['kind']!='recovery':continue
            role='punished' if h['side'] else 'benefit'
            a=m.get(h['victim' if h['side'] else 'source'],{})
            q=a.get('choice_seq'); f=T.get(q,{})
            legal=f.get('legal',f.get('mask',[]))
            check=bool(h['verified_recovery'] and q is not None and f.get('trainable') and len(legal)>1 and f['action'][2] in (2,3,4,6,7,10) and f['action'][2] in legal and h['source'] and h['victim'] and not a['contact_during'])
            if check:
                s=dict(group=tag,game=g['ep'],seq=q,role=role)
                if s not in chosen:chosen.append(s)
            cases.append(dict(tag=tag,game=g['ep'],role=role,move=h['move'],victim=h['victim_move'],hp=h['hp'],both=h['verified_recovery'],at=h['n'],seq=q,eligible=check,action=f.get('action'),distance=a.get('d0'),other=m.get(h.get('victim'),{}).get('given')))
    print(tag,'contacts',sum(len(g['contacts'])for g in details if g['tag']==tag),flush=True)
 write(D/'cases.json',cases);write(D/'exchanges.json',details)
 for tag in sorted({x['tag']for x in cases}):
    for r in ['punished','benefit']:
        a=[x for x in cases if x['tag']==tag and x['role']==r]
        print(tag,r,len(a),sum(x['hp'] for x in a),sum(x['both']for x in a),sum(x['eligible']for x in a),Counter(x['victim']for x in a))
 fn=D.parents[1]/'human_feedback2255'/'recovery.json'
 assert chosen and len({(x['group'],x['game'],x['seq'])for x in chosen})==len(chosen)
 if not fn.exists():write(fn,chosen)
 assert read(fn)==chosen
if __name__=='__main__':process()
