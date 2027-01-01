from pathlib import Path
import json
from collections import Counter
T=Path(__file__).resolve().parent
def get(p):return json.loads((T/p).read_bytes())
def run():
    rows=get('punishes.json')['records']
    games=sum([get(f'directions/rescreen/human_restart_v2251_next_v2251_0{i}.json')['games']for i in [1,2]],[])
    hp=get('newdata/health52.json')['games']
    assert len(games)==12 and [g['game'] for g in games]==[x['episode']for x in hp]
    for r in rows:
        g=games[r['game']-1]
        if 'onset'not in r:continue
        e=next((e for e in g['guard'] if e.get('light')==r['onset']),{})
        tr=next((e for e in g['turn'] if e.get('light')==r['onset']),{})
        r.update(guard_screen=e.get('reason'), guard_seq=e.get('guard'), guard_direction=e.get('observed_direction'), turn_screen=tr.get('reason'), prev_source=e.get('animation'))
    x=[r for r in rows if r.get('turned')]
    y=[r for r in x if r.get('reset')]
    z=[r for r in y if r.get('prev_source')==27032210 and r['guard_direction']==7]
    assert [len(g) for g in (rows,x,y,z)]==[36,19,11,4]
    assert all(r['guard_screen']=='no_matching_replay'for r in z)
    assert sum(r['hp']for r in z)==1143
    results=dict(total=len(rows),by_action=dict(Counter(r['action']for r in rows)),light1_aligned=sum('onset'in r for r in rows),
        rear=len(x),rear_and_guard=len(y),rolling_sd=len(z),rolling_sd_damage=sum(r['hp']for r in z),
        guard_flags=dict(Counter(r['guard_screen']for r in y)),events=rows)
    (T/'root_causes.json').write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')
    print({k:v for k,v in results.items() if k!='events'})
if __name__=='__main__':run()
