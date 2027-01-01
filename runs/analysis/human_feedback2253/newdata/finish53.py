"""Verify exact matching and pass the ready marker only after all checks."""
from pathlib import Path
import time,sys,psutil
import screen53,assemble53,cache53
T=Path(__file__).resolve().parent
def finish():
    assert __debug__ and not (T/'READY53').exists()
    psutil.Process().cpu_affinity([18])
    end=time.monotonic()+900
    while not all((T/f'raw{i}.json').exists() for i in (1,)):
        assert time.monotonic()<end
        time.sleep(1)
    screen53.validate()
    assemble53.build()
    verify=cache53.dataset()
    assert [(d['side'],d['group'],d['version'],d['game'],d['round_id'])for d in verify]==[(s,ep['group'],2252,ep['local'],ep['round_id']) for ep in cache53.read(T/'pool.json')['episodes'] for s in cache53.ROLES if s in ep]
    summary=cache53.read(T/'validation.json')
    assert summary['pool']==cache53.sha(T/'pool.json')
    assert summary['damage_dealt']-summary['damage_taken']==-264
    for i in range(1,7):
        x=sum(int(d['net_hp'].sum()) for d in verify if d['round_id']==i)
        aux=cache53.read(T/'pool.json')['episodes'][i-1].get('human_audit',{}).get('net_hp',0)
        assert x+aux==0
    temp=T/'ready53.tmp'
    temp.write_text(summary['pool']+'\n',encoding='utf8')
    temp.rename(T/'READY53')
    print('READY53')
if __name__=='__main__':finish()
