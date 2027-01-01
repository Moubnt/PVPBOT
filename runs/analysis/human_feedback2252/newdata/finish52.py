"""Verify exact matching and pass the ready marker only after all checks."""
from pathlib import Path
import time,sys,psutil
import screen52,assemble52,cache52
T=Path(__file__).resolve().parent
def finish():
    assert __debug__ and not (T/'READY52').exists()
    psutil.Process().cpu_affinity([18])
    end=time.monotonic()+900
    while not all((T/f'raw{i}.json').exists() for i in (1,2)):
        assert time.monotonic()<end
        time.sleep(1)
    screen52.validate()
    assemble52.build()
    verify=cache52.dataset()
    assert [(d['side'],d['group'],d['version'],d['game'],d['round_id'])for d in verify]==[(s,ep['group'],2251,ep['local'],ep['round_id']) for ep in cache52.read(T/'pool.json')['episodes'] for s in cache52.ROLES if s in ep]
    summary=cache52.read(T/'validation.json')
    assert summary['pool']==cache52.sha(T/'pool.json')
    assert summary['damage_dealt']-summary['damage_taken']==460
    for i in range(1,13):
        x=sum(int(d['net_hp'].sum()) for d in verify if d['round_id']==i)
        aux=cache52.read(T/'pool.json')['episodes'][i-1].get('human_audit',{}).get('net_hp',0)
        assert x+aux==0
    temp=T/'ready52.tmp'
    temp.write_text(summary['pool']+'\n',encoding='utf8')
    temp.rename(T/'READY52')
    print('READY52')
if __name__=='__main__':finish()
