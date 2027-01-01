"""Verify exact matching and pass the ready marker only after all checks."""
from pathlib import Path
import time,sys,psutil
import screen55,assemble55,cache55
T=Path(__file__).resolve().parent
def finish():
    assert __debug__ and not (T/'READY55').exists()
    psutil.Process().cpu_affinity([10])
    end=time.monotonic()+900
    while not all((T/f'raw{i}.json').exists() for i in (1,)):
        assert time.monotonic()<end
        time.sleep(1)
    screen55.validate()
    assemble55.build()
    verify=cache55.dataset()
    assert [(d['side'],d['group'],d['version'],d['game'],d['round_id'])for d in verify]==[(s,ep['group'],2254,ep['local'],ep['round_id']) for ep in cache55.read(T/'pool.json')['episodes'] for s in cache55.ROLES if s in ep]
    summary=cache55.read(T/'validation.json')
    assert summary['pool']==cache55.sha(T/'pool.json')
    assert summary['damage_dealt']-summary['damage_taken']==2064
    for i in range(1,7):
        x=sum(int(d['net_hp'].sum()) for d in verify if d['round_id']==i)
        aux=cache55.read(T/'pool.json')['episodes'][i-1].get('human_audit',{}).get('net_hp',0)
        assert x+aux==0
    temp=T/'ready55.tmp'
    temp.write_text(summary['pool']+'\n',encoding='utf8')
    temp.rename(T/'READY55')
    print('READY55')
if __name__=='__main__':finish()
