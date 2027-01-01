"""Verify exact matching and pass the ready marker only after all checks."""
from pathlib import Path
import time,sys,psutil
import screen54,assemble54,cache54
T=Path(__file__).resolve().parent
def finish():
    assert __debug__ and not (T/'READY54').exists()
    psutil.Process().cpu_affinity([18])
    end=time.monotonic()+900
    while not all((T/f'raw{i}.json').exists() for i in (1,2)):
        assert time.monotonic()<end
        time.sleep(1)
    screen54.validate()
    assemble54.build()
    verify=cache54.dataset()
    assert [(d['side'],d['group'],d['version'],d['game'],d['round_id'])for d in verify]==[(s,ep['group'],2253,ep['local'],ep['round_id']) for ep in cache54.read(T/'pool.json')['episodes'] for s in cache54.ROLES if s in ep]
    summary=cache54.read(T/'validation.json')
    assert summary['pool']==cache54.sha(T/'pool.json')
    assert summary['damage_dealt']-summary['damage_taken']==7253
    for i in range(1,13):
        x=sum(int(d['net_hp'].sum()) for d in verify if d['round_id']==i)
        aux=cache54.read(T/'pool.json')['episodes'][i-1].get('human_audit',{}).get('net_hp',0)
        assert x+aux==0
    temp=T/'ready54.tmp'
    temp.write_text(summary['pool']+'\n',encoding='utf8')
    temp.rename(T/'READY54')
    print('READY54')
if __name__=='__main__':finish()
