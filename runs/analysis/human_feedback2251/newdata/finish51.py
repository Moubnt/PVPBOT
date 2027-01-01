"""Verify exact matching and pass the ready marker only after all checks."""
from pathlib import Path
import time,sys,psutil
import screen51,assemble51,cache51
T=Path(__file__).resolve().parent
def finish():
    assert __debug__ and not (T/'READY51').exists()
    psutil.Process().cpu_affinity([18])
    end=time.monotonic()+900
    while not (T/'raw1.json').exists():
        assert time.monotonic()<end
        time.sleep(1)
    screen51.validate()
    assemble51.build()
    verify=cache51.dataset()
    assert [(d['side'],d['group'],d['version'],d['game'],d['round_id'])for d in verify]==[(s,cache51.TAG,2250,i,i) for i in range(1,13) for s in cache51.ROLES if (i,s)!=(5,'human')]
    summary=cache51.read(T/'validation.json')
    assert summary['pool']==cache51.sha(T/'pool.json')
    assert summary['damage_dealt']==34659 and summary['damage_taken']==34485
    for i in range(1,13):
        x=sum(int(d['net_hp'].sum()) for d in verify if d['game']==i)
        aux=cache51.read(T/'pool.json')['episodes'][i-1].get('human_audit',{}).get('net_hp',0)
        assert x+aux==0
    temp=T/'ready51.tmp'
    temp.write_text(summary['pool']+'\n',encoding='utf8')
    temp.rename(T/'READY51')
    print('READY51')
if __name__=='__main__':finish()
