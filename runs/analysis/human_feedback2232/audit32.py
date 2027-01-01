"""Final offline verification and machine readable receipts. No device access."""
from pathlib import Path
import json,hashlib,statistics,sys,xml.etree.ElementTree as ET
from collections import Counter
T=Path(__file__).resolve().parent
R=T.parents[2];H=T.parent/'human_restart';A=T.parent/'human_feedback2231'
sys.path.insert(0,str(R))
from runs.analysis.human_feedback2232.registry32 import read,sha,checked,EXPECTED
from runs.analysis.human_restart import binding
rel=lambda p:p.relative_to(R).as_posix()
def main():
    r,w=checked()
    assert w['heads']['run']==read(T/'comparison.json')['pooled']['full']
    spec=binding.identity(2232,True)
    human=read(T/'preflight.json')
    legal=read(T/'distribution.json')
    host=read(T/'jump/host_probe/index.json')
    fit=read(T/'update/fit.json');src=read(T/'trials.json')
    assert human['profile']==spec and human['actor_equals_fit'] and human['trials_started']==0
    assert legal['sha']==r['sha']==EXPECTED and legal['max_error']<2e-5
    assert host['config']==spec['jump_weights_sha256']==sha(T/'jump/weights.json') and host['runtime']==sha(T/'jump32.py')
    assert fit['parent_branch']==src['checkpoint']==binding.identity(2231,True,jump_branch=True)
    assert host['verified_branch']==sorted(src['mixed'])
    code={'script':T/'preflight32.py','registry':T/'registry32.py','launcher':H/'human.py','binding':H/'binding.py','train_live':R/'scripts/train_live.py'}
    assert all(human[k]==sha(f) for k,f in code.items())
    series=read(T/'batch.json')['episodes']
    assert len(series)==12 and [e['episode'] for e in series]==[e['episode']for e in src['episodes']]
    assert src['both_released'] and src['remote']['round_closed']==12 and not src['updates']
    assert all(sha(T/'batches'/e[s]['name'])==e[s]['sha'] for s in ('host','human')for e in series)
    suite=ET.parse(T/'tests.xml').getroot().find('testsuite')
    assert all(int(suite.attrib[v])==0 for v in ('skipped','errors','failures'))
    assert int(suite.attrib['tests'])>=366
    print('tests',suite.attrib['tests'])
    motion=[e['human']['mapping']for e in series]
    add=sum(sum(m['extra']for m in e['rear'].values())for e in motion)
    assert sum(e['guard']for e in motion)==78 and add==65
    assert all(c['action'][2]==12 and 0<c['jump']<1 for c in host['proposals'])
    d={}
    for k in ['still','run']:
        prop=[c for c in host['proposals']if c['action'][0]==int(k=='run')]
        assert all(c['held']==['space','w'] for c in prop if k=='run')
        d[k]=dict(count=len(prop),max=max((x['jump']for x in prop),default=0.),
                 max_d=max((x['f'][4]for x in prop),default=None),total=sum(x['jump']for x in prop))
    print('host',d)
    assert not (H/'human/next_v2232_01').exists()
    waiting=[h['wait']for h in legal['delay']]
    data=dict(profile=spec,offline=True,hardware_games_2232=0,previous_hardware=src['name'],extra_resets=78,extra_motion=add,
              movement=sum((Counter(e['loss'])for e in motion),Counter()),directions={n:sum((Counter(e['rear'][n])for e in motion),Counter())for n in '367'},
              checks=int(suite.attrib['tests']),draws=legal['draws'],train=fit['samples'],proposal_frames=d,
              action_delay=[min(waiting),statistics.median(waiting),max(waiting)],
              result=read(H/'human'/src['name']/'result.json')['human_trial_from_model_side'],
              transfer=read(T/'transfer.json')['results'],preflight=human['eligibility_checks'])
    (T/'validated.json').write_text(json.dumps(data,indent=1,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
