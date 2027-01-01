"""Trace V2255 evidence and verify V2254's retained components before packaging."""
import sys
from pathlib import Path
import json
T=Path(__file__).resolve().parent
sys.path.insert(0,str(T.parents[2]))
from runs.analysis.human_feedback2255 import registry55 as r

def freeze():
    if not __debug__:
        raise RuntimeError('run without -O')
    from runs.analysis.human_feedback2249.build.offline49 import offline_only
    offline_only()
    parent=r.prev.FOLDER
    components=r.read(parent/'components.json')
    assert r.sha(parent/'components.json')==r.INHERITED
    assert r.sha(parent/'checkpoint/manifest.json')==r.PARENT
    assert r.alignment_receipt()==components['alignment_sha']
    options=r.frozen_options()
    assert all(options[k]==components[k+'_sha'] for k in ('guard','turn','jump'))
    assert options['reset']==components['calibration48_sha']==r.sha(T/'trial01'/r.CALIBRATION)
    assert options['jump']==r.sha(r.SEALED/'jump.json')
    fit=r.read(T/'trial01/fit.json')
    assert fit['parent']==2254 and fit['policy']==2255 and fit['source']==r.PARENT
    assert fit['calibration48_sha']==options['reset'] and fit['full_game_count']==r.GAMES
    assert r.check_selection(fit) and r.valid_parameters(fit)
    card=r.read(T/'batch.json')
    rows,sources=card['episodes'],card['sources']
    assert r.valid_roster(rows,sources) and r.valid_results(rows,sources) and r.screening_matches(rows)
    assert card['base_version']==2254 and card['pool']==r.sha(T/'newdata/pool.json')
    assert r.HEALTH_SHA==r.sha(T/'newdata/health55.json')
    assert r.sha(r.prev.T/'batch.json')==r.ARCHIVE_SHA
    assert set(r.trial_ids())=={e['episode'] for e in rows if e['group'] in r.BLOCKS}
    mirror=r.read(T/'newdata/validation.json')
    assert mirror['pool']==card['pool'] and mirror['damage_dealt']-mirror['damage_taken']==2064
    paths=[
        'base55.py','inputs55.py','source55.py','train55.py','choose55.py','replay55.py',
        'fit55.py','check55.py','seal55.py','refresh55.py','archive_ref.json','batch.json',
        'selection.json','reference.json','cross.json','latest.json','trial01/fit.json',
        'newdata/health55.json','newdata/validation.json','newdata/pool.json',
        'newdata/mirror/verification.json','newdata/mirror/whitelist.json',
        'newdata/mirror/host_whitelist.json',
    ]
    paths.extend(p.relative_to(T).as_posix() for p in sorted((T/'newdata').glob('*.py')))
    cross=r.read(T/'cross.json')
    latest=r.read(T/'latest.json')
    assert latest['cross_sha']==r.sha(T/'cross.json')
    assert latest['dataset']==card['pool'] and latest['source']==r.sha(T/'replay55.py')
    assert cross['mode']==max(cross['development_choices'],key=cross['development_choices'].get)
    assert latest['models']==cross['candidate_weights']==cross['table'][cross['mode']]['models']
    folds=['cv0.json','cv1.json']
    assert cross['basis']==[r.sha(T/p) for p in folds]
    paths.extend(folds)
    situations=r.sha(T/'cases.json')
    assert latest['cases']==situations
    assert cross['offset']==r.sha(T/'offset.json')
    paths.extend(['cases55.py','cases.json','recovery.json','offset55.py','offset.json','reference_views.json'])
    for method,summary in cross['table'].items():
        assert method.isidentifier()
        log='held_'+method+'.json'
        assert r.sha(T/log)==summary['held_sha']
        held=r.read(T/log)
        assert held['data']==r.sha(T/'batch.json')
        assert held['script']==latest['source'] and held['situations']==situations
        weights=[f'cv{i}_{method}.pt' for i in (0,1)]
        assert summary['models']==held['models']==[r.sha(T/p) for p in weights]
        paths.extend([log,*weights])
    data=dict(schema=1, base=r.PARENT, parent_components=r.INHERITED, batch=r.sha(T/'batch.json'),
              groups=list(r.BLOCKS),inputs=options|{'mirror':mirror},files={p:r.sha(T/p)for p in paths})
    dest=T/'refresh.json'
    if dest.exists():
        assert r.read(dest)==data, 'different auxiliary receipt already exists'
    else:
        with dest.open('x',encoding='utf8',newline='\n')as fp:
            json.dump(data,fp,ensure_ascii=False,allow_nan=False,indent=2)
            fp.write('\n')
    print('validated',len(paths),r.refresh_receipt(),flush=True)
if __name__=='__main__':freeze()
