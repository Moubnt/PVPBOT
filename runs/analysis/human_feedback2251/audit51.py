"""Independent readback of retained rows, per-episode fold membership and gate safety."""
from pathlib import Path
import json,sys
from collections import Counter
from hashlib import sha256
import numpy as np
from unittest.mock import patch
T=Path(__file__).resolve().parent
sys.path.insert(0,str(T.parents[2]))
from runs.analysis.human_feedback2251 import trial51
def read(name):return json.loads((T/name).read_bytes())
def run():
    assert __debug__
    b=read('batch.json')
    eps=b['episodes']
    fit=read('trial01/fit.json')
    assert len(eps)==len({e['episode'] for e in eps})
    both=[e for e in eps if 'human' in e and 'host'in e]
    assert len(eps)==239 and len(both)==160
    plans=read('cross.json')
    assert 'context'==fit['setting']==plans['mode']
    assert len(plans['table'])==5
    train_history={e['episode'] for e in eps if 'host'in e and e['version']!=2250}
    current={e['episode'] for e in eps if e['version']==2250}
    assert len(train_history)==156 and len(current)==12 and not current&train_history
    key={(e['group'],e.get('round_id',e['local'])):e for e in eps}
    assert len(key)==len(eps)
    for name in plans['table']:
        data=[r for r in plans['rows'] if r['mode']==name]
        a,bf=[[(key[r['group'],r['game']]['episode'],r['role'])for r in data if r['fold']==f] for f in (0,1)]
        assert not {x[0]for x in a}&{x[0]for x in bf}
        assert not {x[0]for x in a+bf}&current
        assert {k for k,v in a+bf if v=='host'}==train_history
        assert len(a+bf)==len(set(a+bf))
    counts={}
    for role in ['human','host']:
        z=np.load(T/'trial01'/(role+'_pairs.npz'),allow_pickle=False)
        expected={(r['group'],r['local']):r[role]['n'] for r in eps if role in r}
        assert set(expected)==set(zip(z['group'],z['game']))
        assert Counter(zip(z['group'],z['game']))==Counter(expected)
        assert len(set(zip(z['group'],z['game'],z['seq'])))==len(z['a'])==fit['samples'][role]
        assert np.allclose(z['ta'].sum(2),1.,atol=2e-5)
        assert np.isfinite(z['ta']).all() and (z['ta']>=0).all()
        assert np.array_equal(z['ta'][:,0,12],z['ta'][:,1,12])
        counts[role]=len(z['a'])
    # This test never changes a real stop ticket or launches a game.
    assert trial51.verified_receipt()
    with patch.object(trial51.h.d,'sha',return_value='simulated-new-stop'):
        try:trial51.verified_receipt()
        except (ValueError,RuntimeError,AssertionError) as exc: assert 'new stop' in str(exc)
        else:raise AssertionError('changed receipt must be rejected')
    proof=dict(distinct=len(eps),both=len(both),verified_counts=counts,held_duels=156,variants=len(plans['table']),
          no_cross_side_leakage=True,latest_kept_out_of_fold_fits=True,fresh_stop_rejected=True,
          source=sha256(Path(__file__).read_bytes()).hexdigest(),state=fit['state'])
    (T/'audit.json').write_text(json.dumps(proof,indent=2))
    print('Verified',counts)
if __name__=='__main__':run()
