"""Development check on unseen-by-fit V2252 returns, without move-specific analysis."""
from replay53 import *
def run():
    runtime()
    until=time.monotonic()+900
    while not (N/'READY53').exists():
        time.sleep(1)
        assert time.monotonic()<until
    assert read(Y/'reference.json')['parent']==reg.EXPECTED
    assert read(Y/'sensitivity.json')['newdata']==sha(Y/'newdata/pool.json')

    net=src.get(BASE)[0].policy
    seed=deepcopy(net.state_dict())
    ds=[d for d in newdata() if d['side']=='host']
    before=[vector(net,d)for d in ds]
    comparison={}
    for name in ['context','interval','measured','observed','cover']:
        paths=[Y/f'cv{fold}_{name}.pt' for fold in (0,1)]
        candidates=[torch.load(f,map_location='cpu',weights_only=True)for f in paths]
        center={k:(candidates[0][k]+candidates[1][k])*.5 for k in candidates[0]}
        net.load_state_dict({**seed,**center})
        result=stats(ds,before,[vector(net,d) for d in ds])
        result['models']=[sha(x)for x in paths]
        assert result['models']==read(Y/'sensitivity.json')['scores'][name]['models']
        comparison[name]=result
        q=result['summary']
        print(name,[round(q[k]['proxy'],5) for k in q], q['all']['positive'],q['all']['without_two_best'],q['all']['advantage'],q['all']['exchange'],flush=True)
    write(T/'sensitivity.json',dict(code=sha(__file__),newdata=sha(N/'pool.json'),scores=comparison))
if __name__=='__main__':run()
