"""Independent calibration sensitivity. V2251 duels were not used to fit the historical folds."""
from replay52 import *
from runs.analysis.human_feedback2252.mix.calibration52 import attach
def assess():
    runtime()
    obj,meta,_=src.get(BASE)
    net=obj.policy
    old_prior=net._guard_mix_prior
    base_state=deepcopy(net.state_dict())
    fresh=[d for d in newdata() if d['side']=='host']
    before=[vector(net,d)for d in fresh]
    method=read(T/'cross.json')['mode']
    folds=[torch.load(T/f'cv{i}_{method}.pt',map_location='cpu',weights_only=True) for i in (0,1)]
    middle={k:(folds[0][k]+folds[1][k])*.5 for k in folds[0]}
    full=torch.load(TRAIN/'state.pt',weights_only=True,map_location='cpu')['policy']
    options={}
    for typ,weights in [('history_only',{**base_state,**middle}),('full_fit',full)]:
        net.load_state_dict(weights)
        options[typ]={}
        net._guard_mix_prior=old_prior
        native=[vector(net,d)for d in fresh]
        for mix in [.98,.95,.90]:
            prior=dict(read(T/'mix/calibration48.json'),running_heavy_attack_mix=mix)
            net._guard_mix_prior=old_prior
            attach(net,prior)
            pred=[vector(net,d)for d in fresh]
            if mix==.98:assert all(np.allclose(p,q,atol=2e-7,rtol=0.)for p,q in zip(pred,native))
            result=stats(fresh,before,pred);s=result['summary']
            eligible=min(s['early']['proxy'],s['late']['proxy'],s['all']['without_two_best'])>0
            options[typ][str(mix)]=dict(result,eligible=eligible)
            print(typ,mix,eligible,[s[k]['proxy']for k in ['all','early','late']],s['all']['without_two_best'],flush=True)
    retained=[k for k,q in options['history_only'].items()if q['eligible'] and options['full_fit'][k]['eligible']]
    selected=max(retained,key=lambda k:options['history_only'][k]['summary']['all']['without_two_best'])
    print('select',selected)
    write(T/'mix_choice.json',dict(version=V,options=options,selected=float(selected),code=sha(__file__),
             state=sha(TRAIN/'state.pt'),cross=sha(T/'cross.json'),prior=sha(T/'mix/calibration48.json')))
if __name__=='__main__':assess()
