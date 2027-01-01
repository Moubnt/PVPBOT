"""Decompose the held-out auxiliary signal at the recorded human actions, without refitting."""
from train49 import *
from collections import defaultdict
@torch.no_grad()
def main():
    runtime()
    batch=read(T/'batch.json');validate_card(batch)
    ds=add_returns([load_sample(q,'human')for q in batch['episodes']if 'human'in q])
    refs={(r['version'],r['game']):r['values']for r in read(T/'reference.json')['result']if r['role']=='human'}
    sel=read(T/'selection.json');name=sel['comparison']
    stats=read(T/'cross.json')
    recorded={(q['version'],q['game']):q for q in stats['rows'] if q['role']=='human' and q['mode']==name}
    net=src.get(BASE)[0].policy
    seed=deepcopy(net.state_dict())
    ledger=[]; signed=defaultdict(list); files={}
    for fold in (0,1):
        held={1,3,5,8,10,11} if fold==0 else {2,4,6,7,9,12}
        test=[d for d in ds if d['version']>=2237 and d['game']in held]
        train=[d for d in ds if d['version']<2237 or d['game']not in held]
        root=T/'development'
        for f,sub in [(f"{fold}_{sel['mode']}_3.pt",None),(f"roll_{fold}_{sel['roll']}.pt",net.defense_roll_readout.net),(f"local_{fold}_{sel['calibration']}.pt",net.spacing_light_readout.net)]:
            files[f]=sha(root/f)
            patch=torch.load(root/f,map_location='cpu',weights_only=True)
            if sub is None:net.load_state_dict({**seed,**patch},strict=True)
            else:sub.load_state_dict(patch['head'],strict=True)
        scales={k:standardize(train,k) for k in ['A','near']}
        for d in test:
            v,g=d['version'],d['game']; q=recorded[v,g]
            delta=np.expm1(evaluate(net,d)-np.array(refs[v,g])).clip(-.2,.2)
            contrib=np.zeros(len(delta))
            for k,(mu,sd) in scales.items():
                piece=delta*((d[k]-mu)/sd).clip(-3.,3.)
                assert abs(piece.mean()-q[k])<.000003,(v,g,k,piece.mean(),q[k])
                contrib+=500*piece
            a=d['a']; group=np.where(a[:,2]==0,'move',np.where(a[:,2]==1,'roll','light'))
            for k in ('move','roll','light'):
                keep=group==k
                signed[k].append([v,g,int(keep.sum()),contrib[keep].sum()/len(delta)])
            for j in range(len(delta)):
                ledger.append(dict(v=v,game=g,seq=int(d['seq_id'][j]),a=a[j].tolist(),label=group[j],ratio=float(delta[j]),signal=float(contrib[j]),contribution=float(contrib[j]/len(delta))))
    assert len(ledger)==sum(x['n'] for x in recorded.values())
    report={}
    for k,rows in signed.items():
        kept=[z for z in rows if z[2]];pt=[e for e in ledger if e['label']==k]
        report[k]=dict(n=len(pt),games=len(kept),contribution=float(np.mean([q[-1]for q in rows])),
                       point_mean=float(np.mean([e['signal'] for e in pt])),median=float(np.median([e['signal'] for e in pt])),
                       max_game=max((abs(z[-1]),z)for z in kept)[1])
        print(k,report[k])
    a=read(T/'paired_review.json')['human']['current']['mean']
    assert abs(sum(q['contribution']for q in report.values())-a)<.001
    write(T/'review/human_effect.json',dict(summary=report,code=sha(__file__),selection=sha(T/'selection.json'),paired=sha(T/'paired_review.json'),heads=files,ledger=ledger))
if __name__=='__main__':main()
